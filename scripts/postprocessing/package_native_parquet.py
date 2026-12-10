#!/usr/bin/env python3
"""Package per-run ACTS-native parquet into the published dataset layout.

The native Arrow writer in digi_and_reco drops one parquet file per table per
run, under ``<runs>/<N>/<table>/<table>_000000-100000.parquet``, with event_id
restarting at 0 in every run. That is a production intermediate, not the
published form. This step converts it to the same layout convert_all.py has
always produced:

    <out>/<campaign>/<dataset>/<version>/parquet/truth/particles/
                                                /truth/tracker_simhits/
                                                /reco/tracker_hits/
                                                /reco/tracks/
                                                /reco/truth_tracks/
                                                /reco/calo_cells/      (Release 2, from reco_tables)
                                                /reco/calo_clusters/   (Release 2, from reco_tables)
                                                /reco/pfos/            (Release 2, from reco_tables)
        <campaign>.<dataset>.<version>.<group>.<object>.events<START>-<END>.parquet
    (START and END are zero-padded to the config key event_digits, default 7: events0000000-0000999;
     event_digits: 0 writes the unpadded names of v22 and earlier)

v23 table fixes (Daniel 2026-12-06, utils/tracker_tables.py and utils/hit_angles.py), each behind a config key:
``tracker_detector_codes`` (Release 1 detector code per tracker volume), ``fill_hit_index`` (tracker_simhits
hit_index), ``hit_angles`` (the six cluster-direction columns of tracker_hits), ``schema_version`` (footer keys
schema_version, table and column_notes) and ``event_digits``.

Two conventions are inherited from convert_all.py deliberately, so the native
path and the legacy path produce interchangeable datasets:

  * **Global event numbering.** ``event_id += abs_run * run_size``
    (convert_all.py:265, "Update event_ids to global numbering"). There is no
    run_id column - the run is recoverable as ``event_id // run_size``.
  * **Chunking by events, not by runs.** ``chunk_size`` is the target number of
    events per output file and a chunk freely spans runs, exactly as
    utils/driver.py:iterate_and_process_chunks does for the legacy path. Runs
    are an input detail; they are not visible in the output.

Unlike convert_all.py this reads parquet rather than edm4hep/ROOT, so it stays
in Arrow the whole way: pandas would flatten the nested list columns
(``hit_ids`` is list<list<uint32>>) and cost a large copy. Tables are streamed
into the output file run by run rather than concatenated, so peak memory is one
run's table rather than a whole chunk's.

Usage (matches convert_all.py, so run_stage drives it identically):
    python package_native_parquet.py --config <cfg.yaml> [--chunk-index N]
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.driver import iterate_and_process_chunks, local_events_for_run  # noqa: E402
from utils.particle_id_map import ID_COLUMNS, RunParticleMap  # noqa: E402
from utils import truth_completion as tcomp  # noqa: E402
from utils import promotion_journal as pj  # noqa: E402
from utils import tracker_tables as tt  # noqa: E402
from utils import hit_angles as ha  # noqa: E402
from utils.jagged import keep_freed_memory  # noqa: E402

logger = logging.getLogger(__name__)

# Where each native table lands in the published tree. truth/ is what the
# simulation knows; reco/ is what reconstruction produced. truth_tracks sits
# under reco/ because it IS a reconstructed object - truth only supplied the
# hit-to-track assignment, the fit is real.
OBJECT_LAYOUT: dict[str, tuple[str, str]] = {
    "particles": ("truth", "particles"),
    "tracker_simhits": ("truth", "tracker_simhits"),
    "tracker_hits": ("reco", "tracker_hits"),
    "tracks": ("reco", "tracks"),
    "truth_tracks": ("reco", "truth_tracks"),
    # Release-2 reco tables written per run by reco_tables (convert_reco_tables.py)
    # from the k4ODD output; same per-run layout, event_id restarting at 0.
    "calo_cells": ("reco", "calo_cells"),
    "calo_clusters": ("reco", "calo_clusters"),
    "pfos": ("reco", "pfos"),
    # Complete truth-particle table (every MCParticle + raw status words), written per run by
    # particles_full (convert_particles_full.py); published in place of the ACTS particle table.
    # Times are already ns (edm4hep), ids already the MCParticle index: no conversion, no remap.
    "particles_full": ("truth", "particles"),
    # Generator history only (beams, hard process, showers; particles_full with generator_particles),
    # same particle_id as truth/particles; ns and MCParticle ids already, no conversion, no remap.
    "generator_particles": ("truth", "generator_particles"),
    # AMVF primary vertices, from the per-run ROOT ntuple (see vertices_from_root).
    "vertices": ("reco", "vertices"),
    # D8 (v23 PU200): the Release 1 truth/particles rows of the window unchanged plus the MCParticles the run's
    # native-particle map holds and Release 1 dropped (float32-tie join); utils/truth_completion.py. Needs the
    # config key truth_completion.base_dir (the Release 1 truth/particles directory) and remap_particle_ids.
    "particles_completed": ("truth", "particles"),
}

# The ACTS-native writer emits time-like quantities in ACTS native units
# (lengths, c=1): a "time" is a path length in mm. The legacy convert_all
# datasets are in nanoseconds, and mm-as-ns is exactly the field bug a
# downstream user caught (pixel hit "271 ns" that was really 271 mm = 0.91 ns).
# Convert at packaging time so the published tables are in ns; per-run native
# intermediates stay untouched. Value is the unit power: 1 for times (/c),
# 2 for variances (/c^2). The k4ODD-derived tables (calo_cells etc.) are
# already in ns (edm4hep convention) and are deliberately absent here.
_MM_PER_NS = 299.792458
TIME_COLUMNS: dict[str, dict[str, int]] = {
    "tracker_hits": {"time": 1, "var_time": 2},
    "tracker_simhits": {"true_time": 1},
    "particles": {"time": 1},
    "tracks": {"t": 1},
    "truth_tracks": {"t": 1},
}


DROP_COLUMNS: dict[str, list[str]] = {}   # set from the config key drop_columns (v23: tracker_hits time, var_time)


def _convert_times(table: pa.Table, obj: str) -> pa.Table:
    """Divide time-like columns by c (mm/ns), power-aware, list-layout-aware."""
    for col, power in TIME_COLUMNS.get(obj, {}).items():
        if col not in table.column_names:
            if col not in DROP_COLUMNS.get(obj, []):
                logger.warning("%s: expected time column %r absent, skipping", obj, col)
            continue
        idx = table.schema.get_field_index(col)
        factor = _MM_PER_NS ** power
        chunks = []
        for chunk in table.column(col).chunks:
            if pa.types.is_list(chunk.type):
                vals = pc.divide(chunk.values, pa.scalar(factor, type=chunk.type.value_type))
                chunks.append(pa.ListArray.from_arrays(chunk.offsets, vals))
            else:
                chunks.append(pc.divide(chunk, pa.scalar(factor, type=chunk.type)))
        table = table.set_column(idx, col, pa.chunked_array(chunks))
    return table


# --- Track covariance -------------------------------------------------------
# The ACTS Arrow track writer emits only the five perigee parameters; the fitted
# covariance lives in the ROOT track summary, which the digitization stage writes
# when `performance_metrics` (CKF) / `truth_tracking_root_summary` (truth) are on.
# We join it in here on (event, track_id): the ROOT writer stores
# `track_nr = track.index()` and the Arrow writer stores the same value as
# `track_id`, so this is a real key, not an ordering assumption (verified on the
# 2026-09-12 pilot: d0/phi/t agree to 0.0 between the two).
#
# Only the 5x5 spatial+momentum block is published. The time row and column are
# deliberately dropped: geometric digitisation produces no time measurement, so
# they carry the seeding prior and nothing else (measured: err_t is a constant
# 10 ns for every CKF track, 33 ps for every truth track).
#
# Units are ACTS native, matching the parameter columns already published:
# mm^2, mm*rad, rad^2, rad/GeV, 1/GeV^2. No time terms, so no ns conversion.
_COV_PARAMS = ("d0", "z0", "phi", "theta", "qop")
_COV_ACTS = {"d0": "eLOC0", "z0": "eLOC1", "phi": "ePHI", "theta": "eTHETA", "qop": "eQOP"}
COV_COLUMNS = [
    (f"cov_{a}_{b}", f"cov_{_COV_ACTS[a]}_{_COV_ACTS[b]}")
    for i, a in enumerate(_COV_PARAMS) for b in _COV_PARAMS[i:]
]
COV_SOURCE = {"tracks": "tracksummary_ambi.root", "truth_tracks": "tracksummary_truth.root"}

# Fit quality, joined from the same ROOT summary. Without these a consumer has NO
# way to reject a bad fit: measured on single_muon_100GeV, 4.0% of truth tracks
# have a parameter pull beyond 10 sigma and 0.26% have the wrong charge sign,
# with fully truth-pure hits and (for truth tracks) no outlier flags. chi2/ndf
# separates them cleanly - good tracks median 0.75, catastrophic median 33.0, and
# a chi2/ndf < 3 cut removes 92% of them for 4% of the good ones.
QUALITY_COLUMNS = [
    ("chi2", "chi2Sum", "f4"),
    ("ndf", "NDF", "i4"),
    ("n_measurements", "nMeasurements", "i4"),
    ("n_outliers", "nOutliers", "i4"),
    ("n_holes", "nHoles", "i4"),
    ("n_shared_hits", "nSharedHits", "i4"),
]


def _attach_covariance(table: pa.Table, run_dir: Path, obj: str, strict: bool = False) -> pa.Table:
    """Append the 15 upper-triangle covariance columns, joined on (event, track_id).
    strict (production, with chunk manifests): every track must have exactly one ROOT entry."""
    src = COV_SOURCE.get(obj)
    if src is None or "track_id" not in table.schema.names:
        return table
    path = run_dir / src
    if not path.exists():
        logger.warning("%s: %s missing, packaging %s without covariance", run_dir.name, src, obj)
        return table
    from utils.jagged import open_tree

    branches = (["event_nr", "track_nr"] + [b for _, b in COV_COLUMNS]
                + [b for _, b, _ in QUALITY_COLUMNS])
    tree = open_tree(path, "tracksummary")
    have = set(tree.keys())
    missing = [b for b in branches if b not in have]
    if missing:
        logger.warning("%s: %s lacks %s, packaging without covariance", run_dir.name, src, missing[:3])
        return table
    arr = tree.arrays(branches, library="np")

    def cat(key):
        v = arr[key]
        return np.concatenate([np.asarray(x) for x in v]) if v.dtype == object else np.asarray(v)

    n_per_event = np.array([len(x) for x in arr["track_nr"]])
    r_event = np.repeat(np.asarray(arr["event_nr"], dtype=np.int64), n_per_event)
    r_track = cat("track_nr").astype(np.int64)
    r_key = r_event * _TRACK_KEY_STRIDE + r_track

    tid = table.column("track_id").combine_chunks()
    offsets = tid.offsets.to_numpy()
    p_track = tid.values.to_numpy(zero_copy_only=False).astype(np.int64)
    p_event = np.repeat(table.column("event_id").to_numpy().astype(np.int64), np.diff(offsets))
    p_key = p_event * _TRACK_KEY_STRIDE + p_track

    if strict:
        uk, cnt = np.unique(r_key, return_counts=True)
        if (cnt > 1).any():
            raise RuntimeError(f"{run_dir.name}/{obj}: {int((cnt > 1).sum())} duplicate (event, track) keys in {src}")
    order = np.argsort(r_key)
    pos = np.searchsorted(r_key[order], p_key)
    pos = np.clip(pos, 0, len(order) - 1)
    idx = order[pos]
    ok = r_key[idx] == p_key
    if strict and not ok.all():
        raise RuntimeError(f"{run_dir.name}/{obj}: {int((~ok).sum())} of {len(p_key)} tracks without a {src} entry")
    if not ok.all():
        logger.warning(
            "%s/%s: %d of %d tracks have no covariance entry, filled with NaN",
            run_dir.name, obj, int((~ok).sum()), len(p_key),
        )

    off = pa.array(offsets, type=pa.int32())
    for name, branch in COV_COLUMNS:
        vals = cat(branch).astype(np.float32)[idx]
        vals[~ok] = np.nan
        table = table.append_column(
            name, pa.ListArray.from_arrays(off, pa.array(vals, type=pa.float32()))
        )
    for name, branch, dt in QUALITY_COLUMNS:
        raw = cat(branch)[idx]
        if dt == "f4":
            vals = raw.astype(np.float32); vals[~ok] = np.nan
            typ = pa.float32()
        else:
            vals = raw.astype(np.int32); vals[~ok] = -1
            typ = pa.int32()
        table = table.append_column(
            name, pa.ListArray.from_arrays(off, pa.array(vals, type=typ))
        )
    return table


_TRACK_KEY_STRIDE = 1 << 20  # track_id is uint16, so 2^20 is a safe stride


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def release_chunk_window(chunk_index: int, chunk_size: int, release_events: int) -> tuple[int, int]:
    """[start, end] of a release chunk; an index outside the release is an error, not a warning."""
    n_chunks = (release_events + chunk_size - 1) // chunk_size
    if not 0 <= chunk_index < n_chunks:
        raise SystemExit(f"chunk index {chunk_index} outside the release (0..{n_chunks - 1}, "
                         f"{release_events} events in chunks of {chunk_size})")
    start = chunk_index * chunk_size
    return start, min(release_events, start + chunk_size) - 1


# --- Shared hits --------------------------------------------------------------
# The ROOT summary's nSharedHits is 0 for every track in the pr-8 chain: nothing
# computes it (TrackFindingAlgorithm has no computeSharedHits step and the greedy
# ambiguity solver does not write the flag). Recompute it here from hit_ids, per
# event and per collection. Released definition (not claimed equal to ACTS
# computeSharedHits, which decorates states of its input tracks, including tracks
# later removed): the number of distinct non-outlier hit ids of a track that are
# also non-outlier hits of another track of the same final collection and event.
def compute_shared_hits(table: pa.Table) -> pa.Table:
    """Return ``table`` with ``n_shared_hits`` (list<int32>, one per track) recomputed."""
    if "hit_ids" not in table.column_names:
        raise RuntimeError("shared_hits_from_hit_ids: table has no hit_ids column")
    if "hit_outlier" not in table.column_names:
        raise RuntimeError("shared_hits_from_hit_ids: table has no hit_outlier column")
    hits = table.column("hit_ids").combine_chunks()        # list<list<uint32>> per event
    trk_off = hits.offsets.to_numpy()                       # event -> tracks
    per_trk = hits.flatten()                                # list<uint32> per track
    hit_off = per_trk.offsets.to_numpy()                    # track -> hits
    hit_val = per_trk.flatten().to_numpy(zero_copy_only=False).astype(np.int64)
    n_tracks = len(hit_off) - 1
    n_events = len(trk_off) - 1
    flags = table.column("hit_outlier").combine_chunks()
    flags_trk = flags.flatten()
    # both nesting levels must agree (a short list on one track and a long one on the next
    # would otherwise move outlier flags between tracks)
    if not (np.array_equal(flags.offsets.to_numpy(), trk_off)
            and np.array_equal(flags_trk.offsets.to_numpy(), hit_off)):
        raise RuntimeError("hit_outlier and hit_ids nesting differs (event or track level)")
    if (hits.null_count or per_trk.null_count or per_trk.flatten().null_count
            or flags.null_count or flags_trk.null_count or flags_trk.flatten().null_count):
        raise RuntimeError("null entries in hit_ids or hit_outlier")
    outl = flags_trk.flatten().to_numpy(zero_copy_only=False).astype(bool)

    trk_of_hit = np.repeat(np.arange(n_tracks, dtype=np.int64), np.diff(hit_off))
    ev_of_trk = np.repeat(np.arange(n_events, dtype=np.int64), np.diff(trk_off))
    ev_of_hit = ev_of_trk[trk_of_hit]
    meas = ~outl
    # unique (event, hit, track) among measurements: a hit counted once per track
    key = np.stack([ev_of_hit[meas], hit_val[meas], trk_of_hit[meas]], axis=1)
    key = np.unique(key, axis=0) if len(key) else key.reshape(0, 3)
    n_shared = np.zeros(n_tracks, dtype=np.int32)
    if len(key):
        eh = key[:, 0] * (1 << 32) + key[:, 1]               # hit ids are uint32
        _, inv, counts = np.unique(eh, return_inverse=True, return_counts=True)
        shared = counts[inv] >= 2
        np.add.at(n_shared, key[shared, 2], 1)
    col = pa.ListArray.from_arrays(pa.array(trk_off.astype(np.int32), type=pa.int32()),
                                   pa.array(n_shared, type=pa.int32()))
    if "n_shared_hits" in table.column_names:
        return table.set_column(table.schema.get_field_index("n_shared_hits"), "n_shared_hits", col)
    return table.append_column("n_shared_hits", col)


def sort_by_event_id(table: pa.Table, obj: str) -> pa.Table:
    """Sort outer rows (one per event) by event_id; refuse duplicated event ids."""
    ev = table.column("event_id").to_numpy().astype(np.int64)
    if len(np.unique(ev)) != len(ev):
        raise RuntimeError(f"{obj}: duplicated event_id rows in one run table")
    if len(ev) > 1 and np.all(ev[1:] > ev[:-1]):
        return table
    return table.take(pa.array(np.argsort(ev, kind="stable")))


# --- Vertices -------------------------------------------------------------------
# AMVF primary vertices (digi_and_reco `vertexing: true`). The pr-8 ACTS build has no
# Arrow vertex writer, so the per-run source is the ROOT ntuple of
# RootVertexNTupleWriter (performance_vertexing.root, tree "vertexing", one entry per
# event, per-vertex vectors). Published per event, one list entry per reco vertex:
#   vertex_id                 0..N-1 in AMVF output order
#   x, y, z                   fitted position [mm]
#   cov_xx ... cov_zz         spatial covariance [mm^2] (time row dropped: no time measurement)
#   n_tracks                  tracks attached to the vertex
#   sum_pt2                   sum of track pT^2 [GeV^2] (hard-scatter selection: max per event)
#   track_weight_sum          sum of AMVF track weights
#   truth_vertex_primary      truth vertex the reco vertex is matched to (VertexTruthMatcher,
#   truth_vertex_secondary    majority track weight); same numbering as truth/particles
#                             vertex_primary / vertex_secondary (hard scatter = 1)
#   truth_match_ratio         weight fraction from the matched truth vertex
#   contamination             1 - purity, as ACTS defines it
#   classification            0 unknown (no match), 1 clean, 2 merged, 3 split (ACTS enum)
# The ntuple's truthX/Y/Z are not published: for split vertices they can be the position of
# another SimVertex with the same (primary, secondary) barcode (measured on the v23 smoke test:
# a reco vertex at z = 196.07 mm matched to the hard scatter carried truthZ = 1622 mm). The
# interaction position is in truth/particles (vx, vy, vz of the primaries with that vertex_primary).
# Track links are NOT in the ntuple (per-vertex track parameters only, evaluated at the
# vertex); they need an ACTS writer change. Times (recoT, covTT) are not published.
VERTEX_SOURCE = "performance_vertexing.root"
_VERTEX_F32 = [
    ("x", "recoX"), ("y", "recoY"), ("z", "recoZ"),
    ("cov_xx", "covXX"), ("cov_xy", "covXY"), ("cov_xz", "covXZ"),
    ("cov_yy", "covYY"), ("cov_yz", "covYZ"), ("cov_zz", "covZZ"),
    ("sum_pt2", "sumPt2"), ("track_weight_sum", "recoVertexTrackWeights"),
    ("truth_match_ratio", "truthVertexMatchRatio"), ("contamination", "recoVertexContamination"),
]
_VERTEX_I32 = [
    ("n_tracks", "nTracksRecoVtx"),
    ("truth_vertex_primary", "vertex_primary"), ("truth_vertex_secondary", "vertex_secondary"),
]


def vertices_from_root(path: Path) -> pa.Table:
    from utils.jagged import open_tree

    branches = ["event_nr", "nRecoVtx", "recoVertexClassification"] + [b for _, b in _VERTEX_F32 + _VERTEX_I32]
    tree = open_tree(path, "vertexing")
    missing = [b for b in branches if b not in set(tree.keys())]
    if missing:
        raise RuntimeError(f"{path}: vertexing tree lacks {missing}")
    arr = tree.arrays(branches, library="np")
    n = np.array([len(x) for x in arr["recoX"]], dtype=np.int64)
    if not np.array_equal(n, np.asarray(arr["nRecoVtx"], dtype=np.int64)):
        raise RuntimeError(f"{path}: per-vertex vector length differs from nRecoVtx")
    off = pa.array(np.concatenate([[0], np.cumsum(n)]).astype(np.int32), type=pa.int32())

    def flat(b, dt):
        v = arr[b]
        lens = np.array([len(x) for x in v])
        if not np.array_equal(lens, n):
            raise RuntimeError(f"{path}: branch {b} length differs from nRecoVtx")
        return np.concatenate([np.asarray(x, dtype=dt) for x in v]) if len(v) else np.zeros(0, dt)

    cols = {"event_id": pa.array(np.asarray(arr["event_nr"], dtype=np.uint32), type=pa.uint32())}
    cols["vertex_id"] = pa.ListArray.from_arrays(
        off, pa.array(np.concatenate([np.arange(k) for k in n]).astype(np.uint16) if len(n) else [], type=pa.uint16()))
    for name, b in _VERTEX_F32:
        cols[name] = pa.ListArray.from_arrays(off, pa.array(flat(b, np.float32), type=pa.float32()))
    for name, b in _VERTEX_I32:
        cols[name] = pa.ListArray.from_arrays(off, pa.array(flat(b, np.int32), type=pa.int32()))
    cols["classification"] = pa.ListArray.from_arrays(
        off, pa.array(flat("recoVertexClassification", np.int8), type=pa.int8()))
    return pa.table(cols)


VERTEX_LINKS_CSV = "vertex_track_links.csv"


def attach_vertex_links(table: pa.Table, run_dir: Path, abs_run: int, run_size: int, released, sim_remapped,
                        window: tuple[int, int] | None = None) -> pa.Table:
    """Append track_ids / track_weights (from the image's VertexTrackLinkWriter CSV) and truth_interaction /
    truth_interaction_dz (position-based, utils/vertex_links.py) to a run's vertices table (run-local events).
    released: {global event: dict of released truth/particles lists}; sim_remapped: tracker_simhits table with
    particle ids remapped to the released ids. Every vertex needs a CSV entry at the same position, n_tracks must
    equal the number of CSV weights > 0.1 (the ROOT writer's minTrkWeight rule), every event needs truth rows."""
    from utils import vertex_links as vl
    links = vl.read_track_links(run_dir / VERTEX_LINKS_CSV)
    si = {int(e): i for i, e in enumerate(sim_remapped.column("event_id").to_numpy())}
    tids, tws, tint, tdz = [], [], [], []
    seen = 0
    for i in range(table.num_rows):
        e = int(table.column("event_id")[i].as_py())
        x, y, z = (table.column(c)[i].as_py() for c in ("x", "y", "z"))
        spt = table.column("sum_pt2")[i].as_py()
        ntr = table.column("n_tracks")[i].as_py()
        ev_ids, ev_ws = [], []
        for k in range(len(z)):
            if (e, k) not in links:
                raise RuntimeError(f"{run_dir}: vertex ({e}, {k}) missing in {VERTEX_LINKS_CSV}")
            ids, ws, pos = links[(e, k)]
            # the table holds float32 positions: equal within 2 float32 ulp of the link file's doubles
            if any(abs(np.float32(a) - np.float32(b)) > 2 * np.spacing(np.float32(abs(b)) + np.float32(1e-30))
                   for a, b in zip(pos, (x[k], y[k], z[k]))):
                raise RuntimeError(f"{run_dir}: vertex ({e}, {k}) position differs from the link file")
            if sum(w > 0.1 for w in ws) != ntr[k]:
                raise RuntimeError(f"{run_dir}: vertex ({e}, {k}) n_tracks {ntr[k]} != links with weight > 0.1")
            ev_ids.append(ids); ev_ws.append(ws)
            seen += 1
        tids.append(ev_ids); tws.append(ev_ws)
        g = e + abs_run * run_size
        if g not in released or e not in si:
            raise RuntimeError(f"{run_dir}: event {e} (global {g}) missing in released truth/particles or simhits")
        s_ = {c: _row(sim_remapped.column(c)[si[e]]) for c in ("particle_id", "volume_id", "layer_id")}
        truth = vl.interactions(released[g], s_)
        tz = {t["id"]: t["z"] for t in truth}
        reco = [{"x": x[k], "y": y[k], "z": z[k], "sum_pt2": spt[k]} for k in range(len(z))]
        a = vl.assign(truth, reco)
        tint.append([a.get(k, -1) for k in range(len(z))])
        tdz.append([float(z[k] - tz[a[k]]) if k in a else float("nan") for k in range(len(z))])
    in_win = sum(1 for (e, _) in links if window is None or window[0] <= e < window[1])
    if seen != in_win:
        raise RuntimeError(f"{run_dir}: {in_win - seen} link-file vertices in the window without a vertices row")
    events_rows = {int(x) for x in table.column("event_id").to_pylist()}
    events_links = {e for (e, _) in links if window is None or window[0] <= e < window[1]}
    if events_links - events_rows:
        raise RuntimeError(f"{run_dir}: link-file events without a vertices row: {sorted(events_links - events_rows)[:5]}")
    table = table.append_column("track_ids", pa.array(tids, type=pa.list_(pa.list_(pa.uint16()))))
    table = table.append_column("track_weights", pa.array(tws, type=pa.list_(pa.list_(pa.float32()))))
    table = table.append_column("truth_interaction", pa.array(tint, type=pa.list_(pa.int32())))
    return table.append_column("truth_interaction_dz", pa.array(tdz, type=pa.list_(pa.float32())))


RELEASED_COLS = ["event_id", "particle_id", "charge", "px", "py", "pz", "vx", "vy", "vz", "vertex_primary", "primary"]


def released_particles(truth_dir: Path, start_event: int, end_event: int) -> tuple[dict, list[Path]]:
    """{global event: {column: list}} for events in [start, end] from the released truth/particles shards
    (carried links included) overlapping that window; also the shard paths read."""
    out, used = {}, []
    for f in sorted(truth_dir.glob("*.parquet")):
        m = re.search(r"\.events(\d+)-(\d+)\.parquet$", f.name)
        if not m or int(m.group(2)) < start_event or int(m.group(1)) > end_event:
            continue
        t = pq.read_table(f, columns=RELEASED_COLS)
        ev = t.column("event_id").to_numpy().astype(np.int64)
        for i in np.flatnonzero((ev >= start_event) & (ev <= end_event)):
            out[int(ev[i])] = {c: t.column(c)[int(i)].as_py() for c in RELEASED_COLS[1:]}
        used.append(f)
    return out, used


def released_from_table(table: pa.Table) -> dict:
    """released_particles() from an in-memory truth table (global event ids)."""
    ev = table.column("event_id").to_numpy().astype(np.int64)
    out = {int(e): {} for e in ev}
    for c in RELEASED_COLS[1:]:
        for e, row in zip(ev, table.column(c)):
            out[int(e)][c] = _row(row)
    return out


def _row(row: pa.ListScalar) -> np.ndarray:
    """One list entry as an array, without a Python object per value."""
    if row.values is None or row.values.null_count:
        raise RuntimeError("missing values in a released truth/particles row")
    return row.values.to_numpy(zero_copy_only=False)


def _base_shards(base_dir: Path, lo: int, hi: int) -> list[Path]:
    out = []
    for f in sorted(base_dir.glob("*.parquet")):
        m = re.search(r"\.events(\d+)-(\d+)\.parquet$", f.name)
        if m and int(m.group(2)) >= lo and int(m.group(1)) <= hi:
            out.append(f)
    return out


def _completed_truth(run_dir: Path, abs_run: int, run_size: int, local_start: int, local_stop: int,
                     start_event: int, end_event: int, base_dir: Path, particle_map, sim_input_name: str,
                     note_file, completion: dict) -> pa.Table:
    """D8: the completed truth/particles rows of one run's part of the chunk (global event ids, V1 schema)."""
    lo, hi = abs_run * run_size + local_start, abs_run * run_size + local_stop - 1
    files = _base_shards(base_dir, lo, hi)
    if not files:
        raise RuntimeError(f"no Release 1 truth shard for events {lo}-{hi} in {base_dir}")
    parts = []
    for f in files:
        note_file(f)
        t = pq.read_table(f)
        if t.schema.remove_metadata() != tcomp.V1_SCHEMA:
            raise RuntimeError(f"{f}: schema differs from the Release 1 truth/particles schema")
        ev = t.column("event_id").to_numpy().astype(np.int64)
        parts.append(t.filter(pa.array((ev >= lo) & (ev <= hi))))
    base = pa.concat_tables(parts).replace_schema_metadata(None)
    native_files = sorted((run_dir / "particles").glob("*.parquet"))
    for f in native_files + [run_dir / "particles.root", run_dir / sim_input_name]:
        note_file(f)
    native = _read_run_table(run_dir, "particles")
    if native is None:
        raise RuntimeError(f"{run_dir}: no native particles table")
    remapped = particle_map(run_dir).remap_table(native, "particles")
    mc = tcomp.read_mc(run_dir / sim_input_name, local_start, local_stop)
    acts = tcomp.read_acts_root(run_dir / "particles.root", range(local_start, local_stop))
    table, added = tcomp.complete_window(base, remapped, mc, local_start, acts, abs_run * run_size,
                                         local_start, local_stop)
    for g, v in added.items():
        completion[str(g)] = v
        logger.info("event %d: %d truth rows added (D8): %s", g, len(v), v)
    return table


VERTEX_LINKS = False   # set from the config key vertex_links (v23: true)
_PROMOTION_HOOK = None   # tests: called after every promotion rename


def resolve_vertex_links(setting, run_dirs: list[Path]) -> bool:
    """vertex_links config value -> bool. "auto" attaches the links when every run has the
    link file digitisation writes with the patched sim image, and leaves them out when no
    run has it; a mix is an error."""
    if isinstance(setting, str):
        value = setting.strip().lower()
        if value in ("true", "false"):
            return value == "true"
        if value != "auto":
            raise ValueError(f"vertex_links must be true, false or auto, not {setting!r}")
        have = [(d / VERTEX_LINKS_CSV).exists() for d in run_dirs]
        if any(have) and not all(have):
            missing = [d.name for d, h in zip(run_dirs, have) if not h]
            raise RuntimeError(f"vertex_links: auto, but {VERTEX_LINKS_CSV} is missing in runs {missing[:10]}")
        if not any(have):
            logger.warning("vertex_links: auto and no run has %s: reco/vertices is written without "
                           "track_ids, track_weights, truth_interaction and truth_interaction_dz",
                           VERTEX_LINKS_CSV)
        return all(have) and bool(have)
    return bool(setting)


def _read_events(path: Path, window: tuple[int, int] | None) -> pa.Table:
    """A run table; with a window, the rows of its events [start, stop), reading only the row groups that hold them."""
    if window is None:
        return pq.read_table(path)
    f = pq.ParquetFile(path)
    leaf = next(i for i in range(f.metadata.num_columns) if f.metadata.schema.column(i).path == "event_id")
    groups = []
    for g in range(f.metadata.num_row_groups):
        st = f.metadata.row_group(g).column(leaf).statistics
        if st is None or not st.has_min_max or (st.max >= window[0] and st.min < window[1]):
            groups.append(g)
    return _events(f.read_row_groups(groups), *window)


def _read_run_table(run_dir: Path, obj: str, window: tuple[int, int] | None = None) -> pa.Table | None:
    """Read a run's single native parquet file for one object, or only the events [start, stop) of it."""
    if obj == "vertices":
        src = run_dir / VERTEX_SOURCE
        if not src.exists():
            return None
        table = vertices_from_root(src)
        return table if window is None else _events(table, *window)
    files = sorted((run_dir / obj).glob("*.parquet"))
    if not files:
        return None
    if len(files) > 1:
        # The native writer emits one shard per run when eventsPerShard >= the
        # run size. More than one means a different sharding was used; still
        # correct to concatenate, but worth flagging.
        logger.warning("%s/%s: %d shards (expected 1), concatenating", run_dir.name, obj, len(files))
    return pa.concat_tables([_read_events(f, window) for f in files])


def _events(table: pa.Table, start: int, stop: int) -> pa.Table:
    """The rows of run-local events [start, stop), in their order."""
    ev = table.column("event_id")
    if len(ev) and not ev.null_count and pc.min(ev).as_py() >= start and pc.max(ev).as_py() < stop:
        return table
    return table.filter(pc.and_(pc.greater_equal(ev, start), pc.less(ev, stop)))


def _slice_and_offset(table: pa.Table, local_start: int, local_stop: int, offset: int) -> pa.Table:
    """Keep local events [start, stop) and shift event_id into global numbering."""
    table = _events(table, local_start, local_stop)
    if table.num_rows == 0:
        return table
    ev = table.column("event_id")
    shifted = pc.add(ev, pa.scalar(offset, type=ev.type))
    return table.set_column(table.schema.get_field_index("event_id"), "event_id", shifted)


def package_chunk(
    *,
    start_event: int,
    end_event: int,
    start_run: int,
    start_local: int,
    end_run: int,
    end_local: int,
    run_dirs: list[Path],
    run_size: int,
    objects: list[str],
    out_base: Path,
    dataset_name_dot: str,
    row_group_size: int | None,
    compression: str,
    track_covariance: bool = False,
    remap_particle_ids: bool = False,
    sim_input_name: str = "edm4hep.root",
    sort_rows: bool = False,
    shared_hits_from_hit_ids: bool = False,
    manifest_path: Path | None = None,
    vertex_truth_dir: Path | None = None,
    strict_joins: bool = False,
    truth_base_dir: Path | None = None,
    event_digits: int = tt.DEFAULT_EVENT_DIGITS,
    schema_version: str | None = None,
    tracker_detector_codes: bool = False,
    fill_hit_index: bool = False,
    hit_angles: bool = False,
) -> None:
    """Write one output file per object for the event window [start_event, end_event].

    With ``remap_particle_ids`` the ACTS-native particle ids (0..N-1 per event) are
    rewritten to the edm4hep MCParticle index, the id every other ColliderML table
    uses (see utils/particle_id_map.py). The map is built per run from the run's
    native particles table and ``<run>/<sim_input_name>``.

    ``strict_joins`` makes the covariance join fail instead of packaging the table without
    it (as a chunk manifest does), and requires one row per event.

    ``event_digits`` zero-pads the event range of the shard names; ``schema_version`` writes the footer keys
    schema_version, table and column_notes; ``tracker_detector_codes`` sets `detector` of tracker_hits and
    tracker_simhits to the Release 1 code of the hit's volume; ``fill_hit_index`` numbers the simhits of each
    particle by true_time; ``hit_angles`` fills the six cluster-direction columns of tracker_hits from the run's
    tracker_surfaces.csv (see utils/tracker_tables.py, utils/hit_angles.py)."""
    t0 = time.time()
    strict = strict_joins or manifest_path is not None
    expected = end_event - start_event + 1
    logger.info(
        "chunk events %d-%d (runs %d..%d), %d objects",
        start_event, end_event, start_run, end_run, len(objects),
    )

    incomplete: list[str] = []
    particle_maps: dict[Path, RunParticleMap] = {}
    if vertex_truth_dir is None:
        vertex_truth_dir = out_base / "truth" / "particles"
    inputs: dict[str, dict] = {}     # every file this chunk read (v23 chunk manifest)
    outputs: list[Path] = []

    released = None
    declared_objects = list(objects)
    completion: dict = {}            # D8: added truth rows {global event: [{particle_id, pdg_id, cause}]}
    completed_tables: list[pa.Table] = []
    if "particles_completed" in objects:
        if truth_base_dir is None:
            raise RuntimeError("particles_completed needs truth_completion.base_dir")
        if not remap_particle_ids:
            raise RuntimeError("particles_completed needs remap_particle_ids (the native-particle map)")
        # first, so that the vertex links of this chunk use the completed truth
        objects = ["particles_completed"] + [o for o in objects if o != "particles_completed"]
    if "particles_full" in objects:
        # v23 PU0 (Daniel 2026-12-06): truth/particles is produced per run (reco_tables truth_tables), not carried.
        # Packaged first, so that the vertex links of this chunk read the truth rows packaged here and never a
        # shard on disk (an earlier generation, or none).
        if "particles_completed" in objects:
            raise RuntimeError("particles_full and particles_completed both publish truth/particles")
        objects = ["particles_full"] + [o for o in objects if o != "particles_full"]
    # Attempt isolation (v23, Codex round 5 finding 6): shards are written under hidden temporary names
    # (.<final name>.<token>.tmp, same directory) and renamed into place only after every object of the chunk
    # is complete and the manifest is written. A killed or failed attempt never truncates or replaces a final
    # shard; its temporary files are removed by `v23_control.py reconcile` (the finalizer refuses while any
    # file other than the canonical shards is present).
    import uuid
    token = uuid.uuid4().hex[:12]
    pending: list[tuple[Path, Path]] = []    # (temporary, final)

    def _note_file(f: Path) -> None:
        if manifest_path is None or str(f) in inputs or not f.exists():
            return
        real = Path(os.path.realpath(f))
        st = real.stat()
        rec = {"realpath": str(real), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "inode": st.st_ino}
        if f.name != sim_input_name:
            rec["sha256"] = _sha256(real)
        inputs[str(f)] = rec

    def note_inputs(run_dir: Path, obj: str) -> None:
        if manifest_path is None:   # no manifest requested: no hashing
            return
        files = ([run_dir / VERTEX_SOURCE] + ([run_dir / VERTEX_LINKS_CSV] if VERTEX_LINKS else [])
                 if obj == "vertices" else sorted((run_dir / obj).glob("*.parquet")))
        if track_covariance and obj in COV_SOURCE:
            files.append(run_dir / COV_SOURCE[obj])
        if remap_particle_ids and obj in ID_COLUMNS:
            files += sorted((run_dir / "particles").glob("*.parquet")) + [run_dir / sim_input_name]
        for f in files:
            if str(f) in inputs or not f.exists():
                continue
            real = Path(os.path.realpath(f))
            st = real.stat()
            rec = {"realpath": str(real), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "inode": st.st_ino}
            # the Geant4 input is frozen in the parent baseline (12 GB per PU200 run): stat only
            if f.name != sim_input_name:
                rec["sha256"] = _sha256(real)
            inputs[str(f)] = rec

    windows = {run_dirs[r]: local_events_for_run(start_run=start_run, start_local=start_local, end_run=end_run,
                                                 end_local=end_local, abs_run=r, run_size=run_size)
               for r in range(start_run, end_run + 1)}

    def particle_map(run_dir: Path) -> RunParticleMap:
        if run_dir not in particle_maps:
            # Objects are the outer loop, so keep every run of this chunk: rebuilding per
            # object re-read ~13M PU200 MCParticles 7x per run. A map is ~8 bytes/particle.
            if len(particle_maps) >= 8:
                particle_maps.clear()
            # only this chunk's events of the run are remapped (the completion of the truth table needs the whole run)
            native = _read_run_table(run_dir, "particles",
                                     None if "particles_completed" in objects else windows[run_dir])
            if native is None:
                raise RuntimeError(f"{run_dir}: no native particles table; cannot remap particle ids")
            particle_maps[run_dir] = RunParticleMap(native, run_dir / sim_input_name)
        return particle_maps[run_dir]

    for obj in objects:
        if obj not in OBJECT_LAYOUT:
            if manifest_path is not None:
                raise RuntimeError(f"unknown object {obj!r}")
            logger.error("unknown object %r - not in OBJECT_LAYOUT, skipping", obj)
            continue
        group, published_name = OBJECT_LAYOUT[obj]
        out_dir = out_base / group / published_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / tt.shard_name(dataset_name_dot, group, published_name, start_event, end_event,
                                           event_digits)

        def stamped(schema: pa.Schema) -> pa.Schema:
            if not schema_version:
                return schema
            notes = dict(tt.COLUMN_NOTES.get(published_name, {}))
            if hit_angles and obj == "tracker_hits":
                notes.update(ha.COLUMN_NOTES)
            return tt.table_metadata(schema, group, published_name, schema_version, notes)

        writer: pq.ParquetWriter | None = None
        rows = 0
        events_seen = 0
        try:
            for abs_run in range(start_run, end_run + 1):
                run_dir = run_dirs[abs_run]
                local_start, local_stop = local_events_for_run(
                    start_run=start_run, start_local=start_local,
                    end_run=end_run, end_local=end_local,
                    abs_run=abs_run, run_size=run_size,
                )
                if obj == "particles_completed":
                    table = _completed_truth(run_dir, abs_run, run_size, local_start, local_stop, start_event,
                                             end_event, truth_base_dir, particle_map, sim_input_name, _note_file,
                                             completion)
                    completed_tables.append(table)
                    if writer is None:
                        tmp_file = out_dir / f".{out_file.name}.{token}.tmp"
                        writer = pq.ParquetWriter(tmp_file, stamped(table.schema), compression=compression)
                    writer.write_table(table, row_group_size=row_group_size)
                    rows += table.num_rows
                    events_seen += len(np.unique(table.column("event_id").to_numpy()))
                    continue
                note_inputs(run_dir, obj)
                # Every step below works event by event: only this chunk's events of the run are read.
                table = _read_run_table(run_dir, obj, (local_start, local_stop))
                if table is None:
                    logger.warning("run %d: no %s parquet, skipping", abs_run, obj)
                    continue
                if table.num_rows == 0:
                    continue
                if obj == "vertices" and VERTEX_LINKS:
                    if not remap_particle_ids:
                        raise RuntimeError("vertex_links needs remap_particle_ids (simhits in released ids)")
                    if released is None and completed_tables:
                        released = released_from_table(pa.concat_tables(completed_tables))
                    elif released is None:
                        released, used = released_particles(vertex_truth_dir, start_event, end_event)
                        for f in used:
                            _note_file(f)
                    sim = particle_map(run_dir).remap_table(
                        _read_run_table(run_dir, "tracker_simhits", (local_start, local_stop)), "tracker_simhits")
                    for f in sorted((run_dir / "tracker_simhits").glob("*.parquet")) + sorted((run_dir / "particles").glob("*.parquet")) + [run_dir / sim_input_name]:
                        _note_file(f)
                    table = attach_vertex_links(table, run_dir, abs_run, run_size, released, sim,
                                                window=(local_start, local_stop))
                if track_covariance:
                    # Join BEFORE the event_id shift, while event_id is still the
                    # run-local number the ROOT summary uses.
                    n_cols = table.num_columns
                    table = _attach_covariance(table, run_dir, obj, strict=strict)
                    if strict and obj in COV_SOURCE and table.num_columns == n_cols:
                        raise RuntimeError(f"run {abs_run}: {obj} covariance join failed (see warnings)")
                if remap_particle_ids and obj in ID_COLUMNS:
                    # Also before the shift: the map is keyed by run-local event.
                    table = particle_map(run_dir).remap_table(table, obj)
                if shared_hits_from_hit_ids and obj in ("tracks", "truth_tracks"):
                    # After the covariance join, which brings the all-zero ROOT nSharedHits.
                    table = compute_shared_hits(table)
                if tracker_detector_codes and obj in ("tracker_hits", "tracker_simhits"):
                    table = tt.recode_tracker_detector(table, obj)
                if fill_hit_index and obj == "tracker_simhits":
                    # after the id remap: the simhits of one released particle_id are numbered together
                    table = tt.fill_hit_index(table)
                if hit_angles and obj == "tracker_hits":
                    _note_file(run_dir / ha.SURFACES_NAME)
                    table = ha.fill_hit_angles(table, ha.read_surfaces(run_dir / ha.SURFACES_NAME))
                table = _slice_and_offset(table, local_start, local_stop, abs_run * run_size)
                if table.num_rows == 0:
                    continue
                if sort_rows:
                    # Runs are written in ascending order and event_id = run*run_size + local,
                    # so sorting each run's slice makes the whole file ascending.
                    table = sort_by_event_id(table, obj)
                drop = [c for c in DROP_COLUMNS.get(obj, []) if c in table.column_names]
                if drop:
                    table = table.drop(drop)
                table = _convert_times(table, obj)
                if obj == "particles_full":
                    completed_tables.append(table.select(RELEASED_COLS))   # the released truth of this chunk
                if writer is None:
                    tmp_file = out_dir / f".{out_file.name}.{token}.tmp"
                    writer = pq.ParquetWriter(tmp_file, stamped(table.schema), compression=compression)
                # Stream run by run: peak memory is one run, not one chunk.
                writer.write_table(table, row_group_size=row_group_size)
                rows += table.num_rows
                # Count the events actually present, not the requested window (Codex audit
                # 2026-10-01, finding 4: a truncated run used to pass as complete).
                events_seen += len(np.unique(table.column("event_id").to_numpy()))
        finally:
            if writer is not None:
                writer.close()

        if writer is None:
            logger.error("%s: no data in this chunk, no file written", obj)
            incomplete.append(obj)
            continue
        outputs.append(out_file)
        pending.append((tmp_file, out_file))
        # The event count is the load-bearing check: a short file here means a
        # run was missing or partially digitized, which must not pass silently.
        if events_seen != expected:
            logger.error(
                "%s: expected %d events in chunk, wrote %d - INCOMPLETE (%s)",
                obj, expected, events_seen, out_file.name,
            )
            incomplete.append(obj)
        if strict_joins and rows != events_seen:
            logger.error("%s: %d rows for %d events - every event must have exactly one row", obj, rows, events_seen)
            incomplete.append(obj)
        logger.info("wrote %s (rows=%d, events=%d)", out_file.name, rows, events_seen)

    attempt_env = os.environ.get("COLLIDERML_ATTEMPT_DIR")
    # journal and backups: the run_stage attempt directory, or (standalone) a per-token directory as before
    journal_dir = Path(attempt_env) if attempt_env else \
        out_base.parent / ".attempts" / "package_parquet" / f"events{start_event}-{end_event}.{token}"
    if incomplete:
        for tmp_f, _ in pending:     # nothing of an incomplete chunk becomes visible
            tmp_f.unlink(missing_ok=True)
        pending, outputs = [], []
        if manifest_path is not None:
            # the attempt's own record; the shared manifest (of the accepted generation, if any) is never touched
            rec = journal_dir / "incomplete_manifest.json" if attempt_env else \
                manifest_path.with_name(f"{manifest_path.stem}.incomplete.{token}.json")
            _write_manifest(rec, token, {"start_event": start_event, "end_event": end_event,
                                         "runs": [start_run, end_run], "objects": declared_objects,
                                         "status": "incomplete", "incomplete": incomplete,
                                         "inputs": inputs, "outputs": {}})
        raise RuntimeError(f"chunk {start_event}-{end_event}: incomplete objects {incomplete}")
    tmp_of = {str(f): t for t, f in pending}
    outs = {str(f): {"size": tmp_of[str(f)].stat().st_size, "sha256": _sha256(tmp_of[str(f)])} for f in outputs}
    # promotion under a journal (utils/promotion_journal.py): an existing final shard (an explicitly replaced
    # generation) is moved to <journal dir>/replaced/, the previous manifest copied there, then one rename per new
    # shard and the manifest last. A kill in between leaves a "started" journal; promotion_journal.recover (run by
    # v23_control.py reconcile) restores the previous generation with its manifest.
    man = {"start_event": start_event, "end_event": end_event, "runs": [start_run, end_run], "objects": declared_objects,
           "status": "ok", "incomplete": [], "inputs": inputs, "attempt_token": token,
           "promotion_journal": str(journal_dir / pj.JOURNAL), "outputs": outs}
    if completion or "particles_completed" in objects:
        man["truth_completion"] = {"base_dir": str(truth_base_dir), "added": completion,
                                   "added_rows": sum(len(v) for v in completion.values())}
    replacing = any(final.exists() for _, final in pending)
    man["replaced_backup"] = str(journal_dir / "replaced") if replacing else None

    def write_manifest():
        if manifest_path is not None:
            _write_manifest(manifest_path, token, man)

    if manifest_path is None and not attempt_env and not replacing:
        for tmp_f, final in pending:  # standalone first write (docker pipeline): nothing to recover
            os.replace(tmp_f, final)
    else:
        pj.promote(pending, manifest_path, write_manifest, journal_dir, _hook=_PROMOTION_HOOK)
    logger.info("chunk %d-%d done in %.1fs", start_event, end_event, time.time() - t0)


def _write_manifest(manifest_path: Path, token: str, man: dict) -> None:
    import json
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_name(f".{manifest_path.name}.{token}.tmp")
    tmp.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, manifest_path)


def discover_run_dirs(runs_dir: Path, max_run: int | None) -> list[Path]:
    """Return run dirs indexed by run number, asserting the numbering is dense.

    Global event numbering multiplies by the run's position in this list, so a
    gap here would silently offset every downstream event id.
    """
    numbered = sorted(
        (int(p.name), p) for p in runs_dir.iterdir() if p.is_dir() and p.name.isdigit()
    )
    if max_run is not None:
        numbered = [(n, p) for n, p in numbered if n <= max_run]
    if not numbered:
        raise SystemExit(f"no numbered run directories under {runs_dir}")
    for expected_idx, (n, _) in enumerate(numbered):
        if n != expected_idx:
            raise SystemExit(
                f"run directories are not dense from 0: position {expected_idx} holds run {n}. "
                "Global event numbering assumes run N sits at index N; refusing to guess."
            )
    return [p for _, p in numbered]


def main() -> None:
    keep_freed_memory()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to YAML configuration file")
    parser.add_argument("--chunk-index", type=int, default=None,
                        help="Process exactly this chunk (for distributed runs)")
    parser.add_argument("--output", "-o", default=None, help="Override output_base_dir")
    parser.add_argument("--output-subdir", default=None, help="Ignored; accepted for run_stage compatibility")
    parser.add_argument("--seed", default=None, help="Ignored; accepted for run_stage compatibility")
    parser.add_argument("--run-size", type=int, default=None, help="Override run_size (events per run)")
    parser.add_argument("--chunk-size", type=int, default=None, help="Override chunk_size (events per output file)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    with open(args.config) as f:
        config = yaml.safe_load(f)

    campaign = config["campaign"]
    dataset = config["dataset"]
    version = config["version"]
    run_size = int(args.run_size if args.run_size is not None else config["run_size"])
    chunk_size = int(args.chunk_size if args.chunk_size is not None else config["chunk_size"])
    objects = list(config.get("objects", list(OBJECT_LAYOUT)))
    row_group_size = config.get("row_group_size")
    compression = config.get("compression", "snappy")
    max_run = config.get("max_run")

    dataset_base = f"{campaign}/{dataset}/{version}"
    dataset_name_dot = dataset_base.replace("/", ".")
    # runs_dir / parquet_dir (optional) name the two directories directly, for layouts
    # without <base>/<campaign>/<dataset>/<version>/ (the docker pipeline). They take
    # precedence over input_base_dir, output_base_dir and --output.
    if config.get("runs_dir"):
        runs_dir = Path(config["runs_dir"])
    else:
        runs_dir = Path(config["input_base_dir"]) / campaign / dataset / version / "runs"
    if config.get("parquet_dir"):
        out_base = Path(config["parquet_dir"])
    else:
        out_base = Path(args.output or config["output_base_dir"]) / dataset_base / "parquet"

    run_dirs = discover_run_dirs(runs_dir, max_run)
    logger.info(
        "packaging %s: %d runs x %d events, chunk_size=%d, objects=%s",
        dataset_name_dot, len(run_dirs), run_size, chunk_size, objects,
    )
    logger.info("input : %s", runs_dir)
    logger.info("output: %s", out_base)

    track_covariance = bool(config.get("track_covariance", False))
    remap_particle_ids = bool(config.get("remap_particle_ids", False))
    sim_input_name = config.get("sim_input_name", "edm4hep.root")
    global VERTEX_LINKS, DROP_COLUMNS
    VERTEX_LINKS = resolve_vertex_links(config.get("vertex_links", False), run_dirs)
    DROP_COLUMNS = {k: list(v) for k, v in (config.get("drop_columns") or {}).items()}
    sort_rows = bool(config.get("sort_by_event_id", False))
    shared_hits_from_hit_ids = bool(config.get("shared_hits_from_hit_ids", False))
    if shared_hits_from_hit_ids and not track_covariance:
        # Without the ROOT join there is no n_shared_hits column to replace; the
        # computed one is appended, which changes the schema. Allowed, but say so.
        logger.warning("shared_hits_from_hit_ids without track_covariance: n_shared_hits is appended")
    logger.info("sort_by_event_id=%s shared_hits_from_hit_ids=%s", sort_rows, shared_hits_from_hit_ids)
    event_digits = int(config.get("event_digits", tt.DEFAULT_EVENT_DIGITS))
    schema_version = config.get("schema_version") or None
    table_fixes = {k: bool(config.get(k, False)) for k in ("tracker_detector_codes", "fill_hit_index", "hit_angles")}
    logger.info("event_digits=%d schema_version=%s %s", event_digits, schema_version, table_fixes)

    release_events = config.get("release_events")
    version_dir = out_base.parent

    def manifest_for(start_event):
        if not config.get("chunk_manifest", bool(release_events)):
            return None
        return version_dir / "provenance" / "package_parquet" / f"chunk{start_event // chunk_size}_inputs.json"

    def process(start_event, end_event, start_run, start_local, end_run, end_local):
        package_chunk(
            start_event=start_event, end_event=end_event,
            start_run=start_run, start_local=start_local,
            end_run=end_run, end_local=end_local,
            run_dirs=run_dirs, run_size=run_size, objects=objects,
            out_base=out_base, dataset_name_dot=dataset_name_dot,
            row_group_size=row_group_size, compression=compression,
            track_covariance=track_covariance,
            remap_particle_ids=remap_particle_ids,
            sim_input_name=sim_input_name,
            sort_rows=sort_rows,
            shared_hits_from_hit_ids=shared_hits_from_hit_ids,
            manifest_path=manifest_for(start_event),
            vertex_truth_dir=Path(config["vertex_truth_dir"]) if config.get("vertex_truth_dir") else None,
            strict_joins=bool(config.get("strict_joins", False)),
            truth_base_dir=Path((config.get("truth_completion") or {})["base_dir"])
            if (config.get("truth_completion") or {}).get("base_dir") else None,
            event_digits=event_digits, schema_version=schema_version, **table_fixes,
        )

    if release_events:
        # The release, not the discovered run dirs, defines the chunks (v23: PU200 0-99,999 in
        # 1000 chunks; run 1562 contributes entries 0-31 only). Every chunk needs all its input runs.
        release_events = int(release_events)
        if len(run_dirs) * run_size < release_events:
            raise SystemExit(f"{len(run_dirs)} runs x {run_size} < release_events {release_events}")
        indices = [args.chunk_index] if args.chunk_index is not None else \
            range((release_events + chunk_size - 1) // chunk_size)
        for ci in indices:
            start_event, end_event = release_chunk_window(ci, chunk_size, release_events)
            process(start_event, end_event, start_event // run_size, start_event % run_size,
                    end_event // run_size, end_event % run_size)
        return

    iterate_and_process_chunks(
        run_dirs=run_dirs,
        run_size=run_size,
        chunk_size=chunk_size,
        config=config,
        chunk_index=args.chunk_index,
        process_chunk_fn=process,
    )


if __name__ == "__main__":
    main()
