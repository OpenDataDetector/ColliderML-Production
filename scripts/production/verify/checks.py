"""Checks on a packaged v23 candidate (and on native run dirs where named). Each returns vlib.Result.

Rules implemented here are written from VERIFICATION_PLAN_v3_1 Part II and PILOT_PLAN_v2 section 5, not from
the production code: the shared-hit count, the event order, the id joins and the covariance tests are
recomputed independently.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from vlib import (ANGLE_COLUMNS, C_MM_PER_NS, EVENT_DIGITS, FNAME, FOOTER_EXEMPT_CARRIED, GROUP, HIT_INDEX_UNSET, INVALID_ID, Result,
                  TRACKER_DETECTOR_RELEASE1, TRACKER_DETECTOR_V22, by_event, event_ids, index_events, read, read_object, sha256,
                  geometry_file, shard_name, shards, window_of, object_dir)

COV5 = ["d0", "z0", "phi", "theta", "qop"]


# ----------------------------------------------------------------------------------------------- II.1
def inventory(cand, objects, first_event, last_event, chunk_size, prefix, object_spec=None) -> Result:
    """Exactly one canonically named shard per object per window; no dotfiles, no dangling links.
    object_spec {obj: (prefix, first, last, chunk)} overrides the defaults per object (carried parent shards
    keep their parent's name and windows; windows are the chunk-aligned ones covering [first, last]).
    Every shard named after the release (a produced object, or a carried one linked under the release prefix)
    must carry the zero-padded event range (vlib.EVENT_DIGITS digits, events0000000-0000999): the unpadded name
    of v22 and earlier is non-canonical. Only a carried shard read under its parent's own prefix keeps its name."""
    spec = object_spec or {}
    r = Result("inventory", thresholds={"chunk_size": chunk_size, "events": [first_event, last_event],
                                        "prefix": prefix, "object_spec": {k: (v if isinstance(v, dict) else list(v))
                                                                          for k, v in spec.items()}})
    for obj in objects:
        sp = spec.get(obj, (prefix, first_event, last_event, chunk_size))
        if isinstance(sp, dict):
            # exact physical windows of the carried shards (chunk_verify.chunk_view: frozen names, tiling checked)
            pfx, windows = sp["prefix"], [tuple(w) for w in sp["windows"]]
        else:
            pfx, a0, a1, ch = sp[:4]
            clip = sp[4] if len(sp) > 4 else None    # last event of the release: the final carried shard ends there
        if isinstance(sp, dict):
            pass
        elif obj in spec:
            windows = [(w, w + ch - 1 if clip is None else min(w + ch - 1, clip)) for w in range(a0 - a0 % ch, a1 + 1, ch)]
        else:
            windows = [(w, min(w + ch, a1 + 1) - 1) for w in range(a0, a1 + 1, ch)]
        r.expected += len(windows)
        d = object_dir(cand, obj)
        names = sorted(os.listdir(d)) if d.is_dir() else []
        got = {}
        for n in names:
            p = d / n
            if n.startswith("."):
                r.fail(f"{obj}: dotfile {n}")
                continue
            if p.is_symlink() and not p.exists():
                r.fail(f"{obj}: dangling link {n}")
            m = FNAME.match(n)
            if not m or m["obj"] != obj or m["group"] != GROUP[obj] or m["prefix"] != pfx:
                r.fail(f"{obj}: non-canonical file {n}")
                continue
            if (obj not in spec or pfx == prefix) and n != shard_name(pfx, obj, int(m["a"]), int(m["b"])):
                r.fail(f"{obj}: non-canonical file {n} (event range not zero-padded to {EVENT_DIGITS} digits)")
                continue
            got.setdefault((int(m["a"]), int(m["b"])), []).append(n)
        for w in windows:
            r.examined += 1
            if len(got.get(w, [])) != 1:
                r.fail(f"{obj}: window {w} has {len(got.get(w, []))} files")
        for w in set(got) - set(windows):
            r.fail(f"{obj}: unexpected window {w}")
    return r


# ----------------------------------------------------------------------------------------------- II.2
def event_identity(cand, objects, first_event, last_event, expected_events=None, object_spec=None) -> Result:
    """Every expected event_id exactly once per object, inside its file's window, strictly ascending (int64).
    expected_events replaces the contiguous range; events outside the expected set are allowed only for
    objects in object_spec (carried parent shards), and never duplicated."""
    exp = np.array(sorted(expected_events), dtype=np.int64) if expected_events is not None else \
        np.arange(first_event, last_event + 1, dtype=np.int64)
    spec = object_spec or {}
    r = Result("event_identity", expected=len(objects) * len(exp))
    for obj in objects:
        evs, prev = [], None
        for f in shards(cand, obj):
            try:
                ev = event_ids(read(f, ["event_id"]).column("event_id"))
            except ValueError as e:        # r9 H12: an id that is not a stored integer is never cast
                r.fail(f"{obj}: {f.name}: {e}")
                continue
            w = window_of(f)
            if w and len(ev) and (ev.min() < w[0] or ev.max() > w[1]):
                r.fail(f"{obj}: {f.name} has event ids outside its window")
            if len(ev) > 1 and not np.all(np.diff(ev) > 0):
                r.fail(f"{obj}: {f.name} not strictly ascending")
            if prev is not None and len(ev) and ev[0] <= prev:
                r.fail(f"{obj}: {f.name} starts at {ev[0]} after {prev}")
            if len(ev):
                prev = ev[-1]
            evs.append(ev)
        allev = np.concatenate(evs) if evs else np.zeros(0, dtype=np.int64)
        u, c = np.unique(allev, return_counts=True)
        if (c > 1).any():
            r.fail(f"{obj}: {int((c > 1).sum())} duplicated event ids")
        extra = np.setdiff1d(u, exp)
        if len(extra) and obj not in spec:
            r.fail(f"{obj}: {len(extra)} event ids outside the expected set, e.g. {extra[:3].tolist()}")
        missing = np.setdiff1d(exp, u)
        r.examined += len(exp)
        if len(missing):
            r.fail(f"{obj}: {len(missing)} expected events missing, e.g. {missing[:3].tolist()}")
            r.failed += len(missing) - 1
    return r


# ----------------------------------------------------------------------------------------------- schema
_CONTRACT_STEM = re.compile(r"[A-Za-z0-9_]+")


def schema(cand, objects, contract_dir, contract_names=None, carried=()) -> Result:
    """Footer of every shard equal to the frozen contract: names, order, types, nullability.
    contract_names maps an object to its contract file stem (e.g. particles -> particles_pu200).
    Footer metadata: schema_version equal to the contract's and table equal to <group>/<object>, on every
    shard. The one exception is a carried object named in vlib.FOOTER_EXEMPT_CARRIED (links to parent files);
    it is recorded in the thresholds with its reason. A carried object not named there needs the footer."""
    exempt = {o: FOOTER_EXEMPT_CARRIED[o] for o in carried if o in FOOTER_EXEMPT_CARRIED and o in objects}
    r = Result("schema", thresholds={"carried": sorted(carried), "footer_exempt": exempt})
    names = contract_names or {}
    read_ = r.info.setdefault("contracts_read", {})
    for obj in objects:
        stem = str(names.get(obj, obj))
        # r9 H8: a contract is a bare file stem of the contracts directory, never a path; the bytes parsed are the
        # bytes hashed into info["contracts_read"] (file name -> sha256), which the controller binds
        if not _CONTRACT_STEM.fullmatch(stem):
            r.expected += 1
            r.examined += 1
            r.fail(f"{obj}: contract {stem!r} is not a bare contract name of {contract_dir}")
            continue
        cpath = Path(contract_dir) / f"{stem}.json"
        if not cpath.exists():
            r.skipped += 1
            r.details.append(f"{obj}: no contract")
            continue
        raw = cpath.read_bytes()
        read_[cpath.name] = hashlib.sha256(raw).hexdigest()
        cdoc = json.loads(raw)
        contract = cdoc["fields"]
        r.thresholds.setdefault("schema_version", {})[obj] = None if obj in exempt else cdoc.get("schema_version")
        for f in shards(cand, obj):
            r.expected += 1
            r.examined += 1
            s = pq.read_schema(f)
            got = [(fld.name, str(fld.type), fld.nullable) for fld in s]
            want = [(c["name"], c["type"], c.get("nullable", True)) for c in contract]
            if got != want:
                gn, wn = [g[0] for g in got], [w[0] for w in want]
                diff = [f"missing {x}" for x in wn if x not in gn] + [f"extra {x}" for x in gn if x not in wn]
                diff += [f"{g} != {w}" for g, w in zip(got, want) if g[0] == w[0] and g != w]
                r.fail(f"{obj}: {f.name}: {diff[:5] or 'field order differs'}")
                continue
            if obj in exempt:
                continue
            meta = {k.decode(): v.decode() for k, v in (s.metadata or {}).items()}
            want_meta = {"schema_version": cdoc.get("schema_version"), "table": f"{GROUP[obj]}/{obj}"}
            if want_meta["schema_version"] is None:
                r.fail(f"{obj}: contract {cpath.name} has no schema_version")
            elif any(meta.get(k) != v for k, v in want_meta.items()):
                r.fail(f"{obj}: {f.name}: footer metadata {({k: meta.get(k) for k in want_meta})} != {want_meta}")
            elif cdoc.get("dropped_columns") is not None:
                # a dropped column is absent from the fields (checked above) and named in the footer
                try:
                    got_dropped = sorted(json.loads(meta.get("dropped_columns", "null")) or {})
                except ValueError:
                    got_dropped = None
                if got_dropped != sorted(cdoc["dropped_columns"]):
                    r.fail(f"{obj}: {f.name}: footer dropped_columns {got_dropped} != {sorted(cdoc['dropped_columns'])}")
    return r


# ----------------------------------------------------------------------------------------------- II.5
def _event_tables(cand, objects, columns):
    """{obj: (table, {event: row})} over ALL shards of each object; relations are joined on event ids, not on
    file windows, so carried parent shards with other windows join correctly."""
    out = {}
    for o in objects:
        t = read_object(cand, o, columns.get(o))
        idx, dups = index_events(t)
        out[o] = (t, idx, dups)
    return out


LINK_COLS = {
    "tracker_hits": ["event_id", "particle_ids", "simhit_ids"],
    "tracker_simhits": ["event_id", "particle_id"],
    "particles": ["event_id", "particle_id"],
    "tracks": ["event_id", "hit_ids", "hit_outlier", "track_id", "majority_particle_id"],
    "truth_tracks": ["event_id", "hit_ids", "hit_outlier", "track_id", "majority_particle_id"],
    "pfos": ["event_id", "pfo_id", "track_ids", "cluster_ids"],
    "calo_clusters": ["event_id", "cluster_id", "cell_ids"],
    "calo_cells": ["event_id", "cell_id", "contrib_particle_ids", "contrib_energies"],
    "vertices": ["event_id", "vertex_id", "track_ids"],
    "generator_particles": ["event_id", "particle_id", "daughter_ids"],
}


def links(cand, expected_events, objects=None) -> Result:
    """Per expected event, joined on event_id across shards: every listed object has the event (coverage);
    hit ids in range, no repeats within a track, per-track lists of equal length, hit_ids/hit_outlier nesting
    equal, local keys 0..N-1, particle ids of hits, simhits, track majorities and calo contributions resolvable
    in truth/particles, simhit ids in range, PFO track and cluster indices in range and unrepeated, cluster
    cells exist, calo contribution lists of equal length with positive energies and no repeated particle,
    generator daughters either generator rows or truth particles, vertex ids 0..N-1. Unit = (event, object)."""
    r = Result("links")
    objs = [o for o in (objects or LINK_COLS) if shards(cand, o)]
    if objects:
        for o in objects:
            if o not in objs:
                r.expected += 1
                r.fail(f"{o}: no shards")
    if not objs:
        r.expected += 1
        r.fail("no objects found")
        return r
    T = _event_tables(cand, objs, LINK_COLS)
    for o in objs:
        if T[o][2]:
            r.fail(f"{o}: duplicated event ids {T[o][2][:3]} (joined on the first row)")
    for e in sorted(int(x) for x in expected_events):
        g = {}
        for o in objs:
            r.expected += 1
            t, idx, _ = T[o]
            if e not in idx:
                r.fail(f"event {e}: missing in {o}")
                continue
            r.examined += 1
            g[o] = {c: t.column(c)[idx[e]].as_py() for c in LINK_COLS[o]}
        pids = set(g["particles"]["particle_id"]) if "particles" in g else None
        nh = len(g["tracker_hits"]["particle_ids"]) if "tracker_hits" in g else None
        if "tracker_hits" in g:
            h = g["tracker_hits"]
            if pids is not None:
                bad = [p for ps in h["particle_ids"] for p in ps if p not in pids or p == 0]
                if bad:
                    r.fail(f"event {e}: tracker_hits particle ids not in truth/particles: {bad[:3]}")
            if "tracker_simhits" in g:
                ns = len(g["tracker_simhits"]["particle_id"])
                bad = [s for ss in h["simhit_ids"] for s in ss if s >= ns]
                if bad:
                    r.fail(f"event {e}: simhit ids out of range ({ns}): {bad[:3]}")
        if "tracker_simhits" in g and pids is not None:
            bad = [p for p in g["tracker_simhits"]["particle_id"] if p not in pids]
            if bad:
                r.fail(f"event {e}: simhit particle ids not in truth/particles: {bad[:3]}")
        for tobj in ("tracks", "truth_tracks"):
            if tobj not in g:
                continue
            t = g[tobj]
            if t["track_id"] != list(range(len(t["track_id"]))):
                r.fail(f"event {e}: {tobj}.track_id not 0..N-1")
            if len({len(t["hit_ids"]), len(t["hit_outlier"]), len(t["track_id"]), len(t["majority_particle_id"])}) != 1:
                r.fail(f"event {e}: {tobj} per-track lists of different length")
            elif any(len(a) != len(b) for a, b in zip(t["hit_ids"], t["hit_outlier"])):
                r.fail(f"event {e}: {tobj} hit_ids / hit_outlier nesting differs")
            for k, hs in enumerate(t["hit_ids"]):
                if not hs:
                    r.fail(f"event {e}: {tobj} track {k} has no hits")
                if len(set(hs)) != len(hs):
                    r.fail(f"event {e}: {tobj} track {k} repeats a hit")
                if nh is not None and any(x >= nh for x in hs):
                    r.fail(f"event {e}: {tobj} track {k} hit id out of range ({nh})")
            if pids is not None:
                bad = [m for m in t["majority_particle_id"] if m not in pids and m != int(INVALID_ID)]
                if bad:
                    r.fail(f"event {e}: {tobj} majority ids not in truth/particles: {bad[:3]}")
        if "pfos" in g:
            p = g["pfos"]
            if p["pfo_id"] != list(range(len(p["pfo_id"]))):
                r.fail(f"event {e}: pfo_id not 0..N-1")
            ntr = len(g["tracks"]["track_id"]) if "tracks" in g else None
            ncl = len(g["calo_clusters"]["cluster_id"]) if "calo_clusters" in g else None
            if ntr is not None and any(x >= ntr for xs in p["track_ids"] for x in xs):
                r.fail(f"event {e}: pfo track index out of range ({ntr})")
            if ncl is not None and any(x >= ncl for xs in p["cluster_ids"] for x in xs):
                r.fail(f"event {e}: pfo cluster index out of range ({ncl})")
            if any(len(set(xs)) != len(xs) for xs in p["track_ids"] + p["cluster_ids"]):
                r.fail(f"event {e}: pfo repeats a track or cluster")
        if "calo_clusters" in g:
            c = g["calo_clusters"]
            if c["cluster_id"] != list(range(len(c["cluster_id"]))):
                r.fail(f"event {e}: cluster_id not 0..N-1")
            if "calo_cells" in g:
                cells = set(g["calo_cells"]["cell_id"])
                bad = [x for xs in c["cell_ids"] for x in xs if x not in cells]
                if bad:
                    r.fail(f"event {e}: cluster cells not in calo_cells: {bad[:3]}")
        if "calo_cells" in g:
            cc = g["calo_cells"]
            if len(cc["contrib_particle_ids"]) != len(cc["contrib_energies"]) or any(
                    len(a) != len(b) for a, b in zip(cc["contrib_particle_ids"], cc["contrib_energies"])):
                r.fail(f"event {e}: calo contribution lists of different length")
            if any(x <= 0 for xs in cc["contrib_energies"] for x in xs):
                r.fail(f"event {e}: non-positive calo contribution energy")
            if any(len(set(xs)) != len(xs) for xs in cc["contrib_particle_ids"]):
                r.fail(f"event {e}: a particle contributes twice to one cell")
            if pids is not None:
                bad = [x for xs in cc["contrib_particle_ids"] for x in xs if x not in pids]
                if bad:
                    r.fail(f"event {e}: calo contributors not in truth/particles: {bad[:3]}")
        if "generator_particles" in g and pids is not None:
            gp = g["generator_particles"]
            gen = set(gp["particle_id"])
            bad = [d for ds in gp["daughter_ids"] for d in ds if d >= 0 and d not in gen and d not in pids]
            if bad:
                r.fail(f"event {e}: generator daughters neither generator rows nor truth particles: {bad[:3]}")
        if "vertices" in g:
            v = g["vertices"]
            if v["vertex_id"] != list(range(len(v["vertex_id"]))):
                r.fail(f"event {e}: vertex_id not 0..N-1")
            if "track_ids" in v and "tracks" in g:
                ntr = len(g["tracks"]["track_id"])
                if any(x >= ntr for xs in v["track_ids"] for x in xs):
                    r.fail(f"event {e}: vertex track id out of range ({ntr})")
    return r


def pfo_track_kinematics(cand, tol=0.05, min_frac=0.999) -> Result:
    """v3.1 II.5: charged PFOs with exactly one track and no cluster have |p_pfo - p_track|/p_track < tol in
    >= min_frac of such PFOs (joined on event_id). Catches a wrong-but-in-range PFO->track edge between tracks
    of different momentum; equal-momentum swaps need P11 (Pandora ObjectIDs and hit membership)."""
    r = Result("pfo_track_kinematics", thresholds={"tol": tol, "min_frac": min_frac})
    T = _event_tables(cand, ["pfos", "tracks"], {"pfos": ["event_id", "px", "py", "pz", "track_ids", "cluster_ids"],
                                                 "tracks": ["event_id", "qop"]})
    ptab, pidx, d1 = T["pfos"]
    ttab, tidx, d2 = T["tracks"]
    if d1 or d2:
        r.fail(f"duplicated event ids in pfos {d1[:3]} or tracks {d2[:3]}")
    good = total = 0
    for e, i in sorted(pidx.items()):
        if e not in tidx:
            r.fail(f"event {e}: pfos without a tracks row")
            continue
        p = {c: ptab.column(c)[i].as_py() for c in ("px", "py", "pz", "track_ids", "cluster_ids")}
        qop = ttab.column("qop")[tidx[e]].as_py()
        for px, py, pz, tids, cids in zip(p["px"], p["py"], p["pz"], p["track_ids"], p["cluster_ids"]):
            if len(tids) == 1 and not cids:
                total += 1
                if tids[0] >= len(qop):
                    r.fail(f"event {e}: pfo track index {tids[0]} out of range ({len(qop)})")
                    continue
                pt = abs(1.0 / qop[tids[0]])
                good += abs(np.sqrt(px * px + py * py + pz * pz) - pt) / pt < tol
    r.expected = r.examined = 1
    if total == 0:
        r.fail("no one-track charged PFOs to test")
    elif good / total < min_frac:
        r.fail(f"{good}/{total} one-track PFOs match their track momentum")
    r.info = {"good": int(good), "total": int(total)}
    return r


# ----------------------------------------------------------------------------------------------- P8
def shared_hits(cand, objects=("tracks",), max_shared=2) -> Result:
    """Independent recount: for each track, distinct non-outlier hit ids that are non-outlier hits of another
    track of the same collection and event. Packaged column must match exactly; CKF tracks <= max_shared."""
    r = Result("shared_hits", thresholds={"max_shared_tracks": max_shared})
    for obj in objects:
        for f in shards(cand, obj):
            t = read(f, ["event_id", "hit_ids", "hit_outlier", "n_shared_hits"])
            for i in range(t.num_rows):
                r.expected += 1; r.examined += 1
                hits, outl, got = (t.column(c)[i].as_py() for c in ("hit_ids", "hit_outlier", "n_shared_hits"))
                meas = [{h for h, o in zip(hs, os_) if not o} for hs, os_ in zip(hits, outl)]
                owners = {}
                for k, m in enumerate(meas):
                    for h in m:
                        owners[h] = owners.get(h, 0) + 1
                want = [sum(1 for h in m if owners[h] >= 2) for m in meas]
                if got != want:
                    r.fail(f"{obj} event {t.column('event_id')[i].as_py()}: n_shared_hits differs at "
                           f"{[k for k, (a, b) in enumerate(zip(got, want)) if a != b][:5]}")
                if obj == "tracks" and want and max(want) > max_shared:
                    r.fail(f"{obj} event {t.column('event_id')[i].as_py()}: {max(want)} shared hits > {max_shared}")
    return r


# ----------------------------------------------------------------------------------------------- II.3
def track_numeric(cand, objects=("tracks", "truth_tracks"), psd_rtol=1e-6) -> Result:
    """Per event: every per-track list has the same length; parameters, t, covariance and chi2 finite;
    ndf > 0; diagonal variances > 0; 5x5 covariance PSD (smallest eigenvalue of the unit-diagonal matrix
    >= -psd_rtol * largest)."""
    r = Result("track_numeric", thresholds={"psd_rtol": psd_rtol})
    names = [f"cov_{a}_{b}" for i, a in enumerate(COV5) for b in COV5[i:]]
    cols = COV5 + ["t"] + names + ["chi2", "ndf"]
    for obj in objects:
        for f in shards(cand, obj):
            t = read(f, ["event_id"] + cols)
            r.expected += 1; r.examined += 1
            lens = np.stack([pc.list_value_length(t.column(c)).to_numpy(zero_copy_only=False) for c in cols])
            if not (lens == lens[0]).all():
                r.fail(f"{obj} {f.name}: per-track lists of different length in {int((lens != lens[0]).any(axis=0).sum())} events")
                continue
            flat = {c: pc.list_flatten(t.column(c)).to_numpy(zero_copy_only=False).astype(np.float64) for c in cols}
            n = len(flat["d0"])
            bad = ~np.isfinite(np.stack([flat[c] for c in COV5 + ["t"] + names + ["chi2"]])).all(axis=0)
            if bad.any():
                r.fail(f"{obj} {f.name}: {bad.sum()} tracks with non-finite parameters, t, covariance or chi2")
            if (flat["ndf"] <= 0).any():
                r.fail(f"{obj} {f.name}: {(flat['ndf'] <= 0).sum()} tracks with ndf <= 0")
            M = np.zeros((n, 5, 5))
            for i, a in enumerate(COV5):
                for j in range(i, 5):
                    v = flat[f"cov_{a}_{COV5[j]}"]
                    M[:, i, j] = v
                    M[:, j, i] = v
            diag = np.einsum("nii->ni", M)
            if (diag <= 0).any():
                r.fail(f"{obj} {f.name}: {(diag <= 0).any(axis=1).sum()} tracks with a non-positive variance")
            ok = np.isfinite(M).all(axis=(1, 2)) & (diag > 0).all(axis=1)
            if ok.any():
                d = np.sqrt(diag[ok])
                ev = np.linalg.eigvalsh(M[ok] / d[:, :, None] / d[:, None, :])
                neg = ev[:, 0] < -psd_rtol * ev[:, -1]
                if neg.any():
                    r.fail(f"{obj} {f.name}: {neg.sum()} tracks with a non-PSD covariance")
    return r


def _ulps32(a, b):
    """Distance in float32 units in the last place."""
    a32 = np.ascontiguousarray(np.asarray(a, np.float32)); b32 = np.ascontiguousarray(np.asarray(b, np.float32))
    ia = a32.view(np.int32).astype(np.int64); ib = b32.view(np.int32).astype(np.int64)
    ia = np.where(ia < 0, -2**31 - ia, ia); ib = np.where(ib < 0, -2**31 - ib, ib)
    return np.abs(ia - ib)


def time_units(native_run, cand, run, run_size, max_ulp=2, zero_sentinel=None) -> Result:
    """Packaged times = float32(native / c), variances = float32(native / c^2) within max_ulp, for every
    event of one native run (a wrong run offset finds no events and fails). zero_sentinel lists
    'object.column' entries that must be exactly 0 in both (P-D3, tracker_hits time and var_time)."""
    spec = {"tracker_simhits": {"true_time": 1}, "tracks": {"t": 1}, "truth_tracks": {"t": 1}}
    zs = set(zero_sentinel or ())
    r = Result("time_units", thresholds={"max_ulp": max_ulp, "zero_sentinel": sorted(zs)})
    for obj, cols in spec.items():
        if not shards(native_run, obj) or not shards(cand, obj):
            r.expected += 1
            r.fail(f"{obj}: missing in native run or candidate")
            continue
        nat = read_object(native_run, obj, ["event_id"] + list(cols))
        pk = read_object(cand, obj, ["event_id"] + list(cols))
        ni, pi = by_event(nat), by_event(pk)
        for e_loc, i in ni.items():
            e = e_loc + run * run_size
            r.expected += 1
            if e not in pi:
                r.fail(f"{obj}: event {e} (run {run} local {e_loc}) missing in the candidate")
                continue
            r.examined += 1
            for c, power in cols.items():
                a = np.asarray(nat.column(c)[i].as_py(), dtype=np.float64)
                b = np.asarray(pk.column(c)[pi[e]].as_py(), dtype=np.float64)
                if f"{obj}.{c}" in zs and (a.any() or b.any()):
                    r.fail(f"{obj}.{c} event {e}: non-zero value where the no-time sentinel 0 is required")
                    break
                if a.shape != b.shape or (len(a) and _ulps32(a / C_MM_PER_NS ** power, b).max() > max_ulp):
                    r.fail(f"{obj}.{c} event {e}: packaged != native / c^{power} within {max_ulp} ulp")
                    break
    return r


# ----------------------------------------------------------------------------------------------- P14
def vertices_content(cand, d7_counted=frozenset()) -> Result:
    """reco/vertices: n_tracks >= 1, positive spatial variances, PSD 3x3, classification in 0..3, class-0
    sentinels (truth ids -1, ratio and contamination NaN), class > 0 truth_vertex_primary among the event's
    truth/particles vertex_primary values. d7_counted {(event, vertex)}: finite non-PSD covariances counted by
    chunk_verify.track_numeric_d6 under the D7 rule (each holds a counted defective track); reported in info, not
    failed. A non-finite covariance always fails."""
    r = Result("vertices_content")
    r.info["d7_counted"] = []
    vt = read_object(cand, "vertices")
    try:
        pt = read_object(cand, "particles", ["event_id", "vertex_primary"])
        pidx = by_event(pt)
    except FileNotFoundError:
        pt, pidx = None, {}
    for i in range(vt.num_rows):
        r.expected += 1; r.examined += 1
        v = {c: vt.column(c)[i].as_py() for c in vt.column_names}
        e = v["event_id"]
        n = len(v["vertex_id"])
        vp = set(pt.column("vertex_primary")[pidx[e]].as_py()) if pt is not None and e in pidx else None   # once per event
        if any(len(v[c]) != n for c in v if c != "event_id"):
            r.fail(f"event {e}: per-vertex lists of different length")
            continue
        for k in range(n):
            cov = np.array([[v["cov_xx"][k], v["cov_xy"][k], v["cov_xz"][k]],
                            [v["cov_xy"][k], v["cov_yy"][k], v["cov_yz"][k]],
                            [v["cov_xz"][k], v["cov_yz"][k], v["cov_zz"][k]]], dtype=np.float64)
            if v["n_tracks"][k] < 1:
                r.fail(f"event {e} vertex {k}: n_tracks {v['n_tracks'][k]}")
            if not np.isfinite(cov).all():
                r.fail(f"event {e} vertex {k}: non-finite covariance")
            elif (int(e), k) in d7_counted:
                r.info["d7_counted"].append([int(e), k])
            elif (np.diag(cov) <= 0).any():
                r.fail(f"event {e} vertex {k}: non-positive or non-finite variance")
            else:
                d = np.sqrt(np.diag(cov))
                ev = np.linalg.eigvalsh(cov / d[:, None] / d[None, :])
                if ev[0] < -1e-6 * ev[-1]:
                    r.fail(f"event {e} vertex {k}: covariance not PSD")
            if "track_ids" in v:
                ids, ws = v["track_ids"][k], v["track_weights"][k]
                if len(ids) != len(ws) or len(set(ids)) != len(ids):
                    r.fail(f"event {e} vertex {k}: track_ids/track_weights inconsistent or repeated")
                elif any(not (0.0 <= w <= 1.0) for w in ws if w == w):
                    r.fail(f"event {e} vertex {k}: track weight outside [0, 1]")
                elif sum(w > 0.1 for w in ws) != v["n_tracks"][k] and not any(abs(w - 0.1) < 1e-6 for w in ws):
                    # ROOT rule: weight > minTrkWeight (0.1); a weight within float32 rounding of 0.1 is decided by
                    # the double-precision source check (vertex_links_vs_source)
                    r.fail(f"event {e} vertex {k}: n_tracks {v['n_tracks'][k]} != tracks with weight > 0.1 "
                           f"({sum(w > 0.1 for w in ws)})")
                ti, dz = v["truth_interaction"][k], v["truth_interaction_dz"][k]
                if (ti == -1) != (dz != dz):
                    r.fail(f"event {e} vertex {k}: truth_interaction {ti} and dz {dz} inconsistent")
                elif ti != -1 and abs(dz) > 0.1 + 1e-6:
                    r.fail(f"event {e} vertex {k}: truth link beyond the 0.1 mm gate ({dz})")
                elif ti != -1 and vp is not None and ti not in vp:
                    r.fail(f"event {e} vertex {k}: truth_interaction {ti} not in particles")
            cls = v["classification"][k]
            if cls not in (0, 1, 2, 3):
                r.fail(f"event {e} vertex {k}: classification {cls}")
            if cls == 0:
                if v["truth_vertex_primary"][k] != -1 or v["truth_vertex_secondary"][k] != -1 or not (
                        np.isnan(v["truth_match_ratio"][k]) and np.isnan(v["contamination"][k])):
                    r.fail(f"event {e} vertex {k}: class 0 without the -1/NaN sentinels")
            elif pt is not None and e in pidx:
                if v["truth_vertex_primary"][k] not in vp:
                    r.fail(f"event {e} vertex {k}: truth_vertex_primary {v['truth_vertex_primary'][k]} not in particles")
    return r


# ----------------------------------------------------------------------------------------------- P3
def _same(x, y) -> bool:
    """Exact equality of decoded values, NaN equal to NaN, None only equal to None (null masks compared)."""
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(_same(a, b) for a, b in zip(x, y))
    if isinstance(x, float) and isinstance(y, float):
        return x == y or (x != x and y != y)
    return type(x) is type(y) and x == y


# Columns v23 writes differently from v22 on purpose, named one by one (Daniel 2026-12-06, decision 5a): the
# native `detector` of the two tracker tables. Such a column is not skipped: the candidate must hold the Release 1
# code of each hit's volume_id and the reference the v22 code of the same volume (volume_id itself is compared
# like every other column). Every column not named here must be identical.
V23_RECODED_VS_V22 = {"tracker_hits": ("detector",), "tracker_simhits": ("detector",)}


def _recoded_detector_ok(ref_row: dict, cand_row: dict) -> bool:
    try:
        return (cand_row["detector"] == [TRACKER_DETECTOR_RELEASE1[v] for v in cand_row["volume_id"]]
                and ref_row["detector"] == [TRACKER_DETECTOR_V22[v] for v in ref_row["volume_id"]])
    except (KeyError, TypeError):
        return False


_RECODE_RULES = {"detector": _recoded_detector_ok}

# Columns of v22 that v23 does not hold, named one by one (Daniel 2026-12-06, D15 and D16). Such a column is not
# skipped: it must be absent from the candidate and satisfy its rule in the reference (0 for every PFO or hit, so
# nothing is lost). A reference column missing in the candidate and not named here fails as before.
#   V23_DROPPED_VS_V22         packaged tables: pfos.goodness_of_pid and the six tracker_hits angle columns;
#   V23_NATIVE_DROPPED_VS_V22  per-run tables: goodness_of_pid only. The ACTS writer of the image still writes the
#                              six angle columns (0) into the per-run tracker_hits and packaging drops them, so in
#                              a per-run comparison they are ordinary columns that must be equal.
V23_DROPPED_VS_V22 = {"pfos": ("goodness_of_pid",), "tracker_hits": ANGLE_COLUMNS}
V23_NATIVE_DROPPED_VS_V22 = {"pfos": ("goodness_of_pid",)}


def _all_zero(v) -> bool:
    return isinstance(v, list) and all(type(x) is float and x == 0.0 for x in v)


_DROP_RULES = {"goodness_of_pid": _all_zero, **{c: _all_zero for c in ANGLE_COLUMNS}}


def identity(ref_dir, cand_dir, objects, n_events=None, recoded=None, dropped=None) -> Result:
    """Native tables of two run dirs identical per event: every reference column present, same events,
    values and null masks equal. Unit = (object, event).
    recoded {object: (column, ...)} names the columns expected to differ by a known rule (V23_RECODED_VS_V22 for
    v23 against v22); they are checked against that rule on both sides.
    dropped {object: (column, ...)} names the reference columns the candidate must NOT hold (V23_DROPPED_VS_V22);
    the reference values are checked against the column's rule. A named column without a rule is an error;
    there is no way to skip a column."""
    recoded = {o: tuple(c) for o, c in (recoded or {}).items()}
    dropped = {o: tuple(c) for o, c in (dropped or {}).items()}
    r = Result("identity", thresholds={"recoded": {o: list(c) for o, c in recoded.items()},
                                       "dropped": {o: list(c) for o, c in dropped.items()}})
    for o, cols in dropped.items():
        for c in cols:
            if c not in _DROP_RULES:
                raise ValueError(f"identity: no drop rule for column {o}.{c}")
    for o, cols in recoded.items():
        for c in cols:
            if c not in _RECODE_RULES:
                raise ValueError(f"identity: no recode rule for column {o}.{c}")
    for obj in objects:
        a = read_object(ref_dir, obj)
        b = read_object(cand_dir, obj)
        ia, ib = by_event(a), by_event(b)
        evs = sorted(ia)
        if n_events is not None:
            evs = [e for e in evs if e < n_events]
        drop = dropped.get(obj, ())
        missing_cols = [c for c in a.column_names if c not in b.column_names and c not in drop]
        if missing_cols:
            r.fail(f"{obj}: columns missing in candidate: {missing_cols}")
        for c in drop:
            if c in b.column_names:
                r.fail(f"{obj}: dropped column {c} is present in the candidate")
            if c not in a.column_names:
                r.fail(f"{obj}: dropped column {c} is not in the reference")
        extra_ev = [e for e in ib if (n_events is None or e < n_events) and e not in ia]
        if extra_ev:
            r.fail(f"{obj}: extra events in candidate {extra_ev[:5]}")
        for e in evs:
            r.expected += 1
            if e not in ib:
                r.fail(f"{obj}: event {e} missing in candidate")
                continue
            r.examined += 1
            for c in a.column_names:
                if c in drop:
                    if not _DROP_RULES[c](a.column(c)[ia[e]].as_py()):
                        r.fail(f"{obj} event {e}: dropped column {c} holds information in the reference")
                        break
                    continue
                if c not in b.column_names:
                    continue
                if c in recoded.get(obj, ()):
                    need = ("detector", "volume_id")
                    if not _RECODE_RULES[c]({k: a.column(k)[ia[e]].as_py() for k in need},
                                            {k: b.column(k)[ib[e]].as_py() for k in need}):
                        r.fail(f"{obj} event {e}: column {c} is not the expected recoding")
                        break
                elif not _same(a.column(c)[ia[e]].as_py(), b.column(c)[ib[e]].as_py()):
                    r.fail(f"{obj} event {e}: column {c} differs")
                    break
    return r


# ----------------------------------------------------------------------------------------------- D16
def tracker_surfaces(version_dir, prefix, contract_dir, cand=None) -> Result:
    """The version's geometry table (vlib.geometry_file). Unit = surface, plus one unit for the file.
      * the file exists, its footer equals the tracker_surfaces contract (fields, schema_version, table
        geometry/tracker_surfaces), and (volume_id, layer_id, surface_id) is unique;
      * per surface: detector is the Release 1 code of volume_id; u, v unit and orthogonal, n = u x v (1e-6);
        thickness, pitch0, pitch1, n_cells0, n_cells1 > 0;
      * with cand: every (volume_id, layer_id, surface_id) of its tracker_hits and tracker_simhits shards is a row
        of the table, and size_loc0 <= n_cells0, size_loc1 <= n_cells1 for every hit (unit = shard)."""
    r = Result("tracker_surfaces", expected=1)
    f = geometry_file(version_dir, prefix)
    if not f.is_file():
        r.examined += 1
        r.fail(f"{f} missing")
        return r
    cdoc = json.loads((Path(contract_dir) / "tracker_surfaces.json").read_text())
    s = pq.read_schema(f)
    r.examined += 1
    got = [(x.name, str(x.type), x.nullable) for x in s]
    want = [(c["name"], c["type"], c.get("nullable", True)) for c in cdoc["fields"]]
    meta = {k.decode(): v.decode() for k, v in (s.metadata or {}).items()}
    want_meta = {"schema_version": cdoc.get("schema_version"), "table": "geometry/tracker_surfaces"}
    if got != want:
        r.fail(f"{f.name}: fields differ from the contract")
        return r
    if any(meta.get(k) != v for k, v in want_meta.items()):
        r.fail(f"{f.name}: footer metadata {({k: meta.get(k) for k in want_meta})} != {want_meta}")
    t = read(f)
    col = lambda c: t.column(c).to_numpy()
    n_s = t.num_rows
    r.expected += n_s
    r.examined += n_s
    if n_s == 0:
        r.fail(f"{f.name}: no surface")
        return r
    key = (col("volume_id").astype(np.uint64) << np.uint64(48)) | (col("layer_id").astype(np.uint64) << np.uint64(32)) \
        | col("surface_id").astype(np.uint64)
    bad = np.zeros(n_s, dtype=bool)
    uk, cnt = np.unique(key, return_counts=True)
    bad |= np.isin(key, uk[cnt > 1])
    lut = np.full(256, 255, dtype=np.int64)
    for v_, c_ in TRACKER_DETECTOR_RELEASE1.items():
        lut[v_] = c_
    bad |= (lut[col("volume_id")] != col("detector")) | (col("detector") == 255)
    u, v, n = (np.stack([col(a + x) for x in "xyz"], 1) for a in "uvn")
    with np.errstate(invalid="ignore"):
        frame = np.maximum.reduce([np.abs(np.einsum("ij,ij->i", u, v)), np.linalg.norm(np.cross(u, v) - n, axis=1),
                                   np.abs(np.linalg.norm(u, axis=1) - 1), np.abs(np.linalg.norm(v, axis=1) - 1)])
        bad |= ~(frame <= 1e-6)
        for c in ("thickness", "pitch0", "pitch1", "n_cells0", "n_cells1"):
            bad |= ~(col(c) > 0)
        bad |= ~np.isfinite(np.stack([col("cx"), col("cy"), col("cz")], 1)).all(axis=1)
    for i in np.flatnonzero(bad):
        r.fail(f"surface ({int(col('volume_id')[i])}, {int(col('layer_id')[i])}, {int(col('surface_id')[i])}): "
               "duplicated, wrong detector code, frame not orthonormal, or a non-positive size")
    if cand is not None:
        order = np.argsort(key)
        skey = key[order]
        for obj in ("tracker_hits", "tracker_simhits"):
            if not object_dir(cand, obj).is_dir():
                continue
            for sh in shards(cand, obj):
                r.expected += 1
                r.examined += 1
                h = read(sh, ["volume_id", "layer_id", "surface_id"] + (["size_loc0", "size_loc1"] if obj == "tracker_hits" else []))
                fl = lambda c: h.column(c).combine_chunks().flatten().to_numpy(zero_copy_only=False)
                hk = (fl("volume_id").astype(np.uint64) << np.uint64(48)) | (fl("layer_id").astype(np.uint64) << np.uint64(32)) \
                    | fl("surface_id").astype(np.uint64)
                pos = np.clip(np.searchsorted(skey, hk), 0, len(skey) - 1)
                miss = skey[pos] != hk
                if miss.any():
                    r.fail(f"{obj}: {sh.name}: {int(miss.sum())} hits on surfaces absent from the geometry table")
                elif obj == "tracker_hits":
                    row = order[pos]
                    over = (fl("size_loc0") > col("n_cells0")[row]) | (fl("size_loc1") > col("n_cells1")[row])
                    if over.any():
                        r.fail(f"{obj}: {sh.name}: {int(over.sum())} clusters larger than the surface's cell counts")
    return r


# ----------------------------------------------------------------------------------------------- 5a, 5b
def _flat(t, col):
    arr = t.column(col).combine_chunks()
    return arr.offsets.to_numpy(), arr.flatten()


def tracker_columns(cand, objects=("tracker_hits", "tracker_simhits")) -> Result:
    """v23 tracker-table columns (Daniel 2026-12-06, 5a and 5b). Unit = (object, event).
      * tracker_hits, tracker_simhits: detector = Release 1 code of the hit's volume_id (0-8; no 255, no other
        volume);
      * tracker_simhits: hit_index is 0..n-1 over the simhits of one particle_id of the event, in non-decreasing
        true_time; 65535 exactly for the simhits without particle_id;
    The six angle columns of earlier versions are not part of tracker_hits (D16): the schema check refuses them."""
    r = Result("tracker_columns", thresholds={"detector": {str(k): v for k, v in TRACKER_DETECTOR_RELEASE1.items()},
                                              "hit_index_unset": HIT_INDEX_UNSET})
    lut = np.full(256, 255, dtype=np.int64)
    for v, c in TRACKER_DETECTOR_RELEASE1.items():
        lut[v] = c
    for obj in objects:
        cols = ["event_id", "detector", "volume_id"] + \
            (["hit_index", "particle_id", "true_time"] if obj == "tracker_simhits" else [])
        for f in shards(cand, obj):
            t = read(f, cols)
            ev = t.column("event_id").to_numpy().astype(np.int64)
            off, det = _flat(t, "detector")
            _, vol = _flat(t, "volume_id")
            det, vol = det.to_numpy(zero_copy_only=False).astype(np.int64), vol.to_numpy(zero_copy_only=False)
            row = np.repeat(np.arange(len(ev)), np.diff(off))
            bad = np.zeros(len(ev), dtype=bool)
            why = {}

            def flag(mask, text):
                if mask.any():
                    rows = np.unique(row[mask]) if mask.shape == row.shape else np.flatnonzero(mask)
                    bad[rows] = True
                    for i in rows[:3]:
                        why.setdefault(int(i), text)

            flag((lut[vol] != det) | (det == 255), "detector is not the Release 1 code of volume_id")
            if obj == "tracker_simhits":
                _, hi = _flat(t, "hit_index")
                _, pid = _flat(t, "particle_id")
                _, tt = _flat(t, "true_time")
                hi = hi.to_numpy(zero_copy_only=False).astype(np.int64)
                nopid = np.asarray(pid.is_null())
                pidv = pid.fill_null(0).to_numpy(zero_copy_only=False)
                ttv = tt.fill_null(float("nan")).to_numpy(zero_copy_only=False)
                flag(nopid != (hi == HIT_INDEX_UNSET), "hit_index 65535 does not coincide with a missing particle_id")
                o = np.lexsort((hi, pidv, row))
                o = o[~nopid[o]]
                if len(o):
                    first = np.ones(len(o), dtype=bool)
                    first[1:] = (row[o][1:] != row[o][:-1]) | (pidv[o][1:] != pidv[o][:-1])
                    m = np.zeros(len(row), dtype=bool)
                    m[o[first]] = hi[o][first] != 0
                    flag(m, "hit_index of a particle does not start at 0")
                    m = np.zeros(len(row), dtype=bool)
                    m[o[1:]] = ~first[1:] & (np.diff(hi[o]) != 1)
                    flag(m, "hit_index of a particle is not 0..n-1")
                    m = np.zeros(len(row), dtype=bool)
                    with np.errstate(invalid="ignore"):
                        m[o[1:]] = ~first[1:] & ~(np.diff(ttv[o]) >= 0)
                    flag(m, "hit_index of a particle is not ordered in true_time")
            r.expected += len(ev)
            r.examined += len(ev)
            for i in np.flatnonzero(bad):
                r.fail(f"{obj} event {int(ev[i])}: {why.get(int(i), 'tracker column rule violated')}")
    return r


# ----------------------------------------------------------------------------------------------- P17
def provenance_records(unit_dirs, stem, approved_sha, base_dirs=None, reconciled=()) -> Result:
    """Per unit: the highest-numbered attempt (numeric order) must be the accepted one (status complete,
    return_code 0, approved git sha) unless its record path is listed in `reconciled`; the accepted record
    declares >= 1 output or an embedded record; every output path, resolved again from the unit's base dir,
    still points to the recorded terminal and has the recorded sha256.
    unit_dirs: the provenance directories; stem: e.g. 'digitization' or 'chunk7'."""
    r = Result("provenance_records", thresholds={"approved_sha": approved_sha})
    for k, ud in enumerate(unit_dirs):
        ud = Path(ud)
        base = Path(base_dirs[k]) if base_dirs else ud.parent
        r.expected += 1
        recs = sorted(ud.glob(f"{stem}_attempt*.json"), key=lambda p: int(p.stem.rsplit("attempt", 1)[1]))
        while recs and str(recs[-1]) in reconciled:
            recs = recs[:-1]
        if not recs:
            r.fail(f"{ud}: no {stem} record")
            continue
        r.examined += 1
        last = recs[-1]
        d = json.loads(last.read_text())
        if not (d.get("status") == "complete" and d.get("return_code") == 0):
            r.fail(f"{ud}: latest attempt {last.name} is {d.get('status')}/{d.get('return_code')} and not reconciled")
            continue
        if (d.get("git") or {}).get("sha") != approved_sha:
            r.fail(f"{ud}: git sha {(d.get('git') or {}).get('sha')} is not the approved one")
        outs = d.get("outputs") or []
        if not outs and not d.get("container_record"):
            r.fail(f"{ud}: accepted record declares no outputs")
        for o in outs:
            if o.get("missing"):
                r.fail(f"{ud}: output {o['pattern']} missing in the accepted record")
                continue
            here = Path(os.path.realpath(base / o["path"])) if o.get("path") else None
            if here is None or str(here) != o.get("realpath"):
                r.fail(f"{ud}: output {o.get('path')} now resolves to {here}, recorded {o.get('realpath')}")
            elif sha256(here) != o.get("sha256"):
                r.fail(f"{ud}: output {o.get('path')} changed since the record")
    return r


def vertices_vs_ntuple(cand, run_ntuples, run_size, window=None) -> Result:
    """reco/vertices equal to the ROOT ntuple per event and field after the documented casts
    (run_ntuples {run: path to performance_vertexing.root}); class ids representable before narrowing."""
    import uproot
    r = Result("vertices_vs_ntuple")
    vt = read_object(cand, "vertices")
    vi = by_event(vt)
    fmap = {"x": "recoX", "y": "recoY", "z": "recoZ", "cov_xx": "covXX", "cov_xy": "covXY", "cov_xz": "covXZ",
            "cov_yy": "covYY", "cov_yz": "covYZ", "cov_zz": "covZZ", "sum_pt2": "sumPt2",
            "track_weight_sum": "recoVertexTrackWeights", "n_tracks": "nTracksRecoVtx",
            "truth_match_ratio": "truthVertexMatchRatio", "contamination": "recoVertexContamination",
            "truth_vertex_primary": "vertex_primary", "truth_vertex_secondary": "vertex_secondary",
            "classification": "recoVertexClassification"}
    ints = {"n_tracks", "truth_vertex_primary", "truth_vertex_secondary", "classification"}
    for run, path in run_ntuples.items():
        a = uproot.open(path)["vertexing"].arrays(["event_nr"] + list(fmap.values()), library="np")
        for j, e_loc in enumerate(a["event_nr"]):
            e = int(e_loc) + run * run_size
            if window and not (window[0] <= e <= window[1]):
                continue
            r.expected += 1
            if e not in vi:
                r.fail(f"event {e}: missing in reco/vertices")
                continue
            r.examined += 1
            for f, b in fmap.items():
                src = np.asarray(a[b][j], dtype=np.float64)
                got = np.asarray(vt.column(f)[vi[e]].as_py(), dtype=np.float64)
                if f == "classification" and len(src) and (src.min() < -128 or src.max() > 127):
                    r.fail(f"event {e}: classification not representable as int8")
                if src.shape != got.shape:
                    r.fail(f"event {e}: {f} length {got.shape} != ntuple {src.shape}")
                    break
                want = src if f in ints else src.astype(np.float32).astype(np.float64)
                if not np.array_equal(np.nan_to_num(want, nan=-9e9), np.nan_to_num(got, nan=-9e9)):
                    r.fail(f"event {e}: {f} differs from the ntuple")
                    break
    return r


# ----------------------------------------------------------------------------------------------- P16
def pandora_parts(run_dir, expected_entries, slices_json="pandora_slices.json") -> Result:
    """Each reco_parts/reco_part_NNN.root holds exactly the EventHeader sequence of its assigned input entries
    in sim_with_tracks.root (observed, not requested): parts in slice order cover every input entry once.
    With a pandora_slices.json the assigned (first_entry, count) per slice are also compared."""
    import uproot
    rd = Path(run_dir)
    r = Result("pandora_parts")
    key = "EventHeader/EventHeader.eventNumber"
    src = uproot.open(rd / "sim_with_tracks.root")["events"][key].array(library="np")
    src_ev = np.array([int(x[0]) for x in src])
    parts = sorted((rd / "reco_parts").glob("reco_part_*.root"))
    if [p.name for p in parts] != [f"reco_part_{i:03d}.root" for i in range(len(parts))]:
        r.fail("reco_part files are not numbered 000..N-1")
    if len(src_ev) != expected_entries:
        r.fail(f"input has {len(src_ev)} entries, expected {expected_entries}")
    assigned = None
    sj = rd / slices_json
    if not sj.exists():
        r.fail(f"{slices_json} missing")
    else:
        rec = json.loads(sj.read_text())
        last = {}
        for s in rec.get("slices", []):
            if s.get("rc") == 0:
                last[s["slice"]] = (s["first_entry"], s["count"])
        assigned = last
    pos = 0
    for i, p in enumerate(parts):
        r.expected += 1; r.examined += 1
        ev = np.array([int(x[0]) for x in uproot.open(p)["events"][key].array(library="np")])
        want = src_ev[pos:pos + len(ev)]
        if assigned is not None and assigned.get(i) != (pos, len(ev)):
            r.fail(f"{p.name}: observed entries {pos}..{pos + len(ev) - 1}, assigned {assigned.get(i)}")
        if not np.array_equal(ev, want):
            r.fail(f"{p.name}: EventHeader sequence differs from input entries {pos}..{pos + len(ev) - 1}")
        pos += len(ev)
    if pos != len(src_ev) or pos != expected_entries:
        r.fail(f"parts cover {pos} entries; input {len(src_ev)}, expected {expected_entries}")
    return r


# ----------------------------------------------------------------------------------------------- vertex truth
def vertex_truth_links(cand, truth_cand=None) -> Result:
    """Packaged truth_interaction equals the verifier's own position-based assignment (vertex_bench.score_event,
    scipy assignment) for every reco vertex: an independent implementation of the documented rule."""
    import vertex_bench as vb
    r = Result("vertex_truth_links")
    P = read_object(truth_cand or cand, "particles", ["event_id", "particle_id", "charge", "px", "py", "pz", "vx", "vy", "vz",
                                        "vertex_primary", "primary"])
    S = read_object(cand, "tracker_simhits", ["event_id", "particle_id", "volume_id", "layer_id"])
    V = read_object(cand, "vertices", ["event_id", "x", "y", "z", "sum_pt2", "truth_interaction", "truth_interaction_dz"])
    ip, is_ = by_event(P), by_event(S)
    for i in range(V.num_rows):
        e = int(V.column("event_id")[i].as_py())
        r.expected += 1
        if e not in ip or e not in is_:
            r.fail(f"event {e}: no truth rows")
            continue
        r.examined += 1
        truth = vb.truth_interactions(P, S, ip, is_, e)
        cols = {c: V.column(c)[i].as_py() for c in ("x", "y", "z", "sum_pt2", "truth_interaction", "truth_interaction_dz")}
        reco = [{"x": a, "y": b, "z": c, "sum_pt2": d, "cov_zz": 0.0, "n_tracks": 1}
                for a, b, c, d in zip(cols["x"], cols["y"], cols["z"], cols["sum_pt2"])]
        a = vb.score_event(truth, reco)["assign"]
        want = [a.get(k, -1) for k in range(len(reco))]
        if want != cols["truth_interaction"]:
            r.fail(f"event {e}: truth_interaction {cols['truth_interaction']} != recomputed {want}")
            continue
        tz = {t["id"]: t["z"] for t in truth}
        for k, ti in enumerate(want):
            got = cols["truth_interaction_dz"][k]
            if ti == -1:
                if got == got:
                    r.fail(f"event {e} vertex {k}: dz {got} for an unmatched vertex (NaN required)")
            else:
                exp = np.float32(cols["z"][k] - tz[ti])
                if not (got == got) or abs(np.float32(got) - exp) > 2 * np.spacing(np.float32(abs(exp)) + np.float32(1e-30)):
                    r.fail(f"event {e} vertex {k}: truth_interaction_dz {got} != recomputed {float(exp)}")
    return r


def vertex_links_vs_source(cand, sources, run_size, window=None) -> Result:
    """Every packaged (global event, vertex, track_id, weight) equals the run's vertex_track_links.csv (all
    weights, float32 of the double), and the packaged n_tracks equals the number of source weights > 0.1.
    sources: {run: native run dir}."""
    r = Result("vertex_links_vs_source")
    vt = read_object(cand, "vertices", ["event_id", "track_ids", "track_weights", "n_tracks"])
    vi = by_event(vt)
    for run, rd in sources.items():
        src = {}
        with open(Path(rd) / "vertex_track_links.csv") as f:
            import csv as _csv
            for row in _csv.DictReader(f):
                ids, ws = src.setdefault((int(row["event"]), int(row["vertex"])), ([], []))
                if int(row["track_id"]) >= 0:
                    ids.append(int(row["track_id"])); ws.append(float(row["weight"]))
        events = sorted({e for e, _ in src})
        for e_loc in events:
            g = e_loc + run * run_size
            if window and not (window[0] <= g <= window[1]):
                continue
            r.expected += 1
            if g not in vi:
                r.fail(f"run {run} event {e_loc}: missing in reco/vertices (global {g})")
                continue
            r.examined += 1
            ids = vt.column("track_ids")[vi[g]].as_py(); ws = vt.column("track_weights")[vi[g]].as_py()
            nt = vt.column("n_tracks")[vi[g]].as_py()
            nv = len([1 for (ee, _) in src if ee == e_loc])
            if len(ids) != nv:
                r.fail(f"global {g}: {len(ids)} vertices, source {nv}")
                continue
            for k in range(nv):
                sid, sw = src[(e_loc, k)]
                key = lambda L: [("nan" if w != w else float(np.float32(w))) for w in L]   # NaN weights equal as NaN
                if ids[k] != sid or key(sw) != key(ws[k]):
                    r.fail(f"global {g} vertex {k}: packaged links differ from the source")
                    break
                if sum(w > 0.1 for w in sw) != nt[k]:
                    r.fail(f"global {g} vertex {k}: n_tracks {nt[k]} != source weights > 0.1")
                    break
    covered = {e_loc + run * run_size for run, rd in sources.items() for e_loc in range(run_size)}
    extra = [e for e in vi if e not in covered]
    if extra:
        r.fail(f"{len(extra)} packaged events outside the given sources, e.g. {extra[:3]}")
    if r.expected == 0:
        r.fail("no source events compared")
    return r


def pandora_endpoint(run_dir, table_dir=None, bz_t=3.0, rel_tol=1e-6, max_parts=None) -> Result:
    """P11 endpoint identity, per Pandora output part (one event per part):
    (1) the part's EventHeader.eventNumber maps to one event_id (position in edm4hep.root), each event once;
    (2) the part's ActsTracks track states equal those of the sim_with_tracks.root entry with that eventNumber
        (slice payload identity, exact);
    (3) ActsTracks count equals the packaged tracks of that event, and the AtIP state (location 1, exactly one per
        track) equals the packaged parameters in order: d0, z0, phi, theta = pi/2 - atan(tanLambda),
        qop = omega sin(theta) / (0.299792458e-3 Bz), within rel_tol (relative, 1e-9 absolute floor);
    (4) every PFO track edge has the ActsTracks collectionID and every cluster edge the GaudiPandoraClusters
        collectionID, indices in range, and the packaged pfos row equals the relation lists PFO by PFO.
    table_dir: where the tracks/pfos parquet are read (default run_dir)."""
    import uproot
    r = Result("pandora_endpoint")
    run_dir = Path(run_dir); table_dir = Path(table_dir or run_dir)

    def cids(f):
        m = f["podio_metadata"]["events___CollectionTypeInfo"].arrays(library="np")
        names = m[[k for k in m if k.endswith(".name")][0]][0]
        ids = m[[k for k in m if k.endswith(".collectionID")][0]][0]
        return dict(zip([str(x) for x in names], [int(x) for x in ids]))
    E = uproot.open(run_dir / "edm4hep.root")["events"]
    pos = {int(x[0]): i for i, x in enumerate(E["EventHeader/EventHeader.eventNumber"].array(library="np"))}
    S = uproot.open(run_dir / "sim_with_tracks.root")["events"]
    s_en = [int(x[0]) for x in S["EventHeader/EventHeader.eventNumber"].array(library="np")]
    s_pos = {n: i for i, n in enumerate(s_en)}
    TS = "_ActsTracks_trackStates/_ActsTracks_trackStates."
    ST = [TS + x for x in ("location", "omega", "tanLambda", "D0", "Z0", "phi")]
    T = read_object(table_dir, "tracks", ["event_id", "d0", "z0", "phi", "theta", "qop"]); ti = by_event(T)
    F = read_object(table_dir, "pfos", ["event_id", "track_ids", "cluster_ids"]); fi = by_event(F)
    parts = sorted((run_dir / "reco_parts").glob("reco_part_*.root"))[:max_parts]
    if not parts and (run_dir / "reco_edm4hep.root").exists():
        parts = [run_dir / "reco_edm4hep.root"]      # merged Pandora output (PU0): many entries in one file
    seen = {}
    PFO, CLU = "GaudiPandoraPFOs", "GaudiPandoraClusters"
    for fpath in parts:
        f = uproot.open(fpath); c = cids(f); e = f["events"]
        nent = e.num_entries if max_parts is None or fpath.name != "reco_edm4hep.root" else min(e.num_entries, max_parts)
        for j0 in range(nent):
          part = fpath.parent / f"{fpath.name}[{j0}]" if fpath.name == "reco_edm4hep.root" else fpath
          r.expected += 1
          a = e.arrays(entry_start=j0, entry_stop=j0 + 1, expressions=["EventHeader/EventHeader.eventNumber", "ActsTracks/ActsTracks.trackStates_begin",
                        "ActsTracks/ActsTracks.trackStates_end", f"{PFO}/{PFO}.tracks_begin", f"{PFO}/{PFO}.tracks_end",
                        f"{PFO}/{PFO}.clusters_begin", f"{PFO}/{PFO}.clusters_end",
                        f"_{PFO}_tracks/_{PFO}_tracks.index", f"_{PFO}_tracks/_{PFO}_tracks.collectionID",
                        f"_{PFO}_clusters/_{PFO}_clusters.index", f"_{PFO}_clusters/_{PFO}_clusters.collectionID",
                        f"{CLU}/{CLU}.energy"] + ST, library="np")
          if len(a["EventHeader/EventHeader.eventNumber"]) != 1:
              r.fail(f"{part.name}: {len(a['EventHeader/EventHeader.eventNumber'])} entries (one expected)"); continue
          g = lambda k: a[k][0]
          evn = int(g("EventHeader/EventHeader.eventNumber")[0])
          if evn not in pos or evn not in s_pos:
              r.fail(f"{part.name}: eventNumber {evn} not in edm4hep.root or sim_with_tracks.root"); continue
          eid = pos[evn]
          if eid in seen:
              r.fail(f"{part.name}: event_id {eid} also in {seen[eid]}"); continue
          seen[eid] = part.name
          # (2) slice payload
          s = S.arrays(ST + ["ActsTracks/ActsTracks.trackStates_begin"], entry_start=s_pos[evn], entry_stop=s_pos[evn] + 1, library="np")
          if any(not np.array_equal(s[k][0], g(k)) for k in ST + ["ActsTracks/ActsTracks.trackStates_begin"]):
              r.fail(f"{part.name} (event {eid}): ActsTracks differ from sim_with_tracks.root"); continue
          # (3) track parameters
          b, en = g("ActsTracks/ActsTracks.trackStates_begin"), g("ActsTracks/ActsTracks.trackStates_end")
          loc = g(TS + "location")
          if eid not in ti:
              r.fail(f"event {eid}: no packaged tracks row"); continue
          pk = {k: np.asarray(T.column(k)[ti[eid]].as_py(), dtype=np.float64) for k in ("d0", "z0", "phi", "theta", "qop")}
          if len(pk["qop"]) != len(b):
              r.fail(f"event {eid}: {len(pk['qop'])} packaged tracks, {len(b)} ActsTracks"); continue
          ip = []
          for x, y in zip(b, en):
              w = np.flatnonzero(loc[x:y] == 1)
              ip.append(x + w[0] if len(w) == 1 else -1)
          ip = np.asarray(ip, dtype=np.int64)
          if (ip < 0).any():
              r.fail(f"event {eid}: {(ip < 0).sum()} tracks without exactly one AtIP state"); continue
          st = {k: g(TS + k)[ip].astype(np.float64) for k in ("omega", "tanLambda", "D0", "Z0", "phi")}
          th = np.pi / 2 - np.arctan(st["tanLambda"])
          want = {"d0": st["D0"], "z0": st["Z0"], "phi": st["phi"], "theta": th,
                  "qop": st["omega"] * np.sin(th) / (0.299792458e-3 * bz_t)}
          bad = [k for k in want if (np.abs(pk[k] - want[k]) > np.maximum(rel_tol * np.abs(want[k]), 1e-9)).any()]
          if bad:
              k = bad[0]; j = int(np.argmax(np.abs(pk[k] - want[k])))
              r.fail(f"event {eid}: {bad} differ from ActsTracks AtIP (first {k} track {j}: {pk[k][j]} vs {want[k][j]})"); continue
          # (4) PFO relations
          ntrk, nclu = len(b), len(g(f"{CLU}/{CLU}.energy"))
          tc, cc = g(f"_{PFO}_tracks/_{PFO}_tracks.collectionID"), g(f"_{PFO}_clusters/_{PFO}_clusters.collectionID")
          tix, cix = g(f"_{PFO}_tracks/_{PFO}_tracks.index"), g(f"_{PFO}_clusters/_{PFO}_clusters.index")
          if (tc != c["ActsTracks"]).any() or (cc != c[CLU]).any():
              r.fail(f"event {eid}: PFO edges to collections other than ActsTracks / {CLU}"); continue
          if len(tix) and (tix.min() < 0 or tix.max() >= ntrk) or len(cix) and (cix.min() < 0 or cix.max() >= nclu):
              r.fail(f"event {eid}: PFO edge index out of range"); continue
          if eid not in fi:
              r.fail(f"event {eid}: no packaged pfos row"); continue
          pt, pc = F.column("track_ids")[fi[eid]].as_py(), F.column("cluster_ids")[fi[eid]].as_py()
          rt = [tix[x:y].tolist() for x, y in zip(g(f"{PFO}/{PFO}.tracks_begin"), g(f"{PFO}/{PFO}.tracks_end"))]
          rc = [cix[x:y].tolist() for x, y in zip(g(f"{PFO}/{PFO}.clusters_begin"), g(f"{PFO}/{PFO}.clusters_end"))]
          if pt != rt or pc != rc:
              j = next((k for k in range(max(len(pt), len(rt))) if k >= len(pt) or k >= len(rt) or pt[k] != rt[k] or pc[k] != rc[k]), None)
              r.fail(f"event {eid}: packaged PFO edges differ from the Pandora relations (first PFO {j})"); continue
          r.examined += 1
    if max_parts is None:
        r.expected += 1
        if sorted(seen) != list(range(len(pos))):
            r.fail(f"Pandora parts cover events {len(seen)} of {len(pos)}")
        else:
            r.examined += 1
    return r
