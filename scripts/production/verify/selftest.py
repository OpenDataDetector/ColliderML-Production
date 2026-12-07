"""Verifier self-test (VERIFICATION_PLAN_v3_1 "gate before any real run"; PILOT_PLAN_v2 section 5).

Builds a small, internally consistent packaged candidate (6 events in 2 shards, one sparse event with no
tracks, PFOs or vertices, three-way hit sharing) plus a native run dir and provenance records, then:
  * every check must PASS on the clean fixture with skipped == 0;
  * every named mutation must make its designated check FAIL;
  * known-answer tests for the tracking hit vote and the vertex scorer must give the declared counts.
Writes a JSON report and exits 1 if any expectation is not met.

  python selftest.py <work dir> <report.json>
"""
from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checks  # noqa: E402
import contracts  # noqa: E402
import tracking_metrics as tm  # noqa: E402
import vertex_bench as vb  # noqa: E402
from vlib import C_MM_PER_NS, EVENT_DIGITS, GROUP, geometry_file, sha256, shard_name  # noqa: E402

PREFIX = "fix.ttbar.v23"
CHUNK = 3
NEV = 6
SPARSE = 4
_T = {"float": pa.float32(), "uint8": pa.uint8(), "uint16": pa.uint16(), "uint32": pa.uint32(), "uint64": pa.uint64(),
      "int8": pa.int8(), "int32": pa.int32(), "int64": pa.int64(), "bool": pa.bool_(), "double": pa.float64()}


def ptype(s):
    if s.startswith("list<element: "):
        return pa.list_(ptype(s[len("list<element: "):-1]))
    return _T[s]


def schema_of(name):
    return pa.schema([pa.field(f["name"], ptype(f["type"]), nullable=f["nullable"]) for f in contracts.CONTRACTS[name]])


# ----------------------------------------------------------------------------------------- fixture
def event_payload(e):
    """One consistent event. Particles 1-3 charged primaries with 8 simhits on 8 distinct layers each; 4 neutral."""
    rng = np.random.default_rng(e)
    pids = [1, 2, 3, 4]
    mom = {1: (2.0, 0.0, 0.5), 2: (0.0, 3.0, -1.0), 3: (-1.5, -1.5, 0.2), 4: (1.0, 1.0, 1.0)}
    vz = {1: 10.0 + e, 2: 10.0 + e, 3: 40.0 + e, 4: 0.0}
    vp = {1: 1, 2: 1, 3: 2, 4: 0}
    part = {"particle_id": pids, "pdg_id": [211, -211, 211, 22], "mass": [0.1396] * 3 + [0.0],
            "energy": [float(np.linalg.norm(mom[p])) for p in pids], "charge": [1.0, -1.0, 1.0, 0.0],
            "vx": [0.0] * 4, "vy": [0.0] * 4, "vz": [vz[p] for p in pids], "time": [0.0] * 4,
            "px": [mom[p][0] for p in pids], "py": [mom[p][1] for p in pids], "pz": [mom[p][2] for p in pids],
            "perigee_d0": [0.0, 0.0, 0.0, float("nan")], "perigee_z0": [vz[p] for p in pids],
            "vertex_primary": [vp[p] for p in pids], "parent_id": [-1] * 4, "primary": [True, True, True, False]}
    sim = {k: [] for k in ("true_x", "true_y", "true_z", "true_time", "tpx", "tpy", "tpz", "tE", "dE", "particle_id",
                           "hit_index", "detector", "volume_id", "layer_id", "surface_id")}
    for p in (1, 2, 3):
        for k in range(8):
            for c, v in (("true_x", 30.0 * k), ("true_y", 1.0), ("true_z", vz[p] + k), ("true_time", 0.1 * k),
                         ("tpx", mom[p][0]), ("tpy", mom[p][1]), ("tpz", mom[p][2]), ("tE", part["energy"][p - 1]),
                         ("dE", 1e-4), ("particle_id", p), ("hit_index", k), ("detector", k // 4), ("volume_id", 16 + k // 4),
                         ("layer_id", 2 * (k % 4) + 2), ("surface_id", k)):
                sim[c].append(v)
    nh = len(sim["particle_id"])
    hits = {"loc0": list(rng.normal(size=nh)), "loc1": list(rng.normal(size=nh)), "var_loc0": [1e-4] * nh,
            "var_loc1": [1e-4] * nh, "time": [0.0] * nh, "var_time": [0.0] * nh, "subspace": [3] * nh,
            "x": sim["true_x"], "y": sim["true_y"], "z": sim["true_z"], "detector": sim["detector"],
            "volume_id": sim["volume_id"], "layer_id": sim["layer_id"], "surface_id": sim["surface_id"],
            "size_loc0": [1] * nh, "size_loc1": [1] * nh, "n_channels": [1] * nh, "sum_activation": [1.0] * nh,
            "particle_ids": [[p] for p in sim["particle_id"]], "simhit_ids": [[i] for i in range(nh)]}
    if e == SPARSE:
        tr_hits = []
    elif e == 2:   # three tracks sharing hit 0 (three-way sharing)
        tr_hits = [list(range(0, 8)), [0] + list(range(9, 16)), [0] + list(range(17, 24))]
    else:          # track 1 shares hit 0 with track 0
        tr_hits = [list(range(0, 8)), [0] + list(range(9, 16))]
    owners = {}
    for hs in tr_hits:
        for h in set(hs):
            owners[h] = owners.get(h, 0) + 1
    tmaj = [1, 2, 3][:len(tr_hits)]
    trk = {"d0": [0.01] * len(tr_hits), "z0": [vz[m] for m in tmaj],
           "phi": [float(np.arctan2(mom[m][1], mom[m][0])) for m in tmaj],
           "theta": [float(np.arccos(mom[m][2] / np.linalg.norm(mom[m]))) for m in tmaj],
           "qop": [part["charge"][m - 1] / float(np.linalg.norm(mom[m])) for m in tmaj],
           "majority_particle_id": tmaj, "hit_ids": tr_hits, "track_id": list(range(len(tr_hits))),
           "t": [0.0] * len(tr_hits), "hit_outlier": [[False] * len(hs) for hs in tr_hits]}
    for a, b in contracts.COV:
        trk[f"cov_{a}_{b}"] = [1e-4 if a == b else 1e-7] * len(tr_hits)
    trk.update({"chi2": [5.0] * len(tr_hits), "ndf": [10] * len(tr_hits), "n_measurements": [8] * len(tr_hits),
                "n_outliers": [0] * len(tr_hits), "n_holes": [0] * len(tr_hits),
                "n_shared_hits": [sum(1 for h in set(hs) if owners[h] >= 2) for hs in tr_hits]})
    cells = {"detector": [10, 10, 12], "cell_id": [1000 + e, 2000 + e, 3000 + e], "energy": [1.0, 0.5, 0.2],
             "x": [1500.0] * 3, "y": [0.0] * 3, "z": [0.0] * 3, "time": [1.0] * 3,
             "contrib_particle_ids": [[4], [4], [1]], "contrib_energies": [[1.0], [0.5], [0.2]]}
    clus = {"cluster_id": [0], "energy": [1.5], "x": [1500.0], "y": [0.0], "z": [0.0],
            "cell_ids": [[1000 + e, 2000 + e]]}
    if e == SPARSE:
        pfo = {k: [] for k in ("pfo_id", "pdg", "charge", "energy", "px", "py", "pz", "cluster_ids", "track_ids")}
    else:
        pf = [(m, k) for k, m in enumerate(tmaj[:2])]
        pfo = {"pfo_id": [0, 1, 2], "pdg": [211, -211, 22], "charge": [1, -1, 0],
               "energy": [float(np.linalg.norm(mom[m])) for m, _ in pf] + [1.5],
               "px": [mom[m][0] for m, _ in pf] + [1.0], "py": [mom[m][1] for m, _ in pf] + [1.0],
               "pz": [mom[m][2] for m, _ in pf] + [1.0],
               "cluster_ids": [[], [], [0]], "track_ids": [[k] for _, k in pf] + [[]]}
    if e == SPARSE:
        vtx = {k: [] for k in ("vertex_id", "x", "y", "z", "cov_xx", "cov_xy", "cov_xz", "cov_yy", "cov_yz", "cov_zz",
                               "sum_pt2", "track_weight_sum", "truth_match_ratio", "contamination", "n_tracks",
                               "truth_vertex_primary", "truth_vertex_secondary", "classification",
                               "track_ids", "track_weights", "truth_interaction", "truth_interaction_dz")}
    else:
        vtx = {"vertex_id": [0, 1], "x": [0.001, -0.002], "y": [0.0, 0.001], "z": [10.0 + e + 0.003, 40.0 + e - 0.004],
               "cov_xx": [1e-5, 2e-5], "cov_xy": [0.0, 0.0], "cov_xz": [0.0, 0.0], "cov_yy": [1e-5, 2e-5],
               "cov_yz": [0.0, 0.0], "cov_zz": [1e-5, 3e-5], "sum_pt2": [13.0, 4.5], "track_weight_sum": [1.9, 0.9],
               "truth_match_ratio": [1.0, float("nan")], "contamination": [0.0, float("nan")], "n_tracks": [2, 1],
               "truth_vertex_primary": [1, -1], "truth_vertex_secondary": [0, -1], "classification": [1, 0],
               "track_ids": [[0, 1], [1]], "track_weights": [[0.98, 0.4], [0.5]],
               # HS (interactions 1, reconstructable) matched; interaction 2 has one charged primary: no match
               "truth_interaction": [1, -1],
               "truth_interaction_dz": [float(np.float32(float(np.float32(10.0 + e + 0.003)) - float(np.float32(10.0 + e)))), float("nan")]}
    gen = {"particle_id": [1001, 1002], "interaction": [1, 1], "pdg_id": [6, -6], "generator_status": [62, 62],
           "mass": [172.5, 172.5], "energy": [200.0, 210.0], "charge": [0.667, -0.667], "vx": [0.0, 0.0],
           "vy": [0.0, 0.0], "vz": [vz[1], vz[1]], "time": [0.0, 0.0], "px": [1.0, -1.0], "py": [0.0, 0.0],
           "pz": [10.0, -10.0], "endpoint_x": [0.0, 0.0], "endpoint_y": [0.0, 0.0], "endpoint_z": [vz[1], vz[1]],
           "color_a": [0, 0], "color_b": [0, 0], "parent_ids": [[], []], "daughter_ids": [[1, 2], [1001]]}
    return {"particles": part, "tracker_simhits": sim, "tracker_hits": hits, "tracks": trk,
            "truth_tracks": copy.deepcopy(trk), "calo_cells": cells, "calo_clusters": clus, "pfos": pfo, "vertices": vtx,
            "generator_particles": gen}


CONTRACT_OF = {"particles": "particles_pu200"}
OBJECTS = ["particles", "tracker_simhits", "tracker_hits", "tracks", "truth_tracks", "calo_cells", "calo_clusters",
           "pfos", "vertices", "generator_particles"]


def make_table(obj, rows):
    sch = schema_of(CONTRACT_OF.get(obj, obj))
    cols = {f.name: [] for f in sch}
    for e, payload in rows:
        cols["event_id"].append(e)
        for f in sch:
            if f.name != "event_id":
                cols[f.name].append(payload[f.name])
    return pa.table({f.name: pa.array(cols[f.name], type=f.type) for f in sch}, schema=sch)


def geometry_table():
    """The fixture's eight sensitive surfaces (volume 16 + k // 4, layer 2 * (k % 4) + 2, surface k)."""
    sch = schema_of("tracker_surfaces")
    k = np.arange(8)
    cols = {"volume_id": 16 + k // 4, "layer_id": 2 * (k % 4) + 2, "surface_id": k, "detector": k // 4,
            "cx": 30.0 * k, "cy": 0.0 * k, "cz": 0.0 * k, "ux": 0.0 * k, "uy": 1.0 + 0.0 * k, "uz": 0.0 * k,
            "vx": 0.0 * k, "vy": 0.0 * k, "vz": 1.0 + 0.0 * k, "nx": 1.0 + 0.0 * k, "ny": 0.0 * k, "nz": 0.0 * k,
            "thickness": 0.125 + 0.0 * k, "pitch0": 0.05 + 0.0 * k, "pitch1": 0.05 + 0.0 * k,
            "n_cells0": 336 + 0 * k, "n_cells1": 1440 + 0 * k}
    t = pa.table({f.name: pa.array(cols[f.name], type=f.type) for f in sch}, schema=sch)
    return t.replace_schema_metadata({"schema_version": contracts.SCHEMA_VERSION, "table": "geometry/tracker_surfaces"})


def rewrite_geometry(cand, fn):
    f = geometry_file(cand, PREFIX)
    pq.write_table(fn(pq.read_table(f)), f)


def build_clean(cand: Path, native: Path):
    payloads = {e: event_payload(e) for e in range(NEV)}
    geometry_file(cand, PREFIX).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(geometry_table(), geometry_file(cand, PREFIX))
    for obj in OBJECTS:
        d = cand / "parquet" / GROUP[obj] / obj
        d.mkdir(parents=True, exist_ok=True)
        for a in range(0, NEV, CHUNK):
            b = min(a + CHUNK, NEV) - 1
            t = make_table(obj, [(e, payloads[e][obj]) for e in range(a, b + 1)])
            # footer as the v23 packager writes it (schema_version and table), zero-padded name
            meta = {"schema_version": contracts.SCHEMA_VERSION, "table": f"{GROUP[obj]}/{obj}"}
            if obj in contracts.DROPPED_COLUMNS:
                meta["dropped_columns"] = json.dumps(contracts.DROPPED_COLUMNS[obj])
            t = t.replace_schema_metadata(meta)
            pq.write_table(t, d / shard_name(PREFIX, obj, a, b))
    # native run (run 0, run_size NEV): native time units (mm) for the time columns
    for obj in ("particles", "tracker_simhits", "tracker_hits", "tracks", "truth_tracks"):
        d = native / obj
        d.mkdir(parents=True, exist_ok=True)
        rows = []
        for e in range(NEV):
            p = copy.deepcopy(payloads[e][obj])
            for c, pw in {"tracker_hits": {"time": 1, "var_time": 2}, "tracker_simhits": {"true_time": 1},
                          "tracks": {"t": 1}, "truth_tracks": {"t": 1}}.get(obj, {}).items():
                p[c] = [v * C_MM_PER_NS ** pw for v in p[c]]
            rows.append((e, p))
        pq.write_table(make_table(obj, rows), d / f"{obj}_000000-{NEV:06d}.parquet")
    # vertex -> track link source file as the image writer produces it (run-local events)
    with open(native / "vertex_track_links.csv", "w") as f:
        f.write("event,vertex,track_id,weight,vx,vy,vz\n")
        for e in range(NEV):
            v = payloads[e]["vertices"]
            for k in range(len(v["vertex_id"])):
                for tid, w in zip(v["track_ids"][k], v["track_weights"][k]):
                    f.write(f"{e},{k},{tid},{w!r},{v['x'][k]!r},{v['y'][k]!r},{v['z'][k]!r}\n")
    # provenance record of an accepted attempt with one hashed output
    prov = native / "provenance"
    prov.mkdir(parents=True, exist_ok=True)
    out = native / "tracks" / f"tracks_000000-{NEV:06d}.parquet"
    rec = {"status": "complete", "return_code": 0, "git": {"sha": "a" * 40},
           "outputs": [{"path": f"tracks/tracks_000000-{NEV:06d}.parquet", "realpath": str(out), "sha256": sha256(out)}]}
    (prov / "digitization_attempt1.json").write_text(json.dumps({"status": "incomplete", "return_code": 4}))
    (prov / "digitization_attempt2.json").write_text(json.dumps(rec))
    return payloads


# ----------------------------------------------------------------------------------------- mutations
def rewrite(cand, obj, window_start, fn):
    """Apply fn(table) -> table to one shard (keeps its name)."""
    f = next(p for p in (cand / "parquet" / GROUP[obj] / obj).glob(f"*.events{window_start:0{EVENT_DIGITS}d}-*.parquet"))
    t = pq.read_table(f)
    pq.write_table(fn(t), f)


def set_cell(t, col, row_i, value, typ=None):
    vals = t.column(col).to_pylist()
    vals[row_i] = value
    return t.set_column(t.schema.get_field_index(col), t.schema.field(col), pa.array(vals, type=typ or t.schema.field(col).type))


def m_missing_shard(c):
    next((c / "parquet/reco/tracks").glob("*events0000003-*")).unlink()


def m_dotfile(c):
    (c / "parquet/reco/tracks/.tracks.part000.parquet").write_bytes(b"x")


def m_bad_name(c):
    f = next((c / "parquet/reco/pfos").glob("*events0000003-*"))
    f.rename(f.with_name(f.name.replace("fix.ttbar.v23", "fix.ttbar.v22")))


def m_dup_row(c):
    rewrite(c, "tracks", 0, lambda t: pa.concat_tables([t, t.slice(1, 1)]))


def m_permuted_rows(c):
    rewrite(c, "vertices", 0, lambda t: t.take(pa.array([1, 0, 2])))


def m_missing_field(c):
    rewrite(c, "tracks", 0, lambda t: t.drop(["n_holes"]))


def m_widened_type(c):
    def fn(t):
        i = t.schema.get_field_index("chi2")
        return t.set_column(i, pa.field("chi2", pa.list_(pa.float64())), t.column("chi2").cast(pa.list_(pa.float64())))
    rewrite(c, "tracks", 0, fn)


def m_hit_out_of_range(c):
    rewrite(c, "tracks", 0, lambda t: set_cell(t, "hit_ids", 0, [[0, 1, 9999, 3, 4, 5, 6, 7], [0] + list(range(9, 16))]))


def m_repeated_hit(c):
    def fn(t):
        h = t.column("hit_ids").to_pylist(); o = t.column("hit_outlier").to_pylist()
        h[0][0] = h[0][0] + [h[0][0][1]]; o[0][0] = o[0][0] + [False]
        t = set_cell(t, "hit_ids", 0, h[0])
        return set_cell(t, "hit_outlier", 0, o[0])
    rewrite(c, "tracks", 0, fn)


def m_ragged_outlier(c):
    def fn(t):
        o = t.column("hit_outlier").to_pylist()
        o[0][0] = o[0][0][:-1]; o[0][1] = o[0][1] + [False]
        return set_cell(t, "hit_outlier", 0, o[0])
    rewrite(c, "tracks", 0, fn)


def m_particle_zero(c):
    def fn(t):
        p = t.column("particle_ids").to_pylist(); p[0][3] = [0]
        return set_cell(t, "particle_ids", 0, p[0])
    rewrite(c, "tracker_hits", 0, fn)


def m_pfo_out_of_range(c):
    rewrite(c, "pfos", 0, lambda t: set_cell(t, "track_ids", 0, [[7], [1], []]))


def m_pfo_wrong_in_range(c):
    rewrite(c, "pfos", 0, lambda t: set_cell(t, "track_ids", 0, [[1], [0], []]))


def m_shared_wrong(c):
    rewrite(c, "tracks", 3, lambda t: set_cell(t, "n_shared_hits", 0, [0, 1]))


def m_nan_param(c):
    rewrite(c, "tracks", 0, lambda t: set_cell(t, "qop", 0, [float("nan"), 0.3]))


def m_non_psd(c):
    rewrite(c, "tracks", 0, lambda t: set_cell(t, "cov_d0_z0", 0, [1.0, 1e-7]))


def m_vtx_ntracks0(c):
    rewrite(c, "vertices", 0, lambda t: set_cell(t, "n_tracks", 0, [2, 0]))


def m_vtx_sentinel(c):
    rewrite(c, "vertices", 0, lambda t: set_cell(t, "truth_vertex_primary", 0, [1, 2]))


def m_vtx_truth_missing(c):
    rewrite(c, "vertices", 0, lambda t: set_cell(t, "truth_vertex_primary", 0, [7, -1]))


def m_vtx_non_psd(c):
    rewrite(c, "vertices", 0, lambda t: set_cell(t, "cov_xy", 0, [1.0, 0.0]))


def m_gen_broken_edge(c):
    rewrite(c, "generator_particles", 0, lambda t: set_cell(t, "daughter_ids", 0, [[1, 777], [1001]]))


def m_calo_contrib_lost(c):
    rewrite(c, "calo_cells", 0, lambda t: set_cell(t, "contrib_particle_ids", 0, [[4], [4], [99]]))


def m_calo_len_mismatch(c):
    rewrite(c, "calo_cells", 0, lambda t: set_cell(t, "contrib_energies", 0, [[1.0], [0.5, 0.1], [0.2]]))


def m_track_len_mismatch(c):
    rewrite(c, "tracks", 0, lambda t: set_cell(t, "chi2", 0, [5.0, 5.0, 5.0]))


def m_vtx_track_oor(c):
    rewrite(c, "vertices", 0, lambda t: set_cell(t, "track_ids", 0, [[0, 7], [1]]))


def m_vtx_ntracks_vs_weights(c):
    rewrite(c, "vertices", 0, lambda t: set_cell(t, "track_weights", 0, [[0.98, 0.05], [0.5]]))


def m_vtx_truth_wrong(c):
    rewrite(c, "vertices", 0, lambda t: set_cell(t, "truth_interaction", 0, [2, -1]))


def m_hits_time_back(c):
    def fn(t):
        n = [len(x) for x in t.column("loc0").to_pylist()]
        return t.append_column(pa.field("time", pa.list_(pa.float32())), pa.array([[0.0] * k for k in n], type=pa.list_(pa.float32())))
    rewrite(c, "tracker_hits", 0, fn)


def m_vtx_swap_ids(c):
    rewrite(c, "vertices", 0, lambda t: set_cell(t, "track_ids", 0, [[1, 0], [1]]))


def m_vtx_drop_low_weight(c):
    def fn(t):
        t = set_cell(t, "track_ids", 0, [[0, 1], []])
        return set_cell(t, "track_weights", 0, [[0.98, 0.4], []])
    rewrite(c, "vertices", 0, fn)


def m_vtx_wrong_dz(c):
    rewrite(c, "vertices", 0, lambda t: set_cell(t, "truth_interaction_dz", 0, [-0.09, float("nan")]))


# ---- v23 table fixes (Daniel 2026-12-06): shard names, footers, detector codes, hit_index, hit angles
def m_unpadded_name(c):
    f = next((c / "parquet/reco/pfos").glob("*events0000003-*"))
    f.rename(f.with_name(f.name.replace("events0000003-0000005", "events3-5")))


def m_no_schema_version(c):
    rewrite(c, "tracks", 0, lambda t: t.replace_schema_metadata({"table": "reco/tracks"}))


def m_other_schema_version(c):
    rewrite(c, "pfos", 0, lambda t: t.replace_schema_metadata({"schema_version": "colliderml-release2-v22", "table": "reco/pfos"}))


def m_goodness_of_pid_back(c):      # the v22 column reappears
    rewrite(c, "pfos", 0, lambda t: t.append_column("goodness_of_pid", pa.array(
        [[0.0] * len(x) for x in t.column("pfo_id").to_pylist()], pa.list_(pa.float32()))))


def m_dropped_not_named(c):
    rewrite(c, "pfos", 0, lambda t: t.replace_schema_metadata({"schema_version": contracts.SCHEMA_VERSION, "table": "reco/pfos"}))


def m_wrong_table_key(c):
    rewrite(c, "tracks", 0, lambda t: t.replace_schema_metadata({"schema_version": contracts.SCHEMA_VERSION,
                                                                 "table": "reco/truth_tracks"}))


def _set_hits(c, obj, col, fn):
    rewrite(c, obj, 0, lambda t: set_cell(t, col, 1, fn(t.column(col)[1].as_py())))


def m_strip_code_255(c):
    _set_hits(c, "tracker_hits", "detector", lambda v: [255] + v[1:])


def m_v22_pixel_code(c):    # v22 wrote 6 for volume 16
    _set_hits(c, "tracker_simhits", "detector", lambda v: [6] + v[1:])


def m_hit_index_unset(c):
    _set_hits(c, "tracker_simhits", "hit_index", lambda v: [65535] * len(v))


def m_hit_index_gap(c):
    _set_hits(c, "tracker_simhits", "hit_index", lambda v: v[:7] + [9] + v[8:])


def m_hit_index_against_time(c):
    _set_hits(c, "tracker_simhits", "hit_index", lambda v: [1, 0] + v[2:])


def m_geometry_missing(c):
    geometry_file(c, PREFIX).unlink()


def m_geometry_surface_absent(c):
    rewrite_geometry(c, lambda t: t.slice(0, 7))


def m_geometry_frame(c):            # u no longer orthogonal to v
    rewrite_geometry(c, lambda t: set_cell(t, "uz", 0, 0.5))


def m_geometry_pitch(c):
    rewrite_geometry(c, lambda t: set_cell(t, "pitch1", 3, 0.0))


def m_geometry_detector(c):
    rewrite_geometry(c, lambda t: set_cell(t, "detector", 5, 7))


def m_geometry_footer(c):
    rewrite_geometry(c, lambda t: t.replace_schema_metadata({"table": "geometry/tracker_surfaces"}))


def m_geometry_cluster_too_large(c):
    rewrite_geometry(c, lambda t: set_cell(t, "n_cells0", 0, 0 + 1).set_column(
        t.schema.get_field_index("n_cells1"), t.schema.field("n_cells1"), pa.array([1440] * 8, pa.uint32())))
    _set_hits(c, "tracker_hits", "size_loc0", lambda v: [5] + v[1:])


def m_angle_column_back(c):         # a v22 angle column reappears in tracker_hits
    rewrite(c, "tracker_hits", 0, lambda t: t.append_column(pa.field("phi_angle", pa.list_(pa.float32()), nullable=False), pa.array(
        [[0.0] * len(x) for x in t.column("loc0").to_pylist()], pa.list_(pa.float32()))))


MUTATIONS = [  # name, function, check that must fail, substring that must appear in its details
    ("unpadded_event_range", m_unpadded_name, "inventory", "not zero-padded"),
    ("footer_without_schema_version", m_no_schema_version, "schema", "footer metadata"),
    ("footer_other_schema_version", m_other_schema_version, "schema", "footer metadata"),
    ("footer_wrong_table", m_wrong_table_key, "schema", "footer metadata"),
    ("dropped_goodness_of_pid_present", m_goodness_of_pid_back, "schema", "extra goodness_of_pid"),
    ("dropped_column_not_named_in_footer", m_dropped_not_named, "schema", "dropped_columns"),
    ("strip_detector_255", m_strip_code_255, "tracker_columns", "not the Release 1 code"),
    ("pixel_detector_v22_code", m_v22_pixel_code, "tracker_columns", "not the Release 1 code"),
    ("hit_index_all_unset", m_hit_index_unset, "tracker_columns", "65535"),
    ("hit_index_gap", m_hit_index_gap, "tracker_columns", "not 0..n-1"),
    ("hit_index_against_time", m_hit_index_against_time, "tracker_columns", "not ordered in true_time"),
    ("dropped_angle_column_present", m_angle_column_back, "schema", "extra phi_angle"),
    ("geometry_table_missing", m_geometry_missing, "tracker_surfaces", "missing"),
    ("geometry_surface_of_a_hit_absent", m_geometry_surface_absent, "tracker_surfaces", "absent from the geometry table"),
    ("geometry_frame_not_orthonormal", m_geometry_frame, "tracker_surfaces", "frame not orthonormal"),
    ("geometry_zero_pitch", m_geometry_pitch, "tracker_surfaces", "non-positive size"),
    ("geometry_wrong_detector_code", m_geometry_detector, "tracker_surfaces", "wrong detector code"),
    ("geometry_footer_without_schema_version", m_geometry_footer, "tracker_surfaces", "footer metadata"),
    ("geometry_cluster_larger_than_surface", m_geometry_cluster_too_large, "tracker_surfaces", "larger than the surface"),
    ("missing_shard", m_missing_shard, "inventory", "has 0 files"),
    ("dotfile_left", m_dotfile, "inventory", "dotfile"),
    ("non_canonical_name", m_bad_name, "inventory", "non-canonical"),
    ("duplicate_event_row", m_dup_row, "event_identity", "duplicated"),
    ("permuted_rows", m_permuted_rows, "event_identity", "not strictly ascending"),
    ("missing_field", m_missing_field, "schema", "missing n_holes"),
    ("widened_type", m_widened_type, "schema", "chi2"),
    ("hit_id_out_of_range", m_hit_out_of_range, "links", "hit id out of range"),
    ("repeated_hit", m_repeated_hit, "links", "repeats a hit"),
    ("ragged_outlier_flags", m_ragged_outlier, "links", "nesting differs"),
    ("particle_id_zero", m_particle_zero, "links", "tracker_hits particle ids"),
    ("pfo_track_out_of_range", m_pfo_out_of_range, "links", "pfo track index out of range"),
    ("pfo_track_wrong_but_in_range", m_pfo_wrong_in_range, "pfo_track_kinematics", "match their track momentum"),
    ("shared_hits_wrong", m_shared_wrong, "shared_hits", "n_shared_hits differs"),
    ("nan_parameter", m_nan_param, "track_numeric", "non-finite"),
    ("non_psd_covariance", m_non_psd, "track_numeric", "non-PSD"),
    ("track_list_length_mismatch", m_track_len_mismatch, "track_numeric", "different length"),
    ("vertex_n_tracks_0", m_vtx_ntracks0, "vertices_content", "n_tracks 0"),
    ("vertex_class0_sentinel", m_vtx_sentinel, "vertices_content", "sentinels"),
    ("vertex_truth_not_in_particles", m_vtx_truth_missing, "vertices_content", "not in particles"),
    ("vertex_cov_non_psd", m_vtx_non_psd, "vertices_content", "not PSD"),
    ("generator_edge_broken", m_gen_broken_edge, "links", "generator daughters"),
    ("calo_contributor_lost", m_calo_contrib_lost, "links", "calo contributors"),
    ("calo_contribution_lengths", m_calo_len_mismatch, "links", "contribution lists of different length"),
    ("vertex_track_id_out_of_range", m_vtx_track_oor, "links", "vertex track id out of range"),
    ("vertex_n_tracks_vs_weights", m_vtx_ntracks_vs_weights, "vertices_content", "tracks with weight > 0.1"),
    ("vertex_truth_link_wrong", m_vtx_truth_wrong, "vertex_truth_links", "recomputed"),
    ("tracker_hits_time_column_back", m_hits_time_back, "schema", "extra time"),
    ("vertex_track_ids_swapped", m_vtx_swap_ids, "vertex_links_vs_source", "differ from the source"),
    ("vertex_low_weight_link_dropped", m_vtx_drop_low_weight, "vertex_links_vs_source", "source"),
    ("vertex_truth_dz_wrong_in_gate", m_vtx_wrong_dz, "vertex_truth_links", "truth_interaction_dz"),
]


def entry(cand, native=None, zero_time=()):
    """The approval entry point (run_checks.run_all) on a fixture candidate, with the link source."""
    import run_checks
    nat = native or (Path(cand).parent / "native" if (Path(cand).parent / "native").exists() else None)
    return {r.check: r for r in run_checks.run_all(cand, PREFIX, 0, NEV - 1, CHUNK, OBJECTS, CONTRACT_DIR,
                                                   "particles_pu200", native_run=native, run=0, run_size=NEV,
                                                   zero_time=zero_time, link_sources={0: nat} if nat else None)}


def vertex_scorer_cases():
    T = lambda i, z, rec=True: {"id": i, "x": 0.0, "y": 0.0, "z": z, "reconstructable": rec}
    R = lambda z, s=1.0, czz=1e-6: {"x": 0.0, "y": 0.0, "z": z, "cov_zz": czz, "sum_pt2": s, "n_tracks": 5}
    z = dict(assigned=0, excess=0, displaced=0, unmatched=0, merged=0)
    c = lambda **k: {**z, **k}
    return [
        ("clean_two", [T(1, 0.0), T(2, 5.0)], [R(0.002, 10), R(5.001)], c(assigned=2), None),
        ("two_close_resolved", [T(1, 0.0), T(2, 0.08)], [R(0.0, 10), R(0.08)], c(assigned=2), None),
        ("merge", [T(1, 0.0), T(2, 0.06)], [R(0.03, 10)], c(assigned=1, merged=1), None),
        ("split", [T(1, 0.0)], [R(0.0, 10), R(0.05)], c(assigned=1, excess=1), None),
        ("fake_far", [T(1, 0.0)], [R(0.0, 10), R(30.0)], c(assigned=1, unmatched=1), None),
        ("displaced_decay", [T(1, 0.0)], [R(0.0, 10), R(2.0)], c(assigned=1, displaced=1), None),
        ("secondary_not_reconstructable", [T(1, 0.0), T(2, 0.04, rec=False)], [R(0.0, 10), R(0.04)],
         c(assigned=1, excess=1), None),
        ("hs_only_finder", [T(1, 0.0), T(2, 5.0), T(3, 10.0)], [R(0.0, 10)], c(assigned=1), None),
        ("inflated_covariance_no_wider_gate", [T(1, 0.0)], [R(0.5, 10, czz=1.0)], c(unmatched=1), None),
        ("equal_cost_tie_larger_sumpt2", [T(1, 0.0)], [R(-0.02, 1.0), R(0.02, 5.0)], c(assigned=1, excess=1), {1: 1}),
        ("two_truth_tie_order_a", [T(1, 0.0), T(2, 0.0)], [R(0.0, 5.0), R(0.0, 1.0)], c(assigned=2), {0: 1, 1: 2}),
        ("two_truth_tie_order_b", [T(1, 0.0), T(2, 0.0)], [R(0.0, 1.0), R(0.0, 5.0)], c(assigned=2), {1: 1, 0: 2}),
        ("empty_reco", [T(1, 0.0)], [], c(), None),
    ]


BOUNDS = dict(hs_reco_lower=0.9, hs_sel_lower=0.9, truth_eff_min=0.75, merged_max=0.07, unmatched_max=0.03,
              excess_max=0.05, displaced_max=0.30, median_um_max=2.0, sigma_um=(1.0, 30.0), pull=(0.8, 1.6),
              min_entries=50, min_conclusive_bins=1)


def synthetic_agg(n=400, truth_per=2, assigned_per=2, displaced=0):
    return {"events_hs": n, "hs_reco": n, "hs_sel": n, "truth": truth_per * n, "assigned": assigned_per * n,
            "reco": assigned_per * n + displaced, "unmatched": 0, "excess": 0, "displaced": displaced, "merged": 0,
            "missing_rows": 0, "missing_truth": 0}


def synthetic_res(n=400, shift=0.0, scale=1.0):
    rng = np.random.default_rng(7)
    d = rng.normal(0, 0.005, size=n) + shift
    s = np.full(n, 0.005 * scale)
    return {"x": list(d), "y": list(d), "z": list(d), "px": list(d / s), "py": list(d / s), "pz": list(d / s),
            "ntrk": [50] * n}


def synthetic_tracking(n_runs=3, per_run=200, gain=0.3, fake_add=0.0, ratio=1.0, drop_event=False):
    """ref/cand per-event counts with one entry per bin per event (600 per bin: conclusive)."""
    rng = np.random.default_rng(3)
    ref, cand = {}, {}
    for e in range(n_runs * per_run):
        den = np.ones(tm.NB)
        num_r = (rng.random(tm.NB) < 0.9).astype(float)
        num_c = num_r.copy()
        low = [b for b in range(tm.NB) if divmod(b, len(tm.ETA) - 1)[0] == 0]
        num_r[low] = (rng.random(len(low)) < 0.5).astype(float)
        num_c[low] = np.maximum(num_r[low], (rng.random(len(low)) < gain / 0.5).astype(float))
        fk = (rng.random(tm.NB) < 0.05).astype(float)
        fk_c = fk.copy()
        fk_c[low] = np.maximum(fk[low], (rng.random(len(low)) < fake_add).astype(float))
        ntrk = np.ones(tm.NB)
        ratios = {b: [ratio] for b in range(tm.NB)}
        ref[e] = (num_r, den, fk, np.zeros(tm.NB), ntrk, {b: [1.0] for b in range(tm.NB)})
        cand[e] = (num_c, den, fk_c, np.zeros(tm.NB), ntrk, ratios)
    if drop_event:
        cand.pop(5)
    return ref, cand


def oracle_cases():
    """Verifier assignment against the exhaustive oracle of the documented rule (near-ties, coincident truths,
    disjoint components, input permutations): returns the number of disagreements."""
    import vertex_bench as vb
    rng = np.random.default_rng(23)
    T = lambda i, z, r=True: {"id": i, "x": 0, "y": 0, "z": z, "reconstructable": r}
    R = lambda z, s: {"x": 0.0, "y": 0.0, "z": z, "sum_pt2": s}
    cases = [([T(1, 5e-13), T(2, 0.0)], [R(0.0, 1)]), ([T(1, 0.0), T(2, 5e-7)], [R(0.0, 1)])]
    for _ in range(300):
        nt, nr = rng.integers(1, 5), rng.integers(1, 5)
        cases.append(([T(i + 1, float(rng.choice([0, 0.03, 0.05, 0.0500001, 0.2, 5.0])), bool(rng.random() < 0.8)) for i in range(nt)],
                      [R(float(rng.choice([0, 0.02, 0.05, 0.12, 5.05, 0.0300002])), float(rng.integers(1, 4))) for _ in range(nr)]))
    bad = 0
    for t, r in cases:
        bad += vb.score_event(t, r)["assign"] != vb.assign_oracle(t, r)
        perm = rng.permutation(len(r)); r2 = [r[k] for k in perm]
        o2 = vb.assign_oracle(t, r2)
        bad += vb.score_event(t, r2)["assign"] != o2
    return bad


def main():
    global CONTRACT_DIR
    work = Path(sys.argv[1]); report = Path(sys.argv[2])
    for sub in ("clean", "mut"):
        shutil.rmtree(work / sub, ignore_errors=True)
    CONTRACT_DIR = work / "contracts"
    contracts.write(CONTRACT_DIR)
    clean, native = work / "clean" / "cand", work / "clean" / "native"
    build_clean(clean, native)
    results = []

    def record(case, check, expect, got, good):
        results.append({"case": case, "check": check, "expect": expect, "got": got, "ok": bool(good)})

    # clean: the full entry point passes, every check examined something, nothing skipped
    try:
        res = entry(clean, native)
        for name, r in res.items():
            record("clean", name, "pass", r.to_dict(), r.passed and r.examined > 0)
    except Exception as e:
        record("clean", "run_all", "pass", {"exception": repr(e)}, False)

    # mutations through the same entry point: the named check fails with the named reason
    for mname, fn, target, reason in MUTATIONS:
        mc = work / "mut" / mname / "cand"
        shutil.copytree(clean, mc)
        shutil.copytree(native, work / "mut" / mname / "native")
        fn(mc)
        try:
            r = entry(mc)[target]
            good = (not r.passed) and any(reason in d for d in r.details)
            got = r.to_dict()
        except Exception as e:      # a crash is not a detection
            good, got = False, {"exception": repr(e)}
        record(mname, target, f"fail: {reason}", got, good)

    # PU0 particle contract family
    pc0 = work / "mut" / "pu0_particles" / "cand" / "parquet" / "truth" / "particles"
    pc0.mkdir(parents=True)
    sch = schema_of("particles_pu0")
    t = pa.table({f.name: pa.array([[] for _ in range(1)] if f.name != "event_id" else [0], type=f.type) for f in sch},
                 schema=sch)
    pq.write_table(t, pc0 / shard_name(PREFIX, "particles", 0, 0))
    # a carried parent shard has no v23 footer: accepted as carried, refused as a produced object
    r = checks.schema(pc0.parents[2], ["particles"], CONTRACT_DIR, {"particles": "particles_pu0"}, carried=("particles",))
    record("pu0_particles_contract", "schema", "pass", r.to_dict(), r.passed and r.examined == 1)
    r = checks.schema(pc0.parents[2], ["particles"], CONTRACT_DIR, {"particles": "particles_pu0"})
    record("pu0_particles_produced_without_footer", "schema", "fail", r.to_dict(),
           not r.passed and any("footer metadata" in d for d in r.details))
    # carried links must follow the release naming rule: the unpadded v22-style name under the release prefix fails
    cdir = work / "mut" / "pu0_particles_carried_names" / "cand" / "parquet" / "truth" / "particles"
    cdir.mkdir(parents=True)
    for nm, expect in ((shard_name(PREFIX, "particles", 0, 0), True), (f"{PREFIX}.truth.particles.events0-0.parquet", False)):
        for old in cdir.glob("*.parquet"):
            old.unlink()
        pq.write_table(t, cdir / nm)
        r = checks.inventory(cdir.parents[2], ["particles"], 0, 0, 1, PREFIX, {"particles": {"prefix": PREFIX, "windows": [(0, 0)]}})
        record("pu0_particles_carried_padded_name" if expect else "pu0_particles_carried_unpadded_name", "inventory",
               "pass" if expect else "fail", r.to_dict(), r.passed == expect)
    # the footer exception is one named table: another carried object without the footer keys fails
    odir = work / "mut" / "carried_other_object" / "cand" / "parquet" / "reco" / "pfos"
    odir.mkdir(parents=True)
    pt = pa.table({f.name: pa.array([[]] if f.name != "event_id" else [0], type=f.type) for f in schema_of("pfos")},
                  schema=schema_of("pfos"))
    pq.write_table(pt, odir / shard_name(PREFIX, "pfos", 0, 0))
    r = checks.schema(odir.parents[2], ["pfos"], CONTRACT_DIR, carried=("pfos",))
    record("carried_object_not_exempt_needs_footer", "schema", "fail", r.to_dict(),
           not r.passed and any("footer metadata" in d for d in r.details))
    t = t.replace_schema_metadata({"schema_version": contracts.SCHEMA_VERSION, "table": "truth/particles"})
    pq.write_table(t, pc0 / shard_name(PREFIX, "particles", 0, 0))
    r = checks.schema(pc0.parents[2], ["particles"], CONTRACT_DIR, {"particles": "particles_pu0"})
    record("pu0_particles_produced_with_footer", "schema", "pass", r.to_dict(), r.passed and r.examined == 1)
    pq.write_table(t.drop(["endpoint_pz"]), pc0 / shard_name(PREFIX, "particles", 0, 0))
    r = checks.schema(pc0.parents[2], ["particles"], CONTRACT_DIR, {"particles": "particles_pu0"})
    record("pu0_particles_missing_field", "schema", "fail", r.to_dict(), not r.passed)

    # identity
    def nat_rewrite(mn, obj, fn):
        f = next((mn / obj).glob("*.parquet")); t = pq.read_table(f); pq.write_table(fn(t), f)

    for name, fn, expect in [
            ("identity_clean_copy", None, True),
            ("identity_changed_value", lambda n: nat_rewrite(n, "tracker_hits", lambda t: set_cell(
                t, "loc0", 2, [v + 1e-3 for v in t.column("loc0")[2].as_py()])), False),
            ("identity_dropped_column", lambda n: nat_rewrite(n, "tracker_hits", lambda t: t.drop(["simhit_ids"])), False),
            ("identity_missing_event", lambda n: nat_rewrite(n, "particles", lambda t: t.slice(0, NEV - 1)), False)]:
        mn = work / "mut" / name / "native"
        shutil.copytree(native, mn)
        if fn:
            fn(mn)
        r = checks.identity(native, mn, ["tracker_hits", "particles", "truth_tracks"])
        record(name, "identity", expect, r.to_dict(), r.passed == expect)

    # identity against v22 (Daniel 2026-12-06, 5a): the reference holds the v22 detector codes (6, 7, 8 for the
    # pixel volumes, 255 for strips), the candidate the Release 1 codes; only the named column may differ, by that rule
    v22 = work / "mut" / "identity_v22_ref" / "native"
    shutil.copytree(native, v22)
    v22_code = {16: 6, 17: 7, 18: 8}

    def to_v22(t):
        vols = t.column("volume_id").to_pylist()
        return t.set_column(t.schema.get_field_index("detector"), t.schema.field("detector"),
                            pa.array([[v22_code[v] for v in ev] for ev in vols], type=t.schema.field("detector").type))
    for obj in ("tracker_hits", "tracker_simhits"):
        nat_rewrite(v22, obj, to_v22)
    trk = ["tracker_hits", "tracker_simhits", "particles"]
    for name, fn, recoded, expect in [
            ("identity_v22_detector_named", None, checks.V23_RECODED_VS_V22, True),
            ("identity_v22_detector_not_named", None, None, False),
            ("identity_v22_detector_named_one_table_only", None, {"tracker_hits": ("detector",)}, False),
            ("identity_v22_candidate_keeps_v22_code", lambda n: nat_rewrite(n, "tracker_hits", to_v22),
             checks.V23_RECODED_VS_V22, False),
            ("identity_v22_candidate_code_255", lambda n: nat_rewrite(n, "tracker_simhits", lambda t: set_cell(
                t, "detector", 0, [255] + t.column("detector")[0].as_py()[1:])), checks.V23_RECODED_VS_V22, False),
            ("identity_v22_other_column_differs", lambda n: nat_rewrite(n, "tracker_hits", lambda t: set_cell(
                t, "loc0", 2, [v + 1e-3 for v in t.column("loc0")[2].as_py()])), checks.V23_RECODED_VS_V22, False),
            ("identity_v22_volume_differs", lambda n: nat_rewrite(n, "tracker_simhits", lambda t: set_cell(
                t, "volume_id", 0, [17] + t.column("volume_id")[0].as_py()[1:])), checks.V23_RECODED_VS_V22, False)]:
        mn = work / "mut" / name / "native"
        shutil.copytree(native, mn)
        if fn:
            fn(mn)
        r = checks.identity(v22, mn, trk, recoded=recoded)
        record(name, "identity", expect, r.to_dict(), r.passed == expect)
    try:
        checks.identity(v22, native, trk, recoded={"tracker_hits": ("loc0",)})
        record("identity_recoded_column_without_rule", "identity", "raises", {}, False)
    except ValueError as e:
        record("identity_recoded_column_without_rule", "identity", "raises", {"exception": repr(e)}, True)

    # time units: simhit true_time scaled by c^2 instead of c; wrong run offset
    mc, mn = work / "mut" / "time_c2" / "cand", work / "mut" / "time_c2" / "native"
    shutil.copytree(clean, mc); shutil.copytree(native, mn)
    rewrite(mc, "tracker_simhits", 0, lambda t: set_cell(t, "true_time", 0,
            [v / C_MM_PER_NS for v in t.column("true_time")[0].as_py()]))
    r = checks.time_units(native, mc, 0, NEV)
    record("time_simhit_divided_by_c2_not_c", "time_units", "fail", r.to_dict(), not r.passed)
    r = checks.time_units(native, clean, 1, NEV)
    record("time_wrong_run_offset", "time_units", "fail", r.to_dict(), (not r.passed) and r.examined == 0)

    # provenance records
    def prov_case(name, edit, expect, reconciled_last=False):
        mn = work / "mut" / name / "native"
        shutil.copytree(native, mn)
        p_ = mn / "provenance" / "digitization_attempt2.json"
        d = json.loads(p_.read_text())
        d["outputs"][0]["realpath"] = d["outputs"][0]["realpath"].replace(str(native), str(mn))
        edit(d, mn)
        p_.write_text(json.dumps(d))
        rec = [str(mn / "provenance" / "digitization_attempt3.json")] if reconciled_last else []
        r = checks.provenance_records([mn / "provenance"], "digitization", "a" * 40, reconciled=rec)
        record(name, "provenance_records", expect, r.to_dict(), r.passed == expect)

    later_failed = lambda d, mn: (mn / "provenance" / "digitization_attempt3.json").write_text(
        json.dumps({"status": "incomplete", "return_code": 7}))
    prov_case("provenance_clean", lambda d, mn: None, True)
    prov_case("provenance_incomplete", lambda d, mn: d.update(status="incomplete"), False)
    prov_case("provenance_nonzero_rc", lambda d, mn: d.update(return_code=7), False)
    prov_case("provenance_wrong_sha", lambda d, mn: d["git"].update(sha="b" * 40), False)
    prov_case("provenance_stale_output", lambda d, mn: (mn / "tracks" / f"tracks_000000-{NEV:06d}.parquet").write_bytes(b"stale"), False)
    prov_case("provenance_empty_outputs", lambda d, mn: d.update(outputs=[]), False)
    prov_case("provenance_later_failed_attempt", later_failed, False)
    prov_case("provenance_later_failed_reconciled", later_failed, True, reconciled_last=True)

    def retarget(d, mn):
        f = mn / "tracks" / f"tracks_000000-{NEV:06d}.parquet"
        alt = mn / "tracks_alt.parquet"
        shutil.copy(f, alt); f.unlink(); f.symlink_to(alt)
    prov_case("provenance_output_retargeted", retarget, False)

    # tracking: hit-vote tie, decisions on synthetic counts (all bins conclusive)
    win, frac = tm.hit_vote([0, 1, 2, 3, 4, 5, 6, 7], [[1]] * 4 + [[3]] * 4)
    record("tracking_4plus4_tie_is_fake", "tracking_metrics.hit_vote", "None", [win, frac], win is None)
    ref, cand = synthetic_tracking()
    r = tm.gate_decisions(ref, cand, 200, n_boot=200)
    record("tracking_gates_clean", "tracking_metrics.gate_decisions", "pass", r.to_dict(), r.passed)
    r = tm.gate_decisions(ref, ref, 200, n_boot=200)
    record("tracking_noop_fails_P4", "tracking_metrics.gate_decisions", "fail: P4", r.to_dict(),
           (not r.passed) and any(d.startswith("P4") for d in r.details))
    ref2, cand2 = synthetic_tracking(drop_event=True)
    r = tm.gate_decisions(ref2, cand2, 200, n_boot=200)
    record("tracking_missing_paired_event", "tracking_metrics.gate_decisions", "fail", r.to_dict(),
           (not r.passed) and any("not in both arms" in d for d in r.details))
    ref3, cand3 = synthetic_tracking(gain=0.0, fake_add=0.3)
    r = tm.gate_decisions(ref3, cand3, 200, p_d2="amended", n_boot=200)
    record("tracking_extra_fakes_no_added_good", "tracking_metrics.gate_decisions", "fail: P6", r.to_dict(),
           (not r.passed) and any(d.startswith("P6") for d in r.details))
    ref4, cand4 = synthetic_tracking(ratio=1.01)
    r = tm.gate_decisions(ref4, cand4, 200, n_boot=200)
    record("tracking_momentum_scale_shift", "tracking_metrics.gate_decisions", "fail: P7", r.to_dict(),
           (not r.passed) and any(d.startswith("P7") for d in r.details))

    # tracking hit vote on the fixture files (known answers)
    counts, broken = tm.per_event_counts(clean)
    got = dict(num=int(sum(v[0].sum() for v in counts.values())), den=int(sum(v[1].sum() for v in counts.values())),
               fakes=int(sum(v[2].sum() for v in counts.values())), dups=int(sum(v[3].sum() for v in counts.values())),
               broken=len(broken))
    want = dict(num=2 * 4 + 3, den=3 * NEV, fakes=0, dups=0, broken=0)
    record("tracking_known_answer", "tracking_metrics.per_event_counts", want, got, got == want)

    # vertex scorer assignments
    for name, truth, reco, want, assign in vertex_scorer_cases():
        sc = vb.score_event(truth, reco)
        got = {k: sc[k] for k in want}
        good = got == want and (assign is None or sc["assign"] == assign) and \
            sc["n_reco"] == sc["assigned"] + sc["excess"] + sc["displaced"] + sc["unmatched"]
        record(f"vertex_{name}", "vertex_bench.score_event", {"counts": want, "assign": assign},
               {"counts": got, "assign": sc["assign"]}, good)
    # vertex gates through the real decision function
    for name, agg, res, expect, reason in [
            ("vertex_gates_clean", synthetic_agg(), synthetic_res(), True, None),
            ("vertex_gates_hs_only_finder", synthetic_agg(truth_per=3, assigned_per=1), synthetic_res(), False, "truth efficiency"),
            ("vertex_gates_100_displaced_extras", synthetic_agg(displaced=40000), synthetic_res(), False, "displaced rate"),
            ("vertex_gates_shift_20um", synthetic_agg(), synthetic_res(shift=0.020), False, "resolution"),
            ("vertex_gates_cov_scaled_x4", synthetic_agg(), synthetic_res(scale=2.0), False, "resolution"),
            ("vertex_gates_no_resolution_coverage", synthetic_agg(), synthetic_res(n=10), False, "coverage")]:
        r = vb.apply_bounds(agg, res, BOUNDS)
        good = r.passed if expect else ((not r.passed) and any(reason in d for d in r.details))
        record(name, "vertex_bench.apply_bounds", "pass" if expect else f"fail: {reason}", r.to_dict(), good)
    agg, _ = vb.score_candidate(clean)
    want = dict(events_hs=NEV, hs_reco=NEV - 1, hs_sel=NEV - 1, missing_rows=0)
    got = {k: agg[k] for k in want}
    record("vertex_scorer_on_fixture", "vertex_bench.score_candidate", want, got, got == want)

    # Pandora parts (P16)
    def pandora_case(name, src, parts, slices, expected, expect_pass, write_slices=True):
        import awkward as ak
        import uproot
        d = work / "mut" / f"pandora_{name}"
        (d / "reco_parts").mkdir(parents=True)
        key = "EventHeader/EventHeader.eventNumber"
        # mktree + extend: a TTree in every uproot version (from 5.7, f["events"] = data writes an RNTuple, which
        # the readers under test do not open as a tree)
        with uproot.recreate(d / "sim_with_tracks.root") as f:
            f.mktree("events", {key: "var * int64"})
            f["events"].extend({key: ak.Array([[n] for n in src])})
        for i, evs in enumerate(parts):
            with uproot.recreate(d / "reco_parts" / f"reco_part_{i:03d}.root") as f:
                f.mktree("events", {key: "var * int64"})
                f["events"].extend({key: ak.Array([[n] for n in evs])})
        if write_slices:
            (d / "pandora_slices.json").write_text(json.dumps({"slices": [
                {"slice": i, "first_entry": a, "count": b, "rc": 0} for i, (a, b) in enumerate(slices)]}))
        r = checks.pandora_parts(d, expected)
        record(f"pandora_{name}", "pandora_parts", "pass" if expect_pass else "fail", r.to_dict(), r.passed == expect_pass)

    S4 = [10, 11, 12, 13]
    pandora_case("clean", S4, [[10, 11], [12, 13]], [(0, 2), (2, 2)], 4, True)
    pandora_case("swapped_parts", S4, [[12, 13], [10, 11]], [(0, 2), (2, 2)], 4, False)
    pandora_case("short_part", S4, [[10, 11], [12]], [(0, 2), (2, 2)], 4, False)
    pandora_case("assignment_mismatch", S4, [[10, 11], [12, 13]], [(0, 2), (1, 2)], 4, False)
    pandora_case("missing_slice_record", S4, [[10, 11], [12, 13]], [(0, 2), (2, 2)], 4, False, write_slices=False)
    pandora_case("short_input_short_parts", [10, 11, 12], [[10, 11], [12]], [(0, 2), (2, 1)], 4, False)

    # E4 chunk verifier and release reductions (selftest_chunks.py)
    try:
        import selftest_chunks
        selftest_chunks.run_cases(work, clean, native, NEV, CHUNK, PREFIX, OBJECTS, CONTRACT_DIR, record)
    except Exception as e:  # noqa: BLE001
        import traceback
        record("chunk_verifier_cases", "selftest_chunks", "run", {"exception": repr(e), "tb": traceback.format_exc()[-1500:]}, False)

    # acceptance of blocks without a v22 reference (extension_checks.py; selftest_extension.py)
    try:
        import selftest_extension
        selftest_extension.run_cases(work, record)
    except Exception as e:  # noqa: BLE001
        import traceback
        record("extension_cases", "selftest_extension", "run", {"exception": repr(e), "tb": traceback.format_exc()[-1500:]}, False)

    nb = oracle_cases()
    results.append({"case": "assignment_vs_exhaustive_oracle", "check": "vertex_bench.score_event", "ok": nb == 0,
                    "got": {"disagreements": nb, "cases": 604}})
    import run_checks
    n_fail = sum(1 for x in results if not x["ok"])
    doc = {"selftest_pass": n_fail == 0, "cases": len(results), "failed_expectations": n_fail,
           "skipped": sum(x["got"].get("skipped", 0) for x in results if isinstance(x["got"], dict)),
           "verifier_sha256": run_checks.verifier_digests(), "results": results}
    if doc["skipped"]:
        doc["selftest_pass"] = False
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    for x in results:
        print(("ok  " if x["ok"] else "BAD ") + f"{x['case']:40s} {x['check']:34s}")
    print(f"self-test: {len(results)} cases, {n_fail} unmet expectations, {doc['skipped']} skipped -> "
          f"{'PASS' if doc['selftest_pass'] else 'FAIL'}")
    sys.exit(0 if doc["selftest_pass"] else 1)


CONTRACT_DIR = None

if __name__ == "__main__":
    main()
