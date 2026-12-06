"""Self-test of extension_checks.py (run by selftest.py; also used by tests/unit/test_v23_extension.py).

A synthetic release of packaged tables and matching Release 1 tables is written with known rates. Clean blocks must
pass both families; every injected fault (extension_checks.FAULTS) and every fault built into the data (a lower
tracking efficiency, a shifted energy scale, another Release 1 difference) must fail the named result.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import extension_checks as ec
from vlib import GROUP, shard_name

PREFIX = "hard_scatter.ttbar.vtest"
R1_PREFIX = "hard_scatter.ttbar.v1"
RUN_SIZE, BLOCK_RUNS, CHUNK = 100, 4, 160          # blocks of 400 events; chunks straddle the block boundaries
N_BLOCKS = 3
RELEASE = N_BLOCKS * BLOCK_RUNS * RUN_SIZE          # 1200 events
R1_EVENTS = 960                                     # Release 1 ends inside block 2 (chunk boundary)
PT_EDGES = [(1.0, 2.0), (2.0, 5.0), (5.0, 10.0)]
F32, F64 = pa.float32(), pa.float64()


def L(t):
    return pa.list_(t)


SCHEMAS = {
    "particles": [("particle_id", L(pa.uint64())), ("pdg_id", L(pa.int64())), ("charge", L(F32)), ("energy", L(F32)),
                  ("px", L(F32)), ("py", L(F32)), ("pz", L(F32)), ("primary", L(pa.bool_())), ("generator_status", L(pa.int32()))],
    "generator_particles": [("particle_id", L(pa.uint64()))],
    "tracker_simhits": [("particle_id", L(pa.uint64()))],
    "tracker_hits": [("volume_id", L(pa.uint8())), ("particle_ids", L(L(pa.uint64())))],
    "tracks": [("hit_ids", L(L(pa.uint32()))), ("hit_outlier", L(L(pa.bool_()))), ("qop", L(F32)), ("theta", L(F32)),
               ("phi", L(F32)), ("d0", L(F32)), ("z0", L(F32))],
    "vertices": [("vertex_id", L(pa.uint16()))],
    "calo_cells": [("detector", L(pa.uint8())), ("energy", L(F32)), ("contrib_energies", L(L(F32)))],
    "calo_clusters": [("energy", L(F32)), ("x", L(F32)), ("y", L(F32)), ("z", L(F32))],
    "pfos": [("pdg", L(pa.int32())), ("energy", L(F32)), ("px", L(F32)), ("py", L(F32)), ("pz", L(F32))],
}
R1_SCHEMAS = {"tracks": [("hit_ids", L(L(pa.uint32()))), ("qop", L(F32)), ("theta", L(F32)), ("phi", L(F32)), ("d0", L(F32)),
                         ("z0", L(F32))],
              "tracker_hits": [("particle_id", L(pa.uint64()))]}


def event(e: int, seed: int, eff=0.95, r1_eff=0.90, escale=1.0, r1_shift=0.0, pfo_scale=1.0):
    """One synthetic event: 14 charged primaries with 8 hits each, tracks found with probability eff (v23) and
    r1_eff (Release 1) on the same particles, two fake tracks, calorimeter cells with energy 40 x deposit, clusters
    and PFOs proportional to the true visible energy."""
    rng = np.random.default_rng([seed, e])
    n = 14
    lo, hi = zip(*[PT_EDGES[i % 3] for i in range(n)])
    pt = rng.uniform(lo, hi); eta = rng.uniform(-0.9, 0.9, n); phi = rng.uniform(-math.pi, math.pi, n)
    q = rng.choice([-1.0, 1.0], n)
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    p = np.sqrt(pt ** 2 + pz ** 2)
    theta = np.arctan2(pt, pz)
    P = {"particle_id": list(range(n + 3)), "pdg_id": [211] * n + [22, 22, 12], "charge": list(q) + [0, 0, 0],
         "energy": list(p) + [5.0, 7.0, 3.0], "px": list(px) + [3.0, -4.0, 1.0], "py": list(py) + [4.0, 5.0, 1.0],
         "pz": list(pz) + [0.0, 2.0, 1.0], "primary": [True] * (n + 3), "generator_status": [1] * (n + 3)}
    sim, vol, hp = [], [], []
    for i in range(n):
        for h in range(8):
            sim.append(i); vol.append([17, 24, 29, 16][h % 4]); hp.append([i])
    out = {"particles": P, "generator_particles": {"particle_id": [0, 1]}, "tracker_simhits": {"particle_id": sim},
           "tracker_hits": {"volume_id": vol, "particle_ids": hp}, "vertices": {"vertex_id": [0]}}

    def tracks(prob, shift, with_outlier, k):
        r = np.random.default_rng([seed, e, k])
        T = {c: [] for c in ("hit_ids", "hit_outlier", "qop", "theta", "phi", "d0", "z0")}
        for i in range(n):
            if r.random() < prob:
                T["hit_ids"].append(list(range(8 * i, 8 * i + 8))); T["hit_outlier"].append([False] * 8)
                T["qop"].append(q[i] / p[i] * (1 + shift + r.normal(0, 0.003))); T["theta"].append(theta[i] + r.normal(0, 1e-4))
                T["phi"].append(phi[i] + r.normal(0, 1e-4)); T["d0"].append(r.normal(0, 0.01)); T["z0"].append(r.normal(0, 0.03))
        for j in range(2):      # fakes: two hits from each of four particles
            hs = [8 * ((j * 4 + m) % n) + s for m in range(4) for s in (0, 1)]
            T["hit_ids"].append(hs); T["hit_outlier"].append([False] * 8)
            T["qop"].append(1 / 3.0); T["theta"].append(1.4); T["phi"].append(0.1); T["d0"].append(0.0); T["z0"].append(0.0)
        if not with_outlier:
            del T["hit_outlier"]
        return T
    out["tracks"] = tracks(eff, 0.0, True, 1)
    r1 = {"tracks": tracks(r1_eff, r1_shift, False, 2), "tracker_hits": {"particle_id": sim}}
    rng2 = np.random.default_rng([seed, e, 3])
    etrue = float(p.sum() + 12.0)
    dets = [9, 10, 11, 12, 13, 14] * 4
    dep = rng2.uniform(0.01, 0.03, len(dets)) * etrue / 24
    out["calo_cells"] = {"detector": dets, "energy": list(40.0 * escale * dep * (1 + rng2.normal(0, 0.01, len(dets)))),
                         "contrib_energies": [[float(d)] for d in dep]}
    ce = np.array(out["calo_cells"]["energy"])
    out["calo_clusters"] = {"energy": [float(ce[:12].sum() * 1.3), float(ce[12:].sum() * 1.3)], "x": [1300.0, 400.0],
                            "y": [0.0, 0.0], "z": [200.0, 3300.0]}
    w = np.array([0.5, 0.25, 0.15, 0.06, 0.04]) * etrue * pfo_scale * (1 + rng2.normal(0, 0.05, 5))
    out["pfos"] = {"pdg": [211, 22, 2112, 11, 13], "energy": list(w), "px": list(w * 0.8), "py": [0.0] * 5, "pz": list(w * 0.6)}
    return out, r1


def build(root: Path, r1root: Path, seed: int = 11, faults: dict | None = None):
    """Write the synthetic release (packaged layout, zero-padded names) and the Release 1 tables (unpadded names,
    events below R1_EVENTS). faults: {block: event() keyword arguments} for blocks built with a real difference."""
    faults = faults or {}
    per = BLOCK_RUNS * RUN_SIZE
    for s in range(0, RELEASE, CHUNK):
        e_last = min(RELEASE, s + CHUNK) - 1
        rows = {o: {c: [] for c, _ in sch} for o, sch in SCHEMAS.items()}
        r1rows = {o: {c: [] for c, _ in sch} for o, sch in R1_SCHEMAS.items()}
        for e in range(s, e_last + 1):
            ev, r1 = event(e, seed, **faults.get(e // per, {}))
            for o in SCHEMAS:
                for c, _ in SCHEMAS[o]:
                    rows[o][c].append(ev[o][c])
            for o in R1_SCHEMAS:
                for c, _ in R1_SCHEMAS[o]:
                    r1rows[o][c].append(r1[o][c])
        ids = pa.array(range(s, e_last + 1), type=pa.uint32())
        for o, sch in SCHEMAS.items():
            d = Path(root) / "parquet" / GROUP[o] / o
            d.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({"event_id": ids, **{c: pa.array(rows[o][c], type=t) for c, t in sch}}),
                           d / shard_name(PREFIX, o, s, e_last))
        if e_last < R1_EVENTS:
            for o, sch in R1_SCHEMAS.items():
                d = Path(r1root) / "reco" / o
                d.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.table({"event_id": ids, **{c: pa.array(r1rows[o][c], type=t) for c, t in sch}}),
                               d / ec.release1_name(R1_PREFIX, o, s, s + CHUNK - 1))      # full window, as Release 1


def settings(root, r1root, release1=True) -> dict:
    return {"release_root": str(root), "prefix": PREFIX, "run_size": RUN_SIZE, "chunk_size": CHUNK,
            "release_events": RELEASE, "block_runs": BLOCK_RUNS, "reference_block": 0, "family_alpha": 0.01,
            "release1": {"dir": str(r1root), "prefix": R1_PREFIX, "events": R1_EVENTS, "missing_events": []} if release1 else None}


def run_cases(work: Path, record):
    work = Path(work) / "extension"
    clean, r1 = work / "clean", work / "release1"
    build(clean, r1)
    cfg = settings(clean, r1)
    ref_sum = work / "block0.parquet"

    def by(res):
        return {r.check: r for r in res}
    res, meta = ec.block_report(cfg, 0, ref_sum)
    R = by(res)
    record("ext_reference_block", "extension_reference", "pass", {k: r.to_dict()["details"] for k, r in R.items()},
           all(r.passed for r in res) and R["extension_reference"].info["populated"] > 40 and
           len(meta["shards"]) == 3 * len(ec.OBJECTS) and len(meta["release1_files"]) == 6)
    zc = R["extension_reference"].thresholds["z_crit"]
    want = ec.z_crit(0.01, N_BLOCKS - 1, len(ec.test_list()))
    record("ext_z_crit_bonferroni", "z_crit", f"{want:.4f}", zc, abs(zc - want) < 1e-12 and 3.5 < zc < 6)
    # known answers of the statistic: ratio of sums and its linearised variance on a hand-made table
    S = {"n": np.array([1.0, 3.0, 2.0, 2.0]), "d": np.array([2.0, 4.0, 2.0, 4.0])}
    v, V, dmin = ec.ratio_stat(S, [(1, "n", "d")])
    infl = (S["n"] - (8 / 12) * S["d"]) / 12
    record("ext_ratio_stat_known_answer", "ratio_stat", "8/12", [v, V, dmin],
           abs(v - 8 / 12) < 1e-12 and abs(V - (infl ** 2).sum() * 4 / 3) < 1e-15 and dmin == 12)
    for k in (1, 2):
        res, meta = ec.block_report(cfg, k, work / f"block{k}.parquet", ref_sum)
        R = by(res)
        ok = all(r.passed for r in res) and R["extension_population"].expected > 30 and R["extension_release1"].expected > 10
        if k == 2:      # Release 1 ends inside the block: only its first 160 events are paired
            ok = ok and R["extension_release1"].info["events_with_release1"] == R1_EVENTS - 2 * BLOCK_RUNS * RUN_SIZE
        record(f"ext_clean_block_{k}", "block_report", "all pass",
               {r.check: [r.expected, r.failed, r.details[:2], r.info.get("max_abs_z")] for r in res}, ok)
    # a block beyond the Release 1 tables: declared, nothing tested in that family, population still tested
    cfg_short = dict(cfg, release1={"dir": str(r1), "prefix": R1_PREFIX, "events": 800, "missing_events": []})
    ec.block_report(cfg_short, 0, work / "block0_short.parquet")
    res, _ = ec.block_report(cfg_short, 2, work / "block2_short.parquet", work / "block0_short.parquet")
    R = by(res)
    record("ext_block_without_release1", "extension_release1", "declared, population tested",
           R["extension_release1"].to_dict()["info"].get("no_release1_tables"),
           R["extension_release1"].info.get("no_release1_tables") is True and R["extension_release1"].expected == 0
           and R["extension_population"].passed and R["extension_population"].expected > 30)
    # injected faults (table level): the named result fails; the report is never binding
    expect = {"no_hcal": "extension_population", "no_long_strip": "extension_population", "wrong_field": "extension_population",
              "drop_events": "extension_events", "truncate_cells": "extension_population", "duplicate_events": "extension_events",
              "cell_scale": "extension_population", "cluster_scale": "extension_population", "pfo_scale": "extension_population"}
    for fault, check in expect.items():
        res, _ = ec.block_report(cfg, 1, work / f"block1_{fault}.parquet", ref_sum, fault=fault)
        R = by(res)
        record(f"ext_fault_{fault}", check, "fail", {r.check: [r.failed, r.details[:1]] for r in res},
               not R[check].passed and not R["not_binding"].passed)
    res, _ = ec.block_report(cfg, 1, work / "block1_effdrop.parquet", ref_sum, fault="efficiency_drop",
                             param=[0.2, ec.tm._bin([3.0], [0.5])[0]])
    R = by(res)
    record("ext_fault_efficiency_drop", "extension_population", "fail in the bin",
           R["extension_population"].details[:2],
           not R["extension_population"].passed and any("efficiency pT[2.0,5.0)" in d for d in R["extension_population"].details)
           and not R["extension_release1"].passed)
    # faults built into the data of block 1
    for name, kw, check, word in (("efficiency_3pc", {"eff": 0.92}, "extension_population", "efficiency"),
                                  ("cell_scale_2pc", {"escale": 1.02}, "extension_population", "cell energy / deposited energy"),
                                  ("pfo_scale_5pc", {"pfo_scale": 1.05}, "extension_population", "PFO energy"),
                                  ("release1_arm_changed", {"r1_eff": 0.80}, "extension_release1", "v23 - Release 1 efficiency"),
                                  ("release1_momentum_shift", {"r1_shift": 0.1}, "extension_release1", "qop agrees")):
        d = work / f"data_{name}"
        build(d, d / "r1", faults={1: kw})
        c2 = settings(d, d / "r1")
        ec.block_report(c2, 0, d / "block0.parquet")
        res, _ = ec.block_report(c2, 1, d / "block1.parquet", d / "block0.parquet")
        R = by(res)
        record(f"ext_data_{name}", check, f"fail: {word}", R[check].details[:2],
               not R[check].passed and any(word in x for x in R[check].details))
    # the last chunk of a release may be short while its Release 1 shard carries the full window in its name
    d = work / "data_short_last_chunk"
    build(d, d / "r1")
    c4 = dict(settings(d, d / "r1"), release_events=RELEASE - 40)
    for o in SCHEMAS:
        f = d / "parquet" / GROUP[o] / o / shard_name(PREFIX, o, 1120, RELEASE - 1)
        t = pq.read_table(f)
        pq.write_table(t.slice(0, 40), f.with_name(shard_name(PREFIX, o, 1120, RELEASE - 41)))
        f.unlink()
    c4["release1"]["events"] = 1280          # Release 1 would cover the whole (shortened) release
    for o, sch in R1_SCHEMAS.items():        # Release 1 shards of the last two chunk windows, full names
        for s_ in (960, 1120):
            rows = {c: [event(e, 11)[1][o][c] for e in range(s_, s_ + CHUNK)] for c, _ in sch}
            pq.write_table(pa.table({"event_id": pa.array(range(s_, s_ + CHUNK), type=pa.uint32()),
                                     **{c: pa.array(rows[c], type=t) for c, t in sch}}),
                           d / "r1" / "reco" / o / ec.release1_name(R1_PREFIX, o, s_, s_ + CHUNK - 1))
    ec.block_report(c4, 0, d / "block0.parquet")
    res, meta = ec.block_report(c4, 2, d / "block2.parquet", d / "block0.parquet")
    record("ext_short_last_chunk_reads_full_release1_window", "block_report", "all pass, 360 events paired",
           {r.check: [r.failed, r.details[:1]] for r in res},
           all(r.passed for r in res) and by(res)["extension_release1"].info["events_with_release1"] == 360
           and any(k.endswith("events1120-1279.parquet") for k in meta["release1_files"]))
    # a pooled test is the sum of its bins
    S2 = {"a_00": np.array([1.0, 2.0]), "a_01": np.array([3.0, 0.0]), "d_00": np.array([2.0, 2.0]), "d_01": np.array([4.0, 2.0])}
    v, V, dmin = ec.ratio_stat(S2, [(1, ["a_00", "a_01"], ["d_00", "d_01"])])
    record("ext_pooled_columns_are_summed", "ratio_stat", "6/10", [v, dmin], abs(v - 0.6) < 1e-12 and dmin == 10)
    names = [t["name"] for t in ec.test_list()]
    record("ext_test_list_is_fixed_and_unique", "test_list", "280 distinct tests", len(names),
           len(names) == len(set(names)) == 280)
    # momentum: a ratio inside the window enters the scale, one outside (or not finite) the tail share
    p1 = {"particle_id": [0], "px": [3.0], "py": [0.0], "pz": [0.0], "charge": [1.0], "primary": [True]}
    for qop, want in ((1 / 3.0, (3.0 / 3.0, 1, 0)), (1 / 9.0, (0.0, 0, 1)), (float("nan"), (0.0, 0, 1))):
        o = ec.event_tracking(p1, [0] * 8, [[0]] * 8, {"hit_ids": [list(range(8))], "hit_outlier": [[False] * 8], "qop": [qop],
                                                         "theta": [math.pi / 2], "phi": [0.0], "d0": [0.0], "z0": [0.0]})
        got = (round(float(o["psum"].sum()), 9), int(o["pcore"].sum()), int(o["ptail"].sum()))
        record(f"ext_momentum_window_qop_{qop:.3f}", "event_tracking", str(want), got, got == want and int(o["pn"].sum()) == 1)
    # an event without a Release 1 tracks row: a problem unless the frozen settings declare it
    d = work / "data_r1_gap"
    build(d, d / "r1")
    f = d / "r1" / "reco" / "tracks" / ec.release1_name(R1_PREFIX, "tracks", 480, 639)
    t = pq.read_table(f)
    pq.write_table(t.filter(pa.array([e != 500 for e in t.column("event_id").to_pylist()])), f)
    c3 = settings(d, d / "r1")
    ec.block_report(c3, 0, d / "block0.parquet")
    res, _ = ec.block_report(c3, 1, d / "block1.parquet", d / "block0.parquet")
    record("ext_release1_event_missing_undeclared", "extension_events", "fail", by(res)["extension_events"].details[:1],
           not by(res)["extension_events"].passed and "Release 1 pairing" in by(res)["extension_events"].details[0])
    c3["release1"]["missing_events"] = [500]
    res, _ = ec.block_report(c3, 1, d / "block1b.parquet", d / "block0.parquet")
    record("ext_release1_event_missing_declared", "block_report", "all pass, 399 paired",
           by(res)["extension_release1"].info.get("events_with_release1"),
           all(r.passed for r in res) and by(res)["extension_release1"].info["events_with_release1"] == 399)
    c3["release1"]["missing_events"] = [500, 501]
    res, _ = ec.block_report(c3, 1, d / "block1c.parquet", d / "block0.parquet")
    record("ext_release1_event_declared_but_present", "extension_events", "fail", by(res)["extension_events"].details[:1],
           not by(res)["extension_events"].passed)
    # a block compared with the wrong reference events, and a missing reference
    res, _ = ec.block_report(cfg, 2, work / "block2_wrongref.parquet", work / "block1.parquet")
    record("ext_wrong_reference_summary", "extension_events", "fail", by(res)["extension_events"].details[:1],
           not by(res)["extension_events"].passed)
    try:
        ec.block_report(cfg, 1, work / "x.parquet", None)
        record("ext_missing_reference", "block_report", "ValueError", "no error", False)
    except ValueError as e:
        record("ext_missing_reference", "block_report", "ValueError", str(e), True)
    # the same block summarised twice gives the same bytes; workers do not change the result
    a = ec.block_report(cfg, 1, work / "rep_a.parquet", ref_sum)[1]["summary"]["sha256"]
    b = ec.block_report(cfg, 1, work / "rep_b.parquet", ref_sum, workers=2)[1]["summary"]["sha256"]
    record("ext_summary_deterministic", "block_report", "equal sha256", [a, b], a == b)
    return cfg, ref_sum
