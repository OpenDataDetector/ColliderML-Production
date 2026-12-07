"""Self-test cases for the E4 chunk verifier (chunk_verify.py), called from selftest.main.

On the selftest fixture (6 events, 2 shards of 3) the native run is split into runs of 2 events, so chunk 1
(events 3-5) intersects run 1 (local entry 1) and run 2 (local 0-1): the run-local intersection logic is
exercised end to end. Known answers cover the production windows: a 3-run PU200 chunk, the final PU200 chunk
(run 1562 entries 0-31) and the final partial PU0 chunk (events 10000-10239). reduce() is tested on synthetic
per-chunk summaries, one mutation per release-wide check.
"""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import chunk_verify as cv

RUN_SIZE = 2
FMAP = {"x": "recoX", "y": "recoY", "z": "recoZ", "cov_xx": "covXX", "cov_xy": "covXY", "cov_xz": "covXZ",
        "cov_yy": "covYY", "cov_yz": "covYZ", "cov_zz": "covZZ", "sum_pt2": "sumPt2",
        "track_weight_sum": "recoVertexTrackWeights", "n_tracks": "nTracksRecoVtx",
        "truth_match_ratio": "truthVertexMatchRatio", "contamination": "recoVertexContamination",
        "truth_vertex_primary": "vertex_primary", "truth_vertex_secondary": "vertex_secondary",
        "classification": "recoVertexClassification"}


def split_native(clean: Path, native: Path, out: Path, nev: int):
    """Per-run native dirs out/<run>/ (run_size RUN_SIZE) from the one-run fixture, with link CSV and ntuple."""
    import awkward as ak
    import uproot
    vt = pa.concat_tables([pq.read_table(p) for p in sorted((clean / "parquet/reco/vertices").glob("*.parquet"))])
    rows = list(csv.DictReader(open(native / "vertex_track_links.csv")))
    for run in range(nev // RUN_SIZE):
        d = out / str(run)
        lo, hi = run * RUN_SIZE, (run + 1) * RUN_SIZE
        for objd in native.iterdir():
            if objd.is_dir() and objd.name != "provenance":
                (d / objd.name).mkdir(parents=True, exist_ok=True)
                for f in objd.glob("*.parquet"):
                    t = pq.read_table(f)
                    ev = t.column("event_id").to_numpy().astype(np.int64)
                    t = t.filter(pa.array((ev >= lo) & (ev < hi)))
                    t = t.set_column(t.schema.get_field_index("event_id"), "event_id",
                                     pc.subtract(t.column("event_id"), pa.scalar(lo, t.schema.field("event_id").type)))
                    pq.write_table(t, d / objd.name / f.name)
        with open(d / "vertex_track_links.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for x in rows:
                if lo <= int(x["event"]) < hi:
                    w.writerow({**x, "event": int(x["event"]) - lo})
        sel = [i for i, e in enumerate(vt.column("event_id").to_pylist()) if lo <= e < hi]
        arr = {"event_nr": np.array([vt.column("event_id")[i].as_py() - lo for i in sel], dtype=np.int32)}
        for f_, b in FMAP.items():
            arr[b] = ak.Array([[float(x) if x is not None else np.nan for x in vt.column(f_)[i].as_py()] for i in sel])
        with uproot.recreate(d / "performance_vertexing.root") as f:
            # a TTree in every uproot version (from 5.7, f["vertexing"] = arr writes an RNTuple)
            f.mktree("vertexing", {k: ("var * float64" if isinstance(x, ak.Array) else x.dtype) for k, x in arr.items()})
            f["vertexing"].extend(arr)
    return out


def run_cases(work: Path, clean: Path, native: Path, nev: int, chunk: int, prefix: str, objects, contract_dir, record):
    # known answers on the production windows
    ka = [("pu200_3run_chunk", (cv.chunk_window(1, 100, 100000), cv.run_intersections(100, 199, 64)),
           ((100, 199), [(1, 36, 63), (2, 0, 63), (3, 0, 7)])),
          ("pu200_final_chunk_run1562", (cv.chunk_window(999, 100, 100000), cv.run_intersections(99900, 99999, 64)),
           ((99900, 99999), [(1560, 60, 63), (1561, 0, 63), (1562, 0, 31)])),
          ("pu0_final_partial_chunk", (cv.chunk_window(10, 1000, 10240), cv.run_intersections(10000, 10239, 1280)),
           ((10000, 10239), [(7, 1040, 1279)]))]
    for name, got, want in ka:
        record(f"chunk_window_{name}", "chunk_verify.run_intersections", str(want), str(got), got == want)
    try:
        cv.chunk_window(1000, 100, 100000)
        record("chunk_window_outside_release", "chunk_verify.chunk_window", "ValueError", "no error", False)
    except ValueError as e:
        record("chunk_window_outside_release", "chunk_verify.chunk_window", "ValueError", str(e), True)

    base = work / "mut" / "chunks"
    shutil.rmtree(base, ignore_errors=True)
    runs = split_native(clean, native, base / "runs", nev)
    rd = {r: runs / str(r) for r in range(nev // RUN_SIZE)}

    def vc(cand, run_dirs=rd, k=1):
        res = cv.verify_chunk(cand, prefix, k, chunk, nev, RUN_SIZE, run_dirs, objects, contract_dir,
                              "particles_pu200", carried=(), tmpdir=str(base), require_p11=False)
        return {r.check: r for r in res}

    # clean: both chunks (chunk 1 spans runs 1 and 2) pass every check; the other chunk's shard is never read
    for k in (0, 1):
        res = vc(clean, k=k)
        bad = [n for n, r in res.items() if not r.passed]
        record(f"chunk_clean_{k}", "verify_chunk", "all pass", {n: r.details[:1] for n, r in res.items() if not r.passed},
               not bad and "time_units_window" in res and "vertex_links_vs_source" in res and res["coverage"].passed)
        if k == 1:
            record("chunk_runs_intersected", "chunk_view", "[1, 2]", res["chunk_view"].thresholds.get("runs"),
                   res["chunk_view"].thresholds.get("runs") == [1, 2])

    def mutated(name):
        c = base / name / "cand"
        shutil.copytree(clean, c, symlinks=True)
        return c

    def expect(name, res, check, reason):
        r = res.get(check)
        ok = r is not None and not r.passed and any(reason in d for d in r.details)
        record(f"chunk_{name}", check, f"fail: {reason}", r.to_dict() if r else "not run", ok)

    # missing shard of the chunk
    c = mutated("missing_shard")
    next((c / "parquet/reco/tracks").glob("*events0000003-0000005.parquet")).unlink()
    expect("missing_shard", vc(c), "chunk_view", "missing")
    # foreign chunk: a broken shard of the OTHER chunk does not affect this chunk (not read)
    c = mutated("foreign_chunk_broken")
    pq.write_table(pa.table({"event_id": pa.array([99], pa.uint32())}), next((c / "parquet/reco/tracks").glob("*events0000000-0000002.parquet")))
    res = vc(c, k=1)
    record("chunk_foreign_chunk_not_read", "verify_chunk", "all pass", {n: r.details[:1] for n, r in res.items() if not r.passed},
           all(r.passed for r in res.values()))
    # time units wrong in the second run of the chunk only (run-local intersection reached)
    nr = base / "runs_time"
    shutil.copytree(runs, nr)
    f = next((nr / "2" / "tracks").glob("*.parquet"))
    t = pq.read_table(f)
    t = t.set_column(t.schema.get_field_index("t"), "t", pa.array([[v + 1.0 for v in x] for x in t.column("t").to_pylist()],
                                                                  t.schema.field("t").type))
    pq.write_table(t, f)
    expect("time_units_run2", vc(clean, {r: nr / str(r) for r in rd}), "time_units_window", "tracks.t")
    # vertex link source changed in run 1 (the one-entry intersection)
    nr = base / "runs_links"
    shutil.copytree(runs, nr)
    p = nr / "1" / "vertex_track_links.csv"
    rows = list(csv.DictReader(open(p)))
    i = next(k for k, x in enumerate(rows) if int(x["track_id"]) >= 0 and int(x["event"]) == 1)   # global 3, in the window
    rows[i]["weight"] = repr(float(rows[i]["weight"]) * 0.5)
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    expect("vertex_link_source_run1", vc(clean, {r: nr / str(r) for r in rd}), "vertex_links_vs_source", "differ from the source")
    # an event with released vertices but no source links (run 2): the event coverage check
    nr = base / "runs_linkev"
    shutil.copytree(runs, nr)
    p = nr / "2" / "vertex_track_links.csv"
    rows = [x for x in csv.DictReader(open(p)) if int(x["event"]) != 1]
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["event", "vertex", "track_id", "weight", "vx", "vy", "vz"]); w.writeheader(); w.writerows(rows)
    expect("vertex_link_event_dropped", vc(clean, {r: nr / str(r) for r in rd}), "vertex_link_event_coverage", "no source links")
    # a contributing run missing
    expect("missing_run", vc(clean, {r: d for r, d in rd.items() if r != 2}), "chunk_view", "no native run dir")
    # coverage: a mandatory check absent, or examined short
    res = list(vc(clean).values())
    cov = cv.coverage([r for r in res if r.check != "links"], 3, objects, False)
    record("chunk_coverage_check_absent", "coverage", "fail: links", cov.to_dict(), not cov.passed and any("links" in d for d in cov.details))
    short = [r for r in res if r.check not in ("coverage",)]
    for r in short:
        if r.check == "vertex_link_event_coverage":
            r.expected = 1; r.examined = 1
    cov = cv.coverage(short, 3, objects, False)
    record("chunk_coverage_units_short", "coverage", "fail: fewer than", cov.to_dict(),
           not cov.passed and any("fewer than" in d for d in cov.details))

    # D6 policy (rule M2): one non-PSD covariance is counted, not failed, below the ceiling; above it the chunk fails;
    # a non-finite vertex position always fails
    c = mutated("d6_nonpsd")
    f = next((c / "parquet/reco/tracks").glob("*events0000003-0000005.parquet"))
    t = pq.read_table(f)
    col = t.column("cov_d0_z0").to_pylist()
    dd, zz = t.column("cov_d0_d0").to_pylist(), t.column("cov_z0_z0").to_pylist()
    e = next(k for k, x in enumerate(col) if x)
    col[e][0] = 10.0 * float(np.sqrt(dd[e][0] * zz[e][0]))          # |correlation| 10 -> not PSD
    t = t.set_column(t.schema.get_field_index("cov_d0_z0"), "cov_d0_z0", pa.array(col, t.schema.field("cov_d0_z0").type))
    pq.write_table(t, f)
    view, _, _ = cv.chunk_view(c, prefix, cv.chunk_window(1, chunk, nev), objects, (), None, str(base))
    r = cv.track_numeric_d6(view, ("tracks",), ceiling=1.0)
    record("chunk_d6_counted_below_ceiling", "track_numeric_d6", "pass, 1 counted", r.to_dict(),
           r.passed and r.info.get("n_counted") == 1 and len(r.info.get("non_psd_covariance", [])) == 1)
    r = cv.track_numeric_d6(view, ("tracks",), ceiling=1e-9)
    record("chunk_d6_above_ceiling", "track_numeric_d6", "fail: above the ceiling", r.to_dict(),
           not r.passed and any("above the ceiling" in d for d in r.details))
    c = mutated("d6_nan_position")
    f = next((c / "parquet/reco/vertices").glob("*events0000003-0000005.parquet"))
    t = pq.read_table(f)
    z = t.column("z").to_pylist()
    k = next(i for i, x in enumerate(z) if x)
    z[k][0] = float("nan")
    t = t.set_column(t.schema.get_field_index("z"), "z", pa.array(z, t.schema.field("z").type))
    pq.write_table(t, f)
    view, _, _ = cv.chunk_view(c, prefix, cv.chunk_window(1, chunk, nev), objects, (), None, str(base))
    r = cv.track_numeric_d6(view, ("tracks",), ceiling=1.0)
    record("chunk_d6_nan_vertex_position", "track_numeric_d6", "fail: non-finite vertex z", r.to_dict(),
           not r.passed and any("non-finite vertex z" in d for d in r.details))

    # reduce on synthetic summaries (20 chunks of 5 events, mu 10)
    def summaries(mod=None):
        rng = np.random.default_rng(1)
        out = []
        for k in range(20):
            evs = list(range(5 * k, 5 * k + 5))
            s = {"chunk": k, "window": [evs[0], evs[-1]], "event_id": evs, "pass": True,
                 "hs_digest": [f"h{e}" for e in evs], "n_tops": [[1, 1] for _ in evs],
                 "top_decays": [["b", "b"] for _ in evs],
                 "n_interactions": [11] * 5, "n_tracks": rng.integers(90, 110, 5).tolist()}
            for m in cv.MULTS:
                s.setdefault(m, rng.integers(40, 60, 5).tolist())
            out.append(s)
        if mod:
            mod(out)
        return out
    R = lambda S: {r.check: r for r in cv.reduce(S, 100, 5, 10)}
    res = R(summaries())
    record("reduce_clean", "reduce", "all pass", {n: r.details[:1] for n, r in res.items() if not r.passed},
           all(r.passed for r in res.values()))
    for name, mod, check, reason in (
            ("duplicate_hard_scatter", lambda S: S[3]["hs_digest"].__setitem__(4, "h0"), "duplicate_hard_scatter", "same hard process"),
            ("missing_chunk", lambda S: S.pop(2), "release_complete", "no summary"),
            ("failed_chunk", lambda S: S[1].__setitem__("pass", False), "release_complete", "did not pass"),
            ("one_top", lambda S: S[0]["n_tops"].__setitem__(1, [1, 0]), "tops", "exactly one top and one anti-top"),
            ("same_sign_tops", lambda S: S[0]["n_tops"].__setitem__(2, [2, 0]), "tops", "exactly one top and one anti-top"),
            ("extra_chunk", lambda S: S.append(dict(S[0], chunk=20)), "release_complete", "outside the release"),
            ("period_shift", lambda S: S[2].__setitem__("n_tracks", [400] * 5), "period_homogeneity", "n_tracks"),
            ("pileup_off", lambda S: [s.__setitem__("n_interactions", [15] * 5) for s in S], "pileup", "mean interactions"),
            # Codex re-review finding 3: one fingerprint and one top count kept, a multiplicity removed
            ("truncated_hs_digest", lambda S: S[0].__setitem__("hs_digest", S[0]["hs_digest"][:1]), "release_complete", "has 1 values"),
            ("truncated_n_tops", lambda S: S[0].__setitem__("n_tops", S[0]["n_tops"][:1]), "release_complete", "has 1 values"),
            ("absent_multiplicity", lambda S: S[0].pop("n_tracks"), "release_complete", "n_tracks absent"),
            ("none_multiplicity", lambda S: S[4]["n_cells"].__setitem__(2, None), "release_complete", "without a value"),
            ("top_decay_wrong", lambda S: S[5]["top_decays"].__setitem__(0, ["b", "bad:[-24, 5]"]), "top_decays", "do not decay"),
            ("top_decay_non_b_excess", lambda S: [s.__setitem__("top_decays", [["s", "b"]] * 5) for s in S], "top_decays", "non-b top decays")):
        r = R(summaries(mod)).get(check)
        record(f"reduce_{name}", check, f"fail: {reason}", r.to_dict() if r else "not run",
               r is not None and not r.passed and any(reason in d for d in r.details))
    # the production tracking bound never passes without its frozen paired population
    r = cv.tracking_bound("hard_scatter", base, base, 1280, runs=[])
    record("tracking_bound_empty_sample", "production_tracking_bound", "fail: no paired events", r.to_dict(),
           not r.passed and any("no paired events" in d for d in r.details))
    def codex_demo(S):
        S[0]["hs_digest"] = S[0]["hs_digest"][:1]; S[0]["n_tops"] = S[0]["n_tops"][:1]; S[0].pop("n_tracks")
    res = R(summaries(codex_demo))
    record("reduce_codex_truncated_summary", "reduce", "release_complete fails", {n: r.details[:2] for n, r in res.items()},
           not res["release_complete"].passed)

    extra_cases(work, base, clean, rd, nev, chunk, prefix, objects, contract_dir, record, vc, mutated, expect)


def _set(t, col, rows):
    return t.set_column(t.schema.get_field_index(col), col, pa.array(rows, t.schema.field(col).type))


def extra_cases(work, base, clean, rd, nev, chunk, prefix, objects, contract_dir, record, vc, mutated, expect):
    """Round-r4 cases: D7 vertex rule, D8 truth base and zero dangling ids, exact carried windows (finding 11),
    E1 value and relation checks (finding 13), resources in production, P5 population (finding 3)."""
    import os
    import checks
    import released_endpoint as rel
    import tracking_metrics as tm
    win1 = cv.chunk_window(1, chunk, nev)

    # ---- D7: a non-PSD vertex holding a track with a non-positive variance is counted; without one it fails
    def d7_case(name, defect_track):
        c = mutated(name)
        fv = next((c / "parquet/reco/vertices").glob("*events0000003-0000005.parquet"))
        V = pq.read_table(fv)
        ev = V.column("event_id").to_pylist()
        i = next(k for k, x in enumerate(V.column("track_ids").to_pylist()) if x and x[0])
        e, tid = ev[i], V.column("track_ids")[i].as_py()[0][0]
        yy = V.column("cov_yy").to_pylist(); yy[i][0] = -abs(yy[i][0]) - 1e-6
        pq.write_table(_set(V, "cov_yy", yy), fv)
        if defect_track:
            ft = next((c / "parquet/reco/tracks").glob("*events0000003-0000005.parquet"))
            T = pq.read_table(ft)
            j = T.column("event_id").to_pylist().index(e)
            zz = T.column("cov_z0_z0").to_pylist(); zz[j][tid] = -6.07e-4
            pq.write_table(_set(T, "cov_z0_z0", zz), ft)
        view, _, _ = cv.chunk_view(c, prefix, win1, objects, (), None, str(base))
        r = cv.track_numeric_d6(view, ("tracks",), ceiling=1.0)
        vc_ = checks.vertices_content(view, d7_counted={tuple(x) for x in r.info.get("d7_vertices", [])} if r.passed else set())
        return r, vc_, (e, 0, tid)
    r, vcr, (e, v, tid) = d7_case("d7_attributed", True)
    record("chunk_d7_vertex_counted", "track_numeric_d6+vertices_content", "both pass, 1 counted vertex with its track",
           {"d6": r.to_dict(), "vertices_content": vcr.to_dict()},
           r.passed and vcr.passed and r.info.get("n_non_psd_vertices") == 1
           and r.info["non_psd_vertex"][0] == (e, v, [tid]) and vcr.info["d7_counted"] == [[e, v]])
    r, vcr, _ = d7_case("d7_unattributed", False)
    record("chunk_d7_vertex_without_defective_track", "track_numeric_d6", "fail: without a counted defective track",
           r.to_dict(), not r.passed and any("without a counted defective track" in d for d in r.details) and not vcr.passed)

    # ---- D8: truth base superset (base = the clean truth with one row removed, i.e. the v1 drop)
    tb = base / "truth_base"
    tb.mkdir(exist_ok=True)
    for f in (clean / "parquet/truth/particles").glob("*.parquet"):
        t = pq.read_table(f)
        if "events0000003-0000005" in f.name:
            pid = t.column("particle_id").to_pylist()
            drop = len(pid[1]) - 1                    # event 4: last particle absent from the base
            t = pa.table({c: pa.array([x if k != 1 else x[:drop] for k, x in enumerate(t.column(c).to_pylist())]
                                      if c != "event_id" else t.column(c).to_pylist(), t.schema.field(c).type)
                          for c in t.column_names}, schema=t.schema)
            dropped_id = pid[1][drop]
        pq.write_table(t, tb / f.name)
    view, _, _ = cv.chunk_view(clean, prefix, win1, objects, (), None, str(base))
    r = cv.truth_base_superset(view, tb, win1)
    record("chunk_d8_truth_base_added_row", "truth_base_superset", "pass, 1 added row", r.to_dict(),
           r.passed and r.info["n_added"] == 1 and r.info["added"] == [(4, dropped_id)])
    bad = base / "truth_base_changed"; shutil.copytree(tb, bad)
    f = next(bad.glob("*events0000003-0000005.parquet")); t = pq.read_table(f)
    px = t.column("px").to_pylist(); px[0][0] = float(np.float32(px[0][0]) * np.float32(1.0000002))
    pq.write_table(_set(t, "px", px), f)
    r = cv.truth_base_superset(view, bad, win1)
    expect("d8_truth_base_value_changed", {"truth_base_superset": r}, "truth_base_superset", "column px")
    c = mutated("d8_released_drops_base_row")
    f = next((c / "parquet/truth/particles").glob("*events0000003-0000005.parquet")); t = pq.read_table(f)
    t = pa.table({cc: pa.array([x if k != 0 else x[1:] for k, x in enumerate(t.column(cc).to_pylist())]
                               if cc != "event_id" else t.column(cc).to_pylist(), t.schema.field(cc).type)
                  for cc in t.column_names}, schema=t.schema)
    pq.write_table(t, f)
    v2, _, _ = cv.chunk_view(c, prefix, win1, objects, (), None, str(base))
    r = cv.truth_base_superset(v2, tb, win1)
    expect("d8_base_row_missing", {"truth_base_superset": r}, "truth_base_superset", "truth-base particles missing")
    # the mandatory check through verify_chunk: absent -> coverage fails; present and clean -> pass
    res = cv.verify_chunk(clean, prefix, 1, chunk, nev, RUN_SIZE, rd, objects, contract_dir, "particles_pu200",
                          carried=(), tmpdir=str(base), require_p11=False, truth_base=tb)
    names = {x.check: x for x in res}
    record("chunk_d8_truth_base_in_verify_chunk", "verify_chunk", "all pass incl. truth_base_superset",
           {n: x.details[:1] for n, x in names.items() if not x.passed},
           all(x.passed for x in res) and "truth_base_superset" in names)
    cov = cv.coverage([x for x in res if x.check != "truth_base_superset"], 3, objects, False, True)
    record("chunk_d8_truth_base_mandatory", "coverage", "fail: truth_base_superset did not run", cov.to_dict(),
           not cov.passed and any("truth_base_superset" in d for d in cov.details))
    # zero dangling ids (links): a simhit and a track majority pointing to a particle absent from truth
    for name, obj, col, reason in (("d8_simhit_dangling", "truth/tracker_simhits", "particle_id", "simhit particle ids not in truth"),
                                   ("d8_majority_dangling", "reco/tracks", "majority_particle_id", "majority ids not in truth")):
        c = mutated(name)
        f = next((c / f"parquet/{obj}").glob("*events0000003-0000005.parquet")); t = pq.read_table(f)
        x = t.column(col).to_pylist(); k = next(i for i, y in enumerate(x) if y); x[k][0] = 987654
        pq.write_table(_set(t, col, x), f)
        expect(name, vc(c), "links", reason)

    # ---- carried windows (finding 11): exact physical names, tiling, cut and production releases
    def carried_view(names, window, frozen=None, rm=()):
        d = base / f"carried_{window[0]}_{window[1]}_{len(names)}_{len(rm)}_{frozen is not None}" / "parquet/truth/particles"
        shutil.rmtree(d.parents[2], ignore_errors=True); d.mkdir(parents=True)
        for n in names:
            if n not in rm:
                (d / n).write_bytes(b"")
        fz = {"particles": [str(d / n) for n in (frozen if frozen is not None else [])]} if frozen is not None else None
        v, spec, probs = cv.chunk_view(d.parents[2], "p.v23", window, ["particles"], ("particles",), None, str(base),
                                       carried_frozen=fz)
        inv = checks.inventory(v, ["particles"], window[0], window[1], 100, "p.v23", spec)
        return probs, inv
    nm = lambda a, b: f"p.v1.truth.particles.events{a}-{b}.parquet"
    for name, names, window in (("pu200_reh_chunk24_cut_release", [nm(2300, 2399), nm(2400, 2499)], cv.chunk_window(24, 100, 2496)),
                                ("pu200_prod_chunk999", [nm(99800, 99899), nm(99900, 99999)], cv.chunk_window(999, 100, 100000)),
                                ("pu0_chunk10", [nm(9000, 9999), nm(10000, 10239)], cv.chunk_window(10, 1000, 10240))):
        probs, inv = carried_view(names, window, frozen=names)
        record(f"carried_{name}", "chunk_view+inventory", "pass", {"problems": probs, "inventory": inv.to_dict()},
               not probs and inv.passed and inv.examined == 1)
    probs, _ = carried_view([nm(2400, 2499)], (2400, 2495), frozen=[nm(2400, 2499)], rm=(nm(2400, 2499),))
    record("carried_frozen_shard_missing", "chunk_view", "problem: frozen carried shard missing", probs,
           any("frozen carried shard" in p_ for p_ in probs))
    probs, _ = carried_view([nm(2400, 2499), nm(2450, 2549)], (2400, 2495), frozen=[nm(2400, 2499)])
    record("carried_unfrozen_shard_on_disk", "chunk_view", "problem: not a frozen carried shard", probs,
           any("not a frozen carried shard" in p_ for p_ in probs))
    probs, _ = carried_view([nm(2400, 2449), nm(2460, 2499)], (2400, 2499), frozen=[nm(2400, 2449), nm(2460, 2499)])
    record("carried_gap", "chunk_view", "problem: do not tile", probs, any("do not tile" in p_ for p_ in probs))
    # a missing expected event inside a carried shard (fixture: particles carried; event 4 removed)
    c = mutated("carried_missing_event")
    f = next((c / "parquet/truth/particles").glob("*events0000003-0000005.parquet")); t = pq.read_table(f)
    t = t.filter(pa.array([e != 4 for e in t.column("event_id").to_pylist()]))
    pq.write_table(t, f)
    v3, spec, probs = cv.chunk_view(c, prefix, win1, objects, ("particles",), None, str(base))
    r = checks.event_identity(v3, ["particles"], win1[0], win1[1], None, spec)
    record("carried_missing_event", "event_identity", "fail: expected events missing", r.to_dict(),
           not r.passed and any("expected events missing" in d for d in r.details))

    # ---- E1 values and relations (finding 13)
    inf, nan = float("inf"), float("nan")
    cases = [("close_finite_vs_inf_source", rel._close([inf], [1.0], 1e-6), [False]),
             ("close_inf_vs_inf", rel._close([inf], [inf], 1e-6), [False]),
             ("close_nan_vs_nan", rel._close([nan], [nan], 1e-6), [False]),
             ("close_nan_vs_nan_declared", rel._close([nan], [nan], 1e-6, nan_ok=True), [True]),
             ("close_equal", rel._close([1.0, 2.0], [1.0, 2.0], 1e-6), [True, True]),
             ("close_length_mismatch", rel._close([1.0, 2.0], [1.0], 1e-6).all(), False)]
    for name, got, want in cases:
        g = np.asarray(got).tolist()
        record(f"e1_{name}", "released_endpoint._close", want, g, g == want)
    for name, args_, want in (("offsets_ok", ([0, 2, 2], [2, 2, 5], 5), True),
                              ("offsets_gap", ([0, 3], [2, 5], 5), False),
                              ("offsets_overlap", ([0, 1], [2, 5], 5), False),
                              ("offsets_short", ([0, 2], [2, 4], 5), False),
                              ("offsets_negative", ([-1, 2], [2, 5], 5), False),
                              ("offsets_lengths", ([0, 2], [2], 5), False),
                              ("offsets_empty", ([], [], 0), True)):
        g = rel._offsets_ok(*args_)
        record(f"e1_{name}", "released_endpoint._offsets_ok", want, g, g == want)
    # production verification without approved resources fails before any check
    res = cv.verify_chunk(clean, prefix, 1, chunk, nev, RUN_SIZE, rd, objects, contract_dir, "particles_pu200",
                          carried=(), tmpdir=str(base), require_p11=True, require_resources=True)
    pre = next(x for x in res if x.check == "chunk_view")
    record("chunk_production_without_resources", "chunk_view", "fail: no approved Pandora resources", pre.to_dict(),
           not pre.passed and any("no approved Pandora resources" in d for d in pre.details))

    # ---- P5 population (finding 3), synthetic per-event counts
    NB = tm.NB
    def counts(conclusive, delta=0.0):
        den = np.zeros(NB); num = np.zeros(NB)
        if conclusive:
            for b in range(NB):
                if divmod(b, len(tm.ETA) - 1)[0] >= 2:      # pT >= 1 GeV bins
                    den[b] = 20; num[b] = 18 - delta
        z = np.zeros(NB)
        return (num, den, z.copy(), z.copy(), den.copy(), {})
    orig, orig_read = tm.per_event_counts, cv.read_native_arm
    no_read = lambda d: ({}, {})      # synthetic counts: no tables on disk

    def run_p5(campaign, conclusive, runs=None, drop=None, run_size=64, extra=None):
        def fake(d, tables=None):
            n = int(Path(d).name)
            ev = {e: counts(conclusive) for e in range(run_size) if (n, e) != drop}
            for e in (extra or {}).get(n, []):
                ev[e] = counts(conclusive)
            return ev, []
        tm.per_event_counts, cv.read_native_arm = fake, no_read
        try:
            return cv.tracking_bound(campaign, base, Path(f"{base}_cand"), run_size, runs)   # two arms, no files read
        finally:
            tm.per_event_counts, cv.read_native_arm = orig, orig_read
    r = run_p5("full_pileup", True)
    record("p5_frozen_population_pass", "production_tracking_bound", "pass on 2080 paired events", r.to_dict(),
           r.passed and r.info["paired_events"] == 2080 and r.info["n_conclusive_p5_bins"] > 0)
    for name, kw, reason in (("p5_zero_conclusive_bins", dict(conclusive=False), "zero conclusive P5 bins"),
                             ("p5_only_run_1562", dict(conclusive=True, runs=[1562]), "not the frozen sample"),
                             ("p5_missing_event", dict(conclusive=True, drop=(50, 7)), "released local events absent"),
                             # r8 C3 (Codex r7 finding 3): local event 64 of run 0 standing in for missing local
                             # event 0 of run 50 (global 3200) is refused before the merge
                             ("p5_local_id_out_of_range", dict(conclusive=True, drop=(50, 0), extra={0: [3200]}),
                              "outside 0-63"),
                             ("p5_local_id_64_of_previous_run", dict(conclusive=True, drop=(1, 0), extra={0: [64]},
                                                                     runs=[0, 1]),
                              "outside 0-63"),
                             ("p5_repeated_run", dict(conclusive=True, runs=[0, 0]), "repeats a run")):
        r = run_p5("full_pileup", **kw)
        record(name, "production_tracking_bound", f"fail: {reason}", r.to_dict(),
               not r.passed and any(reason in d for d in r.details))
    # PU200 run 1562 is clipped to entries 0-31: its entries 32-63 are not released and are not a problem
    r = run_p5("full_pileup", True, drop=(1562, 40))
    record("p5_clipped_last_run", "production_tracking_bound", "pass: run 1562 needs entries 0-31 only",
           {"passed": r.passed, "details": r.details[:3]}, r.passed and r.info["paired_events"] == 2080)
    r = run_p5("full_pileup", True, drop=(1562, 31))
    record("p5_clipped_last_run_missing_released", "production_tracking_bound", "fail: run 1562 entry 31 absent",
           r.to_dict(), not r.passed and any("run 1562" in d and "absent" in d for d in r.details))
    r = run_p5("hard_scatter", True, run_size=1280)
    record("p5_pu0_frozen_population_pass", "production_tracking_bound", "pass on 10240 paired events",
           {k: v for k, v in r.to_dict().items() if k != "info"}, r.passed and r.info["paired_events"] == 10240)

    # ---- r7: per-campaign P5 rule (PU200 no significant loss, PU0 signed production rule), full-release check
    def counts2(delta, gain=0.0):
        den = np.zeros(NB); num = np.zeros(NB)
        for b in range(NB):
            i = divmod(b, len(tm.ETA) - 1)[0]
            if i >= 2:
                den[b] = 20; num[b] = 18 - delta
            elif i == 0 and gain:          # the 0.7-0.8 GeV bins (P4 gain)
                den[b] = 20; num[b] = 10 + gain
        z = np.zeros(NB)
        return (num, den, z.copy(), z.copy(), den.copy(), {})

    def run_arms(fn, campaign, cand_delta, run_size=64, gain=0.0, **kw):
        def fake(d, tables=None):
            n = int(Path(d).name)
            cand = "cand" in Path(d).parts
            return {e: counts2(cand_delta(n) if cand else 0.0, gain if cand else 0.0) for e in range(run_size)}, []
        tm.per_event_counts, cv.read_native_arm = fake, no_read
        try:
            return fn(campaign, base / "ref", base / "cand", run_size, **kw)
        finally:
            tm.per_event_counts, cv.read_native_arm = orig, orig_read
    r = run_arms(cv.tracking_bound, "full_pileup", lambda n: 1.0)
    record("p5_pu200_significant_loss_fails", "production_tracking_bound", "fail: no_significant_loss rule", r.to_dict(),
           not r.passed and r.thresholds["rule"] == "no_significant_loss"
           and any("no_significant_loss" in d for d in r.details))
    # run-level spread around zero: the interval straddles 0 with a lower bound below -0.002
    spread = lambda n: (1.0 if (n // 50) % 2 else -1.0) if n != 1562 else 0.0
    r = run_arms(cv.tracking_bound, "full_pileup", spread)
    lows = [b["lower"] for b in r.info["gate_info"]["p5_conclusive"]]
    record("p5_pu200_insignificant_change_passes", "production_tracking_bound",
           "pass under no_significant_loss with lower bounds <= -0.002", {"passed": r.passed, "min_lower": min(lows)},
           r.passed and min(lows) <= -0.002)
    r = run_arms(cv.tracking_bound, "hard_scatter", lambda n: 1.0 if n % 2 else -1.0, run_size=1280)
    record("p5_pu0_keeps_signed_rule", "production_tracking_bound", "fail: production rule", r.thresholds,
           not r.passed and r.thresholds["rule"] == "production" and any("production rule" in d for d in r.details))

    def rel(cand_delta, gain=4.0, runs=range(100), release_events=6400, ref="ref", cand="cand"):
        def fn(campaign, b_ref, b_cand, run_size):
            return cv.release_check(campaign, base / ref, base / cand, run_size, release_events, list(runs))
        return run_arms(fn, "full_pileup", cand_delta, gain=gain)
    r = rel(lambda n: 0.0)
    record("release_check_every_run", "release_tracking_check", "pass on 100 runs, 6400 events",
           {k: v for k, v in r.to_dict().items() if k != "info"},
           r.passed and r.info["n_runs"] == 100 and r.info["paired_events"] == 6400)
    r = rel(lambda n: 1.0 if n == 7 else 0.0)
    record("release_check_population_and_tables", "release_tracking_check", "binned P6 table written",
           {"p6_bins": len(r.info["gate_info"]["p6_bins"]), "passed": r.passed}, len(r.info["gate_info"]["p6_bins"]) > 0)
    # r8 C1: an arm compared with itself fails (same directory, or equal counts in every event)
    r = rel(lambda n: 0.0, ref="cand")
    record("release_check_same_dir_fails", "release_tracking_check", "fail: self-comparison", r.details[:3],
           not r.passed and any("self-comparison" in d for d in r.details))
    r = rel(lambda n: 0.0, gain=0.0, cand="cand2")
    record("release_check_equal_arms_fail", "release_tracking_check", "fail: equal counts (self-comparison)",
           r.details[:3], not r.passed and any("equal counts in every paired event" in d for d in r.details))
    # r8 (Codex r7 finding 8): a P4/P6/P7 failure outside the D2 bins fails the release check even if P5 passes
    r = rel(lambda n: -1.0, gain=0.0)
    record("release_check_failure_outside_d2_fails", "release_tracking_check", "fail: outside the signed exceptions",
           r.details[:3], not r.passed and any("outside the signed exceptions (D2)" in d for d in r.details))

    # r8 C1: tracking_release takes its population from the frozen launch record only
    import hashlib, json as _json, run_checks
    def rec_file(name, **over):
        cr = {"version_dir": str(base / "cand"), "run_size": 64, "release_events": 6400, "n_runs": 100}
        rec = {"campaigns": {"full_pileup": {**cr, **over.pop("cr", {})}},
               "tracking_reference": {"full_pileup": {"version_dir": str(base / over.pop("ref", "ref"))}},
               "tracking_p5_rule": {"full_pileup": over.pop("rule", "no_significant_loss")},
               "verifier": {"digests": over.pop("digests", run_checks.verifier_digests())}}
        rec["digest"] = hashlib.sha256(cv._canonical(rec)).hexdigest()
        p = work / f"launch_{name}.json"
        p.write_text(_json.dumps(rec))
        return p, rec["digest"]

    def run_rec(name, **over):
        p, d = rec_file(name, **over)
        return run_arms(lambda c, *a: cv.tracking_release(c, p, d), "full_pileup", lambda n: 0.0, gain=4.0)
    r = run_rec("good")
    record("release_from_record_pass", "release_tracking_check", "pass, population from the record",
           {"passed": r.passed, "details": r.details[:3], "pop": r.info.get("population")},
           r.passed and r.info["paired_events"] == 6400 and r.info["population"]["n_runs"] == 100)
    for name, over, reason in (("partial_record", dict(cr={"n_runs": 1}), "freezes 1"),
                               ("rehearsal_unit_ranges", dict(cr={"unit_ranges": {"digitization": [0, 0]}}), "subset of the units"),
                               ("self_reference", dict(ref="cand"), "self-comparison"),
                               ("other_rule", dict(rule="production"), "P5 rule"),
                               ("other_verifier", dict(digests={"x.py": "0" * 64}), "another verifier")):
        r = run_rec(name, **over)
        record(f"release_from_record_{name}", "release_tracking_check", f"fail: {reason}", r.details[:3],
               not r.passed and any(reason in d for d in r.details))
    p, d = rec_file("digest")
    try:
        cv.tracking_release("full_pileup", p, "0" * 64)
        ok = False
    except SystemExit:
        ok = True
    record("release_from_record_wrong_digest", "release_tracking_check", "refused: launch digest", ok, ok)

    # r8 C2: counts and sha256 from the same explicit native file list; other layouts are not read
    rdir = work / "c2" / "runs" / "0"
    shutil.rmtree(work / "c2", ignore_errors=True)
    cols = {"particles": {"event_id": [0], "particle_id": [1], "charge": [1.0], "px": [1.0], "py": [0.0], "pz": [0.0],
                          "primary": [True]},
            "tracker_simhits": {"event_id": [0], "particle_id": [[1]]}, "tracker_hits": {"event_id": [0], "particle_ids": [[[1]]]},
            "tracks": {"event_id": [0], "hit_ids": [[0]], "hit_outlier": [[False]], "qop": [[1.0]], "theta": [[1.0]]}}
    for o, c in cols.items():
        (rdir / o).mkdir(parents=True)
        pq.write_table(pa.table(c), rdir / o / f"{o}.parquet")
        (rdir / "parquet" / cv.GROUP[o] / o).mkdir(parents=True)          # a stray packaged layout in the run dir
        pq.write_table(pa.table({k: v * 2 for k, v in c.items()}), rdir / "parquet" / cv.GROUP[o] / o / "x.parquet")
    tables, hashes = cv.read_native_arm(rdir)
    want = {str(rdir / o / f"{o}.parquet"): hashlib.sha256((rdir / o / f"{o}.parquet").read_bytes()).hexdigest() for o in cols}
    good = hashes == want and all(tables[o].num_rows == 1 for o in cols)
    record("p5_inputs_one_file_list", "read_native_arm", "hashes = the native files counted; stray layout ignored",
           {"hashes": len(hashes), "rows": {o: tables[o].num_rows for o in tables}}, good)
    try:
        tm.gate_decisions({}, {}, 64, rule="other")
        ok = False
    except ValueError:
        ok = True
    record("unknown_p5_rule_raises", "tracking_metrics.gate_decisions", "ValueError", ok, ok)
