"""Primary-vertex benchmark scorer (PILOT_PLAN_v2 section 6). Uses only released tables: truth/particles,
truth/tracker_simhits, reco/vertices. ACTS truth labels in reco/vertices are NOT used, so any vertex finder's
output in the same format can be scored.

Truth: interaction = vertex_primary >= 1 (HS = 1); position = median production point of its primary
particles; reconstructable = >= 2 charged primaries with pT > 0.7 GeV, |eta| < 3.5, >= 6 simulated hits in
distinct (volume, layer) pairs.
Assignment per event: maximum-cardinality, then minimum total |dz| matching between reco vertices and
reconstructable interactions (Hungarian with a forbidden-edge cost larger than any sum of allowed costs), an
edge allowed only if |dz| <= d_max. d_max is FIXED (0.1 mm by default), not taken from the finder's
covariance, so a finder cannot widen its own matching radius. Ties: larger sum_pt2 first, then lower index.
Every reco vertex falls in exactly one category: assigned, excess (unassigned, an assigned interaction within
d_max), displaced (unassigned, no interaction within d_max but an assigned one within d_disp = 5 mm in z;
typically heavy-flavour decay vertices; reported, not gated), unmatched (none of these).
Metrics:
  hs_reco_eff     events with a reco vertex assigned to the HS / events with a reconstructable HS
  hs_sel_eff      events whose highest-sum_pt2 vertex is assigned to the HS / same denominator
  truth_eff       assigned interactions / reconstructable interactions
  unmatched_rate  unassigned reco vertices with no reconstructable interaction within d_max / reco vertices
  excess_rate     unassigned reco vertices whose nearest interaction within d_max is assigned / reco vertices
  merged_rate     unassigned interactions whose nearest reco vertex within d_max is assigned elsewhere /
                  reconstructable interactions
  resolution      HS-assigned vertex minus HS position per coordinate and n_tracks bin: median, robust sigma
                  (1.4826 MAD), fraction beyond 5 robust sigma, pull robust sigma (residual / own sigma)
An event with a reconstructable HS and no vertex row is a failure of the table (raised), an event with an
empty vertex row is an efficiency miss.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from vlib import Result, by_event, read_object

NTRK_BINS = [1, 5, 10, 20, 40, 10**9]


def robust_sigma(x):
    x = np.asarray(x, dtype=np.float64)
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")


def score_event(truth, reco, dmax_mm=0.1, ddisp_mm=5.0):
    """truth: list of dicts {id, x, y, z, reconstructable}; reco: list of dicts {x, y, z, sum_pt2, ...}.
    Returns counts (each reco vertex in exactly one of assigned/excess/displaced/unmatched), 'assign'
    {reco index: truth id} and 'sel' (index of max sum_pt2, lowest index on ties, or None)."""
    T = [t for t in truth if t["reconstructable"]]
    nr, nt = len(reco), len(T)
    spt0 = [v["sum_pt2"] for v in reco]
    out = {"n_reco": nr, "n_truth": nt, "assigned": 0, "unmatched": 0, "excess": 0, "displaced": 0, "merged": 0,
           "assign": {}, "sel": int(np.argmax(spt0)) if nr else None}
    if nr == 0:
        return out
    dmax = np.full(nr, float(dmax_mm))
    zr = np.array([v["z"] for v in reco]); zt = np.array([t["z"] for t in T]) if nt else np.zeros(0)
    D = np.abs(zr[:, None] - zt[None, :]) if nt else np.zeros((nr, 0))
    allowed = D <= dmax[:, None]
    if nt:
        # Total, order-invariant tie policy: reco vertices ranked by (-sum_pt2, z, x, y), interactions by id;
        # among equal-distance assignments the pairing that matches reco rank to interaction rank wins, so the
        # highest-sum_pt2 vertex goes to the HS (id 1) when distances tie.
        keys = [(-v["sum_pt2"], v["z"], v.get("x", 0.0), v.get("y", 0.0)) for v in reco]
        rank_r = np.empty(nr); rank_r[sorted(range(nr), key=lambda a: keys[a])] = np.arange(nr)
        rank_t = np.empty(nt); rank_t[sorted(range(nt), key=lambda j: T[j]["id"])] = np.arange(nt)
        # documented rule: max pairs, then min total |dz| (1e-7 mm units), then reco vertices in rank order each
        # take the lowest-rank interaction (or none) that keeps an optimum. Whole-event problem (no components).
        Q = np.rint(D / 1e-7)
        pen = float(Q[allowed].sum()) + 1.0

        def opt(free):
            c = np.where(free, Q, pen)
            a_, b_ = linear_sum_assignment(c)
            pr = {(int(x), int(y)) for x, y in zip(a_, b_) if free[x, y]}
            return (len(pr), sum(Q[x, y] for x, y in pr)), pr
        best, pairs = opt(allowed)
        free = allowed.copy()
        for a in sorted(range(nr), key=lambda x: rank_r[x]):
            for b in sorted(np.flatnonzero(free[a]), key=lambda y: rank_t[y]) + [None]:
                f2 = free.copy(); f2[a] = False
                if b is not None:
                    f2[:, b] = False; f2[a, b] = True
                val, pr = opt(f2)
                if val == best and (b is None or (a, int(b)) in pr):
                    free, pairs = f2, pr
                    break
        for a, b in sorted(pairs):
            out["assign"][a] = T[b]["id"]
    out["assigned"] = len(out["assign"])
    assigned_truth = set(out["assign"].values())
    for a in range(nr):
        if a in out["assign"]:
            continue
        near = np.flatnonzero(allowed[a]) if nt else []
        if len(near) and any(T[j]["id"] in assigned_truth for j in near):
            out["excess"] += 1          # an extra vertex at an interaction that already has one
        elif nt and any(T[j]["id"] in assigned_truth and D[a, j] <= ddisp_mm for j in range(nt)):
            out["displaced"] += 1       # beyond d_max but within d_disp of an assigned interaction
        else:
            out["unmatched"] += 1
    for j, t in enumerate(T):
        if t["id"] in assigned_truth:
            continue
        near = np.flatnonzero(allowed[:, j])
        if len(near):
            nearest = near[np.argmin(D[near, j])]
            out["merged"] += int(nearest) in out["assign"]
    return out


def assign_oracle(truth, reco, dmax_mm=0.1):
    """Exhaustive optimum of the documented lexicographic rule (small events only; for the self-test)."""
    import itertools
    T = [t for t in truth if t["reconstructable"]]
    keys = sorted(range(len(reco)), key=lambda a: (-reco[a]["sum_pt2"], reco[a]["z"], reco[a].get("x", 0.0), reco[a].get("y", 0.0)))
    rr = {a: i for i, a in enumerate(keys)}
    rt = {j: i for i, j in enumerate(sorted(range(len(T)), key=lambda j: T[j]["id"]))}
    edges = [(a, j) for a in range(len(reco)) for j in range(len(T)) if abs(reco[a]["z"] - T[j]["z"]) <= dmax_mm]
    best, best_key = {}, None
    for k in range(len(edges) + 1):
        for sel in itertools.combinations(edges, k):
            if len({a for a, _ in sel}) < k or len({j for _, j in sel}) < k:
                continue
            m = {a: rt[j] for a, j in sel}
            key = (-k, sum(round(abs(reco[a]["z"] - T[j]["z"]) / 1e-7) for a, j in sel), tuple(m.get(a, len(T)) for a in keys))
            if best_key is None or key < best_key:
                best_key, best = key, {a: T[j]["id"] for a, j in sel}
    return best


def truth_interactions(P, S, ip, is_, e):
    """Interactions of one event from truth/particles and truth/tracker_simhits rows."""
    p = {c: P.column(c)[ip[e]].as_py() for c in ("particle_id", "charge", "px", "py", "pz", "vx", "vy", "vz",
                                                   "vertex_primary", "primary")}
    vp = np.array(p["vertex_primary"], dtype=np.int64)
    prim = np.array(p["primary"], dtype=bool)
    px, py, pz = (np.array(p[c], dtype=np.float64) for c in ("px", "py", "pz"))
    pt = np.hypot(px, py)
    aeta = np.abs(np.arcsinh(pz / np.maximum(pt, 1e-12)))
    sp = np.array(S.column("particle_id")[is_[e]].as_py(), dtype=np.uint64)
    vol = np.array(S.column("volume_id")[is_[e]].as_py(), dtype=np.int64)
    lay = np.array(S.column("layer_id")[is_[e]].as_py(), dtype=np.int64)
    layers = {}
    for a, v, l in zip(sp.tolist(), vol.tolist(), lay.tolist()):
        layers.setdefault(a, set()).add((v, l))
    nlay = np.array([len(layers.get(int(x), ())) for x in p["particle_id"]])
    good = prim & (np.abs(np.array(p["charge"])) > 0) & (pt > 0.7) & (aeta < 3.5) & (nlay >= 6)
    out = []
    for v in np.unique(vp[prim & (vp >= 1)]):
        m = prim & (vp == v)
        out.append({"id": int(v), "x": float(np.median(np.array(p["vx"])[m])), "y": float(np.median(np.array(p["vy"])[m])),
                    "z": float(np.median(np.array(p["vz"])[m])), "reconstructable": int((good & (vp == v)).sum()) >= 2})
    return out


def score_candidate(cand, dmax_mm=0.1):
    P = read_object(cand, "particles", ["event_id", "particle_id", "charge", "px", "py", "pz", "vx", "vy", "vz",
                                        "vertex_primary", "primary"])
    S = read_object(cand, "tracker_simhits", ["event_id", "particle_id", "volume_id", "layer_id"])
    V = read_object(cand, "vertices")
    ip, is_, iv = by_event(P), by_event(S), by_event(V)
    return score_tables(P, S, V, ip, is_, iv, dmax_mm)


def vertices_from_ntuple(path):
    """reco/vertices-like table read directly from RootVertexNTupleWriter output (independent of the packager)."""
    import pyarrow as pa
    import uproot
    a = uproot.open(path)["vertexing"].arrays(["event_nr", "recoX", "recoY", "recoZ", "covXX", "covYY", "covZZ",
                                                "sumPt2", "nTracksRecoVtx"], library="np")
    names = {"x": "recoX", "y": "recoY", "z": "recoZ", "cov_xx": "covXX", "cov_yy": "covYY", "cov_zz": "covZZ",
             "sum_pt2": "sumPt2", "n_tracks": "nTracksRecoVtx"}
    cols = {"event_id": pa.array(np.asarray(a["event_nr"], dtype=np.int64))}
    for k, b in names.items():
        cols[k] = pa.array([list(np.asarray(x, dtype=np.float64)) for x in a[b]])
    return pa.table(cols)


def score_run_dir(run_dir, dmax_mm=0.1):
    """Score a native run dir: particles/ and tracker_simhits/ parquet plus performance_vertexing.root."""
    from pathlib import Path
    P = read_object(run_dir, "particles", ["event_id", "particle_id", "charge", "px", "py", "pz", "vx", "vy", "vz",
                                           "vertex_primary", "primary"])
    S = read_object(run_dir, "tracker_simhits", ["event_id", "particle_id", "volume_id", "layer_id"])
    V = vertices_from_ntuple(Path(run_dir) / "performance_vertexing.root")
    return score_tables(P, S, V, by_event(P), by_event(S), by_event(V), dmax_mm)


def score_runs(run_dirs, dmax_mm=0.1):
    """Pool several native run dirs (events keyed per run, so ids may repeat across runs)."""
    agg_all, res_all = None, None
    for rd in run_dirs:
        agg, res = score_run_dir(rd, dmax_mm)
        if agg_all is None:
            agg_all, res_all = agg, res
            continue
        for k, v in agg.items():
            agg_all[k] = agg_all[k] + v
        for k, v in res.items():
            res_all[k] = res_all[k] + v
    return agg_all, res_all


def score_tables(P, S, V, ip, is_, iv, dmax_mm=0.1):
    agg = {"events_hs": 0, "hs_reco": 0, "hs_sel": 0, "truth": 0, "assigned": 0, "reco": 0, "unmatched": 0,
           "excess": 0, "displaced": 0, "merged": 0, "missing_rows": 0, "ntruth_hist": []}
    res = {c: [] for c in ("x", "y", "z", "px", "py", "pz", "ntrk")}
    agg.setdefault("missing_truth", 0)
    for e in sorted(set(ip) | set(iv)):
        if e not in iv:
            agg["missing_rows"] += 1
            continue
        if e not in ip or e not in is_:
            agg["missing_truth"] += 1
            continue
        truth = truth_interactions(P, S, ip, is_, e)
        hs = next((t for t in truth if t["id"] == 1), None)
        cols = ["x", "y", "z", "cov_xx", "cov_yy", "cov_zz", "sum_pt2", "n_tracks"]
        v = {c: V.column(c)[iv[e]].as_py() for c in cols}
        if len({len(v[c]) for c in cols}) != 1:
            raise ValueError(f"event {e}: ragged per-vertex fields")
        reco = [dict(zip(cols, vals)) for vals in zip(*(v[c] for c in cols))]
        s = score_event(truth, reco, dmax_mm)
        agg["truth"] += s["n_truth"]; agg["assigned"] += s["assigned"]; agg["reco"] += s["n_reco"]
        agg["unmatched"] += s["unmatched"]; agg["excess"] += s["excess"]; agg["merged"] += s["merged"]
        agg["displaced"] += s["displaced"]
        agg["ntruth_hist"].append((s["n_truth"], s["assigned"], s["merged"]))
        if hs is not None and hs["reconstructable"]:
            agg["events_hs"] += 1
            hs_idx = [a for a, t in s["assign"].items() if t == 1]
            agg["hs_reco"] += bool(hs_idx)
            if s["sel"] is not None and s["sel"] in hs_idx:
                agg["hs_sel"] += 1
                j = s["sel"]
                for c in ("x", "y", "z"):
                    d = reco[j][c] - hs[c]
                    res[c].append(d)
                    res["p" + c].append(d / np.sqrt(reco[j][f"cov_{c}{c}"]))
                res["ntrk"].append(reco[j]["n_tracks"])
    return agg, res


def resolution_table(res, min_entries=50):
    nt = np.array(res["ntrk"])
    rows = []
    for lo, hi in zip(NTRK_BINS[:-1], NTRK_BINS[1:]):
        m = (nt >= lo) & (nt < hi)
        row = {"ntrk": [lo, hi], "n": int(m.sum()), "conclusive": bool(m.sum() >= min_entries)}
        for c in ("x", "y", "z"):
            d = np.array(res[c])[m]
            rs = robust_sigma(d)
            row[c] = {"median": float(np.median(d)) if len(d) else float("nan"), "robust_sigma": rs,
                      "tail5": float(np.mean(np.abs(d - np.median(d)) > 5 * rs)) if len(d) and rs > 0 else float("nan"),
                      "pull_sigma": robust_sigma(np.array(res["p" + c])[m])}
        rows.append(row)
    return rows


def wilson_lower(k, n, z=1.96):
    if n == 0:
        return float("nan")
    p = k / n
    return float((p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n))


def apply_bounds(agg, res, b) -> Result:
    """P13 decision from scorer output and an approved bounds dict: hs_reco_lower, hs_sel_lower (Wilson 95%
    lower bounds), truth_eff_min, merged_max, unmatched_max, excess_max, displaced_max, median_um_max,
    sigma_um (lo, hi), pull (lo, hi), min_entries, min_conclusive_bins (resolution coverage required)."""
    r = Result("vertex_gates", thresholds=b)
    n_reco, n_truth = max(agg["reco"], 1), max(agg["truth"], 1)
    q = {"hs_reco_lower": wilson_lower(agg["hs_reco"], agg["events_hs"]),
         "hs_sel_lower": wilson_lower(agg["hs_sel"], agg["events_hs"]),
         "truth_eff": agg["assigned"] / n_truth, "merged": agg["merged"] / n_truth,
         "unmatched": agg["unmatched"] / n_reco, "excess": agg["excess"] / n_reco,
         "displaced": agg["displaced"] / n_reco}
    tests = [("table integrity", agg["missing_rows"] == 0 and agg.get("missing_truth", 0) == 0, ""),
             ("HS reconstruction", q["hs_reco_lower"] >= b["hs_reco_lower"], q["hs_reco_lower"]),
             ("HS selection", q["hs_sel_lower"] >= b["hs_sel_lower"], q["hs_sel_lower"]),
             ("truth efficiency", q["truth_eff"] >= b["truth_eff_min"], q["truth_eff"]),
             ("merged rate", q["merged"] <= b["merged_max"], q["merged"]),
             ("unmatched rate", q["unmatched"] <= b["unmatched_max"], q["unmatched"]),
             ("excess rate", q["excess"] <= b["excess_max"], q["excess"]),
             ("displaced rate", q["displaced"] <= b["displaced_max"], q["displaced"])]
    for name, ok, val in tests:
        r.expected += 1; r.examined += 1
        if not ok:
            r.fail(f"{name}: {val}")
    table = resolution_table(res, b.get("min_entries", 50))
    nconc = sum(row["conclusive"] for row in table)
    r.expected += 1; r.examined += 1
    if nconc < b.get("min_conclusive_bins", 1):
        r.fail(f"resolution coverage: {nconc} conclusive n_tracks bins < {b.get('min_conclusive_bins', 1)}")
    for row in table:
        if not row["conclusive"]:
            continue
        for c in ("x", "y", "z"):
            r.expected += 1; r.examined += 1
            t = row[c]
            if not (abs(t["median"]) * 1e3 <= b["median_um_max"] and b["sigma_um"][0] <= t["robust_sigma"] * 1e3 <= b["sigma_um"][1]
                    and b["pull"][0] <= t["pull_sigma"] <= b["pull"][1]):
                r.fail(f"resolution {c} n_tracks {row['ntrk']}: median {t['median'] * 1e3:.2f} um, sigma "
                       f"{t['robust_sigma'] * 1e3:.2f} um, pull {t['pull_sigma']:.2f}")
    r.info = {"agg": {k: v for k, v in agg.items() if k != "ntruth_hist"}, "rates": q, "resolution": table}
    return r


def vertex_gates(targets, bounds, run_dirs=True) -> Result:
    """P13: pool the listed native run dirs (run_dirs=True) or score one packaged candidate."""
    agg, res = score_runs(targets) if run_dirs else score_candidate(targets)
    return apply_bounds(agg, res, bounds)
