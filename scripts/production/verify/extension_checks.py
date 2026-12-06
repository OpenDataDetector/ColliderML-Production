"""Acceptance of released runs that have no paired v22 reference (v23 PU0 extension; Daniel 2026-12-06, decision 6).

The release is cut into blocks of `block_runs` runs. The reference block is the block of the runs that ARE paired
with v22 (PU0: runs 0-7, checks P4-P7). Every other block is accepted by two families of tests against the reference
block of the SAME production, both from the packaged tables (parquet/<group>/<object>):

  population   per-event counts, calorimeter and PFO energy sums relative to truth, tracking efficiency, fake and
               duplicate rate and momentum scale per (pT, |eta|) bin against truth
  release1     tracking paired event by event with the Release 1 tables of the same events (same Geant4 input, same
               particle ids): the v23-minus-Release-1 efficiency, fake and duplicate differences per bin, the share
               of the particles Release 1 found that v23 finds too, and the agreement of the fitted parameters of
               particles found by both. Release 1 seeded at 2 T and v23 at 3 T, so the differences are not zero; the
               test is that a block shows the differences the reference block shows.

One statistic for every test: a signed sum of ratios of per-event sums, sum_i N_i / sum_i D_i, with the variance of
the linearised estimator over events (events are the independent units; particles of one event are not). A block
passes a test when z = (block - reference) / sqrt(var_block + var_reference) has |z| <= z_crit. z_crit is the
two-sided Bonferroni bound for the whole campaign: family-wise error rate `family_alpha` over n_blocks x n_tests
tests (normal approximation; the union bound needs no independence, so the shared reference block is covered).
A test whose denominator is below `MIN_DEN` in the reference is not populated and is reported, not tested; a
denominator that is populated in the reference and empty in the block fails.

Event checks: the block holds exactly its events in every table, no event content repeats inside the block or
against the reference block (digest of truth multiplicity and energy, and of the reconstructed multiplicities).

Every table is read once: sha256 and parsed table come from the same bytes (as the P5 inputs).
"""
from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import tracking_metrics as tm
from vlib import GROUP, Result, event_ids, shard_name

NB = tm.NB
NPT = len(tm.PT) - 1
NETA = len(tm.ETA) - 1
MIN_DEN = 200.0                 # a test is populated when its smallest denominator sum in the reference reaches this
POWER_Z = 1.6448536269514722    # one-sided 95%: the detectable difference quoted is (z_crit + POWER_Z) x sigma
# momentum of a matched track: p_reco / p_true inside this window enters the momentum-scale mean; a track outside it
# (or with a non-finite ratio) is counted in the momentum tail share instead, so a few badly measured tracks cannot
# move the scale (rehearsal: with a mean clipped at 3 one bin of one block reached z 4.4)
P_WINDOW = (0.8, 1.2)
# agreement of the parameters of a particle found by both v23 and Release 1 (fixed tolerances; the measured shares on
# the reference block are in the reference report)
AGREE = {"qop": 0.05,           # |qop_v23 / qop_r1 - 1|
         "d0": 0.1, "z0": 0.5,  # mm
         "phi": 2e-3, "theta": 2e-3}   # rad
CALO = {"ecal_barrel": (10,), "ecal_endcap": (9, 11), "hcal_barrel": (13,), "hcal_endcap": (12, 14)}
TRACKER = {"pixel": (16, 17, 18), "short_strip": (23, 24, 25), "long_strip": (28, 29, 30)}
PFO = {"charged_hadron": (211,), "photon": (22,), "neutral_hadron": (2112,), "electron": (11,), "muon": (13,)}
REGION = {"barrel": (0.0, 1.3), "endcap": (1.3, 3.0)}      # |eta| of the truth particle, cluster or PFO
NEUTRINOS = (12, 14, 16)

COLUMNS = {
    "particles": ["event_id", "particle_id", "pdg_id", "charge", "energy", "px", "py", "pz", "primary", "generator_status"],
    "generator_particles": ["event_id", "particle_id"],
    "tracker_simhits": ["event_id", "particle_id"],
    "tracker_hits": ["event_id", "volume_id", "particle_ids"],
    "tracks": ["event_id", "hit_ids", "hit_outlier", "qop", "theta", "phi", "d0", "z0"],
    "vertices": ["event_id", "vertex_id"],
    "calo_cells": ["event_id", "detector", "energy", "contrib_energies"],
    "calo_clusters": ["event_id", "energy", "x", "y", "z"],
    "pfos": ["event_id", "pdg", "energy", "px", "py", "pz"],
}
OBJECTS = tuple(COLUMNS)
R1_COLUMNS = {"tracks": ["event_id", "hit_ids", "qop", "theta", "phi", "d0", "z0"],
              "tracker_hits": ["event_id", "particle_id"]}
R1_GROUP = {"tracks": "reco", "tracker_hits": "reco"}
BIN_ARRAYS = ("num", "den", "fake", "dup", "ntrk", "psum", "pcore", "pn", "ptail",
              "r1_den", "r1_v23num", "r1_num", "r1_both", "r1_fake", "r1_dup", "r1_ntrk", "r1_v23fake", "r1_v23dup",
              "r1_v23ntrk")
ROW_ARRAYS = ("pair_n",) + tuple(f"agree_{k}" for k in AGREE)
FAULTS = ("no_hcal", "no_long_strip", "wrong_field", "drop_events", "truncate_cells", "duplicate_events",
          "cell_scale", "cluster_scale", "pfo_scale", "efficiency_drop")


# ------------------------------------------------------------------------------------------------ reading
def read_hashed(path, columns):
    """(table, sha256) of one parquet file: read into memory once, hashed, parsed from those bytes."""
    b = Path(path).read_bytes()
    return pq.read_table(pa.BufferReader(b), columns=columns), hashlib.sha256(b).hexdigest()


def release1_name(prefix: str, obj: str, a: int, b: int) -> str:
    """Release 1 shard name: unpadded event range."""
    return f"{prefix}.{R1_GROUP[obj]}.{obj}.events{a}-{b}.parquet"


def _lists(table, col):
    """(length per row, flat numpy values) of a list column."""
    a = table.column(col).combine_chunks()
    n = pc.list_value_length(a).fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
    return n, pc.list_flatten(a).to_numpy(zero_copy_only=False)


def _rows(n):
    return np.repeat(np.arange(len(n)), n)


def _sum(rows, nrows, weights=None, mask=None):
    if mask is not None:
        rows = rows[mask]
        weights = None if weights is None else weights[mask]
    return np.bincount(rows, weights=weights, minlength=nrows).astype(np.float64)


def _abs_eta(px, py, pz):
    pt = np.hypot(px, py)
    return np.abs(np.arcsinh(pz / np.maximum(pt, 1e-12))), pt


def _index(table, what, problems):
    """event_id -> row; duplicated ids are a problem (first row kept)."""
    ev = event_ids(table.column("event_id"))
    idx = {}
    for i, e in enumerate(ev.tolist()):
        if e in idx:
            problems.append(f"{what}: event {e} has more than one row")
        else:
            idx[e] = i
    return ev, idx


# ------------------------------------------------------------------------------------------------ tracking
def _arm(hit_lists, outlier_lists, hit_particles, qop, theta):
    """The frozen track classification of tracking_metrics.event_counts for one arm of one event.
    Returns (best: particle -> index of its primary good track, good flags, reco bin per track)."""
    qop = np.asarray(qop, dtype=np.float64); theta = np.asarray(theta, dtype=np.float64)
    tpt = np.abs(np.sin(theta) / qop) if len(qop) else np.zeros(0)
    taeta = np.abs(-np.log(np.tan(theta / 2))) if len(theta) else np.zeros(0)
    tb = tm._bin(tpt, taeta) if len(qop) else np.zeros(0, dtype=np.int64)
    best, good = {}, []
    for k, hs in enumerate(hit_lists):
        meas = hs if outlier_lists is None else [h for h, o in zip(hs, outlier_lists[k]) if not o]
        win, frac = tm.hit_vote(meas, hit_particles) if meas else (None, 0.0)
        g = win is not None and frac >= 0.5
        good.append((g, win))
        if g:
            key = (frac, len(meas), -abs(qop[k]), theta[k])
            if win not in best or key > best[win][0]:
                best[win] = (key, k)
    return {w: v[1] for w, v in best.items()}, good, tb


def _rates(good, best, tb):
    fake = np.zeros(NB); dup = np.zeros(NB); ntrk = np.zeros(NB)
    for k, (g, win) in enumerate(good):
        if tb[k] < 0:
            continue
        ntrk[tb[k]] += 1
        if not g:
            fake[tb[k]] += 1
        elif best[win] != k:
            dup[tb[k]] += 1
    return fake, dup, ntrk


def event_tracking(p, sim_pids, hit_particles, tracks, r1=None):
    """Per-bin arrays of one event (BIN_ARRAYS, ROW_ARRAYS). p, sim_pids, hit_particles, tracks: the v23 rows of the
    event as python lists (tracking_metrics.event_counts arguments). r1: None (no Release 1 tables for the event) or
    {"hit_particle": [...], "tracks": {hit_ids, qop, theta, phi, d0, z0}}.
    The eligible particles and their bins come from the v23 truth and simhits for both arms, so the two arms are
    compared on the same particles."""
    out = {k: np.zeros(NB) for k in BIN_ARRAYS}
    out.update({k: np.zeros(NPT) for k in ROW_ARRAYS})
    num, den, fake, dup, ntrk, ratios = tm.event_counts(p, sim_pids, hit_particles, tracks)
    out.update(num=num, den=den, fake=fake, dup=dup, ntrk=ntrk)
    for b, vals in ratios.items():
        v = np.asarray(vals, dtype=np.float64)
        core = (v >= P_WINDOW[0]) & (v <= P_WINDOW[1])          # NaN compares false: counted in the tail
        out["psum"][b] = v[core].sum(); out["pcore"][b] = core.sum()
        out["pn"][b] = len(v); out["ptail"][b] = len(v) - core.sum()
    if r1 is None:
        return out
    pid = np.array(p["particle_id"], dtype=np.uint64)
    px, py, pz = (np.array(p[k], dtype=np.float64) for k in ("px", "py", "pz"))
    aeta, pt = _abs_eta(px, py, pz)
    sid, sc = np.unique(np.asarray(sim_pids, dtype=np.uint64), return_counts=True)
    nsim = dict(zip(sid.tolist(), sc.tolist()))
    elig = (np.abs(np.array(p["charge"], dtype=np.float64)) > 0) & np.array(p["primary"], dtype=bool) & (aeta < 2.5) & \
        np.array([nsim.get(int(x), 0) >= 7 for x in pid], dtype=bool)
    pb = tm._bin(pt, aeta)
    sel = elig & (pb >= 0)
    bv, gv, tbv = _arm(tracks["hit_ids"], tracks["hit_outlier"], hit_particles, tracks["qop"], tracks["theta"])
    rt = r1["tracks"]
    r1_hits = [[q] for q in r1["hit_particle"]]
    br, gr, tbr = _arm(rt["hit_ids"], None, r1_hits, rt["qop"], rt["theta"])
    fv = np.array([int(x) in bv for x in pid], dtype=bool)
    fr = np.array([int(x) in br for x in pid], dtype=bool)
    np.add.at(out["r1_den"], pb[sel], 1)
    np.add.at(out["r1_v23num"], pb[sel & fv], 1)
    np.add.at(out["r1_num"], pb[sel & fr], 1)
    np.add.at(out["r1_both"], pb[sel & fr & fv], 1)
    out["r1_fake"], out["r1_dup"], out["r1_ntrk"] = _rates(gr, br, tbr)
    out["r1_v23fake"], out["r1_v23dup"], out["r1_v23ntrk"] = _rates(gv, bv, tbv)
    for i in np.flatnonzero(sel & fr & fv):
        kv, kr = bv[int(pid[i])], br[int(pid[i])]
        row = int(pb[i]) // NETA
        out["pair_n"][row] += 1
        qv, qr = float(tracks["qop"][kv]), float(rt["qop"][kr])
        dphi = (float(tracks["phi"][kv]) - float(rt["phi"][kr]) + math.pi) % (2 * math.pi) - math.pi
        d = {"qop": abs(qv / qr - 1.0) if qr != 0 else math.inf,
             "d0": abs(float(tracks["d0"][kv]) - float(rt["d0"][kr])), "z0": abs(float(tracks["z0"][kv]) - float(rt["z0"][kr])),
             "phi": abs(dphi), "theta": abs(float(tracks["theta"][kv]) - float(rt["theta"][kr]))}
        for k, tol in AGREE.items():
            if d[k] < tol:          # NaN compares false: a non-finite parameter does not agree
                out[f"agree_{k}"][row] += 1
    return out


# ------------------------------------------------------------------------------------------------ per-event summary
def summary_columns() -> list[str]:
    cols = ["n_particles", "n_true_charged", "e_true", "e_true_barrel", "e_true_endcap", "n_generator",
            "n_simhits", "n_hits", "n_tracks", "n_vertices", "n_cells", "e_cells", "e_contrib", "n_clusters", "e_clusters",
            "n_pfos", "e_pfos", "r1_present"]
    cols += [f"n_hits_{k}" for k in TRACKER]
    cols += [f"{q}_{k}" for k in CALO for q in ("n_cells", "e_cells", "e_contrib")]
    cols += [f"e_clusters_{k}" for k in REGION] + [f"e_pfos_{k}" for k in REGION]
    cols += [f"{q}_{k}" for k in PFO for q in ("n_pfos", "e_pfos")]
    cols += [f"{a}_{b:02d}" for a in BIN_ARRAYS for b in range(NB)]
    cols += [f"{a}_{r}" for a in ROW_ARRAYS for r in range(NPT)]
    return cols


def piece_summary(tables: dict, r1: dict | None, lo: int, hi: int):
    """Per-event summary of the events lo..hi from the tables of one piece (a release chunk or part of one).
    tables: {object: table} of the candidate. r1: None or {"tracks": table, "tracker_hits": table} of Release 1.
    Returns (columns: name -> float64 array per event, truth_key, reco_key (str arrays), problems)."""
    n = hi - lo + 1
    probs: list[str] = []
    S = {c: np.zeros(n) for c in summary_columns()}
    seen = {o: np.zeros(n, dtype=bool) for o in OBJECTS}
    idx, pos = {}, {}

    def place(obj):
        """rows of the table that belong to the window, and their position in the summary"""
        ev, idx[obj] = _index(tables[obj], obj, probs)
        first = np.array([idx[obj].get(int(e)) == i for i, e in enumerate(ev)], dtype=bool) if len(ev) else np.zeros(0, bool)
        m = (ev >= lo) & (ev <= hi) & first
        seen[obj][ev[m] - lo] = True
        pos[obj] = (m, ev[m] - lo)
        return m, ev[m] - lo

    def put(name, obj, per_row):
        m, at = pos[obj]
        S[name][at] = per_row[m]

    t = tables["particles"]; place("particles")
    ln, px = _lists(t, "px"); rows = _rows(ln)
    py, pz, en = _lists(t, "py")[1], _lists(t, "pz")[1], _lists(t, "energy")[1]
    pdg, st, ch = _lists(t, "pdg_id")[1], _lists(t, "generator_status")[1], _lists(t, "charge")[1]
    aeta, pt = _abs_eta(px.astype(np.float64), py.astype(np.float64), pz.astype(np.float64))
    vis = (st == 1) & ~np.isin(np.abs(pdg), NEUTRINOS)
    put("n_particles", "particles", ln.astype(np.float64))
    put("n_true_charged", "particles", _sum(rows, len(ln), mask=vis & (ch != 0) & (pt > 0.5) & (aeta < 2.5)))
    put("e_true", "particles", _sum(rows, len(ln), en, vis & (aeta < 3.0)))
    for k, (a, b) in REGION.items():
        put(f"e_true_{k}", "particles", _sum(rows, len(ln), en, vis & (aeta >= a) & (aeta < b)))
    key_truth = np.array([""] * n, dtype=object)
    m, at = pos["particles"]
    psum = _sum(rows, len(ln), px.astype(np.float64))
    for r_, a_ in zip(np.flatnonzero(m), at):
        key_truth[a_] = hashlib.sha1(np.array([ln[r_], S["e_true"][a_], S["n_true_charged"][a_], psum[r_]],
                                              dtype=np.float64).tobytes()).hexdigest()[:20] if ln[r_] else ""
    for name, obj, col in (("n_generator", "generator_particles", "particle_id"), ("n_simhits", "tracker_simhits", "particle_id"),
                           ("n_tracks", "tracks", "qop"), ("n_vertices", "vertices", "vertex_id")):
        place(obj)
        put(name, obj, _lists(tables[obj], col)[0].astype(np.float64))
    t = tables["tracker_hits"]; place("tracker_hits")
    ln, vol = _lists(t, "volume_id"); rows = _rows(ln)
    put("n_hits", "tracker_hits", ln.astype(np.float64))
    for k, vols in TRACKER.items():
        put(f"n_hits_{k}", "tracker_hits", _sum(rows, len(ln), mask=np.isin(vol, vols)))
    t = tables["calo_cells"]; place("calo_cells")
    ln, det = _lists(t, "detector"); rows = _rows(ln)
    en = _lists(t, "energy")[1].astype(np.float64)
    inner = pc.list_flatten(t.column("contrib_energies").combine_chunks())          # one list per cell
    cn = pc.list_value_length(inner).fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
    if len(cn) != len(det):
        probs.append("calo_cells: contrib_energies and detector have different cell counts")
        contrib = np.zeros(len(det))
    else:
        contrib = _sum(_rows(cn), len(cn), pc.list_flatten(inner).to_numpy(zero_copy_only=False).astype(np.float64))
    put("n_cells", "calo_cells", ln.astype(np.float64))
    put("e_cells", "calo_cells", _sum(rows, len(ln), en)); put("e_contrib", "calo_cells", _sum(rows, len(ln), contrib))
    for k, dets in CALO.items():
        mk = np.isin(det, dets)
        put(f"n_cells_{k}", "calo_cells", _sum(rows, len(ln), mask=mk))
        put(f"e_cells_{k}", "calo_cells", _sum(rows, len(ln), en, mk))
        put(f"e_contrib_{k}", "calo_cells", _sum(rows, len(ln), contrib, mk))
    t = tables["calo_clusters"]; place("calo_clusters")
    ln, en = _lists(t, "energy"); rows = _rows(ln); en = en.astype(np.float64)
    x, y, z = (_lists(t, c)[1].astype(np.float64) for c in ("x", "y", "z"))
    aeta, _ = _abs_eta(x, y, z)
    put("n_clusters", "calo_clusters", ln.astype(np.float64)); put("e_clusters", "calo_clusters", _sum(rows, len(ln), en))
    for k, (a, b) in REGION.items():
        put(f"e_clusters_{k}", "calo_clusters", _sum(rows, len(ln), en, (aeta >= a) & (aeta < b)))
    t = tables["pfos"]; place("pfos")
    ln, en = _lists(t, "energy"); rows = _rows(ln); en = en.astype(np.float64)
    pdg = _lists(t, "pdg")[1]
    aeta, _ = _abs_eta(*(_lists(t, c)[1].astype(np.float64) for c in ("px", "py", "pz")))
    put("n_pfos", "pfos", ln.astype(np.float64)); put("e_pfos", "pfos", _sum(rows, len(ln), en))
    for k, (a, b) in REGION.items():
        put(f"e_pfos_{k}", "pfos", _sum(rows, len(ln), en, (aeta >= a) & (aeta < b)))
    for k, codes in PFO.items():
        mk = np.isin(np.abs(pdg), codes)
        put(f"n_pfos_{k}", "pfos", _sum(rows, len(ln), mask=mk)); put(f"e_pfos_{k}", "pfos", _sum(rows, len(ln), en, mk))
    for obj in OBJECTS:
        miss = np.flatnonzero(~seen[obj])
        if len(miss):
            probs.append(f"{obj}: {len(miss)} event(s) of {lo}-{hi} without a row, e.g. {int(miss[0]) + lo}")
    key_reco = np.array([""] * n, dtype=object)
    for a_ in range(n):
        if S["n_hits"][a_] + S["n_cells"][a_] > 0:
            key_reco[a_] = hashlib.sha1(np.array([S[c][a_] for c in ("n_hits", "n_simhits", "n_tracks", "n_cells", "e_cells",
                                                                     "n_clusters", "e_clusters", "n_pfos", "e_pfos")],
                                                 dtype=np.float64).tobytes()).hexdigest()[:20]
    # tracking (python per event)
    P, SH, H, T = (tables[o] for o in ("particles", "tracker_simhits", "tracker_hits", "tracks"))
    r1i = {}
    if r1 is not None:
        r1p: list[str] = []
        r1i = {o: _index(r1[o], f"Release 1 {o}", r1p)[1] for o in ("tracks", "tracker_hits")}
        probs += r1p
    pcols = ("particle_id", "px", "py", "pz", "charge", "primary")
    tcols = ("hit_ids", "hit_outlier", "qop", "theta", "phi", "d0", "z0")
    for e in range(lo, hi + 1):
        if not all(e in idx[o] for o in ("particles", "tracker_simhits", "tracker_hits", "tracks")):
            continue
        p = {c: P.column(c)[idx["particles"][e]].as_py() for c in pcols}
        tr = {c: T.column(c)[idx["tracks"][e]].as_py() for c in tcols}
        rr = None
        if r1 is not None and e in r1i["tracks"] and e in r1i["tracker_hits"]:
            rr = {"hit_particle": r1["tracker_hits"].column("particle_id")[r1i["tracker_hits"][e]].as_py(),
                  "tracks": {c: r1["tracks"].column(c)[r1i["tracks"][e]].as_py() for c in R1_COLUMNS["tracks"][1:]}}
        try:
            o = event_tracking(p, SH.column("particle_id")[idx["tracker_simhits"][e]].as_py(),
                               H.column("particle_ids")[idx["tracker_hits"][e]].as_py(), tr, rr)
        except (IndexError, ValueError, ZeroDivisionError) as x:
            probs.append(f"event {e}: tracking tables do not join ({x!r})")
            continue
        a_ = e - lo
        S["r1_present"][a_] = 0.0 if rr is None else 1.0
        for k in BIN_ARRAYS:
            for b in range(NB):
                S[f"{k}_{b:02d}"][a_] = o[k][b]
        for k in ROW_ARRAYS:
            for r_ in range(NPT):
                S[f"{k}_{r_}"][a_] = o[k][r_]
    return S, key_truth, key_reco, probs


# ------------------------------------------------------------------------------------------------ tests
def test_list() -> list[dict]:
    """Every test: name, family, terms [(coefficient, numerator column, denominator column or None = events)].
    The list is fixed (its length enters z_crit)."""
    T = []

    def add(name, family, *terms):
        T.append({"name": name, "family": family, "terms": [list(t) for t in terms]})
    for c in ("n_particles", "n_true_charged", "n_generator", "n_simhits", "n_hits", "n_tracks", "n_vertices", "n_cells",
              "n_clusters", "n_pfos"):
        add(f"mean {c}", "population", (1, c, None))
    for k in TRACKER:
        add(f"hits {k} per simhit", "population", (1, f"n_hits_{k}", "n_simhits"))
    add("hits per simhit", "population", (1, "n_hits", "n_simhits"))
    add("tracks per true charged particle", "population", (1, "n_tracks", "n_true_charged"))
    add("vertices per event with tracks", "population", (1, "n_vertices", None))
    for k in CALO:
        add(f"cell energy / deposited energy {k}", "population", (1, f"e_cells_{k}", f"e_contrib_{k}"))
        add(f"cell energy {k} / true visible energy", "population", (1, f"e_cells_{k}", "e_true"))
        add(f"cells {k} / true visible energy", "population", (1, f"n_cells_{k}", "e_true"))
    add("cell energy / deposited energy", "population", (1, "e_cells", "e_contrib"))
    add("cluster energy / cell energy", "population", (1, "e_clusters", "e_cells"))
    add("clusters / true visible energy", "population", (1, "n_clusters", "e_true"))
    for k in REGION:
        add(f"cluster energy {k} / true visible energy {k}", "population", (1, f"e_clusters_{k}", f"e_true_{k}"))
        add(f"PFO energy {k} / true visible energy {k}", "population", (1, f"e_pfos_{k}", f"e_true_{k}"))
    add("PFO energy / true visible energy", "population", (1, "e_pfos", "e_true"))
    add("PFO energy / cluster energy", "population", (1, "e_pfos", "e_clusters"))
    for k in PFO:
        add(f"PFO energy {k} / true visible energy", "population", (1, f"e_pfos_{k}", "e_true"))
        add(f"mean PFOs {k}", "population", (1, f"n_pfos_{k}", None))
    for b in range(NB):
        lab, s = tm.bin_label(b), f"{b:02d}"
        add(f"efficiency {lab}", "population", (1, f"num_{s}", f"den_{s}"))
        add(f"fake rate {lab}", "population", (1, f"fake_{s}", f"ntrk_{s}"))
        add(f"duplicate rate {lab}", "population", (1, f"dup_{s}", f"ntrk_{s}"))
        add(f"momentum scale {lab}", "population", (1, f"psum_{s}", f"pcore_{s}"))
        add(f"v23 - Release 1 efficiency {lab}", "release1", (1, f"r1_v23num_{s}", f"r1_den_{s}"), (-1, f"r1_num_{s}", f"r1_den_{s}"))
        add(f"v23 - Release 1 fake rate {lab}", "release1", (1, f"r1_v23fake_{s}", f"r1_v23ntrk_{s}"), (-1, f"r1_fake_{s}", f"r1_ntrk_{s}"))
        add(f"v23 - Release 1 duplicate rate {lab}", "release1", (1, f"r1_v23dup_{s}", f"r1_v23ntrk_{s}"), (-1, f"r1_dup_{s}", f"r1_ntrk_{s}"))
        add(f"Release 1 particles also found by v23 {lab}", "release1", (1, f"r1_both_{s}", f"r1_num_{s}"))
    for r_ in range(NPT):
        for k in AGREE:
            add(f"found by both, {k} agrees, pT[{tm.PT[r_]},{tm.PT[r_ + 1]})", "release1", (1, f"agree_{k}_{r_}", f"pair_n_{r_}"))

    # pooled over bins (a column list is summed): all bins, and each pT range over the three |eta| ranges. A change
    # spread over several bins is found here before it is significant in any one bin.
    def cols(arr, bins):
        return [f"{arr}_{b:02d}" for b in bins]
    groups = [("all bins", list(range(NB)))] + [(f"pT[{tm.PT[r_]},{tm.PT[r_ + 1]}) all |eta|", list(range(r_ * NETA, (r_ + 1) * NETA)))
                                                for r_ in range(NPT)]
    for lab, bins in groups:
        add(f"efficiency {lab}", "population", (1, cols("num", bins), cols("den", bins)))
        add(f"momentum outside {P_WINDOW[0]}-{P_WINDOW[1]} of truth, {lab}", "population", (1, cols("ptail", bins), cols("pn", bins)))
        add(f"v23 - Release 1 efficiency {lab}", "release1", (1, cols("r1_v23num", bins), cols("r1_den", bins)),
            (-1, cols("r1_num", bins), cols("r1_den", bins)))
    allb = groups[0][1]
    add("fake rate all bins", "population", (1, cols("fake", allb), cols("ntrk", allb)))
    add("duplicate rate all bins", "population", (1, cols("dup", allb), cols("ntrk", allb)))
    add("momentum scale all bins", "population", (1, cols("psum", allb), cols("pcore", allb)))
    add("Release 1 particles also found by v23 all bins", "release1", (1, cols("r1_both", allb), cols("r1_num", allb)))
    add("v23 - Release 1 fake rate all bins", "release1", (1, cols("r1_v23fake", allb), cols("r1_v23ntrk", allb)),
        (-1, cols("r1_fake", allb), cols("r1_ntrk", allb)))
    add("v23 - Release 1 duplicate rate all bins", "release1", (1, cols("r1_v23dup", allb), cols("r1_v23ntrk", allb)),
        (-1, cols("r1_dup", allb), cols("r1_ntrk", allb)))
    return T


def z_crit(family_alpha: float, n_blocks: int, n_tests: int) -> float:
    """Two-sided Bonferroni bound over n_blocks x n_tests tests (normal approximation)."""
    m = max(1, int(n_blocks)) * max(1, int(n_tests))
    return NormalDist().inv_cdf(1.0 - float(family_alpha) / (2.0 * m))


def ratio_stat(S: dict, terms):
    """(value, variance, smallest denominator sum) of sum_k c_k * sum_i N_ki / sum_i D_ki; None when a denominator
    sum is not positive. Variance: linearised estimator, events as the independent units. A numerator or denominator
    may be one summary column or a list of columns, which are added per event."""
    n = len(next(iter(S.values())))
    val, infl, dens = 0.0, np.zeros(n), []

    def col(c):
        return S[c] if isinstance(c, str) else np.sum([S[x] for x in c], axis=0)
    for c, num, den in terms:
        N = col(num)
        D = col(den) if den else np.ones(n)
        sd = float(D.sum())
        dens.append(sd)
        if not sd > 0:
            return None, None, sd
        R = float(N.sum()) / sd
        val += c * R
        infl += c * (N - R * D) / sd
    var = float((infl ** 2).sum()) * (n / (n - 1) if n > 1 else 1.0)
    return val, var, min(dens)


def compare(ref: dict, blk: dict, zc: float, tests=None) -> list[dict]:
    """One row per test: reference and block value, standard errors, z, status (pass | fail | not_populated)."""
    rows = []
    for t in tests or test_list():
        vr, Vr, dr = ratio_stat(ref, t["terms"])
        vb, Vb, db = ratio_stat(blk, t["terms"])
        row = {"name": t["name"], "family": t["family"], "ref": vr, "block": vb, "ref_den": dr, "block_den": db}
        if vr is None or dr < MIN_DEN:
            row["status"] = "not_populated"
        elif vb is None:
            row.update(status="fail", why="denominator empty in the block, populated in the reference")
        else:
            s2 = Vr + Vb
            z = 0.0 if vb == vr else (math.inf if s2 <= 0 else (vb - vr) / math.sqrt(s2))
            row.update(ref_se=math.sqrt(Vr), block_se=math.sqrt(Vb), z=z, status="pass" if abs(z) <= zc else "fail")
        rows.append(row)
    return rows


def reference_table(ref: dict, zc: float, tests=None) -> list[dict]:
    """The reference values with their standard error and the difference a block of the same size would show at
    95% power under the pass rule: (z_crit + 1.645) x sqrt(2) x se."""
    rows = []
    for t in tests or test_list():
        v, V, d = ratio_stat(ref, t["terms"])
        row = {"name": t["name"], "family": t["family"], "value": v, "den": d, "populated": bool(v is not None and d >= MIN_DEN)}
        if v is not None:
            row["se"] = math.sqrt(V)
            row["detectable_difference"] = (zc + POWER_Z) * math.sqrt(2 * V)
        rows.append(row)
    return rows


# ------------------------------------------------------------------------------------------------ injected faults
def _relist(lengths, values, typ=None):
    off = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
    return pa.ListArray.from_arrays(pa.array(off, type=pa.int32()), values if isinstance(values, pa.Array) else pa.array(values, type=typ))


def _filter_lists(table, cols, col_mask, keep_fn):
    """Remove list elements: keep_fn(flat values of col_mask) -> boolean keep mask applied to every column of cols
    (all with the list structure of col_mask)."""
    n, flat = _lists(table, col_mask)
    keep = keep_fn(flat, _rows(n))
    newn = _sum(_rows(n), len(n), mask=keep).astype(np.int64)
    for c in cols:
        a = pc.list_flatten(table.column(c).combine_chunks()).filter(pa.array(keep))
        table = table.set_column(table.schema.get_field_index(c), table.schema.field(c).name,
                                 _relist(newn, a).cast(table.schema.field(c).type))
    return table


def _scale(table, col, factor):
    a = table.column(col).combine_chunks()
    n, v = _lists(table, col)
    return table.set_column(table.schema.get_field_index(col), col,
                            _relist(n, pa.array((v.astype(np.float64) * factor)), None).cast(a.type))


def inject(tables: dict, fault: str, lo: int, hi: int, param: float | None = None, seed: int = 1) -> dict:
    """A copy of the piece's tables with one fault (FAULTS). For tests and the pilot demonstrations only: a report
    made with a fault carries a failing `not_binding` result.
      no_hcal            every HCAL cell removed (a missing subdetector)
      no_long_strip      every long-strip measurement removed from tracker_hits and from the tracks' hit lists
      wrong_field        q/p of every track multiplied by param (default 1.5: a 3 T field fitted as 2 T)
      drop_events        the last param (default 0.02) share of the piece's events removed from every table
      truncate_cells     each event keeps the first param (default 0.9) share of its cells
      duplicate_events   every second event carries the content of the event before it (ids unchanged)
      cell_scale / cluster_scale / pfo_scale   energies multiplied by param (default 1.02)
      efficiency_drop    every track of a param[0] share of the truth particles in bin param[1] removed
                         (param[1] < 0: in every bin; default 1.01% in bin 12)"""
    rng = np.random.default_rng(seed + lo)
    T = dict(tables)
    if fault == "no_hcal":
        hcal = CALO["hcal_barrel"] + CALO["hcal_endcap"]
        T["calo_cells"] = _filter_lists(T["calo_cells"], [c for c in T["calo_cells"].column_names if c != "event_id"],
                                        "detector", lambda v, r: ~np.isin(v, hcal))
    elif fault == "truncate_cells":
        share = 0.9 if param is None else float(param)
        n, _ = _lists(T["calo_cells"], "detector")
        first = np.concatenate([[0], np.cumsum(n)[:-1]])
        T["calo_cells"] = _filter_lists(T["calo_cells"], [c for c in T["calo_cells"].column_names if c != "event_id"],
                                        "detector", lambda v, r: (np.arange(len(v)) - first[r]) < np.floor(share * n[r]))
    elif fault in ("cell_scale", "cluster_scale", "pfo_scale"):
        obj = {"cell_scale": "calo_cells", "cluster_scale": "calo_clusters", "pfo_scale": "pfos"}[fault]
        T[obj] = _scale(T[obj], "energy", 1.02 if param is None else float(param))
    elif fault == "wrong_field":
        T["tracks"] = _scale(T["tracks"], "qop", 1.5 if param is None else float(param))
    elif fault == "drop_events":
        share = 0.02 if param is None else float(param)
        cut = hi - int(math.ceil(share * (hi - lo + 1)))
        T = {o: t.filter(pc.less_equal(t.column("event_id"), cut)) for o, t in T.items()}
    elif fault == "duplicate_events":
        for o, t in T.items():
            ev = event_ids(t.column("event_id"))
            row = {int(e): i for i, e in enumerate(ev)}
            take = [row.get(int(e) - 1, i) if (int(e) - lo) % 2 == 1 else i for i, e in enumerate(ev)]
            T[o] = t.take(pa.array(take)).set_column(t.schema.get_field_index("event_id"), "event_id", t.column("event_id"))
    elif fault in ("no_long_strip", "efficiency_drop"):
        H, TR, P = T["tracker_hits"], T["tracks"], T["particles"]
        hi_ = {int(e): i for i, e in enumerate(event_ids(H.column("event_id")))}
        pi_ = {int(e): i for i, e in enumerate(event_ids(P.column("event_id")))}
        tcols = [c for c in TR.column_names if c != "event_id"]
        new = {c: [] for c in tcols}
        hcols = [c for c in H.column_names if c != "event_id"]
        newh = {c: [] for c in hcols}
        share, b_drop = (param if isinstance(param, (list, tuple)) else (0.0101, 12)) if fault == "efficiency_drop" else (0, -1)
        for i, e in enumerate(event_ids(TR.column("event_id")).tolist()):
            tr = {c: TR.column(c)[i].as_py() for c in tcols}
            hrow = {c: H.column(c)[hi_[e]].as_py() for c in hcols}
            if fault == "no_long_strip":
                keep_h = [v not in TRACKER["long_strip"] for v in hrow["volume_id"]]
                newid = np.cumsum(keep_h) - 1
                for c in hcols:
                    newh[c].append([x for x, k in zip(hrow[c], keep_h) if k])
                for k_, hs in enumerate(tr["hit_ids"]):
                    kk = [keep_h[h] for h in hs]
                    tr["hit_ids"][k_] = [int(newid[h]) for h, k in zip(hs, kk) if k]
                    tr["hit_outlier"][k_] = [o for o, k in zip(tr["hit_outlier"][k_], kk) if k]
                keep_t = [len(hs) > 0 for hs in tr["hit_ids"]]
            else:
                p = {c: P.column(c)[pi_[e]].as_py() for c in ("particle_id", "px", "py", "pz")}
                aeta, pt = _abs_eta(*(np.array(p[c], dtype=np.float64) for c in ("px", "py", "pz")))
                victims = {int(q) for q, b, u in zip(p["particle_id"], tm._bin(pt, aeta), rng.random(len(pt)))
                           if (b == b_drop or (b_drop < 0 and b >= 0)) and u < share}
                best, good, _ = _arm(tr["hit_ids"], tr["hit_outlier"], hrow["particle_ids"], tr["qop"], tr["theta"])
                keep_t = [not (g and w in victims) for g, w in good]
            for c in tcols:
                new[c].append([x for x, k in zip(tr[c], keep_t) if k])
        T["tracks"] = pa.table({"event_id": TR.column("event_id"), **{c: pa.array(new[c], type=TR.schema.field(c).type) for c in tcols}})
        if fault == "no_long_strip":
            T["tracker_hits"] = pa.table({"event_id": H.column("event_id"),
                                          **{c: pa.array(newh[c], type=H.schema.field(c).type) for c in hcols}})
    else:
        raise ValueError(f"unknown fault {fault!r}")
    return T


# ------------------------------------------------------------------------------------------------ block
def block_window(block: int, block_runs: int, run_size: int, release_events: int) -> tuple[int, int]:
    a = block * block_runs * run_size
    if block < 0 or a >= release_events:
        raise ValueError(f"block {block} outside the release ({release_events} events, blocks of {block_runs * run_size})")
    return a, min(release_events, a + block_runs * run_size) - 1


def n_blocks(block_runs: int, run_size: int, release_events: int) -> int:
    return (release_events + block_runs * run_size - 1) // (block_runs * run_size)


def pieces(a: int, b: int, chunk_size: int, release_events: int) -> list[tuple[int, int, int, int]]:
    """(chunk window start, chunk window end, first event, last event) of every release chunk that meets a..b."""
    out = []
    for k in range(a // chunk_size, b // chunk_size + 1):
        s = k * chunk_size
        e = min(release_events, s + chunk_size) - 1
        out.append((s, e, max(a, s), min(b, e)))
    return out


def _one_piece(args):
    cfg, (s, e, lo, hi), fault, param = args
    root, hashes, tables = Path(cfg["release_root"]), {}, {}
    for obj in OBJECTS:
        f = root / "parquet" / GROUP[obj] / obj / shard_name(cfg["prefix"], obj, s, e)
        tables[obj], hashes[str(f)] = read_hashed(f, COLUMNS[obj])
    r1, r1h = None, {}
    rl = cfg.get("release1") or {}
    if rl and e < int(rl["events"]):
        r1 = {}
        for obj in R1_COLUMNS:
            f = Path(rl["dir"]) / R1_GROUP[obj] / obj / release1_name(rl["prefix"], obj, s, s + cfg["chunk_size"] - 1)
            r1[obj], r1h[str(f)] = read_hashed(f, R1_COLUMNS[obj])
    elif rl and lo < int(rl["events"]):
        raise ValueError(f"chunk {s}-{e} straddles the end of the Release 1 tables ({rl['events']} events)")
    if fault:
        tables = inject(tables, fault, lo, hi, param)
    S, kt, kr, probs = piece_summary(tables, r1, lo, hi)
    return lo, hi, S, kt, kr, probs, hashes, r1h


def summary_table(events, S, kt, kr) -> pa.Table:
    cols = {"event_id": pa.array(events, type=pa.int64()), "truth_key": pa.array(list(kt), type=pa.string()),
            "reco_key": pa.array(list(kr), type=pa.string())}
    cols.update({c: pa.array(S[c], type=pa.float64()) for c in summary_columns()})
    return pa.table(cols)


def write_summary(table: pa.Table, path) -> str:
    """Deterministic bytes (no creation metadata that varies); returns the sha256 of the file written."""
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd")
    b = buf.getvalue()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(b)
    return hashlib.sha256(b).hexdigest()


def load_summary(path):
    b = Path(path).read_bytes()
    t = pq.read_table(pa.BufferReader(b))
    S = {c: t.column(c).to_numpy() for c in summary_columns()}
    return (event_ids(t.column("event_id")), S, t.column("truth_key").to_pylist(), t.column("reco_key").to_pylist(),
            hashlib.sha256(b).hexdigest())


def events_result(a, b, events, kt, kr, probs, ref_keys=None) -> Result:
    """The block holds exactly its events once in every table; no event content repeats (truth or reco digest)
    inside the block or against the reference block."""
    r = Result("extension_events", expected=b - a + 1, thresholds={"window": [a, b]})
    r.examined = int(len(events))
    if list(events) != list(range(a, b + 1)):
        r.fail(f"summarised events are not exactly {a}-{b}")
    for x in probs[:40]:
        r.fail(x)
    if len(probs) > 40:
        r.fail(f"{len(probs) - 40} more problem(s)")
    for what, keys, other in (("truth", kt, (ref_keys or {}).get("truth")), ("reco", kr, (ref_keys or {}).get("reco"))):
        seen = {}
        for e, k in zip(events, keys):
            if not k:
                continue
            if k in seen:
                r.fail(f"events {seen[k]} and {int(e)}: same {what} content")
            seen.setdefault(k, int(e))
        both = sorted(set(seen) & set(other or ()))
        if both:
            r.fail(f"{len(both)} event(s) repeat the {what} content of a reference event, e.g. event {seen[both[0]]}")
        r.info[f"{what}_keys"] = len(seen)
    r.info["events_without_truth"] = int(sum(1 for k in kt if not k))
    return r


def block_report(cfg: dict, block: int, summary_out, reference_summary=None, workers: int = 1, fault=None, param=None):
    """Results and meta of one block. cfg: release_root, prefix, run_size, chunk_size, release_events, block_runs,
    reference_block, family_alpha, release1 {dir, prefix, events} or None. The reference block writes its summary
    and the reference table; any other block needs reference_summary (the reference block's summary file)."""
    a, b = block_window(block, cfg["block_runs"], cfg["run_size"], cfg["release_events"])
    nb = n_blocks(cfg["block_runs"], cfg["run_size"], cfg["release_events"])
    tests = test_list()
    zc = z_crit(cfg["family_alpha"], max(1, nb - 1), len(tests))
    jobs = [(cfg, p, fault, param) for p in pieces(a, b, cfg["chunk_size"], cfg["release_events"])]
    if workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            got = pool.map(_one_piece, jobs, chunksize=1)
    else:
        got = [_one_piece(j) for j in jobs]
    got.sort(key=lambda g: g[0])
    events = np.concatenate([np.arange(g[0], g[1] + 1) for g in got])
    S = {c: np.concatenate([g[2][c] for g in got]) for c in summary_columns()}
    kt = [k for g in got for k in g[3]]; kr = [k for g in got for k in g[4]]
    probs = [x for g in got for x in g[5]]
    shards = {k: v for g in got for k, v in g[6].items()}
    r1files = {k: v for g in got for k, v in g[7].items()}
    is_ref = block == cfg["reference_block"]
    th = {"family_alpha": cfg["family_alpha"], "blocks_tested": max(1, nb - 1), "n_tests": len(tests), "z_crit": zc,
          "min_den": MIN_DEN, "block_runs": cfg["block_runs"], "reference_block": cfg["reference_block"], "agree": AGREE}
    meta = {"block": block, "window": [a, b], "runs": [a // cfg["run_size"], b // cfg["run_size"]], "reference": is_ref,
            "shards": shards, "release1_files": r1files, "release1": cfg.get("release1"),
            "release1_events": int(S["r1_present"].sum()), "settings": {k: cfg[k] for k in sorted(cfg) if k != "release1"}}
    out = []
    ref_keys = None
    if not is_ref:
        if not reference_summary:
            raise ValueError("a block other than the reference block needs the reference summary")
        rev, RS, rkt, rkr, rsha = load_summary(reference_summary)
        ra, rb = block_window(cfg["reference_block"], cfg["block_runs"], cfg["run_size"], cfg["release_events"])
        ref_keys = {"truth": {k for k in rkt if k}, "reco": {k for k in rkr if k}}
        meta["reference_summary"] = {"path": str(Path(reference_summary).resolve()), "sha256": rsha}
    rl = cfg.get("release1")
    if rl:
        # every event below release1.events is paired, except the events the frozen settings declare absent from
        # Release 1 (missing_events); any other gap, or a declared event that is present, is a problem
        declared = {int(e) for e in rl.get("missing_events") or []}
        want = (events < int(rl["events"])) & ~np.isin(events, sorted(declared))
        have = S["r1_present"] > 0
        if not np.array_equal(want, have):
            bad = events[want != have]
            probs.append(f"Release 1 pairing: {len(bad)} event(s) paired or unpaired against the frozen settings, "
                         f"e.g. event {int(bad[0])}")
    ev = events_result(a, b, events, kt, kr, probs, ref_keys)
    out.append(ev)
    meta["summary"] = {"path": str(Path(summary_out).resolve()), "sha256": write_summary(summary_table(events, S, kt, kr), summary_out)}
    if is_ref:
        r = Result("extension_reference", expected=1, examined=1, thresholds=th)
        r.info["reference"] = reference_table(S, zc, tests)
        r.info["populated"] = sum(1 for x in r.info["reference"] if x["populated"])
        if not r.info["populated"]:
            r.fail("no populated test in the reference block")
        out.append(r)
    else:
        if list(rev) != list(range(ra, rb + 1)):
            ev.fail(f"the reference summary does not hold exactly the reference block's events {ra}-{rb}")
        rows = compare(RS, S, zc, tests)
        for fam, name in (("population", "extension_population"), ("release1", "extension_release1")):
            r = Result(name, thresholds=th)
            mine = [x for x in rows if x["family"] == fam]
            # declared in the frozen settings: a block beyond release1.events has no Release 1 tables. Nothing of
            # that family is tested and the result says so (the controller accepts this only for such a block)
            no_r1 = fam == "release1" and (not cfg.get("release1") or a >= int(cfg["release1"]["events"]))
            for x in ([] if no_r1 else mine):
                if x["status"] == "not_populated":
                    continue
                r.expected += 1; r.examined += 1
                if x["status"] == "fail":
                    r.fail(f"{x['name']}: block {x['block']}, reference {x['ref']}, z {x.get('z')} "
                           f"{x.get('why', '')}".strip())
            r.info["tests"] = mine
            r.info["not_populated"] = sum(1 for x in mine if x["status"] == "not_populated")
            r.info["max_abs_z"] = max((abs(x["z"]) for x in mine if "z" in x), default=None)
            if fam == "release1":
                r.info["events_with_release1"] = int(S["r1_present"].sum())
                r.info["events"] = int(len(events))
                if no_r1:
                    r.info["no_release1_tables"] = True
                    r.info["tests"] = [dict(x, status="no_release1_tables") for x in mine]
                elif r.expected == 0:
                    r.expected = 1; r.fail("no populated Release 1 test although the block has Release 1 tables")
            elif r.expected == 0:
                r.expected = 1; r.fail("no populated population test")
            out.append(r)
    if fault:
        nbind = Result("not_binding", expected=1, examined=1, thresholds={"fault": fault, "param": param})
        nbind.fail(f"injected fault {fault}: a demonstration, never an acceptance result")
        out.append(nbind)
    return out, meta
