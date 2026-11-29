"""Tracking efficiency, fake and duplicate rates and momentum scale per (pT, |eta|) bin, paired between a
reference and a candidate, with run-stratified event-bootstrap bounds (PILOT_PLAN P4-P7, VERIFICATION_PLAN_v3_1
II.6).

Definitions (frozen):
  eligible particle   charged, primary, |eta| < 2.5, >= 7 simulated tracker hits (truth pT, truth |eta| bins)
  hit vote            over a track's NON-outlier hits, count each particle id in the hit's particle_ids; the
                      winner must be unique: a tie for the most votes makes the track a fake
  good track          unique winner with votes / non-outlier hits >= 0.5
  primary good track  per particle, the good track with the highest (match fraction, measurement hits, -|q/p|,
                      theta); other good tracks of that particle are duplicates (independent of row order)
  efficiency          eligible particles with >= 1 good track / eligible particles
  fake rate           tracks not good / tracks (reco pT, reco |eta| bins); duplicate rate likewise
  momentum scale      median p_reco / p_true of primary good tracks of eligible particles (truth bins)
Events are keyed by global event id; an event present in one arm only is a failure. Bounds: bootstrap of
events within runs (run = event_id // run_size), n_boot resamples, fixed seed; both arms resampled together.
"""
from __future__ import annotations

import numpy as np

from vlib import Result, by_event, read_object

PT = [0.7, 0.8, 1.0, 2.0, 5.0, 10.0, 25.0, 100.0]
ETA = [0.0, 1.0, 2.0, 2.5]
NB = (len(PT) - 1) * (len(ETA) - 1)


def _bin(pt, aeta):
    pt = np.asarray(pt, dtype=np.float64); aeta = np.asarray(aeta, dtype=np.float64)
    i = np.searchsorted(PT, pt, side="right") - 1
    j = np.searchsorted(ETA, aeta, side="right") - 1
    ok = (i >= 0) & (i < len(PT) - 1) & (j >= 0) & (j < len(ETA) - 1)
    return np.where(ok, i * (len(ETA) - 1) + j, -1)


def bin_label(b):
    i, j = divmod(b, len(ETA) - 1)
    return f"pT[{PT[i]},{PT[i + 1]}) |eta|[{ETA[j]},{ETA[j + 1]})"


def hit_vote(meas_hits, hit_particles):
    """(winner or None, fraction). A tie for the top vote count returns (None, fraction)."""
    votes = {}
    for h in meas_hits:
        for q in hit_particles[h]:
            votes[q] = votes.get(q, 0) + 1
    if not votes:
        return None, 0.0
    best = max(votes.values())
    winners = [q for q, v in votes.items() if v == best]
    return (winners[0] if len(winners) == 1 else None), best / len(meas_hits)


def event_counts(p, sim_pids, hit_particles, tracks):
    """One event -> (num, den, fake, dup, ntrk, ratios_by_bin)."""
    pid = np.array(p["particle_id"], dtype=np.uint64)
    px, py, pz = (np.array(p[k], dtype=np.float64) for k in ("px", "py", "pz"))
    pt = np.hypot(px, py)
    aeta = np.abs(np.arcsinh(pz / np.maximum(pt, 1e-12)))
    ptot = np.sqrt(pt * pt + pz * pz)
    sid, sc = np.unique(np.asarray(sim_pids, dtype=np.uint64), return_counts=True)
    nsim = dict(zip(sid.tolist(), sc.tolist()))
    elig = (np.abs(np.array(p["charge"], dtype=np.float64)) > 0) & np.array(p["primary"], dtype=bool) & \
        (aeta < 2.5) & np.array([nsim.get(int(x), 0) >= 7 for x in pid], dtype=bool)
    qop = np.array(tracks["qop"], dtype=np.float64); th = np.array(tracks["theta"], dtype=np.float64)
    tpt = np.abs(np.sin(th) / qop) if len(qop) else np.zeros(0)
    taeta = np.abs(-np.log(np.tan(th / 2))) if len(th) else np.zeros(0)
    tb = _bin(tpt, taeta)
    fake = np.zeros(NB); dup = np.zeros(NB); ntrk = np.zeros(NB)
    best, good = {}, []
    for k, (hs, os_) in enumerate(zip(tracks["hit_ids"], tracks["hit_outlier"])):
        meas = [h for h, o in zip(hs, os_) if not o]
        win, frac = hit_vote(meas, hit_particles) if meas else (None, 0.0)
        g = win is not None and frac >= 0.5
        good.append((g, win))
        if tb[k] >= 0:
            ntrk[tb[k]] += 1
            if not g:
                fake[tb[k]] += 1
        if g:
            # physics key, independent of row order: match fraction, then number of measurement hits, then the
            # track parameters (identical tracks are interchangeable)
            key = (frac, len(meas), -abs(qop[k]), th[k])
            if win not in best or key > best[win][0]:
                best[win] = (key, k, k)
    for k, (g, win) in enumerate(good):
        if g and best[win][2] != k and tb[k] >= 0:
            dup[tb[k]] += 1
    pb = _bin(pt, aeta)
    num = np.zeros(NB); den = np.zeros(NB)
    sel = elig & (pb >= 0)
    found = np.array([int(x) in best for x in pid], dtype=bool)
    np.add.at(den, pb[sel], 1)
    np.add.at(num, pb[sel & found], 1)
    ratios = {}
    for i in np.flatnonzero(sel & found):
        k = best[int(pid[i])][2]
        ratios.setdefault(int(pb[i]), []).append(abs(1.0 / qop[k]) / ptot[i])
    return num, den, fake, dup, ntrk, ratios


TB_COLUMNS = {"particles": ["event_id", "particle_id", "charge", "px", "py", "pz", "primary"],
              "tracker_simhits": ["event_id", "particle_id"],
              "tracker_hits": ["event_id", "particle_ids"],
              "tracks": ["event_id", "hit_ids", "hit_outlier", "qop", "theta"]}


def per_event_counts(arm_dir, tables=None):
    """tables: {object: pyarrow table} already read (chunk_verify.read_native_arm, the production P5 path: counts and
    sha256 from the same bytes); without it the object is read from arm_dir (vlib.read_object layouts)."""
    def get(o):
        return tables[o].select(TB_COLUMNS[o]) if tables is not None else read_object(arm_dir, o, TB_COLUMNS[o])
    P, S, H, T = get("particles"), get("tracker_simhits"), get("tracker_hits"), get("tracks")
    ip, is_, ih, it = by_event(P), by_event(S), by_event(H), by_event(T)
    out, broken = {}, []
    for e in sorted(set(ip) | set(is_) | set(ih) | set(it)):
        if not (e in ip and e in is_ and e in ih and e in it):
            broken.append(e)
            continue
        p = {c: P.column(c)[ip[e]].as_py() for c in P.column_names}
        tr = {c: T.column(c)[it[e]].as_py() for c in ("hit_ids", "hit_outlier", "qop", "theta")}
        out[e] = event_counts(p, S.column("particle_id")[is_[e]].as_py(), H.column("particle_ids")[ih[e]].as_py(), tr)
    return out, broken


def _rates(X):
    num, den = X[:, 0].sum(0), X[:, 1].sum(0)
    eff = np.divide(num, den, out=np.full(NB, np.nan), where=den > 0)
    n = X[:, 4].sum(0)
    fake = np.divide(X[:, 2].sum(0), n, out=np.full(NB, np.nan), where=n > 0)
    dup = np.divide(X[:, 3].sum(0), n, out=np.full(NB, np.nan), where=n > 0)
    return eff, fake, dup


def gate_decisions(ref, cand, run_size, p_d2="v3.1", rule="production", min_count=500, n_boot=1000,
                   seed=20261121, broken=(), bootstrap="event_in_run") -> Result:
    """P4-P7 from per-event counts {event: event_counts(...)}.
    p_d2: 'v3.1' (fake and duplicate change upper bound < +0.005 in every conclusive bin) or 'amended'
          (sub-GeV fake bins: upper bound < +0.025 AND added fakes <= 0.5 x added good tracks per event; the
          +0.005 bound if added good <= 0; duplicates always +0.005).
    rule: 'production' (P5: lower bound of the efficiency change > -0.002), 'no_significant_loss' (P5 PU200, Daniel
          2026-11-29: no conclusive bin whose 95% upper bound of the efficiency change is below 0) or 'pilot' (P-D8:
          no conclusive bin with a point change below -0.005).
    bootstrap: 'event_in_run' (pilot: events resampled within each run) or 'run' (VERIFICATION_PLAN_v3_1 II.6, the
          production P5: whole runs resampled with replacement, both arms together)."""
    if bootstrap not in ("event_in_run", "run"):
        raise ValueError(f"bootstrap {bootstrap!r}")
    if rule not in ("production", "no_significant_loss", "pilot"):
        raise ValueError(f"rule {rule!r}")
    r = Result("tracking_gates", thresholds={"p_d2": p_d2, "rule": rule, "min_count": min_count, "n_boot": n_boot,
                                             "bootstrap": bootstrap})
    only = sorted(set(ref) ^ set(cand))
    r.expected += 1; r.examined += 1
    if only or broken:
        r.fail(f"events not in both arms or incomplete: {len(only) + len(broken)}, e.g. {(only + list(broken))[:3]}")
    evs = sorted(set(ref) & set(cand))
    if not evs:
        r.fail("no paired events")
        return r
    R = np.array([np.stack(ref[e][:5]) for e in evs]); C = np.array([np.stack(cand[e][:5]) for e in evs])
    runs = np.array([e // run_size for e in evs])
    groups = [np.flatnonzero(runs == u) for u in np.unique(runs)]
    rng = np.random.default_rng(seed)
    lowbins = [b for b in range(NB) if divmod(b, len(ETA) - 1)[0] == 0]

    def stats(idx):
        er, fr, dr = _rates(R[idx]); ec, fc, dc = _rates(C[idx])
        gain = C[idx][:, 0][:, lowbins].sum() / max(C[idx][:, 1][:, lowbins].sum(), 1) - \
            R[idx][:, 0][:, lowbins].sum() / max(R[idx][:, 1][:, lowbins].sum(), 1)
        return np.concatenate([[gain], ec - er, fc - fr, dc - dr])

    point = stats(np.arange(len(evs)))
    if bootstrap == "run":
        boots = np.array([stats(np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]))
                          for _ in range(n_boot)])
    else:
        boots = np.array([stats(np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])) for _ in range(n_boot)])
    with np.errstate(all="ignore"):
        lo = np.nanpercentile(boots, 2.5, axis=0); hi = np.nanpercentile(boots, 97.5, axis=0)
    dE, dF, dD = slice(1, 1 + NB), slice(1 + NB, 1 + 2 * NB), slice(1 + 2 * NB, 1 + 3 * NB)
    neff = np.minimum(R[:, 1].sum(0), C[:, 1].sum(0)); ntrk = np.minimum(R[:, 4].sum(0), C[:, 4].sum(0))
    inconclusive = []
    r.expected += 1; r.examined += 1
    r.info["gain_0.7_0.8"] = [float(point[0]), float(lo[0]), float(hi[0])]
    if not lo[0] > 0.02:
        r.fail(f"P4: lower bound of the [0.7,0.8) GeV efficiency gain {lo[0]:.4f} <= 0.02")
    nev = len(evs)
    for b in range(NB):
        i = divmod(b, len(ETA) - 1)[0]
        lab = bin_label(b)
        if PT[i] >= 1.0:
            if neff[b] >= min_count:
                r.expected += 1; r.examined += 1
                r.info.setdefault("p5_conclusive", []).append(
                    {"bin": lab, "n": int(neff[b]), "change": float(point[dE][b]), "lower": float(lo[dE][b]),
                     "upper": float(hi[dE][b])})
                d, l_, u_ = point[dE][b], lo[dE][b], hi[dE][b]
                if rule == "production":
                    bad = l_ <= -0.002
                elif rule == "no_significant_loss":
                    bad = not u_ >= 0
                else:
                    bad = d < -0.005
                if bad:
                    r.fail(f"P5 {lab}: efficiency change {d:.4f} (lower bound {l_:.4f}, upper bound {u_:.4f}) "
                           f"fails the {rule} rule")
            else:
                inconclusive.append(f"eff {lab} (n={int(neff[b])})")
        if ntrk[b] >= min_count:
            r.expected += 2; r.examined += 2
            added_fake = (C[:, 2, b].sum() - R[:, 2, b].sum()) / nev
            added_good = ((C[:, 4, b] - C[:, 2, b]).sum() - (R[:, 4, b] - R[:, 2, b]).sum()) / nev
            if p_d2 == "amended" and PT[i] < 1.0:
                ok = (hi[dF][b] < 0.025 and added_fake <= 0.5 * added_good) if added_good > 0 else hi[dF][b] < 0.005
            else:
                ok = hi[dF][b] < 0.005
            r.info.setdefault("p6_bins", []).append(
                {"bin": lab, "n": int(ntrk[b]), "fake_change": float(point[dF][b]), "fake_lower": float(lo[dF][b]),
                 "fake_upper": float(hi[dF][b]), "dup_change": float(point[dD][b]), "dup_lower": float(lo[dD][b]),
                 "dup_upper": float(hi[dD][b]), "added_fakes_per_event": float(added_fake),
                 "added_good_per_event": float(added_good), "fake_pass": bool(ok), "dup_pass": bool(hi[dD][b] < 0.005)})
            if not ok:
                r.fail(f"P6 {lab}: fake change {point[dF][b]:+.4f} (upper {hi[dF][b]:.4f}), added fakes/event "
                       f"{added_fake:.2f}, added good/event {added_good:.2f}, rule {p_d2}")
            if not hi[dD][b] < 0.005:
                r.fail(f"P6 {lab}: duplicate change upper bound {hi[dD][b]:.4f} >= 0.005")
        else:
            inconclusive.append(f"rates {lab} (n={int(ntrk[b])})")
    for b in range(NB):   # P7 on the candidate
        vals = [x for e in evs for x in cand[e][5].get(b, [])]
        if len(vals) >= min_count:
            r.expected += 1; r.examined += 1
            m = float(np.median(vals))
            if not 0.995 <= m <= 1.005:
                r.fail(f"P7 {bin_label(b)}: median p_reco/p_true {m:.4f}")
    r.info["inconclusive"] = inconclusive
    r.info["events"] = nev
    r.info["runs"] = len(groups)
    r.info.setdefault("p5_conclusive", [])
    r.info.setdefault("p6_bins", [])
    return r


def tracking_gates(ref_dir, cand_dir, run_size, **kw) -> Result:
    ref, b1 = per_event_counts(ref_dir)
    cand, b2 = per_event_counts(cand_dir)
    return gate_decisions(ref, cand, run_size, broken=b1 + b2, **kw)
