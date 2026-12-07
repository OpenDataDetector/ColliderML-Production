"""E1 (Codex round 5 finding 4): P11 on the RELEASED tables.

released_endpoint() joins the packaged rows of one event window (global event_id) to the Pandora and tracking
sources of every contributing run and compares, event by event, at zero tolerance after the documented casts:

  (1) coverage: every global event of the window appears exactly once in every released object and exactly
      once among the Pandora source entries (EventHeader.eventNumber -> position in edm4hep.root -> global id
      run * run_size + position); empty events included. Both Pandora layouts are read: reco_parts/
      reco_part_NNN.root (one event per part, PU200) and the merged reco_edm4hep.root (many entries, PU0);
  (2) slice payload: the ActsTracks track states of the Pandora entry equal those of sim_with_tracks.root for the
      same eventNumber;
  (3) track parameters: released tracks (d0, z0, phi, theta, qop) equal the ActsTracks AtIP state in order,
      within rel_tol (released values are float32); a non-finite released value where the source is finite fails;
  (4) track hit membership: for every released track, the (volume_id, layer_id) multiset of its measurement hits
      and of its outlier hits (released hit_ids -> released tracker_hits rows) equals the measurementVolume/
      measurementLayer and outlierVolume/outlierLayer lists of the same track in tracksummary_ambi.root (the
      ACTS fitter's own record; the ActsTracks trackerHits relation is empty in these files);
  (5) PFOs: every track edge points to ActsTracks and every cluster edge to GaudiPandoraClusters (collection ids
      from podio_metadata), indices in range, released track_ids/cluster_ids equal the relation lists PFO by
      PFO, and pdg, charge (rounded, int8), energy, momentum equal float32 of the source; the source
      goodnessOfPID, which v23 does not release (D15, 2026-12-06), is 0 for every PFO;
  (6) clusters: released calo_clusters energy and position equal float32 of GaudiPandoraClusters, and each
      cluster's released cell_ids equal the cellID of its hits, each hit resolved through its collectionID to one
      of the four digitised calorimeter collections (any other collection fails);
  (7) calorimeter payload: released calo_cells rows equal the concatenation, in the order ECal barrel, ECal
      endcap, HCal barrel, HCal endcap, of cellID, energy, position and time (float32) of the digitised hits,
      detector code from the collection (endcaps by the sign of z), and every released cluster cell is a
      released cell of the same event;
  (8) resources: each run's pandora_slices.json has status ok and, if approved_resources is given, resource
      sha256 equal to the approved ones ({"pandora_settings": sha, "photon_likelihood": sha}).

Memory: released rows are streamed in small row batches (ascending event_id, merge-joined with the sources);
sources are read one Pandora entry at a time (merged layout: blocks of entries); the per-run tracking sources
read are the ActsTracks states and the tracksummary layer lists of that run only.

Not compared: calo contribution lists (the digi->sim links; covered structurally by checks.links), tracker hit
positions (no source position in tracksummary; tracker hits are compared with the native tables by P3/P21).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from vlib import FNAME, Result, event_ids, object_dir

PFO, CLU = "GaudiPandoraPFOs", "GaudiPandoraClusters"
DIGI = [("digiECalBarrelCollection", "ecal", True), ("digiECalEndcapCollection", "ecal", False),
        ("digiHCalBarrelCollection", "hcal", True), ("digiHCalEndcapCollection", "hcal", False)]
DET = {"ecal": (9, 10, 11), "hcal": (12, 13, 14)}   # neg endcap, barrel, pos endcap (detector_enums, fixed)
TS = "_ActsTracks_trackStates/_ActsTracks_trackStates."
ST = [TS + x for x in ("location", "omega", "tanLambda", "D0", "Z0", "phi")]
EH = "EventHeader/EventHeader.eventNumber"
RELEASED = {
    "tracks": ["event_id", "d0", "z0", "phi", "theta", "qop", "hit_ids", "hit_outlier"],
    "tracker_hits": ["event_id", "volume_id", "layer_id"],
    "pfos": ["event_id", "pfo_id", "pdg", "charge", "energy", "px", "py", "pz", "track_ids", "cluster_ids"],
    "calo_clusters": ["event_id", "cluster_id", "energy", "x", "y", "z", "cell_ids"],
    "calo_cells": ["event_id", "detector", "cell_id", "energy", "x", "y", "z", "time"],
}


def window_shard(cand, obj, window) -> list[Path]:
    """Shards of obj in cand whose file window intersects the event window (no other files are opened)."""
    d = object_dir(Path(cand), obj)
    out = []
    for p in sorted(d.glob("*.parquet")) if d.is_dir() else []:
        m = FNAME.match(p.name)
        if m and int(m["a"]) <= window[1] and int(m["b"]) >= window[0]:
            out.append(p)
    return sorted(out, key=lambda p: int(FNAME.match(p.name)["a"]))


def _row_values(col: pa.Array, i: int):
    """Row i of a (nested) list column as numpy (depth 1) or list of numpy (depth 2)."""
    v = col[i].values if hasattr(col[i], "values") else None
    if v is None:
        return np.zeros(0)
    if pa.types.is_list(v.type):
        off = v.offsets.to_numpy()
        flat = v.values.to_numpy(zero_copy_only=False)
        return [flat[off[k]:off[k + 1]] for k in range(len(v))]
    return v.to_numpy(zero_copy_only=False)


def stream_rows(paths, columns, window, batch_size=2):
    """Yield (event_id, {column: values}) in file order for rows inside the window. Checks ascending order and
    no duplicates across the given shards (raises ValueError)."""
    prev = None
    for p in paths:
        pf = pq.ParquetFile(p)
        for b in pf.iter_batches(batch_size=batch_size, columns=columns):
            ev = event_ids(b.column("event_id"))     # r9 H12: stored integers only
            for i, e in enumerate(ev):
                if prev is not None and e <= prev:
                    raise ValueError(f"{p.name}: event_id {e} after {prev} (not strictly ascending)")
                prev = e
                if window[0] <= e <= window[1]:
                    yield int(e), {c: _row_values(b.column(c), i) for c in columns if c != "event_id"}
                elif e > window[1]:
                    yield int(e), None     # first row past the window: the caller reports it and stops
                    return


def shard_paths_exact(paths, window):
    """True if the shards are named for windows that extend beyond `window` (rows past it are expected)."""
    return any((m := FNAME.match(Path(p).name)) and int(m["b"]) > window[1] for p in paths)


def _cids(f):
    m = f["podio_metadata"]["events___CollectionTypeInfo"].arrays(library="np")
    names = m[[k for k in m if k.endswith(".name")][0]][0]
    ids = m[[k for k in m if k.endswith(".collectionID")][0]][0]
    return dict(zip([str(x) for x in names], [int(x) for x in ids]))


def _pandora_branches():
    b = [EH, "ActsTracks/ActsTracks.trackStates_begin", "ActsTracks/ActsTracks.trackStates_end"] + ST
    b += [f"{PFO}/{PFO}.{x}" for x in ("PDG", "charge", "energy", "momentum.x", "momentum.y", "momentum.z", "goodnessOfPID",
                                       "tracks_begin", "tracks_end", "clusters_begin", "clusters_end")]
    b += [f"_{PFO}_tracks/_{PFO}_tracks.index", f"_{PFO}_tracks/_{PFO}_tracks.collectionID",
          f"_{PFO}_clusters/_{PFO}_clusters.index", f"_{PFO}_clusters/_{PFO}_clusters.collectionID"]
    b += [f"{CLU}/{CLU}.{x}" for x in ("energy", "position.x", "position.y", "position.z", "hits_begin", "hits_end")]
    b += [f"_{CLU}_hits/_{CLU}_hits.index", f"_{CLU}_hits/_{CLU}_hits.collectionID"]
    for d, _, _ in DIGI:
        b += [f"{d}/{d}.{x}" for x in ("cellID", "energy", "time", "position.x", "position.y", "position.z")]
    return b


class _Run:
    """Per-run sources: event map, Pandora entry locations, ActsTracks states of sim_with_tracks, tracksummary."""

    def __init__(self, run, rd: Path, run_size, local_range, r: Result):
        import uproot
        self.run, self.rd, self.rs = run, Path(rd), run_size
        lo, hi = local_range
        E = uproot.open(self.rd / "edm4hep.root")["events"]
        en = [int(x[0]) for x in E[EH].array(library="np")]
        self.pos = {n: i for i, n in enumerate(en)}
        if len(self.pos) != len(en):
            r.fail(f"run {run}: EventHeader.eventNumber not unique in edm4hep.root")
        if len(en) != run_size and not (run_size > len(en) and hi < len(en)):
            r.fail(f"run {run}: edm4hep.root has {len(en)} entries, run_size {run_size}")
        # Pandora locations: global id -> (file, entry)
        self.loc = {}
        parts = sorted((self.rd / "reco_parts").glob("reco_part_*.root"))
        files = parts if parts else ([self.rd / "reco_edm4hep.root"] if (self.rd / "reco_edm4hep.root").exists() else [])
        if not files:
            r.fail(f"run {run}: no Pandora output (reco_parts/ or reco_edm4hep.root)")
        self.files = files
        for fp in files:
            ens = [int(x[0]) for x in uproot.open(fp)["events"][EH].array(library="np")]
            for j, n in enumerate(ens):
                if n not in self.pos:
                    r.fail(f"run {run}: {fp.name}[{j}] eventNumber {n} not in edm4hep.root"); continue
                g = run * run_size + self.pos[n]
                if g in self.loc:
                    r.fail(f"run {run}: event {g} in {self.loc[g][0].name} and {fp.name}")
                self.loc[g] = (fp, j, n)
        # sim_with_tracks ActsTracks states (whole run: small)
        S = uproot.open(self.rd / "sim_with_tracks.root")["events"]
        s_en = [int(x[0]) for x in S[EH].array(library="np")]
        self.s_pos = {n: i for i, n in enumerate(s_en)}
        self.sim = S.arrays(ST + ["ActsTracks/ActsTracks.trackStates_begin"], library="np")
        # tracksummary_ambi (the cycle with the most entries)
        f = uproot.open(self.rd / "tracksummary_ambi.root")
        key = max((k for k in f.keys() if k.startswith("tracksummary")), key=lambda k: f[k].num_entries)
        ts = f[key].arrays(["event_nr", "track_nr", "measurementVolume", "measurementLayer", "outlierVolume",
                            "outlierLayer"], library="np")
        self.ts = {int(e): j for j, e in enumerate(ts["event_nr"])}
        if len(self.ts) != len(ts["event_nr"]):
            r.fail(f"run {run}: tracksummary event_nr repeated")
        self.tsa = ts
        # native (pre-packaging) track hit lists and tracker-hit identities of the run: the released hit_ids and
        # hit_outlier must equal them exactly (exact hit membership; tracksummary gives the layer cross-check)
        import pyarrow.parquet as pq
        self.native_tracks, self.native_hits = {}, {}
        for obj, cols, store in (("tracks", ["event_id", "hit_ids", "hit_outlier"], self.native_tracks),
                                 ("tracker_hits", ["event_id", "volume_id", "layer_id", "measurement_id"], self.native_hits)):
            fs = sorted((self.rd / obj).glob("*.parquet"))
            if not fs:
                r.fail(f"run {run}: no native {obj} table"); continue
            for f_ in fs:
                names = pq.ParquetFile(f_).schema_arrow.names
                t_ = pq.read_table(f_, columns=[c for c in cols if c in names])
                ev_ = t_.column("event_id").to_numpy()
                for i_, e_ in enumerate(ev_.tolist()):
                    if lo <= e_ <= hi:
                        store[int(e_)] = {c: t_.column(c)[i_].as_py() for c in t_.column_names if c != "event_id"}
        sj = self.rd / "pandora_slices.json"
        self.slices = json.loads(sj.read_text()) if sj.exists() else None
        self._cache = {}
        self._cid = {}

    def entry(self, fp, j, block=32):
        """One Pandora entry as {branch: array}; merged files are read in blocks of entries."""
        import uproot
        key = (fp, j // block)
        if key not in self._cache:
            self._cache.clear()
            f = uproot.open(fp)
            self._cid[fp] = _cids(f)
            e = f["events"]
            n = e.num_entries
            a0 = (j // block) * block if n > 1 else 0
            a1 = min(n, a0 + block) if n > 1 else 1
            arr = e.arrays(_pandora_branches(), entry_start=a0, entry_stop=a1, library="np")
            self._cache[key] = (a0, arr)
        a0, arr = self._cache[key]
        return {k: v[j - a0] for k, v in arr.items()}, self._cid[fp]


def _f32eq(src, got):
    """got (float32 released) equals float32(src) exactly; lengths equal; every value finite on both sides (a
    matching NaN or infinity is not accepted: the payload must be finite)."""
    s = np.asarray(src, dtype=np.float64).astype(np.float32)
    g = np.asarray(got, dtype=np.float32)
    return s.shape == g.shape and bool(np.isfinite(s).all() and np.isfinite(g).all() and np.all(s == g))


def _close(want, got, rel_tol, nan_ok=False):
    """Element-wise: both finite and within rel_tol (Codex re-review finding 13: an infinite source no longer
    accepts a finite released value, and two NaNs match only for a column declared NaN-allowed)."""
    want = np.asarray(want, np.float64); got = np.asarray(got, np.float64)
    if want.shape != got.shape:
        return np.zeros(max(want.size, got.size, 1), dtype=bool)
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(want) & np.isfinite(got) & (np.abs(got - want) <= np.maximum(rel_tol * np.abs(want), 1e-9))
    if nan_ok:
        ok |= np.isnan(want) & np.isnan(got)
    return ok


def _offsets_ok(begin, end, n) -> bool:
    """podio one-to-many relation ranges: equal lengths, contiguous (begin[0] = 0, begin[i+1] = end[i],
    end[-1] = n, end >= begin), so every relation entry belongs to exactly one object."""
    b = np.asarray(begin, np.int64); e = np.asarray(end, np.int64)
    if b.shape != e.shape:
        return False
    if b.size == 0:
        return n == 0
    return bool(b[0] == 0 and e[-1] == n and (e >= b).all() and (b[1:] == e[:-1]).all())


def released_endpoint(cand, run_dirs: dict, run_size: int, window: tuple, bz_t: float = 3.0,
                      approved_resources: dict | None = None, shard_paths: dict | None = None,
                      rel_tol: float = 1e-6, batch_size: int = 2) -> Result:
    """Released-table P11 for global events window[0]..window[1] (inclusive). run_dirs {run: native run dir}
    for every run intersecting the window; shard_paths {obj: [paths]} overrides the shard lookup in cand
    (default: the shards of cand whose file window intersects the window). Unit = (event) plus one coverage
    unit per object and per run."""
    a, b = int(window[0]), int(window[1])
    r = Result("released_endpoint", thresholds={"window": [a, b], "run_size": run_size, "bz_t": bz_t, "rel_tol": rel_tol,
                                                "approved_resources": approved_resources})
    runs = list(range(a // run_size, b // run_size + 1))
    missing = [x for x in runs if x not in run_dirs]
    if missing:
        r.expected += 1
        r.fail(f"no run dir for contributing runs {missing}")
        return r
    R = {}
    for run in runs:
        lo = max(a, run * run_size) - run * run_size
        hi = min(b, (run + 1) * run_size - 1) - run * run_size
        r.expected += 1
        try:
            R[run] = _Run(run, run_dirs[run], run_size, (lo, hi), r)
        except Exception as e:  # noqa: BLE001
            r.fail(f"run {run}: sources unreadable: {e!r}")
            return r
        r.examined += 1
        sl = R[run].slices
        if sl is None or sl.get("status") != "ok":
            r.fail(f"run {run}: pandora_slices.json missing or status {None if sl is None else sl.get('status')}")
        elif approved_resources is not None:
            got = {k: (v or {}).get("sha256") for k, v in (sl.get("resources") or {}).items()}
            if got != approved_resources:
                r.fail(f"run {run}: active Pandora resources {got} != approved {approved_resources}")
        want_g = set(range(run * run_size + lo, run * run_size + hi + 1))
        have = {g for g in R[run].loc if a <= g <= b}
        if have != want_g:
            r.fail(f"run {run}: Pandora entries cover {len(have)} of the {len(want_g)} window events")
    paths = {}
    for o in RELEASED:
        paths[o] = list((shard_paths or {}).get(o) or window_shard(cand, o, (a, b)))
        r.expected += 1
        if not paths[o]:
            r.fail(f"{o}: no released shard for window {a}-{b}")
            return r
        r.examined += 1
    streams = {o: stream_rows(paths[o], RELEASED[o], (a, b), batch_size) for o in RELEASED}
    heads = {}

    def advance(o):
        try:
            heads[o] = next(streams[o])
        except StopIteration:
            heads[o] = None
    try:
        for o in RELEASED:
            advance(o)
        for g in range(a, b + 1):
            r.expected += 1
            rows = {}
            for o in RELEASED:
                while heads[o] is not None and heads[o][0] < g:   # cannot happen for a window shard (ascending)
                    r.fail(f"{o}: event {heads[o][0]} unexpected"); advance(o)
                if heads[o] is not None and heads[o][0] == g:
                    rows[o] = heads[o][1]; advance(o)
            miss = [o for o in RELEASED if o not in rows]
            if miss:
                r.fail(f"event {g}: missing in released {miss}"); continue
            run = g // run_size
            if g not in R[run].loc:
                r.fail(f"event {g}: no Pandora source entry"); continue
            try:
                err = _compare_event(g, R[run], rows, bz_t, rel_tol)
            except (IndexError, KeyError, ValueError) as e:
                err = f"comparison error {e!r}"
            if err:
                r.fail(f"event {g}: {err}"); continue
            r.examined += 1
        for o in RELEASED:
            if heads[o] is not None and (heads[o][1] is not None or not shard_paths_exact(paths[o], (a, b))):
                r.fail(f"{o}: released rows outside the window (event {heads[o][0]})")
    except ValueError as e:
        r.fail(f"released rows: {e}")
    return r


def _compare_event(g, src: _Run, rows, bz_t, rel_tol) -> str | None:
    fp, j, evn = src.loc[g]
    p, cid = src.entry(fp, j)
    # (2) slice payload
    si = src.s_pos.get(evn)
    if si is None:
        return f"eventNumber {evn} not in sim_with_tracks.root"
    for k in ST + ["ActsTracks/ActsTracks.trackStates_begin"]:
        if not np.array_equal(src.sim[k][si], p[k]):
            return f"ActsTracks in {fp.name}[{j}] differ from sim_with_tracks.root ({k.rsplit('.', 1)[-1]})"
    # (3) track parameters
    tb, te, loc = p["ActsTracks/ActsTracks.trackStates_begin"], p["ActsTracks/ActsTracks.trackStates_end"], p[TS + "location"]
    t = rows["tracks"]
    ntrk = len(tb)
    if not _offsets_ok(tb, te, len(loc)):
        return "ActsTracks trackStates_begin/end are not contiguous ranges over the track states"
    for k_ in ("qop", "d0", "z0", "phi", "theta", "hit_ids", "hit_outlier"):
        if len(t[k_]) != ntrk:
            return f"{len(t[k_])} released track {k_} values, {ntrk} ActsTracks"
    ip = []
    for x, y in zip(tb, te):
        w = np.flatnonzero(loc[x:y] == 1)
        ip.append(x + w[0] if len(w) == 1 else -1)
    ip = np.asarray(ip, dtype=np.int64)
    if (ip < 0).any():
        return f"{int((ip < 0).sum())} ActsTracks without exactly one AtIP state"
    st = {k: p[TS + k][ip].astype(np.float64) for k in ("omega", "tanLambda", "D0", "Z0", "phi")}
    th = np.pi / 2 - np.arctan(st["tanLambda"])
    want = {"d0": st["D0"], "z0": st["Z0"], "phi": st["phi"], "theta": th,
            "qop": st["omega"] * np.sin(th) / (0.299792458e-3 * bz_t)}
    for k, w in want.items():
        ok = _close(w, t[k], rel_tol)
        if not ok.all():
            i = int(np.flatnonzero(~ok)[0])
            return f"track {i} {k} {t[k][i]} != ActsTracks AtIP {w[i]}"
    # (4) hit membership vs tracksummary
    loc_e = g - src.run * src.rs
    if loc_e not in src.ts:
        return "no tracksummary entry"
    q = src.ts[loc_e]
    ts = src.tsa
    if list(ts["track_nr"][q]) != list(range(ntrk)):
        return f"tracksummary has {len(ts['track_nr'][q])} tracks (not 0..{ntrk - 1} in order)"
    nt, nh = src.native_tracks.get(loc_e), src.native_hits.get(loc_e)
    if nt is None or nh is None:
        return "no native tracks or tracker_hits row for this event"
    rel_h = rows["tracks"]["hit_ids"]; rel_o = rows["tracks"]["hit_outlier"]
    if [list(x) for x in rel_h] != [list(x) for x in nt["hit_ids"]] or [list(map(bool, x)) for x in rel_o] != \
            [list(map(bool, x)) for x in nt["hit_outlier"]]:
        k = next((i for i, (a_, b_) in enumerate(zip(rel_h, nt["hit_ids"])) if list(a_) != list(b_)), None)
        return f"released hit_ids / hit_outlier differ from the native tracks (first track {k})"
    for c_ in ("volume_id", "layer_id"):
        if c_ in nh and list(rows["tracker_hits"][c_]) != list(nh[c_]):
            return f"released tracker_hits {c_} differ from the native tracker_hits"
    vol = np.asarray(rows["tracker_hits"]["volume_id"]); lay = np.asarray(rows["tracker_hits"]["layer_id"])
    for k in range(ntrk):
        h = np.asarray(t["hit_ids"][k], dtype=np.int64); o = np.asarray(t["hit_outlier"][k], dtype=bool)
        if len(h) != len(o) or (len(h) and (h.min() < 0 or h.max() >= len(vol))):
            return f"track {k}: hit ids out of range or hit_outlier length differs"
        m = sorted(zip(vol[h[~o]].tolist(), lay[h[~o]].tolist()))
        mo = sorted(zip(vol[h[o]].tolist(), lay[h[o]].tolist()))
        ms = sorted(zip(np.asarray(ts["measurementVolume"][q][k]).tolist(), np.asarray(ts["measurementLayer"][q][k]).tolist()))
        os_ = sorted(zip(np.asarray(ts["outlierVolume"][q][k]).tolist(), np.asarray(ts["outlierLayer"][q][k]).tolist()))
        if m != ms or mo != os_:
            return f"track {k}: hit layers differ from tracksummary (measurements {len(m)} vs {len(ms)}, outliers {len(mo)} vs {len(os_)})"
    # (5) PFOs
    f = rows["pfos"]
    gp = lambda x: p[f"{PFO}/{PFO}.{x}"]
    npfo = len(gp("energy"))
    if len(f["energy"]) != npfo or list(f["pfo_id"]) != list(range(npfo)):
        return f"{len(f['energy'])} released PFOs, {npfo} in Pandora (or pfo_id not 0..N-1)"
    tix, tcid = p[f"_{PFO}_tracks/_{PFO}_tracks.index"], p[f"_{PFO}_tracks/_{PFO}_tracks.collectionID"]
    cix, ccid = p[f"_{PFO}_clusters/_{PFO}_clusters.index"], p[f"_{PFO}_clusters/_{PFO}_clusters.collectionID"]
    nclu = len(p[f"{CLU}/{CLU}.energy"])
    if len(tix) != len(tcid) or len(cix) != len(ccid):
        return "PFO relation index and collectionID arrays of different length"
    if not _offsets_ok(gp("tracks_begin"), gp("tracks_end"), len(tix)) or \
            not _offsets_ok(gp("clusters_begin"), gp("clusters_end"), len(cix)):
        return "PFO tracks/clusters begin/end are not contiguous ranges over the relation arrays"
    for k_ in ("track_ids", "cluster_ids", "pdg", "charge", "energy", "px", "py", "pz"):
        if len(f[k_]) != npfo:
            return f"{len(f[k_])} released PFO {k_} values, {npfo} PFOs"
    if (tcid != cid.get("ActsTracks")).any() or (ccid != cid.get(CLU)).any():
        return "PFO edges to collections other than ActsTracks / GaudiPandoraClusters"
    if (len(tix) and (tix.min() < 0 or tix.max() >= ntrk)) or (len(cix) and (cix.min() < 0 or cix.max() >= nclu)):
        return "Pandora PFO edge index out of range"
    rt = [tix[x:y].tolist() for x, y in zip(gp("tracks_begin"), gp("tracks_end"))]
    rc = [cix[x:y].tolist() for x, y in zip(gp("clusters_begin"), gp("clusters_end"))]
    pt = [np.asarray(x).tolist() for x in f["track_ids"]]; pc = [np.asarray(x).tolist() for x in f["cluster_ids"]]
    if pt != rt:
        k = next(i for i in range(npfo) if pt[i] != rt[i])
        return f"PFO {k}: released track_ids {pt[k]} != Pandora {rt[k]}"
    if pc != rc:
        k = next(i for i in range(npfo) if pc[i] != rc[i])
        return f"PFO {k}: released cluster_ids {pc[k]} != Pandora {rc[k]}"
    if not np.array_equal(np.asarray(f["pdg"], np.int64), gp("PDG").astype(np.int64)):
        return "PFO pdg differs"
    if not np.array_equal(np.asarray(f["charge"], np.int64), np.clip(np.round(gp("charge")), -127, 127).astype(np.int64)):
        return "PFO charge differs"
    for rk, sk in (("energy", "energy"), ("px", "momentum.x"), ("py", "momentum.y"), ("pz", "momentum.z")):
        if not _f32eq(gp(sk), f[rk]):
            return f"PFO {rk} differs from float32 of the source"
    # goodness_of_pid is not released (D15): the drop loses nothing only while the source field is 0
    if np.any(np.asarray(gp("goodnessOfPID")) != 0):
        return "source goodnessOfPID is not 0 for every PFO: the dropped column goodness_of_pid would hold information"
    # (7) calorimeter payload (built first: the cluster cells are checked against it)
    cell = {k: [] for k in ("cell_id", "energy", "x", "y", "z", "time", "detector")}
    by_cid = {}
    for d, sysn, barrel in DIGI:
        gd = lambda x: p[f"{d}/{d}.{x}"]
        z = gd("position.z")
        cell["cell_id"].append(gd("cellID").astype(np.uint64))
        for rk, sk in (("energy", "energy"), ("x", "position.x"), ("y", "position.y"), ("z", "position.z"), ("time", "time")):
            cell[rk].append(gd(sk))
        neg, bar, pos = DET[sysn]
        cell["detector"].append(np.full(len(z), bar) if barrel else np.where(z.astype(np.float32) >= 0, pos, neg))
        if d in cid:
            by_cid[cid[d]] = gd("cellID").astype(np.uint64)
    cc = rows["calo_cells"]
    for k, parts in cell.items():
        s = np.concatenate(parts) if parts else np.zeros(0)
        if k in ("cell_id", "detector"):
            if not np.array_equal(s.astype(np.uint64), np.asarray(cc[k]).astype(np.uint64)):
                return f"calo_cells {k} differs from the digitised hits"
        elif not _f32eq(s, cc[k]):
            return f"calo_cells {k} differs from float32 of the digitised hits"
    # (6) clusters
    c = rows["calo_clusters"]
    gc = lambda x: p[f"{CLU}/{CLU}.{x}"]
    if len(c["energy"]) != nclu or list(c["cluster_id"]) != list(range(nclu)):
        return f"{len(c['energy'])} released clusters, {nclu} in Pandora (or cluster_id not 0..N-1)"
    for rk, sk in (("energy", "energy"), ("x", "position.x"), ("y", "position.y"), ("z", "position.z")):
        if not _f32eq(gc(sk), c[rk]):
            return f"cluster {rk} differs from float32 of the source"
    hix, hcid = p[f"_{CLU}_hits/_{CLU}_hits.index"], p[f"_{CLU}_hits/_{CLU}_hits.collectionID"]
    if len(hix) != len(hcid):
        return "cluster hit relation index and collectionID arrays of different length"
    if not _offsets_ok(gc("hits_begin"), gc("hits_end"), len(hix)):
        return "cluster hits begin/end are not contiguous ranges over the hit relation"
    if (len(hix) and int(np.min(hix)) < 0) or (len(tix) and int(np.min(tix)) < 0) or (len(cix) and int(np.min(cix)) < 0):
        return "negative relation index"
    if len(c["cell_ids"]) != nclu:
        return f"{len(c['cell_ids'])} released cluster cell lists, {nclu} clusters"
    if len(hcid) and not set(np.unique(hcid).tolist()) <= set(by_cid):
        return f"cluster hits in collections {sorted(set(np.unique(hcid).tolist()) - set(by_cid))} (not digitised calo hits)"
    released_cells = set(np.asarray(cc["cell_id"]).tolist())
    if len(hix) and any(not (0 <= int(hi) < len(by_cid[int(hc)])) for hi, hc in zip(hix, hcid)):
        return "Pandora cluster hit index out of range"
    for k, (x, y) in enumerate(zip(gc("hits_begin"), gc("hits_end"))):
        want_c = [int(by_cid[int(hc)][int(hi)]) for hi, hc in zip(hix[x:y], hcid[x:y])]
        got_c = np.asarray(c["cell_ids"][k]).tolist()
        if got_c != want_c:
            return f"cluster {k}: released cell_ids differ from the Pandora hit relation"
        if not set(got_c) <= released_cells:
            return f"cluster {k}: cell not among the released calo_cells"
    return None


# ------------------------------------------------------------------------------------------------ mutations
def _slice_rows(paths, window):
    t = pa.concat_tables([pq.read_table(p) for p in paths])
    ev = t.column("event_id").to_numpy().astype(np.int64)
    return t.filter(pa.array((ev >= window[0]) & (ev <= window[1])))


def mutation_suite(cand, run_dirs, run_size, window, work, foreign_cand, foreign_window, approved_resources) -> Result:
    """Released-relation mutations on a small window: a clean copy must PASS and each mutation must FAIL with its
    own reason (first detail contains the declared text). Writes one parquet file per object for the clean copy
    and one per mutation under `work`. foreign_*: another chunk's released tracks (shard replacement case)."""
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    r = Result("released_endpoint_mutations", thresholds={"window": list(window)})
    clean = {}
    for o in RELEASED:
        p = work / f"clean_{o}.parquet"
        pq.write_table(_slice_rows(window_shard(cand, o, window), window), p)
        clean[o] = [p]

    def run(name, obj, fn, expect, resources=approved_resources):
        paths = dict(clean)
        if obj:
            t = pq.read_table(clean[obj[0]][0] if obj[1] is None else obj[1])
            d = t.to_pydict()
            fn(d)
            p = work / f"mut_{name}.parquet"
            pq.write_table(pa.Table.from_pydict(d, schema=t.schema), p)
            paths[obj[0]] = [p]
        res = released_endpoint(cand, run_dirs, run_size, window, approved_resources=resources, shard_paths=paths)
        r.expected += 1; r.examined += 1
        first = res.details[0] if res.details else ""
        r.info[name] = {"passed": res.passed, "first_detail": first, "expect": expect}
        if expect is None:
            if not res.passed:
                r.fail(f"clean copy fails: {res.details[:2]}")
        elif res.passed or expect not in first:
            r.fail(f"mutation {name}: passed={res.passed}, first detail {first!r} lacks {expect!r}")

    run("clean", None, None, None)
    H = pq.read_table(clean["tracker_hits"][0]).to_pydict()

    def swap_hits(d):
        i = 0
        vol, lay = np.array(H["volume_id"][i]), np.array(H["layer_id"][i])
        lays = [sorted(zip(vol[np.array(h)].tolist(), lay[np.array(h)].tolist())) for h in d["hit_ids"][i]]
        par = np.array([d["qop"][i], d["theta"][i], d["phi"][i]]).T
        best = None
        for a_ in range(len(lays)):
            dist = np.abs(par - par[a_]).sum(axis=1)
            dist[a_] = np.inf
            for b_ in np.argsort(dist)[:20]:
                if lays[a_] != lays[b_] and (best is None or dist[b_] < best[0]):
                    best = (dist[b_], a_, int(b_))
                    break
        _, a_, b_ = best
        for c in ("hit_ids", "hit_outlier"):
            d[c][i][a_], d[c][i][b_] = d[c][i][b_], d[c][i][a_]
    run("exchanged_hit_lists", ("tracks", None), swap_hits, "differ from the native tracks")

    def same_layer_hit(d):    # one hit replaced by an UNUSED hit on the same volume and layer (layer multiset kept)
        i = 0
        vol, lay = np.array(H["volume_id"][i]), np.array(H["layer_id"][i])
        used = {h for hs in d["hit_ids"][i] for h in hs}
        for k, hs in enumerate(d["hit_ids"][i]):
            for j, h in enumerate(hs):
                alt = [x for x in np.flatnonzero((vol == vol[h]) & (lay == lay[h])).tolist() if x not in used]
                if alt:
                    d["hit_ids"][i][k][j] = int(alt[0])
                    return
        raise RuntimeError("no same-layer unused hit")
    run("same_layer_hit_substitution", ("tracks", None), same_layer_hit, "differ from the native tracks")

    def inf_energy(d):
        d["energy"][0][0] = float("inf")
    run("calo_cell_energy_infinite", ("calo_cells", None), inf_energy, "calo_cells energy")

    def cell_edge(d):
        i = 0
        k = next(k for k, x in enumerate(d["cell_ids"][i]) if x)
        cells = pq.read_table(clean["calo_cells"][0], columns=["cell_id"]).column("cell_id")[i].as_py()
        d["cell_ids"][i][k][0] = next(c for c in cells if c not in d["cell_ids"][i][k])
    run("wrong_in_range_cluster_cell", ("calo_clusters", None), cell_edge, "released cell_ids differ")

    def pfo_edge(d):
        i = 0
        k = next(k for k, x in enumerate(d["track_ids"][i]) if x)
        ntrk = max(1, len(pq.read_table(clean["tracks"][0], columns=["track_id"]).column("track_id")[i].as_py()))
        d["track_ids"][i][k] = [(d["track_ids"][i][k][0] + 1) % ntrk]
    run("wrong_in_range_pfo_track", ("pfos", None), pfo_edge, "released track_ids")

    def cell_energy(d):
        d["energy"][0][0] = float(np.nextafter(np.float32(d["energy"][0][0]), np.float32(np.inf)))
    run("calo_cell_energy_one_ulp", ("calo_cells", None), cell_energy, "calo_cells energy")

    def nan_theta(d):
        d["theta"][0][0] = float("nan")
    run("nan_track_theta", ("tracks", None), nan_theta, "theta")

    fp = work / "foreign_tracks.parquet"
    fw = foreign_window
    pq.write_table(_slice_rows(window_shard(foreign_cand, "tracks", fw), fw), fp)
    run("foreign_chunk_shard", ("tracks", fp), lambda d: None, "missing in released")
    bad = {k: ("0" * 64) for k in (approved_resources or {"pandora_settings": None})}
    run("unapproved_resources", None, None, "active Pandora resources", resources=bad)
    return r
