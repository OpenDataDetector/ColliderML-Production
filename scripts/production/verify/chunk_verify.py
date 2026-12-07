"""E4 (Codex round 5 finding 7): bounded per-chunk verification of a release, plus release-wide reductions.

verify_chunk() checks ONE release chunk (window = events k*chunk_size .. min(release, (k+1)*chunk_size) - 1):

  * it builds a private chunk view in node-local temporary space: symlinks to exactly the chunk's canonically
    named shard of every produced object (<release>/parquet/<group>/<obj>/<prefix>.<group>.<obj>.events<a>-<b>
    .parquet; a missing or extra-named file is reported, other chunks are never opened) and to the carried
    shards (truth/particles) whose file window intersects the chunk;
  * every structural check (inventory, event_identity, schema, links, shared_hits, track_numeric,
    pfo_track_kinematics, vertices_content, vertex_truth_links) runs on that view only, so memory is bounded by
    one chunk (plus one carried truth shard), never by the release;
  * the source checks get the run-local intersections (chunk window ∩ run, inclusive local entries) of every
    contributing run: vertex_links_vs_source and vertices_vs_ntuple with the window, time_units_window (new,
    every run of the chunk, local range only), released_endpoint (E1) over all contributing runs;
  * coverage: each mandatory check must have examined exactly the units it was expected to (an empty event is
    a unit), and the per-event checks must have expected at least one unit per window event;
  * it writes a small per-chunk summary (per event: hard-scatter digest, top count, multiplicities) for reduce().

reduce() reads the per-chunk summaries of a whole release and runs what a per-chunk PASS cannot establish:
  * completeness: every chunk 0..N-1 summarised exactly once and the events are exactly 0..release-1;
  * duplicate hard scatters: no two events with the same hard-process digest (sha1 over pdg and float32 momenta of
    the generator particles of interaction 0 with |status| 21-29);
  * tops: exactly 2 top quarks (|pdg| 6, last copy: no |pdg| 6 daughter) per event;
  * period homogeneity: per block of BLOCK_CHUNKS consecutive chunks, the mean of each multiplicity lies within
    HOMOGENEITY_Z standard errors of the release mean (standard error from the per-event spread);
  * pileup: mean number of interactions with truth particles per event within PILEUP_REL_TOL of the declared mu
    (PU0: every event exactly 1), no event without interactions.

tracking_bound() is the binding production tracking rule (P-D8 production, P5): FROZEN sample and bootstrap,
declared here and recorded in the result thresholds:
  * runs: PU200 0, 50, 100, ..., 1550 and 1562 (33 runs); PU0 all 8 runs; paired event by event with the
    reference version's run dirs at the same run numbers;
  * population: the RELEASED events of those runs (run 1562: entries 0-31), from the native per-run tables
    (the packager's input; deviation from VERIFICATION_PLAN_v3_1 II.6 "all events, parquet only", for a dated
    decision); a run list other than the frozen one fails;
  * paired run-level bootstrap (whole runs resampled with replacement, both arms together; as declared in
    VERIFICATION_PLAN_v3_1 II.6) of tracking_metrics.gate_decisions, n_boot 1000, seed 20261121, p_d2 "amended",
    rule per campaign (below);
  * PASS iff at least one P5 bin is conclusive and every conclusive P5 bin (pT >= 1 GeV, >= 500 efficiency entries)
    meets the campaign's P5 rule (FROZEN_TRACKING["rule"]): PU0 "production", lower bound of the efficiency change
    > -0.002; PU200 "no_significant_loss", 95% upper bound of the efficiency change >= 0 in every conclusive bin
    (Daniel 2026-11-29: PU200 P5 accepted as no significant loss, with a check on the full release after
    production). The P4/P6/P7 outcomes are reported in info, with the binned P6 table (P6 0.7-1 GeV bins accepted
    as D2, 2026-11-27).

tracking_release() is the full-release P5 check after production (PRODUCTION_PLAN_v5 section 7; the controller's
release gate binds its report when the launch record requires it): the same per-campaign rule, bootstrap and seed
over EVERY released run of the campaign (PU200 runs 0-1562, run 1562 entries 0-31; PU0 runs 0-7, which is the frozen
sample). r8 (Codex r7 findings 1-3, 8): the population (reference and candidate dirs, run size, release extent, run
count, rule) comes from the frozen launch record only; a rehearsal record with unit ranges, the same directory or the
same tables on both sides, or equal counts in every event is refused; each arm's tables are one explicit native file
list whose sha256 and counts come from the same bytes; each run's local event ids are range- and completeness-checked
before the merge; any P4, P6 or P7 failure outside the D2 fake-rate bins fails. CLI `tracking-release`.
  CLI `tracking-bound` writes the result bound to campaign, run list, launch digest and the sha256 of every native
  table read (both arms).

CLI:
  python chunk_verify.py chunk --release-root R --prefix full_pileup.ttbar.v23 --chunk K --chunk-size 100 \
      --release-events 100000 --run-size 64 --runs-root R/runs --objects tracks,...,vertices \
      [--truth-dir T] [--particles-contract particles_pu200] [--resources resources.json] --out K.json [--summary K.summary.json]
      [--launch-record LAUNCH.json --campaign C] [--truth-base V1_TRUTH_DIR] [--manifest chunkK_inputs.json ...]
  python chunk_verify.py tracking-bound --campaign full_pileup --ref-version-dir .../v22 --cand-version-dir .../v23 \
      --run-size 64 --launch-digest D --out tracking_bound.json
  python chunk_verify.py tracking-release --campaign full_pileup --launch-record LAUNCH.json --launch-digest D \
      --workers 24 --out tracking_release.json
  python chunk_verify.py reduce --summaries 'DIR/*.summary.json' --release-events 100000 --chunk-size 100 \
      --pileup-mu 200 --out reduce.json
Exit 0 only if every result passes.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import resource
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLEAN_ENV = "COLLIDERML_VERIFIER_CLEAN"


def _clean_import_reexec():
    """r9 H9: the verifier's own modules are compiled from their .py sources in every run. Python would otherwise
    execute a matching __pycache__/*.pyc, which git ignores and the digests do not cover. The command line entry
    point re-executes itself once with -B and an empty, private bytecode cache prefix; the sibling modules are then
    imported from source (main() also refuses a sibling that was loaded from anything but its .py file)."""
    prefix = getattr(sys, "pycache_prefix", None)
    if os.environ.get(CLEAN_ENV) == "1" and sys.dont_write_bytecode and prefix:
        if os.path.isdir(prefix) and os.listdir(prefix):
            raise SystemExit(f"verifier: the bytecode cache prefix {prefix} is not empty; refusing")
        import atexit

        def _drop():
            try:
                os.rmdir(prefix)
            except OSError:
                pass
        atexit.register(_drop)
        return
    cache = tempfile.mkdtemp(prefix="v23-verifier-pycache-")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPYCACHEPREFIX=cache)
    env[CLEAN_ENV] = "1"
    os.execve(sys.executable, [sys.executable, "-B", os.path.abspath(__file__), *sys.argv[1:]], env)


if __name__ == "__main__":
    _clean_import_reexec()

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(HERE))
import checks  # noqa: E402
from released_endpoint import released_endpoint  # noqa: E402
from vlib import C_MM_PER_NS, FNAME, GROUP, Result, by_event, object_dir, read_object, shard_name, write_results  # noqa: E402

BLOCK_CHUNKS = 50          # homogeneity block (PU200: 20 blocks of 5000 events; PU0: 1 chunk per block when < 50 chunks)
HOMOGENEITY_Z = 5.0
PILEUP_REL_TOL = 0.02
FROZEN_TRACKING = {"full_pileup": list(range(0, 1551, 50)) + [1562], "hard_scatter": list(range(8)),
                   "n_boot": 1000, "seed": 20261121, "p_d2": "amended", "min_count": 500, "bootstrap": "run",
                   # P5 rule per campaign (Daniel 2026-11-29): PU0 the signed production rule, PU200 no significant loss
                   "rule": {"full_pileup": "no_significant_loss", "hard_scatter": "production"}}
RULE_TEXT = {"production": "lower bound of the efficiency change > -0.002",
             "no_significant_loss": "95% upper bound of the efficiency change >= 0 (no significant loss)"}
CARRIED_DEFAULT = ("particles",)
MULTS = ("n_tracks", "n_pfos", "n_clusters", "n_cells", "n_vertices", "n_particles", "n_interactions", "n_hits")
SUMMARY_COLUMNS = MULTS + ("hs_digest", "n_tops", "top_decays")
TOP_NON_B_MAX = 0.005      # VERIFICATION_PLAN_v3_1 II.6 top walk: non-b <= 0.5%


# ------------------------------------------------------------------------------------------------ windows
def chunk_window(k: int, chunk_size: int, release_events: int) -> tuple[int, int]:
    n = (release_events + chunk_size - 1) // chunk_size
    if not 0 <= k < n:
        raise ValueError(f"chunk {k} outside the release (0..{n - 1})")
    return k * chunk_size, min(release_events, (k + 1) * chunk_size) - 1


def run_intersections(a: int, b: int, run_size: int) -> list[tuple[int, int, int]]:
    """[(run, first local entry, last local entry)] of the window a..b (inclusive)."""
    out = []
    for run in range(a // run_size, b // run_size + 1):
        lo = max(a, run * run_size) - run * run_size
        hi = min(b, (run + 1) * run_size - 1) - run * run_size
        out.append((run, lo, hi))
    return out


# ------------------------------------------------------------------------------------------------ view
def chunk_view(release_root, prefix, window, objects, carried=CARRIED_DEFAULT, truth_dir=None, tmp=None, release_end=None,
               carried_frozen=None):
    """Temporary dir <tmp>/parquet/<group>/<obj>/ with links to the chunk's shards. Returns (view, object_spec,
    problems). Produced objects: exactly the canonical file. Carried objects (Codex re-review finding 11): the exact
    physical shards whose file window intersects the chunk; with carried_frozen {obj: [frozen paths]} (the launch
    record's carried list) exactly the frozen names, and a file on disk that intersects the chunk but is not frozen,
    or a frozen file that is missing, is a problem. The selected windows must tile the chunk without gap or
    overlap; their names are passed to inventory as they are (no inferred width, no clip to the release end)."""
    a, b = window
    view = Path(tempfile.mkdtemp(prefix=f"chunkview_{a}_", dir=tmp))
    spec, problems = {}, []
    inter = lambda m: m is not None and int(m["a"]) <= b and int(m["b"]) >= a
    for obj in objects:
        g = GROUP[obj]
        d = view / "parquet" / g / obj
        d.mkdir(parents=True)
        if obj in carried:
            src = Path(truth_dir) if truth_dir and obj == "particles" else object_dir(Path(release_root), obj)
            disk = {p.name: p for p in sorted(src.glob("*.parquet")) if inter(FNAME.match(p.name))}
            if carried_frozen is not None and obj in carried_frozen:
                names = sorted({Path(q).name for q in carried_frozen[obj] if inter(FNAME.match(Path(q).name))})
                for n in sorted(set(disk) - set(names)):
                    problems.append(f"{obj}: {n} intersects {a}-{b} but is not a frozen carried shard")
                for n in names:
                    if n not in disk:
                        problems.append(f"{obj}: frozen carried shard {n} missing in {src}")
                hits = [(disk[n], FNAME.match(n)) for n in names if n in disk]
            elif carried_frozen is not None:
                problems.append(f"{obj}: carried, but the launch record freezes no shard of it")
                hits = []
            else:
                hits = [(p, FNAME.match(p.name)) for p in disk.values()]
            if not hits:
                problems.append(f"{obj}: no carried shard intersects {a}-{b} in {src}")
            for p, m in hits:
                os.symlink(p, d / p.name)
                SHARDS[str(p)] = None
            if hits:
                wins = sorted((int(m["a"]), int(m["b"])) for _, m in hits)
                if wins[0][0] > a or wins[-1][1] < b or any(w1[0] != w0[1] + 1 for w0, w1 in zip(wins, wins[1:])):
                    problems.append(f"{obj}: carried shards {wins} do not tile the chunk {a}-{b}")
                spec[obj] = {"prefix": hits[0][1]["prefix"], "windows": wins}
        else:
            name = shard_name(prefix, obj, a, b)      # zero-padded event range (v23)
            p = object_dir(Path(release_root), obj) / name
            if not p.exists():
                problems.append(f"{obj}: {name} missing")
                continue
            os.symlink(p, d / name)
            SHARDS[str(p)] = None
    return view, spec, problems


SHARDS: dict = {}   # original path -> sha256 of every shard the last chunk_view linked (recorded in the result)


# ------------------------------------------------------------------------------------------------ checks
def time_units_window(view, run_dirs, run_size, window, max_ulp=2) -> Result:
    """Packaged times = float32(native / c) within max_ulp for every event of the window, each from its own run
    (run-local entries of the intersection only)."""
    cols = {"tracker_simhits": "true_time", "tracks": "t", "truth_tracks": "t"}
    r = Result("time_units_window", thresholds={"max_ulp": max_ulp, "window": list(window)})
    for obj, c in cols.items():
        try:
            pk = read_object(view, obj, ["event_id", c])
        except FileNotFoundError:
            continue
        pi = by_event(pk)
        for run, lo, hi in run_intersections(window[0], window[1], run_size):
            nat = read_object(run_dirs[run], obj, ["event_id", c])
            ni = by_event(nat)
            for e_loc in range(lo, hi + 1):
                g = run * run_size + e_loc
                r.expected += 1
                if e_loc not in ni or g not in pi:
                    r.fail(f"{obj}: event {g} (run {run} local {e_loc}) missing in {'native' if e_loc not in ni else 'release'}")
                    continue
                r.examined += 1
                x = np.asarray(nat.column(c)[ni[e_loc]].as_py(), dtype=np.float64)
                y = np.asarray(pk.column(c)[pi[g]].as_py(), dtype=np.float64)
                if x.shape != y.shape or (len(x) and checks._ulps32(x / C_MM_PER_NS, y).max() > max_ulp):
                    r.fail(f"{obj}.{c} event {g}: packaged != native / c within {max_ulp} ulp")
    if r.expected == 0:
        r.expected = 1
        r.fail("no timed object in the chunk")
    return r


def vertex_link_event_coverage(view, run_dirs, run_size, window) -> Result:
    """Every window event: released vertices present iff the run's link CSV has the event (vertex_links_vs_source
    iterates the source events, so an event with released vertices and no source links needs this check)."""
    import csv as _csv
    r = Result("vertex_link_event_coverage", thresholds={"window": list(window)})
    vt = read_object(view, "vertices", ["event_id", "vertex_id"])
    vi = by_event(vt)
    for run, lo, hi in run_intersections(window[0], window[1], run_size):
        with open(Path(run_dirs[run]) / "vertex_track_links.csv") as f:
            src = {int(x["event"]) for x in _csv.DictReader(f)}
        for e_loc in range(lo, hi + 1):
            g = run * run_size + e_loc
            r.expected += 1
            if g not in vi:
                r.fail(f"event {g}: no released vertices row"); continue
            r.examined += 1
            nv = len(vt.column("vertex_id")[vi[g]])
            if (nv > 0) != (e_loc in src):
                r.fail(f"event {g}: {nv} released vertices but {'no source links' if e_loc not in src else 'source links'}")
    return r


def truth_base_superset(view, truth_base, window) -> Result:
    """D8 (Daniel 2026-11-28): the produced PU200 truth/particles of the window against the Release 1 (v1) truth
    shards it completes. Per window event: the event is in both; every v1 particle_id is present once in the
    released row and every v1 column value of that particle is equal (bit for bit; same column names and types);
    released particle ids are unique, so a row is added only for an id absent from v1. The added rows are counted
    and listed in info (they are the particles the float32-equality join of the v1 converter dropped)."""
    a, b = window
    r = Result("truth_base_superset", thresholds={"truth_base": str(truth_base), "window": [a, b]})
    base = []
    for f in sorted(Path(truth_base).glob("*.parquet")):
        m = FNAME.match(f.name)
        if m and int(m["a"]) <= b and int(m["b"]) >= a:
            base.append(f)
            SHARDS[str(f)] = None
    if not base:
        r.expected = 1; r.fail(f"no truth base shard intersects {a}-{b} in {truth_base}"); return r
    B = pq.ParquetFile(base[0]).schema_arrow
    rel = read_object(view, "particles")
    if [(x.name, str(x.type)) for x in rel.schema] != [(x.name, str(x.type)) for x in B]:
        r.expected += 1
        r.fail(f"released truth/particles columns {rel.schema.names} differ from the truth base {B.names}")
        return r
    import pyarrow as pa
    T = pa.concat_tables([pq.read_table(f) for f in base])
    bi, ri = by_event(T), by_event(rel)
    cols = [c for c in B.names if c != "event_id"]
    added = []
    def raw(x):
        x = np.asarray(x)
        return x.view(np.uint8 if x.dtype == bool else f"u{x.dtype.itemsize}") if x.dtype.kind in "fb" else x
    for e in range(a, b + 1):
        r.expected += 1
        if e not in bi or e not in ri:
            r.fail(f"event {e}: missing in the {'truth base' if e not in bi else 'released truth'}"); continue
        r.examined += 1
        bp = np.asarray(T.column("particle_id")[bi[e]].values.to_numpy(zero_copy_only=False))
        rp = np.asarray(rel.column("particle_id")[ri[e]].values.to_numpy(zero_copy_only=False))
        if len(np.unique(rp)) != len(rp):
            r.fail(f"event {e}: repeated particle ids in the released truth"); continue
        order = np.argsort(rp, kind="stable")
        pos = np.searchsorted(rp[order], bp)
        pos = np.clip(pos, 0, max(len(rp) - 1, 0))
        found = (len(rp) > 0) & (rp[order][pos] == bp) if len(rp) else np.zeros(len(bp), bool)
        if not np.all(found):
            r.fail(f"event {e}: {int((~found).sum())} truth-base particles missing, e.g. {bp[~found][:3].tolist()}"); continue
        j = order[pos]
        for c in cols:
            x = T.column(c)[bi[e]].values.to_numpy(zero_copy_only=False)
            y = rel.column(c)[ri[e]].values.to_numpy(zero_copy_only=False)
            if len(x) != len(bp) or len(y) != len(rp) or not np.array_equal(raw(x), raw(y[j])):
                r.fail(f"event {e}: column {c} of a truth-base particle changed"); break
        extra = np.setdiff1d(rp, bp)
        added += [(e, int(q)) for q in extra.tolist()]
    r.info.update({"n_added": len(added), "added": added[:200], "events_with_added": len({e for e, _ in added}),
                   "base_shards": [str(f) for f in base]})
    return r


def _guard(name, fn, *a, **k):
    t0 = time.time()
    try:
        r = fn(*a, **k)
    except Exception as e:  # noqa: BLE001
        r = Result(name, expected=1, examined=1)
        r.fail(f"exception: {e!r}")
    r.info["wall_s"] = round(time.time() - t0, 1)
    r.info["maxrss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
    return r


def chunk_summary(view, window) -> dict:
    """Per-event digests and multiplicities of one chunk (small: a few kB per 100 events)."""
    a, b = window
    evs = list(range(a, b + 1))
    out = {"window": [a, b], "event_id": evs}

    def per_event(obj, col, fn):
        try:
            t = read_object(view, obj, ["event_id", col])
        except FileNotFoundError:
            return None
        idx = by_event(t)
        return [fn(t.column(col)[idx[e]].as_py()) if e in idx else None for e in evs]
    for key, obj, col in (("n_tracks", "tracks", "track_id"), ("n_pfos", "pfos", "pfo_id"),
                          ("n_clusters", "calo_clusters", "cluster_id"), ("n_cells", "calo_cells", "cell_id"),
                          ("n_vertices", "vertices", "vertex_id"), ("n_hits", "tracker_hits", "layer_id")):
        out[key] = per_event(obj, col, len)
    try:
        P = read_object(view, "particles", ["event_id", "vertex_primary"])
        pi = by_event(P)
        out["n_particles"] = [len(P.column("vertex_primary")[pi[e]]) if e in pi else None for e in evs]
        # interactions with truth particles: distinct vertex_primary values, 0 (no primary vertex) excluded
        out["n_interactions"] = [len(set(P.column("vertex_primary")[pi[e]].as_py()) - {0}) if e in pi else None for e in evs]
    except FileNotFoundError:
        out["n_particles"] = out["n_interactions"] = None
    try:
        G = read_object(view, "generator_particles", ["event_id", "interaction", "pdg_id", "generator_status", "px", "py", "pz",
                                                      "daughter_ids", "particle_id"])
        gi = by_event(G)
        hs, tops, decays = [], [], []
        for e in evs:
            if e not in gi:
                hs.append(None); tops.append(None); decays.append(None); continue
            row = {c: G.column(c)[gi[e]].as_py() for c in G.column_names if c != "event_id"}
            sel = [k for k in range(len(row["pdg_id"])) if row["interaction"][k] == 0 and 21 <= abs(row["generator_status"][k]) <= 29]
            # order-independent digest of the hard process: sorted (pdg, generator status, px, py, pz as float32)
            items = sorted((int(row["pdg_id"][k]), int(row["generator_status"][k]),
                            np.float32([row["px"][k], row["py"][k], row["pz"][k]]).tobytes().hex()) for k in sel)
            hs.append(hashlib.sha1(repr(items).encode()).hexdigest()[:20] if sel else None)
            pid_pdg = dict(zip(row["particle_id"], row["pdg_id"]))
            lastk = [k for k in range(len(row["pdg_id"])) if abs(row["pdg_id"][k]) == 6
                     and not any(abs(pid_pdg.get(d, 0)) == 6 for d in row["daughter_ids"][k])]
            last = [row["pdg_id"][k] for k in lastk]
            tops.append([sum(1 for x in last if x == 6), sum(1 for x in last if x == -6)])
            # top-decay walk (VERIFICATION_PLAN_v3_1 II.6): daughters of each last-copy top minus g/gamma are one
            # down-type quark and one W of the top's charge sign: t -> W+ q, tbar -> W- qbar, q in {d, s, b}
            dec = []
            for k in sorted(lastk, key=lambda k: -row["pdg_id"][k]):
                sg = 1 if row["pdg_id"][k] > 0 else -1
                ds = sorted(int(pid_pdg[d]) for d in row["daughter_ids"][k] if d in pid_pdg and abs(pid_pdg[d]) not in (21, 22))
                q = [x for x in ds if abs(x) != 24]
                w = [x for x in ds if abs(x) == 24]
                ok = len(ds) == 2 and w == [24 * sg] and len(q) == 1 and q[0] * sg in (1, 3, 5)
                dec.append({1: "d", 3: "s", 5: "b"}[abs(q[0])] if ok else f"bad:{ds}")
            decays.append(dec)
        out["hs_digest"], out["n_tops"], out["top_decays"] = hs, tops, decays
    except FileNotFoundError:
        out["hs_digest"] = out["n_tops"] = out["top_decays"] = None
    return out


def verify_chunk(release_root, prefix, chunk_index, chunk_size, release_events, run_size, run_dirs, objects,
                 contracts_dir=str(HERE / "contracts"), particles_contract="particles_pu200", truth_dir=None,
                 carried=CARRIED_DEFAULT, approved_resources=None, tmpdir=None, summary_out=None, bz_t=3.0,
                 require_p11=True, d6_policy=True, truth_base=None, carried_frozen=None,
                 require_resources=False) -> list[Result]:
    """All checks of one chunk; run_dirs {run: native run dir} must cover the contributing runs. require_p11:
    the released P11 (E1) is mandatory when the chunk has the Pandora objects (False only for fixtures without
    Pandora sources). d6_policy: the signed D6 policy (track_numeric_d6, with the D7 vertex rule) instead of the
    strict track_numeric. truth_base: the v1 truth dir the produced PU200 truth/particles completes (D8; the
    truth_base_superset check becomes mandatory). carried_frozen: {obj: [frozen shard paths]} from the launch
    record. require_resources: production; the released P11 needs the approved Pandora resources."""
    a, b = chunk_window(chunk_index, chunk_size, release_events)
    ints = run_intersections(a, b, run_size)
    objects = list(objects)
    SHARDS.clear()
    view, spec, problems = chunk_view(release_root, prefix, (a, b), objects, carried, truth_dir, tmpdir,
                                      release_end=release_events - 1, carried_frozen=carried_frozen)
    for k in SHARDS:
        SHARDS[k] = hashlib.sha256(Path(k).read_bytes()).hexdigest()
    try:
        pre = Result("chunk_view", expected=1, examined=1, thresholds={"window": [a, b], "runs": [x[0] for x in ints]})
        for p in problems:
            pre.fail(p)
        missing = [run for run, _, _ in ints if run not in run_dirs or not Path(run_dirs[run]).is_dir()]
        if missing:
            pre.fail(f"no native run dir for contributing runs {missing}")
        p11_objs = all(o in objects for o in ("tracks", "tracker_hits", "pfos", "calo_clusters", "calo_cells"))
        if require_resources and require_p11 and p11_objs and not approved_resources:
            pre.fail("no approved Pandora resources: the released P11 cannot run in production without them")
        if truth_base is not None and ("particles" not in objects or "particles" in carried):
            pre.fail("truth_base given, but truth/particles is not a produced object of this chunk")
        res = [pre]
        exp = list(range(a, b + 1))
        res += [_guard("inventory", checks.inventory, view, objects, a, b, chunk_size, prefix, spec),
                _guard("event_identity", checks.event_identity, view, objects, a, b, exp, spec),
                _guard("schema", checks.schema, view, objects, contracts_dir, {"particles": particles_contract},
                       carried=tuple(spec)),
                _guard("links", checks.links, view, exp, objects)]
        trk_tables = tuple(o for o in ("tracker_hits", "tracker_simhits") if o in objects)
        if trk_tables:
            res.append(_guard("tracker_columns", checks.tracker_columns, view, trk_tables))
            if chunk_index == 0:
                # the version's one geometry table is written with chunk 0 and verified with it
                res.append(_guard("tracker_surfaces", checks.tracker_surfaces, release_root, prefix, contracts_dir, view))
        if truth_base is not None and "particles" in objects and "particles" not in carried:
            res.append(_guard("truth_base_superset", truth_base_superset, view, truth_base, (a, b)))
        tobj = tuple(o for o in ("tracks", "truth_tracks") if o in objects)
        d7 = set()
        if tobj:
            tn = _guard("track_numeric_d6", track_numeric_d6, view, tobj) if d6_policy else \
                _guard("track_numeric", checks.track_numeric, view, tobj)
            res += [_guard("shared_hits", checks.shared_hits, view, tobj), tn]
            d7 = {tuple(x) for x in tn.info.get("d7_vertices", [])} if d6_policy and tn.passed else set()
        if "pfos" in objects and "tracks" in objects:
            res.append(_guard("pfo_track_kinematics", checks.pfo_track_kinematics, view))
        src = {run: Path(run_dirs[run]) for run, _, _ in ints if run in run_dirs}
        if "vertices" in objects:
            res.append(_guard("vertices_content", checks.vertices_content, view, d7_counted=d7))
            if "particles" in objects and "tracker_simhits" in objects:
                res.append(_guard("vertex_truth_links", checks.vertex_truth_links, view))
            res.append(_guard("vertex_links_vs_source", checks.vertex_links_vs_source, view, src, run_size, (a, b)))
            res.append(_guard("vertex_link_event_coverage", vertex_link_event_coverage, view, src, run_size, (a, b)))
            res.append(_guard("vertices_vs_ntuple", checks.vertices_vs_ntuple, view,
                              {run: d / "performance_vertexing.root" for run, d in src.items()}, run_size, (a, b)))
        if any(o in objects for o in ("tracker_simhits", "tracks", "truth_tracks")):
            res.append(_guard("time_units_window", time_units_window, view, src, run_size, (a, b)))
        p11 = require_p11 and all(o in objects for o in ("tracks", "tracker_hits", "pfos", "calo_clusters", "calo_cells"))
        if p11:
            res.append(_guard("released_endpoint", released_endpoint, view, src, run_size, (a, b), bz_t, approved_resources))
        res.append(coverage(res, b - a + 1, objects, p11, truth_base is not None))
        for k in SHARDS:            # shards read after the view (the truth base): hashed too
            if SHARDS[k] is None:
                SHARDS[k] = hashlib.sha256(Path(k).read_bytes()).hexdigest()
        if summary_out:
            try:
                s = chunk_summary(view, (a, b))
            except Exception as e:  # noqa: BLE001  (a summary that cannot be built fails the reduction, not the chunk)
                s = {"window": [a, b], "event_id": list(range(a, b + 1)), "error": repr(e)}
            s.update({"chunk": chunk_index, "prefix": prefix, "pass": all(x.passed for x in res)})
            Path(summary_out).write_text(json.dumps(s, separators=(",", ":")) + "\n")
        return res
    finally:
        for dp, dn, fn in os.walk(view, topdown=False):
            for f in fn:
                os.unlink(os.path.join(dp, f))
            os.rmdir(dp)


D6_CEILING = 1e-4   # PRODUCTION_PLAN_v3 rule M2 (Daniel 2026-11-27, D6): known source values per chunk


def track_numeric_d6(view, objects, ceiling=D6_CEILING, psd_rtol=1e-6) -> Result:
    """The signed D6 policy (PRODUCTION_PLAN_v3 section 3, rule M2). Strict, as checks.track_numeric: equal per-track
    list lengths, finite parameters, t, covariance and chi2, ndf > 0, finite vertex positions. Counted, not failed:
    tracks with a non-positive variance or a non-PSD covariance (source-faithful, also in v22) and non-finite AMVF
    track weights (published as NaN). The chunk fails if the counted tracks exceed `ceiling` x tracks, or any strict
    condition fails. Counts and the affected (event, track) pairs are in info."""
    import pyarrow.compute as pc
    from vlib import shards, read
    COV5 = ["d0", "z0", "phi", "theta", "qop"]
    names = [f"cov_{a}_{b}" for i, a in enumerate(COV5) for b in COV5[i:]]
    cols = COV5 + ["t"] + names + ["chi2", "ndf"]
    r = Result("track_numeric_d6", thresholds={"ceiling_per_track": ceiling, "psd_rtol": psd_rtol,
                                               "vertex_rule": "D7: non-PSD vertex counted iff it holds a counted track"})
    n_tracks = 0
    counted = {"non_positive_variance": [], "non_psd_covariance": [], "nan_amvf_weight": []}
    for obj in objects:
        for f in shards(view, obj):
            t = read(f, ["event_id"] + cols)
            r.expected += 1; r.examined += 1
            lens = np.stack([pc.list_value_length(t.column(c)).to_numpy(zero_copy_only=False) for c in cols])
            if not (lens == lens[0]).all():
                r.fail(f"{obj} {f.name}: per-track lists of different length"); continue
            ev = np.repeat(t.column("event_id").to_numpy(), lens[0])
            idx = np.concatenate([np.arange(k) for k in lens[0]]) if len(lens[0]) else np.zeros(0, int)
            flat = {c: pc.list_flatten(t.column(c)).to_numpy(zero_copy_only=False).astype(np.float64) for c in cols}
            n = len(flat["d0"]); n_tracks += n if obj == "tracks" else 0
            if (~np.isfinite(np.stack([flat[c] for c in COV5 + ["t"] + names + ["chi2"]])).all(axis=0)).any():
                r.fail(f"{obj} {f.name}: non-finite parameters, t, covariance or chi2")
            if (flat["ndf"] <= 0).any():
                r.fail(f"{obj} {f.name}: ndf <= 0")
            M = np.zeros((n, 5, 5))
            for i, a in enumerate(COV5):
                for j in range(i, 5):
                    M[:, i, j] = M[:, j, i] = flat[f"cov_{a}_{COV5[j]}"]
            diag = np.einsum("nii->ni", M)
            npv = (diag <= 0).any(axis=1)
            ok = np.isfinite(M).all(axis=(1, 2)) & ~npv
            npsd = np.zeros(n, bool)
            if ok.any():
                d = np.sqrt(diag[ok])
                e = np.linalg.eigvalsh(M[ok] / d[:, :, None] / d[:, None, :])
                npsd[np.flatnonzero(ok)] = e[:, 0] < -psd_rtol * e[:, -1]
            counted["non_positive_variance"] += [(obj, int(a), int(b)) for a, b in zip(ev[npv], idx[npv])]
            counted["non_psd_covariance"] += [(obj, int(a), int(b)) for a, b in zip(ev[npsd], idx[npsd])]
    # D7 (Daniel 2026-11-28): a vertex covariance with a non-positive variance or a negative eigenvalue is counted,
    # not failed, when the vertex holds (track_ids) at least one reconstructed track counted above with a
    # non-positive variance or a non-PSD covariance; a non-PSD vertex without such a track, or a non-finite vertex
    # covariance, fails.
    defect = {(e, k) for o, e, k in counted["non_positive_variance"] + counted["non_psd_covariance"] if o == "tracks"}
    counted["non_psd_vertex"] = []
    VCOV = ["cov_xx", "cov_xy", "cov_xz", "cov_yy", "cov_yz", "cov_zz"]
    vd = object_dir(view, "vertices")
    if vd.is_dir():
        for f in shards(view, "vertices"):
            t = read(f, ["event_id", "x", "y", "z", "track_ids", "track_weights"] + VCOV)
            for c in ("x", "y", "z"):
                if not np.isfinite(pc.list_flatten(t.column(c)).to_numpy(zero_copy_only=False)).all():
                    r.fail(f"vertices {f.name}: non-finite vertex {c}")
            for i, e in enumerate(t.column("event_id").to_pylist()):
                cv_ = {c: t.column(c)[i].as_py() for c in VCOV}
                for v, (ids, ws) in enumerate(zip(t.column("track_ids")[i].as_py(), t.column("track_weights")[i].as_py())):
                    for k, w in zip(ids, ws):
                        if w != w:
                            counted["nan_amvf_weight"].append(("vertices", int(e), int(k)))
                        elif not (0.0 <= w <= 1.0):
                            r.fail(f"event {e} vertex {v}: finite AMVF weight {w} outside [0, 1]")
                    xx, xy, xz, yy, yz, zz = (cv_[c][v] for c in VCOV)
                    M = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], dtype=np.float64)
                    if not np.isfinite(M).all():
                        r.fail(f"event {e} vertex {v}: non-finite vertex covariance"); continue
                    dg = np.diag(M)
                    bad = (dg <= 0).any()
                    if not bad:
                        d_ = np.sqrt(dg)
                        ev_ = np.linalg.eigvalsh(M / d_[:, None] / d_[None, :])
                        bad = ev_[0] < -psd_rtol * ev_[-1]
                    if bad:
                        att = sorted(int(k) for k in ids if (int(e), int(k)) in defect)
                        if att:
                            counted["non_psd_vertex"].append((int(e), int(v), att))
                        else:
                            r.fail(f"event {e} vertex {v}: non-PSD vertex covariance without a counted defective track")
    # numerator: distinct reconstructed tracks (reco/tracks only, the denominator's population) with any counted
    # value, a track counted once whatever the number of its defects; truth_tracks are reported, not counted
    rec_tracks = {(e, k) for o, e, k in counted["non_positive_variance"] + counted["non_psd_covariance"] if o == "tracks"}
    rec_tracks |= {(e, k) for _, e, k in counted["nan_amvf_weight"]}
    tot = len(rec_tracks)
    r.info.update({k: v[:50] for k, v in counted.items()})
    r.info["d7_vertices"] = [[e, v] for e, v, _ in counted["non_psd_vertex"]]
    r.info.update({"n_tracks": n_tracks, "n_counted": tot, "n_non_psd_vertices": len(counted["non_psd_vertex"]),
                   "truth_tracks_counted": len({(e, k) for o, e, k in counted["non_positive_variance"] + counted["non_psd_covariance"]
                                                if o == "truth_tracks"})})
    if tot > ceiling * max(n_tracks, 1):
        r.fail(f"{tot} counted D6 values in {n_tracks} tracks, above the ceiling {ceiling} per track")
    return r


PER_EVENT = {"tracker_columns": lambda n, objs: n * sum(o in objs for o in ("tracker_hits", "tracker_simhits")),
             "links": lambda n, objs: n * len(objs), "event_identity": lambda n, objs: n * len(objs),
             "time_units_window": None, "vertex_links_vs_source": None, "vertex_link_event_coverage": lambda n, objs: n,
             "vertices_vs_ntuple": lambda n, objs: n, "released_endpoint": lambda n, objs: n,
             "vertex_truth_links": None, "truth_base_superset": lambda n, objs: n}


def coverage(results, n_events, objects, require_p11=True, require_truth_base=False) -> Result:
    """Every mandatory check ran with examined == expected; the event-level checks expected at least one unit per
    window event (an empty event is a unit; vertex checks count events, even those without vertices)."""
    r = Result("coverage", thresholds={"n_events": n_events})
    names = {x.check: x for x in results}
    mandatory = ["chunk_view", "inventory", "event_identity", "schema", "links"]
    if any(o in objects for o in ("tracker_hits", "tracker_simhits")):
        mandatory.append("tracker_columns")
    if any(o in objects for o in ("tracks", "truth_tracks")):
        mandatory += ["shared_hits", "track_numeric_d6" if "track_numeric_d6" in names else "track_numeric"]
    if "pfos" in objects and "tracks" in objects:
        mandatory.append("pfo_track_kinematics")
    if any(o in objects for o in ("tracker_simhits", "tracks", "truth_tracks")):
        mandatory.append("time_units_window")
    if "vertices" in objects and "particles" in objects and "tracker_simhits" in objects:
        mandatory.append("vertex_truth_links")
    if "vertices" in objects:
        mandatory += ["vertices_content", "vertex_links_vs_source", "vertex_link_event_coverage", "vertices_vs_ntuple"]
    if require_p11 and all(o in objects for o in ("tracks", "tracker_hits", "pfos", "calo_clusters", "calo_cells")):
        mandatory.append("released_endpoint")
    if require_truth_base:
        mandatory.append("truth_base_superset")
    for m in mandatory:
        r.expected += 1
        x = names.get(m)
        if x is None:
            r.fail(f"{m}: did not run"); continue
        r.examined += 1
        if x.examined != x.expected:
            r.fail(f"{m}: examined {x.examined} of {x.expected}")
        f = PER_EVENT.get(m)
        if f is not None and x.expected < f(n_events, objects):
            r.fail(f"{m}: expected {x.expected} units, fewer than the {f(n_events, objects)} the window requires")
    return r


# ------------------------------------------------------------------------------------------------ reduce
def reduce(summaries: list[dict], release_events: int, chunk_size: int, pileup_mu: float | None) -> list[Result]:
    n = (release_events + chunk_size - 1) // chunk_size
    out = []
    r = Result("release_complete", expected=n, thresholds={"chunks": n, "events": release_events})
    by = {}
    for s in summaries:
        if s["chunk"] in by:
            r.fail(f"chunk {s['chunk']} summarised twice")
        by[s["chunk"]] = s
    extra = sorted(k for k in by if not (isinstance(k, int) and 0 <= k < n))
    if extra:
        r.fail(f"summaries of chunks {extra[:10]} outside the release (0..{n - 1})")
    for k in range(n):
        if k not in by:
            r.fail(f"chunk {k}: no summary"); continue
        r.examined += 1
        if not by[k].get("pass") or by[k].get("error"):
            r.fail(f"chunk {k}: per-chunk verification did not pass or its summary failed ({by[k].get('error')})")
        if by[k]["window"] != list(chunk_window(k, chunk_size, release_events)) or \
                by[k]["event_id"] != list(range(by[k]["window"][0], by[k]["window"][1] + 1)):
            r.fail(f"chunk {k}: window or events differ from the release definition")
        # every per-event column present, one value per event, no event without a value (Codex re-review
        # finding 3: zip truncated short columns, an absent multiplicity was skipped)
        ne = len(by[k]["event_id"])
        for key in SUMMARY_COLUMNS:
            col_ = by[k].get(key)
            if not isinstance(col_, list):
                r.fail(f"chunk {k}: summary column {key} absent")
            elif len(col_) != ne:
                r.fail(f"chunk {k}: summary column {key} has {len(col_)} values for {ne} events")
            elif any(x is None for x in col_):
                r.fail(f"chunk {k}: summary column {key} has {sum(x is None for x in col_)} events without a value")
    out.append(r)
    S = [by[k] for k in sorted(by) if isinstance(k, int) and 0 <= k < n]
    col = lambda key: [x for s in S for x in (s.get(key) or [None] * len(s["event_id"]))]
    ev = col("event_id")
    # duplicate hard scatters
    r = Result("duplicate_hard_scatter", expected=1, examined=1)
    seen = {}
    for e, h in zip(ev, col("hs_digest")):
        if h is None:
            r.fail(f"event {e}: no hard-process digest"); continue
        if h in seen:
            r.fail(f"events {seen[h]} and {e}: same hard process")
        seen.setdefault(h, e)
    r.info["events"] = len(ev)
    out.append(r)
    r = Result("tops", expected=1, examined=1)
    bad = [(e, t) for e, t in zip(ev, col("n_tops")) if t != [1, 1]]
    if bad:
        r.fail(f"{len(bad)} events without exactly one top and one anti-top, e.g. {bad[:5]}")
    out.append(r)
    r = Result("top_decays", expected=1, examined=1, thresholds={"non_b_max": TOP_NON_B_MAX})
    decs = col("top_decays")
    badd = [(e, d) for e, d in zip(ev, decs) if not (isinstance(d, list) and len(d) == 2 and all(x in ("b", "s", "d") for x in d))]
    if badd:
        r.fail(f"{len(badd)} events whose last-copy tops do not decay to W q (q in d, s, b, charge consistent), e.g. {badd[:5]}")
    allq = [x for d in decs if isinstance(d, list) for x in d]
    nonb = sum(1 for x in allq if x in ("s", "d"))
    r.info = {"top_decays": len(allq), "non_b": nonb}
    if allq and nonb / len(allq) > TOP_NON_B_MAX:
        r.fail(f"non-b top decays {nonb} of {len(allq)} above {TOP_NON_B_MAX}")
    out.append(r)
    # homogeneity
    r = Result("period_homogeneity", thresholds={"block_chunks": BLOCK_CHUNKS, "z_max": HOMOGENEITY_Z})
    blk = BLOCK_CHUNKS if n >= 2 * BLOCK_CHUNKS else 1
    for key in MULTS:
        v = np.array([np.nan if x is None else x for x in col(key)], dtype=np.float64)
        if np.isnan(v).all():
            continue
        if np.isnan(v).any():
            r.expected += 1; r.fail(f"{key}: {int(np.isnan(v).sum())} events without a value"); continue
        mu, sd = v.mean(), v.std()
        chunk_of = np.concatenate([np.full(len(s["event_id"]), s["chunk"] // blk) for s in S])
        zs = []
        for bkey in np.unique(chunk_of):
            x = v[chunk_of == bkey]
            r.expected += 1; r.examined += 1
            z = (x.mean() - mu) / (sd / np.sqrt(len(x))) if sd > 0 else 0.0
            zs.append(float(z))
            if abs(z) > HOMOGENEITY_Z:
                r.fail(f"{key}: block {int(bkey)} mean {x.mean():.2f} vs release {mu:.2f} (z {z:.1f})")
        r.info[key] = {"mean": float(mu), "sd": float(sd), "max_abs_z": max(map(abs, zs)) if zs else None}
    out.append(r)
    if pileup_mu is not None:
        r = Result("pileup", expected=1, examined=1, thresholds={"mu": pileup_mu, "rel_tol": PILEUP_REL_TOL})
        v = np.array([np.nan if x is None else x for x in col("n_interactions")], dtype=np.float64)
        if np.isnan(v).any():
            r.fail(f"{int(np.isnan(v).sum())} events without an interaction count")
        elif pileup_mu == 0:
            if (v != 1).any():
                r.fail(f"{int((v != 1).sum())} PU0 events with other than one interaction")
        else:
            if abs(v.mean() / (pileup_mu + 1) - 1) > PILEUP_REL_TOL:
                r.fail(f"mean interactions per event {v.mean():.2f}, declared mu {pileup_mu} + hard scatter")
            if (v < 1).any():
                r.fail("events without interactions")
        r.info = {"mean": float(np.nanmean(v)), "min": float(np.nanmin(v)), "max": float(np.nanmax(v)),
                  "hist": np.histogram(v[~np.isnan(v)], bins=20)[0].tolist()}
        out.append(r)
    return out


# P5 inputs (Codex r7 findings 2 and 3, PRODUCTION_PLAN_v5 C2, C3): ONE explicit file list per arm and run, the
# native layout <run>/<obj>/*.parquet that the controller binds to the accepted digitization outputs. Every file is
# read once: its sha256 and its table come from the same bytes, so the counted files are the hashed files (no other
# layout is searched, no file is reopened between counting and hashing).
TB_OBJECTS = ("particles", "tracker_simhits", "tracker_hits", "tracks")
# D2 (Daniel 2026-11-27): PU200 sub-GeV fake-rate bins accepted as the cost of minPt 0.65 GeV; every other P4, P6
# (fake above 1 GeV, duplicates) or P7 failure stops the full-release check (Codex r7 finding 8)
D2_FAKE_BINS = {"full_pileup": ("pT[0.7,0.8) |eta|[1.0,2.0)", "pT[0.7,0.8) |eta|[2.0,2.5)",
                                "pT[0.8,1.0) |eta|[1.0,2.0)"),
                "hard_scatter": ()}


def native_arm_files(run_dir) -> dict:
    """The tables of one arm's run that P5 reads: <run>/<obj>/*.parquet for the four objects, hidden files excluded."""
    return {o: sorted(p for p in (Path(run_dir) / o).glob("*.parquet") if not p.name.startswith("."))
            for o in TB_OBJECTS}


def read_native_arm(run_dir):
    """(tables, sha256 per file) from native_arm_files: each file is read into memory once, hashed, and parsed from
    those bytes. Raises if an object has no table."""
    import pyarrow as pa
    import tracking_metrics as tm
    tables, hashes = {}, {}
    for o, fs in native_arm_files(run_dir).items():
        if not fs:
            raise FileNotFoundError(f"{run_dir}: no {o} tables")
        parts = []
        for f in fs:
            b = f.read_bytes()
            hashes[str(f)] = hashlib.sha256(b).hexdigest()
            parts.append(pq.read_table(pa.BufferReader(b), columns=tm.TB_COLUMNS[o]))
            del b
        tables[o] = pa.concat_tables(parts)
    return tables, hashes


def _arm_counts(d: str, n: int, run_size: int, release_events: int, hash_inputs: bool, side: str = ""):
    """Per-event counts of one run of one arm, keyed by global event id (released events only), the sha256 of the
    tables read, and the run's population problems. Top level so a process pool can run it; the result does not
    depend on the pool. C3: every local event id must lie in 0..run_size-1 and the run must hold every released
    local event (0..min(run_size, release - n x run_size) - 1; run 1562 of PU200: 0-31) before the merge."""
    import tracking_metrics as tm
    try:
        tables, inputs = read_native_arm(d)
        c, bk = tm.per_event_counts(Path(d), tables=tables)
    except Exception as e:  # noqa: BLE001  (r9 H10/H12: a failed report is written, an earlier PASS never survives)
        return {}, [], {}, [f"{side} run {n}: tables unreadable or malformed: {e!r}"]
    n_rel = max(0, min(run_size, release_events - n * run_size))
    local = set(c) | set(bk)
    probs = []
    outside = sorted(e for e in local if not 0 <= e < run_size)
    if outside:
        probs.append(f"{side} run {n}: {len(outside)} local event id(s) outside 0-{run_size - 1}, e.g. {outside[:5]}")
    missing = sorted(set(range(n_rel)) - local)
    if missing:
        probs.append(f"{side} run {n}: {len(missing)} of {n_rel} released local events absent, e.g. {missing[:5]}")
    counts = {e + n * run_size: v for e, v in c.items() if 0 <= e < n_rel}
    broken = [e + n * run_size for e in bk if 0 <= e < n_rel]
    return counts, broken, (inputs if hash_inputs else {}), probs


def _collect(ref_version_dir, cand_version_dir, runs, run_size, release_events, hash_inputs, workers):
    jobs = [(str(Path(vd) / f"runs/{n}"), n, side) for n in runs
            for vd, side in ((ref_version_dir, "ref"), (cand_version_dir, "cand"))]
    ref, cand, broken, inputs, probs = {}, {}, [], {}, []
    if len(set(runs)) != len(runs):
        probs.append("the run list repeats a run")
    if workers and workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            futs = [ex.submit(_arm_counts, d, n, run_size, release_events, hash_inputs, side) for d, n, side in jobs]
            outs = [f.result() for f in futs]
    else:
        outs = [_arm_counts(d, n, run_size, release_events, hash_inputs, side) for d, n, side in jobs]
    for (_, n, side), (c, bk, inp, pr) in zip(jobs, outs):
        tgt = ref if side == "ref" else cand
        taken = sorted(set(c) & set(tgt))
        if taken:      # C3: never merge one run's events over another's
            probs.append(f"{side} run {n}: {len(taken)} global event id(s) already taken by another run, e.g. {taken[:5]}")
        tgt.update(c)
        broken += bk
        inputs.update(inp)
        probs += pr
    return ref, cand, broken, inputs, probs


def _p5_population_checks(r, ref, cand, runs, run_size, release_events, g):
    paired = sorted(set(ref) & set(cand))
    want = sorted(e for n in runs for e in range(n * run_size, (n + 1) * run_size) if e < release_events)
    if not runs or not paired:
        r.fail("no paired events: the run sample was not evaluated")
    elif paired != want:
        r.fail(f"{len(paired)} paired events, the population has {len(want)} released events")
    conclusive = g.info.get("p5_conclusive", [])
    if paired and not conclusive:
        r.fail("zero conclusive P5 bins (pT >= 1 GeV with >= min_count eligible particles in both arms)")
    return paired, conclusive


def tracking_bound(campaign, ref_version_dir, cand_version_dir, run_size, runs=None, release_events=None,
                   hash_inputs=False, workers=1, frozen_runs=None) -> Result:
    """Binding production tracking rule with the FROZEN sample and bootstrap (module docstring). The population is
    the released events of the frozen runs (run 1562 of PU200: entries 0-31, events 99968-99999), paired by global
    event id; a run list other than the frozen one is reported as not binding and fails. FAIL without the whole
    population, with a run whose local events are out of range or incomplete, with zero conclusive P5 bins, or with
    any P5 failure under the campaign's rule. hash_inputs: sha256 of every native table read (both arms) in
    info["inputs"], from the bytes counted. workers: runs read in parallel processes (same result)."""
    import tracking_metrics as tm
    fz = FROZEN_TRACKING
    rule = fz["rule"][campaign]
    # r10: frozen_runs = the launch record's frozen_tracking_sample (tracking-bound --launch-record); the built-in
    # lists are only the default of a run without a launch record
    frozen = list(frozen_runs) if frozen_runs is not None else list(fz[campaign])
    runs = list(runs) if runs is not None else frozen
    if release_events is None:
        release_events = {"full_pileup": 100000, "hard_scatter": 10240}[campaign]
    ref, cand, broken, inputs, cprobs = _collect(ref_version_dir, cand_version_dir, runs, run_size, release_events,
                                                 hash_inputs, workers)
    g = tm.gate_decisions(ref, cand, run_size, p_d2=fz["p_d2"], rule=rule, min_count=fz["min_count"],
                          n_boot=fz["n_boot"], seed=fz["seed"], broken=broken, bootstrap=fz["bootstrap"])
    r = Result("production_tracking_bound", thresholds={**{k: v for k, v in fz.items() if k not in ("full_pileup", "hard_scatter", "rule")},
                                                       "rule": rule, "runs": runs, "release_events": release_events,
                                                       "run_size": run_size, "rule_p5": RULE_TEXT[rule]})
    p5 = [d for d in g.details if d.startswith("P5") or d.startswith("events not in both")]
    r.expected = r.examined = 1
    if runs != frozen:
        r.fail(f"run list {runs} is not the frozen sample of {campaign} (not binding)")
    for x in cprobs:
        r.fail(x)
    paired, conclusive = _p5_population_checks(r, ref, cand, runs, run_size, release_events, g)
    for d in p5:
        r.fail(d)
    r.info = {"gate_details_other": [d for d in g.details if d not in p5], "gate_info": g.info,
              "gate_expected": g.expected, "gate_examined": g.examined, "paired_events": len(paired),
              "n_conclusive_p5_bins": len(conclusive)}
    if hash_inputs:
        r.info["inputs"] = inputs
    return r


def _same_counts(a, b) -> bool:
    return all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a[:5], b[:5])) and a[5] == b[5]


def release_population(rec: dict, campaign: str) -> tuple[dict, list[str]]:
    """C1 (Codex r7 finding 1): the full-release population from the FROZEN launch record only: reference = the
    record's tracking_reference version dir, candidate = the campaign's version dir, run size, release extent and run
    count as frozen, runs 0..ceil(release / run size) - 1, the campaign's frozen P5 rule. Refused: a record covering a
    subset of the units (rehearsal unit_ranges), fewer frozen runs than the release needs, the same directory on both
    sides, a P5 rule other than this verifier's, or a record frozen with another verifier."""
    cr = rec["campaigns"][campaign]
    run_size, release_events, n_runs = int(cr["run_size"]), int(cr["release_events"]), int(cr["n_runs"])
    ref = ((rec.get("tracking_reference") or {}).get(campaign) or {}).get("version_dir")
    cand = cr["version_dir"]
    runs = list(range((release_events + run_size - 1) // run_size))
    # r10: the runs that HAVE a reference come from the launch record (spec tracking_reference_runs: [first, last]);
    # without the key every released run is paired, as before
    rr = (rec.get("tracking_reference_runs") or {}).get(campaign)
    if rr:
        runs = [n for n in runs if int(rr[0]) <= n <= int(rr[1])]
    rule = (rec.get("tracking_p5_rule") or {}).get(campaign)
    probs = []
    if not runs:
        probs.append(f"no released run inside the record's tracking_reference_runs {rr}")
    if not ref:
        probs.append(f"the launch record has no tracking_reference for {campaign}")
    elif os.path.realpath(ref) == os.path.realpath(cand):
        probs.append("reference and candidate are the same directory (self-comparison)")
    if runs and runs[-1] >= n_runs:
        probs.append(f"the release needs runs 0-{runs[-1]}, the launch record freezes {n_runs}")
    if cr.get("unit_ranges"):
        probs.append(f"the launch record covers a subset of the units (unit_ranges {cr['unit_ranges']}): not a full release")
    if rule != FROZEN_TRACKING["rule"][campaign]:
        probs.append(f"frozen P5 rule {rule!r} is not this verifier's {FROZEN_TRACKING['rule'][campaign]!r}")
    import run_checks
    if (rec.get("verifier") or {}).get("digests") != run_checks.verifier_digests():
        probs.append("the launch record was frozen with another verifier (digests differ)")
    return {"ref_version_dir": ref, "cand_version_dir": cand, "run_size": run_size, "release_events": release_events,
            "n_runs": n_runs, "runs": runs, "rule": rule}, probs


def release_check(campaign, ref_version_dir, cand_version_dir, run_size, release_events, runs, hash_inputs=True,
                  workers=1) -> Result:
    """The full-release P5 check on a given population (tracking_release derives it from the launch record): the
    campaign's rule and the frozen bootstrap over every run given. FAIL also when the two arms are the same
    directory, share a file, or have equal counts in every paired event (self-comparison), and on any P4, P6 or P7
    failure outside the D2 fake-rate bins (D2_FAKE_BINS). info: binned P5 and P6 tables, and the bins that the signed
    production rule (lower bound > -0.002) would fail, for comparison."""
    import tracking_metrics as tm
    fz = FROZEN_TRACKING
    rule = fz["rule"][campaign]
    ref, cand, broken, inputs, cprobs = _collect(ref_version_dir, cand_version_dir, runs, run_size, release_events,
                                                 True, workers)
    g = tm.gate_decisions(ref, cand, run_size, p_d2=fz["p_d2"], rule=rule, min_count=fz["min_count"],
                          n_boot=fz["n_boot"], seed=fz["seed"], broken=broken, bootstrap=fz["bootstrap"])
    r = Result("release_tracking_check", thresholds={**{k: v for k, v in fz.items() if k not in ("full_pileup", "hard_scatter", "rule")},
                                                    "rule": rule, "runs": list(runs), "run_size": run_size,
                                                    "release_events": release_events, "rule_p5": RULE_TEXT[rule],
                                                    "d2_fake_bins": list(D2_FAKE_BINS[campaign])})
    p5 = [d for d in g.details if d.startswith("P5") or d.startswith("events not in both")]
    other = [d for d in g.details if d not in p5]
    d2 = [d for d in other if any(d.startswith(f"P6 {b}: fake change") for b in D2_FAKE_BINS[campaign])]
    r.expected = r.examined = 1
    if os.path.realpath(ref_version_dir) == os.path.realpath(cand_version_dir):
        r.fail("reference and candidate are the same directory (self-comparison)")
    ref_real = {os.path.realpath(f) for f in inputs if f.startswith(str(ref_version_dir).rstrip("/") + "/")}
    cand_real = {os.path.realpath(f) for f in inputs if f.startswith(str(cand_version_dir).rstrip("/") + "/")}
    if ref_real & cand_real:
        r.fail(f"{len(ref_real & cand_real)} table(s) read on both sides (self-comparison)")
    # r9 MEDIUM: two hard links to one table have different realpaths; compare device and inode, and the bytes of
    # the track tables (a copied tracks table is the same reconstruction on both sides)
    def _ids(paths):
        out = set()
        for f in paths:
            try:
                st = os.stat(f)
                out.add((st.st_dev, st.st_ino))
            except OSError:
                pass
        return out
    if ref_real != cand_real and _ids(ref_real) & _ids(cand_real):
        r.fail(f"{len(_ids(ref_real) & _ids(cand_real))} table(s) are the same file on both sides (hard link; self-comparison)")
    def _track_sha(vd):
        pre = str(vd).rstrip("/") + "/"
        return {h for f, h in inputs.items() if f.startswith(pre) and Path(f).parent.name == "tracks"}
    same_tracks = _track_sha(ref_version_dir) & _track_sha(cand_version_dir)
    if same_tracks and os.path.realpath(ref_version_dir) != os.path.realpath(cand_version_dir):
        r.fail(f"{len(same_tracks)} tracks table(s) have the same bytes on both sides (self-comparison)")
    for x in cprobs:
        r.fail(x)
    paired, conclusive = _p5_population_checks(r, ref, cand, runs, run_size, release_events, g)
    if paired and all(_same_counts(ref[e], cand[e]) for e in paired):
        r.fail("equal counts in every paired event: the arms are the same reconstruction (self-comparison)")
    for d in p5:
        r.fail(d)
    for d in other:
        if d not in d2:
            r.fail(f"outside the signed exceptions (D2): {d}")
    r.info = {"gate_details_other": other, "d2_exceptions_used": d2, "gate_info": g.info,
              "gate_expected": g.expected, "gate_examined": g.examined, "paired_events": len(paired),
              "n_runs": len(runs), "n_conclusive_p5_bins": len(conclusive),
              "bins_failing_signed_production_rule": [b["bin"] for b in conclusive if not b["lower"] > -0.002],
              "bins_with_significant_loss": [b["bin"] for b in conclusive if not b["upper"] >= 0]}
    if hash_inputs:
        r.info["inputs"] = inputs
    return r


def tracking_release(campaign, launch_record, launch_digest, workers=1) -> Result:
    """Full-release P5 check after production (module docstring; Codex r7 finding 1): the population comes from the
    frozen launch record (release_population), never from caller arguments. A population problem fails the result
    before any table is read."""
    rec, _ = load_launch_record(launch_record, campaign, launch_digest)
    pop, probs = release_population(rec, campaign)
    if probs:
        r = Result("release_tracking_check", expected=1, examined=1, thresholds={"rule": pop["rule"], "runs": pop["runs"],
                                                                                 "release_events": pop["release_events"],
                                                                                 "run_size": pop["run_size"]})
        for x in probs:
            r.fail(x)
        r.info = {"population": pop, "paired_events": 0, "n_runs": len(pop["runs"]), "n_conclusive_p5_bins": 0}
        return r
    r = release_check(campaign, pop["ref_version_dir"], pop["cand_version_dir"], pop["run_size"], pop["release_events"],
                      pop["runs"], hash_inputs=True, workers=workers)
    for x in reference_manifest_problems(rec, pop["ref_version_dir"], r.info.get("inputs") or {}):
        r.fail(x)
    r.info["population"] = pop
    return r


def reference_manifest_problems(rec: dict, ref_version_dir, inputs: dict) -> list[str]:
    """r9 H10 (Daniel 2026-12-06, decision 2): every reference table READ must be the table of the launch record's
    reference manifest (v23_control.py freeze --reference-manifest: realpath -> size, sha256), compared with the
    sha256 of the bytes counted. A production record without a manifest fails; a rehearsal record without one is not
    checked."""
    man = (rec.get("reference_manifest") or {}).get("files")
    if man is None:
        if rec.get("mode") == "production":
            return ["the production launch record has no reference manifest (freeze --reference-manifest)"]
        return []
    pre = str(ref_version_dir).rstrip("/") + "/"
    bad, n = [], 0
    for f, h in inputs.items():
        if not f.startswith(pre):
            continue
        n += 1
        m = man.get(os.path.realpath(f))
        if m is None:
            bad.append(f"{f} is not in the reference manifest")
        elif m.get("sha256") != h:
            bad.append(f"{f}: bytes read differ from the reference manifest (sha256)")
    if not n:
        bad.append("no reference table was hashed, so none was compared with the reference manifest")
    return [f"reference manifest: {len(bad)} table(s) refused, e.g. {bad[0]}"] if bad else []


# ------------------------------------------------------------------------------------------------ CLI
def extension_faults():
    import extension_checks
    return extension_checks.FAULTS


def extension_settings(rec: dict, campaign: str) -> dict:
    """The block settings of a campaign, from the frozen launch record only (extension_acceptance and the campaign's
    release definition). Raises SystemExit when the record has none."""
    ea = (rec.get("extension_acceptance") or {}).get(campaign)
    if not ea:
        raise SystemExit(f"the launch record has no extension_acceptance for {campaign}")
    cr = rec["campaigns"][campaign]
    return {"release_root": cr["version_dir"], "prefix": cr["prefix"], "run_size": cr["run_size"],
            "chunk_size": cr["chunk_size"], "release_events": cr["release_events"], "block_runs": ea["block_runs"],
            "reference_block": ea["reference_block"], "family_alpha": ea["family_alpha"],
            "release1": dict(ea["release1"]) if ea.get("release1") else None}


def extension_block(campaign, launch_record, launch_digest, block, summary_out, reference_summary=None, workers=1,
                    fault=None, param=None):
    """Results and meta of one extension block (extension_checks.block_report) for a frozen launch record. The
    Release 1 tables read are compared with the record's reference manifest (r9 H10), as the v22 tables are."""
    import extension_checks as ec
    rec, _ = load_launch_record(launch_record, campaign, launch_digest)
    cfg = extension_settings(rec, campaign)
    res, meta = ec.block_report(cfg, block, summary_out, reference_summary, workers, fault, param)
    if cfg.get("release1") and meta["release1_files"]:
        for x in reference_manifest_problems(rec, cfg["release1"]["dir"], meta["release1_files"]):
            res[0].fail(x)
    return res, meta


def _canonical(d) -> bytes:
    return json.dumps(d, sort_keys=True, separators=(",", ":"), default=str).encode()


def load_launch_record(path, campaign, launch_digest):
    """The frozen launch record (v23_control.py freeze): its own digest must verify and equal --launch-digest."""
    rec = json.loads(Path(path).read_text())
    d = hashlib.sha256(_canonical({k: v for k, v in rec.items() if k != "digest"})).hexdigest()
    if d != rec.get("digest"):
        raise SystemExit(f"{path}: digest mismatch (edited after freezing)")
    if rec["digest"] != launch_digest:
        raise SystemExit(f"--launch-digest {launch_digest} is not the digest of {path} ({rec['digest']})")
    if campaign not in rec["campaigns"]:
        raise SystemExit(f"campaign {campaign} not in the launch record")
    return rec, rec["campaigns"][campaign]


def contracts_digest(contracts_dir) -> dict:
    files = sorted(Path(contracts_dir).glob("*.json"))
    per = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    return {"files": per, "combined": hashlib.sha256(_canonical(per)).hexdigest()}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chunk")
    for k in ("--release-root", "--prefix", "--runs-root", "--objects", "--out"):
        c.add_argument(k, required=True)
    for k in ("--chunk", "--chunk-size", "--release-events", "--run-size"):
        c.add_argument(k, type=int, required=True)
    c.add_argument("--truth-dir"); c.add_argument("--particles-contract", default="particles_pu200")
    c.add_argument("--contracts", default=str(HERE / "contracts")); c.add_argument("--resources")
    c.add_argument("--summary"); c.add_argument("--tmpdir"); c.add_argument("--carried", default="particles")
    c.add_argument("--launch-digest", required=True, help="digest of the frozen launch record this result is for")
    c.add_argument("--launch-record", help="the frozen launch record (production): objects, carried shards and "
                                           "approved resources are taken from it and must match the arguments")
    c.add_argument("--campaign", help="campaign of the launch record (required with --launch-record)")
    c.add_argument("--truth-base", help="v1 truth/particles dir the produced truth completes (D8, PU200)")
    c.add_argument("--manifest", action="append", default=[],
                   help="chunk manifest / attempt record of the source packaging attempt (repeatable); its sha256 "
                        "is recorded and its output hashes must equal the shards read")
    rd = sub.add_parser("reduce")
    rd.add_argument("--summaries", required=True); rd.add_argument("--release-events", type=int, required=True)
    rd.add_argument("--chunk-size", type=int, required=True); rd.add_argument("--pileup-mu", type=float)
    rd.add_argument("--out", required=True)
    tb = sub.add_parser("tracking-bound", help="P5 over the frozen sample (writes tracking_bound.json)")
    tb.add_argument("--campaign", required=True, choices=("full_pileup", "hard_scatter"))
    tb.add_argument("--ref-version-dir", required=True, help="reference version dir (v22) with runs/<n>/")
    tb.add_argument("--cand-version-dir", required=True, help="candidate version dir (v23) with runs/<n>/")
    tb.add_argument("--run-size", type=int, required=True)
    tb.add_argument("--release-events", type=int)
    tb.add_argument("--runs", help="comma-separated run list (test only: a list other than the frozen one fails)")
    tb.add_argument("--launch-digest", required=True)
    tb.add_argument("--launch-record", help="the frozen launch record (production): the frozen sample, the release "
                                            "extent and the reference manifest are taken from it")
    tb.add_argument("--no-hash", action="store_true", help="test only: skip the input sha256 (the result then fails)")
    tb.add_argument("--workers", type=int, default=1, help="runs read in parallel processes (same result)")
    tb.add_argument("--out", required=True)
    tr = sub.add_parser("tracking-release", help="P5 over every released run, after production (tracking_release.json); "
                                                 "the population comes from the launch record only")
    tr.add_argument("--campaign", required=True, choices=("full_pileup", "hard_scatter"))
    tr.add_argument("--launch-record", required=True, help="the frozen launch record (reference, candidate, run size, "
                                                           "release extent and run count are taken from it)")
    tr.add_argument("--launch-digest", required=True)
    tr.add_argument("--workers", type=int, default=1, help="runs read in parallel processes (same result)")
    tr.add_argument("--out", required=True)
    eb = sub.add_parser("extension-block", help="acceptance of a block of runs without a v22 reference (PU0 extension): "
                        "population tests against the reference block and tracking paired with Release 1; every "
                        "setting comes from the frozen launch record (extension_acceptance)")
    eb.add_argument("--campaign", required=True)
    eb.add_argument("--launch-record", required=True)
    eb.add_argument("--launch-digest", required=True)
    eb.add_argument("--block", type=int, required=True)
    eb.add_argument("--reference-summary", help="the reference block's summary (required for every other block)")
    eb.add_argument("--summary-out", required=True, help="per-event summary of the block (parquet)")
    eb.add_argument("--workers", type=int, default=1, help="release chunks read in parallel processes (same result)")
    eb.add_argument("--inject", choices=extension_faults(), help="test only: the report then carries a failing result")
    eb.add_argument("--inject-param", help="one number, or two separated by a comma (efficiency_drop: share,bin)")
    eb.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    extra_meta = {}
    import run_checks
    digests_at_start = run_checks.verifier_digests()      # r9 H9: compared with the digests at the end of the run
    if os.environ.get(CLEAN_ENV) == "1":
        notsrc = sorted(m.__name__ for m in list(sys.modules.values())
                        if getattr(m, "__file__", None) and Path(m.__file__).resolve().parent == HERE
                        and not str(m.__file__).endswith(".py"))
        if notsrc:
            raise SystemExit(f"verifier modules not loaded from their .py source: {notsrc}")
    if a.cmd in ("tracking-bound", "tracking-release", "extension-block") and Path(a.out).exists():
        # an earlier report never survives a new run that dies before writing (r9 H10)
        os.rename(a.out, f"{a.out}.superseded.{time.strftime('%Y%m%dT%H%M%S')}.{os.getpid()}")
    if a.cmd == "chunk":
        objects = [o for o in a.objects.split(",") if o]
        carried = tuple(x for x in a.carried.split(",") if x)
        res_d = json.loads(Path(a.resources).read_text()) if a.resources else None
        frozen = None
        if a.launch_record:
            if not a.campaign:
                raise SystemExit("--launch-record needs --campaign")
            rec, cr = load_launch_record(a.launch_record, a.campaign, a.launch_digest)
            want_obj = list(cr["objects"]) + list(cr["carried_objects"])
            if sorted(objects) != sorted(want_obj):
                raise SystemExit(f"--objects {sorted(objects)} != the launch record's {sorted(want_obj)}")
            if sorted(carried) != sorted(cr["carried_objects"]):
                raise SystemExit(f"--carried {sorted(carried)} != the launch record's {sorted(cr['carried_objects'])}")
            if a.prefix != cr["prefix"] or (a.chunk_size, a.release_events, a.run_size) != \
                    (cr["chunk_size"], cr["release_events"], cr["run_size"]):
                raise SystemExit("prefix / chunk size / release events / run size differ from the launch record")
            if res_d is not None and res_d != rec.get("approved_resources"):
                raise SystemExit("--resources differ from the launch record's approved resources")
            res_d = rec.get("approved_resources") or None
            frozen = {o: sorted(cr["carried"].get(o, {})) for o in cr["carried_objects"]}
            tbase = cr.get("truth_base")
            if tbase and a.truth_base and os.path.realpath(tbase if isinstance(tbase, str) else tbase.get("dir")) != os.path.realpath(a.truth_base):
                raise SystemExit("--truth-base differs from the launch record's truth_base")
            if tbase and not a.truth_base:
                a.truth_base = tbase if isinstance(tbase, str) else tbase.get("dir")
            if a.campaign == "full_pileup" and "particles" not in cr["carried_objects"] and not a.truth_base:
                raise SystemExit("full_pileup truth/particles is produced (D8): the launch record must name its truth_base")
            if Path(a.contracts).resolve() != (Path(rec["verifier"]["dir"]) / "contracts").resolve():
                raise SystemExit("--contracts is not the frozen verifier's contracts directory")
            # r9 H8: the particles contract is the campaign's frozen one, by name
            want_pc = (cr.get("verify") or {}).get("particles_contract")
            if a.particles_contract != want_pc:
                raise SystemExit(f"--particles-contract {a.particles_contract!r} is not the launch record's {want_pc!r}")
        if not checks._CONTRACT_STEM.fullmatch(a.particles_contract or ""):
            raise SystemExit(f"--particles-contract {a.particles_contract!r} must be a bare contract name, not a path")
        # the packager's particles_completed (D8) is published as truth/particles: verified as the produced
        # object "particles"; the report keeps the launch record's names (objects_named)
        objects_named = list(objects)
        # likewise the PU0 particles_full (every MCParticle, written per run by reco_tables truth_tables)
        objects = ["particles" if o in ("particles_completed", "particles_full") else o for o in objects]
        rr = Path(a.runs_root)
        win = chunk_window(a.chunk, a.chunk_size, a.release_events)
        run_dirs = {run: rr / str(run) for run, _, _ in run_intersections(win[0], win[1], a.run_size)}
        out = verify_chunk(a.release_root, a.prefix, a.chunk, a.chunk_size, a.release_events, a.run_size, run_dirs,
                           objects, a.contracts, a.particles_contract, a.truth_dir, carried, res_d, a.tmpdir, a.summary,
                           truth_base=a.truth_base, carried_frozen=frozen, require_resources=bool(a.launch_record))
        # source packaging attempt: its manifest's outputs must be the shards read, byte for byte
        man = {}
        src = Result("source_manifest", thresholds={"manifests": a.manifest})
        real = {os.path.realpath(k): v for k, v in SHARDS.items()}
        covered = set()
        for mp in a.manifest:
            src.expected += 1; src.examined += 1
            man[mp] = _sha(mp)
            doc_m = json.loads(Path(mp).read_text())
            # a run_stage attempt record embeds the packager's chunk manifest as container_record
            outs = ((doc_m.get("container_record") or doc_m).get("outputs") or {})
            for f, m in outs.items():
                rf = os.path.realpath(f)
                if rf in real:
                    covered.add(rf)
                    if real[rf] != (m or {}).get("sha256"):
                        src.fail(f"{Path(f).name}: read bytes differ from the manifest {Path(mp).name}")
        if a.manifest:
            prod = {os.path.realpath(object_dir(Path(a.release_root), o) / shard_name(a.prefix, o, win[0], win[1]))
                    for o in objects if o not in carried}
            for f in sorted(prod - covered):
                src.fail(f"{Path(f).name}: produced shard not among the outputs of the given manifests")
        if a.launch_record and not a.manifest:
            src.expected += 1; src.fail("production verification needs the chunk manifest of the source packaging attempt")
        if src.expected:
            out.append(src)
        summary_sha = _sha(a.summary) if a.summary and Path(a.summary).exists() else None
        # r9 H8: the contract files the schema check parsed, hashed from the bytes it parsed
        contracts_read = {}
        for r_ in out:
            if r_.check == "schema":
                contracts_read = dict(r_.info.get("contracts_read") or {})
        extra_meta = {"campaign": a.campaign, "objects": objects_named, "carried": list(carried),
                      "contracts_dir": str(Path(a.contracts).resolve()), "contracts_sha256": contracts_digest(a.contracts),
                      "contracts_read": contracts_read,
                      "approved_resources": res_d,
                      "resources_sha256": hashlib.sha256(_canonical(res_d)).hexdigest() if res_d else None,
                      "summary_sha256": summary_sha, "source_manifests": man,
                      "launch_record": str(Path(a.launch_record).resolve()) if a.launch_record else None,
                      "truth_base": a.truth_base, "carried_frozen": frozen}
    elif a.cmd == "reduce":
        paths = sorted(glob.glob(a.summaries))
        S = [json.loads(Path(p).read_text()) for p in paths]
        out = reduce(S, a.release_events, a.chunk_size, a.pileup_mu)
    elif a.cmd == "extension-block":
        ipar = [float(x) for x in a.inject_param.split(",")] if a.inject_param else None
        if ipar is not None:
            ipar = ipar[0] if len(ipar) == 1 else [ipar[0], int(ipar[1])]
        out, extra_meta = extension_block(a.campaign, a.launch_record, a.launch_digest, a.block, a.summary_out,
                                          a.reference_summary, a.workers, a.inject, ipar)
        extra_meta.update({"campaign": a.campaign, "launch_digest": a.launch_digest,
                           "launch_record": str(Path(a.launch_record).resolve())})
    elif a.cmd == "tracking-release":
        r = tracking_release(a.campaign, a.launch_record, a.launch_digest, workers=a.workers)
        out = [r]
        pop = r.info.get("population") or {}
        extra_meta = {"campaign": a.campaign, "runs": r.thresholds.get("runs"),
                      "ref_version_dir": pop.get("ref_version_dir"), "cand_version_dir": pop.get("cand_version_dir"),
                      "run_size": pop.get("run_size"), "release_events": pop.get("release_events"),
                      "inputs_sha256": r.info.pop("inputs", None), "launch_digest": a.launch_digest,
                      "launch_record": str(Path(a.launch_record).resolve())}
    else:
        runs = [int(x) for x in a.runs.split(",")] if a.runs else None
        rec_tb, frozen_runs = None, None
        if a.launch_record:
            rec_tb, cr = load_launch_record(a.launch_record, a.campaign, a.launch_digest)
            frozen_runs = (rec_tb.get("frozen_tracking_sample") or {}).get(a.campaign)
            if not frozen_runs:
                raise SystemExit(f"the launch record has no frozen_tracking_sample for {a.campaign}")
            if a.run_size != cr["run_size"] or a.release_events not in (None, cr["release_events"]):
                raise SystemExit("run size / release events differ from the launch record")
            a.release_events = cr["release_events"]
            want_ref = ((rec_tb.get("tracking_reference") or {}).get(a.campaign) or {}).get("version_dir")
            if not want_ref or os.path.realpath(a.ref_version_dir) != os.path.realpath(want_ref) or \
                    os.path.realpath(a.cand_version_dir) != os.path.realpath(cr["version_dir"]):
                raise SystemExit("--ref-version-dir / --cand-version-dir are not the launch record's")
        r = tracking_bound(a.campaign, a.ref_version_dir, a.cand_version_dir, a.run_size, runs, a.release_events,
                           hash_inputs=not a.no_hash, workers=a.workers, frozen_runs=frozen_runs)
        if a.no_hash:
            r.fail("inputs not hashed (--no-hash): not binding")
        elif rec_tb is not None:
            for x in reference_manifest_problems(rec_tb, a.ref_version_dir, r.info.get("inputs") or {}):
                r.fail(x)
        out = [r]
        extra_meta = {"campaign": a.campaign, "runs": r.thresholds["runs"], "ref_version_dir": a.ref_version_dir,
                      "cand_version_dir": a.cand_version_dir, "inputs_sha256": r.info.pop("inputs", None),
                      "launch_digest": a.launch_digest,
                      "launch_record": str(Path(a.launch_record).resolve()) if a.launch_record else None}
    meta = {"cmd": vars(a), "wall_s": round(time.time() - t0, 1),
            "maxrss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, **extra_meta}
    if a.cmd == "chunk":
        meta.update({"window": list(win), "shards": dict(SHARDS), "launch_digest": a.launch_digest})
    elif a.cmd == "reduce":
        meta["summaries_sha256"] = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
    meta["verifier_sha256"] = run_checks.verifier_digests()
    if meta["verifier_sha256"] != digests_at_start:
        # r9 H9: the files changed while the verifier ran; the code that ran is not the code hashed
        changed = Result("verifier_identity", expected=1, examined=1)
        changed.fail("verifier files changed during the run (digests at start and end differ)")
        out.append(changed)
    doc = write_results(out, Path(a.out), meta)
    for r in out:
        print(f"{'PASS' if r.passed else 'FAIL'} {r.check:26s} expected {r.expected} examined {r.examined} "
              f"failed {r.failed} {r.details[:2]}")
    print(f"wall {meta['wall_s']} s, max RSS {meta['maxrss_gb']:.2f} GB")
    return 0 if doc["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
