"""Run the frozen structural check list on a packaged candidate and write a result file.

  python run_checks.py --cand DIR --prefix PREFIX --first 0 --last N --chunk C --objects tracks,pfos,... \
      [--expected-events FILE.json] [--object-spec FILE.json] [--particles-contract particles_pu200] \
      [--native-run DIR --run R --run-size S] [--zero-time tracker_hits.time,tracker_hits.var_time] --out results.json

Check list (run_all): inventory, event_identity, schema, links, shared_hits and track_numeric (tracks or
truth_tracks present), pfo_track_kinematics (pfos and tracks present), vertices_content (vertices present),
time_units (with --native-run). Exit 0 only if every result passes (examined == expected, failed == 0,
skipped == 0). Results carry the sha256 of every verifier file and of the contract manifest.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import checks  # noqa: E402
from vlib import env_info, write_results  # noqa: E402


def verifier_digests():
    # every contract file the schema check reads, not only the manifest (Codex round 6, finding 4)
    files = sorted(HERE.glob("*.py")) + sorted((HERE / "contracts").glob("*.json"))
    return {(f"contracts/{f.name}" if f.parent.name == "contracts" else f.name): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in files if f.exists()}


def _guard(name, fn, *a, **k):
    """A check that raises becomes a failed result naming the exception (never a pass, never a crash)."""
    try:
        return fn(*a, **k)
    except Exception as e:  # noqa: BLE001
        r = checks.Result(name, expected=1, examined=1)
        r.fail(f"exception: {e!r}")
        return r


def run_all(cand, prefix, first, last, chunk, objects, contracts, particles_contract="particles_pu200",
            expected_events=None, object_spec=None, native_run=None, run=0, run_size=None, zero_time=(),
            link_sources=None, ntuples=None):
    cand = Path(cand)
    exp = list(expected_events) if expected_events is not None else list(range(first, last + 1))
    res = [_guard("inventory", checks.inventory, cand, objects, first, last, chunk, prefix, object_spec),
           _guard("event_identity", checks.event_identity, cand, objects, first, last, exp, object_spec),
           _guard("schema", checks.schema, cand, objects, contracts, {"particles": particles_contract},
                  carried=tuple(object_spec or {})),
           _guard("links", checks.links, cand, exp, objects)]
    trk_tables = tuple(o for o in ("tracker_hits", "tracker_simhits") if o in objects)
    if trk_tables:
        res.append(_guard("tracker_columns", checks.tracker_columns, cand, trk_tables))
        if first == 0:
            res.append(_guard("tracker_surfaces", checks.tracker_surfaces, cand, prefix, contracts, cand))
    tobj = tuple(o for o in ("tracks", "truth_tracks") if o in objects)
    if tobj:
        res += [_guard("shared_hits", checks.shared_hits, cand, tobj),
                _guard("track_numeric", checks.track_numeric, cand, tobj)]
    if "pfos" in objects and "tracks" in objects:
        res.append(_guard("pfo_track_kinematics", checks.pfo_track_kinematics, cand))
    if "vertices" in objects:
        res.append(_guard("vertices_content", checks.vertices_content, cand))
        if "particles" in objects and "tracker_simhits" in objects:
            res.append(_guard("vertex_truth_links", checks.vertex_truth_links, cand))
        if link_sources:
            res.append(_guard("vertex_links_vs_source", checks.vertex_links_vs_source, cand, link_sources, run_size))
        if ntuples:
            res.append(_guard("vertices_vs_ntuple", checks.vertices_vs_ntuple, cand, ntuples, run_size))
    if native_run:
        res.append(_guard("time_units", checks.time_units, native_run, cand, run, run_size, zero_sentinel=zero_time))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--objects", required=True)
    ap.add_argument("--contracts", default=str(HERE / "contracts"))
    ap.add_argument("--particles-contract", default="particles_pu200")
    ap.add_argument("--expected-events")
    ap.add_argument("--object-spec")
    ap.add_argument("--native-run")
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--run-size", type=int)
    ap.add_argument("--zero-time", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    exp = json.loads(Path(a.expected_events).read_text()) if a.expected_events else None
    spec = {k: tuple(v) for k, v in json.loads(Path(a.object_spec).read_text()).items()} if a.object_spec else None
    res = run_all(a.cand, a.prefix, a.first, a.last, a.chunk, a.objects.split(","), a.contracts,
                  a.particles_contract, exp, spec, a.native_run, a.run, a.run_size,
                  [x for x in a.zero_time.split(",") if x])
    doc = write_results(res, Path(a.out), {"cand": a.cand, "verifier_sha256": verifier_digests(), **env_info()})
    for r in res:
        print(f"{'PASS' if r.passed else 'FAIL'} {r.check:22s} expected {r.expected} examined {r.examined} "
              f"failed {r.failed} skipped {r.skipped} {r.details[:2]}")
    return 0 if doc["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
