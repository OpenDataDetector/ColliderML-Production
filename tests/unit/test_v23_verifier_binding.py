"""r9 verifier findings: H12 (event ids are never cast from a non-integer type), H8 (the particles contract is the
campaign's, by name, and the bytes read are bound), H9 (the verifier's identity is hashed without importing it and
its modules run from source, never from stale bytecode), MEDIUM (hard-linked or copied track tables are a
self-comparison), H10 on the verifier side (reference tables read are compared with the reference manifest)."""
import hashlib
import json
import os
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
pytest.importorskip("scipy")
pq = pytest.importorskip("pyarrow.parquet")

REPO = Path(__file__).resolve().parents[2]
VERIFY = REPO / "scripts" / "production" / "verify"
sys.path.insert(0, str(REPO / "scripts" / "cli"))
sys.path.insert(0, str(REPO / "scripts" / "production"))
import v23_control as vc  # noqa: E402


@pytest.fixture
def verifier():
    """The verifier's modules, importable for the test and removed again (their names are generic)."""
    sys.path.insert(0, str(VERIFY))
    import checks, chunk_verify, tracking_metrics, vlib  # noqa: E401
    yield {"checks": checks, "cv": chunk_verify, "tm": tracking_metrics, "vlib": vlib}
    sys.path.remove(str(VERIFY))


def test_v23_h12_event_ids_are_not_cast_from_floats(verifier):
    vlib = verifier["vlib"]
    good = pa.table({"event_id": pa.array([0, 1, 2], pa.uint32())})
    assert vlib.by_event(good) == {0: 0, 1: 1, 2: 2}
    forged = pa.table({"event_id": pa.array([-0.5, 1.0, 2.0])})       # the review's trigger: -0.5 became event 0
    with pytest.raises(ValueError, match="not an integer type"):
        vlib.by_event(forged)
    with pytest.raises(ValueError, match="not an integer type"):
        vlib.index_events(forged)
    with pytest.raises(ValueError, match="null"):
        vlib.by_event(pa.table({"event_id": pa.array([0, None], pa.int64())}))
    with pytest.raises(ValueError, match="not an integer type"):
        vlib.by_event(pa.table({"event_id": pa.array(["0", "1"])}))


def test_v23_h12_a_malformed_reference_table_fails_the_run_instead_of_pairing(verifier, tmp_path, monkeypatch):
    cv = verifier["cv"]

    def boom(d):
        raise ValueError("event_id has type double, not an integer type")
    monkeypatch.setattr(cv, "read_native_arm", boom)
    counts, broken, inputs, probs = cv._arm_counts(str(tmp_path / "runs" / "0"), 0, 64, 100000, True, "ref")
    assert counts == {} and probs and "unreadable or malformed" in probs[0]


def test_v23_h8_contract_is_a_bare_name_and_the_bytes_read_are_recorded(verifier, tmp_path):
    checks, cv = verifier["checks"], verifier["cv"]
    cand = tmp_path / "cand" / "parquet" / "truth" / "particles"
    cand.mkdir(parents=True)
    pq.write_table(pa.table({"event_id": pa.array([0], pa.uint32())}), cand / "p.truth.particles.events0-0.parquet")
    evil = tmp_path / "evil.json"
    evil.write_text(json.dumps({"fields": [{"name": "event_id", "type": "uint32", "nullable": True}]}))
    r = checks.schema(tmp_path / "cand", ["particles"], VERIFY / "contracts", {"particles": str(evil.with_suffix(""))})
    assert not r.passed and "not a bare contract name" in r.details[0] and r.info["contracts_read"] == {}
    r = checks.schema(tmp_path / "cand", ["particles"], VERIFY / "contracts", {"particles": "particles_pu0"})
    want = hashlib.sha256((VERIFY / "contracts" / "particles_pu0.json").read_bytes()).hexdigest()
    assert r.info["contracts_read"] == {"particles_pu0.json": want}
    base = ["chunk", "--release-root", str(tmp_path), "--prefix", "p", "--runs-root", str(tmp_path), "--objects", "tracks",
            "--out", str(tmp_path / "o.json"), "--chunk", "0", "--chunk-size", "1", "--release-events", "1",
            "--run-size", "1", "--carried", ""]
    with pytest.raises(SystemExit, match="bare contract name"):
        cv.main(base + ["--launch-digest", "d", "--particles-contract", str(evil.with_suffix(""))])
    rec = {"campaigns": {"c": {"objects": ["tracks"], "carried_objects": [], "prefix": "p", "chunk_size": 1,
                               "release_events": 1, "run_size": 1, "carried": {},
                               "verify": {"particles_contract": "particles_pu0"}}},
           "verifier": {"dir": str(VERIFY)}}
    rec["digest"] = vc.record_digest(rec)
    (tmp_path / "launch.json").write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="is not the launch record's 'particles_pu0'"):
        cv.main(base + ["--launch-digest", rec["digest"], "--launch-record", str(tmp_path / "launch.json"),
                        "--campaign", "c", "--particles-contract", "particles_pu200"])


def test_v23_h9_controller_hashes_the_verifier_without_importing_it(tmp_path):
    code = ("import sys, json; sys.path[:0] = [sys.argv[1], sys.argv[2]]; import v23_control as vc; "
            "d = vc._verifier_digests(sys.argv[3]); "
            "assert not {'run_checks', 'chunk_verify', 'vlib'} & set(sys.modules), 'verifier imported'; print(json.dumps(d))")
    out = subprocess.run([sys.executable, "-c", code, str(REPO / "scripts/cli"), str(REPO / "scripts/production"), str(VERIFY)],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    sys.path.insert(0, str(VERIFY))
    try:
        import run_checks
        assert json.loads(out.stdout) == run_checks.verifier_digests(), "same file list and hashes as the verifier's own"
    finally:
        sys.path.remove(str(VERIFY))
    v = tmp_path / "verify"
    (v / "contracts").mkdir(parents=True)
    (v / "a.py").write_text("X = 1\n")
    (v / "README.md").write_text("doc")
    (v / "__pycache__").mkdir()
    (v / "contracts" / "c.json").write_text("{}")
    assert vc.verifier_tree_problems(str(v)) == []
    for shadow in ("a.cpython-313-x86_64-linux-gnu.so", "a.pyc", "vlib"):
        q = v / shadow
        q.mkdir() if shadow == "vlib" else q.write_text("x")
        assert vc.verifier_tree_problems(str(v)), f"{shadow} could be imported instead of a hashed source"
        q.rmdir() if shadow == "vlib" else q.unlink()
    env = vc.verifier_env()
    assert env["PYTHONDONTWRITEBYTECODE"] == "1" and os.listdir(env["PYTHONPYCACHEPREFIX"]) == []
    os.rmdir(env["PYTHONPYCACHEPREFIX"])


def test_v23_h9_the_verifier_runs_its_sources_not_stale_bytecode(tmp_path):
    """A stale, import-valid vlib bytecode (same source size and mtime) next to the approved source: plain Python
    executes it; the verifier's command line does not."""
    v = tmp_path / "verify"
    shutil.copytree(VERIFY, v, ignore=shutil.ignore_patterns("__pycache__"))
    src = v / "vlib.py"
    orig = src.read_text()
    st = os.stat(src)
    stale = orig.replace("C_MM_PER_NS = 299.792458", "C_MM_PER_NS = 1/0 # 2458")
    assert stale != orig and len(stale) == len(orig)
    src.write_text(stale)
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns))
    py_compile.compile(str(src), doraise=True)
    src.write_text(orig)
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns))
    env = {k: val for k, val in os.environ.items() if not k.startswith(("PYTHONPYCACHE", "PYTHONDONTWRITE", "COLLIDERML_"))}
    plain = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import vlib", str(v)],
                           capture_output=True, text=True, env=env)
    assert "ZeroDivisionError" in plain.stderr, "the planted bytecode is what a plain import executes"
    out = subprocess.run([sys.executable, str(v / "chunk_verify.py"), "reduce", "--summaries", str(tmp_path / "none*.json"),
                          "--release-events", "1", "--chunk-size", "1", "--out", str(tmp_path / "reduce.json")],
                         capture_output=True, text=True, env=env)
    assert "ZeroDivisionError" not in out.stderr, out.stderr[-800:]
    doc = json.loads((tmp_path / "reduce.json").read_text())
    assert doc["meta"]["verifier_sha256"]["vlib.py"] == hashlib.sha256(orig.encode()).hexdigest()


def _fake_arms(verifier, monkeypatch, base, cand_gain=4.0):
    """Synthetic per-event counts (as the verifier self-test): the candidate gains efficiency below 1 GeV."""
    import numpy as np
    cv, tm = verifier["cv"], verifier["tm"]
    NB = tm.NB

    def counts(gain):
        den, num = np.zeros(NB), np.zeros(NB)
        for b in range(NB):
            i = divmod(b, len(tm.ETA) - 1)[0]
            if i >= 2:
                den[b], num[b] = 20, 18
            elif i == 0 and gain:
                den[b], num[b] = 20, 10 + gain
        z = np.zeros(NB)
        return (num, den, z.copy(), z.copy(), den.copy(), {})

    def fake_counts(d, tables=None):
        return {e: counts(cand_gain if "cand" in Path(d).parts else 0.0) for e in range(64)}, []

    def fake_read(d):
        return {}, {str(f): hashlib.sha256(f.read_bytes()).hexdigest()
                    for fs in cv.native_arm_files(d).values() for f in fs}
    monkeypatch.setattr(tm, "per_event_counts", fake_counts)
    monkeypatch.setattr(cv, "read_native_arm", fake_read)
    for n in range(20):
        for side in ("ref", "cand"):
            d = base / side / "runs" / str(n) / "tracks"
            d.mkdir(parents=True)
            (d / "t.parquet").write_text(f"{side} tracks {n}")
    return cv


def test_v23_medium_hard_linked_or_copied_track_tables_are_a_self_comparison(verifier, tmp_path, monkeypatch):
    cv = _fake_arms(verifier, monkeypatch, tmp_path)
    run = lambda: cv.release_check("full_pileup", tmp_path / "ref", tmp_path / "cand", 64, 1280, list(range(20)))
    assert run().passed
    t = tmp_path / "cand" / "runs" / "3" / "tracks" / "t.parquet"
    t.unlink()
    os.link(tmp_path / "ref" / "runs" / "3" / "tracks" / "t.parquet", t)       # another realpath, the same inode
    r = run()
    assert not r.passed and any("same file on both sides" in d for d in r.details)
    t.unlink()
    shutil.copy(tmp_path / "ref" / "runs" / "3" / "tracks" / "t.parquet", t)
    r = run()
    assert not r.passed and any("same bytes on both sides" in d for d in r.details)


def test_v23_h10_reference_tables_read_are_compared_with_the_manifest(verifier, tmp_path):
    cv = verifier["cv"]
    ref = tmp_path / "v22"
    f = ref / "runs" / "1" / "tracks" / "t.parquet"
    f.parent.mkdir(parents=True)
    f.write_text("reference tracks")
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    rec = {"mode": "production", "reference_manifest": {"files": {os.path.realpath(f): {"sha256": sha}}}}
    assert cv.reference_manifest_problems(rec, ref, {str(f): sha}) == []
    assert "differ from the reference manifest" in cv.reference_manifest_problems(rec, ref, {str(f): "0" * 64})[0]
    other = ref / "runs" / "2" / "tracks" / "t.parquet"
    assert "not in the reference manifest" in cv.reference_manifest_problems(rec, ref, {str(other): sha})[0]
    assert cv.reference_manifest_problems({"mode": "production"}, ref, {str(f): sha}), "production needs the manifest"
    assert cv.reference_manifest_problems({"mode": "rehearsal"}, ref, {str(f): sha}) == []
    assert cv.reference_manifest_problems(rec, ref, {}), "nothing hashed means nothing compared"


def test_v23_runs_with_a_reference_come_from_the_launch_record(verifier):
    cv = verifier["cv"]
    import run_checks
    cr = {"run_size": 1280, "release_events": 1280000, "n_runs": 1000, "version_dir": "/staging/v23"}
    rec = {"campaigns": {"hard_scatter": cr}, "tracking_reference": {"hard_scatter": {"version_dir": "/published/v22"}},
           "tracking_p5_rule": {"hard_scatter": "production"}, "verifier": {"digests": run_checks.verifier_digests()},
           "tracking_reference_runs": {"hard_scatter": [0, 7]}}
    pop, probs = cv.release_population(rec, "hard_scatter")
    assert probs == [] and pop["runs"] == list(range(8)), "1,000 PU0 runs, v22 reference for runs 0-7 only"
    del rec["tracking_reference_runs"]
    assert cv.release_population(rec, "hard_scatter")[0]["runs"] == list(range(1000))
    assert vc.reference_runs({"tracking_reference_runs": {"hard_scatter": [0, 7]}}, "hard_scatter", 1280, 1280000) == list(range(8))
