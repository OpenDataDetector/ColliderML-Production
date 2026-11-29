"""The v23 production verifier (scripts/production/verify), tracked in this repository since r8: its self-test (about
185 cases: clean fixtures pass, every named mutation fails its check, known answers match) must pass with 0 skipped,
and the files whose digests a launch record binds must all be tracked."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
VERIFY = REPO / "scripts" / "production" / "verify"

pytest.importorskip("scipy")
pytest.importorskip("uproot")


def test_verifier_files_are_tracked():
    sys.path.insert(0, str(VERIFY))
    try:
        import run_checks
        digests = run_checks.verifier_digests()
    finally:
        sys.path.remove(str(VERIFY))
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "scripts/production/verify"], capture_output=True, text=True)
    tracked = {Path(p).relative_to("scripts/production/verify").as_posix() for p in out.stdout.split()}
    assert digests and set(digests) <= tracked, sorted(set(digests) - tracked)


def test_verifier_selftest_passes(tmp_path):
    report = tmp_path / "selftest.json"
    env = dict(os.environ, MPLCONFIGDIR=str(tmp_path / "mpl"))
    r = subprocess.run([sys.executable, str(VERIFY / "selftest.py"), str(tmp_path / "work"), str(report)],
                       cwd=str(VERIFY), capture_output=True, text=True, env=env, timeout=1200)
    doc = json.loads(report.read_text())
    bad = [x["case"] for x in doc["results"] if not x["ok"]]
    assert r.returncode == 0 and doc["selftest_pass"] and doc["skipped"] == 0 and not bad, (bad, r.stdout[-2000:])
