"""r9 H4: the production writer entry points refuse to run without the pinned launch record, and an attempt counts
as accepted for a production record only when it ran under that record."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v23_freeze_harness import CAMP, SHA, Campaign, REPO, rp, vc  # noqa: E402


def _cfg(tmp_path):
    v = tmp_path / "base" / "hard_scatter" / "ttbar" / "v23"
    v.mkdir(parents=True)
    (v / ".provenance_required").write_text("")
    return v, {"stage": "digitization", "campaign": "hard_scatter", "dataset": "ttbar", "version": "v23",
               "common": {"output_base_dir": str(tmp_path / "base")}, "provenance": {"record": True}}


def test_v23_h4_writers_need_the_pinned_launch_record(tmp_path):
    v, cfg = _cfg(tmp_path)
    assert rp.provenance_required_error(cfg) is None, "the config records provenance: the old gate passes"
    assert "written only under a frozen launch record" in rp.launch_record_error(cfg, env={})
    rec = {"campaigns": {"hard_scatter": {"version_dir": str(v)}}}
    rec["digest"] = rp.launch_record_digest(rec)
    assert rec["digest"] == vc.record_digest(rec), "run_provenance and the controller compute the same digest"
    path = tmp_path / "launch.json"
    path.write_text(json.dumps(rec))
    env = {rp.LAUNCH_RECORD_ENV: str(path), rp.LAUNCH_DIGEST_ENV: rec["digest"]}
    assert rp.launch_record_error(cfg, env=env) is None
    assert "written only" in rp.launch_record_error(cfg, env={rp.LAUNCH_RECORD_ENV: str(path)}), "record without its pin"
    assert "pinned digest" in rp.launch_record_error(cfg, env=dict(env, **{rp.LAUNCH_DIGEST_ENV: "0" * 64}))
    other = {"campaigns": {"hard_scatter": {"version_dir": str(tmp_path / "elsewhere")}}}
    other["digest"] = rp.launch_record_digest(other)
    path.write_text(json.dumps(other))
    assert "does not cover" in rp.launch_record_error(cfg, env=dict(env, **{rp.LAUNCH_DIGEST_ENV: other["digest"]}))
    (v / ".provenance_required").unlink()
    assert rp.launch_record_error(cfg, env={}) is None, "a rehearsal dir without the marker is not gated"
    os.symlink("/global/cfs/cdirs/m4958/data/ColliderML/staging/simulation/x/runs", v / "runs")   # dangling, never followed
    assert "written only under a frozen launch record" in rp.launch_record_error(cfg, env={}), "runs/ links into production"
    (v / "runs").unlink()
    mixed = dict(cfg, output_base_dir="/global/cfs/cdirs/m4958/data/ColliderML/staging/simulation")
    assert "differ" in rp.launch_record_error(mixed, env={}), "a second base under a production root is classified"


def test_v23_h4_run_runs_interactive_refuses_before_any_write(tmp_path):
    v, cfg = _cfg(tmp_path)
    cfg_path = tmp_path / "digitization.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    env = {k: val for k, val in os.environ.items() if not k.startswith("COLLIDERML_")}
    env["PY"] = sys.executable
    out = subprocess.run(["bash", str(REPO / "scripts/cli/run_runs_interactive.sh"), str(cfg_path), "0", "0"],
                         capture_output=True, text=True, env=env)
    assert out.returncode == 1 and "frozen launch record" in out.stdout, out.stdout + out.stderr
    assert sorted(x.name for x in v.iterdir()) == [".provenance_required"], "nothing was written"


def test_v23_h4_attempt_records_carry_the_launch_digest(tmp_path, monkeypatch):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("stage: digitization\n")
    monkeypatch.setenv(rp.LAUNCH_DIGEST_ENV, "d" * 64)
    rec = rp.build_record(config={"stage": "digitization"}, config_path=cfg, unit=0, rc=0, t_start=time.time(),
                          t_end=time.time(), repo=None, base=tmp_path, container=None, env_setup_path=cfg)
    assert rec["launch_digest"] == "d" * 64


def test_v23_h4_a_production_unit_is_accepted_only_under_its_launch_record(tmp_path, monkeypatch, capsys):
    camp = Campaign(tmp_path, monkeypatch)
    rc, rec = camp.freeze()
    assert rc == 0, capsys.readouterr().out
    cr = rec["campaigns"][CAMP]
    prov = camp.version / "runs" / "0" / "provenance"
    prov.mkdir()
    attempt = {"status": "complete", "return_code": 0, "git": {"sha": SHA}, "image_id": "1" * 64,
               "effective_config_sha256": cr["stages"]["digitization"]["effective_config_sha256"]}
    (prov / "digitization_attempt1.json").write_text(json.dumps(attempt))
    st = vc.unit_state(rec, cr, "digitization", 0, set())
    assert st["state"] == "mismatch" and "launch digest" in st["why"][0], st
    (prov / "digitization_attempt1.json").write_text(json.dumps(attempt | {"launch_digest": rec["digest"]}))
    assert vc.unit_state(rec, cr, "digitization", 0, set())["state"] == "accepted"
