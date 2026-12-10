"""r9 H1: a replacement launch record with a recomputed digest is refused: the digest printed by freeze is an
independent pin (--launch-digest / COLLIDERML_LAUNCH_DIGEST) that dispatch passes on to every worker; a production
record is compared with its content rules and its tracked spec; the record file is read-only."""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v23_freeze_harness import CAMP, Campaign, ro, vc  # noqa: E402


@pytest.fixture
def frozen(tmp_path, monkeypatch, capsys):
    camp = Campaign(tmp_path, monkeypatch)
    rc, rec = camp.freeze()
    assert rc == 0, capsys.readouterr().out
    return camp, rec


def _forge(camp, rec, name="forged.json", **change):
    """An edited copy of the record with a recomputed digest, as the review's trigger."""
    forged = json.loads(json.dumps(rec)) | change
    forged["digest"] = vc.record_digest(forged)
    return ro(camp.record.parent / name, json.dumps(forged)), forged


def test_v23_h1_a_record_with_a_recomputed_digest_does_not_match_the_pin(frozen, monkeypatch, capsys):
    camp, rec = frozen
    assert vc.load_record(camp.record, rec["digest"])["digest"] == rec["digest"]
    path, forged = _forge(camp, rec, require_tracking_release=False)
    assert vc.load_record(path)["digest"] == forged["digest"], "the embedded digest alone accepts the forged record"
    with pytest.raises(SystemExit, match="not the pinned launch record digest"):
        vc.load_record(path, rec["digest"])
    monkeypatch.setenv(vc.DIGEST_ENV, rec["digest"])           # as a dispatched job has it
    with pytest.raises(SystemExit, match="not the pinned launch record digest"):
        vc.load_record(path)
    monkeypatch.delenv(vc.DIGEST_ENV)
    # without a pin a production record is not usable at all, and its content is checked on every use
    assert vc.main(["check", str(path)]) == 1
    out = capsys.readouterr().out
    assert "needs its pinned digest" in out and "require_tracking_release is False" in out
    assert any("require_tracking_release" in x for x in vc.production_record_problems(forged))
    for change in (dict(accepted_shas={"digitization": ["b" * 40]}), dict(authorization_sha256="placeholder"),
                   dict(authorization={"purpose": "production"}), dict(launch_spec=None)):
        assert vc.production_record_problems(_forge(camp, rec, **change)[1]), change


def test_v23_h1_a_production_record_is_compared_with_its_tracked_spec(frozen):
    camp, rec = frozen
    assert vc.launch_spec_problems(rec) == []
    _, forged = _forge(camp, rec, frozen_tracking_sample={CAMP: [2]})
    assert any("frozen_tracking_sample" in x for x in vc.launch_spec_problems(forged))
    camp.spec_path.write_text(camp.spec_path.read_text() + "\n# edited after the freeze\n")
    assert any("changed since freezing" in x for x in vc.launch_spec_problems(rec))


def test_v23_h1_the_record_file_is_read_only_and_the_authorization_sha_is_passed_on(frozen, monkeypatch):
    camp, rec = frozen
    assert vc.record_pin_problems(rec, camp.record, rec["digest"]) == []
    assert any("pinned digest" in x for x in vc.record_pin_problems(rec, camp.record, None))
    os.chmod(camp.record, 0o660)
    assert any("read-only" in x for x in vc.record_pin_problems(rec, camp.record, rec["digest"]))
    os.chmod(camp.record, 0o440)
    monkeypatch.setenv(vc.AUTH_SHA_ENV, "0" * 64)
    with pytest.raises(SystemExit, match="authorization sha256"):
        vc.load_record(camp.record, rec["digest"])


def test_v23_h1_dispatch_passes_the_digest_and_the_authorization_sha_to_the_workers(frozen, monkeypatch, capsys):
    camp, rec = frozen
    monkeypatch.setattr(vc, "check", lambda *a, **k: [])
    monkeypatch.setattr(vc, "unit_dispatch_problems", lambda *a, **k: [])
    monkeypatch.setattr(vc, "budget", lambda *a, **k: (True, {}))
    units = camp.outside / "units.txt"
    units.write_text("0\n")
    args = ["dispatch", str(camp.record), "--campaign", CAMP, "--stage", "digitization", "--units", str(units),
            "--nodes", "1", "--time", "00:10:00", "--per-wave", "1"]
    assert vc.main(args) == 1 and "needs its pinned digest" in capsys.readouterr().out
    assert vc.main(args + ["--launch-digest", rec["digest"]]) == 0
    cmd = capsys.readouterr().out
    assert f"COLLIDERML_LAUNCH_DIGEST={rec['digest']}" in cmd
    assert f"COLLIDERML_AUTHORIZATION_SHA256={rec['authorization_sha256']}" in cmd
    assert f"v23_control.py check {camp.record} --launch-digest {rec['digest']}" in cmd
    out = cmd.split(" -o ")[1].split()[0]            # a Slurm log in the checkout makes it dirty: every job refuses it
    assert Path(out).parent == Path(rec["budget"]["ledger"]).parent / "slurm" and Path(out).parent.is_dir()


def test_v23_medium_first_block_stop(frozen, monkeypatch, capsys):
    """Units outside the frozen tracking sample are dispatched only after the sample's P5 result is bound."""
    camp, rec = frozen
    assert vc.first_block_problems(rec, CAMP, "digitization", [0]) == [], "the sample itself (run 0)"
    got = vc.first_block_problems(rec, CAMP, "digitization", [0, 1, 2])
    assert got and "outside the frozen tracking sample" in got[0] and "tracking_bound.json missing" in got[0]
    held = set()                                     # plan leaves the waiting units out
    assert vc.first_block_problems(rec, CAMP, "digitization", [0, 1, 2], held) and held == {1, 2}
    assert vc.first_block_problems(rec, CAMP, "package_parquet", [1])
    assert vc.first_block_problems(rec, CAMP, vc.VERIFY, [1]) == []
    monkeypatch.setattr(vc, "tracking_bound_problems", lambda *a, **k: [])
    assert vc.first_block_problems(rec, CAMP, "digitization", [0, 1, 2]) == [], "after the bound P5 PASS"
