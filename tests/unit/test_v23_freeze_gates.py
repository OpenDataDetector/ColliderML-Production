"""r10 fixes of the 2026-11-30 review (r9), freeze side: H2 (authorization read once, one sha256, read-only), H3
(production decided from every destination), H5 (literal policy flags), H6 (intended, protected, complete parents),
H7 (staging marker), LOW (absolute --out). Each test fails on the code before the fix."""
import json
import os
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v23_freeze_harness import CAMP, Campaign, ro, rp, vc  # noqa: E402


@pytest.fixture
def camp(tmp_path, monkeypatch):
    return Campaign(tmp_path, monkeypatch)


def test_v23_production_freeze_passes_and_binds_everything(camp, capsys):
    rc, rec = camp.freeze()
    assert rc == 0, capsys.readouterr().out
    assert rec["mode"] == "production" and vc.production_record_problems(rec) == []
    assert oct(os.stat(camp.record).st_mode & 0o777) == "0o440"
    assert rec["authorization_sha256"] == rp.sha256_file(camp.auth_path)
    assert rec["launch_spec"]["sha256"] == rp.sha256_file(camp.spec_path)
    assert f"digest {rec['digest']}" in capsys.readouterr().out


def test_v23_h2_authorization_is_read_once_checked_against_one_sha_and_read_only(camp, capsys, monkeypatch):
    sha = camp.authorization()
    assert camp.freeze(auth_sha=None)[0] == 1
    assert "--authorization-sha256" in capsys.readouterr().out
    assert camp.freeze(auth_sha="0" * 64)[0] == 1, "another file than the one the lead approved"
    assert "not --authorization-sha256" in capsys.readouterr().out
    os.chmod(camp.auth_path, 0o640)
    assert camp.freeze(auth_sha=sha)[0] == 1 and "read-only, 0440 or stricter" in capsys.readouterr().out
    os.chmod(camp.auth_path, 0o400)
    link = camp.outside / "auth_link.json"
    os.symlink(camp.auth_path, link)
    assert vc.read_authorization(str(link), sha)[2], "a link to the authorization is refused"
    # exactly one read of the authorization, and the spec is parsed from the bytes that were hashed
    opened = []
    real_open = os.open
    monkeypatch.setattr(vc.os, "open", lambda p, *a, **k: (opened.append(str(p)), real_open(p, *a, **k))[1])
    real_once = vc.read_once
    seen = {}

    def once(path):
        b, h = real_once(path)
        if str(path) == str(camp.spec_path):
            seen["n"] = seen.get("n", 0) + 1
            Path(path).write_text(b.decode() + "\nrequire_tracking_release: false\n")   # replaced right after the read
        return b, h
    monkeypatch.setattr(vc, "read_once", once)
    rc, rec = camp.freeze(auth_sha=sha)
    assert rc == 0, capsys.readouterr().out
    assert opened.count(str(camp.auth_path)) == 1 and seen["n"] == 1
    assert rec["require_tracking_release"] is True and rec["launch_spec"]["sha256"] == \
        json.loads(camp.auth_path.read_text())["launch_spec"]["sha256"], "the record describes the bytes that were hashed"


def test_v23_h5_policy_flags_must_be_literal_booleans(camp, capsys):
    for key, val in (("require_tracking_bound", None), ("require_tracking_release", "false"), ("require_tracking_bound", 0)):
        spec = dict(camp.spec, **{key: val})
        assert vc.flag_problems(spec), (key, val)
        assert any(key in x for x in vc.rehearsal_relaxations(spec)) or key == "require_tracking_release"
    spec = json.loads(json.dumps(camp.spec))
    spec["campaigns"][CAMP]["require_protected_parents"] = 0
    assert vc.flag_problems(spec) and any("require_protected_parents" in x for x in vc.rehearsal_relaxations(spec))
    assert vc.rehearsal_relaxations(dict(camp.spec, require_tracking_release="false")), '"false" is not true'
    camp.spec["require_tracking_bound"] = None
    camp.write_spec()
    assert camp.freeze()[0] == 1 and not camp.record.exists()
    assert "must be a literal true or false" in capsys.readouterr().out
    camp.spec["require_tracking_bound"] = True
    camp.spec["campaigns"][CAMP]["require_protected_parents"] = 0
    camp.write_spec()
    assert camp.freeze()[0] == 1 and not camp.record.exists()


def test_v23_h3_every_destination_decides_production(camp, tmp_path, capsys, monkeypatch):
    # a rehearsal tree whose runs/ child, or whose verification dir, or whose record path, lies in production
    assert not vc.is_production_record({"campaigns": {"c": {"version_dir": str(tmp_path / "reh")}}})
    reh = tmp_path / "reh" / "v23"
    reh.mkdir(parents=True)
    os.symlink(camp.version / "runs", reh / "runs")
    assert vc.is_production_record({"campaigns": {"c": {"version_dir": str(reh)}}}), "runs/ points into production"
    one = tmp_path / "reh2" / "v23"                  # one numbered run dir linked into production
    (one / "runs").mkdir(parents=True)
    os.symlink(camp.version / "runs", one / "runs" / "17")
    assert vc.is_production_record({"campaigns": {"c": {"version_dir": str(one)}}})
    obj = tmp_path / "reh3" / "v23"                  # one object dir linked into production
    (obj / "parquet" / "reco").mkdir(parents=True)
    os.symlink(camp.version / "runs", obj / "parquet" / "reco" / "tracks")
    assert vc.is_production_record({"campaigns": {"c": {"version_dir": str(obj)}}})
    assert vc.is_production_record({"campaigns": {"c": {"version_dir": str(tmp_path / "x"),
                                                        "verification_dir": str(camp.data / "verification")}}})
    assert vc.is_production_record({"campaigns": {}, "budget": {"ledger": str(camp.data / "l.jsonl")}})
    # release steps classify the paths they write to
    reh_rec = {"mode": "rehearsal", "campaigns": {"c": {"version_dir": str(tmp_path / "x" / "a" / "b" / "v23")}}}
    assert vc.publication_root_problems(reh_rec, str(camp.data / "simulation"))
    assert vc.publication_root_problems(reh_rec, str(tmp_path / "published")) == []
    monkeypatch.setattr(vc, "check", lambda *a, **k: [])
    assert any("production root" in x for x in vc.release_preflight(reh_rec, "c", str(camp.data / "simulation"), 0))
    # freeze: an unresolved version dir refuses (fail closed), and a rehearsal spec cannot write its record into production
    monkeypatch.setattr(vc, "_spec_version_dirs", lambda spec: {CAMP: "unresolved: ValueError('x')"})
    assert camp.freeze()[0] == 1 and "cannot be resolved" in capsys.readouterr().out
    monkeypatch.undo()
    camp.patch()
    for s in ("digitization", "pandora_reco", "reco_tables", "package_parquet"):
        p = camp.repo / "configs" / f"{s}.yaml"
        cfg = yaml.safe_load(p.read_text())
        cfg["output_base_dir"] = str(tmp_path / "rehearsal")
        p.write_text(yaml.safe_dump(cfg))
    camp.write_spec()
    rc = vc.freeze(str(camp.spec_path), str(camp.data / "staging" / "simulation" / "launch.json"), None)
    assert rc == 1 and not camp.record.exists()
    assert "production staging roots" in capsys.readouterr().out, "--out under a production root needs an authorization"


def test_v23_low_relative_out_gives_an_absolute_ledger(camp, monkeypatch, capsys):
    monkeypatch.chdir(camp.record.parent)
    rc, rec = camp.freeze(out="launch_rel.json")
    assert rc == 0, capsys.readouterr().out
    assert os.path.isabs(rec["budget"]["ledger"]) and rec["budget"]["ledger"].startswith(str(camp.record.parent))


def test_v23_h6_parent_links_must_reach_the_intended_protected_complete_parents(camp, capsys):
    run1 = camp.version / "runs" / "1"
    # run 1 linked to the parent of run 0
    (run1 / "edm4hep.root").unlink()
    os.symlink(camp.v1 / "runs" / "0" / "edm4hep.root", run1 / "edm4hep.root")
    assert camp.freeze()[0] == 1
    assert "the intended parent is" in capsys.readouterr().out
    (run1 / "edm4hep.root").unlink()
    os.symlink(camp.v1 / "runs" / "1" / "edm4hep.root", run1 / "edm4hep.root")
    # group-writable (0464 has no owner write bit)
    os.chmod(camp.v1 / "runs" / "1" / "edm4hep.root", 0o464)
    assert camp.freeze()[0] == 1
    assert "write bit" in capsys.readouterr().out
    os.chmod(camp.v1 / "runs" / "1" / "edm4hep.root", 0o444)
    # an empty generator_particles directory
    gp = camp.v22 / "runs" / "2" / "generator_particles" / "gp.parquet"
    gp.unlink()
    assert camp.freeze()[0] == 1
    assert "holds no files" in capsys.readouterr().out
    ro(gp, "gen 2")
    # a production spec without the intended parents
    del camp.spec["campaigns"][CAMP]["parent_sources"]["generator_particles"]
    camp.write_spec()
    assert camp.freeze(inputs=None)[0] == 1
    assert "parent_sources[generator_particles] missing" in capsys.readouterr().out


def test_v23_h6_a_production_freeze_carries_nothing(camp, capsys):
    camp.spec["campaigns"][CAMP]["carried"] = ["particles"]
    camp.write_spec()
    assert camp.freeze()[0] == 1
    assert "a production freeze carries no objects" in capsys.readouterr().out


def test_v23_h6_worker_rechecks_protection_and_the_recorded_digest(camp, capsys):
    rc, rec = camp.freeze()
    assert rc == 0, capsys.readouterr().out
    cr = rec["campaigns"][CAMP]
    assert cr["parents"]["1"]["edm4hep.root"]["files"]["."]["sha256"] == rp.sha256_file(camp.v1 / "runs/1/edm4hep.root")
    assert vc._parent_current(cr, 1, "edm4hep.root") == []
    os.chmod(camp.v1 / "runs" / "1" / "edm4hep.root", 0o464)
    assert any("write bit" in x for x in vc._parent_current(cr, 1, "edm4hep.root")), "protection is rechecked before use"
    os.chmod(camp.v1 / "runs" / "1" / "edm4hep.root", 0o444)
    del cr["parents"]["1"]["edm4hep.root"]["files"]["."]["sha256"]
    assert any("no sha256" in x for x in vc._parent_current(cr, 1, "edm4hep.root"))
    ro(camp.v22 / "runs" / "1" / "generator_particles" / "extra.parquet", "added later")
    assert any("inventory" in x for x in vc._parent_current(cr, 1, "generator_particles"))


def test_v23_h7_freeze_and_dispatch_need_the_staging_marker_and_no_finalization_locks(camp, capsys):
    (camp.version / ".provenance_required").unlink()
    assert camp.freeze()[0] == 1
    assert ".provenance_required missing" in capsys.readouterr().out
    (camp.version / ".provenance_required").write_text("")
    for stale in (".freeze", ".git_commit_success"):
        (camp.version / stale).write_text("stale")
        assert camp.freeze()[0] == 1 and "frozen or finalized" in capsys.readouterr().out
        (camp.version / stale).unlink()
    rc, rec = camp.freeze()
    assert rc == 0, capsys.readouterr().out
    assert vc.staging_marker_problems(CAMP, rec["campaigns"][CAMP]) == []
    (camp.version / ".provenance_required").unlink()
    assert vc.staging_marker_problems(CAMP, rec["campaigns"][CAMP]), "first dispatch repeats the marker check"


def test_v23_h7_finalizer_needs_the_launch_record_under_a_production_root(camp):
    import subprocess
    (camp.version / ".provenance_required").unlink()        # the marker was never staged
    cfg = camp.repo / "configs" / "package_parquet.yaml"
    script = str(Path(__file__).resolve().parents[2] / "scripts" / "production" / "finalize_version.py")
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import run_provenance as rp; rp.PRODUCTION_ROOTS = (sys.argv[2],); "
            "import importlib.util as u; s = u.spec_from_file_location('fv', sys.argv[4]); m = u.module_from_spec(s); "
            "s.loader.exec_module(m); sys.argv = ['fv', sys.argv[3], '--approved-sha', 'a' * 40, '--dry-run']; sys.exit(m.main())")
    out = subprocess.run([sys.executable, "-c", code, str(Path(script).parents[1] / "cli"), str(camp.data), str(cfg), script],
                         capture_output=True, text=True)
    assert out.returncode == 1 and "--launch-record is" in out.stdout, out.stdout + out.stderr
    assert not (camp.version / ".freeze").exists()
