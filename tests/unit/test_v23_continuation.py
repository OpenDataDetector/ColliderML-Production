"""A record that continues an earlier one: a check was corrected during the production (docs/V23_RUNBOOK.md). The data
made under the earlier record stay accepted, every check is made again, and nothing that makes data may differ."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v23_freeze_harness import CAMP, SHA, Campaign, rp, vc  # noqa: E402

NEW = "b" * 40


@pytest.fixture
def two(tmp_path, monkeypatch, capsys):
    """The harness campaign frozen at SHA; again() freezes it at NEW as a continuation."""
    camp = Campaign(tmp_path, monkeypatch)
    rc, old = camp.freeze()
    assert rc == 0, capsys.readouterr().out
    monkeypatch.setattr(rp, "git_state", lambda repo: {"sha": NEW})
    monkeypatch.setattr(vc, "code_change_problems", lambda a, b: [])

    def again(**change):
        c = {"record": str(camp.record), "digest": old["digest"], "approved_sha": SHA} | change
        sha = camp.authorization(approved_sha=NEW, continues=c)
        out = camp.record.with_name("second.json")
        rc, rec = camp.freeze(out, auth_sha=sha)
        return rc, rec, capsys.readouterr().out
    return camp, old, again


def test_a_continuation_names_the_earlier_record_and_passes_the_production_rules(two):
    camp, old, again = two
    rc, rec, out = again()
    assert rc == 0, out
    c = {"record": str(camp.record), "digest": old["digest"], "approved_sha": SHA}
    assert rec["continues"] == [c] and rec["authorization"]["continues"] == c
    assert vc.production_record_problems(rec) == []
    # what the earlier record used counts against the same cap; only this record's entries are its own
    Path(old["budget"]["ledger"]).write_text(json.dumps({"kind": "reservation", "reservation": "r", "nodes": 2, "time_limit_h": 3}) + "\n")
    assert vc._ledger_entries(rec) == [] and vc.budget(rec, verbose=False)[1]["consumed"] == 6
    for bad in (dict(continues=[dict(c, digest="0" * 64)]), dict(continues=[]), dict(continues=[c, {"digest": "x"}])):
        assert any("continues" in x for x in vc.production_record_problems(rec | bad)), bad
    assert any("continues" in x for x in vc.production_record_problems(old | {"continues": [c]})), "no authorization for it"


@pytest.mark.parametrize("change, why", [(dict(digest="0" * 64), "is not the pinned"), (dict(approved_sha="c" * 40), "commit is"),
                                         (dict(record="/nowhere.json"), "nowhere"), (dict(extra=1), "must be")])
def test_the_earlier_record_must_be_the_authorized_one(two, change, why):
    rc, _, out = two[2](**change)
    assert rc == 1 and why in out


def test_a_writable_earlier_record_is_refused(two):
    os.chmod(two[0].record, 0o660)
    rc, _, out = two[2]()
    assert rc == 1 and "read-only" in out


def test_other_data_settings_images_or_site_settings_are_refused(two, monkeypatch):
    camp, old, again = two
    f = camp.repo / "configs" / "pandora_reco.yaml"
    text = f.read_text()
    f.write_text(text + "extra: 1\n")
    rc, _, out = again()
    assert rc == 1 and "stages differs" in out
    f.write_text(text)
    e = camp.repo / "scripts" / "cli" / "env_setup.yaml"
    e.write_text("site: other\n")
    rc, _, out = again()
    assert rc == 1 and "env_setup.yaml differs" in out
    e.write_text("site: test\n")
    rec = json.loads(json.dumps(old))
    rec["digest"], rec["images"]["img"]["id"] = "9" * 64, "2" * 64
    assert vc.continuation_problems(rec, old) == ["continues: the images differ from the earlier record"]
    monkeypatch.setattr(vc, "code_change_problems", lambda a, b: ["continues: x.py changed"])
    rc, _, out = again()
    assert rc == 1 and "x.py changed" in out


def test_only_checks_control_code_and_documents_may_change(tmp_path, monkeypatch):
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                                    check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q")

    def commit(*files):
        for f in files:
            p = tmp_path / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(p.read_text() + "x" if p.exists() else "x" * 200)
        git("add", "-A"); git("commit", "-qm", "c")
        return git("rev-parse", "HEAD")
    monkeypatch.setattr(vc, "REPO", tmp_path)
    a = commit("scripts/simulation/digi.py", "scripts/production/run_v23.py")
    b = commit("scripts/production/run_v23.py", "scripts/production/verify/checks.py", "docs/a.md", "tests/unit/t.py")
    assert vc.code_change_problems(a, b) == []
    assert "not an ancestor" in vc.code_change_problems(b, a)[0]
    c = commit("scripts/production/run_v23.py.sh", "configs_production/x.yaml")
    assert len(vc.code_change_problems(a, c)) == 2
    git("mv", "scripts/simulation/digi.py", "docs/digi.py"); git("commit", "-qm", "m")
    assert vc.code_change_problems(c, git("rev-parse", "HEAD")) == [
        f"continues: scripts/simulation/digi.py changed since {c[:10]}; only checks, control code and documents may"]
    assert vc.code_change_problems("0" * 40, c)


def test_attempts_count_only_with_the_commit_and_the_digest_of_one_earlier_record(two):
    camp, old, again = two
    rec = again()[1]
    cr = rec["campaigns"][CAMP]
    rd = camp.version / "runs" / "0"

    def attempt(sha, digest):
        st = cr["stages"]["pandora_reco"]
        (rd / "provenance").mkdir(exist_ok=True)
        (rd / "provenance" / "pandora_reco_attempt1.json").write_text(json.dumps(
            {"status": "complete", "return_code": 0, "git": {"sha": sha}, "launch_digest": digest, "image_id": "1" * 64,
             "effective_config_sha256": st["effective_config_sha256"], "outputs": [], "inputs": [], "problems": []}))
        return vc.unit_state(rec, cr, "pandora_reco", 0, set())
    st = attempt(SHA, old["digest"])
    assert st["state"] == "accepted", st
    assert attempt(NEW, rec["digest"])["state"] == "accepted"
    for sha, digest in ((SHA, rec["digest"]), (NEW, old["digest"]), (SHA, None), ("c" * 40, old["digest"])):
        assert attempt(sha, digest)["state"] == "mismatch", (sha, digest)
    # the earlier record itself does not admit the new one's data
    attempt(NEW, rec["digest"])
    assert vc.unit_state(old, old["campaigns"][CAMP], "pandora_reco", 0, set())["state"] == "mismatch"


def test_a_second_checkout_changes_only_its_own_path(two, monkeypatch):
    """The effective config of a stage names files of the checkout: the earlier data keep the earlier sha256."""
    import shutil
    camp, old, again = two
    monkeypatch.setattr(vc, "_effective_config", lambda p: vc.yaml.safe_load(Path(p).read_text()) | {
        "card": f"{vc.REPO}/card.dat", "env_setup": {}})
    camp.record.unlink()
    monkeypatch.setattr(rp, "git_state", lambda repo: {"sha": SHA})
    rc, old = camp.freeze()
    assert rc == 0
    second = camp.repo.with_name("repo_b")
    shutil.copytree(camp.repo, second)
    camp.repo, camp.spec_path = second, second / "spec.yaml"
    monkeypatch.setattr(vc, "REPO", second)
    monkeypatch.setattr(rp, "git_state", lambda repo: {"sha": NEW})
    rc, rec, out = again(digest=old["digest"])
    assert rc == 0, out
    a, b = (r["campaigns"][CAMP]["stages"]["reco_tables"] for r in (rec, old))
    assert a["effective_config_sha256"] != b["effective_config_sha256"]
    assert a[vc.EARLIER_CONFIG] == {old["digest"]: b["effective_config_sha256"]}
    rd = camp.version / "runs" / "0" / "provenance"
    rd.mkdir(exist_ok=True)
    for sha, digest, cfg, state in ((SHA, old["digest"], b, "accepted"), (NEW, rec["digest"], a, "accepted"),
                                    (SHA, old["digest"], a, "mismatch"), (NEW, rec["digest"], b, "mismatch")):
        (rd / "reco_tables_attempt1.json").write_text(json.dumps(
            {"status": "complete", "return_code": 0, "git": {"sha": sha}, "launch_digest": digest, "image_id": "1" * 64,
             "effective_config_sha256": cfg["effective_config_sha256"], "outputs": [], "inputs": [], "problems": []}))
        assert vc.unit_state(rec, rec["campaigns"][CAMP], "reco_tables", 0, set())["state"] == state


def test_the_finalizer_admits_the_same_pairs(two):
    import argparse
    import finalize_version as fv
    camp, old, again = two
    rec = again()[1]
    a = argparse.Namespace(launch_record=str(camp.record.with_name("second.json")), launch_digest=rec["digest"], approved_sha=NEW)
    assert fv.admitted_shas(a) == [NEW]
    assert fv.continued(a)(SHA, old["digest"]) and not fv.continued(a)(SHA, rec["digest"])
    assert not fv.continued(argparse.Namespace(launch_record=None))(SHA, old["digest"])


def test_a_second_continuation_keeps_the_first(two, monkeypatch):
    camp, old, again = two
    rec = again()[1]
    monkeypatch.setattr(rp, "git_state", lambda repo: {"sha": "c" * 40})
    c = {"record": str(camp.record.with_name("second.json")), "digest": rec["digest"], "approved_sha": NEW}
    sha = camp.authorization(approved_sha="c" * 40, continues=c)
    rc, third = camp.freeze(camp.record.with_name("third.json"), auth_sha=sha)
    assert rc == 0 and [x["digest"] for x in third["continues"]] == [rec["digest"], old["digest"]]
    assert vc.production_record_problems(third) == [] and vc.continued_attempt(third, SHA, old["digest"])


def test_checks_of_the_earlier_record_do_not_count(two):
    """The P5 report, like the chunk and block reports, must carry the digest of the record in use."""
    camp, old, again = two
    rec = again()[1]
    tb = camp.version / "verification" / "tracking_bound.json"
    tb.parent.mkdir(exist_ok=True)
    tb.write_text(json.dumps({"all_pass": True, "results": [], "meta": {"launch_digest": old["digest"]}}))
    assert "not bound to this launch record" in vc.tracking_bound_problems(rec, CAMP, tb)
