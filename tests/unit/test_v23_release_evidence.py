"""r9 H11 and the release-side MEDIUM findings: a report's pass flags are checked against its counts and its bin
evidence; the bytes validated are the bytes hashed into the manifest; publication re-validates the evidence; the
sample binder checks the population the full-release binder checks; reference and candidate completeness is per run
and object; inventory runs the live identity check and binds every approved decision record; H8 on the controller
side (the contract a chunk report used)."""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_v23_control import COUNTS, _rec_file, _release_fixture, _report, mini  # noqa: E402,F401  (fixtures of the r8 tests)
from v23_freeze_harness import rp, vc  # noqa: E402


def test_v23_h11_pass_flags_must_agree_with_counts_and_bins(mini, tmp_path):  # noqa: F811
    rec, v, ref, report = _release_fixture(mini, tmp_path)
    tr = tmp_path / "tracking_release.json"
    assert vc.tracking_release_problems(rec, "full_pileup", report(tr)) == []
    # the review's trigger: pass true, failed 1
    doc = json.loads(tr.read_text())
    doc["results"][0]["failed"] = 1
    tr.write_text(json.dumps(doc))
    assert any("contradicts its counts" in x for x in vc.tracking_release_problems(rec, "full_pileup", tr))
    # an out-of-exception P6 failure listed in the report
    got = vc.tracking_release_problems(rec, "full_pileup", report(tr, info__gate_details_other=["P6 pT[2,5) |eta|[0,1): fake change +0.01"]))
    assert any("outside the signed exceptions" in x for x in got)
    d2 = "P6 pT[0.7,0.8) |eta|[1.0,2.0): fake change +0.02"
    ok = report(tr, info__gate_details_other=[d2], info__d2_exceptions_used=[d2],
                thresholds__d2_fake_bins=["pT[0.7,0.8) |eta|[1.0,2.0)"])
    assert vc.tracking_release_problems(rec, "full_pileup", ok) == [], "a signed D2 bin stays an exception"
    # a positive count without any bin result (the r8 positive fixture), a bin that breaks the rule
    assert any("bin result" in x for x in vc.tracking_release_problems(rec, "full_pileup", report(tr, info__gate_info={})))
    losing = {"p5_conclusive": [{"bin": "b0", "lower": -0.05, "upper": -0.01}] * 3}
    assert any("significant loss" in x for x in vc.tracking_release_problems(rec, "full_pileup", report(tr, info__gate_info=losing)))
    assert vc.result_invariant_problems({"all_pass": True, "results": [{"check": "x", "pass": True}]}), "no counts"
    assert vc.result_invariant_problems({"all_pass": True, "results": [dict(COUNTS, check="x") | {"pass": False, "failed": 1}]})
    assert vc.result_invariant_problems({"all_pass": True, "results": [dict(COUNTS, check="x", **{"pass": True})]}) == []
    assert vc.result_invariant_problems({"all_pass": True, "results": []})


def test_v23_h11_the_bytes_validated_are_the_bytes_hashed(mini, tmp_path, monkeypatch):  # noqa: F811
    rec, v, ref, report = _release_fixture(mini, tmp_path)
    tr = report(tmp_path / "tracking_release.json")
    good_sha = rp.sha256_file(tr)
    real = vc.json_once
    reads = []

    def swap_after_read(path):
        out = real(path)
        reads.append(str(path))
        if Path(path) == tr:        # replaced by a FAIL right after it was read for validation
            tr.write_text(json.dumps({"all_pass": False, "results": []}))
        return out
    monkeypatch.setattr(vc, "json_once", swap_after_read)
    got = {}
    assert vc.tracking_release_problems(rec, "full_pileup", tr, None, got) == []
    assert reads.count(str(tr)) == 1 and got["sha256"] == good_sha != rp.sha256_file(tr)


def test_v23_h11_publication_rechecks_the_evidence(mini, tmp_path):  # noqa: F811
    rec, v, ref, report = _release_fixture(mini, tmp_path)
    cr = rec["campaigns"]["full_pileup"]
    vd = v / "verification"
    vd.mkdir()
    rec["require_tracking_bound"] = False
    for i in (0, 1):
        (vd / f"chunk{i}.json").write_text(json.dumps({"chunk": i}))
    (vd / "release_reductions.json").write_text("{}")
    report(vd / "tracking_release.json")
    names = {"0": "chunk0.json", "1": "chunk1.json", "release_reductions": "release_reductions.json",
             "tracking_release": "tracking_release.json"}
    dec = tmp_path / "decision.md"
    dec.write_text("approved")
    man = {"verification_sha256": {k: rp.sha256_file(vd / f) for k, f in names.items()},
           "decisions_sha256": {str(dec): rp.sha256_file(dec)}}
    rec["approved_decision_records"] = dict(man["decisions_sha256"])
    assert vc.verification_receipt_problems(rec, "full_pileup", man) == []
    dec.write_text("edited after the inventory")
    assert any("decision record" in x and "changed" in x for x in vc.verification_receipt_problems(rec, "full_pileup", man))
    dec.write_text("approved")
    # the review's trigger: a genuine inventory, then the report is replaced by a FAIL
    report(vd / "tracking_release.json", doc__all_pass=False)
    assert any("tracking_release.json changed since the inventory" in x
               for x in vc.verification_receipt_problems(rec, "full_pileup", man))
    report(vd / "tracking_release.json")
    less = {"verification_sha256": {k: h for k, h in man["verification_sha256"].items() if k != "tracking_release"}}
    assert any("lacks the verification evidence tracking_release" in x
               for x in vc.verification_receipt_problems(rec, "full_pileup", less))
    assert vc.verification_receipt_problems(rec, "full_pileup", {}), "a manifest without evidence hashes"
    # the binders are evaluated again: a run whose digitization is no longer accepted (a later failed attempt)
    _rec_file(v / "runs" / "1" / "provenance", "digitization", 2, status="failed", return_code=1)
    assert any("P5 full release" in x for x in vc.verification_receipt_problems(rec, "full_pileup", man))


def test_v23_medium_sample_binder_checks_the_population(mini, tmp_path, monkeypatch):  # noqa: F811
    rec, cr, v = mini
    monkeypatch.setattr(vc, "tracking_population_problems", lambda *a, **k: [])
    rec.update({"digest": "L" * 64, "mode": "rehearsal", "verifier": {"digests": {"a.py": "1" * 64}},
                "frozen_tracking_sample": {"full_pileup": [0, 1]}, "tracking_p5_rule": {"full_pileup": "no_significant_loss"}})
    tb = tmp_path / "tracking_bound.json"

    def write(**over):
        res = {"check": "production_tracking_bound", "pass": True, **COUNTS,
               "thresholds": {"rule": "no_significant_loss", "runs": [0, 1]},
               "info": {"n_conclusive_p5_bins": 1, "paired_events": 6,
                        "gate_info": {"p5_conclusive": [{"bin": "b", "lower": -0.01, "upper": 0.02}]}}}
        for k, val in over.items():
            sect, key = k.split("__")
            res[sect][key] = val
        tb.write_text(json.dumps({"all_pass": True, "results": [res],
                                  "meta": {"campaign": "full_pileup", "runs": [0, 1], "launch_digest": "L" * 64,
                                           "launch_record": "/x/launch.json",
                                           "verifier_sha256": {"a.py": "1" * 64}}}))
        return vc.tracking_bound_problems(rec, "full_pileup", tb)
    assert write() == []
    assert any("thresholds.runs" in x for x in write(thresholds__runs=[0])), "metadata and result population disagree"
    assert any("paired events" in x for x in write(info__paired_events=4)), "the release has 6 events in runs 0-1 of 4"
    assert any("bin result" in x for x in write(info__gate_info={}))
    # no fall-back to the command line run size for a record frozen since r8
    monkeypatch.undo()
    monkeypatch.setattr(vc, "unit_state", lambda *a, **k: {"state": "missing"})
    rec["tracking_reference"] = {"full_pileup": {"version_dir": str(tmp_path), "inputs_sha256": {}}}
    meta = {"ref_version_dir": str(tmp_path), "cand_version_dir": str(v), "cmd": {"run_size": 4}, "inputs_sha256": {}}
    got = vc.tracking_population_problems(rec, "full_pileup", meta, resolved={"release_events": 6})
    assert any("does not state the run size" in x for x in got)


def test_v23_medium_reference_and_candidate_completeness_per_run_and_object(mini, tmp_path):  # noqa: F811
    rec, v, ref, report = _release_fixture(mini, tmp_path)
    spec = {"tracking_reference": {"full_pileup": str(ref)}}
    assert vc.freeze_tracking_reference(spec, "full_pileup", [0, 1])[1] == []
    # two tracks shards and no tracker_hits shard in run 1: the total still balances
    (ref / "runs" / "1" / "tracker_hits" / "tracker_hits.parquet").rename(ref / "runs" / "1" / "tracks" / "second.parquet")
    probs = vc.freeze_tracking_reference(spec, "full_pileup", [0, 1])[1]
    assert probs and "tracker_hits" in probs[0]
    (ref / "runs" / "1" / "tracks" / "second.parquet").rename(ref / "runs" / "1" / "tracker_hits" / "tracker_hits.parquet")
    (ref / "runs" / "0" / "tracks" / "extra_shard.parquet").write_text("a valid additional shard")
    assert vc.freeze_tracking_reference(spec, "full_pileup", [0, 1])[1] == [], "an additional shard is not refused"
    (ref / "runs" / "0" / "tracks" / "extra_shard.parquet").unlink()
    # the candidate: an accepted attempt that lists no tracks table
    prov = v / "runs" / "1" / "provenance" / "digitization_attempt1.json"
    att = json.loads(prov.read_text())
    att["outputs"] = [e for e in att["outputs"] if not e["path"].startswith("tracks/")]
    prov.write_text(json.dumps(att))
    tr = report(tmp_path / "tr.json")
    assert any("lists no table for ['tracks']" in x for x in vc.tracking_release_problems(rec, "full_pileup", tr))


def test_v23_medium_inventory_runs_check_and_binds_every_decision_record(mini, tmp_path, monkeypatch, capsys):  # noqa: F811
    rec, cr, v = mini
    a, b = tmp_path / "plan.md", tmp_path / "decision.md"
    a.write_text("plan"); b.write_text("decision")
    rec["approved_decision_records"] = {str(a): rp.sha256_file(a), str(b): rp.sha256_file(b)}
    assert any("not given" in x for x in vc.decision_problems(rec, [str(a)])[1]), "one of two approved records"
    assert vc.decision_problems(rec, [str(a), str(b)])[1] == []
    called = []
    monkeypatch.setattr(vc, "check", lambda r, images=True: called.append(images) or ["code: HEAD is not the approved SHA"])
    monkeypatch.setattr(vc, "release_problems", lambda *a_, **k: ([], {}))
    out = tmp_path / "manifest.json"
    assert vc.release_inventory(rec, "full_pileup", str(out), None, [str(a), str(b)], 2) == 1 and not out.exists()
    assert called == [False] and "live identity" in capsys.readouterr().out


def test_v23_h8_chunk_report_must_have_used_the_campaign_contract(mini, tmp_path):  # noqa: F811
    rec, cr, v = mini
    rec["digest"] = "L" * 64
    rec["verifier"] = {"dir": str(tmp_path / "verify"), "digests": {"contracts/particles_pu200.json": "c" * 64, "checks.py": "d" * 64}}
    cr.update(prefix="full_pileup.ttbar.v23", carried_objects=["particles"], verify={"particles_contract": "particles_pu200"})
    carried = tmp_path / "carried.events3-5.parquet"
    carried.write_text("truth")
    cr["carried"] = {"particles": {str(carried): vc.stat_of(carried)}}
    shard = "/x/full_pileup.ttbar.v23.reco.tracks.events3-5.parquet"
    shards = {shard: "h" * 64, os.path.realpath(carried): "t" * 64}
    probs = lambda doc: vc.verification_report_problems(rec, cr, 1, doc, {shard: "h" * 64})
    assert probs(_report(rec, cr, 1, shards)) == []
    other = _report(rec, cr, 1, shards)
    other["meta"]["cmd"]["particles_contract"] = "/elsewhere/particles_wrong"
    assert any("is not the campaign's 'particles_pu200'" in x for x in probs(other))
    assert any("not the frozen verifier's" in x for x in probs(_report(rec, cr, 1, shards, contracts_read={"particles_wrong.json": "0" * 64})))
    assert any("contracts_read" in x for x in probs(_report(rec, cr, 1, shards, contracts_read=None)))
    assert any("was not checked against particles_pu200.json" in x
               for x in probs(_report(rec, cr, 1, shards, contracts_read={"checks.py": "d" * 64})))
    contradict = _report(rec, cr, 1, shards)
    contradict["results"][0]["failed"] = 2
    assert any("contradicts its counts" in x for x in probs(contradict)), "H11 for chunk reports"
