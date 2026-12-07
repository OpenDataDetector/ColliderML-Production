"""Daniel 2026-12-06 decisions 2 and 8 (r9 H10): the v22 reference tables and the Release 1 Geant4 inputs are hashed
into manifests (resumable, parallel), bound into the launch record at freeze, required read-only, checked on every
use and re-hashed before a release; the permission listing never changes a mode."""
import json
import os
import stat
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v23_freeze_harness import CAMP, Campaign, REPO, ro, rp, vc, vm  # noqa: E402


@pytest.fixture
def camp(tmp_path, monkeypatch):
    return Campaign(tmp_path, monkeypatch)


def test_v23_manifest_hashing_is_resumable_sharded_and_sealed_once(tmp_path):
    files = []
    for k in range(7):
        f = tmp_path / "data" / f"f{k}.bin"
        f.parent.mkdir(exist_ok=True)
        f.write_bytes(bytes([k]) * (1000 + k))
        files.append(str(f))
    j = str(tmp_path / "j" / "journal")
    quiet = lambda *a: None
    first = vm.hash_files(files[:4], j, workers=3, log=quiet)
    assert (first["hashed"], first["reused"], first["errors"]) == (4, 0, [])
    assert vm.seal("inputs", files, j, str(tmp_path / "m.json"))[1], "three files are not hashed yet: no manifest"
    assert not (tmp_path / "m.json").exists()
    second = vm.hash_files(files, j, workers=3, log=quiet)
    assert (second["hashed"], second["reused"]) == (3, 4), "the journal is reused: only the missing files are read"
    Path(files[0]).write_bytes(b"changed")                      # another size and mtime: its journal line is stale
    assert vm.seal("inputs", files, j, str(tmp_path / "m.json"))[1]
    third = vm.hash_files(files, j, workers=3, log=quiet)
    assert (third["hashed"], third["reused"]) == (1, 6)
    man, probs = vm.seal("inputs", files, j, str(tmp_path / "m.json"))
    assert probs == [] and man["n_files"] == 7
    assert man["files"][os.path.realpath(files[3])]["sha256"] == rp.sha256_file(files[3])
    assert stat.S_IMODE(os.stat(tmp_path / "m.json").st_mode) == 0o440
    with pytest.raises(FileExistsError):
        vm.seal("inputs", files, j, str(tmp_path / "m.json"))
    loaded, sha, probs = vm.load_manifest(tmp_path / "m.json", "inputs")
    assert probs == [] and sha == rp.sha256_file(tmp_path / "m.json")
    assert vm.load_manifest(tmp_path / "m.json", "reference")[2], "another kind"
    edited = dict(loaded, n_files=6)
    (tmp_path / "e.json").write_text(json.dumps(edited))
    assert any("digest" in x for x in vm.load_manifest(tmp_path / "e.json", "inputs")[2])
    # shards: each task takes its share and writes its own journal; seal reads all of them
    j2 = str(tmp_path / "j2" / "journal")
    parts = [vm.hash_files(files, j2, workers=2, shard=(i, 3), log=quiet) for i in range(3)]
    assert sum(p["hashed"] for p in parts) == 7 and sorted(os.listdir(tmp_path / "j2")) == [
        "journal.0of3", "journal.1of3", "journal.2of3"]
    assert vm.seal("inputs", files, j2, str(tmp_path / "m2.json"))[1] == []
    assert vm.parse_shard("2/4") == (2, 4) and vm.parse_shard(None) == (0, 1)


def test_v23_file_lists_come_from_the_spec_not_from_a_run_range(camp):
    ref = vc.spec_reference_files(camp.spec)[CAMP]
    assert len(ref) == 2 * len(vc.TB_OBJECTS), "runs 0-1 (tracking_reference_runs) x four tables"
    assert [f.parts[-2] for f in vc.spec_input_files(camp.spec)[CAMP]] == ["0", "1", "2"], "one Geant4 file per run"
    camp.spec["tracking_reference_runs"] = {CAMP: [0, 0]}
    assert len(vc.spec_reference_files(camp.spec)[CAMP]) == len(vc.TB_OBJECTS)
    # the committed production spec states the runs that have a reference, and the intended parents
    import yaml
    spec = yaml.safe_load((REPO / "configs_production/v23_launch_spec.yaml").read_text())
    assert spec["tracking_reference_runs"] == {"full_pileup": [0, 1562], "hard_scatter": [0, 7]}
    assert all("{run}" in cs["parent_sources"]["edm4hep.root"] for cs in spec["campaigns"].values())


def test_v23_d8_h10_production_freeze_needs_both_manifests_read_only_and_current(camp, capsys):
    assert camp.freeze(reference=None)[0] == 1
    assert "needs --reference-manifest" in capsys.readouterr().out
    assert camp.freeze(inputs=None)[0] == 1
    assert "needs --input-manifest" in capsys.readouterr().out
    reference, inputs = camp.manifest("reference"), camp.manifest("inputs")
    table = camp.v22 / "runs" / "1" / "tracks" / "tracks.parquet"       # out of the frozen sample (run 0)
    os.chmod(table, 0o664)
    assert camp.freeze(reference=reference, inputs=inputs)[0] == 1
    assert "have a write bit (not read-only)" in capsys.readouterr().out
    os.chmod(table, 0o444)
    ro(table, "replaced after it was hashed")
    assert camp.freeze(reference=reference, inputs=inputs)[0] == 1
    assert "changed since the manifest" in capsys.readouterr().out
    reference = camp.manifest("reference")
    g4 = camp.v1 / "runs" / "2" / "edm4hep.root"
    ro(g4, "another Geant4 file")
    assert camp.freeze(reference=reference, inputs=inputs)[0] == 1
    assert "edm4hep.root: 1 file(s) missing or changed since the manifest" in capsys.readouterr().out
    rc, rec = camp.freeze(reference=reference)
    assert rc == 0, capsys.readouterr().out
    files = rec["reference_manifest"]["files"]
    assert len(files) == 8 and files[os.path.realpath(table)]["sha256"] == rp.sha256_file(table)
    assert rec["reference_manifest"]["sha256"] == rp.sha256_file(reference)
    parents = rec["campaigns"][CAMP]["parents"]
    assert all(parents[str(r)]["edm4hep.root"]["files"]["."]["sha256"] ==
               rp.sha256_file(camp.v1 / "runs" / str(r) / "edm4hep.root") for r in range(3))


def test_v23_h10_binder_refuses_a_reference_table_that_differs_from_the_manifest(camp, capsys, monkeypatch):
    rc, rec = camp.freeze()
    assert rc == 0, capsys.readouterr().out
    monkeypatch.setattr(vc, "unit_state", lambda *a, **k: {"state": "missing"})     # the candidate side is not under test
    ref_files = vc.tracking_reference_files(str(camp.v22), [0, 1])
    meta = {"ref_version_dir": str(camp.v22), "cand_version_dir": str(camp.version), "cmd": {},
            "inputs_sha256": {str(f): rp.sha256_file(f) for f in ref_files}}
    th = {"run_size": 4, "release_events": 12}
    ref_probs = lambda: [x for x in vc.tracking_population_problems(rec, CAMP, meta, resolved=th, runs=[0, 1])
                         if "reference" in x]
    assert ref_probs() == []
    out_of_sample = camp.v22 / "runs" / "1" / "tracks" / "tracks.parquet"
    meta["inputs_sha256"][str(out_of_sample)] = "0" * 64        # a report made from other bytes at the same path
    assert any("reference manifest" in x for x in ref_probs())
    meta["inputs_sha256"][str(out_of_sample)] = rp.sha256_file(out_of_sample)
    ro(out_of_sample, "replaced after the passing report")
    assert any("changed since the manifest" in x for x in ref_probs()), "a stale PASS does not survive a replaced table"


def test_v23_release_rehash_receipt(camp, capsys):
    rc, rec = camp.freeze()
    assert rc == 0, capsys.readouterr().out
    want = vc.rehash_expected(rec, CAMP)
    assert len(want) == 3 + 8, "three Geant4 inputs and eight reference tables"
    receipt = Path(rec["campaigns"][CAMP]["verification_dir"]) / vc.REHASH_NAME
    assert vc.rehash_problems(rec, CAMP, receipt) == [f"{vc.REHASH_NAME} missing (v23_control.py rehash)"]
    assert vc.rehash(rec, CAMP, workers=2) == 0
    got = {}
    assert vc.rehash_problems(rec, CAMP, receipt, got) == [] and got["sha256"] == rp.sha256_file(receipt)
    other = json.loads(json.dumps(rec)); other["digest"] = "0" * 64
    assert vc.rehash_problems(other, CAMP, receipt), "a receipt of another launch record"
    f = camp.v1 / "runs" / "0" / "edm4hep.root"          # same size and mtime, other bytes: a second re-hash reads them
    st, data = os.stat(f), f.read_bytes()
    os.chmod(f, 0o644); f.write_bytes(bytes([data[0] ^ 1]) + data[1:]); os.chmod(f, stat.S_IMODE(st.st_mode))
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert vc.rehash(rec, CAMP, workers=2) == 1
    assert any("differ from the launch record" in x for x in vc.rehash_problems(rec, CAMP, receipt))
    assert list(receipt.parent.glob(f"{vc.REHASH_NAME}.superseded.*")), "the earlier receipt was moved aside"


def test_v23_permission_listing_lists_and_never_changes_a_mode(camp, tmp_path, capsys):
    a, b = camp.v22 / "runs/0/tracks/tracks.parquet", camp.v22 / "runs/1/tracker_hits/tracker_hits.parquet"
    os.chmod(a, 0o664)
    os.chmod(b, 0o675)
    camp.write_spec()
    before = {str(f): os.stat(f).st_mode for f in camp.v22.rglob("*.parquet")}
    out = tmp_path / "perm"
    assert vm.main(["list-permission-changes", "--kind", "reference", "--spec", str(camp.spec_path), "--out-dir", str(out)]) == 0
    assert "NOTHING was changed" in capsys.readouterr().out
    assert before == {str(f): os.stat(f).st_mode for f in camp.v22.rglob("*.parquet")}, "no mode was changed"
    rows = (out / "reference_permission_changes.tsv").read_text().splitlines()
    assert len(rows) == 3 and f"{os.path.realpath(a)}\t0664\t0444" in rows[1] and "\t0675\t0455" in rows[2]
    apply_sh, undo_sh = (out / "reference_apply_readonly.sh").read_text(), (out / "reference_undo_readonly.sh").read_text()
    assert f"chmod 0444 {os.path.realpath(a)}" in apply_sh and f"chmod 0664 {os.path.realpath(a)}" in undo_sh
    assert f"chmod 0675 {os.path.realpath(b)}" in undo_sh
    # the hash and seal commands take their file list from the same spec
    j = str(tmp_path / "ref.journal")
    assert vm.main(["hash", "--kind", "reference", "--spec", str(camp.spec_path), "--journal", j, "--workers", "2"]) == 0
    assert vm.main(["seal", "--kind", "reference", "--spec", str(camp.spec_path), "--journal", j,
                    "--out", str(tmp_path / "ref_manifest.json")]) == 0
    assert vm.main(["list-permission-changes", "--kind", "inputs", "--spec", str(camp.spec_path), "--out-dir", str(out)]) == 0
    assert (out / "inputs_permission_changes.tsv").read_text().count("\n") == 1, "the inputs are already read-only"
