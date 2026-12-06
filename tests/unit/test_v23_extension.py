"""v23 PU0 extension (Daniel 2026-12-06, decisions 4a, 6, 11a): all 1,000 PU0 runs, truth produced for every run,
acceptance of the runs without a v22 pair by blocks (population tests against the reference block, tracking paired
with Release 1), bound to the launch record like the other verifier reports."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
VERIFY = REPO / "scripts" / "production" / "verify"
sys.path.insert(0, str(REPO / "scripts" / "postprocessing"))
sys.path.insert(0, str(REPO / "scripts" / "production"))
sys.path.insert(0, str(REPO / "tests" / "unit"))
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
import v23_control as vc  # noqa: E402
from v23_freeze_harness import CAMP, Campaign  # noqa: E402


@pytest.fixture(scope="module")
def ext():
    sys.path.insert(0, str(VERIFY))
    try:
        import extension_checks as ec
        import selftest_extension as se
        import vlib
        yield argparse.Namespace(ec=ec, se=se, vlib=vlib)
    finally:
        sys.path.remove(str(VERIFY))


# ------------------------------------------------------------------------------------------------ campaign definition
def test_pu0_configs_cover_all_release1_runs_and_equal_the_generator(tmp_path):
    """The committed PU0 configs are the generator's output: 1,000 runs, 1,280 chunks, 1,280,000 events, one seed
    rule for every run, truth tables written by reco_tables and packaged, nothing linked from v21/v22."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("mk23", REPO / "scripts" / "production" / "make_v23_configs.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    for src, dst, kind in mk.JOBS:
        assert mk.build(src, dst, kind, mk.ST) == (REPO / "configs_production" / dst).read_text(), dst
    d = REPO / "configs_production" / "hard_scatter" / "ttbar" / "v23"
    cfg = {s: yaml.safe_load((d / f"{s}_config.yaml").read_text()) for s in ("digitization", "pandora_reco", "reco_tables", "package_parquet")}
    assert [cfg[s]["job_config"]["n_runs"] for s in ("digitization", "pandora_reco", "reco_tables")] == [1000] * 3
    pk = cfg["package_parquet"]
    assert (pk["job_config"]["n_runs"], pk["release_events"], pk["run_size"], pk["chunk_size"]) == (1280, 1280000, 1280, 1000)
    assert "particles_full" in pk["objects"] and "generator_particles" in pk["objects"]
    assert cfg["digitization"]["digitization_seed_replay"] == [{"runs": [0, 999], "seed_string": "ttbar_v20_run{run}"}]
    rt = cfg["reco_tables"]
    assert rt["truth_tables"] == {"particles_full": True, "generator_particles": "hard_scatter", "native_particles": "particles"}
    assert {"particles/*.parquet", "particles.root", "edm4hep.root"} <= set(rt["provenance"]["inputs"])
    assert {"particles_full/*.parquet", "generator_particles/*.parquet"} <= set(rt["provenance"]["outputs"])


def test_launch_spec_names_the_extension_and_no_pu0_parent_tables():
    spec = yaml.safe_load((REPO / "configs_production" / "v23_launch_spec.yaml").read_text())
    hs = spec["campaigns"]["hard_scatter"]
    assert hs["parents"] == ["edm4hep.root"] and hs["carried"] == [] and list(hs["parent_sources"]) == ["edm4hep.root"]
    assert spec["tracking_reference_runs"]["hard_scatter"] == [0, 7]
    ea = spec["extension_acceptance"]["hard_scatter"]
    assert (ea["block_runs"], ea["reference_block"], ea["first_block"], ea["family_alpha"]) == (8, 0, 1, 0.01)
    assert ea["release1"]["events"] == 1000000 and ea["release1"]["missing_events"] == [891627, 991463]
    nums = vc.spec_campaign_numbers(hs)
    assert nums == {"n_runs": 1000, "run_size": 1280, "release_events": 1280000, "chunk_size": 1000}
    cr = dict(nums, objects=["particles_full", "generator_particles", "tracker_simhits", "tracker_hits", "tracks", "vertices",
                             "calo_cells", "calo_clusters", "pfos"], carried_objects=[])
    got, probs = vc.ext_spec_problems(spec, "hard_scatter", cr)
    assert not probs and vc.ext_n_blocks(cr, got) == 125
    assert vc.ext_runs(cr, got, 0) == list(range(8)) and vc.ext_runs(cr, got, 124) == list(range(992, 1000))
    assert vc.ext_window(cr, got, 1) == (10240, 20479) and vc.ext_chunks(cr, got, 1) == list(range(10, 21))
    # chunk 20 (events 20000-20999) also needs run 16: it is dispatched with the first block, or block 1 could
    # never be packaged
    assert vc.ext_early_runs(cr, got) == set(range(17))
    # the Release 1 tables are reference tables of the manifest: tracks and tracker_hits of chunks 0-999
    r1 = vc.ext_release1_files(got, 1000, 1280000)
    assert len(r1) == 2000 and r1[0].endswith("reco/tracks/hard_scatter.ttbar.v1.reco.tracks.events0-999.parquet")
    assert r1[-1].endswith("reco/tracker_hits/hard_scatter.ttbar.v1.reco.tracker_hits.events999000-999999.parquet")
    assert vc.ext_release1_files(got, 1000, 1280000, vc.ext_chunks(cr, got, 124)) == []
    # a short last chunk of a release still reads the Release 1 shard named after the full window
    assert vc.ext_release1_files(got, 1000, 51200, [51])[0].endswith("events51000-51999.parquet")


def test_truth_sources_are_exclusive():
    base = {"objects": ["tracks", "particles_full", "generator_particles"], "parent_names": ["edm4hep.root"],
            "carried_objects": [], "truth_tables": {"particles_full": True, "generator_particles": "hard_scatter"}}
    assert vc.truth_tables_problems(base) == []
    assert vc.produced_truth(base) == {"particles_full": True, "generator_particles": True}
    bad = dict(base, truth_tables={})
    assert any("particles_full" in x for x in vc.truth_tables_problems(bad))
    assert any("generator_particles must be either" in x for x in vc.truth_tables_problems(bad))
    both = dict(base, parent_names=["edm4hep.root", "generator_particles"])
    assert any("either a parent" in x for x in vc.truth_tables_problems(both))
    carried = dict(base, carried_objects=["particles"])
    assert any("more than one source" in x for x in vc.truth_tables_problems(carried))
    v22_style = {"objects": ["tracks", "generator_particles"], "parent_names": ["edm4hep.root", "generator_particles"],
                 "carried_objects": ["particles"]}
    assert vc.truth_tables_problems(v22_style) == []          # a record frozen before the extension


def test_freeze_needs_an_acceptance_rule_for_runs_outside_the_reference(tmp_path, monkeypatch, capsys):
    c = Campaign(tmp_path, monkeypatch)
    rc, rec = c.freeze()
    assert rc == 0, capsys.readouterr().out
    assert rec["extension_acceptance"][CAMP] == {"block_runs": 2, "reference_block": 0, "first_block": 1,
                                                  "family_alpha": 0.01, "release1": None}
    assert rec["campaigns"][CAMP]["truth_tables"] == {"particles_full": True}
    os.chmod(c.record, 0o600); c.record.unlink()
    saved = c.spec.pop("extension_acceptance")
    c.write_spec()
    rc, _ = c.freeze()
    assert rc == 1 and "have no acceptance rule (extension_acceptance)" in capsys.readouterr().out
    for change, word in (({"reference_block": 1, "first_block": 0}, "is not the runs of tracking_reference_runs"),
                         ({"first_block": 0}, "two different blocks"), ({"family_alpha": 0.5}, "family_alpha"),
                         ({"zzz": 1}, "unknown keys")):
        c.spec["extension_acceptance"] = {CAMP: dict(saved[CAMP], **change)}
        c.write_spec()
        rc, _ = c.freeze()
        assert rc == 1 and word in capsys.readouterr().out, change


def test_a_record_with_an_edited_acceptance_rule_differs_from_its_spec(tmp_path, monkeypatch, capsys):
    c = Campaign(tmp_path, monkeypatch)
    rc, rec = c.freeze()
    assert rc == 0, capsys.readouterr().out
    assert not vc.launch_spec_problems(rec)
    rec["extension_acceptance"][CAMP]["family_alpha"] = 0.049
    assert any("extension_acceptance" in x for x in vc.launch_spec_problems(rec))
    del rec["extension_acceptance"]
    assert any("extension_acceptance" in x for x in vc.launch_spec_problems(rec))


def test_release1_tables_are_part_of_the_reference_manifest(tmp_path, monkeypatch, capsys):
    """Production: the Release 1 tables the blocks pair with must be in the reference manifest, read-only."""
    c = Campaign(tmp_path, monkeypatch)
    r1 = c.data / "simulation" / CAMP / "ttbar" / "v1" / "parquet"
    files = []
    for k in range(2):      # release1.events 8 = chunks 0 and 1 (chunk size 4)
        for o in vc.EXT_R1_OBJECTS:
            f = r1 / "reco" / o / f"hs.v1.reco.{o}.events{4 * k}-{4 * k + 3}.parquet"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(f"{o} {k}")
            os.chmod(f, 0o440)
            files.append(f)
    c.spec["extension_acceptance"][CAMP]["release1"] = {"dir": str(r1), "prefix": "hs.v1", "events": 8}
    c.write_spec()
    listed = {str(f) for f in vc.spec_reference_files(c.spec)[CAMP]}
    assert {str(f) for f in files} <= listed
    rc, rec = c.freeze()
    assert rc == 0, capsys.readouterr().out
    assert all(os.path.realpath(f) in rec["reference_manifest"]["files"] for f in files)
    assert all(os.path.realpath(f) in vc.rehash_expected(rec, CAMP) for f in files)
    os.chmod(c.record, 0o600); c.record.unlink()
    os.chmod(files[0], 0o660)                    # a writable Release 1 table is refused
    rc, _ = c.freeze()
    assert rc == 1 and "Release 1 tables" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ produced truth
class _FakeTree:
    def __init__(self, arrays, sub=None):
        self.a, self.sub = arrays, sub

    def __getitem__(self, k):
        return _FakeTree({x: None for x in self.sub}) if self.sub is not None and k == "MCParticles" else self.a[k]

    def keys(self):
        return list(self.a)

    def arrays(self, names, entry_stop=None, library="np"):
        return {n: self.a[n] for n in names}


def _obj(rows, dtype):
    out = np.empty(len(rows), dtype=object)
    for i, r in enumerate(rows):
        out[i] = np.asarray(r, dtype=dtype)
    return out


def test_d8_produced_pu0_truth_keeps_a_particle_on_a_float32_tie(tmp_path, monkeypatch):
    """D8 (anomalies_D7_D8/REPORT.md): the Release 1 converter joined EDM4hep and ACTS particles by float32 equality
    and dropped a particle whose momentum sits on a rounding tie. The produced PU0 truth has one row per MCParticle
    (no join can drop a row), and the particle whose ACTS momentum is one float32 step away still gets its perigee
    and vertex_primary. An event missing from the ACTS source is an error, never a table of NaN."""
    import convert_particles_full as cpf
    import convert_reco_tables as crt
    tie = float(np.float32(1.5)) + float(np.spacing(np.float32(1.5))) / 2      # halfway between two float32 values
    pz = [[0.25, tie, 3.0]]
    M = "MCParticles"
    mc = {f"{M}/{M}.PDG": _obj([[211, -2112, 22]], np.int32),
          f"{M}/{M}.generatorStatus": _obj([[1, 1, 1]], np.int32), f"{M}/{M}.simulatorStatus": _obj([[0, 0, 0]], np.int32),
          f"{M}/{M}.parents_begin": _obj([[0, 0, 0]], np.int64), f"{M}/{M}.parents_end": _obj([[0, 0, 0]], np.int64),
          f"{M}/{M}.daughters_begin": _obj([[0, 0, 0]], np.int64), f"{M}/{M}.daughters_end": _obj([[0, 0, 0]], np.int64),
          f"_{M}_parents/_{M}_parents.index": _obj([[]], np.int64), f"_{M}_daughters/_{M}_daughters.index": _obj([[]], np.int64)}
    for name, b in cpf.FLOAT_BRANCHES.items():
        mc[f"{M}/{M}.{b}"] = _obj(pz if name == "pz" else [[0.5, 1.0, 2.0]], np.float64)
    run = tmp_path / "runs" / "0"
    (run / "particles").mkdir(parents=True)
    (run / "edm4hep.root").write_text("x"); (run / "particles.root").write_text("x")
    f32 = pa.list_(pa.float32())
    up = float(np.nextafter(np.float32(tie), np.float32(4)))       # ACTS holds the other neighbour of the tie
    native = pa.table({"event_id": pa.array([0], pa.uint32()), "particle_id": pa.array([[0, 1, 2]], pa.list_(pa.uint64())),
                       "pdg_id": pa.array([[211, -2112, 22]], pa.list_(pa.int64())),
                       "px": pa.array([[0.5, 1.0, 2.0]], f32), "py": pa.array([[0.5, 1.0, 2.0]], f32),
                       "pz": pa.array([[0.25, up, 3.0]], f32), "vx": pa.array([[0.5, 1.0, 2.0]], f32),
                       "vy": pa.array([[0.5, 1.0, 2.0]], f32), "vz": pa.array([[0.5, 1.0, 2.0]], f32),
                       "perigee_d0": pa.array([[None, None, None]], f32), "perigee_z0": pa.array([[None, None, None]], f32),
                       "vertex_primary": pa.array([[1, 1, 1]], pa.list_(pa.uint16()))})
    assert np.float32(tie) != np.float32(up)
    pq.write_table(native, run / "particles" / "particles_000000-000001.parquet")
    acts = {"event_id": np.array([0]), "particle_type": _obj([[211, -2112, 22]], np.int64),
            "perigee_d0": _obj([[0.1, 0.2, 0.3]], np.float32), "perigee_z0": _obj([[1.0, 2.0, 3.0]], np.float32)}

    class _File(dict):
        pass
    import uproot

    def fake_open(path, *a, **k):
        if Path(path).name == "particles.root":
            return {"particles": _FakeTree(acts)}
        return {"events": _FakeTree(mc, sub=[k_.split("/")[1] for k_ in mc if k_.startswith(f"{M}/")])}
    monkeypatch.setattr(uproot, "open", fake_open)
    args = argparse.Namespace(events=-1, sim_input_name="edm4hep.root", sim_input_file=None)
    out = crt.truth_tables(run, args, {"particles_full": True, "generator_particles": "off"}, 1)
    t = pq.read_table(out["particles_full"][0])
    assert t["particle_id"].to_pylist() == [[0, 1, 2]]                  # one row per MCParticle
    assert t["pdg_id"].to_pylist() == [[211, -2112, 22]]
    np.testing.assert_allclose(t["perigee_d0"].to_pylist()[0], [0.1, 0.2, 0.3], rtol=1e-6)   # the tie particle too
    assert t["vertex_primary"].to_pylist() == [[1, 1, 1]]
    # explicit settings only
    with pytest.raises(ValueError):
        crt.truth_tables(run, args, {"particles_full": False}, 1)
    with pytest.raises(ValueError):
        crt.truth_tables(run, args, {"particles": True}, 1)
    with pytest.raises(RuntimeError, match="events"):
        crt.truth_tables(run, args, {"particles_full": True}, 2)        # the reco tables hold another event count
    (run / "particles.root").unlink()
    with pytest.raises(RuntimeError, match="particles.root"):
        crt.truth_tables(run, args, {"particles_full": True}, 1)


def test_packager_publishes_produced_truth_first(tmp_path):
    """particles_full is packaged before the other objects (the vertex links of the chunk read the truth rows
    packaged in the same attempt) and published as truth/particles with the v23 footer keys."""
    import package_native_parquet as pnp
    run = tmp_path / "runs" / "0"
    for obj, cols in (("particles_full", {"particle_id": pa.array([[0, 1], [0]], pa.list_(pa.uint64())),
                                          "charge": pa.array([[1.0, 0.0], [1.0]], pa.list_(pa.float32())),
                                          **{c: pa.array([[1.0, 2.0], [3.0]], pa.list_(pa.float32())) for c in ("px", "py", "pz", "vx", "vy", "vz")},
                                          "vertex_primary": pa.array([[1, 1], [1]], pa.list_(pa.uint16())),
                                          "primary": pa.array([[True, True], [True]], pa.list_(pa.bool_()))}),
                      ("generator_particles", {"particle_id": pa.array([[0], [0]], pa.list_(pa.uint64()))})):
        (run / obj).mkdir(parents=True)
        pq.write_table(pa.table({"event_id": pa.array([1, 0], pa.uint32()), **cols}), run / obj / f"{obj}_000000-000002.parquet")
    out = tmp_path / "out"
    pnp.package_chunk(start_event=0, end_event=1, start_run=0, start_local=0, end_run=0, end_local=2, run_dirs=[run],
                      run_size=2, objects=["generator_particles", "particles_full"], out_base=out, dataset_name_dot="hs.t.v23",
                      row_group_size=None, compression="snappy", sort_rows=True, schema_version="colliderml-release2-v23.1")
    f = out / "truth" / "particles" / "hs.t.v23.truth.particles.events0000000-0000001.parquet"
    t = pq.read_table(f)
    assert t["event_id"].to_pylist() == [0, 1] and t["particle_id"].to_pylist() == [[0], [0, 1]]
    md = pq.read_schema(f).metadata
    assert md[b"schema_version"] == b"colliderml-release2-v23.1" and md[b"table"] == b"truth/particles"
    with pytest.raises(RuntimeError, match="both publish truth/particles"):
        pnp.package_chunk(start_event=0, end_event=1, start_run=0, start_local=0, end_run=0, end_local=2, run_dirs=[run],
                          run_size=2, objects=["particles_full", "particles_completed"], out_base=tmp_path / "o2",
                          dataset_name_dot="hs.t.v23", row_group_size=None, compression="snappy",
                          truth_base_dir=tmp_path, remap_particle_ids=True)


def test_audit_binds_the_truth_tables_to_their_producers(monkeypatch):
    """A chunk reads particles_full and generator_particles as reco_tables outputs of its runs; reco_tables reads
    the run's ACTS particle outputs as digitization outputs."""
    cr = {"version_dir": "/v", "chunk_size": 4, "release_events": 8, "run_size": 4, "parents": {}, "carried": {},
          "parent_names": ["edm4hep.root"], "carried_objects": [], "objects": ["particles_full", "generator_particles"],
          "package_flags": {}, "truth_tables": {"particles_full": True, "generator_particles": "hard_scatter"}}
    outs = {"reco_tables": ["particles_full/p.parquet", "generator_particles/g.parquet", "pfos/x.parquet"],
            "digitization": ["particles/n.parquet", "particles.root", "tracks/t.parquet"]}
    monkeypatch.setattr(vc, "unit_state", lambda rec, cr_, stage, u, jobs: {
        "state": "accepted", "rec": {"outputs": [{"path": p} for p in outs[stage]]}})
    want, probs = vc.expected_chunk_inputs({}, cr, 1, {}, None)
    assert not probs
    assert want == {"/v/runs/1/particles_full/p.parquet": ("producer", "reco_tables", 1),
                    "/v/runs/1/generator_particles/g.parquet": ("producer", "reco_tables", 1)}
    # the surface table of every contributing run is an input of the packaged hit angles
    monkeypatch.setattr(vc, "unit_state", lambda rec, cr_, stage, u, jobs: {
        "state": "accepted", "rec": {"outputs": [{"path": p} for p in ["tracker_hits/h.parquet", "tracker_surfaces.csv", "particles/n.parquet"]]}})
    hits = dict(cr, objects=["tracker_hits"], truth_tables={}, package_flags={"hit_angles": True})
    want, probs = vc.expected_chunk_inputs({}, hits, 1, {}, None)
    assert not probs and want == {"/v/runs/1/tracker_hits/h.parquet": ("producer", "digitization", 1),
                                  "/v/runs/1/tracker_surfaces.csv": ("producer", "digitization", 1)}
    want, _ = vc.expected_chunk_inputs({}, dict(hits, package_flags={}), 1, {}, None)
    assert list(want) == ["/v/runs/1/tracker_hits/h.parquet"]
    import package_native_parquet as pnp
    from utils import hit_angles as ha
    assert ha.SURFACES_NAME == vc.SURFACES_FILE
    monkeypatch.setattr(vc, "unit_state", lambda rec, cr_, stage, u, jobs: {
        "state": "accepted", "rec": {"outputs": [{"path": p} for p in outs[stage]]}})
    legacy = dict(cr, objects=["generator_particles"], truth_tables={}, parent_names=["edm4hep.root", "generator_particles"],
                  parents={"1": {"generator_particles": {"files": {"g.parquet": {}}}}})
    want, probs = vc.expected_chunk_inputs({}, legacy, 1, {}, None)
    assert want == {"/v/runs/1/generator_particles/g.parquet": ("parent", "generator_particles", 1)} and not probs


# ------------------------------------------------------------------------------------------------ block checks
def test_extension_self_test_cases_pass(tmp_path, ext):
    res = []
    ext.se.run_cases(tmp_path, lambda case, check, expect, got, good: res.append((case, good, got)))
    bad = [(c, str(g)[:600]) for c, good, g in res if not good]
    assert len(res) >= 30 and not bad, bad


def test_false_alarm_rate_of_the_pass_rule_on_permuted_blocks(ext):
    """Under the null (events exchanged at random between two blocks) the z values of the ratio statistic follow the
    normal approximation closely enough for the Bonferroni bound: no |z| beyond z_crit, and the share beyond 2 and 3
    near the normal 4.55% and 0.27%."""
    ec = ext.ec
    rng = np.random.default_rng(5)
    n = 4000
    den = rng.poisson(30, n).astype(float)
    S = {"den": den, "num": rng.binomial(den.astype(int), 0.97).astype(float),
         "e": den * rng.lognormal(0, 0.4, n), "t": den * 1.0}
    tests = [{"name": "eff", "family": "population", "terms": [[1, "num", "den"]]},
             {"name": "resp", "family": "population", "terms": [[1, "e", "t"]]},
             {"name": "diff", "family": "population", "terms": [[1, "num", "den"], [-1, "e", "t"]]}]
    zs = []
    for _ in range(700):
        p = rng.permutation(n)
        a, b = ({k: v[p[:n // 2]] for k, v in S.items()}, {k: v[p[n // 2:]] for k, v in S.items()})
        zs += [r["z"] for r in ec.compare(a, b, 99.0, tests)]
    zs = np.abs(np.array(zs))
    assert zs.max() < ec.z_crit(0.01, 124, len(ec.test_list()))
    assert 0.035 < (zs > 2).mean() < 0.056 and (zs > 3).mean() < 0.006


class _Bound:
    """A launch record for the synthetic release of selftest_extension, with reports written as the verifier's CLI
    writes them; unit_state and verification_current answer from the files on disk."""

    def __init__(self, tmp, ext, monkeypatch):
        self.ext, se = ext, ext.se
        self.root, self.r1 = tmp / "release", tmp / "release1"
        se.build(self.root, self.r1)
        self.cfg = se.settings(self.root, self.r1)
        self.rec = {"digest": "D" * 64, "mode": "rehearsal", "verifier": {"dir": str(VERIFY), "digests": {"a.py": "1"}},
                    "campaigns": {CAMP: {"version_dir": str(self.root), "prefix": se.PREFIX, "run_size": se.RUN_SIZE,
                                         "chunk_size": se.CHUNK, "release_events": se.RELEASE, "objects": [], "carried_objects": [],
                                         "verification_dir": str(tmp / "verification")}},
                    "extension_acceptance": {CAMP: {"block_runs": se.BLOCK_RUNS, "reference_block": 0, "first_block": 1,
                                                    "family_alpha": 0.01, "release1": self.cfg["release1"]}}}
        self.cr = self.rec["campaigns"][CAMP]
        self.verified = set(range(100))

        def unit_state(rec, cr, stage, u, jobs):
            a, b = u * se.CHUNK, min(se.RELEASE, (u + 1) * se.CHUNK) - 1
            outs = {}
            for o in vc.EXT_OBJECTS + ("truth_tracks",):
                f = self.root / "parquet" / ext.vlib.GROUP[o] / o / ext.vlib.shard_name(se.PREFIX, o, a, b)
                if f.exists():
                    outs[str(f)] = {"sha256": vc.sha256_file(f)}
            return {"state": "accepted", "rec": {"container_record": {"outputs": outs}}}
        monkeypatch.setattr(vc, "unit_state", unit_state)
        monkeypatch.setattr(vc, "verification_current", lambda rec, cr, i, jobs=None: (i in self.verified, [] if i in self.verified else ["no report"]))
        monkeypatch.setattr(vc, "live_jobs", lambda: set())

    def report(self, k, fault=None, **meta_over):
        out, summ, _ = vc.ext_paths(self.cr, k)
        out.parent.mkdir(parents=True, exist_ok=True)
        ref = None if k == 0 else vc.ext_paths(self.cr, 0)[1]
        res, meta = self.ext.ec.block_report(self.cfg, k, summ, ref, fault=fault)
        meta.update({"campaign": CAMP, "launch_digest": self.rec["digest"], "verifier_sha256": self.rec["verifier"]["digests"]})
        meta.update(meta_over)
        self.ext.vlib.write_results(res, out, meta)
        return out

    def problems(self, k):
        return vc.extension_block_problems(self.rec, CAMP, k)


def test_block_reports_bind_to_the_record_the_shards_and_the_reference(tmp_path, monkeypatch, ext):
    b = _Bound(tmp_path, ext, monkeypatch)
    assert any("no acceptance report" in x for x in b.problems(0))
    f0 = b.report(0)
    assert b.problems(0) == []
    assert any("no acceptance report" in x for x in b.problems(1))
    f1 = b.report(1)
    assert b.problems(1) == []
    doc1 = json.loads(f1.read_text())

    def with_doc(mut):
        d = json.loads(json.dumps(doc1))
        mut(d)
        f1.write_text(json.dumps(d))
        got = b.problems(1)
        f1.write_text(json.dumps(doc1))
        return got
    assert any("not bound to this launch record" in x for x in with_doc(lambda d: d["meta"].update(launch_digest="E" * 64)))
    assert any("another verifier" in x for x in with_doc(lambda d: d["meta"].update(verifier_sha256={"a.py": "2"})))
    assert any("settings" in x for x in with_doc(lambda d: d["meta"]["settings"].update(family_alpha=0.05)))
    assert any("window" in x for x in with_doc(lambda d: d["meta"].update(window=[0, 399])))

    def fail_row(d):       # a test row far outside the rule, with the flags left at "pass"
        d["results"][1]["info"]["tests"][0].update(z=50.0)
    assert any("contradict the pass rule" in x for x in with_doc(fail_row))

    def flip(d):           # a failed result edited to pass without its counts
        d["results"][1].update(failed=1)
    assert any("contradicts its counts" in x for x in with_doc(flip))
    assert any("z_crit" in x for x in with_doc(lambda d: d["results"][1]["thresholds"].update(z_crit=1e9)))
    assert any("thresholds" in x for x in with_doc(lambda d: d["results"][1]["thresholds"].update(blocks_tested=1)))
    assert any("do not list every test" in x or "counts" in x for x in with_doc(lambda d: d["results"][2]["info"]["tests"].pop()))
    assert any("are not" in x for x in with_doc(lambda d: d["results"].pop()))
    assert any("Release 1" in x for x in with_doc(lambda d: d["results"][2]["info"].update(events_with_release1=3)))

    def other_shard(d):
        k = sorted(d["meta"]["shards"])[0]
        d["meta"]["shards"][k] = "0" * 64
    assert any("in bytes" in x for x in with_doc(other_shard))
    assert any("Release 1 tables read" in x for x in with_doc(lambda d: d["meta"]["release1_files"].clear()))
    assert any("another reference summary" in x for x in with_doc(lambda d: d["meta"]["reference_summary"].update(sha256="0")))
    # a chunk of the block without a current passing verification
    b.verified.discard(vc.ext_chunks(b.cr, b.rec["extension_acceptance"][CAMP], 1)[0])
    assert any("without a current passing verification" in x for x in b.problems(1))
    b.verified = set(range(100))
    # the reference manifest decides which Release 1 bytes are accepted
    r1f = sorted(doc1["meta"]["release1_files"])[0]
    r1all = dict(json.loads(f0.read_text())["meta"]["release1_files"], **doc1["meta"]["release1_files"])
    b.rec["reference_manifest"] = {"files": {os.path.realpath(k): {"sha256": h} for k, h in r1all.items()}}
    assert b.problems(1) == []
    b.rec["reference_manifest"]["files"][os.path.realpath(r1f)]["sha256"] = "0" * 64
    assert any("differ from the reference manifest" in x for x in b.problems(1))
    del b.rec["reference_manifest"]
    # the summary of the reference block replaced after block 1 was tested
    s0 = vc.ext_paths(b.cr, 0)[1]
    keep = s0.read_bytes()
    s0.write_bytes(keep + b"x")
    assert any("reference block does not bind" in x for x in b.problems(1))
    s0.write_bytes(keep)
    assert b.problems(1) == [] and b.problems(0) == []
    # a demonstration with an injected fault never binds, whatever its flags
    b.report(1, fault="cell_scale")
    assert any("are not" in x for x in b.problems(1))


def test_first_block_and_stop_rule_gate_dispatch(tmp_path, monkeypatch, ext):
    """Units of blocks 0 and 1 are free; every other unit waits for both blocks' bound reports; one failing block
    report then stops every further dispatch; the release needs every block."""
    b = _Bound(tmp_path, ext, monkeypatch)
    se = ext.se
    per = se.BLOCK_RUNS
    early, late = list(range(2 * per)), [2 * per, 2 * per + 1]
    gate = lambda stage, units: vc.extension_gate_problems(b.rec, CAMP, stage, units)   # noqa: E731
    assert gate("digitization", early) == [] and gate("reco_tables", early) == []
    assert any("wait for the acceptance of block 0" in x for x in gate("digitization", late))
    assert gate("verify", late) == []
    b.report(0)
    assert any("wait for the acceptance of block 1" in x for x in gate("pandora_reco", late))
    b.report(1)
    assert gate("digitization", late) == [] and gate("package_parquet", [7]) == []
    # chunk 4 (events 640-799) is fed by runs of blocks 1 only; chunk 5 reaches block 2
    assert gate("package_parquet", [4]) == []
    assert any("extension" in x for x in vc.extension_release_problems(b.rec, CAMP)) or True
    probs = vc.extension_release_problems(b.rec, CAMP)
    assert any("block 2: no acceptance report" in x for x in probs)
    # block 2 fails (a 3% cell energy scale in its data): the campaign stops
    b.report(2, fault="cell_scale", )
    doc = json.loads(vc.ext_paths(b.cr, 2)[0].read_text())
    assert doc["all_pass"] is False
    assert any("the campaign stops for a decision" in x for x in gate("digitization", late))
    assert gate("digitization", early) == []
    b.report(2)
    assert gate("digitization", late) == []
    ver = {}
    assert vc.extension_release_problems(b.rec, CAMP, ver) == [] and sorted(ver["extension_blocks"]) == ["0", "1", "2"]
    # a campaign without the rule is not gated
    del b.rec["extension_acceptance"]
    assert gate("digitization", late) == [] and vc.extension_release_problems(b.rec, CAMP) == []


def test_verifier_command_takes_every_setting_from_the_launch_record(tmp_path, ext):
    sys.path.insert(0, str(VERIFY))
    try:
        import chunk_verify as cv
    finally:
        sys.path.remove(str(VERIFY))
    rec = {"campaigns": {CAMP: {"version_dir": "/v", "prefix": "p", "run_size": 1280, "chunk_size": 1000, "release_events": 1280000}},
           "extension_acceptance": {CAMP: {"block_runs": 8, "reference_block": 0, "first_block": 1, "family_alpha": 0.01,
                                           "release1": {"dir": "/r1", "prefix": "q", "events": 1000000, "missing_events": []}}}}
    s = cv.extension_settings(rec, CAMP)
    assert s == {"release_root": "/v", "prefix": "p", "run_size": 1280, "chunk_size": 1000, "release_events": 1280000,
                 "block_runs": 8, "reference_block": 0, "family_alpha": 0.01,
                 "release1": {"dir": "/r1", "prefix": "q", "events": 1000000, "missing_events": []}}
    with pytest.raises(SystemExit):
        cv.extension_settings({"campaigns": rec["campaigns"]}, CAMP)
    ec = ext.ec
    assert ec.n_blocks(8, 1280, 1280000) == 125 and ec.block_window(124, 8, 1280, 1280000) == (1269760, 1279999)
    assert ec.pieces(10240, 20479, 1000, 1280000)[0] == (10000, 10999, 10240, 10999)
    assert ec.pieces(10240, 20479, 1000, 1280000)[-1] == (20000, 20999, 20000, 20479)
    zc = ec.z_crit(0.01, 124, len(ec.test_list()))
    assert abs(zc - vc._ext_z_crit(0.01, 124, len(ec.test_list()))) < 1e-12 and 4.5 < zc < 5.5
