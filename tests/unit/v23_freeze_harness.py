"""A complete, tiny production campaign under tmp_path for the r10 control tests: a stand-in repository (spec, stage
configs, verifier), a production root with published parents and reference tables, a staged version dir with its
parent links and marker, an authorization, and the two manifests. `Campaign.freeze()` runs the real
v23_control.freeze on it; git, the image store and the site config loader are replaced by fixed answers."""
import json
import os
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "cli"))
sys.path.insert(0, str(REPO / "scripts" / "production"))
import run_provenance as rp  # noqa: E402
import v23_control as vc  # noqa: E402
import v23_manifest as vm  # noqa: E402

SHA = "a" * 40
CAMP = "hard_scatter"
STAGES = ["digitization", "pandora_reco", "reco_tables", "package_parquet"]


def ro(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        os.chmod(path, 0o600)
    path.write_text(text)
    os.chmod(path, 0o440)
    return path


class Campaign:
    def __init__(self, tmp_path, monkeypatch, n_runs=3, run_size=4, release_events=12, reference_runs=(0, 1), sample=(0,)):
        self.tmp, self.mp = tmp_path, monkeypatch
        self.repo, self.data, self.outside = tmp_path / "repo", tmp_path / "data", tmp_path / "outside"
        self.n_runs, self.run_size, self.release = n_runs, run_size, release_events
        self.v1 = self.data / "simulation" / CAMP / "ttbar" / "v1"
        self.v22 = self.data / "simulation" / CAMP / "ttbar" / "v22"
        self.version = self.data / "staging" / "simulation" / CAMP / "ttbar" / "v23"
        for d in (self.repo / "scripts" / "cli", self.repo / "configs", self.outside):
            d.mkdir(parents=True)
        (self.repo / "scripts" / "cli" / "env_setup.yaml").write_text("site: test\n")
        vdir = self.repo / "verify"
        (vdir / "contracts").mkdir(parents=True)
        (vdir / "a.py").write_text("X = 1\n")
        (vdir / "contracts" / "particles_pu0.json").write_text('{"fields": []}')
        for r in range(n_runs):
            ro(self.v1 / "runs" / str(r) / "edm4hep.root", f"geant4 {r}")
            ro(self.v22 / "runs" / str(r) / "generator_particles" / "gp.parquet", f"gen {r}")
            (self.version / "runs" / str(r)).mkdir(parents=True)
            os.symlink(self.v1 / "runs" / str(r) / "edm4hep.root", self.version / "runs" / str(r) / "edm4hep.root")
            os.symlink(self.v22 / "runs" / str(r) / "generator_particles", self.version / "runs" / str(r) / "generator_particles")
        for r in sorted(set(range(reference_runs[0], reference_runs[1] + 1)) | set(sample)):
            for obj in vc.TB_OBJECTS:
                ro(self.v22 / "runs" / str(r) / obj / f"{obj}.parquet", f"ref {obj} {r}")
        (self.version / ".provenance_required").write_text("")
        base = {"campaign": CAMP, "dataset": "ttbar", "version": "v23",
                "output_base_dir": str(self.data / "staging" / "simulation")}
        for s in STAGES:
            cfg = dict(base, stage=s)
            if s == "digitization":
                cfg["job_config"] = {"n_runs": n_runs}
            if s == "reco_tables":
                cfg["truth_tables"] = {"particles_full": True}      # truth/particles produced (PU0 extension)
            if s == "package_parquet":
                # the tables the extension blocks read (generator_particles stays a parent link here)
                cfg.update(run_size=run_size, chunk_size=run_size, release_events=release_events,
                           objects=["particles_full", "generator_particles", "tracker_simhits", "tracker_hits", "tracks",
                                    "vertices", "calo_cells", "calo_clusters", "pfos"])
            (self.repo / "configs" / f"{s}.yaml").write_text(yaml.safe_dump(cfg))
        self.spec = {
            "decision": "test", "approved_ref": "origin/release/v23", "approved_remote": "https://example.invalid/r",
            "verifier_dir": "verify", "cap_node_hours": 10,
            "rates_node_hours_per_unit": {CAMP: {s: 0.01 for s in STAGES + ["verify"]}},
            "required_image_ids": {"img": "1" * 64}, "require_tracking_bound": True, "require_tracking_release": True,
            "tracking_p5_rule": {CAMP: "production"}, "tracking_reference": {CAMP: str(self.v22)},
            "tracking_reference_runs": {CAMP: list(reference_runs)}, "frozen_tracking_sample": {CAMP: list(sample)},
            "campaigns": {CAMP: {
                "configs": {s: f"configs/{s}.yaml" for s in STAGES},
                "parents": ["edm4hep.root", "generator_particles"],
                "parent_sources": {"edm4hep.root": str(self.v1 / "runs" / "{run}" / "edm4hep.root"),
                                   "generator_particles": str(self.v22 / "runs" / "{run}" / "generator_particles")},
                "carried": [], "verify": {"particles_contract": "particles_pu0"}}}}
        # decision 6: released runs outside tracking_reference_runs need an acceptance rule. The reference block is
        # the paired runs; the first block is the next one (or the one before, for a range at the end)
        n_rel = -(-release_events // run_size)
        b = reference_runs[1] - reference_runs[0] + 1
        if b < n_rel and reference_runs[0] % b == 0:
            k = reference_runs[0] // b
            self.spec["extension_acceptance"] = {CAMP: {"block_runs": b, "reference_block": k, "family_alpha": 0.01,
                                                         "first_block": k + 1 if (k + 1) * b < n_rel else k - 1}}
        self.spec_path = self.repo / "spec.yaml"
        self.decision = self.outside / "decision.md"
        self.decision.write_text("approved")
        self.auth_path = self.outside / "auth.json"
        self.record = self.data / "staging" / "simulation" / "launch.json"
        self.patch()
        self.write_spec()

    def patch(self):
        import cli_utils
        mp = self.mp
        mp.setattr(vc, "REPO", self.repo)
        mp.setattr(vc, "PRODUCTION_ROOTS", (str(self.data),))
        mp.setattr(rp, "PRODUCTION_ROOTS", (str(self.data),))
        mp.setattr(vc, "SMALL_PARENT_BYTES", 0)        # every parent counts as too large to hash inside freeze
        mp.setattr(vc, "_effective_config", lambda p: yaml.safe_load(Path(p).read_text()))
        mp.setattr(cli_utils, "resolve_stage_container", lambda eff, stage: ("img", None))
        mp.setattr(cli_utils, "get_version_directory",
                   lambda eff: Path(eff["output_base_dir"]) / eff["campaign"] / eff["dataset"] / eff["version"])
        mp.setattr(rp, "git_state", lambda repo: {"sha": SHA})
        mp.setattr(rp, "pushed_commit_error", lambda *a, **k: None)
        mp.setattr(rp, "image_id", lambda name: "1" * 64)
        mp.setattr(vc, "tracked_in_repo", lambda p: True)
        mp.setattr(vc, "seed_settings_problems", lambda *a, **k: [])
        mp.setattr(vc, "pandora_settings_problems", lambda *a, **k: [])
        mp.setattr(vc.seed_settings, "frozen_settings", lambda eff: {})
        mp.delenv("COLLIDERML_LAUNCH_DIGEST", raising=False)
        mp.delenv("COLLIDERML_AUTHORIZATION_SHA256", raising=False)

    def write_spec(self):
        self.spec_path.write_text(yaml.safe_dump(self.spec))

    def authorization(self, purpose="production", mode=0o440, **over):
        doc = {"approved_sha": SHA, "authorized_by": "lead", "date": "2026-12-06", "purpose": purpose,
               "launch_spec": {"path": "spec.yaml", "sha256": rp.sha256_file(self.spec_path)},
               "verifier_digests": vc._verifier_digests(str(self.repo / "verify")),
               "decision_records": {str(self.decision): rp.sha256_file(self.decision)}} | over
        ro(self.auth_path, json.dumps(doc))
        os.chmod(self.auth_path, mode)
        return rp.sha256_file(self.auth_path)

    def manifest(self, kind):
        spec = yaml.safe_load(self.spec_path.read_text())
        per = vc.spec_reference_files(spec) if kind == "reference" else vc.spec_input_files(spec)
        paths = [str(f) for fs in per.values() for f in fs]
        out = self.outside / f"{kind}_manifest.json"
        if out.exists():
            out.unlink()
        vm.hash_files(paths, str(self.outside / f"{kind}.journal"), workers=2, log=lambda *a: None)
        man, probs = vm.seal(kind, paths, str(self.outside / f"{kind}.journal"), str(out))
        assert not probs, probs
        return str(out)

    def freeze(self, out=None, auth_sha="auto", reference="auto", inputs="auto", purpose="production"):
        """The real freeze; returns (rc, record or None). Manifests and the authorization are built unless given."""
        if auth_sha == "auto":
            auth_sha = self.authorization(purpose)
        reference = self.manifest("reference") if reference == "auto" else reference
        inputs = self.manifest("inputs") if inputs == "auto" else inputs
        out = Path(out or self.record)
        rc = vc.freeze(str(self.spec_path), str(out), str(self.auth_path), auth_sha, reference, inputs)
        return rc, (json.loads(out.read_text()) if rc == 0 and out.exists() else None)
