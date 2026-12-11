#!/usr/bin/env python3
"""Set up what run_v23.py needs: docs/V23_RUNBOOK.md.

  prepare_v23.py --pilot DIR --campaign hard_scatter     small copy of the production in DIR: PU0 16 runs (2 blocks,
                                                         21 chunks), PU200 2 runs (1 chunk); configs, links, spec
  prepare_v23.py --production                            links of both campaigns in the staging tree
  prepare_v23.py --authorization OUT.json --by NAME --decision FILE [--decision FILE ...]
                                                         the authorization file for this commit, to be read and signed
                                                         off by NAME (freeze needs its sha256); with --continues
                                                         LAUNCH.json --continues-digest D it also admits the data made
                                                         under that record
Every form first writes scripts/cli/env_setup.yaml of this checkout from the template if it is missing. Nothing that
exists is overwritten."""
import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_v23_configs as mk  # noqa: E402
import v23_control as vc  # noqa: E402

SIM = "/global/cfs/cdirs/m4958/data/ColliderML/simulation"
SPEC = vc.REPO / "configs_production/v23_launch_spec.yaml"
PILOT = {"hard_scatter": {"runs": 16, "chunks": 21, "events": 20480, "sample": list(range(8))},
         "full_pileup": {"runs": 2, "chunks": 1, "events": 100, "sample": [0, 1]}}


def env_setup():
    out = vc.REPO / "scripts/cli/env_setup.yaml"
    if not out.exists():
        t = (out.parent / "env_setup.yaml.two-container-template").read_text()
        for k, v in {"<DEPLOY_CHECKOUT>": vc.REPO, "<SOFTWARE_BASE>": vc.REPO.parent, "<SCRATCH>": f"{os.environ['PSCRATCH']}/ColliderML",
                     "<IMAGE_STORE>": Path(mk.SIM_TARBALL).parent}.items():
            t = t.replace(k, str(v))
        out.write_text(t)


def link(campaign: str, base: Path, runs: int):
    d = base / campaign / "ttbar"
    for r in range(runs):
        (d / "v23/runs" / str(r)).mkdir(parents=True, exist_ok=True)
    for name, parent in [("edm4hep.root", "v1")] + ([("generator_particles", "v22")] if campaign == "full_pileup" else []):
        subprocess.run([sys.executable, str(vc.REPO / "scripts/cli/link_version_objects.py"), "--dataset-dir", str(d),
                        "--parent-dataset-dir", f"{SIM}/{campaign}/ttbar", "--parent", parent, "--version", "v23", "--runs", "0",
                        str(runs - 1), "--run-files", name, "--terminal", "--apply"], check=True, stdout=subprocess.DEVNULL)
    (d / "v23/.provenance_required").touch()


def pilot(out: Path, campaign: str, ref: str):
    if (out / "launch_spec.yaml").exists():
        sys.exit(f"{out} already holds a pilot")
    p, base = PILOT[campaign], out / "data"
    s = yaml.safe_load(SPEC.read_text())
    for src, dst, kind in mk.JOBS:
        if not dst.startswith(campaign + "/"):
            continue
        c = yaml.safe_load(mk.build(src, dst, kind, str(base)))
        c["job_config"]["n_runs"] = p["chunks"] if kind == "package" else p["runs"]
        if kind == "package":
            c["release_events"] = p["events"]
        c["provenance"]["approved_ref"] = ref
        if "truth_completion" in c:
            c["truth_completion"]["base_dir"] = str(out / "truth_base")
        f = out / "configs" / dst
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(yaml.safe_dump(c, sort_keys=False, width=200))
        s["campaigns"][campaign]["configs"][c["stage"]] = str(f)
    for v in s.values():        # this campaign only
        if isinstance(v, dict):
            for other in set(PILOT) - {campaign}:
                v.pop(other, None)
    cs = s["campaigns"][campaign]
    cs["require_protected_parents"] = False
    if "truth_base" in cs:
        tb = out / "truth_base"
        tb.mkdir()
        shard = f"full_pileup.ttbar.v1.truth.particles.events0-{p['events'] - 1}.parquet"
        (tb / shard).symlink_to(Path(cs["truth_base"]["dir"]) / shard)
        cs["truth_base"]["dir"] = str(tb)
    if not s["extension_acceptance"]:
        s.pop("extension_acceptance")
    head = subprocess.run(["git", "-C", str(vc.REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    s.update(decision=f"v23 pilot of {campaign} on {head[:7]}, {datetime.date.today()}; not production", approved_sha=head,
             approved_ref=ref, cap_node_hours=60, frozen_tracking_sample={campaign: p["sample"]},
             tracking_reference_runs={campaign: [p["sample"][0], p["sample"][-1]]})
    link(campaign, base, p["runs"])
    (out / "launch_spec.yaml").write_text(yaml.safe_dump(s, sort_keys=False, width=200))
    print(out / "launch_spec.yaml")


def authorization(out: Path, by: str, decisions: list, record: Path | None = None, digest: str | None = None):
    earlier = {"continues": {"record": str(record.resolve()), "digest": digest,
                             "approved_sha": vc.load_record(record, digest)["approved_sha"]}} if record else {}
    head = subprocess.run(["git", "-C", str(vc.REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    with open(out, "x") as f:
        f.write(json.dumps({
            "approved_sha": head, "authorized_by": by, "date": str(datetime.date.today()), "purpose": "production",
            "launch_spec": {"path": str(SPEC.relative_to(vc.REPO)), "sha256": vc.sha256_file(SPEC)},
            "verifier_digests": vc._verifier_digests(str(vc.repo_path("scripts/production/verify"))),
            "decision_records": {os.path.realpath(d): vc.sha256_file(d) for d in decisions}} | earlier, indent=1) + "\n")
    out.chmod(0o440)
    print(f"{out}\nsha256 {vc.sha256_file(out)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", type=Path); g.add_argument("--production", action="store_true"); g.add_argument("--authorization", type=Path)
    ap.add_argument("--campaign", choices=sorted(PILOT), default="hard_scatter")
    ap.add_argument("--ref", default="origin/release/v23", help="pilot: the pushed branch that holds this commit")
    ap.add_argument("--by"); ap.add_argument("--decision", action="append", default=[])
    ap.add_argument("--continues", type=Path); ap.add_argument("--continues-digest")
    a = ap.parse_args()
    env_setup()
    if a.pilot:
        pilot(a.pilot.resolve(), a.campaign, a.ref)
    elif a.production:
        for c, n in (("hard_scatter", 1000), ("full_pileup", 1563)):
            link(c, Path(mk.ST), n)
    else:
        if not a.by or not a.decision:
            ap.error("--authorization needs --by and --decision")
        if bool(a.continues) != bool(a.continues_digest):
            ap.error("--continues and --continues-digest go together")
        authorization(a.authorization.resolve(), a.by, a.decision, a.continues, a.continues_digest)


if __name__ == "__main__":
    main()
