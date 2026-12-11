#!/usr/bin/env python3
"""ttbar v23 production controller (PRODUCTION_PLAN.md section 8b: E2, E3, E5, E7).

Every production action reads one FROZEN launch record (``freeze``). Units, chunk contributors and the inputs
each unit consumes are enumerated here from the record's numbers (run size, run count, release size, chunk
size), independently of the stage code, and compared with what the attempt records and chunk manifests say.

  freeze       SPEC.yaml --out LAUNCH.json [--authorization AUTH.json --authorization-sha256 H]
               [--reference-manifest M --input-manifest M]
               write the launch record (exclusive create; never overwritten); AUTH.json (outside the repo) names
               the authorized commit and the approved decision records. Prints the record digest D.
  Every command below takes --launch-digest D (or COLLIDERML_LAUNCH_DIGEST), required for a production record.
  check        LAUNCH.json                     record digest and live identity (git, env_setup, configs, images, verifier)
  expect       LAUNCH.json [--campaign C]      expected units per stage and the contributors of every chunk
  status       LAUNCH.json --campaign C --stage S [--units ...]
  plan         LAUNCH.json --campaign C --stage S --out FILE [--first I --last J]
               units to run: missing, failed or interrupted, with every upstream input accepted and in place
  audit        LAUNCH.json --campaign C --stage S
               every accepted unit consumed exactly the accepted upstream outputs and frozen parents
               (sha256 from the records and manifests; Geant4 files by frozen stat)
  reconcile    LAUNCH.json --campaign C [--apply] [--purge-failed]
               stale unit locks (owner job ended), interrupted attempts, temporary shards
  budget       LAUNCH.json [--add-node-hours X]   consumed (sacct of the ledger jobs) + forecast <= cap
  unit-check   LAUNCH.json --config CFG --units a,b   (worker side, run_runs_interactive.sh: this node's identity
               and the per-unit dispatch rule before any write)
  verify-chunk LAUNCH.json --campaign C --chunk K     (one chunk with the frozen verifier and arguments)
  release      {preflight,inventory,publish,verify-bytes,rollback} LAUNCH.json --campaign C ...
  rehash       LAUNCH.json --campaign C [--workers N]   re-hash the inputs and reference tables before a release

Exit status: 0 when the requested condition holds, 1 when it does not (the reasons are printed), 2 on usage
errors. Nothing writes into a version directory except reconcile --apply and the release steps.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import json
import math
import os
import re
import socket
import stat
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "cli"))
import attempt_isolation  # noqa: E402
import run_provenance as rp  # noqa: E402
sys.path.insert(0, str(REPO / "scripts" / "production"))
import v23_manifest as vm  # noqa: E402


def _load_seed_settings():
    # by path: scripts/simulation/utils and scripts/postprocessing/utils are both packages called "utils"
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "v23_seed_settings", REPO / "scripts" / "simulation" / "utils" / "seed_settings.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


seed_settings = _load_seed_settings()

SCHEMA = "colliderml.v23.launch/1"
STAGES = ["digitization", "pandora_reco", "reco_tables", "package_parquet"]
RUN_STAGES = STAGES[:3]
GROUP = {"particles": "truth", "tracker_simhits": "truth", "generator_particles": "truth",
         "tracker_hits": "reco", "tracks": "reco", "truth_tracks": "reco", "calo_cells": "reco",
         "calo_clusters": "reco", "pfos": "reco", "vertices": "reco"}
RECO_TABLE_OBJECTS = {"calo_cells", "calo_clusters", "pfos"}
SIM_INPUT = "edm4hep.root"      # Geant4 file: stat-only identity (frozen in the record)
# v23 PU0 (decisions 4a, 11a): reco_tables writes the truth tables of every run (config key truth_tables)
TRUTH_FULL = "particles_full"
TRUTH_GEN = "generator_particles"
TRUTH_ACTS_INPUTS = ("particles", "particles.root")     # digitization outputs read for perigee and vertex_primary
SMALL_PARENT_BYTES = 1 << 30    # parent files up to this size are frozen with their sha256
VERIFY = "verify"               # budgeted verification stage (unit = release chunk)
# sacct states after which a job holds no more nodes (anything else keeps the reservation at its full limit)
TERMINAL_STATES = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL",
                   "DEADLINE", "PREEMPTED", "REVOKED"}
# published next to parquet/ (VERIFICATION_PLAN_v3_1 public contents): the dataset card, the configs, the marker
PUBLIC_META = ("README.md", "configs", "geometry", rp.MARKER)   # geometry: the tracker_surfaces table (D16)


# ------------------------------------------------------------------------------------------------ helpers
def sha256_file(p) -> str:
    return rp.sha256_file(p)


canonical = vm.canonical
_manifest_digest = vm.manifest_digest
record_digest = rp.launch_record_digest


def read_once(path) -> tuple[bytes, str]:
    """(bytes, sha256) from one read: what is parsed is what was hashed."""
    b = Path(path).read_bytes()
    return b, hashlib.sha256(b).hexdigest()


def json_once(path) -> tuple[dict, str]:
    b, h = read_once(path)
    return json.loads(b), h


def stat_of(p) -> dict:
    real = os.path.realpath(p)
    st = os.stat(real)
    mode = stat.S_IMODE(st.st_mode)
    return {"realpath": real, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "inode": st.st_ino,
            "mode": mode, "writable": bool(mode & 0o222)}


def mode_problems(st, what: str) -> list[str]:
    """A control file (authorization, launch record) is a regular file, mode 0440 or stricter."""
    if not stat.S_ISREG(st.st_mode):
        return [f"{what} is not a regular file"]
    if stat.S_IMODE(st.st_mode) & ~0o440:
        return [f"{what} has mode {stat.S_IMODE(st.st_mode):04o}: it must be read-only, 0440 or stricter"]
    return []


def chunk_window(i: int, chunk: int, release: int) -> tuple[int, int]:
    """Independent re-derivation of the release chunk window (the packager has its own)."""
    s = i * chunk
    if i < 0 or s >= release:
        raise ValueError(f"chunk {i} outside the release of {release} events")
    return s, min(release, s + chunk) - 1


def contributors(i: int, chunk: int, release: int, run_size: int) -> list[dict]:
    """Runs a chunk reads and the run-local entry range of each: [{"run", "first", "last"}]."""
    s, e = chunk_window(i, chunk, release)
    out = []
    for r in range(s // run_size, e // run_size + 1):
        lo, hi = max(s, r * run_size), min(e, (r + 1) * run_size - 1)
        out.append({"run": r, "first": lo - r * run_size, "last": hi - r * run_size})
    return out


DIGEST_ENV = "COLLIDERML_LAUNCH_DIGEST"            # the pinned launch record digest (run_v23.py exports it)
AUTH_SHA_ENV = "COLLIDERML_AUTHORIZATION_SHA256"   # the authorization sha256 (run_v23.py exports it)


def pinned_digest(cli_value: str | None = None) -> str | None:
    return cli_value or os.environ.get(DIGEST_ENV) or None


def load_record(path, expect_digest: str | None = None) -> dict:
    """The launch record; its digest must verify and equal the pin (--launch-digest or COLLIDERML_LAUNCH_DIGEST)
    when one is given, and its authorization sha256 the one dispatch exported."""
    rec = json.loads(Path(path).read_bytes())
    if rec.get("schema") != SCHEMA:
        raise SystemExit(f"{path}: not a {SCHEMA} launch record")
    if record_digest(rec) != rec.get("digest"):
        raise SystemExit(f"{path}: digest mismatch (the launch record was edited after freezing)")
    pin = pinned_digest(expect_digest)
    if pin and rec["digest"] != pin:
        raise SystemExit(f"{path}: digest {rec['digest']} is not the pinned launch record digest {pin}; refusing")
    auth_pin = os.environ.get(AUTH_SHA_ENV)
    if auth_pin and rec.get("authorization_sha256") != auth_pin:
        raise SystemExit(f"{path}: authorization sha256 is not {auth_pin}; refusing")
    return rec


def record_pin_problems(rec: dict, path, pin: str | None) -> list[str]:
    """A production record is used only with its pinned digest and from a read-only file."""
    if not is_production_record(rec):
        return []
    probs = [] if pinned_digest(pin) else [f"a production launch record needs its pinned digest (--launch-digest or {DIGEST_ENV})"]
    try:
        return probs + mode_problems(os.lstat(path), f"launch record {path}")
    except OSError as e:
        return probs + [f"launch record {path}: {e}"]


def camp(rec, c) -> dict:
    if c not in rec["campaigns"]:
        raise SystemExit(f"campaign {c} not in the launch record ({sorted(rec['campaigns'])})")
    return rec["campaigns"][c]


def units_of(cr: dict, stage: str) -> list[int]:
    """Expected units: every run / every release chunk, or the frozen rehearsal subset (unit_ranges)."""
    if stage in RUN_STAGES:
        full = range(cr["n_runs"])
    else:
        full = range((cr["release_events"] + cr["chunk_size"] - 1) // cr["chunk_size"])
    lo_hi = (cr.get("unit_ranges") or {}).get(stage)
    return [u for u in full if lo_hi is None or lo_hi[0] <= u <= lo_hi[1]]


def prov_dir(cr: dict, stage: str, unit: int) -> tuple[Path, str]:
    v = Path(cr["version_dir"])
    return rp.unit_paths(v / "runs", v, unit, stage == "package_parquet", stage)


def live_jobs() -> set[str] | None:
    try:
        out = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i"], capture_output=True,
                             text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return {x.split("_")[0] for x in out.stdout.split()}


def lock_owner(lock: Path) -> dict:
    t = lock.read_text(errors="replace").strip()
    try:
        return json.loads(t)
    except ValueError:      # pre-v23-E3 format "host pid name"
        parts = t.split()
        return {"host": parts[0] if parts else None, "pid": int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None}


def lock_alive(owner: dict, jobs: set[str] | None) -> bool | None:
    """True / False when it can be decided, None when not (no job id and another host)."""
    jid = owner.get("slurm_job_id")
    if jid:
        if jobs is None:
            return None
        if str(jid).split("_")[0] not in jobs:
            return False
        # the owner's job is still running: on the owner's node the owner pid decides (an attempt killed
        # inside a live allocation); elsewhere it counts as alive
        if owner.get("host") != socket.gethostname() or not owner.get("pid"):
            return True
    if owner.get("host") == socket.gethostname() and owner.get("pid"):
        try:
            os.kill(int(owner["pid"]), 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    return None


def _layout(cr: dict, obj: str) -> tuple[str, str]:
    """(group, published name) of a packaged object, as the packager lays it out (its OBJECT_LAYOUT; the D8 truth
    object of truth_base is published as truth/particles)."""
    tb = cr.get("truth_base") or {}
    if obj == tb.get("object") or obj == TRUTH_FULL:
        return "truth", "particles"
    try:
        sys.path.insert(0, str(REPO / "scripts" / "postprocessing"))
        from package_native_parquet import OBJECT_LAYOUT
        if obj in OBJECT_LAYOUT:
            return OBJECT_LAYOUT[obj]
    except Exception:  # noqa: BLE001  (pyarrow-less tooling: the controller's own map)
        pass
    return GROUP.get(obj, "truth"), obj


def obj_dir(cr: dict, obj: str) -> Path:
    g, name = _layout(cr, obj)
    return Path(cr["version_dir"]) / "parquet" / g / name


def driver_tarball(raw: dict, stage: str) -> str | None:
    """The image archive run_runs_interactive.sh loads for a stage, from the RAW config (site defaults are not
    applied there): the stage override's own archive when the override names a container, else common's."""
    common = raw.get("common") or {}
    over = (common.get("stage_containers") or {}).get(stage) or {}
    if over.get("container"):
        return over.get("container_tarball") or None
    return common.get("container_tarball") or None


def _truth_base(cs: dict, require_protected: bool) -> tuple[dict | None, list[str]]:
    """D8: the frozen base of the produced PU200 truth/particles (the Release 1 shards the packager completes):
    realpath, size, mtime, inode and sha256 of every shard."""
    tb = cs.get("truth_base")
    if not tb:
        return None, []
    d = Path(tb["dir"])
    files = sorted(d.glob("*.parquet"))
    probs = [] if files else [f"truth_base {d}: no shards"]

    def one(f):
        return str(f), stat_of(f) | {"sha256": sha256_file(f)}
    with ThreadPoolExecutor(16) as ex:
        shards = dict(ex.map(one, files))
    if require_protected and any(m["writable"] for m in shards.values()):
        probs.append(f"truth_base {d}: a shard is writable (not protected)")
    return {"object": tb["object"], "dir": str(d), "shards": shards}, probs


# C4 (Codex r7 finding 4): the real staging and publication roots. A launch record whose campaign version dir lies
# under one of them is a PRODUCTION record: freeze needs the lead's authorization with purpose "production" (purpose
# "dry_run" runs every check and writes nothing), refuses the rehearsal relaxations, and check (so dispatch, the
# worker unit-check, verify-chunk, preflight and the finalizer) refuses a record for these roots that is not one.
under_production_root = rp.under_production_root      # rp.PRODUCTION_ROOTS: the staging and publication root
AUTH_PURPOSES = ("production", "dry_run")


def repo_path(p) -> Path:
    """C10: a relative path of the spec (stage configs, verifier dir) is relative to the repository root of this
    checkout, never to the working directory."""
    p = Path(str(p))
    return p if p.is_absolute() else REPO / p


POLICY_FLAGS = {"require_tracking_bound": True, "require_tracking_release": False}   # spec key -> default


def flag_problems(spec: dict) -> list[str]:
    """A policy flag is a literal YAML true or false (0, null, "false" are refused)."""
    probs = []
    for k in POLICY_FLAGS:
        if k in spec and not isinstance(spec[k], bool):
            probs.append(f"{k} = {spec[k]!r}: must be a literal true or false")
    for cname, cs in (spec.get("campaigns") or {}).items():
        if "require_protected_parents" in (cs or {}) and not isinstance(cs["require_protected_parents"], bool):
            probs.append(f"{cname}: require_protected_parents must be a literal true or false")
    return probs


def rehearsal_relaxations(spec: dict) -> list[str]:
    """The rehearsal-only settings a spec uses; a production freeze refuses every one."""
    out = []
    if spec.get("accepted_shas"):
        out.append("accepted_shas")
    if spec.get("require_tracking_bound", True) is not True:
        out.append(f"require_tracking_bound: {spec.get('require_tracking_bound')!r} (not true)")
    if spec.get("require_tracking_release") is not True:
        out.append("require_tracking_release not true")
    for cname, cs in (spec.get("campaigns") or {}).items():
        if cs.get("unit_ranges"):
            out.append(f"{cname}: unit_ranges")
        if cs.get("require_protected_parents", True) is not True:
            out.append(f"{cname}: require_protected_parents: {cs.get('require_protected_parents')!r} (not true)")
    return out


def production_destinations(campaigns, *paths) -> list[str]:
    """The destinations under a production root, by path or realpath: the version dirs (rp.version_in_production)
    and verification dirs of the campaigns, and the given paths (launch record, ledger)."""
    out = [str(p) for p in paths if p and under_production_root(p)]
    for cr in campaigns:
        v = Path(cr.get("version_dir", ""))
        out += [str(v)] * rp.version_in_production(v)
        vd = cr.get("verification_dir") or v / "verification"
        out += [str(vd)] * under_production_root(vd)
    return out


def is_production_record(rec: dict) -> bool:
    return bool(production_destinations((rec.get("campaigns") or {}).values(), (rec.get("budget") or {}).get("ledger")))


def production_record_problems(rec: dict) -> list[str]:
    """A production record must be a complete production freeze: mode, authorization and its sha256, the tracked
    launch spec, every gate true, no rehearsal relaxation, the reference manifest and the input digests. Checked on
    every use (the embedded digest alone cannot prove it)."""
    if not is_production_record(rec):
        return []
    probs = []
    if rec.get("mode") != "production":
        probs.append(f"launch record mode {rec.get('mode')!r}: a production staging root needs a production freeze")
    auth = rec.get("authorization") or {}
    if not auth or not rec.get("authorization_sha256"):
        probs.append("launch record without an authorization: a production staging root needs one")
    else:
        if auth.get("purpose") != "production":
            probs.append(f"authorization purpose {auth.get('purpose')!r} is not 'production'")
        if not re.fullmatch(r"[0-9a-f]{64}", str(rec.get("authorization_sha256"))):
            probs.append("authorization sha256 is not a sha256")
        if auth.get("approved_sha") != rec.get("approved_sha"):
            probs.append("the authorization's approved_sha is not the record's approved_sha")
        for k in ("authorized_by", "date"):
            if not auth.get(k):
                probs.append(f"authorization without {k}")
    for k in ("require_tracking_bound", "require_tracking_release", "require_release_rehash"):
        if rec.get(k) is not True:
            probs.append(f"{k} is {rec.get(k)!r}: a production record needs it true")
    if any((rec.get("accepted_shas") or {}).values()):
        probs.append("accepted_shas: a production record admits only the approved SHA")
    cont = rec.get("continues") or []
    if (cont[0] if cont else None) != auth.get("continues") or not all(map(_continues_ok, cont)):
        probs.append("continues: not the earlier record the authorization names")
    ls = rec.get("launch_spec") or {}
    if not ls.get("sha256") or ls.get("tracked") is not True:
        probs.append("launch record without a tracked, hashed launch spec")
    if not rec.get("approved_decision_records"):
        probs.append("launch record without approved decision records")
    for cname, cr in (rec.get("campaigns") or {}).items():
        if cr.get("unit_ranges"):
            probs.append(f"{cname}: unit_ranges (a subset of the units) in a production record")
        if cr.get("require_protected_parents") is not True:
            probs.append(f"{cname}: require_protected_parents is {cr.get('require_protected_parents')!r}")
        if (rec.get("tracking_reference") or {}).get(cname) and not (rec.get("reference_manifest") or {}).get("files"):
            probs.append(f"{cname}: no reference manifest (freeze --reference-manifest)")
        if SIM_INPUT in (cr.get("parent_names") or []):
            nohash = [r for r, ps in (cr.get("parents") or {}).items()
                      if not all(f.get("sha256") for f in ((ps.get(SIM_INPUT) or {}).get("files") or {"": {}}).values())]
            if nohash:
                probs.append(f"{cname}: {len(nohash)} run(s) without a frozen sha256 of {SIM_INPUT} "
                             f"(freeze --input-manifest), e.g. run {nohash[0]}")
    return probs


# A continuation: a check or the control code was corrected during a production. The new record names the one it
# continues ("continues" in the authorization) and admits the data made under it; every check is made again.
CONTINUE_PATHS = ("scripts/production/verify/", "docs/", "tests/", "scripts/production/v23_control.py",
                  "scripts/production/run_v23.py", "scripts/production/prepare_v23.py",
                  "scripts/production/finalize_version.py")        # no code that makes data


EARLIER_CONFIG = "earlier_effective_config_sha256"      # of a stage: {launch digest: sha256}


def _continues_ok(c) -> bool:
    return isinstance(c, dict) and sorted(c) == ["approved_sha", "digest", "record"] and bool(c["record"]) and \
        bool(re.fullmatch(r"[0-9a-f]{40}", str(c["approved_sha"])) and re.fullmatch(r"[0-9a-f]{64}", str(c["digest"])))


def continued_attempt(rec: dict, sha, digest) -> bool:
    """Was an attempt with this commit and launch digest made under a record this one continues? Both must match."""
    return any((c["approved_sha"], c["digest"]) == (sha, digest) for c in rec.get("continues") or [])


def code_change_problems(old: str, new: str) -> list[str]:
    """Why commit new may not continue a production of commit old."""
    git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True)
    if git("merge-base", "--is-ancestor", old, new).returncode:
        return [f"continues: {old[:10]} is not an ancestor of {new[:10]}"]
    r = git("diff", "--name-only", "--no-renames", old, new)
    if r.returncode:
        return [f"continues: git diff failed: {r.stderr.strip()[:200]}"]
    return [f"continues: {f} changed since {old[:10]}; only checks, control code and documents may"
            for f in r.stdout.splitlines() if not any(f == p or (p.endswith("/") and f.startswith(p)) for p in CONTINUE_PATHS)]


def load_continued(c, new_sha: str, production: bool) -> tuple[dict | None, list[str]]:
    """The record a freeze continues, and why it may not."""
    if not _continues_ok(c):
        return None, ["authorization: continues must be {record, digest, approved_sha}"]
    try:
        old = load_record(c["record"], c["digest"])
    except (OSError, ValueError, SystemExit) as e:
        return None, [f"continues: {e}"]
    probs = [f"continues: {x}" for x in record_pin_problems(old, c["record"], c["digest"]) + production_record_problems(old)]
    if is_production_record(old) is not production:
        probs.append("continues: a production record continues a production record only")
    if old.get("approved_sha") != c["approved_sha"]:
        probs.append(f"continues: the record's commit is {old.get('approved_sha')}, not {c['approved_sha']}")
    return old, probs + code_change_problems(c["approved_sha"], new_sha)


def continuation_problems(rec: dict, old: dict) -> list[str]:
    """The new record must define the same data: campaigns (configs, parents, objects), images and site settings. Site
    settings name their checkout, so they are compared with its path replaced. Each stage keeps the effective config
    sha256 of the earlier record(s) for the attempts made under them."""
    new_repo, rel = str(REPO), str(Path(rec["verifier"]["dir"]).relative_to(REPO))
    old_repo = str(old["verifier"]["dir"]).removesuffix(rel).rstrip("/")
    probs = []
    for c, cr in rec["campaigns"].items():
        for stage, s in cr["stages"].items():
            so = ((old["campaigns"].get(c) or {}).get("stages") or {}).get(stage) or {}
            eff = {k: v for k, v in _effective_config(Path(s["config"])).items() if k != "env_setup"}
            text = json.dumps(eff, sort_keys=True, default=str).replace(new_repo, old_repo)     # as rp.effective_config_sha256
            if hashlib.sha256(text.encode()).hexdigest() != so.get("effective_config_sha256"):
                probs.append(f"continues: {c}/{stage}: the effective config differs from the earlier record")
            s[EARLIER_CONFIG] = {**(so.get(EARLIER_CONFIG) or {}), old["digest"]: so.get("effective_config_sha256")}

    def data(r):        # the config files lie in the checkout of each record; their sha256 is compared
        cs = json.loads(json.dumps(r["campaigns"]))
        for cr in cs.values():
            for s in cr["stages"].values():
                for k in ("config", "effective_config_sha256", EARLIER_CONFIG):
                    s.pop(k, None)
        return cs
    a, b = data(rec), data(old)
    if sorted(a) != sorted(b):
        probs.append(f"continues: campaigns {sorted(a)} are not {sorted(b)}")
    for c in sorted(set(a) & set(b)):
        for k in sorted(set(a[c]) | set(b[c])):
            if a[c].get(k) != b[c].get(k):
                probs.append(f"continues: {c}: {k} differs from the earlier record")
    if json.loads(json.dumps(rec["images"])) != old["images"]:
        probs.append("continues: the images differ from the earlier record")
    f = "scripts/cli/env_setup.yaml"
    try:
        raw, sha = read_once(Path(old_repo) / f)
        if sha != old["env_setup_sha256"] or (REPO / f).read_text().replace(new_repo, old_repo) != raw.decode():
            probs.append("continues: env_setup.yaml differs from the earlier record's")
    except (OSError, UnicodeDecodeError) as e:
        probs.append(f"continues: env_setup.yaml of the earlier record: {e}")
    return probs


def read_authorization(path: str | None, expect_sha256: str | None) -> tuple[dict, str | None, list[str]]:
    """The lead's authorization, outside the repository: {"approved_sha", "authorized_by", "date", "purpose",
    "decision_records": {path: sha256}}. Read once from a read-only regular file; its sha256 must equal
    expect_sha256 (given by the lead) and is the one the record keeps. Returns (authorization, sha256, problems)."""
    if not path:
        return {}, None, []
    if Path(os.path.realpath(path)).is_relative_to(REPO):
        return {}, None, ["the authorization file must live outside the repository"]
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as e:
        return {}, None, [f"authorization {path}: {e} (a link is refused)"]
    with os.fdopen(fd, "rb") as fh:
        st = os.fstat(fh.fileno())
        raw = fh.read()
    sha = hashlib.sha256(raw).hexdigest()
    probs = mode_problems(st, f"authorization {path}")
    if sha != expect_sha256:
        probs.append(f"authorization {path} has sha256 {sha}, not --authorization-sha256 {expect_sha256}")
    try:
        auth = json.loads(raw)
    except ValueError:
        auth = None
    if not isinstance(auth, dict):
        return {}, sha, probs + [f"authorization {path}: not a JSON object"]
    if not re.fullmatch(r"[0-9a-f]{40}", str(auth.get("approved_sha", ""))):
        probs.append("authorization: approved_sha must be 40 hex digits")
    for k in ("authorized_by", "date"):
        if not auth.get(k):
            probs.append(f"authorization: {k} missing")
    if "purpose" in auth and auth["purpose"] not in AUTH_PURPOSES:
        probs.append(f"authorization: purpose {auth['purpose']!r} is not one of {AUTH_PURPOSES}")
    recs = auth.get("decision_records") or {}
    if not recs:
        probs.append("authorization: no decision_records")
    for f, h in recs.items():
        if not Path(f).exists() or sha256_file(f) != h:
            probs.append(f"authorization: decision record {f} missing or not sha256 {str(h)[:12]}")
    return auth, sha, probs


def tracked_in_repo(path) -> bool:
    """A file of this checkout that git tracks (with the clean-tree check of freeze: its content is the commit's)."""
    real = Path(os.path.realpath(path))
    if not real.is_relative_to(REPO):
        return False
    r = subprocess.run(["git", "-C", str(REPO), "ls-files", "--error-unmatch", str(real.relative_to(REPO))],
                       capture_output=True, text=True)
    return r.returncode == 0


def spec_binding_problems(auth: dict, spec_path: str, config_paths: list, tracked=None,
                          sha256: str | None = None) -> tuple[dict, list[str]]:
    """The spec freeze uses, bound to the authorization (Codex r6 review, finding 3). Always recorded (path, sha256,
    tracked). With an authorization (production): it must name the spec as {"launch_spec": {"path", "sha256"}} (path
    relative to the repository or absolute), the spec given to freeze must be that file with that sha256, and the spec
    and every stage config it names must be tracked files of the approved checkout. Without an authorization
    (rehearsal) nothing is required beyond the record."""
    tracked = tracked or tracked_in_repo
    real = os.path.realpath(spec_path)
    info = {"path": real, "sha256": sha256 or sha256_file(real), "tracked": bool(tracked(real))}
    if not auth:
        return info, []
    probs = []
    want = auth.get("launch_spec") or {}
    if not want.get("path") or not want.get("sha256"):
        return info, ["authorization: launch_spec {path, sha256} missing (the spec this authorization is for)"]
    wp = want["path"] if os.path.isabs(want["path"]) else str(REPO / want["path"])
    if os.path.realpath(wp) != real:
        probs.append(f"authorization names spec {want['path']}, freeze was given {spec_path}")
    if want["sha256"] != info["sha256"]:
        probs.append("authorization: launch_spec sha256 differs from the spec given to freeze")
    if not info["tracked"]:
        probs.append(f"an authorized freeze needs the tracked spec of the approved commit, not {spec_path}")
    for c in config_paths:
        if not tracked(c):
            probs.append(f"an authorized freeze needs tracked stage configs, not {c}")
    return info, probs


# ------------------------------------------------------------------------------------------------ freeze
def _effective_config(path: Path) -> dict:
    import cli_utils
    return cli_utils.load_and_process_config(str(path), REPO / "scripts" / "cli" / "env_setup.yaml")


def _tarball_sha256(tarball: str | None) -> str | None:
    if not tarball or not Path(tarball).exists():
        return None
    t = Path(tarball)
    for f in [Path(str(t) + ".sha256"), t.with_suffix(".sha256"), *t.parent.glob(t.name.split(".")[0] + "*.sha256")]:
        if f.exists():
            for line in f.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1].lstrip("*") == t.name:
                    return parts[0]
    return sha256_file(t)


def verifier_authorization_problems(auth: dict, vdir: str, digests: dict, tracked=None) -> list[str]:
    """C5 (Codex r7 finding 7): an authorized freeze binds the reviewed verifier: the authorization's
    verifier_digests (file -> sha256, as run_checks.verifier_digests lists them) must equal the digests of the
    verifier the spec names, and every one of those files must be a tracked file of the approved checkout."""
    if not auth:
        return []
    tracked = tracked or tracked_in_repo
    want = auth.get("verifier_digests")
    if not isinstance(want, dict) or not want:
        return ["authorization: verifier_digests missing (the reviewed verifier's file digests)"]
    probs = []
    if want != digests:
        diff = sorted(set(want) ^ set(digests)) + sorted(k for k in set(want) & set(digests) if want[k] != digests[k])
        probs.append(f"verifier {vdir} differs from the authorization's verifier_digests ({len(diff)} file(s), e.g. {diff[:3]})")
    untracked = [k for k in digests if not tracked(Path(vdir) / k)]
    if untracked:
        probs.append(f"an authorized freeze needs a verifier tracked in the approved checkout; untracked: {untracked[:3]}")
    return probs


def _verifier_digests(vdir: str) -> dict:
    """sha256 of every verifier file (*.py, contracts/*.json), hashed here without importing the verifier."""
    d = Path(vdir)
    files = sorted(d.glob("*.py")) + sorted((d / "contracts").glob("*.json"))
    if not files:
        raise OSError(f"{vdir}: no verifier files")
    return {(f"contracts/{f.name}" if f.parent.name == "contracts" else f.name): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in files}


def verifier_tree_problems(vdir: str) -> list[str]:
    """Nothing in the verifier directory may be imported instead of a hashed .py source (.so, .pyc, package dir).
    __pycache__ is ignored: chunk_verify.py runs with -B and an empty private cache prefix."""
    d = Path(vdir)
    bad = sorted(x.name for x in d.iterdir() if x.suffix != ".py" and x.name not in ("README.md", "__pycache__", "contracts"))
    bad += sorted(f"contracts/{x.name}" for x in (d / "contracts").iterdir() if x.suffix != ".json") \
        if (d / "contracts").is_dir() else ["contracts/ missing"]
    return [f"verifier {vdir}: entries outside the hashed files: {bad[:5]}"] if bad else []


def _parents(cr: dict, names: list[str], runs: list[int]) -> dict:
    """Frozen identity of the parent links of every run: realpath and stat of each terminal file."""
    runs_dir = Path(cr["version_dir"]) / "runs"

    def one(r):
        out = {}
        for name in names:
            p = runs_dir / str(r) / name
            if not p.is_symlink():
                out[name] = {"error": "not a link to a parent terminal"}
                continue
            real = Path(os.path.realpath(p))
            if not real.exists():
                out[name] = {"error": f"link target {real} missing"}
                continue
            kind = "dir" if real.is_dir() else "file"
            files = sorted(x for x in real.rglob("*") if x.is_file()) if kind == "dir" else [real]
            if not files:
                out[name] = {"error": f"parent directory {real} holds no files"}
                continue
            if name == SIM_INPUT and not real.is_file():
                out[name] = {"error": f"{real} is not a regular file"}
                continue
            def ent(f):
                e = stat_of(f)
                if e["size"] <= SMALL_PARENT_BYTES:     # e.g. generator_particles; the Geant4 file stays stat-only
                    e["sha256"] = sha256_file(f)
                return e
            out[name] = {"realpath": str(real), "kind": kind,
                         "files": {str(f.relative_to(real)) if kind == "dir" else ".": ent(f) for f in files}}
        return str(r), out
    with ThreadPoolExecutor(16) as ex:
        return dict(ex.map(one, runs))


def _carried(cr: dict, objects: list[str]) -> dict:
    out = {}
    for obj in objects:
        g = GROUP[obj]
        d = Path(cr["version_dir"]) / "parquet" / g / obj
        out[obj] = {str(f): stat_of(f) | {"is_link": f.is_symlink()} for f in sorted(d.glob("*.parquet"))}
    return out


def parent_source_problems(cname: str, cs: dict, cr: dict, required: bool) -> list[str]:
    """Every parent link reaches the spec's parent_sources[name] ({run} filled in); required: every name has one."""
    src = cs.get("parent_sources") or {}
    probs, wrong = [], []
    for name in cr["parent_names"]:
        pat = src.get(name)
        if not pat or "{run}" not in str(pat):
            if required or pat:
                probs.append(f"{cname}: parent_sources[{name}] missing or without {{run}} (the intended parent of each run)")
            continue
        for r, ps in cr["parents"].items():
            e = ps.get(name) or {}
            if "error" in e or "realpath" not in e:
                continue
            want = os.path.realpath(str(pat).format(run=r))
            if e["realpath"] != want:
                wrong.append(f"{cname} run {r} {name}: the link reaches {e['realpath']}, the intended parent is {want}")
    return probs + wrong[:20] + ([f"{cname}: {len(wrong)} wrong parent link(s) in all"] if len(wrong) > 20 else [])


def produced_truth(cr: dict) -> dict:
    """{particles_full, generator_particles} -> written by the campaign's reco_tables stage."""
    t = cr.get("truth_tables") or {}
    return {TRUTH_FULL: t.get(TRUTH_FULL) is True, TRUTH_GEN: t.get(TRUTH_GEN, "off") in ("all", "hard_scatter")}


def truth_tables_problems(cr: dict) -> list[str]:
    """Exactly one source per packaged truth table: particles_full produced by reco_tables; generator_particles
    produced or a parent link; truth/particles carried, the truth base or particles_full."""
    pt, objs, probs = produced_truth(cr), list(cr["objects"]), []
    if (TRUTH_FULL in objs) != pt[TRUTH_FULL]:
        probs.append(f"{TRUTH_FULL}: packaged {TRUTH_FULL in objs}, produced by reco_tables {pt[TRUTH_FULL]}")
    if pt[TRUTH_GEN] != (TRUTH_GEN in objs and TRUTH_GEN not in cr["parent_names"]):
        probs.append(f"{TRUTH_GEN}: packaged {TRUTH_GEN in objs}, parent {TRUTH_GEN in cr['parent_names']}, produced "
                     f"{pt[TRUTH_GEN]}: needs exactly one source")
    sources = [x for x, on in (("carried particles", "particles" in cr["carried_objects"]),
                               ("truth_base", bool(cr.get("truth_base"))), (TRUTH_FULL, TRUTH_FULL in objs)) if on]
    if len(sources) > 1:
        probs.append(f"truth/particles has more than one source: {sources}")
    if (pt[TRUTH_FULL] or pt[TRUTH_GEN]) and SIM_INPUT not in cr["parent_names"]:
        probs.append(f"truth_tables needs the Geant4 parent {SIM_INPUT}")
    return probs


def staging_marker_problems(cname: str, cr: dict) -> list[str]:
    """A production version dir holds .provenance_required and neither .freeze nor the finalization marker."""
    v = Path(cr["version_dir"])
    probs = []
    if not (v / ".provenance_required").exists():
        probs.append(f"{cname}: {v}/.provenance_required missing (production staging marker)")
    for m in (rp.FREEZE, rp.MARKER):
        if (v / m).exists():
            probs.append(f"{cname}: {v / m} exists: the version is frozen or finalized")
    return probs


# ------------------------------------------------------------------------------------------------ manifests
def spec_campaign_numbers(cs: dict) -> dict:
    """Run count, run size and release extent of a campaign, from the raw stage configs the spec names."""
    dig = yaml.safe_load(repo_path(cs["configs"]["digitization"]).read_text())
    pkg = yaml.safe_load(repo_path(cs["configs"]["package_parquet"]).read_text())
    return {"n_runs": int(dig["job_config"]["n_runs"]), "run_size": int(pkg["run_size"]),
            "release_events": int(pkg["release_events"]), "chunk_size": int(pkg["chunk_size"])}


def reference_runs(spec_or_rec: dict, cname: str, run_size: int, release_events: int) -> list[int]:
    """The runs of a campaign that are paired with the tracking reference: the released runs inside
    tracking_reference_runs[cname] = [first, last], or every released run when the key is absent."""
    runs = list(range((release_events + run_size - 1) // run_size))
    rr = (spec_or_rec.get("tracking_reference_runs") or {}).get(cname)
    if rr:
        runs = [n for n in runs if int(rr[0]) <= n <= int(rr[1])]
    return runs


def spec_reference_files(spec: dict) -> dict:
    """campaign -> the reference tables the tracking checks read (frozen sample and paired runs)."""
    out = {}
    for cname, cs in (spec.get("campaigns") or {}).items():
        ref = (spec.get("tracking_reference") or {}).get(cname)
        if not ref:
            continue
        nums = spec_campaign_numbers(cs)
        runs = sorted(set(reference_runs(spec, cname, nums["run_size"], nums["release_events"]))
                      | set((spec.get("frozen_tracking_sample") or {}).get(cname) or []))
        out[cname] = tracking_reference_files(ref, runs)
    # decision 6: the Release 1 track tables the extension blocks pair with are reference tables too (hashed into
    # the reference manifest, read-only in production, compared by the verifier and the binder)
    for cname, ea in (spec.get(EXT_KEY) or {}).items():
        cs = (spec.get("campaigns") or {}).get(cname)
        if cs and isinstance(ea, dict) and ea.get("release1"):
            nums = spec_campaign_numbers(cs)
            out[cname] = list(out.get(cname, [])) + [Path(f) for f in ext_release1_files(
                ea, nums["chunk_size"], nums["release_events"])]
    return out


def spec_input_files(spec: dict) -> dict:
    """campaign -> the Release 1 Geant4 file of every run (parent_sources[edm4hep.root] with {run})."""
    out = {}
    for cname, cs in (spec.get("campaigns") or {}).items():
        if SIM_INPUT not in cs.get("parents", [SIM_INPUT]):
            continue
        pat = (cs.get("parent_sources") or {}).get(SIM_INPUT)
        if not pat or "{run}" not in str(pat):
            raise KeyError(f"{cname}: parent_sources[{SIM_INPUT}] missing from the spec")
        n = spec_campaign_numbers(cs)["n_runs"]
        out[cname] = [Path(str(pat).format(run=r)) for r in range(n)]
    return out


def reference_manifest_record(rec: dict, spec: dict, manifest: str | None, production: bool) -> tuple[dict | None, list[str]]:
    """The reference manifest bound into the record: every reference table in it, unchanged on disk and (production)
    read-only. Returns ({"sha256", "path", "n_files", "files": realpath -> {size, mtime_ns, sha256},
    "campaigns": campaign -> its reference files}, problems)."""
    if not manifest:
        need = production and (rec.get("tracking_reference") or rec.get(EXT_KEY))
        return None, ["a production freeze needs --reference-manifest"] if need else []
    man, sha, probs = vm.load_manifest(manifest, "reference")
    if probs:
        return None, probs
    files, keep, per = man["files"], {}, {}
    for cname, cr in rec["campaigns"].items():
        tref, ea, want = (rec.get("tracking_reference") or {}).get(cname), ext_settings(rec, cname), []
        if tref:
            runs = sorted(set(reference_runs(spec, cname, cr["run_size"], cr["release_events"]))
                          | set((rec.get("frozen_tracking_sample") or {}).get(cname) or []))
            empty = [(r, o) for r in runs for o in TB_OBJECTS
                     if not tracking_reference_files(tref["version_dir"], [r], objects=(o,))]
            if empty:
                probs.append(f"{cname}: reference runs without a table: {empty[:3]} ({len(empty)} run/object pair(s))")
            want = [os.path.realpath(f) for f in tracking_reference_files(tref["version_dir"], runs)]
            for f, h in (tref.get("inputs_sha256") or {}).items():
                m = files.get(os.path.realpath(f))
                if h is not None and m is not None and m["sha256"] != h:
                    probs.append(f"{cname}: {f} hashed at freeze differs from the reference manifest")
        if ea and ea.get("release1"):
            want += [os.path.realpath(f) for f in ext_release1_files(ea, cr["chunk_size"], cr["release_events"])]
        probs += vm.manifest_file_problems(files, want, production, f"{cname} reference")
        per[cname] = sorted(set(want))
        keep.update({f: files[f] for f in want if f in files})
    return {"sha256": sha, "path": os.path.abspath(manifest), "n_files": len(keep), "files": keep, "campaigns": per}, probs


def apply_input_manifest(rec: dict, manifest: str | None, production: bool) -> tuple[dict | None, list[str]]:
    """The sha256 of every Geant4 input, from the input manifest, written into the frozen parent entries (too large
    to hash inside freeze); each input in the manifest and unchanged on disk."""
    if not manifest:
        need = production and any(SIM_INPUT in cr["parent_names"] for cr in rec["campaigns"].values())
        return None, ["a production freeze needs --input-manifest"] if need else []
    man, sha, probs = vm.load_manifest(manifest, "inputs")
    if probs:
        return None, probs
    files, n = man["files"], 0
    for cname, cr in rec["campaigns"].items():
        want = {}
        for r, ps in cr["parents"].items():
            for rel, e in ((ps.get(SIM_INPUT) or {}).get("files") or {}).items():
                want[e["realpath"]] = e
        probs += vm.manifest_file_problems(files, list(want), False, f"{cname} {SIM_INPUT}")
        for real, e in want.items():
            m = files.get(real)
            if m is not None and (m["size"], m["mtime_ns"]) == (e["size"], e["mtime_ns"]):
                e["sha256"] = m["sha256"]
                n += 1
    return {"sha256": sha, "path": os.path.abspath(manifest), "n_files": n}, probs


CALO_RESET_KEY = "reset_randgauss_per_event"   # Pandora: K4ODD_RESET_RANDGAUSS_PER_EVENT in the k4run environment
TRACK_CUT_KEY = "max_track_sigma_pop"          # Pandora: K4ODD_MAX_TRACK_SIGMA_POVERP in the k4run environment
WINDOW_KEY = "simple_timing_cut_all_contributions"   # Pandora: DDCaloDigi's time window on every contribution
WINDOW_ARGS = sorted(f"--{d}Digi.SimpleTimingCutAllContributions=True" for d in ("ECalBarrel", "ECalEndcap", "HCalBarrel", "HCalEndcap"))


def pandora_settings_problems(name: str, eff: dict, want: dict | None) -> list[str]:
    """Pandora settings at freeze: the config's reset_randgauss_per_event is a bool equal to the spec's
    required_pandora_settings (Daniel 2026-11-29: true for both campaigns), and its max_track_sigma_pop equals the
    spec's value when the spec names one (Daniel 2026-12-06, D13a: 0.15 for both campaigns)."""
    if want is None:
        return [f"{name}: required_pandora_settings missing from the spec"]
    v = eff.get(CALO_RESET_KEY)
    if CALO_RESET_KEY not in want:
        return [f"{name}: the spec's required_pandora_settings lacks {CALO_RESET_KEY}"]
    probs = []
    if not isinstance(v, bool) or v != want[CALO_RESET_KEY]:
        probs.append(f"{name}: {CALO_RESET_KEY} = {v!r}, the spec requires {want[CALO_RESET_KEY]!r}")
    if TRACK_CUT_KEY in want:
        c = eff.get(TRACK_CUT_KEY)
        if isinstance(c, bool) or not isinstance(c, (int, float)) or float(c) != float(want[TRACK_CUT_KEY]):
            probs.append(f"{name}: {TRACK_CUT_KEY} = {c!r}, the spec requires {want[TRACK_CUT_KEY]!r}")
    if eff.get(WINDOW_KEY) is not want.get(WINDOW_KEY):
        probs.append(f"{name}: {WINDOW_KEY} = {eff.get(WINDOW_KEY)!r}, the spec requires {want.get(WINDOW_KEY)!r}")
    return probs


def pandora_record_problems(frozen: bool | None, container_record: dict | None, track_cut: float | None = None,
                            window: bool | None = None) -> list[str]:
    """A Pandora unit's pandora_slices.json must report the frozen switch and the k4run environment it implies, and,
    when a track cut is frozen, the K4ODD_MAX_TRACK_SIGMA_POVERP value k4run got."""
    if frozen is None:
        return []
    cr = container_record or {}
    probs = []
    if cr.get(CALO_RESET_KEY) is not frozen:
        probs.append(f"pandora_slices.json {CALO_RESET_KEY} = {cr.get(CALO_RESET_KEY)!r}, frozen {frozen!r}")
    envv = cr.get("k4run_env_K4ODD_RESET_RANDGAUSS_PER_EVENT")
    if (envv == "1") != frozen or (not frozen and envv is not None):
        probs.append(f"k4run K4ODD_RESET_RANDGAUSS_PER_EVENT = {envv!r} does not match the frozen switch {frozen!r}")
    if track_cut is not None:
        cv = cr.get("k4run_env_K4ODD_MAX_TRACK_SIGMA_POVERP")
        try:
            ok = cv is not None and float(cv) == float(track_cut)
        except (TypeError, ValueError):
            ok = False
        if not ok:
            probs.append(f"k4run K4ODD_MAX_TRACK_SIGMA_POVERP = {cv!r} does not match the frozen {TRACK_CUT_KEY} {track_cut!r}")
    if window is not None and (cr.get(WINDOW_KEY) is not window or sorted(cr.get("k4run_window_args") or []) != (WINDOW_ARGS if window else [])):
        probs.append(f"pandora_slices.json {WINDOW_KEY} = {cr.get(WINDOW_KEY)!r} with k4run arguments "
                     f"{cr.get('k4run_window_args')!r}, frozen {window!r}")
    return probs


def seed_settings_problems(name: str, eff: dict, want: dict | None) -> list[str]:
    """v23 seed settings at freeze (per campaign): the tracking config's seeding settings equal the spec's required_seed_settings,
    seed_sigma_scattering is explicit in both and valid (finite, positive; no look-alike key)."""
    probs = []
    ss = seed_settings.frozen_settings(eff)
    try:
        seed_settings.resolve_sigma_scattering(eff)
    except seed_settings.SeedSettingsError as e:
        probs.append(f"{name}: {e}")
    if want is None:
        return probs + [f"{name}: required_seed_settings missing from the spec"]
    for k in seed_settings.CONFIG_KEYS:
        if k in want and ss.get(k) != want[k]:
            probs.append(f"{name}: {k} = {ss.get(k)!r}, the spec requires {want[k]!r}")
    if seed_settings.KEY not in want or ss.get(seed_settings.KEY) is None:
        probs.append(f"{name}: {seed_settings.KEY} must be explicit in the config and the spec")
    return probs


def _spec_version_dirs(spec: dict) -> dict:
    """Each campaign's version dir, from its digitization config (resolved against the repository root)."""
    import cli_utils
    out = {}
    for cname, cs in (spec.get("campaigns") or {}).items():
        try:
            out[cname] = str(cli_utils.get_version_directory(_effective_config(repo_path(cs["configs"]["digitization"]))))
        except Exception as e:  # noqa: BLE001  (reported by the main loop)
            out[cname] = f"unresolved: {e!r}"
    return out


def freeze(spec_path: str, out: str, authorization: str | None = None, authorization_sha256: str | None = None,
           reference_manifest: str | None = None, input_manifest: str | None = None) -> int:
    """authorization: a JSON file outside the repo {"approved_sha", "authorized_by", "date", "purpose": "production" |
    "dry_run", "launch_spec": {"path", "sha256"}, "verifier_digests": {file: sha256}, "decision_records":
    {path: sha256}} (the lead's authorization); it takes precedence over the spec, so the tracked spec is never
    edited to authorize a commit (an edit would dirty the tree the freeze requires clean).
    Modes (C4): a campaign version dir under PRODUCTION_ROOTS needs an authorization with purpose "production" (the
    record is written with mode "production") or "dry_run" (every check runs, nothing is written), and refuses the
    rehearsal relaxations; any other root may freeze from the spec alone, recorded as mode "rehearsal".
    Production is decided from every destination; a production freeze also needs the staging marker, the intended
    parent of every link, read-only parents, the reference manifest and the input manifest."""
    out = os.path.abspath(out)
    spec_raw, spec_sha = read_once(spec_path)
    spec = yaml.safe_load(spec_raw)
    fprobs = flag_problems(spec)
    if fprobs:
        print("\n".join(f"freeze: {x}" for x in fprobs))
        return 1
    auth, auth_sha, aprobs = read_authorization(authorization, authorization_sha256)
    if aprobs:
        print("\n".join(f"freeze: {x}" for x in aprobs))
        return 1
    vdirs = _spec_version_dirs(spec)
    unresolved = {c: d for c, d in vdirs.items() if str(d).startswith("unresolved:")}
    if unresolved:          # fail closed: an unresolved destination is never a rehearsal
        print(f"freeze: version dir of {sorted(unresolved)} cannot be resolved ({list(unresolved.values())[0]}); refused")
        return 1
    production = bool(production_destinations([{"version_dir": d, "verification_dir": (spec["campaigns"][c] or {}).get(
        "verification_dir")} for c, d in vdirs.items()], out))
    purpose = (auth or {}).get("purpose")
    if production:
        if not auth:
            print(f"freeze: version dirs {sorted(set(vdirs.values()))} are production staging roots: freeze needs an "
                  "authorization (--authorization) with purpose 'production' or 'dry_run'; refused")
            return 1
        if purpose not in AUTH_PURPOSES:
            print(f"freeze: a production staging root needs an authorization purpose in {AUTH_PURPOSES}, got {purpose!r}")
            return 1
    dry_run = purpose == "dry_run"
    mode = "production" if (production and purpose == "production") else ("dry_run" if dry_run else "rehearsal")
    if auth:
        spec["approved_sha"] = auth.get("approved_sha")
        spec["approved_decision_records"] = auth.get("decision_records") or {}
    state = rp.git_state(REPO)
    if not spec.get("approved_sha") or not re.fullmatch(r"[0-9a-f]{40}", str(spec.get("approved_sha"))):
        print("freeze: no authorized approved_sha (40 hex) in the authorization file or the spec")
        return 1
    err = rp.pushed_commit_error(state, spec["approved_sha"], spec["approved_remote"], spec["approved_ref"])
    if err:
        print(f"freeze: {err}")
        return 1
    old = None
    if (auth or {}).get("continues"):
        old, cprobs = load_continued(auth["continues"], state["sha"], production)
        if cprobs:
            print("\n".join(f"freeze: {x}" for x in cprobs))
            return 1
    env_setup = REPO / "scripts" / "cli" / "env_setup.yaml"
    vdir_ver = str(repo_path(spec["verifier_dir"]))
    vdigests = _verifier_digests(vdir_ver)
    rec = {"schema": SCHEMA, "written_utc": datetime.datetime.utcnow().isoformat() + "Z", "mode": mode,
           "decision": spec.get("decision"), "approved_sha": state["sha"], "approved_ref": spec["approved_ref"],
           "approved_remote": spec["approved_remote"], "env_setup_sha256": sha256_file(env_setup),
           "env_setup_redacted_sha256": rp.redacted_sha256(env_setup), "images": {},
           "verifier": {"dir": vdir_ver, "digests": vdigests},
           "budget": {"cap_node_hours": spec.get("cap_node_hours", 1100), "retry_allowance": spec.get("retry_allowance", 0.15),
                      "rates_node_hours_per_unit": spec.get("rates_node_hours_per_unit", {}),
                      "ledger": str(Path(out).with_name(Path(out).stem + "_ledger.jsonl"))},
           "approved_resources": spec.get("approved_resources", {}), "campaigns": {},
           "accepted_shas": spec.get("accepted_shas") or {},
           "require_tracking_bound": spec.get("require_tracking_bound", True),          # literal booleans (flag_problems)
           "require_tracking_release": spec.get("require_tracking_release", False),
           "require_release_rehash": bool(production),
           "tracking_reference_runs": {k: [int(v[0]), int(v[1])] for k, v in (spec.get("tracking_reference_runs") or {}).items()},
           "authorization": {k: auth.get(k) for k in ("approved_sha", "authorized_by", "date", "purpose")} if auth else None,
           "authorization_sha256": auth_sha if authorization else None,
           "approved_decision_records": {os.path.realpath(k): h for k, h in (spec.get("approved_decision_records") or {}).items()},
           "frozen_tracking_sample": spec.get("frozen_tracking_sample") or {},
           "tracking_p5_rule": spec.get("tracking_p5_rule") or {}}
    if old:
        rec["authorization"]["continues"] = auth["continues"]
        rec["continues"] = [auth["continues"], *(old.get("continues") or [])]
        rec["budget"]["earlier_ledgers"] = [old["budget"]["ledger"], *(old["budget"].get("earlier_ledgers") or [])]
    problems = []
    if production:
        problems += [f"production staging root: rehearsal-only setting {x} refused" for x in rehearsal_relaxations(spec)]
    problems += verifier_authorization_problems(auth, vdir_ver, vdigests)
    cfg_paths = [str(repo_path(c).resolve()) for cs in spec["campaigns"].values()   # as the loop below resolves them
                 for c in cs["configs"].values()]
    rec["launch_spec"], sprobs = spec_binding_problems(auth, spec_path, cfg_paths, sha256=spec_sha)
    problems += sprobs
    import math
    for cname in spec["campaigns"]:
        rates = (spec.get("rates_node_hours_per_unit") or {}).get(cname) or {}
        for st_ in STAGES + ["verify"]:
            v = rates.get(st_)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v <= 0:
                problems.append(f"rate {cname}/{st_} = {v!r}: every stage needs a finite positive measured rate")
    for cname, cs in spec["campaigns"].items():
        cr = {"stages": {}}
        for stage in STAGES:
            p = repo_path(cs["configs"][stage]).resolve()
            raw_bytes, cfg_sha = read_once(p)       # the config parsed is the config hashed
            raw = yaml.safe_load(raw_bytes)
            eff = _effective_config(p)
            if sha256_file(p) != cfg_sha:
                problems.append(f"{p}: changed while it was frozen")
            if eff.get("stage") != stage or eff.get("campaign") != cname:
                problems.append(f"{p}: stage/campaign {eff.get('stage')}/{eff.get('campaign')} != {stage}/{cname}")
            import cli_utils
            container, _ = cli_utils.resolve_stage_container(eff, stage)
            tarball = driver_tarball(raw, stage)       # what the driver loads (Codex re-review finding 6)
            cr["stages"][stage] = {"config": str(p), "config_sha256": cfg_sha,
                                   "effective_config_sha256": rp.effective_config_sha256(eff),
                                   "container": container, "tarball": tarball}
            if container in rec["images"] and rec["images"][container]["tarball"] != tarball:
                problems.append(f"{container}: archive {tarball} of {cname}/{stage} differs from the archive "
                                f"{rec['images'][container]['tarball']} another stage loads for the same image")
            if container not in rec["images"]:
                iid = rp.image_id(container)
                want = (spec.get("required_image_ids") or {}).get(container)
                if not iid or len(iid) != 64:
                    problems.append(f"{container}: full image id unknown ({iid})")
                if want is None or iid != want:
                    problems.append(f"{container}: image id {iid} is not the required {want} (spec required_image_ids)")
                rec["images"][container] = {"id": iid, "tarball": tarball, "tarball_sha256": _tarball_sha256(tarball),
                                            "registry_digest": (spec.get("registry_digests") or {}).get(container)}
            vdir = Path(cli_utils.get_version_directory(eff))
            cr.setdefault("version_dir", str(vdir))
            if str(vdir) != cr["version_dir"]:
                problems.append(f"{p}: version dir {vdir} != {cr['version_dir']}")
            if stage == "digitization":
                cr["n_runs"] = int(raw["job_config"]["n_runs"])
                # v23 seed settings (per campaign): bound here and compared with each run's read-back
                cr["stages"][stage]["seed_settings"] = seed_settings.frozen_settings(eff)
                problems += seed_settings_problems(str(p), eff, (spec.get("required_seed_settings") or {}).get(cname))
            if stage == "pandora_reco":
                cr["stages"][stage][CALO_RESET_KEY] = eff.get(CALO_RESET_KEY)
                if TRACK_CUT_KEY in ((spec.get("required_pandora_settings") or {}).get(cname) or {}):
                    cr["stages"][stage][TRACK_CUT_KEY] = eff.get(TRACK_CUT_KEY)
                cr["stages"][stage][WINDOW_KEY] = eff.get(WINDOW_KEY)
                problems += pandora_settings_problems(str(p), eff, (spec.get("required_pandora_settings") or {}).get(cname))
            if stage == "reco_tables":
                cr["truth_tables"] = dict(raw.get("truth_tables") or {})
            if stage == "package_parquet":
                bases = {os.path.realpath(str(b)) for c_ in (raw, eff) for b in (c_.get("output_base_dir"),
                         (c_.get("common") or {}).get("output_base_dir")) if b}     # raw and with site defaults
                if any(c_.get(k) for c_ in (raw, eff) for k in ("parquet_dir", "runs_dir")) or len(bases) > 1:
                    problems.append(f"{p}: outputs must stay in the version dir (no parquet_dir / runs_dir, one output_base_dir)")
                cr["run_size"] = int(raw["run_size"])
                cr["chunk_size"] = int(raw["chunk_size"])
                cr["release_events"] = int(raw["release_events"])
                cr["objects"] = list(raw["objects"])
                cr["prefix"] = f"{raw['campaign']}.{raw['dataset']}.{raw['version']}"
                cr["package_flags"] = {k: raw.get(k) for k in ("track_covariance", "remap_particle_ids", "vertex_links",
                                                                "sim_input_name")}
                cr["package_flags"]["truth_completion_base"] = (raw.get("truth_completion") or {}).get("base_dir")
        if cr["n_runs"] * cr["run_size"] < cr["release_events"]:
            problems.append(f"{cname}: {cr['n_runs']} runs x {cr['run_size']} < release {cr['release_events']}")
        cr["parent_names"] = list(cs.get("parents", [SIM_INPUT]))
        cr["carried_objects"] = list(cs.get("carried", []))
        # rehearsal only: a subset of the units (production specs leave unit_ranges out)
        cr["unit_ranges"] = {k: [int(v[0]), int(v[1])] for k, v in (cs.get("unit_ranges") or {}).items()}
        cr["require_protected_parents"] = cs.get("require_protected_parents", True)    # literal (flag_problems)
        cr["require_input_digests"] = bool(production)
        cr["parent_sources"] = dict(cs.get("parent_sources") or {})
        runs_needed = set(units_of(cr, "digitization"))
        for i in units_of(cr, "package_parquet"):
            runs_needed |= {c["run"] for c in contributors(i, cr["chunk_size"], cr["release_events"], cr["run_size"])}
        cr["parents"] = _parents(cr, cr["parent_names"], sorted(runs_needed))
        cr["carried"] = _carried(cr, cr["carried_objects"])
        for r, ps in cr["parents"].items():
            for name, e in ps.items():
                if "error" in e:
                    problems.append(f"{cname} run {r} {name}: {e['error']}")
                elif cr["require_protected_parents"] and any(f["writable"] for f in e["files"].values()):
                    problems.append(f"{cname} run {r} {name}: parent terminal is writable (a write bit is set; not protected)")
        problems += parent_source_problems(cname, cs, cr, required=production)
        for obj, fs in cr["carried"].items():
            if not fs:
                problems.append(f"{cname}: no carried {obj} shards")
            if production:      # v23 carries nothing; a production carry would need a tiling check of its shards
                problems.append(f"{cname}: carried {obj}: a production freeze carries no objects")
            if cr["require_protected_parents"] and any(f["writable"] for f in fs.values()):
                problems.append(f"{cname}: a carried {obj} shard is writable (not protected)")
        if production:
            problems += staging_marker_problems(cname, cr)
        cr["truth_base"], tprobs = _truth_base(cs, cr["require_protected_parents"])
        problems += [f"{cname}: {x}" for x in tprobs]
        if cr["truth_base"]:
            if cr["truth_base"]["object"] not in cr["objects"]:
                problems.append(f"{cname}: truth_base object {cr['truth_base']['object']} is not a packaged object")
            tc = cr["package_flags"].get("truth_completion_base")
            if not tc or os.path.realpath(tc) != os.path.realpath(cr["truth_base"]["dir"]):
                problems.append(f"{cname}: the packager's truth_completion.base_dir {tc} is not the frozen truth_base")
        elif cr["package_flags"].get("truth_completion_base"):
            problems.append(f"{cname}: the packager completes truth from a base the spec does not freeze (truth_base)")
        problems += [f"{cname}: {x}" for x in truth_tables_problems(cr)]
        cr["verification_dir"] = str(cs.get("verification_dir") or Path(cr["version_dir"]) / "verification")
        cr["verify"] = dict(cs.get("verify") or {})
        if not cr["verify"].get("particles_contract"):
            problems.append(f"{cname}: verify.particles_contract missing (the verifier's truth contract)")
        if rec["require_tracking_bound"] and not (rec["frozen_tracking_sample"] or {}).get(cname):
            problems.append(f"{cname}: frozen_tracking_sample missing (P5 run list)")
        if rec["require_tracking_bound"] and rec["tracking_p5_rule"].get(cname) not in P5_RULES:
            problems.append(f"{cname}: tracking_p5_rule {rec['tracking_p5_rule'].get(cname)!r} is not one of {P5_RULES} "
                            "(the verifier's P5 rule for this campaign)")
        cr["expected_units"] = {s: [units_of(cr, s)[0], units_of(cr, s)[-1], len(units_of(cr, s))] for s in STAGES}
        rec["campaigns"][cname] = cr
        ea, eprobs = ext_spec_problems(spec, cname, cr)
        problems += eprobs
        if ea is not None:
            rec.setdefault(EXT_KEY, {})[cname] = ea
        if rec["require_tracking_bound"]:
            tref, tprobs2 = freeze_tracking_reference(spec, cname, (rec["frozen_tracking_sample"] or {}).get(cname) or [])
            problems += tprobs2
            rec.setdefault("tracking_reference", {})[cname] = tref
    rec["reference_manifest"], mprobs = reference_manifest_record(rec, spec, reference_manifest, production)
    rec["input_manifest"], iprobs = apply_input_manifest(rec, input_manifest, production)
    problems += mprobs + iprobs
    if old:
        problems += continuation_problems(rec, old)
    actual = production_destinations(rec["campaigns"].values(), (rec.get("budget") or {}).get("ledger"), out)
    if actual and mode == "rehearsal":
        problems.append(f"destination {actual[0]} lies under a production root: a rehearsal freeze is refused")
    if mode == "production":
        problems += [f"production record: {x}" for x in production_record_problems(rec)]
    if problems:
        print("\n".join(problems))
        print(f"freeze: {len(problems)} problem(s); nothing written")
        return 1
    if dry_run:
        print(f"freeze (dry run, authorization purpose 'dry_run'): no problems; nothing written (mode {mode})")
        return 0
    rec["digest"] = record_digest(rec)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o440)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(f"froze {out}: mode {mode}, sha {state['sha']}, digest {rec['digest']}")
    return 0


def launch_spec_problems(rec: dict) -> list[str]:
    """A production record states the policy of the spec it was frozen from (spec read once, sha256 as recorded)."""
    ls = rec.get("launch_spec") or {}
    try:
        raw, sha = read_once(ls.get("path", ""))
    except OSError as e:
        return [f"launch spec {ls.get('path')}: {e}"]
    if sha != ls.get("sha256"):
        return [f"launch spec {ls.get('path')} changed since freezing (sha256)"]
    spec = yaml.safe_load(raw) or {}
    probs = []
    for k, default in POLICY_FLAGS.items():
        if spec.get(k, default) is not rec.get(k):
            probs.append(f"{k}: the record says {rec.get(k)!r}, its launch spec {spec.get(k, default)!r}")
    for k in ("frozen_tracking_sample", "tracking_p5_rule", "approved_resources"):
        if (spec.get(k) or {}) != (rec.get(k) or {}):
            probs.append(f"{k}: the record differs from its launch spec")
    if {c: list(v) for c, v in (spec.get("tracking_reference_runs") or {}).items()} != (rec.get("tracking_reference_runs") or {}):
        probs.append("tracking_reference_runs: the record differs from its launch spec")
    if spec.get("cap_node_hours", 1100) != (rec.get("budget") or {}).get("cap_node_hours"):
        probs.append("cap_node_hours: the record differs from its launch spec")
    if sorted(spec.get("campaigns") or {}) != sorted(rec.get("campaigns") or {}):
        probs.append("campaigns: the record differs from its launch spec")
    for cname in sorted(set(spec.get(EXT_KEY) or {}) | set(rec.get(EXT_KEY) or {})):
        cr_ = (rec.get("campaigns") or {}).get(cname)
        want_ea = ext_spec_problems(spec, cname, cr_)[0] if cr_ else None
        if want_ea != (rec.get(EXT_KEY) or {}).get(cname):
            probs.append(f"{EXT_KEY}[{cname}]: the record differs from its launch spec")
    for cname, cs in (spec.get("campaigns") or {}).items():
        cr = (rec.get("campaigns") or {}).get(cname) or {}
        if list(cs.get("parents", [SIM_INPUT])) != cr.get("parent_names") or list(cs.get("carried", [])) != cr.get("carried_objects"):
            probs.append(f"{cname}: parents or carried objects differ from the launch spec")
        if dict(cs.get("verify") or {}) != cr.get("verify"):
            probs.append(f"{cname}: verify settings differ from the launch spec")
    return probs


def check(rec: dict, images: bool = True) -> list[str]:
    """Live identity against the frozen record (run before every dispatch and release step)."""
    probs = list(production_record_problems(rec))
    state = rp.git_state(REPO)
    err = rp.pushed_commit_error(state, rec["approved_sha"], rec["approved_remote"], rec["approved_ref"])
    if err:
        probs.append(f"code: {err}")
    env_setup = REPO / "scripts" / "cli" / "env_setup.yaml"
    if sha256_file(env_setup) != rec["env_setup_sha256"]:
        probs.append("env_setup.yaml changed since freezing")
    try:
        if _verifier_digests(rec["verifier"]["dir"]) != rec["verifier"]["digests"]:
            probs.append("verifier files changed since freezing")
        probs += verifier_tree_problems(rec["verifier"]["dir"])
    except OSError as e:
        probs.append(f"verifier digests: {e}")
    if is_production_record(rec):
        probs += launch_spec_problems(rec)
    for cname, cr in rec["campaigns"].items():
        for stage, s in cr["stages"].items():
            p = Path(s["config"])
            if not p.exists() or sha256_file(p) != s["config_sha256"]:
                probs.append(f"{cname}/{stage}: config {p} changed since freezing")
                continue
            if rp.effective_config_sha256(_effective_config(p)) != s["effective_config_sha256"]:
                probs.append(f"{cname}/{stage}: effective config changed (site defaults?)")
    if images:
        for name, im in rec["images"].items():
            got = rp.image_id(name)
            if got != im["id"]:
                probs.append(f"image {name}: {got} != frozen {im['id']}")
    return probs


# ------------------------------------------------------------------------------------------------ unit state
def accepted_shas(rec: dict, stage: str) -> list[str]:
    """Code SHAs whose attempts count as accepted for a stage: the approved SHA, plus the reuse the launch record
    names explicitly (rehearsal split-SHA reuse; the production spec names none)."""
    return [rec["approved_sha"]] + list((rec.get("accepted_shas") or {}).get(stage, []))


_PROD_CACHE: dict = {}


def _is_production_cached(rec: dict) -> bool:
    key = (rec.get("digest"), rp.PRODUCTION_ROOTS)
    if rec.get("digest") is None:
        return is_production_record(rec)
    if key not in _PROD_CACHE:
        _PROD_CACHE[key] = is_production_record(rec)
    return _PROD_CACHE[key]


def unit_state(rec: dict, cr: dict, stage: str, unit: int, jobs) -> dict:
    d, stem = prov_dir(cr, stage, unit)
    paths = rp.attempt_records(d, stem)
    path, last = (paths[-1], rp.latest_record_at(paths[-1]) or {"status": "unreadable"}) if paths else (None, None)
    lock = d / f"{stem}.lock"
    st = {"unit": unit, "record": str(path) if path else None, "n_attempts": len(paths)}
    st["n_failed"] = sum(1 for p in paths if not rp.is_accepted(rp.latest_record_at(p)))
    if lock.exists():
        owner = lock_owner(lock)
        alive = lock_alive(owner, jobs)
        st["lock"] = owner
        st["state"] = "running" if alive else ("lock_undecided" if alive is None else "stale_lock")
        return st
    if last is None:
        st["state"] = "missing"
        return st
    if rp.is_accepted(last):
        fz = cr["stages"][stage]
        bad = []
        sha, digest, want_cfg = (last.get("git") or {}).get("sha"), last.get("launch_digest"), fz["effective_config_sha256"]
        if continued_attempt(rec, sha, digest):
            want_cfg = (fz.get(EARLIER_CONFIG) or {}).get(digest)
        else:
            if sha not in accepted_shas(rec, stage):
                bad.append(f"accepted on {sha}, not an approved SHA")
            if _is_production_cached(rec) and digest != rec.get("digest"):
                bad.append(f"attempt ran under launch digest {digest!r}, not this launch record")
        if not want_cfg or last.get("effective_config_sha256") != want_cfg:
            bad.append("effective config differs from the frozen one")
        im = rec["images"].get(fz["container"], {})
        if last.get("image_id") != im.get("id"):
            bad.append(f"image {last.get('image_id')} is not the frozen {im.get('id')}")
        if stage == "digitization" and fz.get("seed_settings"):
            # the values the constructed seed finder reported (digi_provenance.json), not the config file
            bad += seed_settings.readback_problems(fz["seed_settings"], last.get("container_record"))
        if stage == "pandora_reco" and CALO_RESET_KEY in fz:
            bad += pandora_record_problems(fz[CALO_RESET_KEY], last.get("container_record"), fz.get(TRACK_CUT_KEY),
                                           fz.get(WINDOW_KEY))
        st["state"] = "accepted" if not bad else "mismatch"
        if bad:
            st["why"] = bad
        st["rec"] = last
        return st
    earlier = [p for p in paths[:-1] if rp.is_accepted(rp.latest_record_at(p))]
    status = last.get("status")
    if earlier:
        # an explicit replacement of an accepted unit did not complete: blocked until the operator replaces it
        # again (COLLIDERML_REPLACE_ACCEPTED) or restores the kept generation
        st["state"], st["why"] = "replacement_incomplete", [f"{Path(earlier[-1]).name} accepted, then {status}"]
        return st
    st["state"] = "interrupted" if status in ("started", "promoting", "interrupted") else "failed"
    st["why"] = [f"{status}/{last.get('return_code')}"]
    return st


def _current(e: dict, base: Path) -> str | None:
    """Is a recorded output still in place (same terminal, size and mtime)? Reason if not."""
    p = base / e["path"]
    try:
        real = os.path.realpath(p)
        if real != e["realpath"]:
            return f"{e['path']} now resolves to {real}"
        if os.path.getsize(real) != e.get("size") or abs(os.path.getmtime(real) - e.get("mtime", -1)) > 1e-6:
            return f"{e['path']} changed (size or mtime) since its record"
    except OSError as x:
        return f"{e['path']}: {x}"
    return None


def _parent_current(cr: dict, run: int, name: str) -> list[str]:
    fz = cr["parents"].get(str(run), {}).get(name)
    if fz is None:
        return [f"run {run} {name}: not frozen"]
    p = Path(cr["version_dir"]) / "runs" / str(run) / name
    if os.path.realpath(p) != fz["realpath"]:
        return [f"run {run} {name}: link now resolves to {os.path.realpath(p)}"]
    probs = []
    real = Path(fz["realpath"])
    if real.is_dir():       # nothing added to or removed from a directory parent
        now_files = {str(x.relative_to(real)) for x in real.rglob("*") if x.is_file()}
        if now_files != set(fz["files"]):
            probs.append(f"run {run} {name}: files differ from the frozen parent inventory")
    for rel, f in fz["files"].items():
        q = real if rel == "." else real / rel
        try:
            now = stat_of(q)
        except OSError as x:
            probs.append(f"run {run} {name}/{rel}: {x}")
            continue
        if any(now[k] != f[k] for k in ("size", "mtime_ns", "inode")):
            probs.append(f"run {run} {name}/{rel}: stat differs from the frozen parent")
        # still read-only, and the Geant4 input has a frozen sha256 (the full re-hash is `rehash`)
        if cr.get("require_protected_parents") and now["writable"]:
            probs.append(f"run {run} {name}/{rel}: a write bit is set (mode {now['mode']:04o}); the parent is not protected")
        if cr.get("require_input_digests") and name == SIM_INPUT and not f.get("sha256"):
            probs.append(f"run {run} {name}: no sha256 in the launch record (freeze --input-manifest)")
    return probs


def upstream_problems(rec: dict, cr: dict, stage: str, unit: int, jobs, cache: dict) -> list[str]:
    """Barrier: every upstream unit accepted (approved SHA, frozen config and image) and its outputs in place;
    parents and carried inputs as frozen."""
    def acc(s, u):
        key = (s, u)
        if key not in cache:
            cache[key] = unit_state(rec, cr, s, u, jobs)
        return cache[key]
    runs_dir = Path(cr["version_dir"]) / "runs"
    probs = []
    g4 = SIM_INPUT in cr["parent_names"]
    if stage == "digitization":
        return _parent_current(cr, unit, SIM_INPUT) if g4 else []
    if stage in ("pandora_reco", "reco_tables"):
        up = "digitization" if stage == "pandora_reco" else "pandora_reco"
        s = acc(up, unit)
        if s["state"] != "accepted":
            return [f"{up} run {unit}: {s['state']} {s.get('why', '')}"]
        for e in s["rec"].get("outputs") or []:
            why = _current(e, runs_dir / str(unit))
            if why:
                probs.append(f"{up} run {unit}: {why}")
        if stage == "reco_tables" and g4:
            probs += _parent_current(cr, unit, SIM_INPUT)
        if stage == "reco_tables" and produced_truth(cr)[TRUTH_FULL]:
            d = acc("digitization", unit)
            if d["state"] != "accepted":
                return probs + [f"digitization run {unit}: {d['state']} {d.get('why', '')}"]
            for e in d["rec"].get("outputs") or []:
                if e.get("path", "").split("/", 1)[0] in TRUTH_ACTS_INPUTS:
                    why = _current(e, runs_dir / str(unit))
                    if why:
                        probs.append(f"digitization run {unit}: {why}")
        return probs
    # packaging: every contributing run, both upstream stages, the parents, the carried truth
    need_rt = bool(RECO_TABLE_OBJECTS & set(cr["objects"])) or any(produced_truth(cr).values())
    for c in contributors(unit, cr["chunk_size"], cr["release_events"], cr["run_size"]):
        r = c["run"]
        for up in ["digitization"] + (["reco_tables"] if need_rt else []):
            s = acc(up, r)
            if s["state"] != "accepted":
                probs.append(f"{up} run {r}: {s['state']} {s.get('why', '')}")
                continue
            for e in s["rec"].get("outputs") or []:
                why = _current(e, runs_dir / str(r))
                if why:
                    probs.append(f"{up} run {r}: {why}")
        for name in cr["parent_names"]:
            probs += _parent_current(cr, r, name)
    s0, e0 = chunk_window(unit, cr["chunk_size"], cr["release_events"])
    for obj, fs in cr["carried"].items():
        cover = [(f, m) for f, m in fs.items() if _overlaps(f, s0, e0)]
        if not cover:
            probs.append(f"carried {obj}: no frozen shard covers events {s0}-{e0}")
        for f, m in cover:
            try:
                now = stat_of(f)
            except OSError as x:
                probs.append(f"carried {Path(f).name}: {x}")
                continue
            if any(now[k] != m[k] for k in ("realpath", "size", "mtime_ns", "inode")):
                probs.append(f"carried {Path(f).name}: differs from the frozen inventory")
    tb = cr.get("truth_base")
    if tb and tb["object"] in cr["objects"]:
        cover = [(f, m) for f, m in tb["shards"].items() if _overlaps(f, s0, e0)]
        if not cover:
            probs.append(f"truth_base: no frozen shard covers events {s0}-{e0}")
        for f, m in cover:
            try:
                now = stat_of(f)
            except OSError as x:
                probs.append(f"truth_base {Path(f).name}: {x}")
                continue
            if any(now[k] != m[k] for k in ("realpath", "size", "mtime_ns", "inode")):
                probs.append(f"truth_base {Path(f).name}: differs from the frozen base")
    return probs


def _window_of(name: str):
    import re
    m = re.search(r"\.events(\d+)-(\d+)\.parquet$", name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _overlaps(path: str, s: int, e: int) -> bool:
    w = _window_of(Path(path).name)
    return bool(w) and w[0] <= e and w[1] >= s


# ------------------------------------------------------------------------------------------------ audit
# Restated from the packaging rules (independently of package_native_parquet.note_inputs): which run files a chunk
# must read for each object.
ID_OBJECTS = {"particles", "tracker_hits", "tracker_simhits", "tracks", "truth_tracks"}     # particle-id remap
COV_FILES = {"tracks": "tracksummary_ambi.root", "truth_tracks": "tracksummary_truth.root"}


def expected_chunk_inputs(rec: dict, cr: dict, unit: int, cache: dict, jobs) -> tuple[dict, list[str]]:
    """{input path: ("producer", stage, run) | ("parent", name, run) | ("carried", obj)} that the chunk must read,
    derived from the launch record (flags, objects, contributors), the accepted upstream outputs and the frozen
    parents and carried shards."""
    fl = cr.get("package_flags") or {}
    g4 = fl.get("sim_input_name") or SIM_INPUT
    runs_dir = Path(cr["version_dir"]) / "runs"
    want, probs = {}, []
    s0, e0 = chunk_window(unit, cr["chunk_size"], cr["release_events"])

    def outputs_of(stage, r, top):
        key = (stage, r)
        if key not in cache:
            cache[key] = unit_state(rec, cr, stage, r, jobs)
        u = cache[key]
        if u["state"] != "accepted":
            probs.append(f"{stage} run {r}: {u['state']}")
            return []
        return [e["path"] for e in u["rec"].get("outputs") or [] if e.get("path", "").split("/", 1)[0] == top]

    for c in contributors(unit, cr["chunk_size"], cr["release_events"], cr["run_size"]):
        r = c["run"]
        rd = runs_dir / str(r)

        def prod(stage, top):
            got = outputs_of(stage, r, top)
            if not got:
                probs.append(f"run {r}: no accepted {stage} output {top}")
            for rel in got:
                want[str(rd / rel)] = ("producer", stage, r)

        def parent(name):
            fz = cr["parents"].get(str(r), {}).get(name)
            if not fz:
                probs.append(f"run {r}: parent {name} not frozen")
                return
            for rel in fz["files"]:
                want[str(rd / name) if rel == "." else str(rd / name / rel)] = ("parent", name, r)
        tb = cr.get("truth_base") or {}
        for obj in cr["objects"]:
            if obj == tb.get("object"):
                # D8: Release 1 rows (frozen base shards, below) completed with the rows the run's native-particle
                # map adds: the native particles table, the ACTS particles.root (perigee of added rows; the packager
                # reads it for every contributing run) and the Geant4 MCParticles
                prod("digitization", "particles")
                prod("digitization", "particles.root")
                parent(g4)
                continue
            if obj == "vertices":
                prod("digitization", "performance_vertexing.root")
                if fl.get("vertex_links"):
                    prod("digitization", "vertex_track_links.csv")
                    prod("digitization", "tracker_simhits")
                    prod("digitization", "particles")
                    parent(g4)
            elif obj == TRUTH_GEN:
                # a parent link (v22 table) or, v23 PU0, the run's own table written by reco_tables
                if produced_truth(cr)[TRUTH_GEN]:
                    prod("reco_tables", TRUTH_GEN)
                else:
                    parent(TRUTH_GEN)
            elif obj == TRUTH_FULL:
                prod("reco_tables", TRUTH_FULL)
            elif obj in RECO_TABLE_OBJECTS:
                prod("reco_tables", obj)
            else:
                prod("digitization", obj)
            if fl.get("track_covariance") and obj in COV_FILES:
                prod("digitization", COV_FILES[obj])
            if fl.get("remap_particle_ids") and obj in ID_OBJECTS:
                prod("digitization", "particles")
                parent(g4)
    if "vertices" in cr["objects"] and fl.get("vertex_links"):
        for obj, fs in cr["carried"].items():
            if obj == "particles":
                for f in fs:
                    if _overlaps(f, s0, e0):
                        want[f] = ("carried", obj)
    tb = cr.get("truth_base")
    if tb and tb["object"] in cr["objects"]:
        for f, m in tb["shards"].items():
            if _overlaps(f, s0, e0):
                want["truthbase:" + m["realpath"]] = ("truth_base", f)
    return want, probs


def _parent_entry(cr, realpath: str, runs: list[int]):
    for r in runs:
        for name in cr["parent_names"]:
            fz = cr["parents"].get(str(r), {}).get(name) or {}
            for rel, f in (fz.get("files") or {}).items():
                if f["realpath"] == realpath:
                    return f
    return None


def audit_unit(rec: dict, cr: dict, stage: str, unit: int, jobs, cache: dict) -> list[str]:
    """Exact input binding of an ACCEPTED unit. The set of inputs it must have consumed is derived here (not taken
    from its record); every one must be in its record or chunk manifest, nothing else may be, and each must equal
    the accepted upstream output (sha256), the frozen parent (realpath, size, inode, mtime; the Geant4 file's
    sha256 recorded by digitization and by reco_tables must agree) or the frozen carried shard. Both ends of a
    chunk window are checked."""
    st = unit_state(rec, cr, stage, unit, jobs)
    if st["state"] != "accepted":
        return [f"{stage} {unit}: not accepted ({st['state']})"]
    me = st["rec"]
    runs_dir = Path(cr["version_dir"]) / "runs"

    def up(s_, u):
        key = (s_, u)
        if key not in cache:
            cache[key] = unit_state(rec, cr, s_, u, jobs)
        return cache[key]

    def producer_entry(realpath, r, stages):
        for s_ in stages:
            u = up(s_, r)
            if u["state"] == "accepted":
                e = next((e for e in u["rec"].get("outputs") or [] if e.get("realpath") == realpath), None)
                if e:
                    return e, s_
        return None, None

    probs = []
    if stage in RUN_STAGES:
        rd = runs_dir / str(unit)
        got = {e.get("path"): e for e in me.get("inputs") or [] if e.get("path")}
        if any(e.get("missing") for e in me.get("inputs") or []):
            probs.append(f"{stage} run {unit}: a declared input was missing at record time")
        want = {}
        if stage == "digitization":
            want[SIM_INPUT] = "parent"
        elif stage == "pandora_reco":
            want["sim_with_tracks.root"] = "digitization"
        else:
            u = up("pandora_reco", unit)
            parts = [e["path"] for e in (u.get("rec") or {}).get("outputs") or []
                     if e.get("path", "").startswith("reco_parts/") or e.get("path") == "reco_edm4hep.root"]
            if not parts:
                probs.append(f"reco_tables run {unit}: no accepted Pandora outputs")
            want.update({p_: "pandora_reco" for p_ in parts})
            want[SIM_INPUT] = "parent"
            if produced_truth(cr)[TRUTH_FULL]:
                # the truth table takes perigee_d0/z0 and vertex_primary from the run's ACTS particle outputs
                d = up("digitization", unit)
                acts = [e["path"] for e in (d.get("rec") or {}).get("outputs") or []
                        if e.get("path", "").split("/", 1)[0] in TRUTH_ACTS_INPUTS]
                if {a_.split("/", 1)[0] for a_ in acts} != set(TRUTH_ACTS_INPUTS):
                    probs.append(f"reco_tables run {unit}: no accepted digitization outputs {TRUTH_ACTS_INPUTS}")
                want.update({p_: "digitization" for p_ in acts})
        if set(got) != set(want):
            probs.append(f"{stage} run {unit}: inputs {sorted(set(got) ^ set(want))[:4]} differ from the required set")
        for path, kind in want.items():
            e = got.get(path)
            if e is None:
                continue
            if not e.get("sha256"):
                probs.append(f"{stage} run {unit}: input {path} not hashed")
                continue
            if kind == "parent":
                f = _parent_entry(cr, e.get("realpath"), [unit])
                if f is None or e.get("size") != f["size"]:
                    probs.append(f"{stage} run {unit}: {path} is not the frozen parent")
                elif f.get("sha256") and e["sha256"] != f["sha256"]:
                    probs.append(f"{stage} run {unit}: {path} read with another sha256 than the frozen input")
                other = up("reco_tables" if stage == "digitization" else "digitization", unit)
                for oe in (other.get("rec") or {}).get("inputs") or []:
                    if oe.get("path") == SIM_INPUT and oe.get("sha256") and oe["sha256"] != e["sha256"]:
                        probs.append(f"run {unit}: the Geant4 input hashed differently by digitization and reco_tables")
                continue
            pe, who = producer_entry(e.get("realpath"), unit, [kind])
            if pe is not None and pe.get("path") != path:
                pe = None
            if pe is None:
                probs.append(f"{stage} run {unit}: input {path} has no accepted {kind} producer")
            elif pe.get("sha256") != e["sha256"]:
                probs.append(f"{stage} run {unit}: input {path} differs from the accepted {who} output")
        return probs
    man = me.get("container_record") or {}
    inputs = dict(man.get("inputs") or {})
    tb = cr.get("truth_base") or {}
    base_real = {m["realpath"]: (f, m) for f, m in (tb.get("shards") or {}).items()}
    for k in list(inputs):        # the packager may name a base shard by any path: bind it by its terminal
        r_ = (inputs[k] or {}).get("realpath") or os.path.realpath(k)
        if r_ in base_real:
            inputs["truthbase:" + r_] = inputs.pop(k)
    s0, e0 = chunk_window(unit, cr["chunk_size"], cr["release_events"])
    if (man.get("start_event"), man.get("end_event")) != (s0, e0):
        probs.append(f"chunk {unit}: manifest window {man.get('start_event')}-{man.get('end_event')} != {s0}-{e0}")
    want, wprobs = expected_chunk_inputs(rec, cr, unit, cache, jobs)
    probs += [f"chunk {unit}: {x}" for x in wprobs]
    missing, extra = sorted(set(want) - set(inputs)), sorted(set(inputs) - set(want))
    if missing:
        probs.append(f"chunk {unit}: {len(missing)} required input(s) not in the manifest, e.g. {missing[0]}")
    if extra:
        probs.append(f"chunk {unit}: {len(extra)} manifest input(s) outside the required set, e.g. {extra[0]}")
    carried_index = {f: m for o in cr["carried"].values() for f, m in o.items()}
    for path in sorted(set(want) & set(inputs)):
        meta, kind = inputs[path], want[path]
        real = meta.get("realpath")
        if kind[0] == "truth_base":
            m = tb["shards"][kind[1]]
            if real != m["realpath"] or meta.get("size") != m["size"] or meta.get("inode") != m["inode"] or \
                    meta.get("sha256") != m["sha256"]:
                probs.append(f"chunk {unit}: truth base {Path(kind[1]).name} differs from the frozen base (sha256)")
        elif kind[0] == "carried":
            m = carried_index[path]
            if real != m["realpath"] or meta.get("size") != m["size"] or meta.get("inode") != m["inode"]:
                probs.append(f"chunk {unit}: carried {Path(path).name} differs from the frozen inventory")
        elif kind[0] == "parent":
            f = _parent_entry(cr, real, [kind[2]])
            if f is None or any(meta.get(k) != f[k] for k in ("size", "inode", "mtime_ns")) or \
                    ("sha256" in f and (kind[1] != SIM_INPUT or "sha256" in meta) and meta.get("sha256") != f["sha256"]):
                # the packager stats the Geant4 file; digitization and reco_tables compare its bytes with the frozen sha256
                probs.append(f"chunk {unit}: parent {path} differs from the frozen parent")
        else:
            pe, who = producer_entry(real, kind[2], [kind[1]])
            base_r = runs_dir / str(kind[2])
            rel = str(Path(path).relative_to(base_r)) if Path(path).is_relative_to(base_r) else None
            if pe is not None and pe.get("path") != rel:
                pe = None                       # the metadata is another output of the producer (e.g. truth_tracks for tracks)
            if pe is None:
                probs.append(f"chunk {unit}: input {path} is not that output of the accepted {kind[1]} run {kind[2]}")
            elif not meta.get("sha256") or pe.get("sha256") != meta["sha256"]:
                probs.append(f"chunk {unit}: input {path} differs from the accepted {who} output")
    return probs


# ------------------------------------------------------------------------------------------------ reconcile
def _job_running(jid: str) -> bool | None:
    try:
        out = subprocess.run(["squeue", "-h", "-j", str(jid).split("_")[0], "-o", "%T"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0 and "Invalid job id" not in out.stderr:
        return None
    return bool(out.stdout.strip())


def _stage_processes(version_dir: Path, unit: int) -> list[str]:
    """Processes on this node that still work on this unit of this version (a container child that outlived its
    run_stage wrapper): any command line naming the version directory and the unit."""
    try:
        out = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ["ps failed"]
    pat = (f"--run-list {unit}", f"--chunk-index {unit}", f"--output-subdir {unit}", f"/{unit}.a")
    return [l for l in out.splitlines() if str(version_dir) in l and any(p_ in l for p_ in pat) and "v23_control" not in l]


def reconcile(rec: dict, cname: str, apply: bool, purge_failed: bool) -> int:
    """Recovery of interrupted attempts, serialized with every writer (Codex re-review finding 4): with --apply the
    whole pass runs inside the version's control lock (rp.ControlLock), which run_stage holds while it takes a unit
    lock and the finalizer while it freezes, so no unit lock can be taken, and no temporary file created by a new
    attempt, while locks are reclaimed and files removed. A lock is reclaimed only when its owner job is no longer
    in Slurm (asked again right before the reclaim) or, inside a live job on the owner's node, when the owner pid is
    gone AND no process of that unit is left; the lock is re-read and must be byte-identical to the one judged
    stale, then unlinked (no rename-and-restore). Temporary files are removed only for units that hold no lock at
    action time. An interrupted promotion (journal "started", no lock) is rolled back to the previous complete
    generation. --purge-failed deletes failed attempt directories of every stage (<unit>.a<K>), never one that
    keeps a replaced generation while the unit has no newer accepted attempt; other entries are reported."""
    cr = camp(rec, cname)
    v = Path(cr["version_dir"])
    ctl = None
    if apply:
        ctl = rp.ControlLock(v, "v23_control reconcile", timeout_s=float(os.environ.get("COLLIDERML_RECONCILE_WAIT_S", "60")))
        if not ctl.acquire():
            owner = ctl.path.read_text(errors="replace")[:300] if ctl.path.exists() else "gone"
            print(f"undecided {ctl.path} held ({owner}); another reconcile, a finalizer or a writer holds it, or its "
                  "holder died (remove by hand only after checking the owner)")
            return 1
    try:
        return _reconcile(rec, cr, cname, v, apply, purge_failed)
    finally:
        if ctl is not None:
            ctl.release()


def _reconcile(rec, cr, cname, v, apply, purge_failed) -> int:
    jobs = live_jobs()
    actions, undecided, held, info = [], [], set(), []
    for stage in STAGES:
        for u in units_of(cr, stage):
            d, stem = prov_dir(cr, stage, u)
            lock = d / f"{stem}.lock"
            path, last = rp.latest_record(d, stem)
            if lock.exists():
                text = lock.read_text(errors="replace")
                owner = lock_owner(lock)
                alive = lock_alive(owner, jobs)
                if alive is not False:
                    held.add((stage, u))
                    if alive is None:
                        undecided.append(f"{lock}: owner {owner} cannot be checked from here")
                    continue
                actions.append(("unlock", lock, path, last, text, owner, stage, u))
            elif last and last.get("status") in ("started", "promoting"):
                actions.append(("interrupt", None, path, last, None, None, stage, u))
    for j in sorted(glob.glob(str(v / ".attempts" / "*" / "*.a*" / rp.JOURNAL))):
        ad = Path(j).parent
        stage = ad.parent.name
        if not re.fullmatch(r"\d+\.a\d+", ad.name) or stage not in STAGES:
            undecided.append(f"{j}: journal outside a <unit>.a<K> attempt directory; kept")
            continue
        if (rp.read_journal(ad) or {}).get("state") == "started":
            u, k = (int(x) for x in ad.name.split(".a"))
            if (stage, u) in held:
                continue                    # its writer still runs
            actions.append(("rollback", ad, None, None, None, None, stage, u))
    for tmp in glob.glob(str(v / "parquet" / "*" / "*" / ".*.tmp")):
        w = _window_of(Path(tmp).name.rsplit(".", 2)[0].lstrip("."))
        if w is not None and ("package_parquet", w[0] // cr["chunk_size"]) not in held:
            actions.append(("tmp", Path(tmp), None, None, None, None, "package_parquet", w[0] // cr["chunk_size"]))
    for tmp in glob.glob(str(v / "geometry" / "*" / ".*.tmp")):     # the geometry table is written by chunk 0
        if ("package_parquet", 0) not in held:
            actions.append(("tmp", Path(tmp), None, None, None, None, "package_parquet", 0))
    for tmp in glob.glob(str(v / "runs" / "*" / "provenance" / ".*.tmp")):
        u = int(Path(tmp).parts[-3])
        if not any((st_, u) in held for st_ in RUN_STAGES):
            actions.append(("tmp", Path(tmp), None, None, None, None, None, u))
    for tmp in glob.glob(str(v / "provenance" / "*" / ".*.tmp")):
        if not any(st_ == "package_parquet" for st_, _ in held):
            actions.append(("tmp", Path(tmp), None, None, None, None, None, None))
    if (v / rp.FREEZE).exists() and not (v / rp.MARKER).exists():
        undecided.append(f"{v / rp.FREEZE} exists without a finalization marker: a finalizer or release step holds the "
                         f"version or was killed ({(v / rp.FREEZE).read_text(errors='replace').strip()[:160]}); remove it "
                         "by hand only after checking that no such process runs")
    if purge_failed:
        for ad in sorted(glob.glob(str(v / ".attempts" / "*" / "*"))):
            stage = Path(ad).parent.name
            name = Path(ad).name
            if stage not in STAGES or not re.fullmatch(r"\d+\.a\d+", name):
                info.append(f"{ad}: not a <unit>.a<K> attempt directory of a stage (e.g. an earlier packaging "
                            "backup events<A>-<B>.<token>); kept, never purged")
                continue
            u, k = (int(x) for x in name.split(".a"))
            if u not in units_of(cr, stage):
                info.append(f"{ad}: unit {u} is not an expected unit of {stage}; kept")
                continue
            d, stem = prov_dir(cr, stage, u)
            recf = d / f"{stem}_attempt{k}.json"
            r_ = rp.latest_record_at(recf) or {}
            if (d / f"{stem}.lock").exists() or rp.is_accepted(r_):
                continue
            if (rp.read_journal(ad) or {}).get("state") == "started":
                continue                        # rolled back first (this pass or the next)
            if (Path(ad) / "replaced").exists():
                later = [p_ for p_ in rp.attempt_records(d, stem) if int(p_.stem.rsplit("attempt", 1)[1]) > k]
                if not any(rp.is_accepted(rp.latest_record_at(p_)) for p_ in later):
                    undecided.append(f"{ad}: keeps the replaced generation of {stage} {u}; not purged")
                    continue
            actions.append(("purge", Path(ad), recf, r_, None, None, stage, u))
    now = datetime.datetime.utcnow().isoformat() + "Z"
    done = 0
    order = {"unlock": 0, "interrupt": 1, "rollback": 2, "tmp": 3, "purge": 4}
    for kind, p_, recp, last, text, owner, stage, u in sorted(actions, key=lambda x: order[x[0]]):
        print(f"{'do' if apply else 'would'} {kind} {p_ or recp}")
        if not apply:
            continue
        if kind == "unlock":
            jid = owner.get("slurm_job_id")
            if jid and _job_running(jid) is not False and not (owner.get("host") == socket.gethostname()):
                undecided.append(f"{p_}: job {jid} is running (re-queried); kept"); continue
            if owner.get("host") == socket.gethostname():
                left = _stage_processes(v, u)
                if left:
                    undecided.append(f"{p_}: processes of unit {u} still run: {left[:2]}"); continue
            try:
                if p_.read_text(errors="replace") != text:
                    undecided.append(f"{p_}: changed owner during reconcile; kept"); continue
            except FileNotFoundError:
                continue
            cur = rp.latest_record_at(recp) if recp else None
            if recp is not None and cur and cur.get("status") in ("started", "promoting"):
                rp.set_status(recp, "interrupted", reconciled_utc=now,
                              reconciled_reason="owner job ended without a final record"
                              + ("; promotion was in progress: rolled back from its journal"
                                 if cur.get("status") == "promoting" else ""))
            p_.unlink()
        elif kind == "interrupt":
            cur = rp.latest_record_at(recp)
            d, stem = prov_dir(cr, stage, u)
            if cur and cur.get("status") in ("started", "promoting") and not (d / f"{stem}.lock").exists():
                rp.set_status(recp, "interrupted", reconciled_utc=now, reconciled_reason="started record without a lock")
        elif kind == "rollback":
            d, stem = prov_dir(cr, stage, u)
            if (d / f"{stem}.lock").exists():
                undecided.append(f"{p_}: its unit is locked now; not rolled back"); continue
            k = int(p_.name.split(".a")[1])
            recf = d / f"{stem}_attempt{k}.json"
            cur = rp.latest_record_at(recf)
            if rp.is_accepted(cur):
                # killed after the accepted record and before the journal was closed: the generation is complete
                attempt_isolation.complete_journal(p_)
                info.append(f"{p_}: record accepted; journal closed, nothing rolled back")
                continue
            did = attempt_isolation.rollback(p_)
            if cur and cur.get("status") in ("started", "promoting", "complete", "incomplete"):
                rp.set_status(recf, "interrupted", reconciled_utc=now,
                              reconciled_reason=f"interrupted promotion rolled back: {did}")
        elif kind == "tmp":
            if stage is not None and u is not None:          # the unit's lock is re-checked at action time
                d_, stem_ = prov_dir(cr, stage, u)
                if (d_ / f"{stem_}.lock").exists():
                    undecided.append(f"{p_}: its unit is locked now; kept"); continue
            elif p_.parent.name == "provenance" and any((p_.parent / f"{st_}.lock").exists() for st_ in RUN_STAGES):
                undecided.append(f"{p_}: a stage of its run is locked now; kept"); continue
            elif p_.parent.parent.name == "provenance" and list(p_.parent.glob("*.lock")):
                undecided.append(f"{p_}: a chunk is locked now; kept"); continue
            p_.unlink(missing_ok=True)
        elif kind == "purge":
            attempt_isolation.purge(p_)
        done += 1
    for x in info:
        print(f"info {x}")
    for x in undecided:
        print(f"undecided {x}")
    print(f"reconcile {cname}: {len(actions)} action(s){'' if apply else ' (dry run)'}, {done} done, {len(undecided)} undecided")
    return 1 if undecided else 0


# ------------------------------------------------------------------------------------------------ verification units
def _verification_paths(cr: dict, i: int) -> tuple[Path, Path, Path]:
    vd = Path(cr.get("verification_dir") or Path(cr["version_dir"]) / "verification")
    return vd / f"chunk{i}.json", vd / f"chunk{i}.summary.json", vd / f"chunk{i}.log"


def result_invariant_problems(doc: dict, need_units: bool = False) -> list[str]:
    """`pass` of every result equals (examined == expected, failed == 0, skipped == 0) and all_pass their
    conjunction; need_units: a passing result examined something."""
    results = doc.get("results")
    if not isinstance(results, list) or not results:
        return ["the report has no results"]
    probs = []
    for r in results:
        name = r.get("check") if isinstance(r, dict) else None
        if not isinstance(r, dict) or not name:
            probs.append("a result without a check name")
            continue
        n = [r.get(k) for k in ("expected", "examined", "failed", "skipped")]
        if any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in n):
            probs.append(f"{name}: expected/examined/failed/skipped counts missing or malformed")
            continue
        ok = n[0] == n[1] and n[2] == 0 and n[3] == 0
        if r.get("pass") is not ok:
            probs.append(f"{name}: pass = {r.get('pass')!r} contradicts its counts (expected {n[0]}, examined {n[1]}, "
                         f"failed {n[2]}, skipped {n[3]})")
        if need_units and r.get("pass") is True and n[0] <= 0:
            probs.append(f"{name}: passes without having examined anything")
    if doc.get("all_pass") is not all(isinstance(r, dict) and r.get("pass") is True for r in results):
        probs.append("all_pass contradicts the results")
    return probs


def p5_evidence_problems(r0: dict, rule: str | None) -> list[str]:
    """Every conclusive P5 bin is listed and meets the rule (production: lower > -0.002; no_significant_loss:
    upper >= 0)."""
    info = r0.get("info") or {}
    bins = (info.get("gate_info") or {}).get("p5_conclusive")
    n = info.get("n_conclusive_p5_bins")
    if not isinstance(bins, list) or not bins or n != len(bins):
        return [f"conclusive P5 bins: {n!r} counted, {len(bins) if isinstance(bins, list) else 'no'} bin result(s) in the report"]
    probs = [] if len({str((b or {}).get("bin")) for b in bins}) == len(bins) else ["a conclusive P5 bin is listed twice"]
    for b in bins:
        lo, up = (b or {}).get("lower"), (b or {}).get("upper")
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (lo, up)) \
                or not lo <= up or not (b or {}).get("bin"):
            probs.append(f"P5 bin {(b or {}).get('bin')!r} without a label or finite, ordered bounds")
        elif rule == "production" and not lo > -0.002:
            probs.append(f"P5 bin {b.get('bin')!r}: lower bound {lo} fails the production rule")
        elif rule == "no_significant_loss" and not up >= 0:
            probs.append(f"P5 bin {b.get('bin')!r}: upper bound {up} is a significant loss")
    return probs[:5]


def verification_report_problems(rec: dict, cr: dict, i: int, doc: dict, produced_sha: dict,
                                 geometry: dict | None = None) -> list[str]:
    """A chunk report is current and binding only if: all checks pass, among them every mandatory check and the
    verifier's own coverage check; it was written by the frozen verifier for this launch record, prefix, chunk and
    window; its objects and carried objects are exactly the frozen ones; its contracts directory is the frozen
    verifier's and the contract hashes equal the frozen ones; the approved resources are the frozen ones (when the
    campaign has Pandora objects); its summary hash is recorded; the shards it read are exactly the chunk's
    produced shards (with the bytes of the accepted chunk manifest) and the frozen carried shards of the window."""
    probs = []
    meta = doc.get("meta") or {}
    cmd = meta.get("cmd") or {}
    w = list(chunk_window(i, cr["chunk_size"], cr["release_events"]))
    if not doc.get("all_pass"):
        probs.append("checks failed")
    probs += result_invariant_problems(doc)
    res = {r.get("check"): r for r in doc.get("results") or [] if isinstance(r, dict)}
    mand = {"chunk_view", "inventory", "event_identity", "schema", "links", "coverage"}
    objs = set(cr["objects"])
    if objs & {"tracks", "truth_tracks"}:
        mand |= {"shared_hits", "track_numeric_d6"}
    if objs & {"tracker_hits", "tracker_simhits"}:
        mand |= {"tracker_columns"} | ({"tracker_surfaces"} if 0 in units_of(cr, "package_parquet") else set())
    if "vertices" in objs:
        mand |= {"vertices_content", "vertex_links_vs_source", "vertex_link_event_coverage", "vertices_vs_ntuple",
                 "vertex_truth_links"}
    if objs & RECO_TABLE_OBJECTS:
        mand |= {"released_endpoint", "pfo_track_kinematics"}
    if objs & {"tracker_simhits", "tracks", "truth_tracks"}:
        mand.add("time_units_window")
    if cr.get("truth_base"):
        mand |= {"source_manifest"} | ({"truth_base_superset"} if cr["truth_base"].get("object") in objs else set())
    for m in sorted(mand):
        if m not in res:
            probs.append(f"mandatory check {m} absent")
        elif not res[m].get("pass"):
            probs.append(f"mandatory check {m} failed")
    if meta.get("verifier_sha256") != rec["verifier"]["digests"]:
        probs.append("another verifier")
    if meta.get("launch_digest") != rec["digest"]:
        probs.append("not bound to this launch record")
    if "tracker_surfaces" in mand:      # every chunk's hits are checked against the table chunk 0 recorded (D16)
        ts = [r for r in doc.get("results") or [] if isinstance(r, dict) and r.get("check") == "tracker_surfaces"]
        if not geometry or len(ts) != 1 or (ts[0].get("info") or {}).get("sha256") != geometry.get("sha256"):
            probs.append("the geometry table verified is not the one chunk 0 recorded")
    if (cmd.get("chunk"), cmd.get("prefix"), meta.get("window")) != (i, cr["prefix"], w):
        probs.append(f"report is for {cmd.get('prefix')} chunk {cmd.get('chunk')} window {meta.get('window')}")
    if sorted(meta.get("objects") or []) != sorted(list(cr["objects"]) + list(cr["carried_objects"])):
        probs.append(f"objects {meta.get('objects')} are not the frozen set")
    if sorted(meta.get("carried") or []) != sorted(cr["carried_objects"]):
        probs.append(f"carried {meta.get('carried')} are not the frozen carried objects")
    if os.path.realpath(str(cmd.get("runs_root"))) != os.path.realpath(Path(cr["version_dir"]) / "runs"):
        probs.append(f"runs root {cmd.get('runs_root')} is not the frozen version's runs/")
    cdir = (Path(rec["verifier"]["dir"]) / "contracts").resolve()
    if meta.get("contracts_dir") != str(cdir):
        probs.append(f"contracts dir {meta.get('contracts_dir')} is not the frozen verifier's {cdir}")
    frozen_c = {k.split("/", 1)[1]: h for k, h in rec["verifier"]["digests"].items() if k.startswith("contracts/")}
    if ((meta.get("contracts_sha256") or {}).get("files") or {}) != frozen_c:
        probs.append("contract hashes differ from the frozen verifier's")
    # the particles contract is the campaign's; the contract files the schema check parsed are the frozen ones
    want_pc = (cr.get("verify") or {}).get("particles_contract")
    if cmd.get("particles_contract") != want_pc:
        probs.append(f"particles contract {cmd.get('particles_contract')!r} is not the campaign's {want_pc!r}")
    read_c = meta.get("contracts_read")
    if not isinstance(read_c, dict) or not read_c:
        probs.append("the report does not state the contract files it read (contracts_read)")
    else:
        other = sorted(k for k, h in read_c.items() if frozen_c.get(k) != h)
        if other:
            probs.append(f"contract file(s) read are not the frozen verifier's: {other[:3]}")
        tb_obj = (cr.get("truth_base") or {}).get("object")
        if ("particles" in list(cr["objects"]) + list(cr["carried_objects"]) or tb_obj in cr["objects"]
                or TRUTH_FULL in cr["objects"]) \
                and f"{want_pc}.json" not in read_c:
            probs.append(f"the particles schema was not checked against {want_pc}.json")
    if objs & RECO_TABLE_OBJECTS:
        if meta.get("approved_resources") != rec.get("approved_resources") or not meta.get("resources_sha256"):
            probs.append("approved Pandora resources absent or not the frozen ones")
    if not meta.get("summary_sha256"):
        probs.append("summary hash not recorded")
    if cr.get("truth_base") and not meta.get("source_manifests"):
        probs.append("source chunk manifest not bound")
    shards = {os.path.realpath(f): h for f, h in (meta.get("shards") or {}).items()}
    s0, e0 = w
    want = {os.path.realpath(f): h for f, h in produced_sha.items()}
    for o in cr["carried_objects"]:
        for f, m in (cr["carried"].get(o) or {}).items():
            if _overlaps(f, s0, e0):
                want.setdefault(m["realpath"], None)
    # D8: the verifier also reads the frozen truth-base shards of the window (truth_base_superset), with the
    # frozen sha256
    for f, m in ((cr.get("truth_base") or {}).get("shards") or {}).items():
        if _overlaps(f, s0, e0):
            want.setdefault(m["realpath"], m.get("sha256"))
    if set(shards) != set(want):
        probs.append(f"shards read are not exactly the chunk's produced and carried shards "
                     f"({len(set(shards) - set(want))} other, {len(set(want) - set(shards))} not read)")
    for f, h in want.items():
        if h is not None and shards.get(f) != h:
            probs.append(f"{Path(f).name}: read bytes differ from the accepted chunk manifest")
    return probs


def verification_current(rec: dict, cr: dict, i: int, jobs=None) -> tuple[bool, list[str]]:
    """(True, []) if chunk i has a current passing report bound to this launch record and to the accepted chunk
    manifest's bytes."""
    f, sf, _ = _verification_paths(cr, i)
    if not f.exists():
        return False, ["no report"]
    try:
        doc = json.loads(f.read_text())
    except (OSError, ValueError) as e:
        return False, [f"unreadable report: {e}"]
    st = unit_state(rec, cr, "package_parquet", i, jobs)
    if st["state"] != "accepted":
        return False, [f"chunk {i} packaging {st['state']}"]
    produced = {k: m["sha256"] for k, m in ((st["rec"].get("container_record") or {}).get("outputs") or {}).items()}
    probs = verification_report_problems(rec, cr, i, doc, produced, chunk0_geometry(rec, cr, jobs))
    if not sf.exists() or (doc.get("meta") or {}).get("summary_sha256") != sha256_file(sf):
        probs.append("summary missing or changed since the report")
    return not probs, probs


def unit_dispatch_problems(rec: dict, cr: dict, stage: str, u: int, jobs, cache: dict) -> list[str]:
    """Why a unit may not be dispatched now; the same rule for plan, dispatch and the worker's per-node check
    (Codex re-review finding 6): a unit to run is missing, failed or interrupted, has fewer than two failed attempts,
    every upstream input is accepted, in place and bound by the exact audit."""
    probs = []
    if stage == VERIFY:
        st = unit_state(rec, cr, "package_parquet", u, jobs)
        if st["state"] != "accepted":
            return [f"verify {u}: chunk packaging is {st['state']}"]
        g = chunk0_geometry(rec, cr, jobs)
        if 0 in units_of(cr, "package_parquet") and {"tracker_hits", "tracker_simhits"} & set(cr["objects"]) \
                and not (g and os.path.isfile(g["path"])):
            return [f"verify {u}: waits for chunk 0, which writes the geometry table its hits are checked against"]
        probs += audit_unit(rec, cr, "package_parquet", u, jobs, cache)
        ok, _ = verification_current(rec, cr, u, jobs)
        if ok:
            probs.append(f"verify {u}: a current passing report exists")
        return probs
    s = unit_state(rec, cr, stage, u, jobs)
    named = os.environ.get("COLLIDERML_REPLACE_ACCEPTED") == str(u)         # the operator decided on this unit (runbook)
    if s["state"] not in ("missing", "failed", "interrupted", *(("accepted", "mismatch", "replacement_incomplete") if named else ())):
        probs.append(f"{stage} {u}: {s['state']} {s.get('why', '')}: not a unit to dispatch")
    if s.get("n_failed", 0) >= 2 and not named:
        probs.append(f"{stage} {u}: {s['n_failed']} failed attempts: the stage stops for a decision")
    probs += upstream_problems(rec, cr, stage, u, jobs, cache)
    upstage = {"pandora_reco": "digitization", "reco_tables": "pandora_reco"}.get(stage)
    ups = [(upstage, u)] if upstage else []
    if stage == "package_parquet":
        need_rt = bool(RECO_TABLE_OBJECTS & set(cr["objects"])) or any(produced_truth(cr).values())
        ups = [(s_, c["run"]) for c in contributors(u, cr["chunk_size"], cr["release_events"], cr["run_size"])
               for s_ in (["digitization"] + (["reco_tables"] if need_rt else []))]
    for s_, r in ups:
        probs += audit_unit(rec, cr, s_, r, jobs, cache)
    return probs


def first_block_problems(rec: dict, cname: str, stage: str, units, held: set | None = None) -> list[str]:
    """First-block stop: units outside the frozen tracking sample wait for the sample's bound, passing P5 result.
    held: filled with the units that wait (plan leaves them out)."""
    sample = (rec.get("frozen_tracking_sample") or {}).get(cname)
    if rec.get("require_tracking_bound") is not True or not sample or stage == VERIFY:
        return []
    cr = camp(rec, cname)
    if stage in RUN_STAGES:
        outside = sorted(set(units) - set(sample))
    else:
        outside = sorted(u for u in units if not {c["run"] for c in contributors(
            u, cr["chunk_size"], cr["release_events"], cr["run_size"])} <= set(sample))
    if not outside:
        return []
    tb = Path(cr.get("verification_dir") or Path(cr["version_dir"]) / "verification") / "tracking_bound.json"
    tprobs = tracking_bound_problems(rec, cname, tb)
    if not tprobs:
        return []
    if held is not None:
        held |= set(outside)
    return [f"{stage}: {len(outside)} unit(s) outside the frozen tracking sample (e.g. {outside[0]}) wait for the "
            f"sample's bound P5 result ({tb}): {tprobs[0]}"]


# ------------------------------------------------------------------------------------------------ extension blocks
# Decision 6 (Daniel 2026-12-06): released runs outside tracking_reference_runs have no v22 pair and are accepted
# block by block (extension_acceptance; verify/extension_checks.py). The reference block must be exactly the runs of
# tracking_reference_runs.
EXT_KEY = "extension_acceptance"
EXT_OBJECTS = ("particles", "generator_particles", "tracker_simhits", "tracker_hits", "tracks", "vertices",
               "calo_cells", "calo_clusters", "pfos")      # the packaged tables the block check reads
EXT_RESULTS = {True: ["extension_events", "extension_reference"],
               False: ["extension_events", "extension_population", "extension_release1"]}
EXT_R1_OBJECTS = ("tracks", "tracker_hits")
EXT_MAX_ALPHA = 0.05


def ext_settings(rec: dict, cname: str) -> dict | None:
    return (rec.get(EXT_KEY) or {}).get(cname)


def ext_n_blocks(cr: dict, ea: dict) -> int:
    per = ea["block_runs"] * cr["run_size"]
    return (cr["release_events"] + per - 1) // per


def ext_window(cr: dict, ea: dict, k: int) -> tuple[int, int]:
    per = ea["block_runs"] * cr["run_size"]
    return k * per, min(cr["release_events"], (k + 1) * per) - 1


def ext_runs(cr: dict, ea: dict, k: int) -> list[int]:
    a, b = ext_window(cr, ea, k)
    return list(range(a // cr["run_size"], b // cr["run_size"] + 1))


def ext_chunks(cr: dict, ea: dict, k: int) -> list[int]:
    a, b = ext_window(cr, ea, k)
    return list(range(a // cr["chunk_size"], b // cr["chunk_size"] + 1))


def _contributing_runs(cr: dict, i: int) -> set[int]:
    return {c["run"] for c in contributors(i, cr["chunk_size"], cr["release_events"], cr["run_size"])}


def ext_early_runs(cr: dict, ea: dict) -> set[int]:
    """Runs dispatched before any block is accepted: every run of a chunk of the reference or the first block (a
    chunk at a block boundary also needs the next block's first run)."""
    return set().union(*(_contributing_runs(cr, i) for k in (ea["reference_block"], ea["first_block"])
                         for i in ext_chunks(cr, ea, k)))


def ext_paths(cr: dict, k: int) -> tuple[Path, Path, Path]:
    vd = Path(cr.get("verification_dir") or Path(cr["version_dir"]) / "verification") / "extension"
    return vd / f"block{k:04d}.json", vd / f"block{k:04d}.summary.parquet", vd / f"block{k:04d}.log"


def ext_release1_files(ea: dict, chunk_size: int, release_events: int, chunks=None) -> list[str]:
    """Release 1 tracks and tracker_hits of every release chunk below release1.events (all chunks, or the given)."""
    rl = ea.get("release1")
    if not rl:
        return []
    n = (min(int(rl["events"]), release_events) + chunk_size - 1) // chunk_size
    out = []
    for i in (range(n) if chunks is None else [c for c in chunks if c < n]):
        a, b = i * chunk_size, (i + 1) * chunk_size - 1      # Release 1 names carry the full chunk window
        out += [str(Path(rl["dir"]) / "reco" / o / f"{rl['prefix']}.reco.{o}.events{a}-{b}.parquet") for o in EXT_R1_OBJECTS]
    return out


def ext_spec_problems(spec: dict, cname: str, cr: dict) -> tuple[dict | None, list[str]]:
    """The campaign's extension_acceptance normalised for the record, and its problems. With the full-release
    tracking gate on, a campaign that releases runs outside tracking_reference_runs needs one."""
    ea = (spec.get(EXT_KEY) or {}).get(cname)
    n_rel = (cr["release_events"] + cr["run_size"] - 1) // cr["run_size"]
    paired = reference_runs(spec, cname, cr["run_size"], cr["release_events"])
    if ea is None:
        if len(paired) != n_rel and spec.get("require_tracking_release") is True:
            return None, [f"{cname}: runs outside tracking_reference_runs ({n_rel - len(paired)} of {n_rel} released "
                          f"runs) have no acceptance rule ({EXT_KEY})"]
        return None, []
    try:
        out = {"block_runs": int(ea["block_runs"]), "reference_block": int(ea["reference_block"]),
               "first_block": int(ea["first_block"]), "family_alpha": float(ea["family_alpha"]), "release1": None}
        rl = ea.get("release1")
        if rl is not None:
            out["release1"] = {"dir": str(rl["dir"]), "prefix": str(rl["prefix"]), "events": int(rl["events"]),
                               "missing_events": sorted(int(e) for e in rl.get("missing_events") or [])}
    except (KeyError, TypeError, ValueError) as e:
        return None, [f"{cname}: {EXT_KEY} needs block_runs, reference_block, first_block, family_alpha and "
                      f"release1 dir, prefix, events ({e!r})"]
    if out["block_runs"] <= 0 or not 0 < out["family_alpha"] <= EXT_MAX_ALPHA:
        return None, [f"{cname}: {EXT_KEY} block_runs must be positive and family_alpha in (0, {EXT_MAX_ALPHA}]"]
    probs, nb, rk = [], ext_n_blocks(cr, out), out["reference_block"]
    ok_blocks = 0 <= rk < nb and 0 <= out["first_block"] < nb and out["first_block"] != rk
    if not ok_blocks:
        probs.append(f"{cname}: {EXT_KEY} reference_block and first_block must be two different blocks of 0..{nb - 1}")
    elif ext_runs(cr, out, rk) != paired:
        probs.append(f"{cname}: the reference block (runs {ext_runs(cr, out, rk)[0]}-{ext_runs(cr, out, rk)[-1]}) is "
                     "not the runs of tracking_reference_runs")
    r1 = out["release1"]
    if r1 and (r1["events"] <= 0 or r1["events"] % cr["chunk_size"]):
        probs.append(f"{cname}: {EXT_KEY}.release1.events must be a positive multiple of the chunk size")
    elif r1 and ok_blocks and ext_window(cr, out, rk)[1] >= r1["events"]:
        probs.append(f"{cname}: the reference block has events without Release 1 tables")
    lacking = sorted(set(EXT_OBJECTS) - {_layout(cr, o)[1] for o in cr["objects"]})
    if lacking:
        probs.append(f"{cname}: {EXT_KEY} reads {lacking}, which the campaign does not package")
    if cr["carried_objects"]:
        probs.append(f"{cname}: {EXT_KEY} reads produced shards only; carried objects are not supported")
    return out, probs


def _ext_z_crit(alpha: float, blocks: int, tests: int) -> float:
    """extension_checks.z_crit, recomputed here (the controller does not import the verifier)."""
    from statistics import NormalDist
    return NormalDist().inv_cdf(1.0 - float(alpha) / (2.0 * max(1, int(blocks)) * max(1, int(tests))))


def _ext_family_problems(k: int, results: list, ea: dict, nb: int, is_ref: bool, a: int, b: int) -> list[str]:
    """Block report families: frozen family (alpha, blocks, tests, z_crit), every listed row agrees with the pass
    rule and with the counts, and the Release 1 family is left out exactly for a block beyond the Release 1 tables."""
    probs = []
    for r in results[1:]:
        th, info = r.get("thresholds") or {}, r.get("info") or {}
        nt = th.get("n_tests")
        if (th.get("family_alpha"), th.get("blocks_tested")) != (ea["family_alpha"], max(1, nb - 1)) or \
                not isinstance(nt, int) or isinstance(nt, bool) or nt <= 0:
            return [f"block {k}: {r['check']} thresholds are not the frozen family (alpha, blocks, tests)"]
        zc = _ext_z_crit(ea["family_alpha"], max(1, nb - 1), nt)
        if not isinstance(th.get("z_crit"), float) or abs(th["z_crit"] - zc) > 1e-9:
            probs.append(f"block {k}: {r['check']} z_crit {th.get('z_crit')} is not {zc:.6f}")
        if is_ref:
            ref = info.get("reference") if isinstance(info.get("reference"), list) else []
            ok = all(isinstance(x, dict) and isinstance(x.get("populated"), bool) for x in ref)
            if not ok or len({(x["family"], x["name"]) for x in ref}) != nt or len(ref) != nt or \
                    not 0 < info.get("populated") == sum(x["populated"] for x in ref):
                probs.append(f"block {k}: the reference table does not list its {nt} distinct tests, some populated")
            continue
        rows = [x for x in (info.get("tests") or []) if isinstance(x, dict)]
        tested = [x for x in rows if x.get("status") in ("pass", "fail")]
        if len(tested) != r.get("expected"):
            probs.append(f"block {k}: {r['check']} counts {r.get('expected')} tests, lists {len(tested)}")
        if r["check"] == "extension_release1":
            rl = ea.get("release1")
            no_r1 = not rl or a >= rl["events"]           # from the frozen window, not from the report
            if (info.get("no_release1_tables") is True) != no_r1 or (not no_r1 and not tested):
                probs.append(f"block {k}: the Release 1 family {'is tested' if no_r1 else 'is not tested'} though the "
                             f"block {'has no' if no_r1 else 'has'} Release 1 tables")
            n_r1 = 0 if no_r1 else max(0, min(b + 1, rl["events"]) - a) - sum(a <= e <= b for e in rl.get("missing_events") or [])
            if not no_r1 and info.get("events_with_release1") != n_r1:
                probs.append(f"block {k}: {info.get('events_with_release1')} events paired with Release 1, expected {n_r1}")
        if any((x["status"] == "pass") is not (isinstance(x.get("z"), (int, float)) and not isinstance(x["z"], bool)
                                               and abs(x["z"]) <= zc) for x in tested):
            probs.append(f"block {k}: a test row contradicts the pass rule")
        if r.get("pass") is True and any(x["status"] == "fail" for x in tested):
            probs.append(f"block {k}: {r['check']} passes with a failing test row")
    return probs


def extension_block_problems(rec: dict, cname: str, k: int, got: dict | None = None, jobs=None,
                             _ref: dict | None = None) -> list[str]:
    """Why block k's acceptance report does not bind (empty = bound and passing): the frozen verifier's report for
    this launch record, block and settings, with the result set of its kind passing consistently; read exactly the
    accepted, verified shards of the block's chunks and the Release 1 tables of the reference manifest; for a block
    other than the reference, tested against the reference block's current summary, whose report must bind."""
    cr, ea = camp(rec, cname), ext_settings(rec, cname)
    if not ea:
        return [f"{cname}: the launch record has no {EXT_KEY}"]
    nb = ext_n_blocks(cr, ea)
    if not 0 <= k < nb:
        return [f"block {k} is outside the release"]
    f, sf, _ = ext_paths(cr, k)
    try:
        doc, sha = json_once(f)
    except (OSError, ValueError) as e:
        return [f"block {k}: no readable acceptance report ({e})"]
    if got is not None:
        got["sha256"] = sha
    is_ref = k == ea["reference_block"]
    meta = doc.get("meta") or {}
    results = [r for r in doc.get("results") or [] if isinstance(r, dict)]
    if [r.get("check") for r in results] != EXT_RESULTS[is_ref]:
        return [f"block {k}: results are not {EXT_RESULTS[is_ref]}"]
    probs = []
    if not doc.get("all_pass"):
        det = next((d for r in results for d in (r.get("details") or [])), "")
        probs.append(f"block {k}: FAILED {[r['check'] for r in results if not r.get('pass')]}: {str(det)[:160]}")
    probs += [f"block {k}: {x}" for x in result_invariant_problems(doc)]
    a, b = ext_window(cr, ea, k)
    want_set = {"release_root": cr["version_dir"], "prefix": cr["prefix"], "run_size": cr["run_size"],
                "chunk_size": cr["chunk_size"], "release_events": cr["release_events"], "block_runs": ea["block_runs"],
                "reference_block": ea["reference_block"], "family_alpha": ea["family_alpha"]}
    for what, ok in (("campaign and block", (meta.get("campaign"), meta.get("block")) == (cname, k)),
                     ("launch record", meta.get("launch_digest") == rec["digest"]),
                     ("verifier", meta.get("verifier_sha256") == rec["verifier"]["digests"]),
                     ("window", meta.get("window") == [a, b] and meta.get("reference") is is_ref),
                     (f"settings ({EXT_KEY})", meta.get("settings") == want_set and meta.get("release1") == ea.get("release1"))):
        if not ok:
            probs.append(f"block {k}: the report's {what} is not the frozen one")
    if results[0].get("expected") != b - a + 1:
        probs.append(f"block {k}: the events check did not cover the block's {b - a + 1} events")
    probs += _ext_family_problems(k, results, ea, nb, is_ref, a, b)
    # shards read = the produced shards of the block's chunks, with the bytes of the accepted chunk manifests
    jobs = live_jobs() if jobs is None else jobs
    want, nover = {}, []
    audit_cache = {}
    for i in ext_chunks(cr, ea, k):
        st = unit_state(rec, cr, "package_parquet", i, jobs)
        if st["state"] != "accepted":
            probs.append(f"block {k}: chunk {i} packaging is {st['state']}")
            continue
        ok, why = verification_current(rec, cr, i, jobs)
        # the packaging and its producers as they are now: records (audits) and the files on disk (upstream)
        why += [x for s_, u in [("package_parquet", i)] + [(s_, r) for r in _contributing_runs(cr, i)
                                                          for s_ in ("digitization", "pandora_reco", "reco_tables")]
                for x in audit_unit(rec, cr, s_, u, jobs, audit_cache)]
        why += upstream_problems(rec, cr, "package_parquet", i, jobs, audit_cache)
        for r in _contributing_runs(cr, i):         # Pandora's outputs in place too (upstream covers the others)
            pr = unit_state(rec, cr, "pandora_reco", r, jobs).get("rec") or {}
            why += [x for e in pr.get("outputs") or [] for x in [_current(e, Path(cr["version_dir"]) / "runs" / str(r))] if x]
        for path, m in ((st["rec"].get("container_record") or {}).get("outputs") or {}).items():   # the shards on disk
            if not os.path.isfile(path) or os.path.getsize(path) != m.get("size"):
                why.append(f"{Path(path).name} missing or changed since packaging")
            if Path(path).parent.name in EXT_OBJECTS:
                want[os.path.realpath(path)] = m["sha256"]
        if not ok or why:
            nover.append(f"chunk {i}: {why[0] if why else ''}")
    if nover:
        probs.append(f"block {k}: {len(nover)} chunk(s) without a current passing verification, e.g. {nover[0]}")
    read = {os.path.realpath(p_): h for p_, h in (meta.get("shards") or {}).items()}
    if read != want:
        probs.append(f"block {k}: the shards read are not the accepted shards of its chunks "
                     f"({len(set(read) ^ set(want))} differ in path, {sum(read[p_] != want[p_] for p_ in set(read) & set(want))} in bytes)")
    r1_read = {os.path.realpath(x): h for x, h in (meta.get("release1_files") or {}).items()}
    r1_want = ext_release1_files(ea, cr["chunk_size"], cr["release_events"], ext_chunks(cr, ea, k))
    if sorted(r1_read) != sorted(os.path.realpath(x) for x in r1_want):
        probs.append(f"block {k}: the Release 1 tables read are not the tables of its chunks")
    man = (rec.get("reference_manifest") or {}).get("files")
    if man is not None:
        if any((man.get(x) or {}).get("sha256") != h for x, h in r1_read.items()):
            probs.append(f"block {k}: Release 1 tables read differ from the reference manifest")
    elif r1_want and is_production_record(rec):
        probs.append(f"block {k}: the production record has no reference manifest for the Release 1 tables")
    sm = meta.get("summary") or {}
    if os.path.realpath(sm.get("path") or "") != os.path.realpath(sf) or not sf.exists() or sha256_file(sf) != sm.get("sha256"):
        probs.append(f"block {k}: the summary file is not the one the report wrote")
    if not is_ref:
        _ref = {} if _ref is None else _ref
        if "probs" not in _ref:
            rk = ea["reference_block"]
            g = {}
            _ref["probs"] = extension_block_problems(rec, cname, rk, g, jobs)
            try:
                rdoc, rsha = json_once(ext_paths(cr, rk)[0])
                if rsha != g.get("sha256"):     # the bytes used here are the bytes that bound
                    _ref["probs"].append("the reference report changed while it was read")
                _ref["summary"] = (rdoc.get("meta") or {}).get("summary") or {}
                _ref["tests"] = {(x["family"], x["name"]): x["populated"] for x in rdoc["results"][1]["info"]["reference"]}
            except (OSError, ValueError, KeyError, IndexError, TypeError):
                _ref["summary"], _ref["tests"] = {}, {}
        if _ref["probs"]:
            probs.append(f"block {k}: the reference block does not bind: {_ref['probs'][0]}")
        # every test of the reference block once, in its family, with the one status the frozen window and the
        # reference allow: no_release1_tables beyond Release 1, not_populated where the reference is, else pass/fail
        no_r1 = not ea.get("release1") or a >= ea["release1"]["events"]
        rows = [(fam, x) for fam, r in zip(("population", "release1"), results[1:]) for x in (r.get("info") or {}).get("tests") or []]
        allowed = lambda fam, x: ("no_release1_tables",) if fam == "release1" and no_r1 else \
            ("pass", "fail") if _ref["tests"].get((fam, x.get("name"))) else ("not_populated",)
        if not all(isinstance(x, dict) and x.get("family") == fam and x.get("status") in allowed(fam, x) for fam, x in rows) \
                or sorted((x["family"], x.get("name")) for _, x in rows) != sorted(_ref["tests"]) \
                or any((r.get("thresholds") or {}).get("n_tests") != len(_ref["tests"]) for r in results[1:]):
            probs.append(f"block {k}: its tests are not the reference block's, each once, with the status it allows")
        rs = meta.get("reference_summary") or {}
        if not rs.get("sha256") or rs["sha256"] != _ref["summary"].get("sha256"):
            probs.append(f"block {k}: tested against another reference summary than the reference block's current one")
    return probs


def extension_gate_problems(rec: dict, cname: str, stage: str, units, held: set | None = None) -> list[str]:
    """First-block gate and stop rule: a unit outside the runs of the reference and first blocks (ext_early_runs) is
    dispatched only when both blocks have bound, passing reports and no block report fails. held: filled with the
    units that wait (plan leaves them out)."""
    ea = ext_settings(rec, cname)
    if not ea:
        return []
    cr = camp(rec, cname)
    failed = ext_stopped(cr)
    if failed:
        if held is not None:
            held |= set(units)
        return [f"{stage}: acceptance of {failed[0]} failed or did not finish ({len(failed)} block(s)): the campaign "
                "stops for a decision; no further unit is dispatched"]
    if stage == VERIFY:                         # verification is held only by the stop rule
        return []
    early = ext_early_runs(cr, ea)
    outside = sorted(u for u in units if not ({u} if stage in RUN_STAGES else _contributing_runs(cr, u)) <= early)
    jobs, ref = live_jobs(), {}
    for k in ((ea["reference_block"], ea["first_block"]) if outside else ()):
        why = extension_block_problems(rec, cname, k, None, jobs, ref)
        if why:
            if held is not None:
                held |= set(outside)
            return [f"{stage}: {len(outside)} unit(s) outside the reference and first blocks (e.g. {outside[0]}) wait for "
                    f"the acceptance of block {k}: {why[0]}"]
    return []


EXT_LIVE_S = 900      # a running block check touches its marker every 30 s; older than this it was abandoned


def _ext_live(marker: Path, states=("",)) -> bool:
    """Is a check of this marker running, in one of these states: "" the first check of the block, "retry" one after
    a failure (the block stays failed until it passes)? A finished check that did not pass has written "failed"."""
    try:
        return marker.read_text() in states and time.time() - marker.stat().st_mtime < EXT_LIVE_S
    except FileNotFoundError:       # removed since the listing: the check passed
        return True


def _write_marker(marker: Path, state: str) -> None:
    tmp = marker.with_suffix(".tmp")        # one rename: no reader sees an empty marker of a failed block
    tmp.write_text(state)
    os.replace(tmp, marker)


def ext_stopped(cr: dict) -> list[str]:
    """Block reports that fail, and block checks that did not finish (block<k>.incomplete). The first check of a
    block stops nothing while it runs (_ext_live), as before it started."""
    vd = ext_paths(cr, 0)[0].parent
    marks = sorted(vd.glob("block[0-9][0-9][0-9][0-9].incomplete"))
    running = {f.stem for f in marks if _ext_live(f)}
    failed = [f.name for f in marks if f.stem not in running]
    for f in sorted(vd.glob("block[0-9][0-9][0-9][0-9].json")):
        if f.stem in running:          # being written; its marker says failed if it does not pass
            continue
        try:
            d = json.loads(f.read_text())
            if d.get("all_pass") is not True or result_invariant_problems(d):
                failed.append(f.name)
        except (OSError, ValueError):
            failed.append(f.name)
    return failed


def extension_release_problems(rec: dict, cname: str, ver: dict | None = None) -> list[str]:
    """Release gate: every block of the campaign has a bound, passing acceptance report."""
    ea = ext_settings(rec, cname)
    if not ea:
        return []
    cr, jobs, ref, shas = camp(rec, cname), live_jobs(), {}, {}
    probs = [f"block check {f.name} is running or did not pass" for f in sorted(ext_paths(cr, 0)[0].parent.glob("*.incomplete"))]
    for k in range(ext_n_blocks(cr, ea)):
        g = {}
        why = extension_block_problems(rec, cname, k, g, jobs, ref)
        probs += why[:3]
        if not why:
            shas[str(k)] = g["sha256"]
    if ver is not None and not probs:
        ver["extension_blocks"] = shas
    return probs


def extension_block_cmd(rec: dict, record_path: str, cname: str, k: int, workers: int) -> int:
    """Acceptance of one block with the frozen verifier and the launch record's settings. Refused unless every chunk
    of the block is accepted and verified and (for another block) the reference block binds."""
    cr, ea = camp(rec, cname), ext_settings(rec, cname)
    if not ea:
        print(f"extension-block: {cname} has no {EXT_KEY} in the launch record")
        return 1
    probs = check(rec, images=False)
    jobs = live_jobs()
    if not 0 <= k < ext_n_blocks(cr, ea):
        probs.append(f"block {k} is outside the release")
    else:
        for i in ext_chunks(cr, ea, k):
            st = unit_state(rec, cr, "package_parquet", i, jobs)
            ok, why = verification_current(rec, cr, i, jobs) if st["state"] == "accepted" else (False, [st["state"]])
            if not ok:
                probs.append(f"chunk {i}: no current passing verification ({why[0] if why else ''})")
        if k != ea["reference_block"]:
            probs += [f"reference block: {x}" for x in extension_block_problems(rec, cname, ea["reference_block"], None, jobs)]
    if probs:
        print("\n".join(probs[:50]))
        print(f"extension-block {cname} {k}: refused")
        return 1
    out, summary, log = ext_paths(cr, k)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-B", str(Path(rec["verifier"]["dir"]) / "chunk_verify.py"), "extension-block",
           "--campaign", cname, "--launch-record", str(Path(record_path).resolve()), "--launch-digest", rec["digest"],
           "--block", str(k), "--summary-out", str(summary), "--workers", str(workers), "--out", str(out)]
    if k != ea["reference_block"]:
        cmd += ["--reference-summary", str(ext_paths(cr, ea["reference_block"])[1])]
    marker = out.with_suffix(".incomplete")      # removed only when the new report binds and passes
    v = Path(cr["version_dir"])
    with rp.ControlLock(v, "extension-block"):          # exclusive with the finalizer's .freeze and with another check
        if (v / rp.FREEZE).exists() or (marker.exists() and _ext_live(marker, ("", "retry"))):
            print(f"extension-block {cname} {k}: the version is frozen or another check of the block runs; refused")
            return 1
        _write_marker(marker, "retry" if {out.name, marker.name} & set(ext_stopped(cr)) else "")
    passed = False
    try:
        with open(log, "w") as fh:
            fh.write(" ".join(cmd) + "\n")
            fh.flush()
            p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
            while p.poll() is None:
                marker.touch()
                try:
                    p.wait(30)
                except subprocess.TimeoutExpired:
                    pass
        rc = p.returncode
        why = extension_block_problems(rec, cname, k, None, jobs)
        passed = rc == 0 and not why
    finally:
        marker.unlink() if passed else _write_marker(marker, "failed")
    print(f"extension-block {cname} {k}: verifier rc {rc}, report "
          f"{'bound and passing' if not why else 'NOT accepted: ' + '; '.join(why[:5])}")
    return 0 if (rc == 0 and not why) else 1


def parse_time_limit(t: str) -> float:
    """HH:MM:SS -> hours; refuses a zero or malformed limit (Slurm reads 0 as no limit)."""
    m = re.fullmatch(r"(\d+):([0-5]\d):([0-5]\d)", t or "")
    if not m:
        raise ValueError(f"time limit {t!r} is not HH:MM:SS")
    h = int(m.group(1)) + int(m.group(2)) / 60 + int(m.group(3)) / 3600
    if h <= 0:
        raise ValueError("a zero time limit is refused (Slurm treats it as unlimited)")
    return h


# ------------------------------------------------------------------------------------------------ budget
def _sacct(ids: list[str]) -> dict:
    if not ids:
        return {}
    out = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(ids), "-o", "JobID,State,ElapsedRaw,NNodes,TimelimitRaw"],
                         capture_output=True, text=True, timeout=300)
    res = {}
    for line in out.stdout.splitlines():
        jid, state, el, nn, tl = (line.split("|") + [""] * 5)[:5]
        res[jid.split("_")[0]] = {"state": state, "elapsed_s": int(el or 0), "nodes": int(nn or 0),
                                  "limit_min": int(tl) if tl.isdigit() else None}
    return res


def _ledger_entries(rec, earlier: bool = False) -> list[dict]:
    """earlier: with the ledgers of the records this one continues (what they used counts against the same cap)."""
    b = rec["budget"]
    return [json.loads(l) for p in [b["ledger"], *((b.get("earlier_ledgers") or []) if earlier else [])]
            if Path(p).exists() for l in Path(p).read_text().splitlines() if l.strip()]


def budget(rec: dict, add_node_hours: float = 0.0, verbose: bool = True, entries=None) -> tuple[bool, dict]:
    """Consumed + forecast + the block about to be dispatched <= cap. Consumed: every ledger reservation at its full
    node x time limit until its job has finished (then elapsed x nodes from sacct); a reservation whose submission
    never recorded a job id counts at its full limit. Forecast: every expected unit not accepted, at the frozen
    per-unit rate x (1 + retry allowance), plus verification of every chunk not yet verified. Double counting of
    units of pending reservations is accepted (conservative)."""
    b = rec["budget"]
    entries = _ledger_entries(rec, earlier=True) if entries is None else entries
    jobs_of = {e["reservation"]: e["job_id"] for e in entries if e.get("kind") == "submitted"}
    acct = _sacct(sorted(set(jobs_of.values())))
    released = {e["reservation"] for e in entries if e.get("kind") == "released"}     # asked for and not granted
    consumed = 0.0
    for e in entries:
        if e.get("kind") != "reservation" or e["reservation"] in released:
            continue
        a_ = acct.get(str(jobs_of.get(e["reservation"], "")).split("_")[0])
        if a_ and a_["state"].split()[0] in TERMINAL_STATES:
            # a finished job: what it used, never less than nothing; any other state (pending, running, configuring,
            # completing, requeued, suspended, ...) keeps the reservation at its full limit
            consumed += max(0, a_["elapsed_s"]) * a_["nodes"] / 3600
        else:
            consumed += e["nodes"] * e["time_limit_h"]
    jobs = live_jobs()
    forecast, detail = 0.0, {}
    for cname, cr in rec["campaigns"].items():
        rates = b["rates_node_hours_per_unit"].get(cname, {})
        for stage in STAGES + ["verify"]:
            if stage == VERIFY:
                # only a CURRENT passing report bound to this launch record retires a chunk's verification
                n_left = sum(1 for u in units_of(cr, "package_parquet")
                             if verification_current(rec, cr, u, jobs)[0] is not True)
            else:
                n_left = sum(1 for u in units_of(cr, stage) if unit_state(rec, cr, stage, u, jobs)["state"] != "accepted")
            nh = n_left * float(rates[stage]) * (1 + b["retry_allowance"])
            detail[f"{cname}/{stage}"] = {"units_left": n_left, "node_hours": round(nh, 2)}
            forecast += nh
    total = consumed + forecast + add_node_hours
    ok = total <= b["cap_node_hours"]
    rep = {"consumed": round(consumed, 2), "forecast": round(forecast, 2), "this_block": add_node_hours,
           "total": round(total, 2), "cap": b["cap_node_hours"], "ok": ok, "detail": detail}
    if verbose:
        print(json.dumps(rep, indent=1))
    return ok, rep


def _ledger_append(rec, entry: dict) -> None:
    with open(rec["budget"]["ledger"], "a") as f:
        f.write(json.dumps(entry) + "\n")
        f.flush()
        os.fsync(f.fileno())


# ------------------------------------------------------------------------------------------------ release (E7)
def _published_dir(cr: dict, root: str) -> Path:
    v = Path(cr["version_dir"])
    return Path(root) / v.parent.parent.name / v.parent.name / v.name


def publication_root_problems(rec: dict, *paths) -> list[str]:
    """Only a production record publishes, writes a manifest or rolls back under a production root."""
    hit = [str(p_) for p_ in paths if p_ and under_production_root(p_)]
    if hit and (rec.get("mode") != "production" or not is_production_record(rec) or production_record_problems(rec)):
        return [f"{hit[0]} lies under a production root and the launch record is not a valid production record: refused"]
    return []


def release_preflight(rec, cname, published_root, min_free_inodes) -> list[str]:
    cr = camp(rec, cname)
    v = Path(cr["version_dir"])
    probs = check(rec, images=False)
    if not v.is_dir():
        probs.append(f"{v} missing")
    if not (v / rp.MARKER).exists():
        probs.append(f"{v}: not finalized ({rp.MARKER} missing)")
    tgt = _published_dir(cr, published_root)
    probs += publication_root_problems(rec, published_root, tgt)
    if tgt.exists():
        probs.append(f"{tgt} already exists")
    if tgt.parent.exists() and list(tgt.parent.glob(f".{tgt.name}.publishing.*")):
        probs.append(f"an interrupted publication of {tgt.name} exists under {tgt.parent} (rollback first)")
    if os.path.realpath(published_root) == os.path.realpath(v.parent.parent.parent):
        probs.append("published root equals the staging root")
    try:
        st = os.statvfs(published_root)
        if st.f_favail < min_free_inodes:
            probs.append(f"{published_root}: {st.f_favail} free inodes < {min_free_inodes}")
        if os.stat(published_root).st_dev != os.stat(v).st_dev:
            probs.append(f"{published_root} and {v} are on different file systems (no atomic rename)")
    except OSError as e:
        probs.append(f"{published_root}: {e}")
    return probs


def _tree_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() or p.is_symlink())


def _meta_files(v: Path, finalized: bool) -> tuple[dict, list[str]]:
    """The public files next to parquet/: the dataset card README.md, configs/, and (finalized) the marker."""
    out, probs = {}, []
    for name in PUBLIC_META:
        q = v / name
        if name == rp.MARKER and not finalized:
            continue
        if not q.exists():
            probs.append(f"public file {name} missing in {v} (dataset card, configs and marker are published)")
            continue
        for f in ([q] if q.is_file() else sorted(x for x in q.rglob("*") if x.is_file())):
            out[str(f.relative_to(v))] = sha256_file(f)
    return out, probs


def chunk0_geometry(rec, cr, jobs) -> dict | None:
    """The geometry entry (path, sha256, source_sha256) of chunk 0's accepted packaging record."""
    st = unit_state(rec, cr, "package_parquet", 0, jobs)
    return ((st.get("rec") or {}).get("container_record") or {}).get("geometry") if st["state"] == "accepted" else None


def geometry_problems(rec, cr, jobs) -> list[str]:
    """geometry/ holds exactly the table chunk 0 recorded, made from run 0's accepted tracker_surfaces.csv."""
    g = chunk0_geometry(rec, cr, jobs)
    files = [os.path.realpath(f) for f in _tree_files(Path(cr["version_dir"]) / "geometry")]
    if not g:
        need = set(cr["objects"]) & {"tracker_hits", "tracker_simhits"}
        return ["chunk 0 recorded no geometry table"] if need or files else []
    if files != [os.path.realpath(g["path"])] or sha256_file(g["path"]) != g["sha256"]:
        return [f"geometry/ is not exactly the table chunk 0 wrote ({g['path']})"]
    def src(r):         # sha256 of the run's accepted tracker_surfaces.csv
        d = unit_state(rec, cr, "digitization", r, jobs)
        return next((e.get("sha256") for e in (d.get("rec") or {}).get("outputs") or [] if e.get("path") == "tracker_surfaces.csv"), None)
    if src(0) is None or src(0) != g.get("source_sha256"):
        return ["the geometry table was not made from run 0's accepted tracker_surfaces.csv"]
    other = [r for r in units_of(cr, "digitization") if src(r) != g["source_sha256"]]
    return [f"{len(other)} run(s) have another tracker_surfaces.csv than run 0 (one geometry per version), e.g. {other[0]}"] if other else []


def release_problems(rec, cname, verification_dir, decision_files, jobs_n, finalized: bool = True) -> tuple[list, dict]:
    """Every release condition (inventory, and the finalizer before it writes its marker). Returns (problems, data
    for the manifest)."""
    cr = camp(rec, cname)
    v = Path(cr["version_dir"])
    probs = []
    if finalized and (not (v / rp.MARKER).exists() or not (v / rp.FREEZE).exists()):
        probs.append("version not finalized and frozen")
    if not finalized and not (v / rp.FREEZE).exists():
        probs.append("version not frozen (the finalizer checks under .freeze)")
    frozen_vd = Path(cr.get("verification_dir") or v / "verification").resolve()
    if verification_dir and Path(verification_dir).resolve() != frozen_vd:
        probs.append(f"verification dir {verification_dir} is not the frozen {frozen_vd}")
    jobs = live_jobs()
    cache = {}
    # the whole producer chain under freeze (Codex re-review finding 2): every run-stage unit accepted, bound to its
    # inputs and its outputs still in place, then every chunk
    for stage in RUN_STAGES:
        for u in units_of(cr, stage):
            st = unit_state(rec, cr, stage, u, jobs)
            if st["state"] != "accepted":
                probs.append(f"{stage} {u}: {st['state']}")
                continue
            probs += [f"audit: {p_}" for p_ in audit_unit(rec, cr, stage, u, jobs, cache)]
            for e in st["rec"].get("outputs") or []:
                why = _current(e, v / "runs" / str(u))
                if why:
                    probs.append(f"{stage} {u}: {why}")
    probs += geometry_problems(rec, cr, jobs)
    chunks = units_of(cr, "package_parquet")
    produced, geometry = {}, chunk0_geometry(rec, cr, jobs)
    for i in chunks:
        st = unit_state(rec, cr, "package_parquet", i, jobs)
        if st["state"] != "accepted":
            probs.append(f"chunk {i}: {st['state']}")
            continue
        for f, m in ((st["rec"].get("container_record") or {}).get("outputs") or {}).items():
            produced[f] = {"chunk": i, "size": m["size"], "sha256_manifest": m["sha256"]}
        probs += [f"audit: {p_}" for p_ in audit_unit(rec, cr, "package_parquet", i, jobs, cache)]
    carried = {f: {"object": o, **m} for o, fs in cr["carried"].items() for f, m in fs.items()}
    present = [str(p_) for p_ in _tree_files(v / "parquet")]
    unknown = [p_ for p_ in present if p_ not in produced and p_ not in carried]
    if unknown:
        probs.append(f"{len(unknown)} file(s) under parquet/ neither produced nor carried, e.g. {unknown[0]}")
    absent = [f for f in list(produced) + list(carried) if f not in set(present)]
    if absent:
        probs.append(f"{len(absent)} produced or carried file(s) absent, e.g. {absent[0]}")
    files = sorted(set(produced) | set(carried))

    def h(f):
        try:
            return f, sha256_file(f)
        except OSError as e:
            return f, f"error: {e}"
    with ThreadPoolExecutor(jobs_n) as ex:
        sha = dict(ex.map(h, files))
    for f, m in produced.items():
        if sha.get(f) != m["sha256_manifest"]:
            probs.append(f"{Path(f).name}: sha256 {sha.get(f)} != chunk manifest")
    for f, m in carried.items():
        try:
            now = stat_of(f)
        except OSError as e:
            probs.append(f"carried {Path(f).name}: {e}"); continue
        if any(now[k] != m[k] for k in ("realpath", "size", "mtime_ns", "inode")):
            probs.append(f"carried {Path(f).name}: changed since freezing")
    R = cr["release_events"]
    for obj in cr["objects"] + cr["carried_objects"]:
        d = obj_dir(cr, obj)
        wins = sorted(_window_of(Path(p_).name) or (-1, -1) for p_ in (sorted(map(str, d.iterdir())) if d.is_dir() else []))
        pos = 0
        for a_, b_ in wins:
            if a_ != pos:
                probs.append(f"{obj}: windows do not tile the release at event {pos} (next {a_}-{b_})"); break
            pos = b_ + 1
        if pos != R and not (obj in cr["carried_objects"] and pos > R and wins and wins[-1][0] < R):
            probs.append(f"{obj}: windows end at {pos - 1}, release is 0-{R - 1}")
    ver, vd = {}, frozen_vd
    summaries = {}
    for i in chunks:
        f = vd / f"chunk{i}.json"
        if not f.exists():
            probs.append(f"verification of chunk {i} missing"); continue
        try:
            doc, doc_sha = json_once(f)
        except ValueError as e:
            probs.append(f"verification of chunk {i} unreadable: {e}"); continue
        mine = {f_: m["sha256_manifest"] for f_, m in produced.items() if m["chunk"] == i}
        probs += [f"verification of chunk {i}: {x}" for x in verification_report_problems(rec, cr, i, doc, mine, geometry)]
        for path, hsh in ((doc.get("meta") or {}).get("shards") or {}).items():
            if path in sha and sha[path] != hsh:
                probs.append(f"verification of chunk {i}: {Path(path).name} has other bytes than released")
        ver[str(i)] = doc_sha
        sf = vd / f"chunk{i}.summary.json"
        summaries[str(sf)] = sha256_file(sf) if sf.exists() else None
        if summaries[str(sf)] is None or (doc.get("meta") or {}).get("summary_sha256") != summaries[str(sf)]:
            probs.append(f"verification of chunk {i}: summary {sf.name} missing or not the one the report wrote")
    red = vd / "release_reductions.json"
    if not red.exists():
        probs.append("release-wide reductions missing")
    else:
        d, red_sha = json_once(red)
        if not d.get("all_pass"):
            probs.append("release-wide reductions failed")
        probs += [f"release-wide reductions: {x}" for x in result_invariant_problems(d)]
        if (d.get("meta") or {}).get("summaries_sha256") != summaries:
            probs.append("release-wide reductions were computed from other summaries than these chunks'")
        if (d.get("meta") or {}).get("verifier_sha256") != rec["verifier"]["digests"]:
            probs.append("release-wide reductions ran another verifier")
        res_ = [r for r in d.get("results") or [] if isinstance(r, dict)]
        if sorted(r.get("check") for r in res_) != sorted(REDUCE_RESULTS) or next(r for r in res_ if r.get("check") == "release_complete").get(
                    "thresholds") != {"chunks": len(chunks), "events": cr["release_events"]} or \
                [r.get("thresholds", {}).get("mu") for r in res_ if r.get("check") == "pileup"] != [PILEUP_MU[cname]]:
            probs.append(f"release-wide reductions are not {REDUCE_RESULTS} with pileup at mu {PILEUP_MU[cname]}")
        ver["release_reductions"] = red_sha
    if rec.get("require_tracking_bound", True):
        tb, got = vd / "tracking_bound.json", {}
        tprobs = tracking_bound_problems(rec, cname, tb, got)
        probs += [f"P5: {x}" for x in tprobs]
        if not tprobs:
            ver["tracking_bound"] = got["sha256"]
    # r8: records frozen before r8 have no require_tracking_release and keep the earlier gate (C8 compatibility)
    if rec.get("require_tracking_release", False):
        trp, got = vd / "tracking_release.json", {}
        rprobs = tracking_release_problems(rec, cname, trp, jobs, got)
        probs += [f"P5 full release: {x}" for x in rprobs]
        if not rprobs:
            ver["tracking_release"] = got["sha256"]
    probs += [f"extension: {x}" for x in extension_release_problems(rec, cname, ver)]
    if rec.get("require_release_rehash"):
        got = {}
        hprobs = rehash_problems(rec, cname, vd / REHASH_NAME, got)
        probs += [f"re-hash: {x}" for x in hprobs]
        if not hprobs:
            ver["input_rehash"] = got["sha256"]
    dec, dprobs = decision_problems(rec, decision_files)
    probs += dprobs
    meta_files, mprobs = _meta_files(v, finalized)
    probs += mprobs
    if {os.path.realpath(v / r): h for r, h in meta_files.items() if r.startswith("geometry/")} != \
            ({os.path.realpath(geometry["path"]): geometry["sha256"]} if geometry else {}):
        probs.append("the geometry files to publish are not exactly the table chunk 0 recorded")
    return probs, {"files": files, "sha": sha, "produced": produced, "ver": ver, "dec": dec, "meta_files": meta_files}


TB_OBJECTS = ("particles", "tracker_simhits", "tracker_hits", "tracks")   # the per-run tables tracking-bound reads
# P5 rules of the verifier (chunk_verify.FROZEN_TRACKING["rule"]): "production" = lower bound of the efficiency change
# > -0.002 (PU0); "no_significant_loss" = 95% upper bound >= 0 in every conclusive bin (PU200, Daniel 2026-11-29)
P5_RULES = ("production", "no_significant_loss")
PILEUP_MU = {"hard_scatter": 0, "full_pileup": 200}
REDUCE_RESULTS = ("release_complete", "duplicate_hard_scatter", "tops", "top_decays", "period_homogeneity", "pileup")
# the signed D2 fake-rate exceptions (as verify/chunk_verify.py D2_FAKE_BINS)
D2_FAKE_BINS = {"full_pileup": ("pT[0.7,0.8) |eta|[1.0,2.0)", "pT[0.7,0.8) |eta|[2.0,2.5)", "pT[0.8,1.0) |eta|[1.0,2.0)"),
                "hard_scatter": ()}


def tracking_reference_files(vdir: str, runs: list[int], objects=None) -> list[Path]:
    """The per-run tables of the P5 population in a version dir (the files the verifier hashes)."""
    out = []
    for r in runs:
        for obj in (objects or TB_OBJECTS):
            out += sorted(p for p in Path(vdir, "runs", str(r), obj).glob("*.parquet") if not p.name.startswith("."))
    return out


def freeze_tracking_reference(spec: dict, cname: str, runs: list[int]) -> tuple[dict | None, list[str]]:
    """P5 reference population (v22) of a campaign: its directory and the sha256 of every per-run table of the frozen
    sample, recorded at freeze so the release gate can bind the reference the P5 report compared against."""
    ref = (spec.get("tracking_reference") or {}).get(cname)
    if not ref:
        return None, [f"{cname}: tracking_reference missing from the spec (the P5 reference version dir)"]
    files = tracking_reference_files(ref, runs)
    empty = [(r, o) for r in runs for o in TB_OBJECTS if not tracking_reference_files(ref, [r], objects=(o,))]
    if empty or not files:
        return None, [f"{cname}: tracking_reference {ref}: no table for {len(empty)} run/object pair(s), e.g. {empty[:3]}"]
    return {"version_dir": os.path.realpath(ref),
            "inputs_sha256": {str(f): sha256_file(f) for f in files}}, []


def tracking_population_problems(rec: dict, cname: str, meta: dict, jobs=None, resolved: dict | None = None,
                                 runs: list[int] | None = None) -> list[str]:
    """The populations a P5 report compared: the reference must be the frozen tracking_reference (directory and every
    table's sha256), the candidate the campaign's version dir with every table equal to the ACCEPTED digitization
    output of its run, the run size and release extent the campaign's (Codex r6 review, finding 2).
    resolved: the result's thresholds, i.e. the run size and release extent the verifier actually used; C7 (Codex r7
    finding 13): the resolved extent is compared even when the command line omitted it (the verifier then used its
    default). runs: the population's runs (default the frozen sample); for the full-release check every released run,
    with the reference tables of the frozen sample compared by sha256 and the others by set."""
    probs = []
    cr = camp(rec, cname)
    fref = (rec.get("tracking_reference") or {}).get(cname)
    sample = (rec.get("frozen_tracking_sample") or {}).get(cname) or []
    runs = sample if runs is None else runs
    if not fref:
        return ["the launch record has no tracking_reference for this campaign"]
    if os.path.realpath(str(meta.get("ref_version_dir"))) != fref["version_dir"]:
        probs.append(f"reference {meta.get('ref_version_dir')} is not the frozen {fref['version_dir']}")
    if os.path.realpath(str(meta.get("cand_version_dir"))) != os.path.realpath(cr["version_dir"]):
        probs.append(f"candidate {meta.get('cand_version_dir')} is not the campaign version dir {cr['version_dir']}")
    if os.path.realpath(str(meta.get("ref_version_dir"))) == os.path.realpath(str(meta.get("cand_version_dir"))):
        probs.append("reference and candidate are the same directory")
    cmd = meta.get("cmd") or {}
    resolved = resolved or {}
    rs = resolved.get("run_size", cmd.get("run_size"))
    if resolved.get("run_size") is None and rec.get("mode"):
        probs.append("the report does not state the run size it used (thresholds.run_size)")
    if rs != cr.get("run_size") or (cmd.get("run_size") is not None and cmd.get("run_size") != cr.get("run_size")):
        probs.append(f"run size {rs} (command line {cmd.get('run_size')}) != {cr.get('run_size')}")
    rel = resolved.get("release_events")
    if rel is None:
        probs.append("the report does not state the release extent it used (thresholds.release_events)")
    elif rel != cr.get("release_events"):
        probs.append(f"release extent {rel} used by the verifier != {cr.get('release_events')}")
    if cmd.get("release_events") is not None and cmd.get("release_events") != cr.get("release_events"):
        probs.append(f"release extent {cmd.get('release_events')} on the command line != {cr.get('release_events')}")
    got = meta.get("inputs_sha256") or {}
    ref_dir, cand_dir = str(meta.get("ref_version_dir")), str(meta.get("cand_version_dir"))
    ref_got = {k: v for k, v in got.items() if k.startswith(ref_dir.rstrip("/") + "/")}
    cand_got = {k: v for k, v in got.items() if k.startswith(cand_dir.rstrip("/") + "/")}
    if len(ref_got) + len(cand_got) != len(got):
        probs.append("inputs outside the reference and candidate dirs")
    want_ref = {os.path.realpath(k): v for k, v in (fref.get("inputs_sha256") or {}).items()}
    ref_real = {os.path.realpath(k): v for k, v in ref_got.items()}
    if list(runs) == list(sample):
        if ref_real != want_ref:
            probs.append("reference tables differ from the frozen tracking_reference (set or sha256)")
    else:
        if {k: ref_real.get(k) for k in want_ref} != want_ref:
            probs.append("reference tables of the frozen sample differ from the frozen tracking_reference (sha256)")
        want_set = {os.path.realpath(f) for f in tracking_reference_files(fref["version_dir"], runs)}
        empty = [(r, o) for r in runs for o in TB_OBJECTS if not list(Path(fref["version_dir"], "runs", str(r), o).glob("*.parquet"))]
        if set(ref_real) != want_set or empty:
            probs.append("reference tables are not every per-run table of the frozen reference for these runs"
                         + (f" (no tables for {empty[:3]})" if empty else ""))
    # every reference table read is in the reference manifest and still that file on disk
    man = (rec.get("reference_manifest") or {}).get("files")
    if man is not None:
        bad = sorted(k for k, h in ref_real.items() if (man.get(k) or {}).get("sha256") != h)
        if bad:
            probs.append(f"{len(bad)} reference table(s) read are not in the reference manifest or differ from it "
                         f"(sha256), e.g. {bad[0]}")
        probs += vm.manifest_file_problems(man, sorted(ref_real), _is_production_cached(rec), "reference tables now")
    elif _is_production_cached(rec):
        probs.append("the launch record has no reference manifest (freeze --reference-manifest)")
    want_cand = {}
    for r in runs:
        st = unit_state(rec, cr, "digitization", int(r), jobs)
        if st["state"] != "accepted":
            probs.append(f"candidate run {r}: digitization not accepted ({st['state']})")
            continue
        base = Path(cr["version_dir"]) / "runs" / str(r)
        have = set()
        for e in st["rec"].get("outputs") or []:
            if str(e.get("path", "")).split("/")[0] in TB_OBJECTS and str(e.get("path", "")).endswith(".parquet"):
                want_cand[os.path.realpath(base / e["path"])] = e.get("sha256")
                have.add(str(e["path"]).split("/")[0])
        if have != set(TB_OBJECTS):
            probs.append(f"candidate run {r}: accepted digitization lists no table for {sorted(set(TB_OBJECTS) - have)}")
    if {os.path.realpath(k): v for k, v in cand_got.items()} != want_cand:
        probs.append("candidate tables differ from the accepted digitization outputs (set or sha256)")
    return probs


def tracking_bound_problems(rec: dict, cname: str, tb: Path, got: dict | None = None) -> list[str]:
    """P5 binds only as the verifier's production_tracking_bound result for THIS campaign, the frozen run list and
    this launch record, passing, with at least one conclusive bin (Codex re-review finding 1/3).
    Compatibility of older records (C8, Codex r7 finding 13; the schema stays colliderml.v23.launch/1): a record that
    requires P5 but was frozen before r7 has no tracking_p5_rule and now FAILS this binding (fail-closed, by design);
    re-freeze it with a spec naming the rule. Records frozen before r8 have no mode and no require_tracking_release:
    they keep the sample-only P5 gate, and production_record_problems refuses them for production roots. Historical
    digitization configs without seed_sigma_scattering keep sigma 5, and records without frozen seed settings get no
    retroactive read-back check. Reports written before r8 lack thresholds.run_size (the command line's is used)."""
    if not tb.exists():
        return ["tracking_bound.json missing"]
    try:
        doc, sha = json_once(tb)
    except (OSError, ValueError) as e:
        return [f"unreadable: {e}"]
    if got is not None:
        got["sha256"] = sha
    probs = []
    meta = doc.get("meta") or {}
    res = [r for r in doc.get("results") or [] if isinstance(r, dict) and r.get("check") == "production_tracking_bound"]
    if len(res) != 1 or len(doc.get("results") or []) != 1:
        probs.append("not a production_tracking_bound result")
    if not doc.get("all_pass") or not (res and res[0].get("pass")):
        probs.append("failed")
    probs += result_invariant_problems(doc, need_units=True)
    if meta.get("campaign") != cname:
        probs.append(f"for campaign {meta.get('campaign')}")
    if rec.get("mode") and not meta.get("launch_record"):
        probs.append("the sample report was not made with --launch-record (extent and reference manifest from it)")
    want = (rec.get("frozen_tracking_sample") or {}).get(cname)
    if not want or meta.get("runs") != want:
        probs.append(f"run list {str(meta.get('runs'))[:60]} is not the frozen sample {str(want)[:60]}")
    if meta.get("launch_digest") != rec["digest"]:
        probs.append("not bound to this launch record")
    if meta.get("verifier_sha256") != rec["verifier"]["digests"]:
        probs.append("another verifier")
    n = ((res[0].get("info") or {}).get("n_conclusive_p5_bins") if res else None)
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        probs.append(f"{n} conclusive P5 bins")
    want_rule = (rec.get("tracking_p5_rule") or {}).get(cname)
    got_rule = ((res[0].get("thresholds") or {}).get("rule") if res else None)
    if want_rule not in P5_RULES:
        probs.append(f"the launch record has no P5 rule for {cname} (tracking_p5_rule)")
    elif got_rule != want_rule:
        probs.append(f"P5 rule {got_rule!r} is not the frozen {want_rule!r}")
    if res and rec.get("mode"):
        th0, cr0 = res[0].get("thresholds") or {}, camp(rec, cname)
        if th0.get("runs") != want:
            probs.append("the result's population (thresholds.runs) is not the frozen sample")
        n_ev = sum(max(0, min(cr0["run_size"], cr0["release_events"] - r_ * cr0["run_size"])) for r_ in (want or []))
        if (res[0].get("info") or {}).get("paired_events") != n_ev:
            probs.append(f"{(res[0].get('info') or {}).get('paired_events')} paired events, the frozen sample has {n_ev}")
        probs += p5_evidence_problems(res[0], want_rule)
    probs += tracking_population_problems(rec, cname, meta, resolved=(res[0].get("thresholds") or {}) if res else {})
    return probs


def tracking_release_problems(rec: dict, cname: str, tr: Path, jobs=None, got: dict | None = None) -> list[str]:
    """C1 (Codex r7 finding 1, R-new-2): the full-release P5 report binds only as the verifier's
    release_tracking_check for THIS campaign and launch record, run by the frozen verifier, passing (which includes
    no P4/P6/P7 failure outside the D2 bins), over runs 0..ceil(release / run size) - 1 with every released event
    paired, the frozen rule, the frozen reference dir (sample tables by sha256, every other run's tables present) and
    the candidate tables equal to the ACCEPTED digitization outputs of every run."""
    if not tr.exists():
        return ["tracking_release.json missing (full-release P5 check, PRODUCTION_PLAN section 7)"]
    try:
        doc, sha = json_once(tr)
    except (OSError, ValueError) as e:
        return [f"unreadable: {e}"]
    if got is not None:
        got["sha256"] = sha
    cr = camp(rec, cname)
    probs = []
    meta = doc.get("meta") or {}
    res = [r for r in doc.get("results") or [] if isinstance(r, dict) and r.get("check") == "release_tracking_check"]
    if len(res) != 1 or len(doc.get("results") or []) != 1:
        return ["not a release_tracking_check result"]
    r0 = res[0]
    th, info = r0.get("thresholds") or {}, r0.get("info") or {}
    if not doc.get("all_pass") or not r0.get("pass"):
        probs.append("failed")
    # no P4/P6/P7 failure outside the D2 bins
    probs += result_invariant_problems(doc, need_units=True)
    probs += p5_evidence_problems(r0, (rec.get("tracking_p5_rule") or {}).get(cname))
    other, d2 = info.get("gate_details_other"), info.get("d2_exceptions_used")
    if not isinstance(other, list) or not isinstance(d2, list):
        probs.append("the report does not list its P4/P6/P7 findings (gate_details_other, d2_exceptions_used)")
    else:
        allowed = tuple(f"P6 {b}: fake change" for b in D2_FAKE_BINS[cname])     # the signed list, not the report's
        outside = [d for d in other if d not in d2 or not str(d).startswith(allowed or ("\0",))]
        if outside:
            probs.append(f"{len(outside)} P4/P6/P7 failure(s) outside the signed exceptions, e.g. {str(outside[0])[:120]}")
    if meta.get("campaign") != cname:
        probs.append(f"for campaign {meta.get('campaign')}")
    if meta.get("launch_digest") != rec["digest"]:
        probs.append("not bound to this launch record")
    if meta.get("verifier_sha256") != rec["verifier"]["digests"]:
        probs.append("another verifier")
    runs = reference_runs(rec, cname, cr["run_size"], cr["release_events"])
    if not runs or th.get("runs") != runs or meta.get("runs") != runs:
        probs.append(f"run list is not every paired released run {runs[:1]}-{runs[-1:]}")
    n_ev = sum(max(0, min(cr["run_size"], cr["release_events"] - r_ * cr["run_size"])) for r_ in runs)
    if info.get("paired_events") != n_ev:
        probs.append(f"{info.get('paired_events')} paired events, the paired runs of the release have {n_ev}")
    n = info.get("n_conclusive_p5_bins")
    if not isinstance(n, int) or n <= 0:
        probs.append(f"{n} conclusive P5 bins")
    want_rule = (rec.get("tracking_p5_rule") or {}).get(cname)
    if want_rule not in P5_RULES or th.get("rule") != want_rule:
        probs.append(f"P5 rule {th.get('rule')!r} is not the frozen {want_rule!r}")
    probs += tracking_population_problems(rec, cname, meta, jobs, resolved=th, runs=runs)
    return probs


def decision_problems(rec: dict, decision_files) -> tuple[dict, list[str]]:
    """Each decision record given must be one the launch record names (approved_decision_records, from the lead's
    authorization) with the same sha256; at least one."""
    approved = rec.get("approved_decision_records") or {}
    probs, dec = [], {}
    if not decision_files:
        probs.append("no decision record bound (--decision)")
    if not approved:
        probs.append("the launch record names no approved decision records (freeze --authorization)")
    norm = {os.path.realpath(k): h for k, h in approved.items()}
    for f in decision_files:
        h = sha256_file(f) if Path(f).exists() else None
        dec[os.path.realpath(f)] = h
        if norm.get(os.path.realpath(f)) is None:
            probs.append(f"decision {f} is not an approved decision record of the launch record")
        elif norm[os.path.realpath(f)] != h:
            probs.append(f"decision {f} changed since its approval (sha256)")
    absent = sorted(set(norm) - {os.path.realpath(f) for f in decision_files})
    if decision_files and absent:
        probs.append(f"{len(absent)} approved decision record(s) not given (--decision), e.g. {absent[0]}")
    return dec, probs


# ------------------------------------------------------------------------------------------------ re-hash
REHASH_NAME = "input_rehash.json"
REHASH_SCHEMA = "colliderml.v23.rehash/1"


def rehash_expected(rec: dict, cname: str) -> dict:
    """realpath -> frozen sha256 of everything the campaign reads from outside: every parent file with a frozen
    sha256 (the Release 1 Geant4 inputs, generator_particles), the truth base, and the campaign's reference tables."""
    cr = camp(rec, cname)
    want = {}
    for ps in (cr.get("parents") or {}).values():
        for e in ps.values():
            for f in (e.get("files") or {}).values():
                if f.get("sha256"):
                    want[f["realpath"]] = f["sha256"]
    for m in ((cr.get("truth_base") or {}).get("shards") or {}).values():
        if m.get("sha256"):
            want[m["realpath"]] = m["sha256"]
    man = rec.get("reference_manifest") or {}
    want.update({f: man["files"][f]["sha256"] for f in (man.get("campaigns") or {}).get(cname, []) if f in man["files"]})
    return want


def rehash(rec: dict, cname: str, workers: int) -> int:
    """Full re-hash before a release: every file of rehash_expected is read again and compared with the launch
    record; writes <verification dir>/input_rehash.json (an earlier one is moved aside). The journal only resumes an
    interrupted re-hash: it is removed once the receipt is written, so the next re-hash reads every byte again."""
    cr = camp(rec, cname)
    out_p = Path(cr.get("verification_dir") or Path(cr["version_dir"]) / "verification") / REHASH_NAME
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.exists():
        os.rename(out_p, f"{out_p}.superseded.{datetime.datetime.utcnow().strftime('%Y%m%dT%H%M%S')}.{os.getpid()}")
    want = rehash_expected(rec, cname)
    journal = out_p.with_name(f"input_rehash.{rec['digest'][:16]}.journal")
    res = vm.hash_files(sorted(want), str(journal), workers)
    bad = [f"{f}: {(res['entries'].get(f) or {}).get('sha256')} != frozen {h}" for f, h in sorted(want.items())
           if (res["entries"].get(f) or {}).get("sha256") != h]
    doc = {"schema": REHASH_SCHEMA, "campaign": cname, "launch_digest": rec["digest"], "n_files": len(want),
           "expected_sha256": hashlib.sha256(canonical(want)).hexdigest(), "mismatches": bad[:200],
           "n_mismatches": len(bad), "errors": res["errors"][:200], "all_match": bool(want) and not bad and not res["errors"],
           "written_utc": datetime.datetime.utcnow().isoformat() + "Z",
           "stat": {f: [e.get("size"), e.get("mtime_ns"), e.get("inode")] for f, e in res["entries"].items() if f in want}}
    tmp = out_p.with_name(f".{out_p.name}.tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    journal.unlink(missing_ok=True)
    os.replace(tmp, out_p)
    print("\n".join((bad + res["errors"])[:50]))
    print(f"rehash {cname}: {len(want)} file(s), {len(bad)} mismatch(es), {len(res['errors'])} error(s) -> {out_p}")
    return 0 if doc["all_match"] else 1


def rehash_problems(rec: dict, cname: str, path: Path, got: dict | None = None) -> list[str]:
    """The re-hash receipt binds only for this launch record and campaign, over exactly the frozen file set, with
    every sha256 equal; one read (got["sha256"] = the hash of the bytes validated)."""
    if not Path(path).exists():
        return [f"{Path(path).name} missing (v23_control.py rehash)"]
    try:
        doc, sha = json_once(path)
    except (OSError, ValueError) as e:
        return [f"unreadable: {e}"]
    if got is not None:
        got["sha256"] = sha
    want = rehash_expected(rec, cname)
    probs = []
    if doc.get("schema") != REHASH_SCHEMA or doc.get("campaign") != cname or doc.get("launch_digest") != rec["digest"]:
        probs.append("not a re-hash receipt of this campaign and launch record")
    if doc.get("all_match") is not True or doc.get("n_mismatches") != 0 or doc.get("mismatches") != [] \
            or doc.get("errors") != []:
        probs.append("the re-hash found files that differ from the launch record")
    if doc.get("n_files") != len(want) or doc.get("expected_sha256") != hashlib.sha256(canonical(want)).hexdigest():
        probs.append("the re-hash covered another file set than the launch record's")
    st = doc.get("stat") if isinstance(doc.get("stat"), dict) else {}
    ro = is_production_record(rec)
    changed = sorted(set(st) ^ set(want)) + [f for f in want if (_stat3(f, ro) or 0) != st.get(f)]
    if changed:                         # the files re-hashed are still those files, read-only
        probs.append(f"{len(changed)} file(s) changed, replaced or made writable since the re-hash, e.g. {changed[0]}")
    return probs


def _stat3(f, read_only: bool) -> list | None:
    """[size, mtime_ns, inode]; None when missing or, for a production record, writable."""
    try:
        st = os.stat(f)
    except OSError:
        return None
    return None if read_only and st.st_mode & 0o222 else [st.st_size, st.st_mtime_ns, st.st_ino]


def release_inventory(rec, cname, out, verification_dir, decision_files, jobs_n) -> int:
    """RELEASE_MANIFEST of one campaign, written only if every condition of release_problems holds: finalized and
    frozen; every run-stage unit and chunk accepted and bound by the exact audit, outputs in place; every file under
    parquet/ produced (sha256 == accepted chunk manifest) or frozen carried, nothing else, windows tiling the
    release; each chunk's verification current and binding (verification_report_problems); the reductions bound to
    these summaries; P5 bound; approved decision records; the public card, configs and marker hashed."""
    cr = camp(rec, cname)
    v = Path(cr["version_dir"])
    pre = [f"live identity: {x}" for x in check(rec, images=False)] + publication_root_problems(rec, out)
    probs, D = release_problems(rec, cname, verification_dir, decision_files, jobs_n, finalized=True)
    probs = pre + probs
    if probs:
        print("\n".join(probs[:200]))
        print(f"inventory: {len(probs)} problem(s); no manifest written")
        return 1
    files, sha, produced = D["files"], D["sha"], D["produced"]
    man = {"schema": "colliderml.v23.release/1", "campaign": cname, "launch_record_digest": rec["digest"],
           "approved_sha": rec["approved_sha"], "continues": rec.get("continues") or [],
           "written_utc": datetime.datetime.utcnow().isoformat() + "Z",
           "release_events": cr["release_events"], "objects": cr["objects"] + cr["carried_objects"],
           "files": {str(Path(f).relative_to(v / "parquet")): {"sha256": sha[f], "size": os.path.getsize(f),
                                                               "kind": "produced" if f in produced else "carried",
                                                               "realpath": os.path.realpath(f)} for f in files},
           "meta_files": D["meta_files"],
           "verification_sha256": D["ver"], "decisions_sha256": D["dec"],
           "run_products_retained_privately": str(v / "runs")}
    man["digest"] = _manifest_digest(man)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o440)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(man, indent=1, sort_keys=True) + "\n")
    print(f"inventory: {len(files)} files, manifest {out} ({man['digest']})")
    return 0


def _check_tree_against(man: dict, root: Path, jobs_n: int) -> list[str]:
    probs = []
    present = {str(p_.relative_to(root)) for p_ in _tree_files(root)}
    want = set(man["files"])
    if present != want:
        probs.append(f"file set differs from the manifest: {len(present - want)} extra, {len(want - present)} missing")

    def h(r):
        try:
            return r, sha256_file(root / r)
        except OSError as e:
            return r, f"error: {e}"
    with ThreadPoolExecutor(jobs_n) as ex:
        got = dict(ex.map(h, sorted(want & present)))
    probs += [f"{r}: sha256 {s_[:16]} differs from the manifest" for r, s_ in got.items() if s_ != man["files"][r]["sha256"]]
    return probs


def _check_meta_against(man: dict, root: Path) -> list[str]:
    probs = []
    for rel, h in (man.get("meta_files") or {}).items():
        q = root / rel
        if not q.is_file() or sha256_file(q) != h:
            probs.append(f"public file {rel} missing or not the manifest's bytes")
    return probs


def _baseline_problems(rec: dict, cr: dict) -> list[str]:
    """Parents, carried shards and the truth base still as frozen (stat), after a rollback."""
    probs = []
    for r in cr.get("parents") or {}:
        for name in cr.get("parent_names") or []:
            probs += _parent_current(cr, int(r), name)
    for o, fs in (cr.get("carried") or {}).items():
        for f, m in fs.items():
            try:
                now = stat_of(f)
            except OSError as e:
                probs.append(f"carried {Path(f).name}: {e}"); continue
            if any(now[k] != m[k] for k in ("realpath", "size", "mtime_ns", "inode")):
                probs.append(f"carried {Path(f).name}: changed since freezing")
    for f, m in ((cr.get("truth_base") or {}).get("shards") or {}).items():
        try:
            now = stat_of(f)
        except OSError as e:
            probs.append(f"truth base {Path(f).name}: {e}"); continue
        if any(now[k] != m[k] for k in ("realpath", "size", "mtime_ns", "inode")):
            probs.append(f"truth base {Path(f).name}: changed since freezing")
    return probs


def verification_receipt_problems(rec: dict, cname: str, man: dict) -> list[str]:
    """Publication re-validates the evidence of the manifest: every required report listed with its sha256 as now,
    and the tracking binders evaluated again."""
    cr = camp(rec, cname)
    vd = Path(cr.get("verification_dir") or Path(cr["version_dir"]) / "verification").resolve()
    ver = man.get("verification_sha256")
    if not isinstance(ver, dict):
        return ["the manifest has no verification_sha256"]
    names = {"release_reductions": "release_reductions.json", "tracking_bound": "tracking_bound.json",
             "tracking_release": "tracking_release.json", "input_rehash": REHASH_NAME}
    need = {str(i) for i in units_of(cr, "package_parquet")} | {"release_reductions"}
    need |= {"tracking_bound"} if rec.get("require_tracking_bound", True) else set()
    need |= {"tracking_release"} if rec.get("require_tracking_release", False) else set()
    need |= {"input_rehash"} if rec.get("require_release_rehash") else set()
    need |= {"extension_blocks"} if ext_settings(rec, cname) else set()
    probs = [f"the manifest lacks the verification evidence {k}" for k in sorted(need - set(ver))]
    if "extension_blocks" in ver:       # every block report again, with the hashes the inventory recorded
        now = {}
        probs += [f"extension: {x}" for x in extension_release_problems(rec, cname, now)]
        if now.get("extension_blocks") != ver["extension_blocks"]:
            probs.append("extension block reports changed since the inventory")
    red = {}
    for k, h in sorted(ver.items()):
        if k == "extension_blocks":
            continue
        f = vd / (names[k] if k in names else f"chunk{k}.json")
        if k == "input_rehash":                # the receipt as inventory saw it, and the files still as it says
            got = {}
            probs += [f"re-hash: {x}" for x in rehash_problems(rec, cname, f, got)]
            if got.get("sha256") != h:
                probs.append(f"verification evidence {f.name} changed since the inventory (sha256)")
            continue
        if k == "release_reductions":          # one read: the summaries checked below are those of these bytes
            try:
                doc, now = json_once(f)
                red = doc.get("meta") or {}
            except (OSError, ValueError) as e:
                probs.append(f"verification evidence {f.name}: {e}"); continue
            if now != h:
                probs.append(f"verification evidence {f.name} changed since the inventory (sha256)")
            continue
        try:
            now = sha256_file(f)
        except OSError as e:
            probs.append(f"verification evidence {f.name}: {e}"); continue
        if now != h:
            probs.append(f"verification evidence {f.name} changed since the inventory (sha256)")
    # the summaries the reduction was computed from and the approved decision records, as at the inventory
    for p_, h in (red.get("summaries_sha256") or {}).items():
        if not Path(p_).is_file() or sha256_file(p_) != h:
            probs.append(f"summary {p_} missing or changed since the inventory")
    dec, dprobs = decision_problems(rec, list(man.get("decisions_sha256") or []))
    probs += [f"decision record: {x}" for x in dprobs]
    if dec != (man.get("decisions_sha256") or {}):
        probs.append("decision records changed since the inventory")
    if not probs and rec.get("require_tracking_bound", True):
        probs += [f"P5: {x}" for x in tracking_bound_problems(rec, cname, vd / "tracking_bound.json")]
    if not probs and rec.get("require_tracking_release", False):
        probs += [f"P5 full release: {x}" for x in tracking_release_problems(rec, cname, vd / "tracking_release.json")]
    return probs


def release_publish(rec, cname, manifest, published_root, min_free_inodes, jobs_n, manifest_digest=None) -> int:
    """Publication as one transaction: the manifest bytes are read ONCE, checked (digest, campaign, launch record)
    and those bytes are published; the staging tree and the public files are rehashed against it; produced shards
    become read-only; an intent file next to the target is written before the hidden assembly directory exists, so
    every interruption point is visible to rollback; the card, configs and marker are copied in, parquet/ is moved
    in, and one rename of the assembly directory to the target is the publication point. A failure before it
    moves everything back."""
    cr = camp(rec, cname)
    v = Path(cr["version_dir"])
    raw = Path(manifest).read_bytes()
    man = json.loads(raw)
    probs = release_preflight(rec, cname, published_root, min_free_inodes)
    if man.get("digest") != _manifest_digest(man):
        probs.append("manifest digest does not match its content")
    if (is_production_record(rec) or under_production_root(published_root)) and man.get("digest") != manifest_digest:
        probs.append("a production publication needs --manifest-digest, the digest the inventory printed")
    if man.get("launch_record_digest") != rec["digest"] or man.get("campaign") != cname:
        probs.append(f"manifest is for {man.get('campaign')} / launch {str(man.get('launch_record_digest'))[:12]}")
    if not (v / rp.FREEZE).exists():
        probs.append(f"{v / rp.FREEZE} missing: the version must stay frozen after finalization")
    probs += verification_receipt_problems(rec, cname, man)
    links = [x for d in ("parquet", "geometry") for x in [v / d, *(v / d).rglob("*")] if x.is_symlink()]   # a moved relative link would resolve elsewhere
    if links:
        probs.append(f"{len(links)} produced path(s) are symlinks, e.g. {links[0]}: publication moves real files only")
    if not probs:
        probs += _check_tree_against(man, v / "parquet", jobs_n)
        probs += _check_meta_against(man, v)
    if probs:
        print("\n".join(probs[:100]))
        return 1
    import shutil
    tgt = _published_dir(cr, published_root)
    txid = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%S") + f".{os.getpid()}"
    tmp = tgt.parent / f".{tgt.name}.publishing.{txid}"
    intent = tgt.parent / f".{tgt.name}.publishing.{txid}.intent"
    for rel, m in man["files"].items():
        p_ = v / "parquet" / rel
        if m["kind"] == "produced":
            os.chmod(p_, 0o444)
    tgt.parent.mkdir(parents=True, exist_ok=True)
    txrec = {"from": str(v), "manifest_digest": man["digest"], "txid": txid, "host": socket.gethostname(),
             "utc": datetime.datetime.utcnow().isoformat() + "Z"}
    intent.write_text(json.dumps(txrec))
    os.mkdir(tmp)
    moved = False
    try:
        (tmp / "RELEASE_MANIFEST.json").write_bytes(raw)
        (tmp / ".published").write_text(json.dumps(txrec))
        for rel in man.get("meta_files") or {}:
            dst = tmp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(v / rel, dst)
            os.chmod(dst, 0o444)            # published files are read-only, as the shards
        os.rename(v / "parquet", tmp / "parquet"); moved = True
        os.rename(tmp, tgt)                                 # publication point
    except BaseException:
        if moved and (tmp / "parquet").exists():
            os.rename(tmp / "parquet", v / "parquet")
        if tmp.exists():
            shutil.rmtree(tmp)                              # only the copies and the transaction files are left
        intent.unlink(missing_ok=True)
        raise
    intent.unlink(missing_ok=True)
    print(f"published {tgt} (transaction {txid})")
    return 0


def release_verify_bytes(rec, cname, published_root, remote_listing, jobs_n, no_portal=False) -> int:
    cr = camp(rec, cname)
    tgt = _published_dir(cr, published_root)
    man = json.loads((tgt / "RELEASE_MANIFEST.json").read_text())
    probs = []
    if man.get("digest") != _manifest_digest(man) or man.get("launch_record_digest") != rec["digest"]:
        probs.append("published manifest is not the one of this launch record")
    want_top = {".published", "RELEASE_MANIFEST.json", "parquet"} | {r.split("/", 1)[0] for r in man.get("meta_files") or {}}
    top = sorted(p_.name for p_ in tgt.iterdir())
    if set(top) != want_top:
        probs.append(f"published version dir holds {top}, expected {sorted(want_top)}")
    probs += _check_tree_against(man, tgt / "parquet", jobs_n)
    probs += _check_meta_against(man, tgt)
    if remote_listing:
        remote = json.loads(Path(remote_listing).read_text())
        allowed = {**{r: m["sha256"] for r, m in man["files"].items()}, **(man.get("meta_files") or {})}
        probs += [f"portal {r}: {remote.get(r)} != {m['sha256']}" for r, m in man["files"].items() if remote.get(r) != m["sha256"]]
        probs += [f"portal {r}: {remote.get(r)} != {h}" for r, h in (man.get("meta_files") or {}).items()
                  if (r in remote or r.startswith("geometry/")) and remote.get(r) != h]
        extra = sorted(set(remote) - set(allowed))
        if extra:
            probs.append(f"portal lists {len(extra)} entr(y/ies) outside the manifest, e.g. {extra[0]}")
    elif not no_portal or rec.get("mode") == "production":       # --no-portal: local rehearsals only
        probs.append("no portal listing given (--remote-listing); pass --no-portal only for a local rehearsal")
    print("\n".join(probs[:100]) or f"verify-bytes: {len(man['files'])} files equal to the manifest")
    return 1 if probs else 0


def release_rollback(rec, cname, published_root, jobs_n: int = 16) -> int:
    """Undo a publication (visible target) or an interrupted one (hidden assembly directory, with or without its
    .published record, found through the intent file written before it): parquet/ goes back to the staging version
    dir, the published copies and skeleton are removed; then the restored tree is rehashed against the manifest and
    the parents, carried shards and truth base are checked against the frozen baseline."""
    import shutil
    cr = camp(rec, cname)
    v = Path(cr["version_dir"])
    tgt = _published_dir(cr, published_root)
    hit = publication_root_problems(rec, published_root, tgt)
    if hit:
        print("\n".join(hit))
        return 1
    if not tgt.parent.exists():
        print(f"nothing published from {v} under {tgt.parent}")
        return 1
    intents = {}
    for f in sorted(tgt.parent.glob(f".{tgt.name}.publishing.*.intent")):
        try:
            intents[str(f)[: -len(".intent")]] = (f, json.loads(f.read_text()))
        except ValueError:
            intents[str(f)[: -len(".intent")]] = (f, {})
    cands = [tgt] + sorted(p_ for p_ in tgt.parent.glob(f".{tgt.name}.publishing.*") if p_.is_dir())
    done, mans, probs = 0, [], []
    for d in cands:
        if not d.exists():
            continue
        pub = d / ".published"
        src = None
        if pub.exists():
            try:
                src = json.loads(pub.read_text()).get("from")
            except ValueError:
                src = None
        if src is None and str(d) in intents:
            src = intents[str(d)][1].get("from")
        if src != str(v):
            continue
        if (d / "RELEASE_MANIFEST.json").exists():
            try:
                mans.append(json.loads((d / "RELEASE_MANIFEST.json").read_text()))
            except ValueError:
                pass
        if (d / "parquet").exists():
            if (v / "parquet").exists():
                print(f"{v / 'parquet'} exists; refusing to roll back {d}")
                return 1
            os.rename(d / "parquet", v / "parquet")
        shutil.rmtree(d)                     # the manifest copy, .published and the public-file copies
        if str(d) in intents:
            intents[str(d)][0].unlink(missing_ok=True)
        print(f"rolled back {d} -> {v / 'parquet'}")
        done += 1
    for key, (f, doc) in intents.items():   # an intent whose directory was never created
        if not Path(key).exists() and doc.get("from") == str(v):
            f.unlink(missing_ok=True)
            print(f"removed the intent {f.name} of a publication that never created its directory")
            done += 1
    if not done:
        print(f"nothing published from {v} under {tgt.parent}")
        return 1
    if not (v / "parquet").is_dir():
        probs.append(f"{v / 'parquet'} missing after the rollback")
    elif mans:
        probs += _check_tree_against(mans[0], v / "parquet", jobs_n)
    probs += _baseline_problems(rec, cr)
    if probs:
        print("\n".join(probs[:100]))
        print("rollback done; the restored staging or the frozen baseline differs (see above)")
        return 1
    return 0


# ------------------------------------------------------------------------------------------------ worker side
def unit_check(rec: dict, config: str, units: str) -> int:
    """Run by run_runs_interactive.sh on each execution node before it writes anything: the live identity on this
    node (code, env, configs, images), the stage config and archive as frozen, and for each unit of the wave the
    same rule dispatch applied (state, failure count, upstream accepted, in place and bound)."""
    raw = yaml.safe_load(Path(config).read_text())
    cname, stage = raw.get("campaign"), raw.get("stage")
    probs = check(rec, images=True)
    cr = rec["campaigns"].get(cname)
    if cr is None or stage not in cr["stages"]:
        print(f"unit-check: {cname}/{stage} is not in the launch record")
        return 1
    fz = cr["stages"][stage]
    if sha256_file(config) != fz["config_sha256"]:
        probs.append(f"{config}: not the frozen {cname}/{stage} config")
    if driver_tarball(raw, stage) != fz.get("tarball"):
        probs.append(f"archive {driver_tarball(raw, stage)} is not the frozen {fz.get('tarball')}")
    try:
        us = [int(x) for x in units.split(",") if x]
    except ValueError:
        us, probs = [], probs + [f"invalid unit list {units!r}"]
    expected = set(units_of(cr, stage))
    jobs, cache = live_jobs(), {}
    if is_production_record(rec):
        probs += staging_marker_problems(cname, cr)
    probs += first_block_problems(rec, cname, stage, [u for u in us if u in expected])
    probs += extension_gate_problems(rec, cname, stage, [u for u in us if u in expected])
    for u in us:
        if u not in expected:
            probs.append(f"{stage} {u}: not an expected unit")
            continue
        probs += unit_dispatch_problems(rec, cr, stage, u, jobs, cache)
    print("\n".join(probs) or f"unit-check {cname}/{stage} {units}: ok on {socket.gethostname()}")
    return 1 if probs else 0


def verify_chunk_cmd(rec: dict, record_path: str, cname: str, i: int, tmpdir: str | None) -> int:
    """One chunk verification with the frozen verifier: arguments derived from the launch record (objects, carried,
    contracts, truth base, the accepted chunk record as source manifest). An earlier report of the chunk is moved to
    <verification>/attempts/ first (never overwritten)."""
    cr = camp(rec, cname)
    probs = check(rec, images=False)
    jobs = live_jobs()
    probs += unit_dispatch_problems(rec, cr, VERIFY, i, jobs, {})
    if probs:
        print("\n".join(probs[:50]))
        print(f"verify-chunk {cname} {i}: refused")
        return 1
    st = unit_state(rec, cr, "package_parquet", i, jobs)
    out, summary, log = _verification_paths(cr, i)
    out.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%S") + f".{os.getpid()}"
    for f in (out, summary, log):
        if f.exists():
            (out.parent / "attempts").mkdir(exist_ok=True)
            os.rename(f, out.parent / "attempts" / f"{f.name}.{stamp}")
    v = Path(cr["version_dir"])
    vdir = Path(rec["verifier"]["dir"])
    cmd = [sys.executable, "-B", str(vdir / "chunk_verify.py"), "chunk", "--release-root", str(v), "--prefix", cr["prefix"],
           "--runs-root", str(v / "runs"), "--objects", ",".join(list(cr["objects"]) + list(cr["carried_objects"])),
           "--out", str(out), "--chunk", str(i), "--chunk-size", str(cr["chunk_size"]),
           "--release-events", str(cr["release_events"]), "--run-size", str(cr["run_size"]),
           "--particles-contract", cr["verify"]["particles_contract"], "--contracts", str(vdir / "contracts"),
           "--summary", str(summary), "--carried", ",".join(cr["carried_objects"]), "--launch-digest", rec["digest"],
           "--launch-record", str(Path(record_path).resolve()), "--campaign", cname, "--manifest", st["record"]]
    if cr.get("truth_base"):
        cmd += ["--truth-base", cr["truth_base"]["dir"]]
    if tmpdir:
        cmd += ["--tmpdir", tmpdir]
    with open(log, "w") as fh:
        fh.write(" ".join(cmd) + "\n")
        fh.flush()
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    ok, why = verification_current(rec, cr, i, jobs)
    print(f"verify-chunk {cname} {i}: verifier rc {rc}, report {'current and passing' if ok else 'NOT accepted: ' + '; '.join(why[:5])}")
    return 0 if (rc == 0 and ok) else 1


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("freeze"); p.add_argument("spec"); p.add_argument("--out", required=True)
    p.add_argument("--authorization", help="the lead's authorization JSON (outside the repo, mode 0440 or stricter)")
    p.add_argument("--authorization-sha256", help="sha256 of the authorization file, as given by the lead")
    p.add_argument("--reference-manifest", help="v23_manifest.py seal --kind reference (required in production)")
    p.add_argument("--input-manifest", help="v23_manifest.py seal --kind inputs (required in production)")
    p = sub.add_parser("check"); p.add_argument("record"); p.add_argument("--no-images", action="store_true")
    p = sub.add_parser("expect"); p.add_argument("record"); p.add_argument("--campaign")
    for name in ("status", "plan", "audit"):
        p = sub.add_parser(name); p.add_argument("record"); p.add_argument("--campaign", required=True)
        p.add_argument("--stage", required=True, choices=STAGES + [VERIFY])
        p.add_argument("--first", type=int); p.add_argument("--last", type=int)
        p.add_argument("--units", help="comma-separated units (default: all expected)")
        if name == "plan":
            p.add_argument("--out", required=True)
    p = sub.add_parser("reconcile"); p.add_argument("record"); p.add_argument("--campaign", required=True)
    p.add_argument("--apply", action="store_true"); p.add_argument("--purge-failed", action="store_true")
    p = sub.add_parser("budget"); p.add_argument("record"); p.add_argument("--add-node-hours", type=float, default=0.0)
    p = sub.add_parser("unit-check", help="worker side: the node's identity and the per-unit rule before any write")
    p.add_argument("record"); p.add_argument("--config", required=True); p.add_argument("--units", required=True)
    p = sub.add_parser("verify-chunk", help="verification of one chunk with the frozen verifier and arguments")
    p.add_argument("record"); p.add_argument("--campaign", required=True); p.add_argument("--chunk", type=int, required=True)
    p.add_argument("--tmpdir")
    p = sub.add_parser("extension-block", help="acceptance of one block of runs without a v22 reference (decision 6)")
    p.add_argument("record"); p.add_argument("--campaign", required=True); p.add_argument("--block", type=int, required=True)
    p.add_argument("--workers", type=int, default=1)
    p = sub.add_parser("release"); p.add_argument("step", choices=["preflight", "inventory", "publish", "verify-bytes", "rollback"])
    p.add_argument("record"); p.add_argument("--campaign", required=True); p.add_argument("--published-root")
    p.add_argument("--manifest"); p.add_argument("--verification-dir"); p.add_argument("--decision", action="append", default=[])
    p.add_argument("--remote-listing"); p.add_argument("--no-portal", action="store_true"); p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--min-free-inodes", type=int, default=50000)
    p.add_argument("--manifest-digest", help="publish: the manifest digest the inventory printed (production)")
    p = sub.add_parser("rehash", help="re-hash the inputs and reference tables against the record (resumable)")
    p.add_argument("record"); p.add_argument("--campaign", required=True); p.add_argument("--workers", type=int, default=64)
    for name, sp in sub.choices.items():
        if name != "freeze":
            sp.add_argument("--launch-digest", help=f"the record digest printed by freeze (default ${DIGEST_ENV})")
    a = ap.parse_args(argv)

    if a.cmd == "freeze":
        return freeze(a.spec, a.out, a.authorization, a.authorization_sha256, a.reference_manifest, a.input_manifest)
    rec = load_record(a.record, a.launch_digest)
    pin_probs = record_pin_problems(rec, a.record, a.launch_digest) + production_record_problems(rec)
    if pin_probs:                       # every command, mutating ones (reconcile) included
        print("\n".join(pin_probs))
        return 1
    if a.cmd == "rehash":
        probs = check(rec, images=False)
        if probs:
            print("\n".join(probs))
            return 1
        return rehash(rec, a.campaign, a.workers)
    if a.cmd == "check":
        probs = check(rec, images=not a.no_images)
        print("\n".join(probs) or f"launch record {rec['digest']}: live identity ok")
        return 1 if probs else 0
    if a.cmd == "expect":
        for cname, cr in rec["campaigns"].items():
            if a.campaign and cname != a.campaign:
                continue
            for s in STAGES:
                us = units_of(cr, s)
                print(f"{cname} {s}: {len(us)} units {us[0]}..{us[-1]}")
            cu = units_of(cr, "package_parquet")
            for i in sorted({cu[0], cu[min(1, len(cu) - 1)], cu[-2] if len(cu) > 1 else cu[0], cu[-1]}):
                w = chunk_window(i, cr["chunk_size"], cr["release_events"])
                print(f"  chunk {i} events {w[0]}-{w[1]}: {contributors(i, cr['chunk_size'], cr['release_events'], cr['run_size'])}")
        return 0
    if a.cmd in ("status", "plan", "audit"):
        cr = camp(rec, a.campaign)
        if a.stage == VERIFY and a.cmd != "plan":
            print("status/audit of verification: use plan --stage verify or budget")
            return 2
        us = units_of(cr, "package_parquet" if a.stage == VERIFY else a.stage)
        if a.units:
            want = [int(x) for x in a.units.split(",")]
            bad = [u for u in want if u not in us]
            if bad:
                print(f"units {bad} are not expected units of {a.stage}")
                return 2
            us = want
        if a.first is not None or a.last is not None:
            us = [u for u in us if (a.first is None or u >= a.first) and (a.last is None or u <= a.last)]
        jobs = live_jobs()
        cache = {}
        if a.cmd == "status":
            counts = {}
            for u in us:
                s = unit_state(rec, cr, a.stage, u, jobs)
                counts[s["state"]] = counts.get(s["state"], 0) + 1
                if s["state"] != "accepted":
                    print(f"{a.stage} {u}: {s['state']} {s.get('why', '')}")
            print(json.dumps(counts))
            return 0 if counts.get("accepted", 0) == len(us) else 1
        if a.cmd == "audit":
            n_bad = 0
            for u in us:
                probs = audit_unit(rec, cr, a.stage, u, jobs, cache)
                for x in probs:
                    print(x)
                n_bad += bool(probs)
            print(f"audit {a.campaign}/{a.stage}: {len(us) - n_bad} of {len(us)} units bound to accepted inputs")
            return 1 if n_bad else 0
        todo, blocked, held = [], [], set()
        waits = [f(rec, a.campaign, a.stage, us, held) for f in (first_block_problems, extension_gate_problems)]
        for u in us:
            if u in held:
                continue
            if a.stage == VERIFY:
                if verification_current(rec, cr, u, jobs)[0]:
                    continue
            else:
                s = unit_state(rec, cr, a.stage, u, jobs)
                if s["state"] in ("accepted", "running"):
                    continue
            # the plan lists only units dispatch accepts (same rule; Codex re-review finding 6)
            probs = unit_dispatch_problems(rec, cr, a.stage, u, jobs, cache)
            if probs:
                blocked.append(f"{a.stage} {u}: {probs[:3]}")
            else:
                todo.append(u)
        hit = publication_root_problems(rec, a.out)
        if hit:
            print("\n".join(hit))
            return 1
        Path(a.out).write_text("".join(f"{u}\n" for u in todo))
        for b in [x for w in waits for x in w] + blocked:
            print(b)
        print(f"plan {a.campaign}/{a.stage}: {len(todo)} unit(s) to run -> {a.out}; {len(blocked)} blocked, "
              f"{len(held)} waiting for a gate")
        return 1 if (blocked or held) and not todo else 0
    if a.cmd == "reconcile":
        return reconcile(rec, a.campaign, a.apply, a.purge_failed)
    if a.cmd == "budget":
        ok, _ = budget(rec, a.add_node_hours)
        return 0 if ok else 1
    if a.cmd == "unit-check":
        return unit_check(rec, a.config, a.units)
    if a.cmd == "verify-chunk":
        stop = extension_gate_problems(rec, a.campaign, VERIFY, [a.chunk])
        if stop:
            print("\n".join(stop))
            return 1
        return verify_chunk_cmd(rec, a.record, a.campaign, a.chunk, a.tmpdir)
    if a.cmd == "extension-block":
        return extension_block_cmd(rec, a.record, a.campaign, a.block, a.workers)
    if a.cmd == "release":
        if a.step == "preflight":
            probs = release_preflight(rec, a.campaign, a.published_root, a.min_free_inodes)
            print("\n".join(probs) or "preflight ok")
            return 1 if probs else 0
        if a.step == "inventory":
            return release_inventory(rec, a.campaign, a.manifest, a.verification_dir, a.decision, a.jobs)
        if a.step == "publish":
            return release_publish(rec, a.campaign, a.manifest, a.published_root, a.min_free_inodes, a.jobs,
                                   a.manifest_digest)
        if a.step == "verify-bytes":
            return release_verify_bytes(rec, a.campaign, a.published_root, a.remote_listing, a.jobs, a.no_portal)
        return release_rollback(rec, a.campaign, a.published_root, a.jobs)
    return 2


if __name__ == "__main__":
    sys.exit(main())
