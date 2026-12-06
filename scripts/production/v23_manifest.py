#!/usr/bin/env python3
"""File manifests of the inputs a v23 campaign reads but does not produce (Daniel 2026-12-06, decisions 2 and 8).

Two sets of published files are bound into the launch record by sha256, and must be read-only:
  reference   the v22 per-run tables the tracking checks compare against (runs/<n>/{particles,tracker_simhits,
              tracker_hits,tracks}/*.parquet of each campaign's tracking_reference; about 2 TB)
  inputs      the Release 1 Geant4 files the campaign links to (parent_sources["edm4hep.root"] of each campaign, one
              per run; about 16 TB)
The file lists come from the launch spec and its stage configs (run counts), never from a run range typed here.

  hash   --kind K --spec SPEC.yaml --journal J [--workers 64] [--shard i/n | --shard auto]
         sha256 of every file, in parallel, appended to a journal (one JSON line per file, fsynced). RESUMABLE: a
         file whose journal line has the current size and mtime is not read again. --shard splits the list over
         several tasks or nodes (auto: SLURM_PROCID of SLURM_NTASKS); each shard writes J.<i>of<n>.
  seal   --kind K --spec SPEC.yaml --journal J --out MANIFEST.json
         the manifest (path -> size, mtime_ns, sha256) from the journal(s) J and J.*of*; every listed file must be
         in a journal with its current size and mtime. Written once (exclusive create, mode 0440) with its digest.
  list-permission-changes --kind K --spec SPEC.yaml --out-dir DIR
         LISTS ONLY; it never changes a mode. Writes DIR/<kind>_permission_changes.tsv (path, mode now, mode after
         chmod a-w, owner, group), DIR/<kind>_apply_readonly.sh (the chmod commands, for the operator to review and
         run) and DIR/<kind>_undo_readonly.sh (restores every recorded mode).

v23_control.py freeze takes the sealed manifests (--reference-manifest, --input-manifest); `v23_control.py rehash`
repeats the full hash against the launch record before a release.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import json
import os
import shlex
import stat
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SCHEMA = "colliderml.v23.file_manifest/1"
KINDS = ("reference", "inputs")
BLOCK = 1 << 24


def canonical(d) -> bytes:
    return json.dumps(d, sort_keys=True, separators=(",", ":"), default=str).encode()


def manifest_digest(man: dict) -> str:
    return hashlib.sha256(canonical({k: v for k, v in man.items() if k != "digest"})).hexdigest()


def stat_entry(path) -> dict:
    st = os.stat(path)
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "mode": stat.S_IMODE(st.st_mode)}


def hash_one(path: str) -> dict:
    """sha256 of one file with its size and mtime; an entry with "error" when the file changed while it was read."""
    try:
        before = stat_entry(path)
        h = hashlib.sha256()
        n = 0
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(BLOCK), b""):
                h.update(b)
                n += len(b)
        after = stat_entry(path)
    except OSError as e:
        return {"path": path, "error": repr(e)}
    if n != before["size"] or any(before[k] != after[k] for k in ("size", "mtime_ns")):
        return {"path": path, "error": "changed while it was hashed"}
    return {"path": path, **after, "sha256": h.hexdigest()}


def read_journals(journal: str) -> dict:
    """path -> last complete entry over the journal and its shard files (a torn last line is ignored)."""
    out = {}
    for j in sorted({journal, *glob.glob(glob.escape(journal) + ".*of*")}):
        if not os.path.isfile(j):
            continue
        with open(j, errors="replace") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if isinstance(e, dict) and e.get("path") and e.get("sha256"):
                    out[e["path"]] = e
    return out


def current(entry: dict | None, path: str) -> bool:
    """Is a journal or manifest entry still the file on disk (size and mtime)?"""
    if not entry or not entry.get("sha256"):
        return False
    try:
        now = stat_entry(path)
    except OSError:
        return False
    return now["size"] == entry.get("size") and now["mtime_ns"] == entry.get("mtime_ns")


def parse_shard(text: str | None) -> tuple[int, int]:
    if not text:
        return 0, 1
    if text == "auto":
        return int(os.environ.get("SLURM_PROCID", "0")), int(os.environ.get("SLURM_NTASKS", "1"))
    i, n = (int(x) for x in text.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"shard {text}: need 0 <= i < n")
    return i, n


def hash_files(paths, journal: str, workers: int = 32, shard: tuple[int, int] = (0, 1), log=print) -> dict:
    """Hash every path of this shard that the journals do not already hold in its current state; append each result
    to the shard's journal. Returns {"entries": path -> entry, "hashed": n, "reused": n, "errors": [..]}."""
    paths = sorted({os.path.realpath(p) for p in paths})
    i, n = shard
    mine = [p for k, p in enumerate(paths) if k % n == i]
    done = read_journals(journal)
    todo = [p for p in mine if not current(done.get(p), p)]
    todo_set = set(todo)
    out = {p: done[p] for p in mine if p not in todo_set}
    jpath = journal if n == 1 else f"{journal}.{i}of{n}"
    Path(jpath).parent.mkdir(parents=True, exist_ok=True)
    errors, lock = [], threading.Lock()
    log(f"hash: {len(mine)} file(s) in shard {i}/{n}, {len(out)} already in the journal, {len(todo)} to read "
        f"({sum(os.path.getsize(p) for p in todo if os.path.exists(p)) / 1e12:.3f} TB) with {workers} worker(s)")
    with open(jpath, "a") as jf, ThreadPoolExecutor(max(1, workers)) as ex:
        futs = [ex.submit(hash_one, p) for p in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            e = fut.result()
            with lock:
                if "error" in e:
                    errors.append(f"{e['path']}: {e['error']}")
                else:
                    out[e["path"]] = e
                    jf.write(json.dumps(e, sort_keys=True) + "\n")
                    jf.flush()
                    os.fsync(jf.fileno())
            if k % 100 == 0:
                log(f"hash: {k}/{len(todo)}")
    return {"entries": out, "hashed": len(todo) - len(errors), "reused": len(mine) - len(todo), "errors": errors}


def seal(kind: str, paths, journal: str, out: str, spec_sha256: str | None = None) -> tuple[dict | None, list[str]]:
    """The manifest of exactly the listed files, each with a journal entry in its current state. Exclusive create,
    0440; nothing is written when a file is missing from the journals or changed since it was hashed."""
    paths = sorted({os.path.realpath(p) for p in paths})
    done = read_journals(journal)
    probs = [f"{p}: not hashed, or changed since (size or mtime)" for p in paths if not current(done.get(p), p)]
    if not paths:
        probs.append("empty file list")
    if probs:
        return None, probs
    man = {"schema": SCHEMA, "kind": kind, "spec_sha256": spec_sha256,
           "written_utc": datetime.datetime.utcnow().isoformat() + "Z", "n_files": len(paths),
           "total_bytes": sum(done[p]["size"] for p in paths),
           "files": {p: {k: done[p][k] for k in ("size", "mtime_ns", "sha256")} for p in paths}}
    man["digest"] = manifest_digest(man)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o440)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(man, indent=1, sort_keys=True) + "\n")
    return man, []


def load_manifest(path, kind: str) -> tuple[dict, str | None, list[str]]:
    """(manifest, sha256 of the bytes parsed, problems): one read; schema, kind and its own digest must hold."""
    try:
        raw = Path(path).read_bytes()
        man = json.loads(raw)
    except (OSError, ValueError) as e:
        return {}, None, [f"manifest {path}: {e}"]
    sha = hashlib.sha256(raw).hexdigest()
    probs = []
    if not isinstance(man, dict) or man.get("schema") != SCHEMA:
        return {}, sha, [f"manifest {path}: not a {SCHEMA} manifest"]
    if man.get("kind") != kind:
        probs.append(f"manifest {path}: kind {man.get('kind')!r}, expected {kind!r}")
    if man.get("digest") != manifest_digest(man):
        probs.append(f"manifest {path}: digest does not match its content")
    files = man.get("files")
    if not isinstance(files, dict) or not files or any(
            not isinstance(m, dict) or not isinstance(m.get("size"), int) or not isinstance(m.get("mtime_ns"), int)
            or len(str(m.get("sha256"))) != 64 for m in files.values()):
        probs.append(f"manifest {path}: files must map path -> size, mtime_ns, sha256")
    return man, sha, probs


def manifest_file_problems(files: dict, want_paths, require_read_only: bool, what: str) -> list[str]:
    """Each wanted file is in the manifest and is still that file on disk (size, mtime); with require_read_only it
    has no write bit at all. One line per kind of problem, with a count and an example."""
    missing, changed, writable = [], [], []
    for p in want_paths:
        m = files.get(p)
        if m is None:
            missing.append(p)
            continue
        try:
            now = stat_entry(p)
        except OSError:
            changed.append(p)
            continue
        if now["size"] != m["size"] or now["mtime_ns"] != m["mtime_ns"]:
            changed.append(p)
        elif require_read_only and now["mode"] & 0o222:
            writable.append(p)
    probs = []
    if missing:
        probs.append(f"{what}: {len(missing)} file(s) not in the manifest, e.g. {missing[0]}")
    if changed:
        probs.append(f"{what}: {len(changed)} file(s) missing or changed since the manifest (size or mtime), e.g. {changed[0]}")
    if writable:
        probs.append(f"{what}: {len(writable)} file(s) have a write bit (not read-only), e.g. {writable[0]}")
    return probs


# ------------------------------------------------------------------------------------------ permission listing
def permission_changes(paths) -> list[dict]:
    """What `chmod a-w` WOULD change: one row per file that has any write bit. Nothing is modified."""
    rows = []
    for p in sorted({os.path.realpath(x) for x in paths}):
        st = os.stat(p)
        mode = stat.S_IMODE(st.st_mode)
        if mode & 0o222:
            rows.append({"path": p, "mode": mode, "mode_after": mode & ~0o222, "uid": st.st_uid, "gid": st.st_gid})
    return rows


def write_permission_listing(rows: list[dict], out_dir, kind: str, n_files: int) -> dict:
    """The listing, the apply script and the undo script. This function changes no file mode."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    tsv, apply_sh, undo_sh = (d / f"{kind}_permission_changes.tsv", d / f"{kind}_apply_readonly.sh",
                              d / f"{kind}_undo_readonly.sh")
    stamp = datetime.datetime.utcnow().isoformat() + "Z"
    tsv.write_text("path\tmode_now\tmode_after\tuid\tgid\n" + "".join(
        f"{r['path']}\t{r['mode']:04o}\t{r['mode_after']:04o}\t{r['uid']}\t{r['gid']}\n" for r in rows))
    head = (f"#!/bin/bash\n# {kind}: {len(rows)} of {n_files} file(s) have a write bit (listed {stamp} by "
            "v23_manifest.py list-permission-changes).\n")
    apply_sh.write_text(head + "# Removes every write bit (chmod to the mode_after column). Run by the operator "
                        "after review; undo with the undo script.\nset -euo pipefail\n" + "".join(
                            f"chmod {r['mode_after']:04o} {shlex.quote(r['path'])}\n" for r in rows))
    undo_sh.write_text(head + "# Restores the modes recorded in the listing.\nset -euo pipefail\n" + "".join(
        f"chmod {r['mode']:04o} {shlex.quote(r['path'])}\n" for r in rows))
    return {"tsv": str(tsv), "apply": str(apply_sh), "undo": str(undo_sh), "n_changes": len(rows), "n_files": n_files}


# ------------------------------------------------------------------------------------------------------- CLI
def _spec_files(kind: str, spec_path: str) -> tuple[list[str], str]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import v23_control as vc
    import yaml
    raw, sha = vc.read_once(spec_path)
    spec = yaml.safe_load(raw)
    per = vc.spec_reference_files(spec) if kind == "reference" else vc.spec_input_files(spec)
    return sorted({os.path.realpath(str(f)) for fs in per.values() for f in fs}), sha


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("hash", "seal", "list-permission-changes"):
        p = sub.add_parser(name)
        p.add_argument("--kind", required=True, choices=KINDS)
        p.add_argument("--spec", required=True, help="the launch spec (the file lists are derived from it)")
        if name in ("hash", "seal"):
            p.add_argument("--journal", required=True)
        if name == "hash":
            p.add_argument("--workers", type=int, default=64)
            p.add_argument("--shard", help="i/n, or auto (SLURM_PROCID of SLURM_NTASKS)")
        if name == "seal":
            p.add_argument("--out", required=True)
        if name == "list-permission-changes":
            p.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    try:
        paths, spec_sha = _spec_files(a.kind, a.spec)
    except (OSError, KeyError, ValueError) as e:
        print(f"{a.cmd}: cannot list the {a.kind} files of {a.spec}: {e!r}")
        return 1
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing or not paths:
        print(f"{a.cmd}: {len(missing)} of {len(paths)} listed {a.kind} file(s) do not exist, e.g. {missing[:1]}")
        return 1
    if a.cmd == "hash":
        res = hash_files(paths, a.journal, a.workers, parse_shard(a.shard))
        print("\n".join(res["errors"][:50]))
        print(f"hash {a.kind}: {res['hashed']} hashed, {res['reused']} reused from the journal, {len(res['errors'])} error(s)")
        return 1 if res["errors"] else 0
    if a.cmd == "seal":
        man, probs = seal(a.kind, paths, a.journal, a.out, spec_sha)
        if probs:
            print("\n".join(probs[:50]))
            print(f"seal {a.kind}: {len(probs)} problem(s); no manifest written (run hash again: it resumes)")
            return 1
        print(f"sealed {a.out}: {man['n_files']} files, {man['total_bytes'] / 1e12:.3f} TB, digest {man['digest']}")
        return 0
    rows = permission_changes(paths)
    res = write_permission_listing(rows, a.out_dir, a.kind, len(paths))
    print(f"list-permission-changes {a.kind}: {res['n_changes']} of {res['n_files']} file(s) would lose write bits; "
          f"NOTHING was changed. Listing {res['tsv']}, apply script {res['apply']}, undo script {res['undo']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
