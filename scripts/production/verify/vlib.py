"""Shared helpers for the ColliderML v23 verifier (VERIFICATION_PLAN_v3_1 rules: pyarrow/numpy/uproot only,
no import of production writers, converters or packagers).

A check returns a Result: expected/examined/failed/skipped unit counts, the thresholds it used and up to 50
failure details. pass = examined == expected and failed == 0 and skipped == 0.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

C_MM_PER_NS = 299.792458
INVALID_ID = np.uint64(2**64 - 1)
FNAME = re.compile(r"^(?P<prefix>.+)\.(?P<group>truth|reco)\.(?P<obj>[a-z_]+)\.events(?P<a>\d+)-(?P<b>\d+)\.parquet$")
# Detector code of each ODD tracker volume_id (verifier's own copy; the writers' table is
# postprocessing/utils/tracker_tables.py). v23 (Daniel 2026-12-06, 5a): the Release 1 codes. v20-v22: 6, 7, 8 for
# the pixel volumes and 255 for the six strip volumes.
TRACKER_DETECTOR_RELEASE1 = {16: 0, 17: 1, 18: 2, 23: 3, 24: 4, 25: 5, 28: 6, 29: 7, 30: 8}
TRACKER_DETECTOR_V22 = {16: 6, 17: 7, 18: 8, 23: 255, 24: 255, 25: 255, 28: 255, 29: 255, 30: 255}
HIT_INDEX_UNSET = 65535
# The six tracker_hits columns v23 does not publish (D16, 2026-12-06): ATLAS dump features, not defined for ODD hits.
ANGLE_COLUMNS = ("local_eta", "local_phi", "global_eta", "global_phi", "eta_angle", "phi_angle")
GEOMETRY_GROUP, GEOMETRY_NAME = "geometry", "tracker_surfaces"
EVENT_DIGITS = 7   # v23 (Daniel 2026-12-06, 5c): every shard named after the release is events<7 digits>-<7 digits>
                   # (the packager's config key event_digits; a unit test binds the two). A carried shard that
                   # is read under its parent's own name (another prefix) keeps that name. FNAME reads both forms.
# Carried objects whose shards are links to files of a parent version and therefore cannot carry the v23 footer
# keys (schema_version, table). Named one by one with the reason; any other carried object without the footer
# fails the schema check.
FOOTER_EXEMPT_CARRIED = {
    "particles": "PU0 truth/particles: links (v23 name, zero-padded) to the hard_scatter v21 files, whose bytes "
                 "are frozen in the launch record; a link cannot carry the v23 footer keys",
}
GROUP = {"particles": "truth", "tracker_simhits": "truth", "generator_particles": "truth",
         "tracker_hits": "reco", "tracks": "reco", "truth_tracks": "reco", "calo_cells": "reco",
         "calo_clusters": "reco", "pfos": "reco", "vertices": "reco"}


@dataclass
class Result:
    check: str
    expected: int = 0
    examined: int = 0
    failed: int = 0
    skipped: int = 0
    thresholds: dict = field(default_factory=dict)
    details: list = field(default_factory=list)
    info: dict = field(default_factory=dict)

    def fail(self, msg):
        self.failed += 1
        if len(self.details) < 50:
            self.details.append(str(msg))

    @property
    def passed(self) -> bool:
        return self.examined == self.expected and self.failed == 0 and self.skipped == 0

    def to_dict(self):
        return {"check": self.check, "pass": self.passed, "expected": self.expected, "examined": self.examined,
                "failed": self.failed, "skipped": self.skipped, "thresholds": self.thresholds,
                "details": self.details, "info": self.info}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def shard_name(prefix: str, obj: str, a: int, b: int, digits: int = EVENT_DIGITS) -> str:
    """Canonical name of a produced shard: <prefix>.<group>.<obj>.events<a>-<b>.parquet, zero-padded."""
    return f"{prefix}.{GROUP[obj]}.{obj}.events{a:0{digits}d}-{b:0{digits}d}.parquet"


def geometry_file(version_dir: Path, prefix: str) -> Path:
    """The one geometry table of a version: <version>/geometry/tracker_surfaces/<prefix>.geometry.tracker_surfaces.parquet"""
    return Path(version_dir) / GEOMETRY_GROUP / GEOMETRY_NAME / f"{prefix}.{GEOMETRY_GROUP}.{GEOMETRY_NAME}.parquet"


def object_dir(cand: Path, obj: str) -> Path:
    """Packaged layout <cand>/parquet/<group>/<obj> or <cand>/<group>/<obj>, else native <cand>/<obj>."""
    for p in (Path(cand) / "parquet" / GROUP[obj] / obj, Path(cand) / GROUP[obj] / obj):
        if p.is_dir():
            return p
    return Path(cand) / obj


def shards(cand: Path, obj: str) -> list[Path]:
    d = object_dir(cand, obj)
    return sorted((p for p in d.glob("*.parquet") if not p.name.startswith(".")), key=_window_key)


def _window_key(p: Path):
    m = FNAME.match(p.name)
    return (int(m["a"]), p.name) if m else (-1, p.name)


def window_of(p: Path):
    m = FNAME.match(p.name)
    return (int(m["a"]), int(m["b"])) if m else None


def read(path: Path, columns=None) -> pa.Table:
    return pq.read_table(path, columns=columns)


def read_object(cand: Path, obj: str, columns=None) -> pa.Table:
    """All shards of an object, concatenated in window order (no sorting: order is checked separately)."""
    fs = shards(cand, obj)
    if not fs:
        raise FileNotFoundError(f"{cand}: no {obj} shards")
    return pa.concat_tables([read(f, columns) for f in fs])


def event_ids(column) -> np.ndarray:
    """The event ids of a column as int64, exactly as stored (r9 H12): the column must have an integer type and no
    nulls. A float, string or null id raises ValueError before any cast, so -0.5 can never become event 0."""
    typ = column.type
    if not pa.types.is_integer(typ):
        raise ValueError(f"event_id has type {typ}, not an integer type")
    if column.null_count:
        raise ValueError(f"event_id has {column.null_count} null value(s)")
    ev = column.to_numpy()
    if pa.types.is_unsigned_integer(typ) and len(ev) and int(ev.max()) > np.iinfo(np.int64).max:
        raise ValueError("event_id beyond the int64 range")
    return ev.astype(np.int64)


def by_event(table: pa.Table) -> dict[int, int]:
    """event_id -> row index; raises on duplicates and on ids that are not stored as integers."""
    ev = event_ids(table.column("event_id"))
    if len(np.unique(ev)) != len(ev):
        raise ValueError("duplicated event_id")
    return {int(e): i for i, e in enumerate(ev)}


def index_events(table: pa.Table):
    """(event_id -> first row index, sorted list of duplicated event ids); raises only on ids that are not stored
    as integers (event_ids)."""
    ev = event_ids(table.column("event_id"))
    idx, dups = {}, set()
    for i, e in enumerate(ev.tolist()):
        if e in idx:
            dups.add(e)
        else:
            idx[e] = i
    return idx, sorted(dups)


def row(table: pa.Table, i: int, columns) -> dict:
    return {c: table.column(c)[i].as_py() for c in columns}


def write_results(results: list[Result], out: Path, meta: dict | None = None) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {"meta": meta or {}, "results": [r.to_dict() for r in results],
           "all_pass": all(r.passed for r in results)}
    out.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    return doc


def git_rev(path: Path) -> str | None:
    head = Path(path) / ".git"
    try:
        import subprocess
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip() or None
    except OSError:
        return None


def env_info() -> dict:
    return {"host": os.uname().nodename, "pyarrow": pa.__version__, "numpy": np.__version__}
