"""The tracker geometry table of a version: one row per sensitive surface (v23, Daniel 2026-12-06, D16).

    <version>/geometry/tracker_surfaces/<campaign>.<dataset>.<version>.geometry.tracker_surfaces.parquet

One file per version, not per run and without events: the geometry is the same for every run. The source is the
`tracker_surfaces.csv` the digitisation stage writes into a run directory from the ACTS tracking geometry and the
digitisation config (simulation/utils/tracker_surfaces.py); packaging converts the file of run 0 when it writes
the chunk that holds event 0 (config key tracker_surfaces). A row is found from a hit of reco/tracker_hits or
truth/tracker_simhits by (volume_id, layer_id, surface_id).

With the table the cluster columns of reco/tracker_hits have a physical meaning: a cluster covers
size_loc0 * pitch0 by size_loc1 * pitch1 on a sensor of the given thickness, and a local position (loc0, loc1)
is the global point centre + loc0 * u + loc1 * v.

numpy and pyarrow only.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import tracker_tables as tt

SOURCE_NAME = "tracker_surfaces.csv"
GROUP, NAME = "geometry", "tracker_surfaces"
SOURCE_COLUMNS = ["volume_id", "layer_id", "surface_id", "cx", "cy", "cz", "ux", "uy", "uz", "vx", "vy", "vz",
                  "nx", "ny", "nz", "thickness", "pitch0", "pitch1", "n_cells0", "n_cells1"]
SCHEMA = pa.schema(
    [pa.field("volume_id", pa.uint8(), nullable=False), pa.field("layer_id", pa.uint16(), nullable=False),
     pa.field("surface_id", pa.uint32(), nullable=False), pa.field("detector", pa.uint8(), nullable=False)]
    + [pa.field(c, pa.float64(), nullable=False) for c in SOURCE_COLUMNS[3:18]]
    + [pa.field("n_cells0", pa.uint32(), nullable=False), pa.field("n_cells1", pa.uint32(), nullable=False)])

COLUMN_NOTES = {
    "volume_id": "ACTS GeometryIdentifier volume; with layer_id and surface_id the key of a surface, as in "
                 "reco/tracker_hits and truth/tracker_simhits.",
    "layer_id": "ACTS GeometryIdentifier layer.",
    "surface_id": "ACTS GeometryIdentifier sensitive index; unique within (volume_id, layer_id).",
    "detector": "Release 1 code of the volume (0 to 8), as in reco/tracker_hits.",
    "cx": "mm, global position of the surface centre (local origin); same for cy, cz.",
    "ux": "global unit vector of the local loc0 axis (ux, uy, uz).",
    "vx": "global unit vector of the local loc1 axis (vx, vy, vz).",
    "nx": "global unit vector of the surface normal, n = u x v (nx, ny, nz).",
    "thickness": "mm, sensor thickness used by the digitisation.",
    "pitch0": "mm, cell width along loc0.",
    "pitch1": "mm, cell width along loc1; for the long strips (volume_id 28, 29, 30) the strip length.",
    "n_cells0": "number of cells along loc0.",
    "n_cells1": "number of cells along loc1 (1 for the long strips).",
}


def file_name(prefix: str) -> str:
    return f"{prefix}.{GROUP}.{NAME}.parquet"


def read_source(path: Path) -> pa.Table:
    """tracker_surfaces.csv -> the geometry table (sorted by volume_id, layer_id, surface_id), validated:
    unique keys, right-handed orthonormal frame, thickness, pitch and cell counts > 0, tracker volumes only."""
    path = Path(path)
    if not path.exists():
        raise RuntimeError(f"{path} missing: the geometry table needs the surface file the digitisation stage "
                           "writes (output_tracker_surfaces)")
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        if header != SOURCE_COLUMNS:
            raise RuntimeError(f"{path}: header {header} != {SOURCE_COLUMNS}")
        rows = [r for r in rd]
    if not rows:
        raise RuntimeError(f"{path}: no surface")
    ids = np.array([r[:3] for r in rows], dtype=np.int64)
    val = np.array([r[3:18] for r in rows], dtype=np.float64)
    cells = np.array([r[18:] for r in rows], dtype=np.int64)
    order = np.lexsort((ids[:, 2], ids[:, 1], ids[:, 0]))
    ids, val, cells = ids[order], val[order], cells[order]
    if len(np.unique(ids, axis=0)) != len(ids):
        raise RuntimeError(f"{path}: duplicated (volume_id, layer_id, surface_id)")
    u, v, n = val[:, 3:6], val[:, 6:9], val[:, 9:12]
    dev = max(np.abs(np.einsum("ij,ij->i", u, v)).max(), np.linalg.norm(np.cross(u, v) - n, axis=1).max(),
              np.abs(np.linalg.norm(u, axis=1) - 1).max(), np.abs(np.linalg.norm(v, axis=1) - 1).max())
    if dev > 1e-6:
        raise RuntimeError(f"{path}: local axes are not an orthonormal right-handed frame (deviation {dev:.2e})")
    if (val[:, 12:15] <= 0).any() or (cells <= 0).any():
        raise RuntimeError(f"{path}: thickness, pitch and cell counts must be > 0")
    unknown = sorted(set(ids[:, 0].tolist()) - set(tt.TRACKER_VOLUME_DETECTOR_CODES))
    if unknown:
        raise RuntimeError(f"{path}: surfaces in volume_id {unknown}, which has no detector code")
    cols = {"volume_id": ids[:, 0], "layer_id": ids[:, 1], "surface_id": ids[:, 2],
            "detector": np.array([tt.TRACKER_VOLUME_DETECTOR_CODES[int(x)] for x in ids[:, 0]])}
    for i, c in enumerate(SOURCE_COLUMNS[3:18]):
        cols[c] = val[:, i]
    cols["n_cells0"], cols["n_cells1"] = cells[:, 0], cells[:, 1]
    return pa.table({f.name: pa.array(cols[f.name], type=f.type) for f in SCHEMA}, schema=SCHEMA)


def write(source: Path, version_dir: Path, prefix: str, schema_version: str, compression: str = "snappy") -> Path:
    """Write the geometry table of the version from one run's tracker_surfaces.csv; returns its path. An existing
    table is replaced only by an equal one: a different geometry under the same version is an error."""
    table = read_source(source)
    table = table.replace_schema_metadata(
        tt.table_metadata(SCHEMA, GROUP, NAME, schema_version, COLUMN_NOTES).metadata)
    out = Path(version_dir) / GROUP / NAME / file_name(prefix)
    if out.exists():
        old = pq.read_table(out)
        if not (old.equals(table) and old.schema.metadata == table.schema.metadata):
            raise RuntimeError(f"{out} exists and differs from the table of {source}")
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    pq.write_table(table, tmp, compression=compression)
    os.replace(tmp, out)
    return out
