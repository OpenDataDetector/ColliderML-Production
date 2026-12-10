"""The tracker geometry table of a version (D16): one row per sensitive surface, one file per version,

    <version>/geometry/tracker_surfaces/<campaign>.<dataset>.<version>.geometry.tracker_surfaces.parquet

converted from the tracker_surfaces.csv that the digitisation stage writes into run 0 (simulation/utils/
tracker_surfaces.py). A hit's surface is the row with its (volume_id, layer_id, surface_id); its cluster covers
size_loc0 * pitch0 by size_loc1 * pitch1, and (loc0, loc1) is the global point centre + loc0 * u + loc1 * v.
The verifier (verify/checks.py tracker_surfaces) checks the table.
"""
from __future__ import annotations

import csv
import hashlib
import io
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from . import tracker_tables as tt

SOURCE_NAME = "tracker_surfaces.csv"
SOURCE_COLUMNS = ["volume_id", "layer_id", "surface_id", "cx", "cy", "cz", "ux", "uy", "uz", "vx", "vy", "vz",
                  "nx", "ny", "nz", "thickness", "pitch0", "pitch1", "n_cells0", "n_cells1"]
SCHEMA = pa.schema(
    [pa.field("volume_id", pa.uint8(), nullable=False), pa.field("layer_id", pa.uint16(), nullable=False),
     pa.field("surface_id", pa.uint32(), nullable=False), pa.field("detector", pa.uint8(), nullable=False)]
    + [pa.field(c, pa.float64(), nullable=False) for c in SOURCE_COLUMNS[3:18]]
    + [pa.field("n_cells0", pa.uint32(), nullable=False), pa.field("n_cells1", pa.uint32(), nullable=False)])

COLUMN_NOTES = {
    "volume_id": "with layer_id and surface_id the key of a surface, as in reco/tracker_hits and truth/tracker_simhits.",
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


def read_source(path: Path) -> tuple[pa.Table, str]:
    """tracker_surfaces.csv -> the geometry table, sorted by (volume_id, layer_id, surface_id), and the sha256 of
    the bytes it was made from (one read)."""
    raw = Path(path).read_bytes()
    rd = csv.reader(io.StringIO(raw.decode(), newline=""))
    if next(rd) != SOURCE_COLUMNS:
        raise RuntimeError(f"{path}: header is not {SOURCE_COLUMNS}")
    rows = sorted(([int(x) for x in r[:3]] + [float(x) for x in r[3:18]] + [int(x) for x in r[18:]] for r in rd),
                  key=lambda r: r[:3])
    cols = dict(zip(SOURCE_COLUMNS, zip(*rows))) if rows else {c: [] for c in SOURCE_COLUMNS}
    cols["detector"] = [tt.TRACKER_VOLUME_DETECTOR_CODES[v] for v in cols["volume_id"]]
    return pa.table({f.name: pa.array(cols[f.name], type=f.type) for f in SCHEMA}, schema=SCHEMA), hashlib.sha256(raw).hexdigest()


def write(source: Path, version_dir: Path, prefix: str, schema_version: str, compression: str = "snappy") -> tuple[Path, str]:
    """Write the geometry table of the version from one run's tracker_surfaces.csv; returns its path and the sha256
    of the source bytes. An existing table is kept only if equal: another geometry under the version is an error."""
    table, source_sha = read_source(source)
    table = table.replace_schema_metadata(
        tt.table_metadata(SCHEMA, "geometry", "tracker_surfaces", schema_version, COLUMN_NOTES).metadata)
    out = Path(version_dir) / "geometry" / "tracker_surfaces" / f"{prefix}.geometry.tracker_surfaces.parquet"
    if out.exists():
        old = pq.read_table(out)
        if not (old.equals(table) and old.schema.metadata == table.schema.metadata):
            raise RuntimeError(f"{out} exists and differs from the table of {source}")
        return out, source_sha
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    pq.write_table(table, tmp, compression=compression)
    os.replace(tmp, out)
    return out, source_sha
