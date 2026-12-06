"""Decoder of the ColliderML reduced tables: reduced parquet -> the standard table schema.

Needs pyarrow and numpy only. The decoder is driven by the footer key `reduced_codec` of the file it reads (a
JSON document written by the converter: one entry per standard column, with the codec that stores it). It knows
five codecs:

  plain           the column is stored unchanged
  round_rel       stored as float32 rounded to `bits` mantissa bits (nothing to undo)
  round_abs       stored as float32 rounded to a multiple of 2**log2_step (nothing to undo)
  cell_key_delta  calorimeter cell ids: a 64-bit key (volume, iy, ix) in ascending order, stored as the first
                  key of each list followed by the steps between neighbours
  residual        the column is not stored; `<name>__resid` holds the difference between the bit pattern of the
                  stored value and of a prediction (from the geometry lookup or from other columns of the same
                  row), as int32 modulo 2**32

  from colliderml_reduced import decode_file, decode_table, read_table
  table = read_table("...reco.calo_cells.events0000000-0000999.parquet")     # standard schema, pyarrow.Table
  decode_file(src, dst)                                                       # row group by row group

Row order: tables decode with the rows of the standard table, in the same order, with two exceptions that the
footer names (`canonical_order`): the cells of reco/calo_cells are ordered by cell key within an event, and the
cell ids of a cluster in reco/calo_clusters are ascending in the same key. `canonical_cells` and
`canonical_clusters` put a standard table in that order for comparisons.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .geometry import ANGLE_COLUMNS, Geometry

FORMAT = "colliderml-reduced/1"
CODEC_KEY = b"reduced_codec"
RESID = "__resid"
DEFAULT_GEOMETRY = Path(__file__).resolve().parent / "odd_geometry_lut.npz"

_LEAF = {"bool": pa.bool_(), "int8": pa.int8(), "int16": pa.int16(), "int32": pa.int32(), "int64": pa.int64(),
         "uint8": pa.uint8(), "uint16": pa.uint16(), "uint32": pa.uint32(), "uint64": pa.uint64(),
         "float": pa.float32(), "double": pa.float64()}
_geometry_cache: dict = {}


class ReducedFormatError(ValueError):
    """The file is not a reduced table this decoder can read (wrong format, codec, geometry or content)."""


# ------------------------------------------------------------------------------------------- arrow helpers
def arrow_type(leaf: str, depth: int) -> pa.DataType:
    t = _LEAF[leaf]
    for _ in range(depth):
        t = pa.list_(pa.field("element", t))
    return t


def _chunk(col) -> pa.Array:
    if isinstance(col, pa.ChunkedArray):
        return col.combine_chunks() if col.num_chunks != 1 else col.chunk(0)
    return col


def list_parts(col):
    """(offsets int64 starting at 0, values array) of a list column."""
    a = _chunk(col)
    if isinstance(a, pa.ChunkedArray):   # zero chunks
        a = pa.array([], type=col.type)
    if a.null_count:
        raise ReducedFormatError("null list entries are not supported")
    off = a.offsets.to_numpy().astype(np.int64)
    return off - off[0], a.flatten()


def to_numpy(values: pa.Array) -> np.ndarray:
    if values.null_count:
        raise ReducedFormatError("null values are not supported")
    return values.to_numpy(zero_copy_only=False)


def flat1(col):
    """(offsets, numpy values) of a list<primitive> column."""
    off, values = list_parts(col)
    return off, to_numpy(values)


def make_list(offsets: np.ndarray, values, leaf: str) -> pa.Array:
    if not isinstance(values, pa.Array):
        values = pa.array(values, type=_LEAF[leaf])
    return pa.ListArray.from_arrays(pa.array(offsets.astype(np.int32), type=pa.int32()), values,
                                    type=pa.list_(pa.field("element", values.type)))


# ------------------------------------------------------------------------------------------- numeric helpers
def cell_key(cell_id: np.ndarray) -> np.ndarray:
    """Sort key of a calorimeter cell id (a bijection of the 64 bits): volume (low 32 bits of the id) in the
    high half, then the grid index iy (bits 48-63) and ix (bits 32-47), each as offset binary so that the
    unsigned order of the key is the signed order of the indices."""
    c = np.asarray(cell_id, dtype=np.uint64)
    ix = ((c >> np.uint64(32)) & np.uint64(0xFFFF)) ^ np.uint64(0x8000)
    iy = (c >> np.uint64(48)) ^ np.uint64(0x8000)
    return ((c & np.uint64(0xFFFFFFFF)) << np.uint64(32)) | (iy << np.uint64(16)) | ix


def cell_id_from_key(key: np.ndarray) -> np.ndarray:
    k = np.asarray(key, dtype=np.uint64)
    ix = (k & np.uint64(0xFFFF)) ^ np.uint64(0x8000)
    iy = ((k >> np.uint64(16)) & np.uint64(0xFFFF)) ^ np.uint64(0x8000)
    return (k >> np.uint64(32)) | (ix << np.uint64(32)) | (iy << np.uint64(48))


def delta_decode(offsets: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Inverse of the per-list delta coding: element 0 of a list is a value, every other the step from its left
    neighbour (uint64, modulo 2**64)."""
    steps = np.asarray(steps, dtype=np.uint64)
    if len(steps) == 0:
        return steps.copy()
    total = np.cumsum(steps, dtype=np.uint64)
    starts = offsets[:-1][np.diff(offsets) > 0]
    before = np.zeros(len(starts), dtype=np.uint64)
    nz = starts > 0
    before[nz] = total[starts[nz] - 1]
    seg = np.zeros(len(steps), dtype=np.int64)
    seg[starts] = 1
    return total - before[np.cumsum(seg) - 1]


def apply_residual(pred: np.ndarray, resid: np.ndarray) -> np.ndarray:
    """Stored value from a prediction and the stored residual. float32: bit patterns, modulo 2**32."""
    pred = np.ascontiguousarray(pred)
    r = np.asarray(resid, dtype=np.int32).view(np.uint32)
    if pred.dtype == np.float32:
        return (pred.view(np.uint32) + r).view(np.float32)
    return (pred.astype(np.uint32) + r).astype(pred.dtype)


def energy_from_momentum(px, py, pz, mass) -> np.ndarray:
    a, b, c, m = (np.asarray(v, dtype=np.float64) for v in (px, py, pz, mass))
    with np.errstate(over="ignore", invalid="ignore"):
        return np.sqrt(a * a + b * b + c * c + m * m).astype(np.float32)


# ------------------------------------------------------------------------------------------- predictions
def predict(name: str, cols: dict, geometry: Geometry | None) -> np.ndarray:
    """The prediction `name` from decoded columns of the same table. cols: column name -> flat numpy values."""
    if name == "energy_from_p_m":
        return energy_from_momentum(cols["px"], cols["py"], cols["pz"], cols["mass"])
    if geometry is None:
        raise ReducedFormatError(f"prediction {name} needs the geometry lookup")
    if name in ("cell_x", "cell_y", "cell_z", "cell_detector"):
        x, y, z, det = geometry.cell_position(cols["cell_id"])
        return {"cell_x": x, "cell_y": y, "cell_z": z, "cell_detector": det}[name]
    idx = geometry.surface_index(cols["volume_id"], cols["layer_id"], cols["surface_id"])
    if name in ("hit_x", "hit_y", "hit_z"):
        return geometry.hit_position(idx, cols["loc0"], cols["loc1"])["xyz".index(name[-1])]
    if name.startswith("hit_angle:") and name[10:] in ANGLE_COLUMNS:
        return geometry.hit_angles(idx, cols["size_loc0"], cols["size_loc1"], cols["x"], cols["y"], cols["z"])[name[10:]]
    raise ReducedFormatError(f"unknown prediction {name!r}")


PREDICTION_INPUTS = {
    "energy_from_p_m": ("px", "py", "pz", "mass"),
    "cell_x": ("cell_id",), "cell_y": ("cell_id",), "cell_z": ("cell_id",), "cell_detector": ("cell_id",),
    "hit_x": ("volume_id", "layer_id", "surface_id", "loc0", "loc1"),
    "hit_y": ("volume_id", "layer_id", "surface_id", "loc0", "loc1"),
    "hit_z": ("volume_id", "layer_id", "surface_id", "loc0", "loc1"),
    **{f"hit_angle:{c}": ("volume_id", "layer_id", "surface_id", "size_loc0", "size_loc1", "x", "y", "z")
       for c in ANGLE_COLUMNS},
}


# ------------------------------------------------------------------------------------------- codec document
def codec_of(schema: pa.Schema) -> dict:
    meta = schema.metadata or {}
    raw = meta.get(CODEC_KEY)
    if raw is None:
        raise ReducedFormatError("no reduced_codec footer key: not a reduced table")
    doc = json.loads(raw)
    if doc.get("format") != FORMAT:
        raise ReducedFormatError(f"reduced format {doc.get('format')!r}; this decoder reads {FORMAT!r}")
    return doc


def load_geometry(path=None) -> Geometry:
    p = str(Path(path) if path else DEFAULT_GEOMETRY)
    if p not in _geometry_cache:
        _geometry_cache[p] = Geometry.load(p)
    return _geometry_cache[p]


def _geometry_for(doc: dict, geometry) -> Geometry | None:
    want = doc.get("geometry_sha256")
    if not want:
        return None
    geo = geometry if isinstance(geometry, Geometry) else load_geometry(geometry)
    if geo.digest != want:
        raise ReducedFormatError(f"geometry lookup has content digest {geo.digest}, the table was written with {want}")
    return geo


def standard_schema(doc: dict) -> pa.Schema:
    fields = [pa.field("event_id", pa.uint32())]
    fields += [pa.field(c["name"], arrow_type(c["leaf"], c["depth"]), nullable=c.get("nullable", True))
               for c in doc["columns"]]
    meta = {"schema_version": doc["source_schema_version"], "table": doc["table"], "decoded_from": doc["schema_version"]}
    return pa.schema(fields, metadata=meta)


# ------------------------------------------------------------------------------------------- decoding
def decode_table(table: pa.Table, geometry=None, columns=None) -> pa.Table:
    """A reduced table (or record batch read from one) in the standard schema. `columns`: only these standard
    columns (and event_id); the columns a prediction needs are decoded as required."""
    doc = codec_of(table.schema)
    geo = _geometry_for(doc, geometry)
    spec = {c["name"]: c for c in doc["columns"]}
    want = [c["name"] for c in doc["columns"] if columns is None or c["name"] in columns]
    unknown = [c for c in (columns or []) if c not in spec and c != "event_id"]
    if unknown:
        raise ReducedFormatError(f"{doc['table']}: no column {unknown}")
    done: dict[str, pa.Array] = {}
    flat: dict[str, np.ndarray] = {}

    def flat_of(name):
        if name not in flat:
            flat[name] = flat1(get(name))[1]
        return flat[name]

    def get(name):
        if name in done:
            return done[name]
        c = spec[name]
        codec, typ = c["codec"], arrow_type(c["leaf"], c["depth"])
        if codec in ("plain", "round_rel", "round_abs"):
            out = _chunk(table.column(name))
            if out.type != typ:
                out = out.cast(typ)
        elif codec == "cell_key_delta":
            stored = table.column("cell_key_delta")
            if c["depth"] == 1:
                off, steps = flat1(stored)
                out = make_list(off, cell_id_from_key(delta_decode(off, steps)), "uint64")
            else:
                off, inner = list_parts(stored)
                ioff, steps = flat1(inner)
                out = make_list(off, make_list(ioff, cell_id_from_key(delta_decode(ioff, steps)), "uint64"), "uint64")
        elif codec == "residual":
            off, resid = flat1(table.column(name + RESID))
            pred = predict(c["predictor"], {k: flat_of(k) for k in PREDICTION_INPUTS[c["predictor"]]}, geo)
            if len(pred) != len(resid):
                raise ReducedFormatError(f"{doc['table']}.{name}: {len(resid)} residuals for {len(pred)} predictions")
            val = apply_residual(pred, resid)
            flat[name] = val
            out = make_list(off, val, c["leaf"])
        else:
            raise ReducedFormatError(f"{doc['table']}.{name}: unknown codec {codec!r}")
        done[name] = out
        return out

    arrays = [_chunk(table.column("event_id")).cast(pa.uint32())] + [get(n) for n in want]
    full = standard_schema(doc)
    schema = pa.schema([full.field("event_id")] + [full.field(n) for n in want], metadata=full.metadata)
    return pa.Table.from_arrays(arrays, schema=schema)


def read_table(path, geometry=None, columns=None) -> pa.Table:
    """A reduced parquet file decoded to the standard schema."""
    return decode_table(pq.read_table(path), geometry, columns)


def iter_decoded(path, geometry=None, columns=None):
    """Decoded tables, one per row group of the reduced file."""
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    for i in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(i)
        yield decode_table(t.replace_schema_metadata(schema.metadata), geometry, columns)


def decode_file(src, dst, geometry=None, compression="snappy") -> int:
    """Write the standard-schema table of a reduced file, row group by row group. Returns the number of rows."""
    writer, rows = None, 0
    try:
        for t in iter_decoded(src, geometry):
            if writer is None:
                writer = pq.ParquetWriter(dst, t.schema, compression=compression)
            writer.write_table(t)
            rows += t.num_rows
        if writer is None:
            pf = pq.ParquetFile(src)
            empty = decode_table(pf.schema_arrow.empty_table(), geometry)
            writer = pq.ParquetWriter(dst, empty.schema, compression=compression)
            writer.write_table(empty)
    finally:
        if writer is not None:
            writer.close()
    return rows


# ------------------------------------------------------------------------------------------- canonical order
def canonical_cells(table: pa.Table) -> pa.Table:
    """A standard reco/calo_cells table with the cells of each event ordered by cell key (the order of a decoded
    reduced table). Every per-cell column moves with its cell."""
    off, cid = flat1(table.column("cell_id"))
    event = np.repeat(np.arange(len(off) - 1), np.diff(off))
    perm = np.lexsort((cell_key(cid), event))
    idx = pa.array(perm, type=pa.int64())
    cols = []
    for f in table.schema:
        if f.name == "event_id":
            cols.append(_chunk(table.column(f.name)))
            continue
        o, values = list_parts(table.column(f.name))
        if not np.array_equal(o, off):
            raise ReducedFormatError(f"calo_cells.{f.name}: not one entry per cell")
        cols.append(pa.ListArray.from_arrays(pa.array(off.astype(np.int32)), values.take(idx), type=f.type))
    return pa.Table.from_arrays(cols, schema=table.schema)


def canonical_clusters(table: pa.Table) -> pa.Table:
    """A standard reco/calo_clusters table with the cell ids of each cluster ascending in cell key."""
    i = table.schema.get_field_index("cell_ids")
    off, inner = list_parts(table.column("cell_ids"))
    ioff, cid = flat1(inner)
    cluster = np.repeat(np.arange(len(ioff) - 1), np.diff(ioff))
    perm = np.lexsort((cell_key(cid), cluster))
    col = make_list(off, make_list(ioff, cid[perm], "uint64"), "uint64")
    return table.set_column(i, table.schema.field(i), col.cast(table.schema.field(i).type))
