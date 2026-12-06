#!/usr/bin/env python3
"""Converter of the v23 tables to the reduced format (SPEC.md): standard parquet shard -> reduced parquet shard.

  python convert_reduced.py --object calo_cells --src STANDARD.parquet --dst REDUCED.parquet [--batch-events 100]
  python convert_reduced.py --parquet-root <version>/parquet --prefix full_pileup.ttbar.v23 --first 0 --last 99 \
      --objects calo_cells,tracks,...   # one chunk: <parquet-root>/reduced/<group>/<object>/<prefix>.reduced.<...>

The conversion is deterministic: the same input bytes, pyarrow and numpy versions and settings give the same
output bytes. It reads the input `batch_events` rows (events) at a time and writes one row group per batch.
The packaging stage calls convert_file for every shard of a chunk (config key reduced_format of
postprocessing/package_native_parquet.py), so the reduced shards are outputs of the chunk like the standard ones.

Nothing is dropped: a column the specification does not name, a null entry, a cell id that occurs twice in an
event or in a cluster, and a per-cell column whose length differs from cell_id all stop the conversion.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import reduced_spec as rs  # noqa: E402
from colliderml_reduced import decode as dec  # noqa: E402
from colliderml_reduced.geometry import Geometry  # noqa: E402

DEFAULT_LEVEL = 9
DEFAULT_BATCH = 100


class ConversionError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------- numeric steps
def round_rel(x: np.ndarray, bits: int) -> np.ndarray:
    """float32 rounded to `bits` mantissa bits (round half to even). Non-finite values, subnormal values (their
    mantissa has no leading 1, so the relative bound would not hold) and values whose rounding would overflow
    to infinity are kept."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    if bits >= 23 or len(x) == 0:
        return x.copy()
    drop = 23 - bits
    u = x.view(np.uint32)
    exponent = u & np.uint32(0x7F800000)
    finite = (exponent != np.uint32(0x7F800000)) & (exponent != np.uint32(0))
    lsb = (u >> np.uint32(drop)) & np.uint32(1)
    r = (u + np.uint32((1 << (drop - 1)) - 1) + lsb) & ~np.uint32((1 << drop) - 1)
    still = (r & np.uint32(0x7F800000)) != np.uint32(0x7F800000)
    return np.where(finite & still, r, u).view(np.float32)


def round_abs(x: np.ndarray, log2_step: int) -> np.ndarray:
    """float32 rounded to the nearest multiple of 2**log2_step (half to even), computed in float64. Non-finite
    values are kept. A multiple of a power of two is exact in float32 whenever the input was."""
    x = np.asarray(x, dtype=np.float32)
    step = 2.0 ** log2_step
    with np.errstate(invalid="ignore"):
        r = (np.rint(x.astype(np.float64) / step) * step).astype(np.float32)
    return np.where(np.isfinite(x), r, x)


def delta_encode(offsets: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Per list: element 0 unchanged, every other minus its left neighbour (uint64, modulo 2**64)."""
    keys = np.asarray(keys, dtype=np.uint64)
    out = keys.copy()
    if len(keys) > 1:
        out[1:] = keys[1:] - keys[:-1]
    starts = offsets[:-1][np.diff(offsets) > 0]
    out[starts] = keys[starts]
    return out


def residual(actual: np.ndarray, pred: np.ndarray) -> np.ndarray:
    actual = np.ascontiguousarray(actual)
    pred = np.ascontiguousarray(pred)
    if actual.dtype == np.float32:
        return (actual.view(np.uint32) - pred.view(np.uint32)).view(np.int32)
    return (actual.astype(np.uint32) - pred.astype(np.uint32)).view(np.int32)


def _leaf_depth(t: pa.DataType):
    depth = 0
    while pa.types.is_list(t) or pa.types.is_large_list(t):
        t, depth = t.value_type, depth + 1
    name = str(t)
    if name not in dec._LEAF:
        raise ConversionError(f"unsupported leaf type {name}")
    return name, depth


def _sorted_segments_strict(key: np.ndarray, seg: np.ndarray) -> bool:
    if len(key) < 2:
        return True
    same = seg[1:] == seg[:-1]
    return bool(np.all(key[1:][same] > key[:-1][same]))


# ------------------------------------------------------------------------------------------- one batch
def codec_document(obj: str, schema: pa.Schema, table_spec, schema_version: str, source_schema_version: str,
                   geometry: Geometry | None) -> dict:
    names = [f.name for f in schema if f.name != "event_id"]
    listed = [c for c, _ in table_spec]
    extra = [c for c in names if c not in listed]
    missing = [c for c in listed if c not in names and c not in rs.OPTIONAL.get(obj, ())]
    if extra or missing or "event_id" not in schema.names:
        raise ConversionError(f"{obj}: columns not in the specification {extra}, required columns absent {missing}")
    if names != [c for c in listed if c in names]:
        raise ConversionError(f"{obj}: column order differs from the specification")
    cols = []
    codecs = dict(table_spec)
    for name in names:
        leaf, depth = _leaf_depth(schema.field(name).type)
        codec = codecs[name]
        entry = {"name": name, "leaf": leaf, "depth": depth, "nullable": bool(schema.field(name).nullable),
                 "codec": codec[0]}
        if codec[0] == "round_rel":
            entry["bits"] = codec[1]
        elif codec[0] == "round_abs":
            entry["log2_step"] = codec[1]
        elif codec[0] == "residual":
            entry["predictor"] = codec[1]
            for need in dec.PREDICTION_INPUTS[codec[1]]:
                if need not in names:
                    raise ConversionError(f"{obj}.{name}: prediction {codec[1]} needs column {need}")
        bad_round = codec[0] in ("round_rel", "round_abs") and (leaf != "float" or depth not in (1, 2))
        if bad_round or (codec[0] == "residual" and (leaf not in ("float", "uint8") or depth != 1)):
            raise ConversionError(f"{obj}.{name}: codec {codec[0]} on {leaf} at list depth {depth}")
        cols.append(entry)
    doc = {"format": dec.FORMAT, "schema_version": schema_version, "source_schema_version": source_schema_version,
           "table": f"{rs.GROUP[obj]}/{obj}", "columns": cols}
    if obj in rs.CANONICAL_ORDER:
        doc["canonical_order"] = rs.CANONICAL_ORDER[obj]
    if obj in rs.USES_GEOMETRY:
        if geometry is None:
            raise ConversionError(f"{obj}: the geometry lookup is required")
        doc["geometry_sha256"] = geometry.digest
    return doc


def encode_table(obj: str, table: pa.Table, doc: dict, geometry: Geometry | None) -> pa.Table:
    """One batch of standard rows in the reduced layout (columns in the order of the codec document)."""
    spec = doc["columns"]
    for f in table.schema:
        if table.column(f.name).null_count:
            raise ConversionError(f"{obj}.{f.name}: null entries")
    if obj == "calo_cells":
        table = _canonical_cells_checked(table)
    flat: dict[str, np.ndarray] = {}

    def flat_of(name):
        if name not in flat:
            flat[name] = dec.flat1(table.column(name))[1]
        return flat[name]

    names, arrays = ["event_id"], [dec._chunk(table.column("event_id"))]
    for c in spec:
        name, codec = c["name"], c["codec"]
        col = table.column(name)
        if codec == "plain":
            names.append(name)
            arrays.append(dec._chunk(col))
        elif codec in ("round_rel", "round_abs"):
            fn = (lambda v: round_rel(v, c["bits"])) if codec == "round_rel" else (lambda v: round_abs(v, c["log2_step"]))
            names.append(name)
            arrays.append(_map_leaf(col, fn, c["depth"]))
        elif codec == "cell_key_delta":
            if c["depth"] == 1:
                off, cid = dec.flat1(col)
                key = dec.cell_key(cid)       # the table is in canonical order already
                stored = dec.make_list(off, delta_encode(off, key), "uint64")
            else:
                off, inner = dec.list_parts(col)
                ioff, cid = dec.flat1(inner)
                key = dec.cell_key(cid)
                cluster = np.repeat(np.arange(len(ioff) - 1), np.diff(ioff))
                key = key[np.lexsort((key, cluster))]
                if not _sorted_segments_strict(key, cluster):
                    raise ConversionError(f"{obj}.{name}: a cell id occurs twice in one cluster")
                stored = dec.make_list(off, dec.make_list(ioff, delta_encode(ioff, key), "uint64"), "uint64")
            names.append("cell_key_delta")
            arrays.append(stored)
        elif codec == "residual":
            off, values = dec.flat1(col)
            pred = dec.predict(c["predictor"], {k: flat_of(k) for k in dec.PREDICTION_INPUTS[c["predictor"]]}, geometry)
            names.append(name + dec.RESID)
            arrays.append(dec.make_list(off, residual(values, pred), "int32"))
        else:
            raise ConversionError(f"{obj}.{name}: unknown codec {codec}")
    return pa.Table.from_arrays(arrays, names=names)


def _map_leaf(col, fn, depth: int) -> pa.Array:
    """A list column (depth 1 or 2) of float32 with fn applied to the flat leaf values."""
    off, values = dec.list_parts(col)
    if depth == 1:
        return dec.make_list(off, fn(dec.to_numpy(values)), "float")
    ioff, leaf = dec.flat1(values)
    return dec.make_list(off, dec.make_list(ioff, fn(leaf), "float"), "float")


def _canonical_cells_checked(table: pa.Table) -> pa.Table:
    out = dec.canonical_cells(table)
    off, cid = dec.flat1(out.column("cell_id"))
    event = np.repeat(np.arange(len(off) - 1), np.diff(off))
    if not _sorted_segments_strict(dec.cell_key(cid), event):
        raise ConversionError("calo_cells: a cell id occurs twice in one event")
    return out


# ------------------------------------------------------------------------------------------- files
def schema_version_of(source_schema_version: str, rounding: bool = True) -> str:
    return source_schema_version + rs.REDUCED_SUFFIX + ("" if rounding else "-exactfloats.study")


def _column_paths(schema: pa.Schema):
    """(byte-stream-split paths, dictionary paths) of the parquet leaf columns."""
    bss, dic = [], []
    for f in schema:
        t, path = f.type, f.name
        while pa.types.is_list(t):
            t, path = t.value_type, path + ".list.element"
        if pa.types.is_floating(t) and f.name not in rs.DICTIONARY_FLOATS:
            bss.append(path)
        else:
            dic.append(path)
    return bss, dic


def convert_file(obj: str, src, dst, geometry: Geometry | None = None, batch_events: int = DEFAULT_BATCH,
                 level: int = DEFAULT_LEVEL, source_schema_version: str = rs.SOURCE_SCHEMA_VERSION,
                 rounding: bool = True, column_notes: dict | None = None) -> dict:
    """Write the reduced shard `dst` of the standard shard `src` (dst should be a temporary name: the caller
    renames). Returns {"rows", "codec"}. A source footer that states another schema_version stops the conversion;
    a source without the footer key (a carried link to a parent version) is taken as source_schema_version."""
    if obj not in rs.GROUP:
        raise ConversionError(f"unknown object {obj!r}")
    table_spec = rs.spec(rounding)[obj]
    pf = pq.ParquetFile(src)
    schema = pf.schema_arrow
    meta = schema.metadata or {}
    stated = meta.get(b"schema_version")
    if stated is not None and stated.decode() != source_schema_version:
        raise ConversionError(f"{src}: schema_version {stated.decode()!r}, expected {source_schema_version!r}")
    doc = codec_document(obj, schema, table_spec, schema_version_of(source_schema_version, rounding),
                         source_schema_version, geometry)
    notes = json.loads(meta[b"column_notes"]) if b"column_notes" in meta else {}
    notes.update(column_notes or {})
    stored = set()
    for c in doc["columns"]:
        stored.add("cell_key_delta" if c["codec"] == "cell_key_delta" else
                   c["name"] + dec.RESID if c["codec"] == "residual" else c["name"])
    if "cell_key_delta" in stored:
        notes["cell_key_delta"] = rs.NOTES["cell_key_delta"]
    if any(s.endswith(dec.RESID) for s in stored):
        notes["*" + dec.RESID] = rs.NOTES["__resid"]
    footer = {b"schema_version": doc["schema_version"].encode(), b"table": doc["table"].encode(),
              dec.CODEC_KEY: json.dumps(doc, sort_keys=True).encode(),
              b"column_notes": json.dumps(notes, sort_keys=True).encode()}
    writer, rows = None, 0
    try:
        batches = pf.iter_batches(batch_size=batch_events)
        for batch in batches:
            enc = encode_table(obj, pa.Table.from_batches([batch]), doc, geometry)
            if writer is None:
                out_schema = enc.schema.with_metadata(footer)
                bss, dic = _column_paths(out_schema)
                writer = pq.ParquetWriter(dst, out_schema, compression="zstd", compression_level=level,
                                          use_dictionary=dic, use_byte_stream_split=bss, write_statistics=False)
            writer.write_table(enc.replace_schema_metadata(footer), row_group_size=batch_events)
            rows += enc.num_rows
        if writer is None:
            enc = encode_table(obj, schema.empty_table(), doc, geometry)
            out_schema = enc.schema.with_metadata(footer)
            bss, dic = _column_paths(out_schema)
            writer = pq.ParquetWriter(dst, out_schema, compression="zstd", compression_level=level,
                                      use_dictionary=dic, use_byte_stream_split=bss, write_statistics=False)
            writer.write_table(enc.replace_schema_metadata(footer))
    finally:
        if writer is not None:
            writer.close()
    return {"rows": rows, "codec": doc}


def reduced_dir(parquet_root, obj: str) -> Path:
    return Path(parquet_root) / rs.REDUCED_DIR / rs.GROUP[obj] / obj


def shard_name(prefix: str, obj: str, a: int, b: int, digits: int = 7) -> str:
    """Name of a standard shard; reduced_name is the name of its reduced shard."""
    return f"{prefix}.{rs.GROUP[obj]}.{obj}.events{a:0{digits}d}-{b:0{digits}d}.parquet"


def reduced_name(prefix: str, obj: str, a: int, b: int, digits: int = 7) -> str:
    """<prefix>.reduced.<group>.<object>.events<a>-<b>.parquet: never the name of a standard shard (the promotion
    journal and a flat download keep files apart by name)."""
    return shard_name(f"{prefix}.{rs.REDUCED_DIR}", obj, a, b, digits)


def reduce_pending(pending, parquet_root, prefix: str, start_event: int, end_event: int, token: str, settings: dict,
                   source_schema_version: str, event_digits: int = 7, note_input=None):
    """The packaging hook. pending: [(temporary standard shard, final standard shard)] of one chunk, not promoted
    yet. Writes the reduced shard of each under a hidden temporary name and returns [(temporary, final)] to
    promote with them. settings (config key reduced_format): schema_version (must be the one this code writes),
    batch_events, compression_level, geometry_sha256 (content digest the lookup must have), carried (objects of
    the version the chunk does not write, e.g. PU0 particles linked from a parent version: their shard of the
    window is read from <parquet_root>/<group>/<object>/ and note_input(path) is called for the manifest)."""
    want = schema_version_of(source_schema_version)
    if settings.get("schema_version") != want:
        raise ConversionError(f"reduced_format.schema_version {settings.get('schema_version')!r}: this code writes {want!r}")
    geo = Geometry.load(settings.get("geometry") or dec.DEFAULT_GEOMETRY)
    if settings.get("geometry_sha256") and geo.digest != settings["geometry_sha256"]:
        raise ConversionError(f"geometry lookup digest {geo.digest} is not the configured {settings['geometry_sha256']}")
    batch = int(settings.get("batch_events", DEFAULT_BATCH))
    level = int(settings.get("compression_level", DEFAULT_LEVEL))
    jobs = [(final.parent.name, Path(tmp)) for tmp, final in pending]
    for obj in settings.get("carried") or []:
        src = Path(parquet_root) / rs.GROUP[obj] / obj / shard_name(prefix, obj, start_event, end_event, event_digits)
        if not src.exists():
            raise ConversionError(f"carried {obj}: no shard {src.name} for the chunk window")
        if note_input is not None:
            note_input(src)
        jobs.append((obj, src))
    out = []
    try:
        for obj, src in jobs:
            d = reduced_dir(parquet_root, obj)
            d.mkdir(parents=True, exist_ok=True)
            final = d / reduced_name(prefix, obj, start_event, end_event, event_digits)
            tmp = d / f".{final.name}.{token}.tmp"
            out.append((tmp, final))
            convert_file(obj, src, tmp, geo, batch, level, source_schema_version)
    except BaseException:
        for tmp, _ in out:
            tmp.unlink(missing_ok=True)
        raise
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--object")
    ap.add_argument("--src")
    ap.add_argument("--dst")
    ap.add_argument("--parquet-root")
    ap.add_argument("--prefix")
    ap.add_argument("--first", type=int)
    ap.add_argument("--last", type=int)
    ap.add_argument("--objects")
    ap.add_argument("--event-digits", type=int, default=7)
    ap.add_argument("--geometry", default=str(dec.DEFAULT_GEOMETRY))
    ap.add_argument("--batch-events", type=int, default=DEFAULT_BATCH)
    ap.add_argument("--level", type=int, default=DEFAULT_LEVEL)
    ap.add_argument("--source-schema-version", default=rs.SOURCE_SCHEMA_VERSION)
    a = ap.parse_args(argv)
    geo = Geometry.load(a.geometry)
    jobs = []
    if a.src:
        jobs.append((a.object, Path(a.src), Path(a.dst)))
    else:
        for obj in a.objects.split(","):
            name = shard_name(a.prefix, obj, a.first, a.last, a.event_digits)
            jobs.append((obj, Path(a.parquet_root) / rs.GROUP[obj] / obj / name,
                         reduced_dir(a.parquet_root, obj) / reduced_name(a.prefix, obj, a.first, a.last, a.event_digits)))
    for obj, src, dst in jobs:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        try:
            info = convert_file(obj, src, tmp, geo, a.batch_events, a.level, a.source_schema_version)
            os.replace(tmp, dst)
        finally:
            tmp.unlink(missing_ok=True)
        print(f"{obj}: {info['rows']} rows, {src.stat().st_size} -> {dst.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
