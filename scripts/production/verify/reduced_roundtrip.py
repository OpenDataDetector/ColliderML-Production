"""Round-trip check of the reduced tables of a chunk: decode(reduced shard) against the standard shard.

  python reduced_roundtrip.py --release-root <version dir> --prefix full_pileup.ttbar.v23 --first 0 --last 99 \
      --objects calo_cells,tracks,... --out reduced.json
  python reduced_roundtrip.py --selftest

Three results (vlib.Result), called by chunk_verify.verify_chunk when the chunk has reduced shards:

  reduced_inventory   one unit per object: the reduced shard <parquet>/reduced/<group>/<object>/
                      <prefix>.reduced.<group>.<object>.events<a>-<b>.parquet exists and is the only file of the
                      window; footer keys schema_version (the standard
                      one + "-reduced.1"), table and reduced_codec; the codec names every standard column once;
                      the geometry digest in the footer is the digest of the lookup file read here.
  reduced_roundtrip   one unit per (object, column): same events in the same order, same list lengths, and
                        exact columns  equal bit for bit (floats compared as bit patterns, so NaN = NaN and
                                       0.0 != -0.0)
                        lossy columns  inside the declared bound (BOUNDS: relative or absolute); non-finite
                                       values equal bit for bit
                      reco/calo_cells and the cell_ids of reco/calo_clusters are compared in the canonical order
                      of the format (ascending cell key), which this file computes itself from the standard
                      table. info carries max and RMS error per lossy column. Decoded cluster cells must be
                      cells of the decoded event.
  reduced_physics     one unit per (block, quantity): per-event sums from the decoded tables against the
                      standard ones (track parameters, cluster and PFO energies, cell energy sums, hit and simhit
                      sums), inside the bound of the column summed.

The bounds below are this file's own copy of the specification (SPEC.md); a unit test binds them to the
converter's table. The decoder is scripts/production/reduced_format/colliderml_reduced (the module under test);
the sha256 of its files and the content digest of the geometry lookup are recorded in info. The converter is
imported by --selftest only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DECODER_DIR = HERE.parent / "reduced_format"
sys.path.insert(0, str(DECODER_DIR))

from vlib import FNAME, GROUP, Result, shard_name, shards, write_results  # noqa: E402

REDUCED_DIR = "reduced"
REDUCED_SUFFIX = "-reduced.1"
SOURCE_SCHEMA_VERSION = "colliderml-release2-v23.1"
FORMAT = "colliderml-reduced/1"
REL12, REL16 = ("rel", 2.0 ** -13), ("rel", 2.0 ** -17)      # 12 and 16 mantissa bits kept
ABS_MM, ABS_NS = ("abs", 2.0 ** -14), ("abs", 2.0 ** -12)    # multiples of 2**-13 mm and 2**-11 ns
ANGLE = ("abs", 2e-6)
# every column not named here is exact
BOUNDS = {
    "calo_cells": {"energy": REL12, "time": ABS_NS, "contrib_energies": REL12},
    "tracker_hits": {"var_loc0": REL12, "var_loc1": REL12, "sum_activation": REL12,
                     "local_eta": ANGLE, "local_phi": ANGLE, "global_eta": ANGLE, "global_phi": ANGLE,
                     "eta_angle": ANGLE, "phi_angle": ANGLE},
    "tracker_simhits": {"true_x": ABS_MM, "true_y": ABS_MM, "true_z": ABS_MM, "true_time": ABS_NS,
                        "tpx": REL16, "tpy": REL16, "tpz": REL16, "tE": REL16, "dE": REL12},
    "particles": {"vx": ABS_MM, "vy": ABS_MM, "vz": ABS_MM, "time": ABS_NS, "perigee_d0": ABS_MM,
                  "perigee_z0": ABS_MM, "endpoint_x": ABS_MM, "endpoint_y": ABS_MM, "endpoint_z": ABS_MM,
                  "endpoint_px": REL16, "endpoint_py": REL16, "endpoint_pz": REL16},
}
# (block, object, quantity, column or None for the row count)
PHYSICS = [
    ("tracking", "tracks", "n_tracks", None), ("tracking", "tracks", "sum_abs_qop", "qop"),
    ("tracking", "tracks", "sum_abs_d0", "d0"), ("tracking", "tracks", "sum_abs_z0", "z0"),
    ("tracking", "tracker_hits", "n_hits", None), ("tracking", "tracker_hits", "sum_abs_x", "x"),
    ("tracking", "tracker_hits", "sum_activation", "sum_activation"),
    ("tracking", "vertices", "sum_abs_z", "z"),
    ("calorimeter", "calo_cells", "n_cells", None), ("calorimeter", "calo_cells", "sum_cell_energy", "energy"),
    ("calorimeter", "calo_cells", "sum_contrib_energy", "contrib_energies"),
    ("calorimeter", "calo_clusters", "sum_cluster_energy", "energy"),
    ("particle_flow", "pfos", "n_pfos", None), ("particle_flow", "pfos", "sum_pfo_energy", "energy"),
    ("particle_flow", "pfos", "sum_abs_pz", "pz"),
    ("truth", "particles", "n_particles", None), ("truth", "particles", "sum_energy", "energy"),
    ("truth", "tracker_simhits", "sum_dE", "dE"), ("truth", "generator_particles", "sum_energy", "energy"),
]


def bound_of(obj: str, column: str):
    return BOUNDS.get(obj, {}).get(column, ("exact",))


def decoder_digests() -> dict:
    files = sorted((DECODER_DIR / "colliderml_reduced").glob("*.py"))
    return {f"colliderml_reduced/{f.name}": hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


# ------------------------------------------------------------------------------------------- canonical order
def _cell_key(cid: np.ndarray) -> np.ndarray:
    """The verifier's own statement of the cell key (SPEC.md): volume, then iy, then ix, signed order."""
    c = np.asarray(cid, dtype=np.uint64)
    ix = (((c >> np.uint64(32)) & np.uint64(0xFFFF)).astype(np.uint16).view(np.int16).astype(np.int64) + 32768).astype(np.uint64)
    iy = ((c >> np.uint64(48)).astype(np.uint16).view(np.int16).astype(np.int64) + 32768).astype(np.uint64)
    return ((c & np.uint64(0xFFFFFFFF)) << np.uint64(32)) | (iy << np.uint64(16)) | ix


def _parts(col):
    a = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    if isinstance(a, pa.ChunkedArray):
        a = pa.array([], type=col.type)
    off = a.offsets.to_numpy().astype(np.int64)
    return off - off[0], a.flatten()


def _leaf(col):
    """(list of offset arrays, outer first; flat leaf values as numpy)."""
    offs, a = [], col
    while True:
        t = a.type
        if not pa.types.is_list(t):
            break
        off, a = _parts(a)
        offs.append(off)
    if isinstance(a, pa.ChunkedArray):
        a = a.combine_chunks()
    return offs, a.to_numpy(zero_copy_only=False), a.null_count


def canonical(obj: str, table: pa.Table) -> pa.Table:
    """The standard table in the row order of the reduced format (own implementation)."""
    if obj == "calo_cells":
        off, cid = _parts(table.column("cell_id"))
        cid = cid.to_numpy(zero_copy_only=False)
        event = np.repeat(np.arange(len(off) - 1), np.diff(off))
        idx = pa.array(np.lexsort((_cell_key(cid), event)), type=pa.int64())
        cols = []
        for f in table.schema:
            if f.name == "event_id":
                cols.append(table.column(f.name))
                continue
            o, values = _parts(table.column(f.name))
            if not np.array_equal(o, off):
                raise ValueError(f"calo_cells.{f.name}: not one entry per cell")
            cols.append(pa.ListArray.from_arrays(pa.array(off.astype(np.int32)), values.take(idx), type=f.type))
        return pa.Table.from_arrays(cols, schema=table.schema)
    if obj == "calo_clusters":
        i = table.schema.get_field_index("cell_ids")
        off, inner = _parts(table.column("cell_ids"))
        ioff, cid = _parts(inner)
        cid = cid.to_numpy(zero_copy_only=False)
        cluster = np.repeat(np.arange(len(ioff) - 1), np.diff(ioff))
        srt = cid[np.lexsort((_cell_key(cid), cluster))]
        t_in = table.schema.field(i).type
        col = pa.ListArray.from_arrays(pa.array(off.astype(np.int32)),
                                       pa.ListArray.from_arrays(pa.array(ioff.astype(np.int32)), pa.array(srt, type=pa.uint64()),
                                                                type=t_in.value_type), type=t_in)
        return table.set_column(i, table.schema.field(i), col)
    return table


# ------------------------------------------------------------------------------------------- comparison
class _Stat:
    def __init__(self):
        self.n = 0
        self.max_abs = 0.0
        self.max_rel = 0.0
        self.sum_sq = 0.0
        self.sum_sq_rel = 0.0
        self.n_diff = 0

    def add(self, std: np.ndarray, got: np.ndarray):
        a, b = std.astype(np.float64), got.astype(np.float64)
        fin = np.isfinite(a)
        d = np.abs(b[fin] - a[fin])
        self.n += int(fin.sum())
        if len(d):
            self.max_abs = max(self.max_abs, float(d.max()))
            self.sum_sq += float((d * d).sum())
            nz = a[fin] != 0
            if nz.any():
                rel = d[nz] / np.abs(a[fin][nz])
                self.max_rel = max(self.max_rel, float(rel.max()))
                self.sum_sq_rel += float((rel * rel).sum())
            self.n_diff += int((d > 0).sum())

    def to_dict(self):
        n = max(self.n, 1)
        return {"n": self.n, "n_changed": self.n_diff, "max_abs": self.max_abs, "rms_abs": (self.sum_sq / n) ** 0.5,
                "max_rel": self.max_rel, "rms_rel": (self.sum_sq_rel / n) ** 0.5}


def _bits(x: np.ndarray) -> np.ndarray:
    if x.dtype == np.float32:
        return np.ascontiguousarray(x).view(np.uint32)
    if x.dtype == np.float64:
        return np.ascontiguousarray(x).view(np.uint64)
    return x


def compare_column(obj: str, name: str, std, got, stat: _Stat | None) -> str | None:
    """None, or the first difference of one column of one batch (std, got: arrow columns)."""
    if std.type != got.type:
        return f"type {got.type} != {std.type}"
    so, sv, sn = _leaf(std)
    go, gv, gn = _leaf(got)
    if sn or gn:
        return "null entries"
    for lvl, (x, y) in enumerate(zip(so, go)):
        if not np.array_equal(x, y):
            return f"list lengths differ at depth {lvl + 1} ({len(x) - 1} vs {len(y) - 1} lists, {x[-1] if len(x) else 0} vs {y[-1] if len(y) else 0} entries)"
    if len(sv) != len(gv):
        return f"{len(gv)} values != {len(sv)}"
    kind = bound_of(obj, name)
    if kind[0] == "exact":
        same = _bits(sv) == _bits(gv)
        if not np.all(same):
            i = int(np.flatnonzero(~same)[0])
            return f"{int((~same).sum())} of {len(sv)} values differ, first at {i}: {gv[i]!r} != {sv[i]!r}"
        return None
    if sv.dtype.kind != "f":
        return f"bound declared on non-float type {sv.dtype}"
    fin = np.isfinite(sv)
    if not np.array_equal(_bits(sv)[~fin], _bits(gv)[~fin]):
        return "non-finite values differ"
    a, b = sv[fin].astype(np.float64), gv[fin].astype(np.float64)
    if not np.all(np.isfinite(b)):
        return "finite value decoded as non-finite"
    d = np.abs(b - a)
    lim = kind[1] * np.abs(a) if kind[0] == "rel" else np.full(len(a), kind[1])
    if stat is not None:
        stat.add(sv, gv)
    bad = d > lim
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        return (f"{int(bad.sum())} of {len(a)} values outside the {kind[0]} bound {kind[1]:.3g}, first: "
                f"{b[i]!r} for {a[i]!r}")
    return None


def _pull(it, n: int, schema: pa.Schema, lo: int, hi: int, carry: list) -> pa.Table:
    """The next n rows with lo <= event_id <= hi from a batch iterator of the standard shard(s)."""
    have = sum(t.num_rows for t in carry)
    while have < n:
        try:
            b = next(it)
        except StopIteration:
            break
        t = pa.Table.from_batches([b], schema=b.schema)
        ev = t.column("event_id").to_numpy()
        keep = (ev >= lo) & (ev <= hi)
        if not keep.all():
            t = t.filter(pa.array(keep))
        if t.num_rows:
            carry.append(t)
            have += t.num_rows
    if not carry:
        return schema.empty_table()
    allt = pa.concat_tables(carry)
    carry.clear()
    if allt.num_rows > n:
        carry.append(allt.slice(n))
    return allt.slice(0, n)


def _std_batches(files, batch):
    for f in files:
        yield from pq.ParquetFile(f).iter_batches(batch_size=batch)


def _event_sums(col, absolute: bool) -> np.ndarray:
    offs, v, _ = _leaf(col)
    v = v.astype(np.float64)
    v = np.where(np.isfinite(v), np.abs(v) if absolute else v, 0.0)
    cs = np.concatenate([[0.0], np.cumsum(v)])
    idx = offs[0]
    for o in offs[1:]:
        idx = o[idx]
    return cs[idx[1:]] - cs[idx[:-1]]


def reduced_path(release_root, prefix, obj, a, b) -> Path:
    return Path(release_root) / "parquet" / REDUCED_DIR / GROUP[obj] / obj / shard_name(f"{prefix}.{REDUCED_DIR}", obj, a, b)


def check(release_root, view, prefix, window, objects, shards_read: dict | None = None, geometry=None) -> list[Result]:
    """The three results for one chunk. view: the dir whose standard shards are compared (the chunk view, or the
    release root). shards_read: every reduced shard read is entered with its sha256."""
    import colliderml_reduced as cr

    a, b = window
    geo_path = Path(geometry) if geometry else cr.decode.DEFAULT_GEOMETRY
    geo = cr.load_geometry(geo_path)
    info = {"decoder_sha256": decoder_digests(), "geometry_content_sha256": geo.digest,
            "geometry_file_sha256": hashlib.sha256(geo_path.read_bytes()).hexdigest(), "format": FORMAT}
    inv = Result("reduced_inventory", thresholds={"schema_version_suffix": REDUCED_SUFFIX, "dir": f"parquet/{REDUCED_DIR}"},
                 info=dict(info))
    rt = Result("reduced_roundtrip", thresholds={"bounds": {o: {c: list(v) for c, v in d.items()} for o, d in BOUNDS.items()},
                                                 "default": "exact"}, info={"errors": {}, "rows": {}})
    ph = Result("reduced_physics", thresholds={"quantities": [list(p[:3]) for p in PHYSICS]}, info={"max_rel_diff": {}})
    decoded_cells = {}
    sums = {}
    for obj in objects:
        inv.expected += 1
        inv.examined += 1
        p = reduced_path(release_root, prefix, obj, a, b)
        std_files = [f for f in shards(Path(view), obj)
                     if (w := FNAME.match(f.name)) and int(w["a"]) <= b and int(w["b"]) >= a]
        if not p.exists():
            inv.fail(f"{obj}: reduced shard {p.name} missing in {p.parent}")
            continue
        if shards_read is not None:
            shards_read[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        others = [q.name for q in p.parent.iterdir() if q.name != p.name and (m := FNAME.match(q.name))
                  and int(m["a"]) <= b and int(m["b"]) >= a]
        hidden = [q.name for q in p.parent.iterdir() if not FNAME.match(q.name)]
        if others or hidden:
            inv.fail(f"{obj}: other file(s) in the reduced dir for this window: {(others + hidden)[:3]}")
            continue
        pf = pq.ParquetFile(p)
        meta = pf.schema_arrow.metadata or {}
        try:
            doc = cr.codec_of(pf.schema_arrow)
        except Exception as e:  # noqa: BLE001
            inv.fail(f"{obj}: {e}")
            continue
        std_schema = pq.ParquetFile(std_files[0]).schema_arrow if std_files else None
        std_version = ((std_schema.metadata or {}).get(b"schema_version", b"").decode() if std_schema is not None else "") \
            or SOURCE_SCHEMA_VERSION
        want_version = std_version + REDUCED_SUFFIX
        problems = []
        if meta.get(b"schema_version", b"").decode() != want_version or doc.get("schema_version") != want_version:
            problems.append(f"schema_version {meta.get(b'schema_version')!r} is not {want_version!r}")
        if meta.get(b"table", b"").decode() != f"{GROUP[obj]}/{obj}" or doc.get("table") != f"{GROUP[obj]}/{obj}":
            problems.append(f"table key {meta.get(b'table')!r}")
        if doc.get("source_schema_version") != std_version:
            problems.append(f"source_schema_version {doc.get('source_schema_version')!r} is not {std_version!r}")
        if b"column_notes" not in meta:
            problems.append("no column_notes")
        if std_schema is None:
            problems.append("no standard shard to compare with")
        else:
            names = [c["name"] for c in doc["columns"]]
            if ["event_id"] + names != std_schema.names:
                problems.append("the codec does not name the standard columns in the standard order")
        if doc.get("geometry_sha256") not in (None, geo.digest):
            problems.append(f"geometry digest {doc.get('geometry_sha256')} is not the lookup's {geo.digest}")
        for c in doc["columns"]:
            kind = bound_of(obj, c["name"])
            lossy_codec = c["codec"] in ("round_rel", "round_abs")
            if lossy_codec and kind[0] == "exact":
                problems.append(f"{c['name']}: stored with {c['codec']} but declared exact")
        if problems:
            for x in problems:
                inv.fail(f"{obj}: {x}")
            continue

        # ---- round trip, row group by row group
        cols = std_schema.names[1:]
        fails = {c: None for c in ["event_id"] + cols}
        stats = {c: _Stat() for c in cols if bound_of(obj, c)[0] != "exact"}
        rows = 0
        carry: list = []
        it = _std_batches(std_files, 64)
        qsum = {q: ([], []) for blk, o, q, _c in PHYSICS if o == obj}
        try:
            for dec_t in cr.iter_decoded(p, geo):
                n = dec_t.num_rows
                std_t = _pull(it, n, std_schema, a, b, carry)
                rows += n
                if std_t.num_rows != n:
                    fails["event_id"] = fails["event_id"] or f"reduced has rows the standard shard lacks ({n} vs {std_t.num_rows})"
                    break
                if not np.array_equal(std_t.column("event_id").to_numpy(), dec_t.column("event_id").to_numpy()) \
                        or std_t.column("event_id").type != dec_t.column("event_id").type:
                    fails["event_id"] = fails["event_id"] or "event ids differ"
                    break
                std_c = canonical(obj, std_t)
                for c in cols:
                    if fails[c] is None:
                        fails[c] = compare_column(obj, c, std_c.column(c), dec_t.column(c), stats.get(c))
                if dec_t.schema.remove_metadata() != std_schema.remove_metadata():
                    fails["event_id"] = fails["event_id"] or "decoded schema differs from the standard schema"
                for blk, o, q, c in PHYSICS:
                    if o != obj:
                        continue
                    for side, t in ((0, std_t), (1, dec_t)):
                        if c is None:
                            off, _ = _parts(t.column(cols[0]))
                            qsum[q][side].append(np.diff(off).astype(np.float64))
                        else:
                            qsum[q][side].append(_event_sums(t.column(c), absolute=True))
                if obj == "calo_cells":
                    off, cid = _parts(dec_t.column("cell_id"))
                    cid = cid.to_numpy(zero_copy_only=False)
                    for i, e in enumerate(dec_t.column("event_id").to_numpy().tolist()):
                        decoded_cells[e] = cid[off[i]:off[i + 1]]
                if obj == "calo_clusters" and "calo_cells" in objects:
                    off, inner = _parts(dec_t.column("cell_ids"))
                    ioff, cid = _parts(inner)
                    cid = cid.to_numpy(zero_copy_only=False)
                    for i, e in enumerate(dec_t.column("event_id").to_numpy().tolist()):
                        sums.setdefault("cluster_cells", {})[e] = cid[ioff[off[i]]:ioff[off[i + 1]]]
            rest = _pull(it, 1, std_schema, a, b, carry)
            if rest.num_rows and fails["event_id"] is None:
                fails["event_id"] = "the standard shard has rows the reduced shard lacks"
        except Exception as e:  # noqa: BLE001
            fails["event_id"] = fails["event_id"] or f"exception: {e!r}"
        if rows != b - a + 1 and fails["event_id"] is None:
            fails["event_id"] = f"{rows} rows for the window {a}-{b}"
        rt.info["rows"][obj] = rows
        for c in ["event_id"] + cols:
            rt.expected += 1
            rt.examined += 1
            if fails["event_id"] is not None and c != "event_id":
                rt.fail(f"{obj}.{c}: not compared ({fails['event_id']})")
            elif fails[c] is not None:
                rt.fail(f"{obj}.{c}: {fails[c]}")
        rt.info["errors"][obj] = {c: {"bound": list(bound_of(obj, c)), **s.to_dict()} for c, s in stats.items()}
        for blk, o, q, c in PHYSICS:
            if o != obj:
                continue
            ph.expected += 1
            ph.examined += 1
            if fails["event_id"] is not None or not qsum[q][0]:
                ph.fail(f"{blk}/{obj}.{q}: not compared")
                continue
            s0, s1 = np.concatenate(qsum[q][0]), np.concatenate(qsum[q][1])
            kind = ("exact",) if c is None else bound_of(obj, c)
            diff = np.abs(s1 - s0)
            # a sum of n float32 values is compared in float64: allow the declared bound on the sum itself
            lim = np.zeros(len(s0)) if kind[0] == "exact" else \
                kind[1] * np.abs(s0) if kind[0] == "rel" else None
            if lim is None:
                lim = np.full(len(s0), np.inf)     # absolute bounds are per value: the sum is only reported
            rel = float(np.max(diff / np.where(s0 != 0, np.abs(s0), 1.0))) if len(s0) else 0.0
            ph.info["max_rel_diff"][f"{blk}/{obj}.{q}"] = rel
            if np.any(diff > lim):
                i = int(np.argmax(diff - lim))
                ph.fail(f"{blk}/{obj}.{q}: event row {i}: {s1[i]!r} != {s0[i]!r} (bound {list(kind)})")
    # decoded cluster cells are cells of the decoded event
    cc = sums.get("cluster_cells")
    if cc is not None:
        rt.expected += 1
        rt.examined += 1
        bad = [e for e, ids in cc.items() if e not in decoded_cells or not np.isin(ids, decoded_cells[e]).all()]
        if bad:
            rt.fail(f"calo_clusters.cell_ids: decoded cluster cells absent from the decoded calo_cells in {len(bad)} event(s), e.g. {bad[0]}")
    return [inv, rt, ph]


# ------------------------------------------------------------------------------------------- self-test
def _contract_types(contracts_dir, obj, particles_contract):
    stem = particles_contract if obj == "particles" else obj
    return [(f["name"], f["type"], f.get("nullable", True))
            for f in json.loads((Path(contracts_dir) / f"{stem}.json").read_text())["fields"]]


_NP = {"bool": np.bool_, "int8": np.int8, "int32": np.int32, "int64": np.int64, "uint8": np.uint8, "uint16": np.uint16,
       "uint32": np.uint32, "uint64": np.uint64, "float": np.float32}


def fixture_tables(geo, n_events=6, seed=1, contracts_dir=HERE / "contracts", particles_contract="particles_pu0",
                   first_event=0) -> dict:
    """Small standard tables of all ten objects with the contract schemas: random values, cell ids of volumes of
    the lookup (one unknown volume, negative grid indices), hits on surfaces of the lookup with positions and
    angles as the packager computes them, a NaN, an infinity, +-0 and denormal floats."""
    import colliderml_reduced as cr

    rng = np.random.default_rng(seed)
    out = {}
    for obj in GROUP:
        fields = _contract_types(contracts_dir, obj, particles_contract)
        n_per = rng.integers(0, 40, size=n_events)
        n_per[0] = 0                                    # an empty event
        off = np.concatenate([[0], np.cumsum(n_per)]).astype(np.int32)
        n = int(off[-1])
        cols, schema = [], []
        for name, typ, nullable in fields:
            depth = typ.count("list<")
            leaf = typ.replace("list<element: ", "").replace(">", "")
            pt = cr.decode.arrow_type(leaf, depth)
            schema.append(pa.field(name, pt, nullable=nullable))
            if name == "event_id":
                cols.append(pa.array(np.arange(first_event, first_event + n_events), type=pa.uint32()))
                continue

            def values(m):
                if leaf == "float":
                    v = (rng.standard_normal(m) * 10.0 ** rng.integers(-3, 4, size=m)).astype(np.float32)
                    if m > 8:
                        v[:6] = np.array([np.nan, np.inf, 0.0, -0.0, 1e-42, -1e-30], dtype=np.float32)
                    return v
                if leaf == "bool":
                    return rng.integers(0, 2, size=m).astype(bool)
                hi = min(np.iinfo(_NP[leaf]).max, 5000)
                return rng.integers(0, hi, size=m).astype(_NP[leaf])
            if depth == 1:
                arr = pa.ListArray.from_arrays(pa.array(off), pa.array(values(n), type=cr.decode._LEAF[leaf]), type=pt)
            else:
                k = rng.integers(0, 5, size=n)
                ioff = np.concatenate([[0], np.cumsum(k)]).astype(np.int32)
                inner = pa.ListArray.from_arrays(pa.array(ioff), pa.array(values(int(ioff[-1])), type=cr.decode._LEAF[leaf]),
                                                 type=pt.value_type)
                arr = pa.ListArray.from_arrays(pa.array(off), inner, type=pt)
            cols.append(arr)
        t = pa.Table.from_arrays(cols, schema=pa.schema(schema))

        def put(tbl, name, vals):
            i = tbl.schema.get_field_index(name)
            f = tbl.schema.field(i)
            return tbl.set_column(i, f, pa.ListArray.from_arrays(pa.array(off), pa.array(vals, type=f.type.value_type), type=f.type))
        if obj == "calo_cells" and n:
            vol = geo.calo_key[rng.integers(0, len(geo.calo_key), size=n)].astype(np.uint64)
            vol[-1] = np.uint64(0x00FFFFFF)                 # a volume the lookup does not list
            ix = rng.integers(-60, 60, size=n).astype(np.int16).view(np.uint16).astype(np.uint64)
            iy = (np.arange(n) - n // 2).astype(np.int16).view(np.uint16).astype(np.uint64)   # unique per table
            cid = vol | (ix << np.uint64(32)) | (iy << np.uint64(48))
            x, y, z, det = geo.cell_position(cid)
            x[:3] = np.nextafter(x[:3], np.float32(np.inf))  # values one ulp off the prediction
            t = put(put(put(put(put(t, "cell_id", cid), "x", x), "y", y), "z", z), "detector", det)
            out["_cell_ids"] = (off, cid)
        if obj == "calo_clusters" and n and "_cell_ids" in out:
            coff, cid = out["_cell_ids"]
            i = t.schema.get_field_index("cell_ids")
            f = t.schema.field(i)
            lists, ioff = [], [0]
            for e in range(n_events):
                cells = cid[coff[e]:coff[e + 1]] if e < len(coff) - 1 else cid[:0]
                for _ in range(int(n_per[e])):
                    pick = rng.permutation(cells)[: int(rng.integers(0, min(len(cells), 6) + 1))]
                    lists.append(pick)
                    ioff.append(ioff[-1] + len(pick))
            flat = np.concatenate(lists) if lists else np.empty(0, np.uint64)
            inner = pa.ListArray.from_arrays(pa.array(np.array(ioff, dtype=np.int32)), pa.array(flat.astype(np.uint64), type=pa.uint64()),
                                             type=f.type.value_type)
            t = t.set_column(i, f, pa.ListArray.from_arrays(pa.array(off), inner, type=f.type))
        if obj in ("tracker_hits", "tracker_simhits") and n:
            j = rng.integers(0, len(geo.trk_key), size=n)
            key = geo.trk_key[j]
            vol = (key >> np.uint64(48)).astype(np.uint8)
            lay = ((key >> np.uint64(32)) & np.uint64(0xFFFF)).astype(np.uint16)
            srf = (key & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            srf[-1] = 4000000                              # a surface the lookup does not list
            t = put(put(put(t, "volume_id", vol), "layer_id", lay), "surface_id", srf)
            if obj == "tracker_hits":
                idx = geo.surface_index(vol, lay, srf)
                l0 = (rng.standard_normal(n) * 5).astype(np.float32)
                l1 = (rng.standard_normal(n) * 5).astype(np.float32)
                s0 = rng.integers(1, 5, size=n).astype(np.uint16)
                s1 = rng.integers(1, 5, size=n).astype(np.uint16)
                x, y, z = geo.hit_position(idx, l0, l1)
                x[-1], y[-1], z[-1] = 12.5, -3.0, 100.0
                ang = geo.hit_angles(idx, s0, s1, x, y, z)
                for nm, v in (("loc0", l0), ("loc1", l1), ("size_loc0", s0), ("size_loc1", s1), ("x", x), ("y", y), ("z", z)):
                    t = put(t, nm, v)
                for nm, v in ang.items():
                    t = put(t, nm, v)
        if obj in ("particles", "generator_particles") and n:
            px, py, pz, m = (_leaf(t.column(c))[1] for c in ("px", "py", "pz", "mass"))
            e = cr.decode.energy_from_momentum(px, py, pz, m)
            e[1::7] = np.nextafter(e[1::7], np.float32(np.inf))
            t = put(t, "energy", e)
        out[obj] = t
    out.pop("_cell_ids", None)
    return out


def write_fixture(root, prefix, tables, a, b, geo, reduced=True, version=SOURCE_SCHEMA_VERSION) -> dict:
    """<root>/parquet/<group>/<obj>/ standard shards (with the v23 footer) and, with reduced, their reduced
    shards written by the converter. Returns {obj: (standard path, reduced path)}."""
    sys.path.insert(0, str(DECODER_DIR))
    import convert_reduced as conv

    paths = {}
    for obj, t in tables.items():
        d = Path(root) / "parquet" / GROUP[obj] / obj
        d.mkdir(parents=True, exist_ok=True)
        name = shard_name(prefix, obj, a, b)
        t = t.replace_schema_metadata({"schema_version": version, "table": f"{GROUP[obj]}/{obj}"})
        pq.write_table(t, d / name, compression="snappy")
        rp = reduced_path(root, prefix, obj, a, b)
        if reduced:
            rp.parent.mkdir(parents=True, exist_ok=True)
            conv.convert_file(obj, d / name, rp, geo, batch_events=4, source_schema_version=version)
        paths[obj] = (d / name, rp)
    return paths


def _rewrite(path, fn):
    """Rewrite a reduced shard with fn(table) -> table, keeping the footer."""
    pf = pq.ParquetFile(path)
    t = pf.read()
    meta = pf.schema_arrow.metadata
    out = fn(t)
    pq.write_table(out.replace_schema_metadata(meta), path, compression="zstd")


def _set_flat(t, name, edit):
    i = t.schema.get_field_index(name)
    f = t.schema.field(i)
    off, values = _parts(t.column(name))
    depth2 = pa.types.is_list(values.type)
    if depth2:
        ioff, leaf = _parts(values)
        v = leaf.to_numpy(zero_copy_only=False).copy()
        edit(v)
        values = pa.ListArray.from_arrays(pa.array(ioff.astype(np.int32)), pa.array(v, type=leaf.type), type=values.type)
    else:
        v = values.to_numpy(zero_copy_only=False).copy()
        edit(v)
        values = pa.array(v, type=values.type)
    return t.set_column(i, f, pa.ListArray.from_arrays(pa.array(off.astype(np.int32)), values, type=f.type))


def selftest(tmp=None, verbose=True) -> int:
    """A clean fixture must pass; each injected fault must fail the named result with the named text."""
    import shutil
    import tempfile

    import colliderml_reduced as cr

    geo = cr.load_geometry()
    base = Path(tempfile.mkdtemp(prefix="reduced_selftest_", dir=tmp))
    prefix, a, b = "selftest.ttbar.v23", 0, 5
    objects = list(GROUP)
    failures = []

    def fresh(name):
        root = base / name
        return root, write_fixture(root, prefix, fixture_tables(geo), a, b, geo)

    def run(root):
        return {r.check: r for r in check(root, root, prefix, (a, b), objects)}

    def expect(name, res, which, text, also=()):
        r = res[which]
        hit = (not r.passed) and bool(r.details) and all(text in d for d in r.details[:1]) and \
            all(x.passed for k, x in res.items() if k != which and k not in also)
        if verbose:
            print(f"{'ok  ' if hit else 'MISS'} {name}: {which} {'fails' if not r.passed else 'passes'} {r.details[:1]}")
        if not hit:
            failures.append(name)

    try:
        root, paths = fresh("clean")
        res = run(root)
        clean = all(r.passed for r in res.values())
        if verbose:
            print(f"{'ok  ' if clean else 'MISS'} clean fixture: " + ", ".join(f"{k} {r.examined - r.failed}/{r.expected}" for k, r in res.items()))
        if not clean:
            failures.append("clean")
            for r in res.values():
                print("   ", r.check, r.details[:5])

        def flip(v):
            v[len(v) // 2] ^= 1
        root, paths = fresh("flipped_id")
        _rewrite(paths["tracks"][1], lambda t: _set_flat(t, "majority_particle_id", flip))
        expect("flipped particle id in tracks", run(root), "reduced_roundtrip", "tracks.majority_particle_id")

        root, paths = fresh("flipped_link")
        _rewrite(paths["tracker_hits"][1], lambda t: _set_flat(t, "simhit_ids", flip))
        expect("flipped simhit link in tracker_hits", run(root), "reduced_roundtrip", "tracker_hits.simhit_ids")

        def bump(v):
            v[len(v) // 2] += np.uint64(1)
        root, paths = fresh("flipped_cell")
        _rewrite(paths["calo_clusters"][1], lambda t: _set_flat(t, "cell_key_delta", bump))
        expect("changed cell id of a cluster", run(root), "reduced_roundtrip", "calo_clusters.cell_ids")

        root, paths = fresh("dropped_row")
        _rewrite(paths["pfos"][1], lambda t: t.slice(0, t.num_rows - 1))
        expect("dropped event row in pfos", run(root), "reduced_roundtrip", "pfos.event_id", also=("reduced_physics",))

        def drop_entry(t):
            i = t.schema.get_field_index("true_x")
            off, values = _parts(t.column("true_x"))
            row = int(np.flatnonzero(np.diff(off) > 0)[0])
            off2 = off.copy()
            off2[row + 1:] -= 1
            vals = pa.concat_arrays([values.slice(0, off[row]), values.slice(off[row] + 1)])
            return t.set_column(i, t.schema.field(i), pa.ListArray.from_arrays(pa.array(off2.astype(np.int32)), vals,
                                                                                 type=t.schema.field(i).type))
        root, paths = fresh("dropped_hit")
        _rewrite(paths["tracker_simhits"][1], drop_entry)
        expect("dropped simhit entry", run(root), "reduced_roundtrip", "tracker_simhits.true_x")

        def move(v):
            v[len(v) // 2] += np.int32(1 << 12)            # 4096 float32 steps in the stored residual
        root, paths = fresh("position")
        _rewrite(paths["tracker_hits"][1], lambda t: _set_flat(t, "x__resid", move))
        expect("moved hit position (exact column)", run(root), "reduced_roundtrip", "tracker_hits.x", also=("reduced_physics",))

        def shift(v):
            k = int(np.flatnonzero(np.isfinite(v) & (np.abs(v) > 1e-3))[-1])
            v[k] = v[k] + np.float32(0.01)                  # 10 um on a column with a 0.06 um bound
        root, paths = fresh("out_of_bound")
        _rewrite(paths["tracker_simhits"][1], lambda t: _set_flat(t, "true_x", shift))
        expect("simhit position outside its bound", run(root), "reduced_roundtrip", "outside the abs bound")

        def scale(v):
            k = np.isfinite(v) & (v != 0) & (np.abs(v) < 1e30)
            v[k] = v[k] * np.float32(1.01)
        root, paths = fresh("energy")
        _rewrite(paths["calo_cells"][1], lambda t: _set_flat(t, "energy", scale))
        res = run(root)
        expect("cell energies scaled by 1%", res, "reduced_roundtrip", "outside the rel bound", also=("reduced_physics",))
        expect("cell energy sum (physics spot check)", res, "reduced_physics", "calo_cells.sum_cell_energy",
               also=("reduced_roundtrip",))

        root, paths = fresh("missing")
        paths["vertices"][1].unlink()
        expect("missing reduced shard", run(root), "reduced_inventory", "vertices: reduced shard")

        root, paths = fresh("geometry")
        other = cr.Geometry({k: (getattr(geo, k) + 1e-3 if k == "calo_origin" else getattr(geo, k)) for k in cr.geometry.ARRAYS})
        import convert_reduced as conv
        conv.convert_file("calo_cells", paths["calo_cells"][0], paths["calo_cells"][1], other, batch_events=4)
        expect("reduced shard written with another geometry lookup", run(root), "reduced_inventory", "geometry digest",
               also=("reduced_roundtrip",))

        root, paths = fresh("version")
        def restamp(path):
            pf = pq.ParquetFile(path)
            meta = dict(pf.schema_arrow.metadata)
            meta[b"schema_version"] = b"colliderml-release2-v23.1"
            pq.write_table(pf.read().replace_schema_metadata(meta), path, compression="zstd")
        restamp(paths["tracks"][1])
        expect("reduced shard stamped with the standard schema_version", run(root), "reduced_inventory", "schema_version")

        root, paths = fresh("stray")
        (paths["tracks"][1].parent / ".stray.tmp").write_text("x")
        expect("stray file in a reduced dir", run(root), "reduced_inventory", "other file(s)")
    finally:
        shutil.rmtree(base, ignore_errors=True)
    if verbose:
        print("selftest:", "PASS" if not failures else f"FAIL {failures}")
    return 0 if not failures else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--release-root")
    ap.add_argument("--view", help="dir with the standard shards (default: the release root)")
    ap.add_argument("--prefix")
    ap.add_argument("--first", type=int)
    ap.add_argument("--last", type=int)
    ap.add_argument("--objects", default=",".join(GROUP))
    ap.add_argument("--geometry")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    read = {}
    res = check(a.release_root, a.view or a.release_root, a.prefix, (a.first, a.last), a.objects.split(","), read, a.geometry)
    doc = write_results(res, Path(a.out), {"release_root": a.release_root, "window": [a.first, a.last], "shards": read})
    for r in res:
        print(f"{'PASS' if r.passed else 'FAIL'} {r.check:20s} expected {r.expected} examined {r.examined} failed {r.failed} {r.details[:3]}")
    return 0 if doc["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
