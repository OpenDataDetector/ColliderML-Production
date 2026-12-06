"""The reduced format of the v23 tables (scripts/production/reduced_format): converter, decoder, geometry lookup,
the round-trip verifier with its injected faults, the packaging hook and the controller binding."""
import ast
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
RF = REPO / "scripts" / "production" / "reduced_format"
VERIFY = REPO / "scripts" / "production" / "verify"
for p in (RF, VERIFY, REPO / "scripts" / "postprocessing", Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))

import colliderml_reduced as cr  # noqa: E402
import convert_reduced as conv  # noqa: E402
import reduced_roundtrip as rr  # noqa: E402
import reduced_spec as rs  # noqa: E402

GEO = cr.load_geometry()
PREFIX = "selftest.ttbar.v23"


def _fixture(tmp_path, **kw):
    tables = rr.fixture_tables(GEO, **kw)
    return tables, rr.write_fixture(tmp_path, PREFIX, tables, 0, 5, GEO)


def _check(root):
    return {r.check: r for r in rr.check(root, root, PREFIX, (0, 5), list(rr.GROUP))}


# ---------------------------------------------------------------------------------------- numeric steps
def test_round_rel_bound_and_special_values():
    rng = np.random.default_rng(3)
    x = (rng.standard_normal(20000) * 10.0 ** rng.integers(-30, 30, size=20000)).astype(np.float32)
    for bits in (12, 16):
        r = conv.round_rel(x, bits)
        assert np.all(np.abs(r.astype(np.float64) - x) <= 2.0 ** -(bits + 1) * np.abs(x.astype(np.float64)))
        assert np.all((r.view(np.uint32) & np.uint32((1 << (23 - bits)) - 1)) == 0), "the dropped mantissa bits are zero"
        assert np.array_equal(conv.round_rel(r, bits), r), "idempotent"
    special = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, 1e-42, -1e-45, np.finfo(np.float32).max], dtype=np.float32)
    assert np.array_equal(conv.round_rel(special, 12).view(np.uint32), special.view(np.uint32)), \
        "non-finite, zero, subnormal and the largest float are kept bit for bit"
    # half-way cases round to even, on both sides of a power of two
    one = np.float32(1.0).view(np.uint32)
    half = np.array([one + (1 << 10), one + 3 * (1 << 10)], dtype=np.uint32).view(np.float32)
    assert conv.round_rel(half, 12).view(np.uint32).tolist() == [one, one + (1 << 12)]


def test_round_abs_bound_and_special_values():
    rng = np.random.default_rng(4)
    x = (rng.standard_normal(20000) * 10.0 ** rng.integers(-6, 6, size=20000)).astype(np.float32)
    r = conv.round_abs(x, -13)
    assert np.all(np.abs(r.astype(np.float64) - x) <= 2.0 ** -14)
    assert np.array_equal(conv.round_abs(r, -13), r)
    big = np.array([3.0e6, -45817.1172], dtype=np.float32)       # float32 spacing above the step: unchanged
    assert np.array_equal(conv.round_abs(big, -13)[:1], big[:1])
    special = np.array([np.nan, np.inf, -np.inf], dtype=np.float32)
    assert np.array_equal(conv.round_abs(special, -13).view(np.uint32), special.view(np.uint32))


def test_cell_key_is_a_bijection_in_signed_grid_order():
    rng = np.random.default_rng(5)
    cid = rng.integers(0, 2**63, size=5000, dtype=np.int64).astype(np.uint64) * np.uint64(2) + np.uint64(1)
    key = cr.decode.cell_key(cid)
    assert np.array_equal(cr.decode.cell_id_from_key(key), cid)
    assert np.array_equal(key, rr._cell_key(cid)), "the verifier's own statement of the key agrees"
    mk = lambda vol, ix, iy: np.uint64(vol) | (np.uint64(np.int16(ix).view(np.uint16)) << np.uint64(32)) | \
        (np.uint64(np.int16(iy).view(np.uint16)) << np.uint64(48))
    order = [mk(5, -3, -2), mk(5, 4, -2), mk(5, -7, 0), mk(5, 0, 1), mk(6, -9, -9)]
    k = cr.decode.cell_key(np.array(order, dtype=np.uint64))
    assert np.all(k[1:] > k[:-1]), "volume, then iy, then ix, negative indices first"


def test_delta_coding_round_trip_with_empty_lists():
    rng = np.random.default_rng(6)
    off = np.array([0, 0, 4, 4, 9, 10, 10])
    keys = np.sort(rng.integers(0, 2**62, size=10).astype(np.uint64))
    keys[4:9] = np.sort(keys[4:9])
    steps = conv.delta_encode(off, keys)
    assert steps[0] == keys[0] and steps[4] == keys[4] and steps[9] == keys[9]
    assert np.array_equal(cr.decode.delta_decode(off, steps), keys)
    assert len(cr.decode.delta_decode(np.array([0, 0]), np.empty(0, np.uint64))) == 0


def test_residual_is_exact_for_any_prediction():
    a = np.array([1.5, -0.0, np.nan, np.inf, 3e-40, 7.25], dtype=np.float32)
    for pred in (np.zeros(6, np.float32), a[::-1].copy(), np.full(6, np.nan, np.float32)):
        back = cr.decode.apply_residual(pred, conv.residual(a, pred))
        assert np.array_equal(back.view(np.uint32), a.view(np.uint32))
    d = np.array([9, 14, 0, 255], dtype=np.uint8)
    assert np.array_equal(cr.decode.apply_residual(np.array([10, 10, 255, 0], np.uint8), conv.residual(d, np.array([10, 10, 255, 0], np.uint8))), d)


# ---------------------------------------------------------------------------------------- geometry lookup
def test_geometry_lookup_digest_is_the_configured_one():
    cfgs = [yaml.safe_load(open(REPO / f"configs_production/{c}/ttbar/v23/package_parquet_config.yaml"))
            for c in ("hard_scatter", "full_pileup")]
    for cfg in cfgs:
        red = cfg["reduced_format"]
        assert red["geometry_sha256"] == GEO.digest
        assert red["schema_version"] == rs.SCHEMA_VERSION == cfg["schema_version"] + rs.REDUCED_SUFFIX
    assert cfgs[0]["reduced_format"]["carried"] == ["particles"] and "carried" not in cfgs[1]["reduced_format"]
    assert (RF / "colliderml_reduced" / "odd_geometry_lut.npz.sha256").read_text().split()[0] == GEO.digest
    assert len(GEO.trk_key) == 18824 and len(GEO.calo_key) == 4032
    # orthonormal local axes; every calorimeter volume has two grid steps of non-zero length
    assert np.abs(np.einsum("ij,ij->i", GEO.trk_u, GEO.trk_v)).max() < 1e-9
    assert np.linalg.norm(GEO.calo_ex, axis=1).min() > 1 and np.linalg.norm(GEO.calo_ey, axis=1).min() > 1
    assert sorted(set(GEO.calo_detector.tolist())) == [9, 10, 11, 12, 13, 14]


def test_geometry_digest_depends_on_content_not_on_the_file(tmp_path):
    arrays = {k: getattr(GEO, k) for k in cr.geometry.ARRAYS}
    np.savez(tmp_path / "a.npz", **arrays)
    np.savez_compressed(tmp_path / "b.npz", **arrays)
    assert cr.Geometry.load(tmp_path / "a.npz").digest == cr.Geometry.load(tmp_path / "b.npz").digest == GEO.digest
    arrays["trk_origin"] = arrays["trk_origin"].copy()
    arrays["trk_origin"][0, 0] += 1e-9
    assert cr.Geometry(arrays).digest != GEO.digest
    arrays["trk_key"] = arrays["trk_key"][::-1]
    with pytest.raises(ValueError, match="ascending"):
        cr.Geometry(arrays)


def test_angle_prediction_equals_the_packager_definition():
    ha = pytest.importorskip("utils.hit_angles")
    rng = np.random.default_rng(7)
    j = rng.integers(0, len(GEO.trk_key), size=500)
    key = GEO.trk_key[j]
    vol, lay, srf = (key >> np.uint64(48)), (key >> np.uint64(32)) & np.uint64(0xFFFF), key & np.uint64(0xFFFFFFFF)
    s0, s1 = rng.integers(1, 6, size=500), rng.integers(1, 6, size=500)
    x, y, z = GEO.hit_position(j, rng.standard_normal(500), rng.standard_normal(500))
    n = np.cross(GEO.trk_u, GEO.trk_v)
    surf = {"key": ha._key(*((GEO.trk_key >> np.uint64(48)), (GEO.trk_key >> np.uint64(32)) & np.uint64(0xFFFF),
                            GEO.trk_key & np.uint64(0xFFFFFFFF))), "u": GEO.trk_u, "v": GEO.trk_v, "n": n,
            "thickness": GEO.trk_thickness, "pitch0": GEO.trk_pitch0, "pitch1": GEO.trk_pitch1}
    want = ha.compute(surf, vol, lay, srf, s0, s1, x, y, z)
    got = GEO.hit_angles(j, s0, s1, x, y, z)
    for c in cr.geometry.ANGLE_COLUMNS:
        assert np.max(np.abs(want[c].astype(np.float64) - got[c])) <= rs.ANGLE_BOUND, c


# ---------------------------------------------------------------------------------------- specification
def test_spec_names_every_contract_column_and_the_verifier_bounds():
    for obj in rs.GROUP:
        for contract in (("particles_pu0", "particles_pu200") if obj == "particles" else (obj,)):
            fields = [f["name"] for f in json.loads((VERIFY / "contracts" / f"{contract}.json").read_text())["fields"]]
            listed = [c for c, _ in rs.SPEC[obj]]
            assert fields[0] == "event_id"
            assert fields[1:] == [c for c in listed if c in fields], (obj, contract)
            assert set(listed) - set(fields) <= rs.OPTIONAL.get(obj, set()), (obj, contract)
        for c, _ in rs.SPEC[obj]:
            assert rs.bound_of(obj, c) == rr.bound_of(obj, c), (obj, c)
        assert set(rr.BOUNDS.get(obj, {})) <= {c for c, _ in rs.SPEC[obj]}
    assert set(rr.BOUNDS) <= set(rs.GROUP) and rr.GROUP == rs.GROUP
    assert (rr.REDUCED_DIR, rr.REDUCED_SUFFIX, rr.SOURCE_SCHEMA_VERSION, rr.FORMAT) == \
        (rs.REDUCED_DIR, rs.REDUCED_SUFFIX, rs.SOURCE_SCHEMA_VERSION, cr.FORMAT)
    # a column that feeds a prediction is never rounded
    for obj, cols in rs.SPEC.items():
        codecs = dict(cols)
        for c, codec in cols:
            if codec[0] == "residual":
                for need in cr.decode.PREDICTION_INPUTS[codec[1]]:
                    assert codecs[need][0] in ("plain", "cell_key_delta", "residual"), (obj, c, need)
    import contracts
    assert rs.SOURCE_SCHEMA_VERSION == contracts.SCHEMA_VERSION


def test_decoder_imports_only_numpy_and_pyarrow():
    allowed = {"__future__", "hashlib", "json", "pathlib", "numpy", "pyarrow"}
    for f in (RF / "colliderml_reduced").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.Import):
                assert {a.name.split(".")[0] for a in node.names} <= allowed, f.name
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                assert node.module.split(".")[0] in allowed, (f.name, node.module)


# ---------------------------------------------------------------------------------------- round trip
def test_fixture_round_trip_passes_and_decodes_to_the_standard_schema(tmp_path):
    tables, paths = _fixture(tmp_path)
    res = _check(tmp_path)
    assert all(r.passed for r in res.values()), {k: r.details for k, r in res.items()}
    assert res["reduced_roundtrip"].expected == sum(t.num_columns for t in tables.values()) + 1
    for obj, (std, red) in paths.items():
        back = cr.read_table(red)
        want = pq.read_table(std)
        assert back.schema.remove_metadata() == want.schema.remove_metadata(), obj
        assert back.schema.metadata[b"schema_version"] == rs.SOURCE_SCHEMA_VERSION.encode()
        meta = pq.ParquetFile(red).schema_arrow.metadata
        assert meta[b"schema_version"] == rs.SCHEMA_VERSION.encode() and meta[b"table"] == f"{rs.GROUP[obj]}/{obj}".encode()
        assert red.name == f"{PREFIX}.reduced.{rs.GROUP[obj]}.{obj}.events0000000-0000005.parquet"
        assert red.name != std.name and red.parent == tmp_path / "parquet" / "reduced" / rs.GROUP[obj] / obj
    # exact tables are equal as arrow tables (NaN aside); the two calorimeter tables in the canonical order
    for obj in ("vertices", "pfos"):
        a, b = pq.read_table(paths[obj][0]), cr.read_table(paths[obj][1])
        for c in a.column_names:
            assert rr.compare_column(obj, c, a.column(c), b.column(c), None) is None
    cells = cr.read_table(paths["calo_cells"][1])
    off, cid = cr.decode.flat1(cells.column("cell_id"))
    for i in range(len(off) - 1):
        k = cr.decode.cell_key(cid[off[i]:off[i + 1]])
        assert np.all(k[1:] > k[:-1])
    std_cells = cr.canonical_cells(pq.read_table(paths["calo_cells"][0]))
    assert std_cells.column("cell_id").combine_chunks().equals(cells.column("cell_id").combine_chunks())
    assert std_cells.column("contrib_particle_ids").combine_chunks().equals(cells.column("contrib_particle_ids").combine_chunks())


def test_exact_columns_are_bit_identical_including_predicted_ones(tmp_path):
    tables, paths = _fixture(tmp_path)
    for obj, cols in (("tracker_hits", ("x", "y", "z", "local_eta", "phi_angle", "loc0", "particle_ids")),
                      ("particles", ("energy", "px", "particle_id", "parent_ids")),
                      ("generator_particles", ("energy",))):
        a, b = pq.read_table(paths[obj][0]), cr.read_table(paths[obj][1])
        for c in cols:
            x, y = rr._leaf(a.column(c))[1], rr._leaf(b.column(c))[1]
            assert np.array_equal(rr._bits(x), rr._bits(y)), (obj, c)
    red = pq.read_table(paths["tracker_hits"][1])
    assert "x" not in red.column_names and "x__resid" in red.column_names and "local_eta__resid" in red.column_names
    assert "energy" not in pq.read_table(paths["particles"][1]).column_names


def test_decoder_reads_a_column_subset_and_row_groups(tmp_path):
    tables, paths = _fixture(tmp_path)
    t = cr.read_table(paths["tracker_hits"][1], columns=["x", "phi_angle"])
    assert t.column_names == ["event_id", "x", "phi_angle"]
    assert pq.ParquetFile(paths["tracker_hits"][1]).metadata.num_row_groups == 2      # batch_events 4, 6 events
    parts = list(cr.iter_decoded(paths["calo_cells"][1]))
    assert [p.num_rows for p in parts] == [4, 2]
    whole, joined = cr.read_table(paths["calo_cells"][1]), pa.concat_tables(parts)
    for c in whole.column_names[1:]:
        assert rr.compare_column("tracks", c, whole.column(c), joined.column(c), None) is None   # "tracks": all exact
    cr.decode_file(paths["tracks"][1], tmp_path / "tracks_std.parquet")
    a, b = pq.read_table(paths["tracks"][0]), pq.read_table(tmp_path / "tracks_std.parquet")
    for c in a.column_names:
        assert rr.compare_column("tracks", c, a.column(c), b.column(c), None) is None
    with pytest.raises(cr.ReducedFormatError, match="no column"):
        cr.read_table(paths["tracks"][1], columns=["nope"])
    with pytest.raises(cr.ReducedFormatError, match="not a reduced table"):
        cr.read_table(paths["tracks"][0])


def test_decoder_refuses_another_geometry(tmp_path):
    tables, paths = _fixture(tmp_path)
    other = cr.Geometry({k: (getattr(GEO, k) * 1.0000001 if k == "trk_origin" else getattr(GEO, k)) for k in cr.geometry.ARRAYS})
    with pytest.raises(cr.ReducedFormatError, match="content digest"):
        cr.read_table(paths["tracker_hits"][1], geometry=other)
    assert cr.read_table(paths["tracks"][1], geometry=other).num_rows == 6, "a table without predictions needs no lookup"


def test_conversion_is_deterministic(tmp_path):
    tables, paths = _fixture(tmp_path)
    for obj in ("calo_cells", "tracker_hits", "particles"):
        again = tmp_path / f"{obj}.again.parquet"
        conv.convert_file(obj, paths[obj][0], again, GEO, batch_events=4)
        assert hashlib.sha256(again.read_bytes()).hexdigest() == hashlib.sha256(paths[obj][1].read_bytes()).hexdigest()


def test_converter_refuses_what_it_cannot_keep(tmp_path):
    tables, paths = _fixture(tmp_path)
    out = tmp_path / "x.parquet"

    def write(t, version=rs.SOURCE_SCHEMA_VERSION):
        p = tmp_path / "in.parquet"
        pq.write_table(t.replace_schema_metadata({"schema_version": version}), p)
        return p
    t = tables["pfos"]
    with pytest.raises(conv.ConversionError, match="not in the specification"):
        conv.convert_file("pfos", write(t.append_column("new_column", t.column("energy"))), out, GEO)
    with pytest.raises(conv.ConversionError, match="required columns absent"):
        conv.convert_file("pfos", write(t.drop_columns(["charge"])), out, GEO)
    with pytest.raises(conv.ConversionError, match="column order"):
        conv.convert_file("pfos", write(t.select(["event_id", "pdg", "pfo_id"] + t.column_names[3:])), out, GEO)
    with pytest.raises(conv.ConversionError, match="schema_version"):
        conv.convert_file("pfos", write(t, "colliderml-release2-v22.0"), out, GEO)
    nulls = t.set_column(1, t.schema.field(1), pa.array([None] + t.column(1).to_pylist()[1:], type=t.schema.field(1).type))
    with pytest.raises(conv.ConversionError, match="null"):
        conv.convert_file("pfos", write(nulls), out, GEO)
    cells = tables["calo_cells"]
    off, cid = cr.decode.flat1(cells.column("cell_id"))
    cid = cid.copy()
    row = int(np.flatnonzero(np.diff(off) > 1)[0])
    cid[off[row] + 1] = cid[off[row]]
    dup = cells.set_column(cells.schema.get_field_index("cell_id"), cells.schema.field("cell_id"),
                           cr.decode.make_list(off, cid, "uint64"))
    with pytest.raises(conv.ConversionError, match="occurs twice in one event"):
        conv.convert_file("calo_cells", write(dup), out, GEO)
    with pytest.raises(conv.ConversionError, match="geometry lookup is required"):
        conv.convert_file("calo_cells", write(cells), out, None)
    # a carried shard without footer keys is taken as the given source version
    info = conv.convert_file("pfos", write(t).with_name("in.parquet"), out, GEO, source_schema_version=rs.SOURCE_SCHEMA_VERSION)
    assert info["codec"]["source_schema_version"] == rs.SOURCE_SCHEMA_VERSION and info["rows"] == 6


def test_pu200_particles_schema_converts(tmp_path):
    tables = rr.fixture_tables(GEO, particles_contract="particles_pu200")
    paths = rr.write_fixture(tmp_path, PREFIX, {"particles": tables["particles"]}, 0, 5, GEO)
    res = {r.check: r for r in rr.check(tmp_path, tmp_path, PREFIX, (0, 5), ["particles"])}
    assert all(r.passed for r in res.values()), {k: r.details for k, r in res.items()}
    assert "endpoint_x" not in cr.read_table(paths["particles"][1]).column_names


def test_empty_table_round_trip(tmp_path):
    tables = rr.fixture_tables(GEO)
    for obj in ("calo_cells", "calo_clusters", "tracker_hits"):
        src, dst = tmp_path / f"{obj}.parquet", tmp_path / f"{obj}.red.parquet"
        pq.write_table(tables[obj].slice(0, 1), src)        # the fixture's first event is empty
        conv.convert_file(obj, src, dst, GEO)
        back = cr.read_table(dst)
        assert back.num_rows == 1 and back.schema.remove_metadata() == tables[obj].schema.remove_metadata()


# ---------------------------------------------------------------------------------------- verifier
def test_round_trip_selftest_detects_every_injected_fault(tmp_path, capsys):
    assert rr.selftest(tmp=str(tmp_path), verbose=True) == 0
    out = capsys.readouterr().out
    assert "MISS" not in out and out.count("ok  ") >= 14


def test_out_of_bound_values_fail_with_the_declared_bound(tmp_path):
    tables, paths = _fixture(tmp_path)

    def shift(v):
        k = int(np.flatnonzero(np.isfinite(v) & (np.abs(v) > 1))[0])
        v[k] = np.nextafter(v[k], np.float32(np.inf))          # one float32 step: far inside the bound
    rr._rewrite(paths["calo_cells"][1], lambda t: rr._set_flat(t, "energy", shift))
    assert all(r.passed for r in _check(tmp_path).values())

    def shift_more(v):
        k = int(np.flatnonzero(np.isfinite(v) & (np.abs(v) > 1))[0])
        v[k] = v[k] * np.float32(1 + 3e-4)                     # bound: 1.22e-4 relative
    rr._rewrite(paths["calo_cells"][1], lambda t: rr._set_flat(t, "energy", shift_more))
    res = _check(tmp_path)
    assert not res["reduced_roundtrip"].passed and "calo_cells.energy" in res["reduced_roundtrip"].details[0]
    # an exact column does not tolerate one float32 step
    tables, paths = _fixture(tmp_path / "b")
    rr._rewrite(paths["tracks"][1], lambda t: rr._set_flat(t, "qop", shift))
    res = {r.check: r for r in rr.check(tmp_path / "b", tmp_path / "b", PREFIX, (0, 5), list(rr.GROUP))}
    assert not res["reduced_roundtrip"].passed and "tracks.qop" in res["reduced_roundtrip"].details[0]


def test_round_trip_reports_errors_per_lossy_column(tmp_path):
    _fixture(tmp_path)
    res = _check(tmp_path)
    err = res["reduced_roundtrip"].info["errors"]
    assert set(err["calo_cells"]) == {"energy", "time", "contrib_energies"}
    assert 0 < err["calo_cells"]["energy"]["max_rel"] <= 2.0 ** -13
    assert err["tracker_hits"]["local_eta"]["max_abs"] == 0.0, "the angle columns decode exactly on one platform"
    assert set(res["reduced_inventory"].info) >= {"decoder_sha256", "geometry_content_sha256", "geometry_file_sha256"}
    assert res["reduced_inventory"].info["geometry_content_sha256"] == GEO.digest


def test_chunk_verifier_coverage_requires_the_reduced_results():
    import chunk_verify as cv
    ok = lambda name: rr.Result(name, expected=1, examined=1)
    base = [ok(n) for n in ("chunk_view", "inventory", "event_identity", "schema", "links")]
    assert cv.coverage(base, 1, ["pfos"]).passed
    r = cv.coverage(base, 1, ["pfos"], require_reduced=True)
    assert not r.passed and sum("did not run" in d for d in r.details) == 3
    full = base + [ok(n) for n in ("reduced_inventory", "reduced_roundtrip", "reduced_physics")]
    assert cv.coverage(full, 1, ["pfos"], require_reduced=True).passed


# ---------------------------------------------------------------------------------------- packaging, controller
def test_package_chunk_writes_and_lists_the_reduced_shards(tmp_path):
    pytest.importorskip("scipy")
    pkg = pytest.importorskip("package_native_parquet")
    tables = rr.fixture_tables(GEO)
    rd = tmp_path / "v" / "runs" / "0"
    (rd / "pfos").mkdir(parents=True)
    pq.write_table(tables["pfos"], rd / "pfos" / "pfos_000000-000005.parquet")
    man = tmp_path / "v" / "provenance" / "package_parquet" / "chunk0_inputs.json"
    out_base = tmp_path / "v" / "parquet"
    settings = {"schema_version": rs.SCHEMA_VERSION, "geometry_sha256": GEO.digest, "batch_events": 4}
    kw = dict(start_event=0, end_event=5, start_run=0, start_local=0, end_run=0, end_local=5, run_dirs=[rd], run_size=6,
              objects=["pfos"], out_base=out_base, dataset_name_dot=PREFIX, row_group_size=None, compression="snappy",
              sort_rows=True, manifest_path=man, schema_version=rs.SOURCE_SCHEMA_VERSION)
    pkg.package_chunk(**kw, reduced_format=settings)
    m = json.loads(man.read_text())
    std = out_base / "reco" / "pfos" / f"{PREFIX}.reco.pfos.events0000000-0000005.parquet"
    red = out_base / "reduced" / "reco" / "pfos" / f"{PREFIX}.reduced.reco.pfos.events0000000-0000005.parquet"
    assert set(m["outputs"]) == {str(std), str(red)}
    assert m["outputs"][str(red)]["sha256"] == hashlib.sha256(red.read_bytes()).hexdigest()
    assert not [p for p in red.parent.iterdir() if p.name.startswith(".")], "no temporary file left"
    res = {r.check: r for r in rr.check(tmp_path / "v", tmp_path / "v", PREFIX, (0, 5), ["pfos"])}
    assert all(r.passed for r in res.values()), {k: r.details for k, r in res.items()}
    # settings of another format version, or another lookup, stop the chunk before anything is promoted
    for bad, text in (({**settings, "schema_version": rs.SCHEMA_VERSION + "x"}, "this code writes"),
                      ({**settings, "geometry_sha256": "0" * 64}, "geometry lookup digest")):
        other = tmp_path / "w" / "parquet"
        with pytest.raises(Exception, match=text):
            pkg.package_chunk(**{**kw, "out_base": other, "manifest_path": tmp_path / "w" / "m.json"}, reduced_format=bad)
        assert not list(other.rglob("*.events*.parquet"))


def test_reduce_pending_converts_a_carried_shard_and_cleans_up_on_failure(tmp_path):
    tables = rr.fixture_tables(GEO)
    root = tmp_path / "parquet"
    paths = rr.write_fixture(tmp_path, PREFIX, {k: tables[k] for k in ("pfos", "particles")}, 0, 5, GEO, reduced=False)
    tmp_std = paths["pfos"][0].with_name("." + paths["pfos"][0].name + ".tok.tmp")
    os.rename(paths["pfos"][0], tmp_std)
    noted = []
    settings = {"schema_version": rs.SCHEMA_VERSION, "carried": ["particles"], "batch_events": 3}
    got = conv.reduce_pending([(tmp_std, paths["pfos"][0])], root, PREFIX, 0, 5, "tok", settings, rs.SOURCE_SCHEMA_VERSION,
                              note_input=noted.append)
    assert [f.name for _, f in got] == [f"{PREFIX}.reduced.reco.pfos.events0000000-0000005.parquet",
                                        f"{PREFIX}.reduced.truth.particles.events0000000-0000005.parquet"]
    assert all(t.exists() and t.name == f".{f.name}.tok.tmp" and not f.exists() for t, f in got)
    assert noted == [paths["particles"][0]]
    with pytest.raises(conv.ConversionError, match="no shard"):
        conv.reduce_pending([(tmp_std, paths["pfos"][0])], root, PREFIX, 6, 11, "tok2", settings, rs.SOURCE_SCHEMA_VERSION)
    assert not list((root / "reduced").rglob("*tok2*")), "the temporary files of a failed attempt are removed"


def test_controller_requires_the_reduced_results_in_a_chunk_report(tmp_path):
    from test_v23_control import _report, mini  # noqa: F401
    from v23_freeze_harness import vc
    assert "reduced_format" in open(REPO / "scripts/production/v23_control.py").read()
    cr_ = {"chunk_size": 3, "release_events": 9, "objects": ["tracks"], "carried_objects": [], "carried": {},
           "prefix": "full_pileup.ttbar.v23", "verify": {"particles_contract": "particles_pu200"},
           "package_flags": {"reduced_format": {"schema_version": rs.SCHEMA_VERSION}}}
    rec = {"digest": "L" * 64, "verifier": {"dir": str(tmp_path / "verify"),
                                            "digests": {"contracts/particles_pu200.json": "c" * 64, "checks.py": "d" * 64}}}
    shard = "/x/full_pileup.ttbar.v23.reco.tracks.events3-5.parquet"
    red = "/x/reduced/full_pileup.ttbar.v23.reduced.reco.tracks.events3-5.parquet"
    shards = {shard: "h" * 64, red: "r" * 64}
    doc = _report(rec, cr_, 1, shards)
    probs = vc.verification_report_problems(rec, cr_, 1, doc, dict(shards))
    assert any("mandatory check reduced_roundtrip absent" in x for x in probs)
    assert any("did not verify the reduced shards" in x for x in probs)
    doc["meta"]["reduced"] = True
    doc["results"] += [{"check": n, "pass": True, "expected": 1, "examined": 1, "failed": 0, "skipped": 0}
                       for n in ("reduced_inventory", "reduced_roundtrip", "reduced_physics")]
    assert vc.verification_report_problems(rec, cr_, 1, doc, dict(shards)) == []
    # a report that did not read the reduced shard is not bound to the chunk's outputs
    doc2 = _report(rec, cr_, 1, {shard: "h" * 64})
    doc2["meta"]["reduced"] = True
    doc2["results"] += doc["results"][-3:]
    assert any("shards read are not exactly" in x for x in vc.verification_report_problems(rec, cr_, 1, doc2, dict(shards)))
    # without the config key nothing changes
    cr_["package_flags"] = {}
    assert vc.verification_report_problems(rec, cr_, 1, _report(rec, cr_, 1, {shard: "h" * 64}), {shard: "h" * 64}) == []


def test_verify_chunk_runs_the_reduced_results_and_hashes_the_reduced_shards(tmp_path):
    import chunk_verify as cv
    tables = rr.fixture_tables(GEO)
    paths = rr.write_fixture(tmp_path / "v", PREFIX, {"pfos": tables["pfos"]}, 0, 5, GEO)
    (tmp_path / "runs" / "0").mkdir(parents=True)
    args = (tmp_path / "v", PREFIX, 0, 6, 6, 6, {0: tmp_path / "runs" / "0"}, ["pfos"])
    res = {r.check: r for r in cv.verify_chunk(*args, carried=(), require_p11=False, reduced=True, tmpdir=str(tmp_path))}
    for name in ("reduced_inventory", "reduced_roundtrip", "reduced_physics", "coverage"):
        assert res[name].passed, (name, res[name].details)
    red = str(paths["pfos"][1])
    assert cv.SHARDS[red] == hashlib.sha256(paths["pfos"][1].read_bytes()).hexdigest()
    assert cv.SHARDS[str(paths["pfos"][0])] == hashlib.sha256(paths["pfos"][0].read_bytes()).hexdigest()
    # without the flag the reduced shards are not read; with the flag and no reduced shard the chunk fails
    res = {r.check: r for r in cv.verify_chunk(*args, carried=(), require_p11=False, tmpdir=str(tmp_path))}
    assert "reduced_roundtrip" not in res and red not in cv.SHARDS
    paths["pfos"][1].unlink()
    res = {r.check: r for r in cv.verify_chunk(*args, carried=(), require_p11=False, reduced=True, tmpdir=str(tmp_path))}
    assert not res["reduced_inventory"].passed
