"""v23 table fixes (Daniel 2026-12-06, decisions 5a, 5b, 5c): Release 1 detector codes for the tracker volumes,
tracker_simhits.hit_index, the tracker_hits cluster-shape columns, footer metadata, zero-padded shard names
and the readers of those names."""
import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "postprocessing"))
sys.path.insert(0, str(REPO / "scripts" / "production" / "verify"))
pytest.importorskip("scipy")
pkg = pytest.importorskip("package_native_parquet")
from utils import hit_angles as ha  # noqa: E402
from utils import tracker_tables as tt  # noqa: E402
from utils.detector_enums import TRACKER_DETECTOR_CODES  # noqa: E402

import checks  # noqa: E402
import vlib  # noqa: E402

RELEASE1 = {16: 0, 17: 1, 18: 2, 23: 3, 24: 4, 25: 5, 28: 6, 29: 7, 30: 8}
V22 = {16: 6, 17: 7, 18: 8, 23: 255, 24: 255, 25: 255, 28: 255, 29: 255, 30: 255}


# ------------------------------------------------------------------------------------------------ 5a
def _writer_map():
    """_ODD_TRACKER_VOLUME_MAP of the ACTS writer wiring, read from the source (the module imports acts)."""
    tree = ast.parse((REPO / "scripts/simulation/_arrow_writers.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "_ODD_TRACKER_VOLUME_MAP":
            return ast.literal_eval(node.value)
    raise AssertionError("_ODD_TRACKER_VOLUME_MAP not found")


def test_one_release1_code_per_tracker_volume_everywhere():
    assert tt.TRACKER_VOLUME_DETECTOR_CODES == RELEASE1
    assert _writer_map() == RELEASE1                       # native tables of the digitisation stage
    assert vlib.TRACKER_DETECTOR_RELEASE1 == RELEASE1      # the verifier's own copy
    assert vlib.TRACKER_DETECTOR_V22 == V22
    assert sorted(RELEASE1.values()) == sorted(TRACKER_DETECTOR_CODES.values()) == list(range(9))
    # volume order = Release 1 enum order: pixel, short strip, long strip, each neg endcap, barrel, pos endcap
    assert [TRACKER_DETECTOR_CODES[n] for n in (
        "pixel_neg_endcap", "pixel_barrel", "pixel_pos_endcap", "short_neg_endcap", "short_barrel",
        "short_pos_endcap", "long_neg_endcap", "long_barrel", "long_pos_endcap")] == [RELEASE1[v] for v in sorted(RELEASE1)]


def _hits(volumes, detectors):
    return pa.table({"event_id": pa.array(range(len(volumes)), pa.uint32()),
                     "detector": pa.array(detectors, pa.list_(pa.uint8())),
                     "volume_id": pa.array(volumes, pa.list_(pa.uint8()))},
                    schema=pa.schema([pa.field("event_id", pa.uint32()),
                                      pa.field("detector", pa.list_(pa.uint8()), nullable=False),
                                      pa.field("volume_id", pa.list_(pa.uint8()), nullable=False)]))


def test_recode_from_v22_codes_to_release1():
    vols = [[16, 17, 18, 23, 24], [], [25, 28, 29, 30]]
    t = _hits(vols, [[V22[v] for v in ev] for ev in vols])
    out = tt.recode_tracker_detector(t, "tracker_hits")
    assert out.column("detector").to_pylist() == [[0, 1, 2, 3, 4], [], [5, 6, 7, 8]]
    assert out.schema == t.schema and out.column("volume_id").to_pylist() == vols
    assert tt.recode_tracker_detector(out, "tracker_hits").equals(out)       # already Release 1: unchanged


def test_recode_refuses_a_volume_without_code():
    with pytest.raises(RuntimeError, match=r"volume_id \[19\]"):
        tt.recode_tracker_detector(_hits([[16, 19]], [[6, 255]]), "tracker_simhits")


def test_calorimeter_codes_are_not_touched_by_the_tracker_map():
    from utils.detector_enums import CALO_DETECTOR_CODES
    assert sorted(CALO_DETECTOR_CODES.values()) == [9, 10, 11, 12, 13, 14]
    assert not set(RELEASE1.values()) & set(CALO_DETECTOR_CODES.values())


# ------------------------------------------------------------------------------------------------ 5b hit_index
def _simhits(pids, times):
    n = [len(p) for p in pids]
    return pa.table({"event_id": pa.array(range(len(pids)), pa.uint32()),
                     "particle_id": pa.array(pids, pa.list_(pa.uint64())),
                     "true_time": pa.array(times, pa.list_(pa.float32())),
                     "hit_index": pa.array([[65535] * k for k in n], pa.list_(pa.uint16()))},
                    schema=pa.schema([pa.field("event_id", pa.uint32()),
                                      pa.field("particle_id", pa.list_(pa.uint64())),
                                      pa.field("true_time", pa.list_(pa.float32())),
                                      pa.field("hit_index", pa.list_(pa.uint16()), nullable=False)]))


def test_hit_index_orders_each_particle_by_time_within_its_event():
    t = _simhits([[7, 9, 7, 9, 7], [], [7, 7]], [[0.3, 0.1, 0.1, 0.2, 0.2], [], [5.0, 4.0]])
    out = tt.fill_hit_index(t)
    assert out.column("hit_index").to_pylist() == [[2, 0, 0, 1, 1], [], [1, 0]]     # particle 7 restarts in event 2
    assert out.schema == t.schema


def test_hit_index_equal_times_keep_row_order_and_no_particle_stays_unset():
    out = tt.fill_hit_index(_simhits([[3, None, 3, 3]], [[1.0, 0.0, 1.0, 0.5]]))
    assert out.column("hit_index").to_pylist() == [[1, 65535, 2, 0]]


def test_hit_index_matches_bruteforce_random():
    rng = np.random.default_rng(5)
    pids = [rng.integers(0, 6, size=int(rng.integers(0, 40))).tolist() for _ in range(30)]
    times = [rng.integers(0, 8, size=len(p)).astype(float).tolist() for p in pids]
    got = tt.fill_hit_index(_simhits(pids, times)).column("hit_index").to_pylist()
    for p, tm, g in zip(pids, times, got):
        for pid in set(p):
            rows = sorted((i for i in range(len(p)) if p[i] == pid), key=lambda i: (tm[i], i))
            assert [g[i] for i in rows] == list(range(len(rows)))


def test_hit_index_refuses_overflow_and_bad_times():
    with pytest.raises(RuntimeError, match="uint16"):
        tt.fill_hit_index(_simhits([[1] * 65536], [list(range(65536))]))
    with pytest.raises(RuntimeError, match="true_time"):
        tt.fill_hit_index(_simhits([[1, 1]], [[0.0, float("nan")]]))


# ------------------------------------------------------------------------------------------------ 5b angles
SURF_HEADER = ",".join(ha.SURFACE_COLUMNS)


def _surfaces(tmp_path, rows):
    p = tmp_path / ha.SURFACES_NAME
    p.write_text(SURF_HEADER + "\n" + "".join(",".join(repr(x) for x in r) + "\n" for r in rows))
    return p


# a barrel-like module at x = 100 with the ODD barrel axes: u = +y (increasing phi), v = +z, n = u x v = +x (+r);
# thickness 0.2, pitch 0.1 x 0.5
BARREL = [17, 2, 5, 100.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.2, 0.1, 0.5]
# a disk module at (50, 0, 500) with the ODD pixel disk axes: u = -y (decreasing phi), v = +x (+r), n = u x v = +z
ENDCAP = [18, 4, 9, 50.0, 0.0, 500.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.125, 0.05, 0.05]
# the same disk module with the other ODD disk orientation: u = +y, v = +x, n = -z
ENDCAP_FLIPPED = [18, 4, 9, 50.0, 0.0, 500.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.125, 0.05, 0.05]
# a long-strip barrel module: one bin of 108 mm along loc1
LONG_STRIP = [29, 2, 7, 0.0, 700.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.25, 0.1, 108.0]


def _athena_dump(size0, size1, row):
    """Scalar transcription of athena DumpObjects.cxx (380b17f3c5) lines 483-492 and 607-637 for one cluster:
    cell extents from the first and last cell, the (eta, phi, depth) local vector, element->globalPosition()
    with the reco frame (phi, eta, depth) and the athena axis directions."""
    c, u, v, n = (np.array(row[i:i + 3]) for i in (3, 6, 9, 12))
    thickness, phi_pitch, eta_pitch = row[15], row[16], row[17]
    r = np.array([c[0], c[1], 0.0]) / np.hypot(c[0], c[1])
    barrel = abs(v[2]) >= 0.5
    phi_ax = u if u @ np.array([-r[1], r[0], 0.0]) >= 0 else -u
    eta_ax = v if v @ (np.array([0.0, 0.0, 1.0]) if barrel else r) >= 0 else -v
    normal = n if n @ (r if barrel else np.array([0.0, 0.0, -1.0])) >= 0 else -n
    start = np.array([0.0 - 0.5 * eta_pitch, 0.0 - 0.5 * phi_pitch, -0.5 * thickness])
    end = np.array([(size1 - 1) * eta_pitch + 0.5 * eta_pitch, (size0 - 1) * phi_pitch + 0.5 * phi_pitch,
                    0.5 * thickness])
    loc = end - start
    transform = np.stack([phi_ax, eta_ax, normal], axis=1)
    direction = transform @ end - transform @ start

    def sph(a):
        return np.log(np.tan(0.5 * np.arccos(a[2] / np.linalg.norm(a)))), np.arctan2(a[1], a[0])

    (le, lp), (ge, gp) = sph(loc), sph(direction)
    return {"local_eta": le, "local_phi": lp, "global_eta": ge, "global_phi": gp,
            "phi_angle": np.arctan2(direction @ normal, direction @ phi_ax),
            "eta_angle": np.arctan2(direction @ normal, direction @ eta_ax)}


def _one(s, row, size0, size1):
    a = ha.compute(s, np.array([row[0]], np.uint8), np.array([row[1]], np.uint16), np.array([row[2]], np.uint32),
                   np.array([size0], np.uint16), np.array([size1], np.uint16))
    return {c: float(v[0]) for c, v in a.items()}


def test_surface_table_roundtrip_and_validation(tmp_path):
    s = ha.read_surfaces(_surfaces(tmp_path, [ENDCAP, BARREL]))
    assert len(s["key"]) == 2 and np.all(np.diff(s["key"].astype(np.int64)) > 0)
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir(); (tmp_path / "c").mkdir()
    with pytest.raises(RuntimeError, match="duplicated"):
        ha.read_surfaces(_surfaces(tmp_path / "a", [BARREL, BARREL]))
    skew = list(BARREL); skew[6:9] = [0.0, 0.0, 1.0]            # u parallel to v
    with pytest.raises(RuntimeError, match="orthonormal"):
        ha.read_surfaces(_surfaces(tmp_path / "b", [skew]))
    with pytest.raises(RuntimeError, match="missing"):
        ha.read_surfaces(tmp_path / "c" / ha.SURFACES_NAME)
    (tmp_path / "c" / ha.SURFACES_NAME).write_text("volume_id,layer_id\n17,2\n")
    with pytest.raises(RuntimeError, match="header"):
        ha.read_surfaces(tmp_path / "c" / ha.SURFACES_NAME)


def test_angles_of_a_barrel_module_follow_the_atlas_dump(tmp_path):
    s = ha.read_surfaces(_surfaces(tmp_path, [BARREL, ENDCAP]))
    a = _one(s, BARREL, 2, 4)
    # E = 4 * 0.5 = 2.0 (eta, along z), P = 2 * 0.1 = 0.2 (phi), T = 0.2
    assert a["local_eta"] == pytest.approx(-np.arcsinh(0.2 / np.hypot(2.0, 0.2)), rel=1e-6)
    assert a["local_phi"] == pytest.approx(np.arctan2(0.2, 2.0), rel=1e-6)
    # G = E * phi_axis + P * eta_axis + T * normal = 2.0 * y + 0.2 * z + 0.2 * x: the eta extent along the phi axis
    assert a["global_phi"] == pytest.approx(np.arctan2(2.0, 0.2), rel=1e-6)
    assert a["global_eta"] == pytest.approx(-np.arcsinh(0.2 / np.hypot(0.2, 2.0)), rel=1e-6)
    assert a["phi_angle"] == pytest.approx(np.arctan2(0.2, 2.0), rel=1e-6)
    assert a["eta_angle"] == pytest.approx(np.pi / 4, rel=1e-6)


def test_angles_of_a_disk_module_use_the_atlas_axis_directions(tmp_path):
    s = ha.read_surfaces(_surfaces(tmp_path, [ENDCAP]))
    a = _one(s, ENDCAP, 1, 3)
    # E = 0.15 (along r), P = 0.05, T = 0.125; ATLAS axes: phi = +y, eta = +r = +x, normal = -z
    assert a["local_eta"] == pytest.approx(-np.arcsinh(0.125 / np.hypot(0.15, 0.05)), rel=1e-6)
    assert a["local_phi"] == pytest.approx(np.arctan2(0.05, 0.15), rel=1e-6)
    # G = (0.05, 0.15, -0.125)
    assert a["global_phi"] == pytest.approx(np.arctan2(0.15, 0.05), rel=1e-6)
    assert a["global_eta"] == pytest.approx(np.arcsinh(0.125 / np.hypot(0.05, 0.15)), rel=1e-6)
    assert a["phi_angle"] == pytest.approx(np.arctan2(0.125, 0.15), rel=1e-6)
    assert a["eta_angle"] == pytest.approx(np.arctan2(0.125, 0.05), rel=1e-6)
    # the ODD orientation of the module does not change any column
    (tmp_path / "f").mkdir()
    b = _one(ha.read_surfaces(_surfaces(tmp_path / "f", [ENDCAP_FLIPPED])), ENDCAP_FLIPPED, 1, 3)
    assert b == pytest.approx(a, rel=1e-6)


def test_single_cell_and_long_strip_clusters(tmp_path):
    s = ha.read_surfaces(_surfaces(tmp_path, [BARREL, LONG_STRIP]))
    a = _one(s, BARREL, 1, 1)               # one cell: the extent of one cell, E = 0.5, P = 0.1
    assert a["phi_angle"] == pytest.approx(np.arctan2(0.2, 0.5), rel=1e-6)
    assert a["eta_angle"] == pytest.approx(np.arctan2(0.2, 0.1), rel=1e-6)
    b = _one(s, LONG_STRIP, 3, 1)           # E = the strip length, P = 0.3
    assert b["phi_angle"] == pytest.approx(np.arctan2(0.25, 108.0), rel=1e-6)
    assert b["eta_angle"] == pytest.approx(np.arctan2(0.25, 0.3), rel=1e-6)
    assert b["local_phi"] == pytest.approx(np.arctan2(0.3, 108.0), rel=1e-6)
    with pytest.raises(RuntimeError, match="cluster size 0"):
        _one(s, BARREL, 0, 1)


def test_angles_equal_the_athena_transcription(tmp_path):
    rows = [BARREL, ENDCAP, LONG_STRIP]
    s = ha.read_surfaces(_surfaces(tmp_path, rows))
    rng = np.random.default_rng(3)
    for _ in range(40):
        row = rows[rng.integers(0, 3)]
        size0, size1 = (int(x) for x in rng.integers(1, 12, 2))
        if row is LONG_STRIP:
            size1 = 1
        got, want = _one(s, row, size0, size1), _athena_dump(size0, size1, row)
        for c in ha.ANGLE_COLUMNS:
            assert got[c] == pytest.approx(want[c], rel=1e-5, abs=1e-6), (c, row[0], size0, size1)
    a = ha.compute(s, *(np.array(x) for x in ([17, 18, 29], [2, 4, 2], [5, 9, 7], [3, 2, 4], [2, 5, 1])))
    assert all(v.dtype == np.float32 for v in a.values())
    assert (a["local_eta"] < 0).all() and ((a["local_phi"] >= 0) & (a["local_phi"] <= np.pi / 2)).all()
    assert all(((a[c] > 0) & (a[c] <= np.pi / 2)).all() for c in ("eta_angle", "phi_angle"))


def test_angles_blocked_computation_equals_one_block(tmp_path):
    s = ha.read_surfaces(_surfaces(tmp_path, [BARREL, ENDCAP]))
    rng = np.random.default_rng(1)
    n = 57
    pick = rng.integers(0, 2, n)
    args = (np.where(pick, 18, 17).astype(np.uint8), np.where(pick, 4, 2).astype(np.uint16),
            np.where(pick, 9, 5).astype(np.uint32), rng.integers(1, 9, n).astype(np.uint16),
            rng.integers(1, 9, n).astype(np.uint16))
    a, b = ha.compute(s, *args, block=10), ha.compute(s, *args)
    assert all(np.array_equal(a[c], b[c]) for c in ha.ANGLE_COLUMNS)


def _angle_hits(vol, lay, surf, zero=True):
    n = [len(v) for v in vol]
    f32 = pa.list_(pa.float32())
    cols = {"event_id": pa.array(range(len(vol)), pa.uint32()),
            "volume_id": pa.array(vol, pa.list_(pa.uint8())), "layer_id": pa.array(lay, pa.list_(pa.uint16())),
            "surface_id": pa.array(surf, pa.list_(pa.uint32())),
            "size_loc0": pa.array([[1] * k for k in n], pa.list_(pa.uint16())),
            "size_loc1": pa.array([[2] * k for k in n], pa.list_(pa.uint16())),
            "x": pa.array([[100.0] * k for k in n], f32), "y": pa.array([[1.0] * k for k in n], f32),
            "z": pa.array([[30.0] * k for k in n], f32)}
    for c in ha.ANGLE_COLUMNS:
        cols[c] = pa.array([[0.0] * k for k in n], f32)
    return pa.table(cols, schema=pa.schema([pa.field(k, v.type, nullable=(k == "event_id")) for k, v in cols.items()]))


def test_fill_hit_angles_keeps_the_schema_and_fills_every_hit(tmp_path):
    s = ha.read_surfaces(_surfaces(tmp_path, [BARREL, ENDCAP]))
    t = _angle_hits([[17, 18], [], [17]], [[2, 4], [], [2]], [[5, 9], [], [5]])
    out = ha.fill_hit_angles(t, s)
    assert out.schema == t.schema
    for c in ha.ANGLE_COLUMNS:
        v = out.column(c).to_pylist()
        assert [len(x) for x in v] == [2, 0, 1] and all(np.isfinite(y) and y != 0 for x in v for y in x)
    for c in ("volume_id", "x", "size_loc0"):
        assert out.column(c).equals(t.column(c))


def test_fill_hit_angles_refuses_an_unknown_surface(tmp_path):
    s = ha.read_surfaces(_surfaces(tmp_path, [BARREL]))
    with pytest.raises(RuntimeError, match="missing in the surface table"):
        ha.fill_hit_angles(_angle_hits([[17, 17]], [[2, 2]], [[5, 6]]), s)


def test_surface_writer_reads_pitch_and_thickness_from_the_digitisation_config():
    import importlib.util          # scripts/simulation/utils: another package named utils
    spec = importlib.util.spec_from_file_location("tracker_surfaces_t", REPO / "scripts/simulation/utils/tracker_surfaces.py")
    ts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ts)
    assert ts.COLUMNS == ha.SURFACE_COLUMNS and ts.NAME == ha.SURFACES_NAME
    seg = ts.segmentation_by_volume(json.loads((REPO / "scripts/simulation/odd-full-geo-digi-config.json").read_text()))
    assert sorted(seg) == sorted(RELEASE1)
    assert seg[17] == pytest.approx((0.125, 0.05, 0.05)) and seg[24] == pytest.approx((0.2, 0.08, 0.5))
    assert seg[29] == pytest.approx((0.25, 0.1, 108.0))
    entry = {"volume": 16, "value": {"geometric": {"thickness": 0.1, "segmentation": {"binningdata": [
        {"bins": 10, "min": -1.0, "max": 1.0, "value": "binX", "type": "equidistant"},
        {"bins": 4, "min": -2.0, "max": 2.0, "value": "binY", "type": "equidistant"}]}}}}
    assert ts.segmentation_by_volume({"entries": [entry]}) == {16: (0.1, 0.2, 1.0)}
    with pytest.raises(ValueError, match="volume-level"):
        ts.segmentation_by_volume({"entries": [{**entry, "layer": 2}]})
    with pytest.raises(ValueError, match="geometric"):
        ts.segmentation_by_volume({"entries": [{"volume": 16, "value": {"smearing": []}}]})


# ------------------------------------------------------------------------------------------------ 5c
def test_footer_metadata_keeps_existing_keys_and_refuses_a_conflict():
    s = pa.schema([pa.field("event_id", pa.uint32()), pa.field("contrib_energies", pa.float32())],
                  metadata={"ARROW:something": "kept"})
    out = tt.table_metadata(s, "reco", "calo_cells", tt.SCHEMA_VERSION, tt.COLUMN_NOTES["calo_cells"])
    m = {k.decode(): v.decode() for k, v in out.metadata.items()}
    assert m["ARROW:something"] == "kept" and m["schema_version"] == "colliderml-release2-v23.1"
    assert m["table"] == "reco/calo_cells"
    notes = json.loads(m["column_notes"])
    assert list(notes) == ["contrib_energies"] and "GeV" in notes["contrib_energies"]     # only columns present
    assert out.remove_metadata() == s.remove_metadata()
    with pytest.raises(RuntimeError, match="schema_version"):
        tt.table_metadata(out, "reco", "calo_cells", "colliderml-release2-v24.0")
    assert tt.table_metadata(out, "reco", "calo_cells", tt.SCHEMA_VERSION, tt.COLUMN_NOTES["calo_cells"]) == out


def test_schema_version_is_one_string_in_writer_generator_and_contracts():
    import contracts
    cfg = yaml.safe_load(open(REPO / "configs_production/hard_scatter/ttbar/v23/package_parquet_config.yaml"))
    assert tt.SCHEMA_VERSION == contracts.SCHEMA_VERSION == cfg["schema_version"] == "colliderml-release2-v23.1"
    for f in (REPO / "scripts/production/verify/contracts").glob("*.json"):
        if f.name != "MANIFEST.json":
            assert json.loads(f.read_text())["schema_version"] == tt.SCHEMA_VERSION, f.name


def test_contrib_energies_unit_is_stated_as_gev():
    c = json.loads((REPO / "scripts/production/verify/contracts/calo_cells.json").read_text())
    fld = {f["name"]: f for f in c["fields"]}["contrib_energies"]
    assert fld["unit"] == "GeV" and "GeV" in fld["note"]
    assert tt.COLUMN_NOTES["calo_cells"]["contrib_energies"].startswith("GeV")


def test_shard_names_padded_and_read_by_every_parser():
    assert tt.shard_name("hard_scatter.ttbar.v23", "reco", "tracks", 0, 999) == \
        "hard_scatter.ttbar.v23.reco.tracks.events0000000-0000999.parquet"
    assert tt.shard_name("p", "reco", "tracks", 99900, 99999) == "p.reco.tracks.events0099900-0099999.parquet"
    assert tt.shard_name("p", "reco", "tracks", 1279000, 1279999) == "p.reco.tracks.events1279000-1279999.parquet"
    assert tt.shard_name("p", "reco", "tracks", 0, 999, 0) == "p.reco.tracks.events0-999.parquet"       # v22 and earlier
    assert vlib.shard_name("p", "tracks", 0, 999) == tt.shard_name("p", "reco", "tracks", 0, 999)
    sys.path.insert(0, str(REPO / "scripts" / "production"))
    import v23_control as vc
    from utils.hf_utils import parse_event_range_from_filename
    for name, want in ((tt.shard_name("p.q.v23", "reco", "tracks", 3000, 3999), (3000, 3999)),
                       (tt.shard_name("p.q.v23", "reco", "tracks", 1279000, 1279999), (1279000, 1279999)),
                       ("p.q.v1.truth.particles.events3000-3999.parquet", (3000, 3999))):
        m = vlib.FNAME.match(name)
        assert (int(m["a"]), int(m["b"])) == want and vlib.window_of(Path(name)) == want
        assert vc._window_of(name) == want                                  # controller
        assert tuple(parse_event_range_from_filename(name)) == want         # upload helper
        m2 = re.search(r"\.events(\d+)-(\d+)\.parquet$", name)              # packager's own readers
        assert (int(m2.group(1)), int(m2.group(2))) == want


def _run_dir(tmp_path, n_events=4):
    """One native run with tracker_hits and tracker_simhits as v22 wrote them (codes 6 and 255, hit_index unset,
    angle columns 0) and its surface table."""
    run = tmp_path / "runs" / "0"
    vol = [[17, 24, 17]] * n_events
    hits = _angle_hits(vol, [[2, 2, 2]] * n_events, [[5, 5, 5]] * n_events)
    hits = hits.append_column(pa.field("detector", pa.list_(pa.uint8()), nullable=False),
                              pa.array([[V22[v] for v in ev] for ev in vol], pa.list_(pa.uint8())))
    sim = _simhits([[4, 4, 4]] * n_events, [[0.3, 0.1, 0.2]] * n_events)
    sim = sim.append_column(pa.field("detector", pa.list_(pa.uint8()), nullable=False),
                            pa.array([[V22[v] for v in ev] for ev in vol], pa.list_(pa.uint8())))
    sim = sim.append_column(pa.field("volume_id", pa.list_(pa.uint8()), nullable=False), pa.array(vol, pa.list_(pa.uint8())))
    for name, t in (("tracker_hits", hits), ("tracker_simhits", sim)):
        (run / name).mkdir(parents=True)
        # native order is not ascending
        pq.write_table(t.take(pa.array(list(range(n_events))[::-1])), run / name / f"{name}_000000-{n_events:06d}.parquet")
    strip = list(BARREL); strip[0] = 24
    _surfaces(run, [BARREL, strip])
    return [run]


def _package(tmp_path, run_dirs, **kw):
    out = tmp_path / "parquet"
    pkg.package_chunk(start_event=0, end_event=3, start_run=0, start_local=0, end_run=0, end_local=3,
                      run_dirs=run_dirs, run_size=4, objects=["tracker_hits", "tracker_simhits"], out_base=out,
                      dataset_name_dot="c.d.v23", row_group_size=None, compression="snappy", sort_rows=True, **kw)
    return out


def test_package_chunk_applies_the_v23_table_fixes(tmp_path, monkeypatch):
    monkeypatch.setattr(pkg, "TIME_COLUMNS", {})
    out = _package(tmp_path, _run_dir(tmp_path), schema_version=tt.SCHEMA_VERSION,
                   tracker_detector_codes=True, fill_hit_index=True, hit_angles=True)
    fh = out / "reco" / "tracker_hits" / "c.d.v23.reco.tracker_hits.events0000000-0000003.parquet"
    fs = out / "truth" / "tracker_simhits" / "c.d.v23.truth.tracker_simhits.events0000000-0000003.parquet"
    assert sorted(p.name for p in out.rglob("*.parquet")) == sorted([fh.name, fs.name])
    h, s = pq.read_table(fh), pq.read_table(fs)
    assert h.column("event_id").to_pylist() == [0, 1, 2, 3]
    assert h.column("detector").to_pylist() == [[1, 4, 1]] * 4 == s.column("detector").to_pylist()
    assert s.column("hit_index").to_pylist() == [[2, 0, 1]] * 4
    for c in ha.ANGLE_COLUMNS:
        assert all(v != 0 and np.isfinite(v) for ev in h.column(c).to_pylist() for v in ev)
    for t, table in ((h, "reco/tracker_hits"), (s, "truth/tracker_simhits")):
        m = {k.decode(): v.decode() for k, v in t.schema.metadata.items()}
        assert m["schema_version"] == tt.SCHEMA_VERSION and m["table"] == table
        assert "Release 1" in json.loads(m["column_notes"])["detector"]
    assert "phi_angle" in json.loads(h.schema.metadata[b"column_notes"])
    assert "hit_index" in json.loads(s.schema.metadata[b"column_notes"])
    # the verifier's rules hold on the packaged tables
    r = checks.tracker_columns(out.parent)
    assert r.passed and r.examined == 8, r.details


def test_package_chunk_without_the_keys_writes_as_before(tmp_path, monkeypatch):
    monkeypatch.setattr(pkg, "TIME_COLUMNS", {})
    out = _package(tmp_path, _run_dir(tmp_path), event_digits=0)
    fh = out / "reco" / "tracker_hits" / "c.d.v23.reco.tracker_hits.events0-3.parquet"
    h = pq.read_table(fh)
    assert h.schema.metadata is None and h.column("detector").to_pylist() == [[7, 255, 7]] * 4
    assert all(v == 0 for ev in h.column("phi_angle").to_pylist() for v in ev)
    r = checks.tracker_columns(out.parent)
    assert not r.passed and r.failed == 8


def test_package_chunk_hit_angles_needs_the_surface_table(tmp_path, monkeypatch):
    monkeypatch.setattr(pkg, "TIME_COLUMNS", {})
    runs = _run_dir(tmp_path)
    (runs[0] / ha.SURFACES_NAME).unlink()
    with pytest.raises(RuntimeError, match="tracker_surfaces.csv"):
        _package(tmp_path, runs, hit_angles=True)
    assert not list((tmp_path / "parquet").rglob("*.parquet"))       # nothing promoted


def test_v23_configs_enable_the_table_fixes():
    for camp in ("hard_scatter", "full_pileup"):
        c = yaml.safe_load(open(REPO / f"configs_production/{camp}/ttbar/v23/package_parquet_config.yaml"))
        assert c["tracker_detector_codes"] is True and c["fill_hit_index"] is True and c["hit_angles"] is True
        assert c["event_digits"] == tt.DEFAULT_EVENT_DIGITS == vlib.EVENT_DIGITS == 7      # one width everywhere
        assert c["schema_version"] == tt.SCHEMA_VERSION
        d = yaml.safe_load(open(REPO / f"configs_production/{camp}/ttbar/v23/digitization_config.yaml"))
        assert d["output_tracker_surfaces"] is True and "tracker_surfaces.csv" in d["provenance"]["outputs"]


# ------------------------------------------------------------------------------------------------ verifier
def _packaged(tmp_path, name, table, obj="tracks"):
    d = tmp_path / "parquet" / vlib.GROUP[obj] / obj
    d.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, d / name)
    return tmp_path


def test_inventory_requires_the_padded_name_for_produced_objects_only(tmp_path):
    t = pa.table({"event_id": pa.array([0, 1, 2], pa.uint32())})
    good = _packaged(tmp_path / "good", "p.reco.tracks.events0000000-0000002.parquet", t)
    r = checks.inventory(good, ["tracks"], 0, 2, 3, "p")
    assert r.passed and r.examined == 1
    old = _packaged(tmp_path / "old", "p.reco.tracks.events0-2.parquet", t)
    r = checks.inventory(old, ["tracks"], 0, 2, 3, "p")
    assert not r.passed and any("not zero-padded to 7 digits" in d for d in r.details)
    # a carried shard read under its parent's own prefix keeps the parent's name
    carried = _packaged(tmp_path / "carried", "q.truth.particles.events0-2.parquet", t, obj="particles")
    r = checks.inventory(carried, ["particles"], 0, 2, 3, "p", {"particles": {"prefix": "q", "windows": [(0, 2)]}})
    assert r.passed and r.examined == 1
    # a carried shard linked under the release prefix follows the release rule (PU0 truth/particles)
    for name, ok in (("p.truth.particles.events0000000-0000002.parquet", True), ("p.truth.particles.events0-2.parquet", False)):
        c = _packaged(tmp_path / f"carried_{ok}", name, t, obj="particles")
        r = checks.inventory(c, ["particles"], 0, 2, 3, "p", {"particles": {"prefix": "p", "windows": [(0, 2)]}})
        assert r.passed == ok, r.details


def test_names_above_999999_sort_by_event_range_and_are_parsed():
    """PU0: 1,000 runs of 1,280 events, event ids up to 1,279,999."""
    sys.path.insert(0, str(REPO / "scripts" / "production"))
    import v23_control as vc
    starts = list(range(0, 1_280_000, 1000))
    names = [tt.shard_name("hard_scatter.ttbar.v23", "reco", "tracks", a, a + 999) for a in starts]
    assert len({len(n) for n in names}) == 1                      # one width over the whole release
    assert sorted(names) == names                                 # name order = event order, across 999,999
    assert names[999].endswith("events0999000-0999999.parquet") and names[1000].endswith("events1000000-1000999.parquet")
    six = [tt.shard_name("p", "reco", "tracks", a, a + 999, 6) for a in (999000, 1000000)]
    assert sorted(six) != six                                     # what 6 digits would have done
    link_range = re.compile(r"\.events(\d+)-(\d+)\.parquet$")    # link_version_objects.RANGE and the packager's readers
    for a, n in zip(starts, names):
        want = (a, a + 999)
        assert n == vlib.shard_name("hard_scatter.ttbar.v23", "tracks", *want)
        m = vlib.FNAME.match(n)
        assert (int(m["a"]), int(m["b"])) == want == vlib.window_of(Path(n)) == vc._window_of(n)
        m2 = link_range.search(n)
        assert (int(m2.group(1)), int(m2.group(2))) == want
    assert sorted(names, key=lambda n: vlib._window_key(Path(n))) == names


def test_schema_footer_exception_is_the_named_carried_table_only(tmp_path):
    import contracts
    cdir = tmp_path / "contracts"
    contracts.write(cdir)
    assert list(vlib.FOOTER_EXEMPT_CARRIED) == ["particles"]
    doc = json.loads((cdir / "particles_pu0.json").read_text())
    assert "v21" in doc["carried"] and "FOOTER_EXEMPT_CARRIED" in doc["carried"]

    def table(name):
        fields = json.loads((cdir / f"{name}.json").read_text())["fields"]
        import selftest
        sch = pa.schema([pa.field(f["name"], selftest.ptype(f["type"]), nullable=f["nullable"]) for f in fields])
        return pa.table({f.name: pa.array([0] if f.name == "event_id" else [[]], type=f.type) for f in sch}, schema=sch)

    part = _packaged(tmp_path / "a", "p.truth.particles.events0000000-0000000.parquet", table("particles_pu0"), obj="particles")
    names = {"particles": "particles_pu0"}
    r = checks.schema(part, ["particles"], cdir, names, carried=("particles",))
    assert r.passed and r.examined == 1 and list(r.thresholds["footer_exempt"]) == ["particles"]
    assert not checks.schema(part, ["particles"], cdir, names).passed            # produced: footer required
    pf = _packaged(tmp_path / "b", "p.reco.pfos.events0000000-0000000.parquet", table("pfos"), obj="pfos")
    r = checks.schema(pf, ["pfos"], cdir, carried=("pfos",))                      # carried, but not the named table
    assert not r.passed and r.thresholds["footer_exempt"] == {} and "footer metadata" in r.details[0]


def test_identity_against_v22_expects_the_detector_column_by_name(tmp_path):
    vol = [[16, 17, 24], [29]]

    def native(root, codes, loc0=1.0):
        for obj in ("tracker_hits", "tracker_simhits"):
            (root / obj).mkdir(parents=True)
            t = _hits(vol, [[codes[v] for v in ev] for ev in vol])
            t = t.append_column("loc0", pa.array([[loc0] * len(ev) for ev in vol], pa.list_(pa.float32())))
            pq.write_table(t, root / obj / f"{obj}_000000-000002.parquet")
        return root

    ref, cand = native(tmp_path / "v22", V22), native(tmp_path / "v23", RELEASE1)
    objs = ["tracker_hits", "tracker_simhits"]
    assert checks.V23_RECODED_VS_V22 == {"tracker_hits": ("detector",), "tracker_simhits": ("detector",)}
    r = checks.identity(ref, cand, objs, recoded=checks.V23_RECODED_VS_V22)
    assert r.passed and r.examined == 4 and r.thresholds["recoded"] == {o: ["detector"] for o in objs}
    assert not checks.identity(ref, cand, objs).passed                                   # not named: differs
    assert not checks.identity(ref, cand, objs, recoded={"tracker_hits": ("detector",)}).passed
    assert not checks.identity(ref, ref, objs, recoded=checks.V23_RECODED_VS_V22).passed  # candidate still v22 codes
    other = native(tmp_path / "other", RELEASE1, loc0=2.0)                                # another column differs
    r = checks.identity(ref, other, objs, recoded=checks.V23_RECODED_VS_V22)
    assert not r.passed and all("column loc0 differs" in d for d in r.details)
    with pytest.raises(ValueError, match="no recode rule"):                               # no blanket ignore
        checks.identity(ref, other, objs, recoded={"tracker_hits": ("loc0",)})


# ------------------------------------------------------------------------------------------------ finalize
def test_finalize_expects_the_padded_names_when_the_config_says_so(tmp_path):
    tool = REPO / "scripts" / "production" / "finalize_version.py"
    sha = "a" * 40
    cfg = tmp_path / "package_parquet_config.yaml"

    def build(digits_in_names):
        v = tmp_path / f"n{digits_in_names}" / "c" / "d" / "v23"
        pdir = v / "provenance" / "package_parquet"
        pdir.mkdir(parents=True)
        for i, (s, e) in enumerate([(0, 99), (100, 149)]):
            f = v / "parquet" / "reco" / "tracks" / tt.shard_name("c.d.v23", "reco", "tracks", s, e, digits_in_names)
            f.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({"event_id": pa.array(list(range(s, e + 1)), type=pa.uint32())}), f)
            man = {"status": "ok", "start_event": s, "end_event": e, "objects": ["tracks"],
                   "outputs": {str(f): {"size": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}}}
            (pdir / f"chunk{i}_attempt1.json").write_text(json.dumps(
                {"status": "complete", "return_code": 0, "git": {"sha": sha}, "container_record": man}))
        return v

    def run(v, digits):
        c = {"campaign": "c", "dataset": "d", "version": "v23", "release_events": 150, "chunk_size": 100,
             "objects": ["tracks"], "common": {"output_base_dir": str(v.parents[2])}}
        if digits is not None:
            c["event_digits"] = digits
        cfg.write_text(yaml.safe_dump(c))
        return subprocess.run([sys.executable, str(tool), str(cfg), "--approved-sha", sha], capture_output=True, text=True)

    padded = build(7)
    r = run(padded, None)                      # no key: the packager's default width, 7
    assert r.returncode == 0 and (padded / ".git_commit_success").exists(), r.stdout + r.stderr
    unpadded = build(0)
    r = run(unpadded, 7)                       # v22-style names under a v23 config: refused
    assert r.returncode != 0 and not (unpadded / ".git_commit_success").exists()
