"""v23 table fixes (decisions 5a-5c, D15, D16): Release 1 detector codes, tracker_simhits.hit_index, dropped
columns, the per-version geometry table, footer metadata and zero-padded shard names."""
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
from utils import tracker_geometry as tg  # noqa: E402
from utils import tracker_tables as tt  # noqa: E402
from utils.detector_enums import TRACKER_DETECTOR_CODES  # noqa: E402

import checks  # noqa: E402
import vlib  # noqa: E402

RELEASE1 = {16: 0, 17: 1, 18: 2, 23: 3, 24: 4, 25: 5, 28: 6, 29: 7, 30: 8}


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
    assert sorted(RELEASE1.values()) == sorted(TRACKER_DETECTOR_CODES.values()) == list(range(9))
    # volume order = Release 1 enum order: pixel, short strip, long strip, each neg endcap, barrel, pos endcap
    assert [TRACKER_DETECTOR_CODES[n] for n in (
        "pixel_neg_endcap", "pixel_barrel", "pixel_pos_endcap", "short_neg_endcap", "short_barrel",
        "short_pos_endcap", "long_neg_endcap", "long_barrel", "long_pos_endcap")] == [RELEASE1[v] for v in sorted(RELEASE1)]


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


def test_hit_index_equal_times_keep_row_order_and_no_particle_stays_unset():
    out = tt.fill_hit_index(_simhits([[3, None, 3, 3]], [[1.0, 0.0, 1.0, 0.5]]))
    assert out.column("hit_index").to_pylist() == [[1, 65535, 2, 0]]
    # the writer's no-particle id stays unset; two native times equal once published (float32 ns) keep row order
    t = [941.3485717773438, 941.3485107421875]
    assert tt.fill_hit_index(_simhits([[2**64 - 1, 3, 3]], [[0.0] + t]), 299.792458).column("hit_index").to_pylist() \
        == [[65535, 0, 1]]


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


# ------------------------------------------------------------------------------------------------ D16 geometry
ANGLES = ["local_eta", "local_phi", "global_eta", "global_phi", "eta_angle", "phi_angle"]
SURF_HEADER = ",".join(tg.SOURCE_COLUMNS)


def _surfaces(tmp_path, rows):
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = tmp_path / tg.SOURCE_NAME
    p.write_text(SURF_HEADER + "\n" + "".join(",".join(repr(x) for x in r) + "\n" for r in rows))
    return p


# a barrel-like module at x = 100: u = +y, v = +z, n = u x v = +x; thickness 0.2, pitch 0.1 x 0.5, 600 x 216 cells
BARREL = [17, 2, 5, 100.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.2, 0.1, 0.5, 600, 216]
# an endcap-like module at z = 500: u = +x, v = +y, n = +z
ENDCAP = [18, 4, 9, 50.0, 0.0, 500.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.125, 0.05, 0.05, 660, 1360]


def test_geometry_table_from_the_surface_file(tmp_path):
    t = tg.read_source(_surfaces(tmp_path, [ENDCAP, BARREL]))
    assert t.schema == tg.SCHEMA and t.num_rows == 2
    assert t.column("volume_id").to_pylist() == [17, 18] and t.column("detector").to_pylist() == [1, 2]   # sorted, Release 1 codes
    row = {c: t.column(c)[0].as_py() for c in t.column_names}
    assert (row["layer_id"], row["surface_id"], row["cx"], row["uy"], row["vz"], row["nx"]) == (2, 5, 100.0, 1.0, 1.0, 1.0)
    assert (row["thickness"], row["pitch0"], row["pitch1"], row["n_cells0"], row["n_cells1"]) == (0.2, 0.1, 0.5, 600, 216)


def test_geometry_table_is_one_file_per_version_with_footer(tmp_path):
    src = _surfaces(tmp_path / "run0", [BARREL, ENDCAP])
    v = tmp_path / "c" / "d" / "v23"
    f = tg.write(src, v, "c.d.v23", tt.SCHEMA_VERSION)
    assert f == v / "geometry" / "tracker_surfaces" / "c.d.v23.geometry.tracker_surfaces.parquet"
    assert f == vlib.geometry_file(v, "c.d.v23") and [p.name for p in f.parent.iterdir()] == [f.name]
    t = pq.read_table(f)
    m = {k.decode(): x.decode() for k, x in t.schema.metadata.items()}
    assert m["schema_version"] == tt.SCHEMA_VERSION and m["table"] == "geometry/tracker_surfaces"
    assert "strip length" in json.loads(m["column_notes"])["pitch1"]
    before = f.read_bytes()
    assert tg.write(src, v, "c.d.v23", tt.SCHEMA_VERSION) == f and f.read_bytes() == before     # same geometry: kept
    other = list(BARREL); other[15] = 0.3
    with pytest.raises(RuntimeError, match="differs"):                                           # another geometry: refused
        tg.write(_surfaces(tmp_path / "run1", [other, ENDCAP]), v, "c.d.v23", tt.SCHEMA_VERSION)
    # the verifier's check on the written table
    import contracts
    contracts.write(tmp_path / "contracts")
    r = checks.tracker_surfaces(v, "c.d.v23", tmp_path / "contracts")
    assert r.passed and r.examined == 3, r.details
    assert [(x.name, str(x.type), x.nullable) for x in tg.SCHEMA] == [
        (c["name"], c["type"], c["nullable"]) for c in json.loads((tmp_path / "contracts/tracker_surfaces.json").read_text())["fields"]]


def test_surface_writer_reads_pitch_thickness_and_cells_from_the_digitisation_config():
    import importlib.util          # scripts/simulation/utils: another package named utils
    spec = importlib.util.spec_from_file_location("tracker_surfaces_t", REPO / "scripts/simulation/utils/tracker_surfaces.py")
    ts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ts)
    assert ts.COLUMNS == tg.SOURCE_COLUMNS and ts.NAME == tg.SOURCE_NAME
    seg = ts.segmentation_by_volume(json.loads((REPO / "scripts/simulation/odd-full-geo-digi-config.json").read_text()))
    assert sorted(seg) == sorted(RELEASE1)
    assert seg[17] == pytest.approx((0.125, 0.05, 0.05, 336, 1440)) and seg[24] == pytest.approx((0.2, 0.08, 0.5, 600, 216))
    assert seg[29] == pytest.approx((0.25, 0.1, 108.0, 960, 1))
    entry = {"volume": 16, "value": {"geometric": {"thickness": 0.1, "segmentation": {"binningdata": [
        {"bins": 10, "min": -1.0, "max": 1.0, "value": "binX", "type": "equidistant"},
        {"bins": 4, "min": -2.0, "max": 2.0, "value": "binY", "type": "equidistant"}]}}}}
    assert ts.segmentation_by_volume({"entries": [entry]}) == {16: (0.1, 0.2, 1.0, 10, 4)}
    with pytest.raises(ValueError, match="volume-level"):
        ts.segmentation_by_volume({"entries": [{**entry, "layer": 2}]})


def _angle_hits(vol, lay, surf):
    """tracker_hits as the ACTS writer of the image leaves them: the six angle columns present and 0."""
    n = [len(v) for v in vol]
    f32 = pa.list_(pa.float32())
    cols = {"event_id": pa.array(range(len(vol)), pa.uint32()),
            "volume_id": pa.array(vol, pa.list_(pa.uint8())), "layer_id": pa.array(lay, pa.list_(pa.uint16())),
            "surface_id": pa.array(surf, pa.list_(pa.uint32())),
            "size_loc0": pa.array([[1] * k for k in n], pa.list_(pa.uint16())),
            "size_loc1": pa.array([[2] * k for k in n], pa.list_(pa.uint16())),
            "x": pa.array([[100.0] * k for k in n], f32), "y": pa.array([[1.0] * k for k in n], f32),
            "z": pa.array([[30.0] * k for k in n], f32)}
    for c in ANGLES:
        cols[c] = pa.array([[0.0] * k for k in n], f32)
    return pa.table(cols, schema=pa.schema([pa.field(k, v.type, nullable=(k == "event_id")) for k, v in cols.items()]))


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


def _run_dir(tmp_path, n_events=4):
    """One native run with tracker_hits and tracker_simhits as the v23 writer leaves them (Release 1 codes,
    hit_index unset, angle columns 0) and its surface table."""
    run = tmp_path / "runs" / "0"
    vol = [[17, 24, 17]] * n_events
    hits = _angle_hits(vol, [[2, 2, 2]] * n_events, [[5, 5, 5]] * n_events)
    hits = hits.append_column(pa.field("detector", pa.list_(pa.uint8()), nullable=False),
                              pa.array([[RELEASE1[v] for v in ev] for ev in vol], pa.list_(pa.uint8())))
    sim = _simhits([[4, 4, 4]] * n_events, [[0.3, 0.1, 0.2]] * n_events)
    sim = sim.append_column(pa.field("detector", pa.list_(pa.uint8()), nullable=False),
                            pa.array([[RELEASE1[v] for v in ev] for ev in vol], pa.list_(pa.uint8())))
    sim = sim.append_column(pa.field("volume_id", pa.list_(pa.uint8()), nullable=False), pa.array(vol, pa.list_(pa.uint8())))
    sim = sim.append_column("layer_id", pa.array([[2, 2, 2]] * n_events, pa.list_(pa.uint16())))
    sim = sim.append_column("surface_id", pa.array([[5, 5, 5]] * n_events, pa.list_(pa.uint32())))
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


DROP = {"tracker_hits": ANGLES}


def test_package_chunk_applies_the_v23_table_fixes(tmp_path, monkeypatch):
    monkeypatch.setattr(pkg, "TIME_COLUMNS", {})
    monkeypatch.setattr(pkg, "DROP_COLUMNS", DROP)
    out = _package(tmp_path, _run_dir(tmp_path), schema_version=tt.SCHEMA_VERSION, fill_hit_index=True,
                   tracker_surfaces=True)
    fh = out / "reco" / "tracker_hits" / "c.d.v23.reco.tracker_hits.events0000000-0000003.parquet"
    fs = out / "truth" / "tracker_simhits" / "c.d.v23.truth.tracker_simhits.events0000000-0000003.parquet"
    assert sorted(p.name for p in out.rglob("*.parquet")) == sorted([fh.name, fs.name])
    h, s = pq.read_table(fh), pq.read_table(fs)
    assert h.column("event_id").to_pylist() == [0, 1, 2, 3]
    assert h.column("detector").to_pylist() == [[1, 4, 1]] * 4 == s.column("detector").to_pylist()
    assert s.column("hit_index").to_pylist() == [[2, 0, 1]] * 4
    assert not set(ANGLES) & set(h.column_names) and {"size_loc0", "size_loc1"} <= set(h.column_names)
    for t, table in ((h, "reco/tracker_hits"), (s, "truth/tracker_simhits")):
        m = {k.decode(): v.decode() for k, v in t.schema.metadata.items()}
        assert m["schema_version"] == tt.SCHEMA_VERSION and m["table"] == table
        assert "Release 1" in json.loads(m["column_notes"])["detector"]
    assert "hit_index" in json.loads(s.schema.metadata[b"column_notes"])
    # the version's geometry table: one file next to parquet/, with every surface the hits lie on
    g = out.parent / "geometry" / "tracker_surfaces" / "c.d.v23.geometry.tracker_surfaces.parquet"
    assert g.is_file() and pq.read_table(g).num_rows == 2
    # the verifier's rules hold on the packaged tables
    r = checks.tracker_columns(out.parent)
    assert r.passed and r.examined == 8, r.details
    import contracts
    contracts.write(tmp_path / "contracts")
    r = checks.tracker_surfaces(out.parent, "c.d.v23", tmp_path / "contracts", out.parent)
    assert r.passed and r.examined == 1 + 2 + 2, r.details
    r = checks.schema(out.parent, ["tracker_hits", "tracker_simhits"], tmp_path / "contracts")
    assert r.thresholds["schema_version"]["tracker_hits"] == tt.SCHEMA_VERSION
    assert not [d for d in r.details if "extra" in d or "footer" in d], r.details


def test_package_chunk_geometry_needs_the_surface_file_of_run_0(tmp_path, monkeypatch):
    monkeypatch.setattr(pkg, "TIME_COLUMNS", {})
    monkeypatch.setattr(pkg, "DROP_COLUMNS", DROP)
    runs = _run_dir(tmp_path)
    (runs[0] / tg.SOURCE_NAME).unlink()
    with pytest.raises(OSError, match="tracker_surfaces.csv"):
        _package(tmp_path, runs, schema_version=tt.SCHEMA_VERSION, tracker_surfaces=True)
    assert not list((tmp_path / "parquet").rglob("*.parquet")) and not (tmp_path / "geometry").exists()   # nothing promoted
    # packaging itself no longer needs the file
    out = _package(tmp_path, runs, schema_version=tt.SCHEMA_VERSION)
    assert len(list(out.rglob("*.parquet"))) == 2


def test_v23_configs_enable_the_table_fixes():
    for camp in ("hard_scatter", "full_pileup"):
        c = yaml.safe_load(open(REPO / f"configs_production/{camp}/ttbar/v23/package_parquet_config.yaml"))
        assert c["fill_hit_index"] is True and c["tracker_surfaces"] is True
        assert c["drop_columns"] == {"tracker_hits": ["time", "var_time"] + ANGLES, "pfos": ["goodness_of_pid"]}
        assert c["schema_version"] == tt.SCHEMA_VERSION and tt.EVENT_DIGITS == vlib.EVENT_DIGITS == 7
        d = yaml.safe_load(open(REPO / f"configs_production/{camp}/ttbar/v23/digitization_config.yaml"))
        assert d["output_tracker_surfaces"] is True and "tracker_surfaces.csv" in d["provenance"]["outputs"]


def test_dropped_columns_are_out_of_the_contracts_and_the_pfo_writer():
    from utils.parquet_schemas import PFOS_PARQUET_TYPES
    contract = lambda n: [f["name"] for f in json.loads((REPO / f"scripts/production/verify/contracts/{n}.json").read_text())["fields"]]
    assert not set(ANGLES) & set(contract("tracker_hits"))
    assert {"size_loc0", "size_loc1", "n_channels", "sum_activation"} <= set(contract("tracker_hits"))
    assert "goodness_of_pid" not in contract("pfos") and "goodness_of_pid" not in PFOS_PARQUET_TYPES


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


def test_names_above_999999_sort_by_event_range_and_are_parsed():
    """PU0: 1,000 runs of 1,280 events, event ids up to 1,279,999."""
    sys.path.insert(0, str(REPO / "scripts" / "production"))
    import v23_control as vc
    starts = list(range(0, 1_280_000, 1000))
    names = [tt.shard_name("hard_scatter.ttbar.v23", "reco", "tracks", a, a + 999) for a in starts]
    assert len({len(n) for n in names}) == 1                      # one width over the whole release
    assert sorted(names) == names                                 # name order = event order, across 999,999
    assert names[999].endswith("events0999000-0999999.parquet") and names[1000].endswith("events1000000-1000999.parquet")
    from utils.hf_utils import parse_event_range_from_filename
    link_range = re.compile(r"\.events(\d+)-(\d+)\.parquet$")    # link_version_objects.RANGE and the packager's readers
    for a, n in zip(starts, names):
        want = (a, a + 999)
        assert n == vlib.shard_name("hard_scatter.ttbar.v23", "tracks", *want)
        m = vlib.FNAME.match(n)
        assert (int(m["a"]), int(m["b"])) == want == vlib.window_of(Path(n)) == vc._window_of(n)
        m2 = link_range.search(n)
        assert (int(m2.group(1)), int(m2.group(2))) == want
        assert tuple(parse_event_range_from_filename(n)) == want      # upload helper
    assert sorted(names, key=lambda n: vlib._window_key(Path(n))) == names


# ------------------------------------------------------------------------------------------------ finalize
def test_finalize_expects_the_padded_names(tmp_path):
    tool = REPO / "scripts" / "production" / "finalize_version.py"
    sha = "a" * 40
    cfg = tmp_path / "package_parquet_config.yaml"

    def build(digits_in_names):
        v = tmp_path / f"n{digits_in_names}" / "c" / "d" / "v23"
        pdir = v / "provenance" / "package_parquet"
        pdir.mkdir(parents=True)
        for i, (s, e) in enumerate([(0, 99), (100, 149)]):
            f = v / "parquet" / "reco" / "tracks" / f"c.d.v23.reco.tracks.events{s:0{digits_in_names}d}-{e:0{digits_in_names}d}.parquet"
            f.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({"event_id": pa.array(list(range(s, e + 1)), type=pa.uint32())}), f)
            man = {"status": "ok", "start_event": s, "end_event": e, "objects": ["tracks"],
                   "outputs": {str(f): {"size": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}}}
            (pdir / f"chunk{i}_attempt1.json").write_text(json.dumps(
                {"status": "complete", "return_code": 0, "git": {"sha": sha}, "container_record": man}))
        return v

    def run(v):
        c = {"campaign": "c", "dataset": "d", "version": "v23", "release_events": 150, "chunk_size": 100,
             "objects": ["tracks"], "common": {"output_base_dir": str(v.parents[2])}}
        cfg.write_text(yaml.safe_dump(c))
        return subprocess.run([sys.executable, str(tool), str(cfg), "--approved-sha", sha], capture_output=True, text=True)

    padded = build(7)
    r = run(padded)
    assert r.returncode == 0 and (padded / ".git_commit_success").exists(), r.stdout + r.stderr
    unpadded = build(0)
    r = run(unpadded)                          # v22-style names: refused
    assert r.returncode != 0 and not (unpadded / ".git_commit_success").exists()


def test_chunk_manifest_names_the_geometry_table_outside_inputs_and_outputs(tmp_path, monkeypatch):
    """The controller audits a chunk's inputs and the finalizer its outputs against the chunk's tables: the
    geometry table and its source are recorded under their own key."""
    monkeypatch.setattr(pkg, "TIME_COLUMNS", {})
    monkeypatch.setattr(pkg, "DROP_COLUMNS", DROP)
    runs = _run_dir(tmp_path)
    man = tmp_path / "provenance" / "package_parquet" / "chunk0_inputs.json"
    out = _package(tmp_path, runs, schema_version=tt.SCHEMA_VERSION, tracker_surfaces=True, manifest_path=man)
    m = json.loads(man.read_text())
    g = out.parent / "geometry" / "tracker_surfaces" / "c.d.v23.geometry.tracker_surfaces.parquet"
    assert m["geometry"]["path"] == str(g) and m["geometry"]["sha256"] == hashlib.sha256(g.read_bytes()).hexdigest()
    assert m["geometry"]["source_sha256"] == hashlib.sha256((runs[0] / tg.SOURCE_NAME).read_bytes()).hexdigest()
    assert len(m["outputs"]) == 2 and str(g) not in m["outputs"]
    assert not [k for k in m["inputs"] if k.endswith(tg.SOURCE_NAME)]
