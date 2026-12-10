"""v23 packaging: n_shared_hits from hit_ids, outer rows sorted by event_id, and the chunk
writer applying both (sorted output, shared hits after the covariance-join column)."""

import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "postprocessing"))
pytest.importorskip("scipy")
pkg = pytest.importorskip("package_native_parquet")


def _tracks(events, hit_ids, outliers=None, with_zero_col=True):
    """events: list of event ids; hit_ids/outliers: per event, per track lists."""
    if outliers is None:
        outliers = [[[False] * len(t) for t in ev] for ev in hit_ids]
    cols = {
        "event_id": pa.array(events, type=pa.uint32()),
        "hit_ids": pa.array(hit_ids, type=pa.list_(pa.list_(pa.uint32()))),
        "hit_outlier": pa.array(outliers, type=pa.list_(pa.list_(pa.bool_()))),
        "track_id": pa.array([list(range(len(ev))) for ev in hit_ids], type=pa.list_(pa.uint16())),
    }
    if with_zero_col:
        cols["n_shared_hits"] = pa.array([[0] * len(ev) for ev in hit_ids], type=pa.list_(pa.int32()))
    return pa.table(cols)


def _shared(table):
    return table.column("n_shared_hits").to_pylist()


def test_shared_hits_basic():
    t = _tracks([0], [[[1, 2, 3, 4], [3, 4, 5], [9]]])
    assert _shared(pkg.compute_shared_hits(t)) == [[2, 2, 0]]


def test_shared_hits_per_event_not_across_events():
    # same hit id in two events is not shared
    t = _tracks([0, 1], [[[1, 2]], [[1, 2]]])
    assert _shared(pkg.compute_shared_hits(t)) == [[0], [0]]


def test_shared_hits_outliers_do_not_count():
    # hit 3 is an outlier on track 1: not shared for either track
    t = _tracks([0], [[[1, 3], [3, 4]]], outliers=[[[False, False], [True, False]]])
    assert _shared(pkg.compute_shared_hits(t)) == [[0, 0]]


def test_shared_hits_repeat_within_track_counts_once():
    t = _tracks([0], [[[7, 7, 8], [8]]])
    assert _shared(pkg.compute_shared_hits(t)) == [[1, 1]]


def test_shared_hits_three_tracks_and_empty_event():
    t = _tracks([0, 1], [[[1], [1], [1, 2]], []])
    out = pkg.compute_shared_hits(t)
    assert _shared(out) == [[1, 1, 1], []]
    assert out.schema.field("n_shared_hits").type == pa.list_(pa.int32())
    assert out.column_names == t.column_names, "replaced in place, schema order kept"


def test_shared_hits_appended_when_absent():
    t = _tracks([0], [[[1, 2], [2]]], with_zero_col=False)
    out = pkg.compute_shared_hits(t)
    assert out.column_names[-1] == "n_shared_hits"
    assert _shared(out) == [[1, 1]]


def test_shared_hits_matches_bruteforce_random():
    rng = np.random.default_rng(1)
    hit_ids, outl = [], []
    for _ in range(20):
        ev_h, ev_o = [], []
        for _ in range(rng.integers(0, 12)):
            n = int(rng.integers(1, 10))
            ev_h.append(rng.integers(0, 40, n).tolist())
            ev_o.append((rng.random(n) < 0.1).tolist())
        hit_ids.append(ev_h)
        outl.append(ev_o)
    out = _shared(pkg.compute_shared_hits(_tracks(list(range(20)), hit_ids, outl)))
    for e in range(20):
        meas = [{h for h, o in zip(hs, os_) if not o} for hs, os_ in zip(hit_ids[e], outl[e])]
        expect = [sum(1 for h in m if any(h in meas[j] for j in range(len(meas)) if j != i))
                  for i, m in enumerate(meas)]
        assert out[e] == expect


def test_sort_by_event_id():
    t = _tracks([5, 2, 9], [[[1]], [[2]], [[3]]])
    s = pkg.sort_by_event_id(t, "tracks")
    assert s.column("event_id").to_pylist() == [2, 5, 9]
    assert s.column("hit_ids").to_pylist() == [[[2]], [[1]], [[3]]], "rows move as a whole"


def test_sort_rejects_duplicate_event_ids():
    t = _tracks([1, 1], [[[1]], [[2]]])
    with pytest.raises(RuntimeError, match="duplicated"):
        pkg.sort_by_event_id(t, "tracks")


def test_package_chunk_sorted_and_shared(tmp_path):
    # two runs of 3 events, native rows out of order; chunk spans both runs
    runs = []
    for r, order in enumerate([[2, 0, 1], [1, 2, 0]]):
        rd = tmp_path / "runs" / str(r)
        (rd / "tracks").mkdir(parents=True)
        t = _tracks(order, [[[10 + e, 20], [20]] for e in order])
        pq.write_table(t, rd / "tracks" / "tracks_000000-000003.parquet")
        runs.append(rd)
    out = tmp_path / "out"
    pkg.package_chunk(start_event=0, end_event=5, start_run=0, start_local=0, end_run=1, end_local=2,
                      run_dirs=runs, run_size=3, objects=["tracks"], out_base=out,
                      dataset_name_dot="c.d.v23", row_group_size=None, compression="snappy",
                      sort_rows=True, shared_hits_from_hit_ids=True)
    f = next((out / "reco" / "tracks").glob("*.parquet"))
    t = pq.read_table(f)
    assert t.column("event_id").to_pylist() == [0, 1, 2, 3, 4, 5]
    assert _shared(t) == [[1, 1]] * 6


def test_v23_package_configs_enable_both():
    import yaml
    for camp in ("hard_scatter", "full_pileup"):
        c = yaml.safe_load(open(REPO / f"configs_production/{camp}/ttbar/v23/package_parquet_config.yaml"))
        assert c["sort_by_event_id"] is True and c["shared_hits_from_hit_ids"] is True
        assert c["track_covariance"] is True
        assert "vertices" in c["objects"] and "generator_particles" in c["objects"]
        assert "staging" in c["output_base_dir"] and "staging" in c["input_base_dir"]
    c = yaml.safe_load(open(REPO / "configs_production/full_pileup/ttbar/v23/package_parquet_config.yaml"))
    assert c["job_config"]["n_runs"] * c["chunk_size"] == 100_000


def _write_ttree(uproot, ak, path, name, data):
    """A TTree in every uproot version: from 5.7, f[name] = data writes an RNTuple."""
    types = {k: (v.type.content if isinstance(v, ak.Array) else v.dtype) for k, v in data.items()}
    with uproot.recreate(path) as f:
        f.mktree(name, types)
        f[name].extend(data)


def _write_vertex_ntuple(path, events):
    """events: list of (event_nr, [per-vertex dicts]) -> minimal RootVertexNTupleWriter-like tree."""
    ak = pytest.importorskip("awkward")
    uproot = pytest.importorskip("uproot")
    f32 = ["recoX", "recoY", "recoZ", "covXX", "covXY", "covXZ", "covYY", "covYZ", "covZZ", "sumPt2",
           "recoVertexTrackWeights", "truthVertexMatchRatio", "recoVertexContamination"]
    i32 = ["nTracksRecoVtx", "vertex_primary", "vertex_secondary", "recoVertexClassification"]
    data = {"event_nr": np.array([e for e, _ in events], dtype=np.uint32),
            "nRecoVtx": np.array([len(v) for _, v in events], dtype=np.int32)}
    for b in f32:
        data[b] = ak.Array([[float(x.get(b, 0.5)) for x in v] for _, v in events])
    for b in i32:
        data[b] = ak.Array([[int(x.get(b, 1)) for x in v] for _, v in events])
    _write_ttree(uproot, ak, path, "vertexing", data)


def test_vertices_from_root(tmp_path):
    p = tmp_path / "performance_vertexing.root"
    _write_vertex_ntuple(p, [(1, [{"recoZ": 5.0, "sumPt2": 100.0, "recoVertexClassification": 1},
                                  {"recoZ": -3.0, "sumPt2": 4.0, "vertex_primary": 7, "recoVertexClassification": 2}]),
                             (0, []),
                             (2, [{"recoZ": 1.0, "recoVertexClassification": 0}])])
    t = pkg.vertices_from_root(p)
    assert t.column("event_id").to_pylist() == [1, 0, 2]
    assert t.column("vertex_id").to_pylist() == [[0, 1], [], [0]]
    assert t.column("z").to_pylist() == [[5.0, -3.0], [], [1.0]]
    assert t.column("truth_vertex_primary").to_pylist() == [[1, 7], [], [1]]
    assert t.column("classification").to_pylist() == [[1, 2], [], [0]]
    assert t.schema.field("classification").type == pa.list_(pa.int8())
    assert "truth_z" not in t.column_names, "ntuple truth positions are not published"
    s = pkg.sort_by_event_id(t, "vertices")
    assert s.column("event_id").to_pylist() == [0, 1, 2]


def test_vertices_length_mismatch_raises(tmp_path):
    ak = pytest.importorskip("awkward")
    uproot = pytest.importorskip("uproot")
    p = tmp_path / "performance_vertexing.root"
    _write_vertex_ntuple(p, [(0, [{"recoZ": 1.0}])])
    # rewrite with nRecoVtx inconsistent with the vectors
    t = uproot.open(p)["vertexing"].arrays(library="ak")
    d = {k: t[k] for k in t.fields}
    d["nRecoVtx"] = np.array([2], dtype=np.int32)
    _write_ttree(uproot, ak, p, "vertexing", d)
    with pytest.raises(RuntimeError, match="nRecoVtx"):
        pkg.vertices_from_root(p)


def test_release_chunk_window():
    assert pkg.release_chunk_window(0, 100, 100_000) == (0, 99)
    assert pkg.release_chunk_window(999, 100, 100_000) == (99_900, 99_999)
    assert pkg.release_chunk_window(10, 1000, 10_240) == (10_000, 10_239)
    for bad in (1000, -1):
        with pytest.raises(SystemExit):
            pkg.release_chunk_window(bad, 100, 100_000)
    # chunk 999 of PU200 ends inside run 1562 at local entry 31
    s, e = pkg.release_chunk_window(999, 100, 100_000)
    assert (e // 64, e % 64) == (1562, 31) and s // 64 == 1560


def test_shared_hits_rejects_misaligned_flags():
    # same total flag count (3) but distributed 1+2 instead of 2+1 across tracks
    t = _tracks([0], [[[1, 2], [2]]], outliers=[[[False], [False, True]]])
    with pytest.raises(RuntimeError, match="nesting"):
        pkg.compute_shared_hits(t)
    with pytest.raises(RuntimeError, match="hit_outlier"):
        pkg.compute_shared_hits(t.drop(["hit_outlier"]))


def test_chunk_manifest_lists_inputs_and_outputs(tmp_path):
    rd = tmp_path / "runs" / "0"
    (rd / "tracks").mkdir(parents=True)
    pq.write_table(_tracks([1, 0], [[[1]], [[2]]]), rd / "tracks" / "tracks_000000-000002.parquet")
    man = tmp_path / "prov" / "chunk0_inputs.json"
    pkg.package_chunk(start_event=0, end_event=1, start_run=0, start_local=0, end_run=0, end_local=1,
                      run_dirs=[rd], run_size=2, objects=["tracks"], out_base=tmp_path / "out",
                      dataset_name_dot="c.d.v23", row_group_size=None, compression="snappy",
                      sort_rows=True, shared_hits_from_hit_ids=True, manifest_path=man)
    import json
    m = json.loads(man.read_text())
    assert m["status"] == "ok" and len(m["inputs"]) == 1 and len(m["outputs"]) == 1
    (inp,) = m["inputs"].values()
    assert inp["sha256"] == pkg._sha256(rd / "tracks" / "tracks_000000-000002.parquet")
