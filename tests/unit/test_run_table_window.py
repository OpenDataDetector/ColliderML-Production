"""The packager reads only the row groups of a run table that hold its chunk's events."""
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "postprocessing"))
import package_native_parquet as pnp  # noqa: E402


@pytest.mark.parametrize("window", [(0, 1024), (0, 1), (127, 129), (952, 1024), (300, 301), (1023, 1024)])
@pytest.mark.parametrize("group", [128, 1024])
@pytest.mark.parametrize("shuffled", [False, True])
def test_window_equals_filter(tmp_path, window, group, shuffled):
    ev = np.arange(1024, dtype=np.uint32)
    if shuffled:
        np.random.default_rng(1).shuffle(ev)
    t = pa.table({"x": [[float(e)] * (e % 5) for e in ev.tolist()], "event_id": ev})
    (tmp_path / "pfos").mkdir()
    pq.write_table(t, tmp_path / "pfos" / "a.parquet", row_group_size=group)
    got = pnp._read_run_table(tmp_path, "pfos", window)
    want = t.filter(pa.array((ev >= window[0]) & (ev < window[1])))
    assert got.combine_chunks().equals(want.combine_chunks())
