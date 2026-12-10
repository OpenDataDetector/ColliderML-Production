"""pfos and calo_clusters: the result does not depend on the chunk length, and indices stay inside their event."""
import sys
from pathlib import Path

import pytest

ak = pytest.importorskip("awkward")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "postprocessing"))
import convert_pfos as cp  # noqa: E402


class Tree:
    def __init__(self, hit_index):
        """Three events; the second digitised collection has its first cell in the last event."""
        n, (first, second) = 3, cp.DIGI_LINKS[:2]
        self.a = {b: [[]] * n for b in cp.branches()}
        for (digi, link), cells, cid in ((first, [[10], [11], []], 7), (second, [[], [], [20]], 9)):
            self.a[f"{digi}/{digi}.cellID"] = cells
            self.a[f"_{link}_from/_{link}_from.collectionID"] = [[cid] * len(c) for c in cells]
        c = cp.CLU
        for b in self.a:
            if b.startswith(f"{c}/"):
                self.a[b] = [[1.0]] * n
        self.a[f"{c}/{c}.hits_begin"] = [[0]] * n
        self.a[f"{c}/{c}.hits_end"] = [[1]] * n
        self.a[f"_{c}_hits/_{c}_hits.index"] = [[hit_index], [0], [0]]
        self.a[f"_{c}_hits/_{c}_hits.collectionID"] = [[7], [7], [9]]

    def arrays(self, names, entry_start, entry_stop):
        as_int = lambda b: any(k in b for k in ("index", "ID", "begin", "end"))
        return {b: ak.values_astype(ak.Array(self.a[b])[entry_start:entry_stop], "int64" if as_int(b) else "float64")
                for b in names}


@pytest.mark.parametrize("chunk", [1, 2, 3])
def test_collection_first_seen_in_a_later_chunk(chunk):
    ids, got = {}, []
    for lo in range(0, 3, chunk):
        _, clusters = cp.process_chunk(Tree(0), lo, min(lo + chunk, 3), ids)
        got += clusters["cell_ids"].to_pylist()
    assert got == [[[10]], [[11]], [[20]]]


def test_hit_index_past_its_event_is_an_error():
    with pytest.raises(RuntimeError, match="outside its event"):
        cp.process_chunk(Tree(1), 0, 3, {})
