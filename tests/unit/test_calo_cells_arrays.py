"""calo_cells from arrays of many events: cell order, truth links and empty events."""

import sys
from pathlib import Path

import pytest

ak = pytest.importorskip("awkward")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "postprocessing"))

from convert_calo_digi import DIGI_COLLECTIONS, cells_of  # noqa: E402


def event_arrays(per_collection):
    """per_collection: {digi index: (cells per event, links per event, sim ranges per event, contributions per event)}."""
    n = 3
    digi_arrays, sim_arrays = {}, {}
    for i, (digi, sim, link, _, _) in enumerate(DIGI_COLLECTIONS):
        cells, links, hits, contributions = per_collection.get(i, ([[]] * n,) * 4)
        for name in ("cellID", "energy", "time", "position.x", "position.y", "position.z"):
            digi_arrays[f"{digi}/{digi}.{name}"] = ak.values_astype(ak.Array(cells), "float64")
        digi_arrays[f"_{link}_from/_{link}_from.index"] = ak.values_astype(ak.Array([[a for a, _ in e] for e in links]), "int64")
        digi_arrays[f"_{link}_to/_{link}_to.index"] = ak.values_astype(ak.Array([[b for _, b in e] for e in links]), "int64")
        for k, name in enumerate(("contributions_begin", "contributions_end")):
            sim_arrays[f"{sim}/{sim}.{name}"] = ak.values_astype(ak.Array([[h[k] for h in e] for e in hits]), "int64")
        sim_arrays[f"{sim}Contributions/{sim}Contributions.energy"] = ak.values_astype(
            ak.Array([[c[1] for c in e] for e in contributions]), "float32")
        sim_arrays[f"_{sim}Contributions_particle/_{sim}Contributions_particle.index"] = ak.values_astype(
            ak.Array([[c[0] for c in e] for e in contributions]), "int64")
    return digi_arrays, sim_arrays, n


def test_order_links_and_empty_events():
    barrel = ([[10, 11], [], [12]],                       # cells
              [[(1, 0), (0, 1)], [], []],                 # event 2: a cell without a link
              [[(0, 2), (2, 3)], [], [(0, 1)]],
              [[(5, 1.0), (5, 2.0), (7, 4.0)], [], [(9, 9.0)]])
    hcal = ([[20], [], [21]], [[(0, 0)], [], [(0, 0)]], [[(0, 1)], [], [(0, 2)]], [[(3, 0.5)], [], [(4, 1.0), (2, 1.5)]])
    cols = cells_of(*event_arrays({0: barrel, 2: hcal}))
    assert cols["cell_id"].to_pylist() == [[10, 11, 20], [], [12, 21]]
    assert cols["contrib_particle_ids"].to_pylist() == [[[7], [5], [3]], [], [[], [2, 4]]]
    assert cols["contrib_energies"].to_pylist() == [[[4.0], [3.0], [0.5]], [], [[], [1.5, 1.0]]]


def test_link_outside_the_event_is_an_error():
    bad = ([[1], [], []], [[(0, 1)], [], []], [[(0, 1)], [], []], [[(1, 1.0)], [], []])
    with pytest.raises(RuntimeError, match="outside"):
        cells_of(*event_arrays({0: bad}))


def test_no_cells_at_all():
    cols = cells_of(*event_arrays({}))
    assert cols["energy"].to_pylist() == [[], [], []] == cols["contrib_energies"].to_pylist()
