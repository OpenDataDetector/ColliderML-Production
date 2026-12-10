#!/usr/bin/env python3
"""
Convert DIGITISED calorimeter cells (k4ODD DDCaloDigi output) to Parquet.

Reads the Pandora-reco / calo-digi EDM4hep file (digi{ECal,HCal}{Barrel,Endcap}Collection
CalorimeterHits + their digiLinkCaloHit* CalorimeterHit<->SimCalorimeterHit links) and writes
one event-level Parquet row per event with list-valued cell columns plus nested truth
contributions resolved through the digi->sim links (SimCalorimeterHit contributions ->
MCParticle row index, matching the particle_id convention of the truth-particles table).

Complements convert_calorimeter.py (SIM cells): this is the detector-realistic cell view the
particle-flow reconstruction actually consumed.

Usage:
  convert_calo_digi.py --input reco_edm4hep.root --output calo_cells.parquet [--max-events N]
  convert_calo_digi.py --config convert_calo_digi.yaml   (run-directory driven, like convert_all)
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from utils.jagged import check_in_event, ROW_GROUP_EVENTS, flat, lists, nested_lists, offsets_of, open_tree, ranges
from utils.detector_enums import CALO_DETECTOR_CODES
from utils.parquet_schemas import CALO_CELLS_PARQUET_TYPES

logger = logging.getLogger(__name__)

# (digi collection, sim collection, link collection, ecal/hcal, barrel?)
DIGI_COLLECTIONS = [
    ("digiECalBarrelCollection", "ECalBarrelCollection", "digiLinkCaloHitECALBarrel", "ecal", True),
    ("digiECalEndcapCollection", "ECalEndcapCollection", "digiLinkCaloHitECALEndcap", "ecal", False),
    ("digiHCalBarrelCollection", "HCalBarrelCollection", "digiLinkCaloHitHCALBarrel", "hcal", True),
    ("digiHCalEndcapCollection", "HCalEndcapCollection", "digiLinkCaloHitHCALEndcap", "hcal", False),
]


def detector_code(system: str, barrel: bool, z: np.ndarray) -> np.ndarray:
    if barrel:
        return np.full(len(z), CALO_DETECTOR_CODES[f"{system}_barrel"], dtype=np.uint8)
    codes = np.where(z >= 0,
                     CALO_DETECTOR_CODES[f"{system}_pos_endcap"],
                     CALO_DETECTOR_CODES[f"{system}_neg_endcap"])
    return codes.astype(np.uint8)


def merge_per_particle(pid: np.ndarray, energy: np.ndarray, counts: np.ndarray):
    """Sum contributions of the same particle within each cell.

    Geant4 writes one SimCalorimeterHit contribution per step, so a cell lists the same
    particle many times. Returns (particle_ids, energies, counts) with at most one entry per
    (cell, particle), particles in ascending id order within each cell, as in
    convert_calorimeter.py (Release 1).
    """
    if len(pid) == 0:
        return pid.astype(np.uint64), energy.astype(np.float32), np.zeros_like(counts)
    cell = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    pid = pid.astype(np.int64)
    key = cell * (int(pid.max()) + 1) + pid
    # The keys are sorted by cell already, so a stable sort has little to do (np.unique took 1.5 times as long). It also keeps
    # the contributions of a particle in their order, so the sums have the same rounding.
    order = np.argsort(key, kind="stable")
    key = key[order]
    first = np.concatenate([[True], key[1:] != key[:-1]])
    uniq = key[first]
    summed = np.bincount(np.cumsum(first) - 1, weights=energy.astype(np.float64)[order])
    cell_u = uniq // (int(pid.max()) + 1)
    counts_m = np.bincount(cell_u, minlength=len(counts)).astype(np.int64)
    return (uniq - cell_u * (int(pid.max()) + 1)).astype(np.uint64), summed.astype(np.float32), counts_m


def digi_branches() -> list[str]:
    out = []
    for digi, _, link, _, _ in DIGI_COLLECTIONS:
        out += [f"{digi}/{digi}.{v}" for v in ("cellID", "energy", "time", "position.x", "position.y", "position.z")]
        out += [f"_{link}_from/_{link}_from.index", f"_{link}_to/_{link}_to.index"]
    return out


def sim_branches() -> list[str]:
    out = []
    for _, sim, _, _, _ in DIGI_COLLECTIONS:
        out += [f"{sim}/{sim}.contributions_begin", f"{sim}/{sim}.contributions_end",
                f"{sim}Contributions/{sim}Contributions.energy",
                f"_{sim}Contributions_particle/_{sim}Contributions_particle.index"]
    return out


def read_entries(tree, branches, entries: np.ndarray):
    """The branches for the given entries, in that order (one read when the entries are consecutive)."""
    lo, hi = int(entries.min()), int(entries.max()) + 1
    arrays = tree.arrays(branches, entry_start=lo, entry_stop=hi)
    if np.array_equal(entries, np.arange(lo, hi)):
        return arrays
    return arrays[entries - lo]


def cells_of(digi_arrays, sim_arrays, n_events: int) -> dict[str, pa.Array]:
    """The calo_cells columns (without event_id) of n_events events: one list entry per digitised cell, the four
    collections of an event one after the other in the order of DIGI_COLLECTIONS."""
    names = ("cell_id", "energy", "x", "y", "z", "time")
    branch = dict(zip(names, ("cellID", "energy", "position.x", "position.y", "position.z", "time")))
    parts = {k: [] for k in (*names, "detector", "event", "n_contrib", "pid", "en")}
    for digi, sim, link, system, barrel in DIGI_COLLECTIONS:
        values = {k: flat(digi_arrays[f"{digi}/{digi}.{b}"]) for k, b in branch.items()}
        digi_off = values["energy"][1]
        n_cells = int(digi_off[-1])
        if n_cells == 0:
            continue
        event = np.repeat(np.arange(n_events), np.diff(digi_off))
        # digi -> sim hit (one link per digi hit; -1 = no link), as positions in the arrays of all events
        l_from, l_off = flat(digi_arrays[f"_{link}_from/_{link}_from.index"])
        l_to, _ = flat(digi_arrays[f"_{link}_to/_{link}_to.index"])
        l_event = np.repeat(np.arange(n_events), np.diff(l_off))
        begin, sim_off = flat(sim_arrays[f"{sim}/{sim}.contributions_begin"])
        end, _ = flat(sim_arrays[f"{sim}/{sim}.contributions_end"])
        c_en, c_off = flat(sim_arrays[f"{sim}Contributions/{sim}Contributions.energy"])
        c_pid, _ = flat(sim_arrays[f"_{sim}Contributions_particle/_{sim}Contributions_particle.index"])
        has = l_to >= 0
        l_event, l_from, l_to = l_event[has], l_from[has], l_to[has]
        check_in_event(f"{link} from {digi}", np.diff(digi_off)[l_event], l_from)
        check_in_event(f"{link} to {sim}", np.diff(sim_off)[l_event], l_to)
        sim_for_digi = np.full(n_cells, -1, dtype=np.int64)
        sim_for_digi[digi_off[l_event] + l_from] = sim_off[l_event] + l_to
        linked = sim_for_digi >= 0
        first = np.zeros(n_cells, dtype=np.int64)
        last = np.zeros(n_cells, dtype=np.int64)
        check_in_event(f"{sim}.contributions", np.diff(c_off)[event[linked]],
                       begin[sim_for_digi[linked]], end[sim_for_digi[linked]])
        first[linked] = c_off[event[linked]] + begin[sim_for_digi[linked]]
        last[linked] = c_off[event[linked]] + end[sim_for_digi[linked]]
        idx, counts = ranges(first, last)
        pid, en, counts = merge_per_particle(c_pid[idx], c_en[idx], counts)
        for k in names:
            parts[k].append(values[k][0])
        parts["detector"].append(detector_code(system, barrel, values["z"][0].astype(np.float32)))
        parts["event"].append(event)
        parts["n_contrib"].append(counts); parts["pid"].append(pid); parts["en"].append(en)

    cat = lambda k, dt: np.concatenate(parts[k]).astype(dt) if parts[k] else np.empty(0, dtype=dt)
    event = cat("event", np.int64)
    order = np.argsort(event, kind="stable")     # event by event, collections and cells in their order
    off = offsets_of(np.bincount(event, minlength=n_events))
    counts = cat("n_contrib", np.int64)
    start = np.cumsum(counts) - counts
    idx, counts = ranges(start[order], (start + counts)[order])
    inner = offsets_of(counts)
    types = {"cell_id": np.uint64, "energy": np.float32, "x": np.float32, "y": np.float32, "z": np.float32,
             "time": np.float32, "detector": np.uint8}
    cols = {k: lists(cat(k, dt)[order], off, pa.from_numpy_dtype(dt)) for k, dt in types.items()}
    cols["contrib_particle_ids"] = nested_lists(cat("pid", np.uint64)[idx], inner, off, pa.uint64())
    cols["contrib_energies"] = nested_lists(cat("en", np.float32)[idx], inner, off, pa.float32())
    return cols


def convert_table(input_path: Path, max_events: int = -1, event_id_offset: int = 0, chunk: int = 64,
                  event_ids=None, sim_file: Path | None = None) -> pa.Table:
    """The calo_cells table of one file.

    event_ids: optional per-entry event ids (e.g. the ddsim file position recovered
    through EventHeader.eventNumber, see convert_reco_tables.py); when given it replaces
    the positional event_id_offset + entry numbering.

    The simulated hits and their contributions are read from input_path when it holds them, else from sim_file
    (the Geant4 file), whose entry event_ids[i] is the event of entry i (pandora_reco with event_tracks)."""
    tree = open_tree(input_path)
    n = tree.num_entries if max_events < 0 else min(max_events, tree.num_entries)
    sim_tree = tree
    if DIGI_COLLECTIONS[0][1] not in {k.split(";")[0] for k in tree.keys(recursive=False)}:
        if sim_file is None or event_ids is None:
            raise RuntimeError(f"{input_path} holds no simulated hits: the Geant4 file and the event ids are needed")
        sim_tree = open_tree(sim_file)
    schema = pa.schema(CALO_CELLS_PARQUET_TYPES)
    tables = []
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        ids = np.asarray(event_ids[start:stop]) if event_ids is not None else event_id_offset + np.arange(start, stop)
        digi_arrays = tree.arrays(digi_branches(), entry_start=start, entry_stop=stop)
        sim_arrays = (tree.arrays(sim_branches(), entry_start=start, entry_stop=stop) if sim_tree is tree
                      else read_entries(sim_tree, sim_branches(), ids))
        cols = cells_of(digi_arrays, sim_arrays, stop - start)
        cols["event_id"] = pa.array(ids.astype(np.uint32))
        tables.append(pa.table([cols[k].cast(t) for k, t in CALO_CELLS_PARQUET_TYPES.items()], schema=schema))
        logger.info("calo_digi: %s events %d-%d", input_path.name, start, stop - 1)
    return pa.concat_tables(tables) if tables else schema.empty_table()


def convert_file(input_path: Path, output_path: Path, *args, **kwargs) -> int:
    """convert_table, written to output_path."""
    table = convert_table(input_path, *args, **kwargs)
    pq.write_table(table, output_path, compression="zstd", row_group_size=ROW_GROUP_EVENTS)
    return table.num_rows


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, help="reco/calo-digi edm4hep file")
    ap.add_argument("--output", type=Path, help="output parquet path")
    ap.add_argument("--max-events", type=int, default=-1)
    ap.add_argument("--event-id-offset", type=int, default=0)
    args = ap.parse_args()
    if not args.input or not args.output:
        ap.error("--input and --output are required")
    n = convert_file(args.input, args.output, args.max_events, args.event_id_offset)
    logger.info("wrote %s: %d events", args.output, n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
