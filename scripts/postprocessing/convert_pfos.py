#!/usr/bin/env python3
"""
Convert Pandora particle-flow output (PFOs + clusters) to Parquet.

Reads GaudiPandoraPFOs / GaudiPandoraClusters from the k4ODD Pandora reco EDM4hep file and
writes two event-level Parquet tables:

  pfos.parquet          (PFOS_PARQUET_TYPES)         kinematics, PDG, charge,
                                                     cluster_ids -> clusters table,
                                                     track_ids   -> tracks table (= ActsTracks order)
  calo_clusters.parquet (CALO_CLUSTERS_PARQUET_TYPES) energy, position,
                                                     cell_ids -> CALO_CELLS.cell_id (same event)

Cluster hit references are podio ObjectIDs spanning the four digi collections; their
collectionIDs are resolved from the digiLinkCaloHit* link branches and mapped to cellIDs.

Usage:
  convert_pfos.py --input reco_edm4hep.root --output-pfos pfos.parquet \
      --output-clusters calo_clusters.parquet [--max-events N]
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from utils.jagged import check_in_event, ROW_GROUP_EVENTS, flat, lists, nested_lists, offsets_of, open_tree, ranges
from utils.parquet_schemas import PFOS_PARQUET_TYPES, CALO_CLUSTERS_PARQUET_TYPES

logger = logging.getLogger(__name__)

PFO = "GaudiPandoraPFOs"
CLU = "GaudiPandoraClusters"
DIGI_LINKS = [
    ("digiECalBarrelCollection", "digiLinkCaloHitECALBarrel"),
    ("digiECalEndcapCollection", "digiLinkCaloHitECALEndcap"),
    ("digiHCalBarrelCollection", "digiLinkCaloHitHCALBarrel"),
    ("digiHCalEndcapCollection", "digiLinkCaloHitHCALEndcap"),
]


def branches():
    out = [
        f"{PFO}/{PFO}.PDG", f"{PFO}/{PFO}.charge", f"{PFO}/{PFO}.energy",
        f"{PFO}/{PFO}.momentum.x", f"{PFO}/{PFO}.momentum.y", f"{PFO}/{PFO}.momentum.z",
        f"{PFO}/{PFO}.goodnessOfPID",
        f"{PFO}/{PFO}.clusters_begin", f"{PFO}/{PFO}.clusters_end",
        f"{PFO}/{PFO}.tracks_begin", f"{PFO}/{PFO}.tracks_end",
        f"_{PFO}_clusters/_{PFO}_clusters.index",
        f"_{PFO}_tracks/_{PFO}_tracks.index",
        f"{CLU}/{CLU}.energy",
        f"{CLU}/{CLU}.position.x", f"{CLU}/{CLU}.position.y", f"{CLU}/{CLU}.position.z",
        f"{CLU}/{CLU}.hits_begin", f"{CLU}/{CLU}.hits_end",
        f"_{CLU}_hits/_{CLU}_hits.index", f"_{CLU}_hits/_{CLU}_hits.collectionID",
    ]
    for digi, link in DIGI_LINKS:
        out += [f"{digi}/{digi}.cellID", f"_{link}_from/_{link}_from.collectionID"]
    return out


def resolve_collection_ids(arrays):
    """digi collectionID -> digi collection name, from the link 'from' branches."""
    ids = {}
    for digi, link in DIGI_LINKS:
        col, _ = flat(arrays[f"_{link}_from/_{link}_from.collectionID"])
        if len(col):
            ids[int(col[0])] = digi
    return ids


def process_chunk(tree, entry_start, entry_stop, coll_ids_cache):
    """(pfos columns, calo_clusters columns) without event_id, one row per event."""
    arrays = tree.arrays(branches(), entry_start=entry_start, entry_stop=entry_stop)
    n_events = entry_stop - entry_start
    coll_ids_cache.update(resolve_collection_ids(arrays))     # a collection can be empty in all earlier chunks
    get = lambda coll, name: flat(arrays[f"{coll}/{coll}.{name}"])

    def related(coll, name, off):
        """The objects the relation `name` of each entry of coll points to: (positions in the relation's
        branch, offsets per entry). begin and end count from the start of the event."""
        rel_off = flat(arrays[f"_{coll}_{name}/_{coll}_{name}.index"])[1]
        event = np.repeat(np.arange(n_events), np.diff(off))
        begin, end = get(coll, f"{name}_begin")[0], get(coll, f"{name}_end")[0]
        check_in_event(f"{coll}.{name}", np.diff(rel_off)[event], begin, end)
        idx, counts = ranges(rel_off[event] + begin, rel_off[event] + end)
        return idx, offsets_of(counts), rel_off

    # ---- clusters
    energy, c_off = get(CLU, "energy")
    hit_idx, _ = flat(arrays[f"_{CLU}_hits/_{CLU}_hits.index"])
    hit_cid, _ = flat(arrays[f"_{CLU}_hits/_{CLU}_hits.collectionID"])
    idx, inner, hit_off = related(CLU, "hits", c_off)
    hit_event = np.repeat(np.arange(n_events), np.diff(hit_off))
    cell_of_hit = np.zeros(len(hit_idx), dtype=np.uint64)     # 0 for a hit of no digitised collection
    for cid, digi in coll_ids_cache.items():
        ids, off = get(digi, "cellID")
        sel = hit_cid == cid
        check_in_event(f"{CLU}.hits in {digi}", np.diff(off)[hit_event[sel]], hit_idx[sel])
        cell_of_hit[sel] = ids.astype(np.uint64)[off[hit_event[sel]] + hit_idx[sel]]
    count_up = lambda off: np.arange(off[-1]) - np.repeat(off[:-1], np.diff(off))
    f32 = lambda coll, name, off: lists(get(coll, name)[0].astype(np.float32), off, pa.float32())
    clusters = {
        "cluster_id": lists(count_up(c_off).astype(np.uint32), c_off, pa.uint32()),
        "energy": f32(CLU, "energy", c_off),
        "x": f32(CLU, "position.x", c_off), "y": f32(CLU, "position.y", c_off), "z": f32(CLU, "position.z", c_off),
        "cell_ids": nested_lists(cell_of_hit[idx], inner, c_off, pa.uint64()),
    }

    # ---- PFOs
    _, p_off = get(PFO, "energy")
    rel = {}
    for name in ("clusters", "tracks"):
        idx, inner, _ = related(PFO, name, p_off)
        target, _ = flat(arrays[f"_{PFO}_{name}/_{PFO}_{name}.index"])
        rel[name] = nested_lists(target[idx].astype(np.uint32), inner, p_off, pa.uint32())
    charge = np.clip(np.round(get(PFO, "charge")[0]), -127, 127).astype(np.int8)
    pfos = {
        "pfo_id": lists(count_up(p_off).astype(np.uint32), p_off, pa.uint32()),
        "pdg": lists(get(PFO, "PDG")[0].astype(np.int32), p_off, pa.int32()),
        "charge": lists(charge, p_off, pa.int8()),
        "energy": f32(PFO, "energy", p_off),
        "px": f32(PFO, "momentum.x", p_off), "py": f32(PFO, "momentum.y", p_off), "pz": f32(PFO, "momentum.z", p_off),
        "goodness_of_pid": f32(PFO, "goodnessOfPID", p_off),
        "cluster_ids": rel["clusters"], "track_ids": rel["tracks"],
    }
    return pfos, clusters


def convert_tables(input_path: Path, max_events: int = -1, event_id_offset: int = 0, chunk: int = 64,
                   event_ids=None) -> tuple[pa.Table, pa.Table]:
    """The pfos and calo_clusters tables of one file.

    event_ids: optional per-entry event ids (ddsim position via EventHeader.eventNumber);
    replaces the positional numbering when given (see convert_reco_tables.py)."""
    tree = open_tree(input_path)
    n = tree.num_entries if max_events < 0 else min(max_events, tree.num_entries)
    all_types = (PFOS_PARQUET_TYPES, CALO_CLUSTERS_PARQUET_TYPES)
    tables = ([], [])
    coll_ids = {}
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        ids = np.asarray(event_ids[start:stop]) if event_ids is not None else event_id_offset + np.arange(start, stop)
        for cols, out, types in zip(process_chunk(tree, start, stop, coll_ids), tables, all_types):
            cols["event_id"] = pa.array(ids.astype(np.uint32))
            out.append(pa.table([cols[k].cast(t) for k, t in types.items()], schema=pa.schema(types)))
        logger.info("pfos: %s events %d-%d", input_path.name, start, stop - 1)
    return tuple(pa.concat_tables(out) if out else pa.schema(types).empty_table()
                 for out, types in zip(tables, all_types))


def convert_file(input_path: Path, out_pfos: Path, out_clusters: Path, *args, **kwargs) -> int:
    """convert_tables, written to the two paths."""
    pfos, clusters = convert_tables(input_path, *args, **kwargs)
    pq.write_table(pfos, out_pfos, compression="zstd", row_group_size=ROW_GROUP_EVENTS)
    pq.write_table(clusters, out_clusters, compression="zstd", row_group_size=ROW_GROUP_EVENTS)
    return pfos.num_rows


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output-pfos", type=Path, required=True)
    ap.add_argument("--output-clusters", type=Path, required=True)
    ap.add_argument("--max-events", type=int, default=-1)
    ap.add_argument("--event-id-offset", type=int, default=0)
    args = ap.parse_args()
    n = convert_file(args.input, args.output_pfos, args.output_clusters,
                     args.max_events, args.event_id_offset)
    logger.info("wrote %s + %s: %d events", args.output_pfos, args.output_clusters, n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
