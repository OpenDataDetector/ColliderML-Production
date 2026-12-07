"""Packaging-time table fixes of v23: tracker_simhits.hit_index (5b), footer metadata and zero-padded shard
names (5c). numpy and pyarrow only (imported inside the simulation image)."""
from __future__ import annotations

import json

import numpy as np
import pyarrow as pa

SCHEMA_VERSION = "colliderml-release2-v23.1"
EVENT_DIGITS = 7      # PU0 event ids reach 1,279,999: names sort by event range

# ODD tracker volume_id -> Release 1 detector code (5a). The ACTS writer (simulation/_arrow_writers.py) writes these
# codes; the verifier (verify/vlib.py) checks every hit against its own copy.
TRACKER_VOLUME_DETECTOR_CODES: dict[int, int] = {16: 0, 17: 1, 18: 2, 23: 3, 24: 4, 25: 5, 28: 6, 29: 7, 30: 8}
HIT_INDEX_UNSET = 65535      # uint16 sentinel of the ACTS writer: no particle


NO_PARTICLE = np.iinfo(np.uint64).max      # the ACTS writer's particle_id of a simhit without a particle


def fill_hit_index(table: pa.Table, time_divisor: float = 1.0) -> pa.Table:
    """tracker_simhits.hit_index: 0, 1, 2, ... for the simhits of one particle in one event, ordered by the
    published true_time (float32 true_time / time_divisor; equal times keep their row order). Simhits without a
    particle (null or NO_PARTICLE) keep 65535."""
    hi = table.column("hit_index").combine_chunks()
    if hi.null_count or hi.offset:
        raise RuntimeError("hit_index: null event rows or a sliced column")
    pid = table.column("particle_id").combine_chunks().flatten()
    t = table.column("true_time").combine_chunks().flatten()
    n = np.diff(hi.offsets.to_numpy())
    if any(not np.array_equal(np.diff(table.column(c).combine_chunks().offsets.to_numpy()), n) for c in ("particle_id", "true_time")):
        raise RuntimeError("tracker_simhits: hit_index, particle_id and true_time nesting differs")
    if t.null_count or not np.isfinite(t.to_numpy(zero_copy_only=False)).all():
        raise RuntimeError("tracker_simhits: null or non-finite true_time, cannot order the simhits of a particle")
    out = np.full(len(pid), HIT_INDEX_UNSET, dtype=np.uint16)
    offsets = hi.offsets.to_numpy()
    ev = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    pid_np = pid.fill_null(NO_PARTICLE).to_numpy(zero_copy_only=False)
    rows = np.flatnonzero(pid_np != NO_PARTICLE)
    tpub = t.to_numpy(zero_copy_only=False).astype(np.float32) / np.float32(time_divisor)   # as _convert_times
    # lexsort: the last key is the primary one; the row number keeps equal times in order
    order = rows[np.lexsort((rows, tpub[rows], pid_np[rows], ev[rows]))]
    if len(order):
        new_group = np.ones(len(order), dtype=bool)
        new_group[1:] = (ev[order][1:] != ev[order][:-1]) | (pid_np[order][1:] != pid_np[order][:-1])
        rank = np.arange(len(order)) - np.maximum.accumulate(np.where(new_group, np.arange(len(order)), 0))
        if rank.max() >= HIT_INDEX_UNSET:
            raise RuntimeError("tracker_simhits: too many simhits of one particle for the uint16 hit_index")
        out[order] = rank
    field = table.schema.field("hit_index")
    new = pa.ListArray.from_arrays(hi.offsets, pa.array(out, type=pa.uint16()), type=field.type)
    return table.set_column(table.schema.get_field_index("hit_index"), field, new)


# Notes written to the footer (key column_notes, JSON) of the tables they concern.
COLUMN_NOTES: dict[str, dict[str, str]] = {
    "tracker_hits": {
        "detector": "Release 1 code of the hit's tracker volume: 0 pixel neg endcap (volume_id 16), 1 pixel barrel "
                    "(17), 2 pixel pos endcap (18), 3 short strip neg endcap (23), 4 short strip barrel (24), 5 short "
                    "strip pos endcap (25), 6 long strip neg endcap (28), 7 long strip barrel (29), 8 long strip pos "
                    "endcap (30). v20-v22 wrote 6, 7, 8 for the pixel volumes and 255 for the strip volumes.",
    },
    "tracker_simhits": {
        "detector": "Release 1 code of the hit's tracker volume, as in reco/tracker_hits.",
        "hit_index": "0, 1, 2, ... for the simhits of one particle_id in one event, ordered by true_time (equal "
                     "times in row order); 65535 for a simhit without particle_id.",
    },
    "calo_cells": {
        "detector": "9 ECAL neg endcap, 10 ECAL barrel, 11 ECAL pos endcap, 12 HCAL neg endcap, 13 HCAL barrel, "
                    "14 HCAL pos endcap.",
        "energy": "GeV, digitised cell energy.",
        "contrib_energies": "GeV. Geant4 deposit of each contributing particle in the cell (SimCalorimeterHit "
                            "contributions summed per particle), parallel to contrib_particle_ids. Not MeV.",
    },
}


def table_metadata(schema: pa.Schema, group: str, name: str, schema_version: str,
                   notes: dict[str, str] | None = None) -> pa.Schema:
    """`schema` with the footer keys schema_version, table (<group>/<name>) and column_notes (JSON, the notes of
    the columns present); other metadata is kept, a different value of one of these keys is an error."""
    meta = dict(schema.metadata or {})
    new = {b"schema_version": schema_version.encode(), b"table": f"{group}/{name}".encode()}
    notes = {c: t for c, t in (notes or {}).items() if c in schema.names}
    if notes:
        new[b"column_notes"] = json.dumps(notes, sort_keys=True).encode()
    for k, v in new.items():
        if k in meta and meta[k] != v:
            raise RuntimeError(f"{group}/{name}: footer key {k.decode()} already set to {meta[k]!r}")
    meta.update(new)
    return schema.with_metadata(meta)


def shard_name(prefix: str, group: str, name: str, start_event: int, end_event: int) -> str:
    return f"{prefix}.{group}.{name}.events{start_event:0{EVENT_DIGITS}d}-{end_event:0{EVENT_DIGITS}d}.parquet"
