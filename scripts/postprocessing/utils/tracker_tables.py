"""Packaging-time fixes of the tracker tables and the table metadata (v23, Daniel 2026-12-06, decisions 5a-5c).

  * detector code per tracker volume as in Release 1 (5a);
  * tracker_simhits.hit_index: position of the simhit along its particle's trajectory (5b);
  * footer metadata (schema_version, table, column_notes) and the zero-padded shard name (5c).

numpy and pyarrow only (the packaging stage imports it inside the simulation image).
"""
from __future__ import annotations

import json

import numpy as np
import pyarrow as pa

SCHEMA_VERSION = "colliderml-release2-v23.1"
# Width of the zero-padded event numbers in shard names when the config key event_digits is absent. 7 digits:
# the PU0 campaign is 1,000 runs of 1,280 events (event ids up to 1,279,999), so names sort by event range
# (events0000000-0000999 ... events1279000-1279999). event_digits: 0 writes the unpadded names of v22 and earlier.
DEFAULT_EVENT_DIGITS = 7

# ODD tracker volume_id (ACTS GeometryIdentifier volume) -> detector code. Release 1 numbering, read back from
# hard_scatter/ttbar/v1 reco/tracker_hits (events 0-999: one code per volume, these nine volumes only). The names
# are those of utils/detector_enums.TRACKER_DETECTOR_CODES. v20-v22 wrote 6, 7, 8 for the pixel volumes and 255
# for the six strip volumes (the map passed to the ACTS writer was keyed by the volume ids of another geometry).
TRACKER_VOLUME_DETECTOR_CODES: dict[int, int] = {
    16: 0,   # pixel_neg_endcap
    17: 1,   # pixel_barrel
    18: 2,   # pixel_pos_endcap
    23: 3,   # short_neg_endcap
    24: 4,   # short_barrel
    25: 5,   # short_pos_endcap
    28: 6,   # long_neg_endcap
    29: 7,   # long_barrel
    30: 8,   # long_pos_endcap
}
HIT_INDEX_UNSET = 65535      # uint16 sentinel of the ACTS writer: no particle, or no position assigned


def _flat(table: pa.Table, col: str):
    """(ListArray, numpy values) of a list column, combined into one chunk."""
    arr = table.column(col).combine_chunks()
    if arr.null_count or arr.offset or (len(arr.offsets) and arr.offsets[0].as_py() != 0):
        raise RuntimeError(f"{col}: null event rows or a sliced column")
    return arr, arr.flatten()


def _replace(table: pa.Table, col: str, like: pa.ListArray, values: pa.Array) -> pa.Table:
    """Replace list column `col` by `values` with the offsets of `like`; the field (name, type, nullability)
    is kept, so the schema is unchanged."""
    field = table.schema.field(col)
    if values.type != field.type.value_type:
        raise RuntimeError(f"{col}: value type {values.type} != {field.type.value_type}")
    new = pa.ListArray.from_arrays(like.offsets, values, type=field.type)
    return table.set_column(table.schema.get_field_index(col), field, new)


def recode_tracker_detector(table: pa.Table, obj: str) -> pa.Table:
    """`detector` = Release 1 code of each hit's volume_id. A hit in a volume outside the nine tracker volumes
    is an error (no silent 255)."""
    det, _ = _flat(table, "detector")
    _, vol = _flat(table, "volume_id")
    vol = vol.to_numpy(zero_copy_only=False)
    lut = np.full(256, 255, dtype=np.uint8)
    for v, c in TRACKER_VOLUME_DETECTOR_CODES.items():
        lut[v] = c
    codes = lut[vol]
    if (codes == 255).any():
        bad = np.unique(vol[codes == 255]).tolist()
        raise RuntimeError(f"{obj}: hits in volume_id {bad}, which has no Release 1 detector code")
    return _replace(table, "detector", det, pa.array(codes, type=pa.uint8()))


def fill_hit_index(table: pa.Table) -> pa.Table:
    """tracker_simhits.hit_index: 0, 1, 2, ... for the simhits of one particle in one event, ordered by
    true_time (equal times keep their row order). Simhits without a particle keep 65535. More than 65535
    simhits of one particle in one event is an error."""
    hi, _ = _flat(table, "hit_index")
    pid_l, pid = _flat(table, "particle_id")
    t_l, t = _flat(table, "true_time")
    if not (hi.offsets.equals(pid_l.offsets) and hi.offsets.equals(t_l.offsets)):
        raise RuntimeError("tracker_simhits: hit_index, particle_id and true_time nesting differs")
    n = len(pid)
    out = np.full(n, HIT_INDEX_UNSET, dtype=np.uint16)
    if n:
        has_pid = ~np.asarray(pid.is_null())
        pid_np = pid.fill_null(0).to_numpy(zero_copy_only=False).astype(np.uint64)
        if t.null_count or not np.isfinite(t.to_numpy(zero_copy_only=False)).all():
            raise RuntimeError("tracker_simhits: null or non-finite true_time, cannot order the simhits of a particle")
        t_np = t.to_numpy(zero_copy_only=False)
        offsets = hi.offsets.to_numpy()
        ev = np.repeat(np.arange(len(offsets) - 1, dtype=np.int64), np.diff(offsets))
        rows = np.flatnonzero(has_pid)
        # lexsort: last key is the primary one; the row number makes equal times keep their order
        order = rows[np.lexsort((rows, t_np[rows], pid_np[rows], ev[rows]))]
        if len(order):
            new_group = np.ones(len(order), dtype=bool)
            new_group[1:] = (ev[order][1:] != ev[order][:-1]) | (pid_np[order][1:] != pid_np[order][:-1])
            start = np.maximum.accumulate(np.where(new_group, np.arange(len(order)), 0))
            rank = np.arange(len(order)) - start
            if rank.max() >= HIT_INDEX_UNSET:
                raise RuntimeError(f"tracker_simhits: a particle with {int(rank.max()) + 1} simhits in one event "
                                   "does not fit the uint16 hit_index")
            out[order] = rank.astype(np.uint16)
    return _replace(table, "hit_index", hi, pa.array(out, type=pa.uint16()))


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

# Columns of earlier versions that v23 does not publish, with the reason; written to the footer key
# dropped_columns (JSON {column: reason}) of the table and to the verifier contract.
_ANGLE_REASON = ("dropped in v23 (Daniel 2026-12-06, D16): ATLAS dump features, not defined for ODD hits; ACTS fills the field only in its ATLAS dump reader and the column was 0 for every hit in v22.")
DROPPED_COLUMNS: dict[str, dict[str, str]] = {
    "tracker_hits": {c: _ANGLE_REASON for c in
                     ("local_eta", "local_phi", "global_eta", "global_phi", "eta_angle", "phi_angle")},
    "pfos": {
        "goodness_of_pid": "dropped in v23 (Daniel 2026-12-06, D15): Pandora sets no such quantity; k4GaudiPandora never fills the edm4hep goodnessOfPID field, and the column was 0 for every PFO in v22.",
    },
}


def table_metadata(schema: pa.Schema, group: str, name: str, schema_version: str,
                   notes: dict[str, str] | None = None, dropped: dict[str, str] | None = None) -> pa.Schema:
    """`schema` with the footer keys schema_version, table (<group>/<name>), column_notes (JSON {column: text},
    when there are notes) and dropped_columns (JSON {column: reason}, when `dropped` is given; a dropped column
    still present in the schema is an error); metadata already present is kept, a different existing value of
    one of these keys is an error."""
    meta = dict(schema.metadata or {})
    new = {b"schema_version": schema_version.encode(), b"table": f"{group}/{name}".encode()}
    notes = {c: t for c, t in (notes or {}).items() if c in schema.names}
    if notes:
        new[b"column_notes"] = json.dumps(notes, sort_keys=True).encode()
    if dropped:
        still = sorted(c for c in dropped if c in schema.names)
        if still:
            raise RuntimeError(f"{group}/{name}: dropped column(s) {still} are still in the table "
                               "(set drop_columns in the package config)")
        new[b"dropped_columns"] = json.dumps(dropped, sort_keys=True).encode()
    for k, v in new.items():
        if k in meta and meta[k] != v:
            raise RuntimeError(f"{group}/{name}: footer key {k.decode()} already set to {meta[k]!r}")
    meta.update(new)
    return schema.with_metadata(meta)


def shard_name(prefix: str, group: str, name: str, start_event: int, end_event: int,
               digits: int = DEFAULT_EVENT_DIGITS) -> str:
    """<prefix>.<group>.<name>.events<START>-<END>.parquet, both numbers zero-padded to `digits` (v23: 7,
    events0000000-0000999; 0: unpadded). Readers parse the numbers with int(), so both forms are read."""
    return f"{prefix}.{group}.{name}.events{start_event:0{digits}d}-{end_event:0{digits}d}.parquet"
