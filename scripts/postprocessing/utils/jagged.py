"""Reading podio/ROOT trees and building list columns without a Python loop over cells.

open_tree reads the bytes it asks for and no more. uproot opens local files through Python's buffered reader, whose
buffer is the block size the file system reports: 4 MiB on Perlmutter's Lustre scratch. Every basket then costs a
read of at least 4 MiB, whatever its size: 622 MB for the 24 kB of event numbers of a Geant4 file of 1,024 events,
2.9 GB for the calorimeter branches of a 0.9 GB Pandora slice (Geant5, WP8, 2026-12-09).
"""
from __future__ import annotations

import awkward as ak
import numpy as np
import pyarrow as pa


def open_tree(path, name: str = "events"):
    import uproot
    return uproot.open(open(path, "rb", buffering=0))[name]


def flat(arr) -> tuple[np.ndarray, np.ndarray]:
    """One level of lists -> (values, offsets), offsets starting at 0."""
    counts = ak.to_numpy(ak.num(arr, axis=1))
    return ak.to_numpy(ak.flatten(arr, axis=1)), offsets_of(counts)


def offsets_of(counts: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(counts, dtype=np.int64)]).astype(np.int64)


def ranges(begin: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[b0:e0) + [b1:e1) + ... -> (indices, length of each range)."""
    counts = (end - begin).astype(np.int64)
    first = np.cumsum(counts) - counts
    return np.repeat(begin.astype(np.int64) - first, counts) + np.arange(int(counts.sum())), counts


def lists(values: np.ndarray, offsets: np.ndarray, value_type: pa.DataType) -> pa.ListArray:
    return pa.ListArray.from_arrays(pa.array(offsets.astype(np.int32)), pa.array(values, type=value_type))


def nested_lists(values, inner_offsets, outer_offsets, value_type) -> pa.ListArray:
    return pa.ListArray.from_arrays(pa.array(outer_offsets.astype(np.int32)), lists(values, inner_offsets, value_type))
