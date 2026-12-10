"""Reading podio/ROOT trees and building list columns without a Python loop over cells.

open_tree reads the bytes it asks for and no more. uproot opens local files through Python's buffered reader, whose
buffer is the block size the file system reports: 4 MiB on Perlmutter's Lustre scratch. Every basket then costs a
read of at least 4 MiB, whatever its size: 622 MB for the 24 kB of event numbers of a Geant4 file of 1,024 events,
2.9 GB for the calorimeter branches of a 0.9 GB Pandora slice (Geant5, WP8, 2026-12-09).
"""
from __future__ import annotations

import atexit
import weakref

import awkward as ak
import numpy as np
import pyarrow as pa


def keep_freed_memory() -> None:
    """Tell glibc to keep freed memory in the process. Large arrays otherwise go back to the kernel after every chunk
    of events and are cleared again on the next use: with 64 table processes on one node that was 70% of the CPU time."""
    import ctypes
    import os
    if os.environ.get("COLLIDERML_DEFAULT_MALLOC"):
        return
    libc = ctypes.CDLL(None)
    libc.mallopt(-4, 0)               # M_MMAP_MAX: no separate mappings
    libc.mallopt(-1, 2 ** 31 - 1)     # M_TRIM_THRESHOLD
    libc.mallopt(-2, 64 << 20)        # M_TOP_PAD


# Events per row group of the run tables: the packager reads the row groups of one chunk, not the whole run.
ROW_GROUP_EVENTS = 128



def write_run_table(table: pa.Table, path) -> None:
    """Write a table of one run. The packager reads it and writes the published file with its own settings, so this one only
    has to be quick to write and to read: no dictionaries (most columns hold few repeated values) and LZ4."""
    import pyarrow.parquet as pq
    pq.write_table(table, path, row_group_size=ROW_GROUP_EVENTS, use_dictionary=False, compression="lz4")


_open_files: weakref.WeakSet = weakref.WeakSet()


@atexit.register
def _close_files() -> None:
    """uproot's close waits for a reader thread. When the garbage collector closes a file during interpreter shutdown,
    that thread no longer runs and the process never ends, so every file is closed before shutdown."""
    for f in list(_open_files):
        f.close()


def open_tree(path, name: str = "events"):
    import uproot
    f = uproot.open(open(path, "rb", buffering=0)).file
    _open_files.add(f)
    return f.root_directory[name]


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


def check_in_event(what: str, sizes: np.ndarray, begin: np.ndarray, end: np.ndarray | None = None) -> None:
    """Raise unless every index (or range [begin, end)) lies inside a collection of its own event with `sizes` entries.
    The arrays of all events of a chunk are joined, so an index past its event would read the next event."""
    stop = begin.astype(np.int64) + 1 if end is None else end
    if np.any(begin < 0) or np.any(stop < begin) or np.any(stop > sizes):
        raise RuntimeError(f"{what}: an index points outside its event")


def lists(values: np.ndarray, offsets: np.ndarray, value_type: pa.DataType) -> pa.ListArray:
    return pa.ListArray.from_arrays(pa.array(offsets.astype(np.int32)), pa.array(values, type=value_type))


def nested_lists(values, inner_offsets, outer_offsets, value_type) -> pa.ListArray:
    return pa.ListArray.from_arrays(pa.array(outer_offsets.astype(np.int32)), lists(values, inner_offsets, value_type))
