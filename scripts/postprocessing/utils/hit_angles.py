"""The six cluster-direction columns of reco/tracker_hits (v23, Daniel 2026-12-06, decision 5b).

The ACTS Arrow measurement writer copies Cluster::localEta, localPhi, globalEta, globalPhi, etaAngle and phiAngle,
which only the ATLAS dump reader of ACTS fills; after the geometric digitisation they are 0 for every hit.
They are computed here from columns of the same row and the run's tracker_surfaces.csv (written by the
digitisation stage, simulation/utils/tracker_surfaces.py: local frame u, v, n = u x v of every sensitive surface,
sensor thickness, readout pitch). Definitions, after the ATLAS dump the fields come from:

  cluster direction  L = (size_loc0 * pitch0, size_loc1 * pitch1, thickness) along (u, v, n): the extent of the
                     cluster across the sensor. Components are >= 0: the sign of the crossing is not measured.
  local_eta, local_phi    pseudorapidity and azimuth of L in the local frame (polar axis n):
                          local_eta = asinh(L_n / hypot(L_u, L_v)), local_phi = atan2(L_v, L_u)
  global_eta, global_phi  the same of G = L_u u + L_v v + L_n n in the global frame (polar axis z)
  phi_angle, eta_angle    incidence of the straight line from the origin to the hit, d = (x, y, z) / |(x, y, z)|:
                          phi_angle = atan2(d.n, d.u), eta_angle = atan2(d.n, d.v)   [rad]

numpy and pyarrow only.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pyarrow as pa

SURFACES_NAME = "tracker_surfaces.csv"
SURFACE_COLUMNS = ["volume_id", "layer_id", "surface_id", "cx", "cy", "cz", "ux", "uy", "uz", "vx", "vy", "vz",
                   "nx", "ny", "nz", "thickness", "pitch0", "pitch1"]
ANGLE_COLUMNS = ["local_eta", "local_phi", "global_eta", "global_phi", "eta_angle", "phi_angle"]

COLUMN_NOTES = {
    "local_eta": "asinh(L_n / hypot(L_u, L_v)) of the cluster direction L = (size_loc0 * pitch0, size_loc1 * pitch1, "
                 "thickness) in the surface frame (u = loc0 axis, v = loc1 axis, n = u x v).",
    "local_phi": "rad, atan2(L_v, L_u) of the cluster direction L in the surface frame.",
    "global_eta": "pseudorapidity of the cluster direction rotated to the global frame, G = L_u u + L_v v + L_n n.",
    "global_phi": "rad, azimuth of the cluster direction in the global frame.",
    "eta_angle": "rad, atan2(d.n, d.v) for the straight line from the origin to the hit, d = (x, y, z) / |(x, y, z)|.",
    "phi_angle": "rad, atan2(d.n, d.u) for the straight line from the origin to the hit.",
}


def _key(vol, lay, surf):
    return (np.asarray(vol, dtype=np.uint64) << np.uint64(48)) | (np.asarray(lay, dtype=np.uint64) << np.uint64(32)) \
        | np.asarray(surf, dtype=np.uint64)


def read_surfaces(path: Path) -> dict[str, np.ndarray]:
    """tracker_surfaces.csv -> {"key": sorted uint64 keys, "u", "v", "n": (N, 3), "thickness", "pitch0", "pitch1"}."""
    path = Path(path)
    if not path.exists():
        raise RuntimeError(f"{path} missing: hit_angles needs the surface table the digitisation stage writes "
                           "(output_tracker_surfaces)")
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        if header != SURFACE_COLUMNS:
            raise RuntimeError(f"{path}: header {header} != {SURFACE_COLUMNS}")
        rows = [r for r in rd]
    if not rows:
        raise RuntimeError(f"{path}: no surface")
    ids = np.array([r[:3] for r in rows], dtype=np.uint64)
    val = np.array([r[3:] for r in rows], dtype=np.float64)
    key = _key(ids[:, 0], ids[:, 1], ids[:, 2])
    order = np.argsort(key)
    key, val = key[order], val[order]
    if len(np.unique(key)) != len(key):
        raise RuntimeError(f"{path}: duplicated (volume_id, layer_id, surface_id)")
    u, v, n = val[:, 3:6], val[:, 6:9], val[:, 9:12]
    ortho = max(np.abs(np.einsum("ij,ij->i", u, v)).max(), np.abs(np.linalg.norm(np.cross(u, v) - n, axis=1)).max(),
                np.abs(np.linalg.norm(u, axis=1) - 1).max(), np.abs(np.linalg.norm(v, axis=1) - 1).max())
    if ortho > 1e-6:
        raise RuntimeError(f"{path}: local axes are not an orthonormal right-handed frame (deviation {ortho:.2e})")
    if (val[:, 12:15] <= 0).any():
        raise RuntimeError(f"{path}: thickness and pitch must be > 0")
    return {"key": key, "u": u, "v": v, "n": n, "thickness": val[:, 12], "pitch0": val[:, 13], "pitch1": val[:, 14]}


def compute(surfaces, vol, lay, surf, size0, size1, x, y, z, block: int = 500_000) -> dict[str, np.ndarray]:
    """The six columns (float32) for flat per-hit arrays, computed `block` hits at a time (float64 intermediates).
    A hit on a surface missing in the table is an error."""
    n_hits = len(vol)
    out = {c: np.empty(n_hits, dtype=np.float32) for c in ANGLE_COLUMNS}
    for lo in range(0, n_hits, block):
        sl = slice(lo, lo + block)
        part = _compute_block(surfaces, vol[sl], lay[sl], surf[sl], size0[sl], size1[sl], x[sl], y[sl], z[sl])
        for c in ANGLE_COLUMNS:
            out[c][sl] = part[c]
    return out


def _compute_block(surfaces, vol, lay, surf, size0, size1, x, y, z) -> dict[str, np.ndarray]:
    k = _key(vol, lay, surf)
    pos = np.clip(np.searchsorted(surfaces["key"], k), 0, len(surfaces["key"]) - 1)
    if not np.array_equal(surfaces["key"][pos], k):
        bad = np.flatnonzero(surfaces["key"][pos] != k)
        raise RuntimeError(f"{len(bad)} hits on surfaces missing in the surface table, e.g. volume {int(vol[bad[0]])} "
                           f"layer {int(lay[bad[0]])} surface {int(surf[bad[0]])}")
    u, v, n = surfaces["u"][pos], surfaces["v"][pos], surfaces["n"][pos]
    lu = np.asarray(size0, dtype=np.float64) * surfaces["pitch0"][pos]
    lv = np.asarray(size1, dtype=np.float64) * surfaces["pitch1"][pos]
    ln = surfaces["thickness"][pos]
    g = lu[:, None] * u + lv[:, None] * v + ln[:, None] * n
    d = np.stack([x, y, z], axis=1).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {
            "local_eta": np.arcsinh(ln / np.hypot(lu, lv)),
            "local_phi": np.arctan2(lv, lu),
            "global_eta": np.arcsinh(g[:, 2] / np.hypot(g[:, 0], g[:, 1])),
            "global_phi": np.arctan2(g[:, 1], g[:, 0]),
            "eta_angle": np.arctan2(np.einsum("ij,ij->i", d, n), np.einsum("ij,ij->i", d, v)),
            "phi_angle": np.arctan2(np.einsum("ij,ij->i", d, n), np.einsum("ij,ij->i", d, u)),
        }
    return {c: a.astype(np.float32) for c, a in out.items()}


def fill_hit_angles(table: pa.Table, surfaces) -> pa.Table:
    """tracker_hits with the six columns replaced (schema unchanged)."""
    def flat(col):
        arr = table.column(col).combine_chunks()
        if arr.null_count or arr.offset or (len(arr.offsets) and arr.offsets[0].as_py() != 0):
            raise RuntimeError(f"tracker_hits.{col}: null rows or a sliced column")
        return arr, arr.flatten().to_numpy(zero_copy_only=False)

    ref, vol = flat("volume_id")
    cols = {c: flat(c) for c in ("layer_id", "surface_id", "size_loc0", "size_loc1", "x", "y", "z")}
    for c, (arr, _) in cols.items():
        if not arr.offsets.equals(ref.offsets):
            raise RuntimeError(f"tracker_hits.{c}: nesting differs from volume_id")
    val = {c: a for c, (_, a) in cols.items()}
    new = compute(surfaces, vol, val["layer_id"], val["surface_id"], val["size_loc0"], val["size_loc1"],
                  val["x"], val["y"], val["z"])
    for c in ANGLE_COLUMNS:
        field = table.schema.field(c)
        old, _ = flat(c)
        if not old.offsets.equals(ref.offsets):
            raise RuntimeError(f"tracker_hits.{c}: nesting differs from volume_id")
        arr = pa.ListArray.from_arrays(ref.offsets, pa.array(new[c], type=pa.float32()), type=field.type)
        table = table.set_column(table.schema.get_field_index(c), field, arr)
    return table
