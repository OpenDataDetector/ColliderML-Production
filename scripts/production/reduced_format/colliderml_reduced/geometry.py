"""Geometry lookup of the ColliderML reduced format (numpy only).

The lookup file holds, for the OpenDataDetector:
  tracker      per sensitive surface (volume_id, layer_id, surface_id): centre, the global unit vectors u and v of
               the local axes loc0 and loc1, sensor thickness, readout pitch along loc0 and loc1 [mm]
  calorimeter  per sensitive volume (low 32 bits of the cell id): origin and the two grid steps, so that the
               centre of cell (ix, iy) is origin + ix * ex + iy * ey [mm]; and the detector code

It is used to PREDICT columns the reduced tables do not store in full (hit and cell positions, detector codes,
cluster-direction angles). The reduced tables store the difference between the stored value and the prediction,
so a decoded value never depends on how good the prediction is; it does depend on using the same lookup content.
The identity of a lookup is its content digest (sha256 over the array bytes in the order of ARRAYS), written to
the footer of every reduced table that uses it and checked by the decoder.

The position predictions use float64 element-wise +, * and sqrt only (IEEE 754: the same bits on every
platform). The angle predictions use arctan2, arcsinh and hypot, which may differ in the last bit between
platforms; the angle columns are therefore declared with an error bound (SPEC.md).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

ARRAYS = {  # name -> (dtype, trailing shape)
    "trk_key": ("<u8", ()), "trk_origin": ("<f8", (3,)), "trk_u": ("<f8", (3,)), "trk_v": ("<f8", (3,)),
    "trk_thickness": ("<f8", ()), "trk_pitch0": ("<f8", ()), "trk_pitch1": ("<f8", ()),
    "calo_key": ("<u4", ()), "calo_origin": ("<f8", (3,)), "calo_ex": ("<f8", (3,)), "calo_ey": ("<f8", (3,)),
    "calo_detector": ("|u1", ()),
}
ANGLE_COLUMNS = ("local_eta", "local_phi", "global_eta", "global_phi", "eta_angle", "phi_angle")


def tracker_key(volume_id, layer_id, surface_id) -> np.ndarray:
    return ((np.asarray(volume_id, dtype=np.uint64) << np.uint64(48))
            | (np.asarray(layer_id, dtype=np.uint64) << np.uint64(32))
            | np.asarray(surface_id, dtype=np.uint64))


def canonical_arrays(arrays: dict) -> dict:
    out = {}
    for name, (dtype, tail) in ARRAYS.items():
        a = np.ascontiguousarray(np.asarray(arrays[name]).astype(dtype))
        if a.shape[1:] != tail:
            raise ValueError(f"geometry lookup: {name} has shape {a.shape}, expected (n, {tail})")
        out[name] = a
    for key, group in (("trk_key", "trk_"), ("calo_key", "calo_")):
        k = out[key]
        if len(k) > 1 and not np.all(k[1:] > k[:-1]):
            raise ValueError(f"geometry lookup: {key} is not strictly ascending")
        for name in ARRAYS:
            if name.startswith(group) and len(out[name]) != len(k):
                raise ValueError(f"geometry lookup: {name} has {len(out[name])} rows, {key} has {len(k)}")
    return out


def content_digest(arrays: dict) -> str:
    h = hashlib.sha256()
    for name, (dtype, _) in ARRAYS.items():
        a = np.ascontiguousarray(np.asarray(arrays[name]).astype(dtype))
        h.update(name.encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


class Geometry:
    """The lookup arrays, their content digest and the predictions built on them."""

    def __init__(self, arrays: dict):
        arrays = canonical_arrays(arrays)
        for k, v in arrays.items():
            setattr(self, k, v)
        self.digest = content_digest(arrays)

    @classmethod
    def load(cls, path) -> "Geometry":
        with np.load(Path(path), allow_pickle=False) as d:
            return cls({k: d[k] for k in ARRAYS})

    # ------------------------------------------------------------------ tracker
    def surface_index(self, volume_id, layer_id, surface_id) -> np.ndarray:
        """Row of each (volume, layer, surface) in the lookup, int64; -1 where the surface is not listed."""
        key = tracker_key(volume_id, layer_id, surface_id)
        if len(self.trk_key) == 0:
            return np.full(len(key), -1, dtype=np.int64)
        pos = np.minimum(np.searchsorted(self.trk_key, key), len(self.trk_key) - 1)
        return np.where(self.trk_key[pos] == key, pos, -1).astype(np.int64)

    def hit_position(self, index, loc0, loc1):
        """Predicted global x, y, z (float32) of a measurement at (loc0, loc1) on lookup row `index`; rows with
        index -1 predict 0."""
        idx = np.asarray(index, dtype=np.int64)
        ok = idx >= 0
        if len(self.trk_key) == 0:
            return [np.zeros(len(idx), dtype=np.float32) for _ in range(3)]
        j = np.where(ok, idx, 0)
        l0 = np.asarray(loc0, dtype=np.float64)
        l1 = np.asarray(loc1, dtype=np.float64)
        out = []
        for c in range(3):
            p = self.trk_origin[j, c] + l0 * self.trk_u[j, c]
            p = p + l1 * self.trk_v[j, c]
            out.append(np.where(ok, p, 0.0).astype(np.float32))
        return out

    def hit_angles(self, index, size0, size1, x, y, z) -> dict:
        """Predicted cluster-direction columns (float32), the definitions of postprocessing/utils/hit_angles.py:
        L = (size_loc0 * pitch0, size_loc1 * pitch1, thickness) along (u, v, n = u x v); local and global
        pseudorapidity and azimuth of L; incidence angles of the line from the origin to the hit."""
        idx = np.asarray(index, dtype=np.int64)
        ok = idx >= 0
        n_rows = len(idx)
        if len(self.trk_key) == 0 or n_rows == 0:
            return {c: np.zeros(n_rows, dtype=np.float32) for c in ANGLE_COLUMNS}
        j = np.where(ok, idx, 0)
        u, v = self.trk_u[j], self.trk_v[j]
        n = [u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1], u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2],
             u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]]
        len_u = np.asarray(size0, dtype=np.float64) * self.trk_pitch0[j]
        len_v = np.asarray(size1, dtype=np.float64) * self.trk_pitch1[j]
        len_n = self.trk_thickness[j]
        g = [len_u * u[:, c] + len_v * v[:, c] + len_n * n[c] for c in range(3)]
        pos = [np.asarray(a, dtype=np.float64) for a in (x, y, z)]
        norm = np.sqrt(pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2])
        with np.errstate(divide="ignore", invalid="ignore"):
            d = [a / norm for a in pos]
            dot_n = d[0] * n[0] + d[1] * n[1] + d[2] * n[2]
            dot_u = d[0] * u[:, 0] + d[1] * u[:, 1] + d[2] * u[:, 2]
            dot_v = d[0] * v[:, 0] + d[1] * v[:, 1] + d[2] * v[:, 2]
            out = {
                "local_eta": np.arcsinh(len_n / np.hypot(len_u, len_v)),
                "local_phi": np.arctan2(len_v, len_u),
                "global_eta": np.arcsinh(g[2] / np.hypot(g[0], g[1])),
                "global_phi": np.arctan2(g[1], g[0]),
                "eta_angle": np.arctan2(dot_n, dot_v),
                "phi_angle": np.arctan2(dot_n, dot_u),
            }
        return {c: np.where(ok & np.isfinite(a), a, 0.0).astype(np.float32) for c, a in out.items()}

    # -------------------------------------------------------------- calorimeter
    def calo_index(self, cell_id) -> np.ndarray:
        """Row of each cell's sensitive volume (low 32 bits of the cell id), int64; -1 where not listed."""
        low = (np.asarray(cell_id, dtype=np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        if len(self.calo_key) == 0:
            return np.full(len(low), -1, dtype=np.int64)
        pos = np.minimum(np.searchsorted(self.calo_key, low), len(self.calo_key) - 1)
        return np.where(self.calo_key[pos] == low, pos, -1).astype(np.int64)

    def cell_position(self, cell_id):
        """Predicted x, y, z (float32) and detector code (uint8) of calorimeter cells; cells of a volume that is
        not listed predict 0."""
        cid = np.asarray(cell_id, dtype=np.uint64)
        if len(self.calo_key) == 0:
            zero = np.zeros(len(cid), dtype=np.float32)
            return zero, zero.copy(), zero.copy(), np.zeros(len(cid), dtype=np.uint8)
        idx = self.calo_index(cid)
        ok = idx >= 0
        j = np.where(ok, idx, 0)
        ix = ((cid >> np.uint64(32)) & np.uint64(0xFFFF)).astype(np.uint16).view(np.int16).astype(np.float64)
        iy = (cid >> np.uint64(48)).astype(np.uint16).view(np.int16).astype(np.float64)
        out = []
        for c in range(3):
            p = self.calo_origin[j, c] + ix * self.calo_ex[j, c]
            p = p + iy * self.calo_ey[j, c]
            out.append(np.where(ok, p, 0.0).astype(np.float32))
        det = np.where(ok, self.calo_detector[j], 0).astype(np.uint8)
        return out[0], out[1], out[2], det
