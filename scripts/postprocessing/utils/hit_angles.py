"""The six cluster-shape columns of reco/tracker_hits (v23, Daniel 2026-12-06, decisions 5b and D16).

The ACTS Arrow measurement writer copies Cluster::localEta, localPhi, globalEta, globalPhi, etaAngle and phiAngle.
In ACTS only RootAthenaDumpReader fills them, by copying the branches CLloc_eta, CLloc_phi, CLglob_eta,
CLglob_phi, CLeta_angle, CLphi_angle of the ATLAS GNN dump (Examples/Io/Root/src/RootAthenaDumpReader.cpp).
After the geometric digitisation they are 0 for every hit. They are computed here with the definitions of the
ATLAS dump, athena InnerDetector/InDetGNNTracking/src/DumpObjects.cxx (commit 380b17f3c5: lines 483-492 and
607-637 for pixels, 787-824 for strips), from columns of the same row and the run's tracker_surfaces.csv
(simulation/utils/tracker_surfaces.py: centre, local axes u = loc0, v = loc1, n = u x v, thickness, pitch).

All six are cluster-shape quantities. None uses the hit position or the sign of the crossing.

  ATLAS module axes. The ATLAS eta axis is ACTS loc1 (v: along z in the barrel, along r on the disks, along the
  strip), the phi axis is loc0 (u), the depth axis is n. As in athena (SolidStateDetectorElementBase.cxx), each
  axis is flipped to its nominal direction: phi axis along increasing phi; eta axis along +z for a barrel-like
  module (|v.z| >= 0.5) and along +r otherwise; normal along +r for barrel-like and along -z otherwise.
  Cluster extent. E = size_loc1 * pitch1 (eta), P = size_loc0 * pitch0 (phi), T = thickness, so a one-cell
  cluster has the extent of one cell. For the long strips (one bin along loc1) E is the strip length.
  local direction  L = (E, P, T), in the ATLAS order (eta, phi, depth).
  local_eta   = log(tan(theta / 2)), theta = acos(T / |L|). This is minus the pseudorapidity of L, always < 0.
  local_phi   = atan2(P, E), in [0, pi/2].
  global direction  G = E * phi_axis + P * eta_axis + T * normal. DumpObjects passes the (eta, phi, depth)
              vector to element->globalPosition(), whose local frame is (phi, eta, depth), so the eta extent
              goes along the phi axis. This is reproduced as it is.
  global_eta  = log(tan(theta_G / 2)), theta_G the polar angle of G: minus the pseudorapidity of G.
  global_phi  = atan2(G_y, G_x).
  phi_angle   = atan2(G.normal, G.phi_axis) = atan2(T, E), in (0, pi/2].
  eta_angle   = atan2(G.normal, G.eta_axis) = atan2(T, P), in (0, pi/2].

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

_FRAME = ("ATLAS GNN dump definition (athena DumpObjects.cxx). E = size_loc1 * pitch1, P = size_loc0 * pitch0, "
          "T = sensor thickness; ATLAS axes: phi = loc0, eta = loc1, normal, each turned to the ATLAS direction "
          "(phi increasing; eta +z in the barrel, +r on disks; normal +r in the barrel, -z on disks).")
COLUMN_NOTES = {
    "local_eta": "log(tan(theta/2)) with cos(theta) = T / |(E, P, T)|, minus the pseudorapidity of the cluster "
                 "extent in the module frame, always < 0. " + _FRAME,
    "local_phi": "rad, atan2(P, E), in [0, pi/2]. " + _FRAME,
    "global_eta": "log(tan(theta/2)) of G = E * phi_axis + P * eta_axis + T * normal in the global frame (minus "
                  "its pseudorapidity). The eta extent goes along the phi axis, as in the ATLAS dump. " + _FRAME,
    "global_phi": "rad, atan2(G_y, G_x) of the same G. " + _FRAME,
    "eta_angle": "rad, atan2(T, P), in (0, pi/2]. " + _FRAME,
    "phi_angle": "rad, atan2(T, E), in (0, pi/2]. " + _FRAME,
}


def _key(vol, lay, surf):
    return (np.asarray(vol, dtype=np.uint64) << np.uint64(48)) | (np.asarray(lay, dtype=np.uint64) << np.uint64(32)) \
        | np.asarray(surf, dtype=np.uint64)


def atlas_axes(c, u, v, n):
    """(phi_axis, eta_axis, normal) per surface, (N, 3) each: u, v, n flipped to the ATLAS nominal directions."""
    rxy = np.hypot(c[:, 0], c[:, 1])
    if (rxy <= 0).any():
        raise RuntimeError("a surface centre on the beam line: the ATLAS axis directions are undefined")
    zero = np.zeros(len(c))
    unit_r = np.stack([c[:, 0] / rxy, c[:, 1] / rxy, zero], axis=1)
    nominal_phi = np.stack([-unit_r[:, 1], unit_r[:, 0], zero], axis=1)
    barrel_like = np.abs(v[:, 2]) >= 0.5
    z = np.stack([zero, zero, zero + 1.0], axis=1)
    nominal_eta = np.where(barrel_like[:, None], z, unit_r)
    nominal_normal = np.where(barrel_like[:, None], unit_r, -z)

    def turn(a, nominal):
        return np.where((np.einsum("ij,ij->i", a, nominal) < 0)[:, None], -a, a)

    return turn(u, nominal_phi), turn(v, nominal_eta), turn(n, nominal_normal)


def read_surfaces(path: Path) -> dict[str, np.ndarray]:
    """tracker_surfaces.csv -> {"key": sorted uint64 keys, "phi_axis", "eta_axis", "normal": (N, 3) ATLAS axes,
    "thickness", "pitch0", "pitch1"}."""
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
    c, u, v, n = val[:, 0:3], val[:, 3:6], val[:, 6:9], val[:, 9:12]
    ortho = max(np.abs(np.einsum("ij,ij->i", u, v)).max(), np.abs(np.linalg.norm(np.cross(u, v) - n, axis=1)).max(),
                np.abs(np.linalg.norm(u, axis=1) - 1).max(), np.abs(np.linalg.norm(v, axis=1) - 1).max())
    if ortho > 1e-6:
        raise RuntimeError(f"{path}: local axes are not an orthonormal right-handed frame (deviation {ortho:.2e})")
    if (val[:, 12:15] <= 0).any():
        raise RuntimeError(f"{path}: thickness and pitch must be > 0")
    phi_axis, eta_axis, normal = atlas_axes(c, u, v, n)
    return {"key": key, "phi_axis": phi_axis, "eta_axis": eta_axis, "normal": normal,
            "thickness": val[:, 12], "pitch0": val[:, 13], "pitch1": val[:, 14]}


def compute(surfaces, vol, lay, surf, size0, size1, block: int = 500_000) -> dict[str, np.ndarray]:
    """The six columns (float32) for flat per-hit arrays, computed `block` hits at a time (float64 intermediates).
    A hit on a surface missing in the table, or with a cluster size of 0, is an error."""
    n_hits = len(vol)
    out = {c: np.empty(n_hits, dtype=np.float32) for c in ANGLE_COLUMNS}
    for lo in range(0, n_hits, block):
        sl = slice(lo, lo + block)
        part = _compute_block(surfaces, vol[sl], lay[sl], surf[sl], size0[sl], size1[sl])
        for c in ANGLE_COLUMNS:
            out[c][sl] = part[c]
    return out


def _log_tan_half_theta(a):
    """athena cartesion_to_spherical: log(tan(acos(a_z / |a|) / 2))."""
    return np.log(np.tan(0.5 * np.arccos(a[:, 2] / np.linalg.norm(a, axis=1))))


def _compute_block(surfaces, vol, lay, surf, size0, size1) -> dict[str, np.ndarray]:
    k = _key(vol, lay, surf)
    pos = np.clip(np.searchsorted(surfaces["key"], k), 0, len(surfaces["key"]) - 1)
    if not np.array_equal(surfaces["key"][pos], k):
        bad = np.flatnonzero(surfaces["key"][pos] != k)
        raise RuntimeError(f"{len(bad)} hits on surfaces missing in the surface table, e.g. volume {int(vol[bad[0]])} "
                           f"layer {int(lay[bad[0]])} surface {int(surf[bad[0]])}")
    s0, s1 = np.asarray(size0, dtype=np.float64), np.asarray(size1, dtype=np.float64)
    if (s0 < 1).any() or (s1 < 1).any():
        raise RuntimeError("cluster size 0: the cluster extent is undefined")
    e_ext = s1 * surfaces["pitch1"][pos]
    p_ext = s0 * surfaces["pitch0"][pos]
    t = surfaces["thickness"][pos]
    local = np.stack([e_ext, p_ext, t], axis=1)
    g = e_ext[:, None] * surfaces["phi_axis"][pos] + p_ext[:, None] * surfaces["eta_axis"][pos] \
        + t[:, None] * surfaces["normal"][pos]
    out = {
        "local_eta": _log_tan_half_theta(local),
        "local_phi": np.arctan2(p_ext, e_ext),
        "global_eta": _log_tan_half_theta(g),
        "global_phi": np.arctan2(g[:, 1], g[:, 0]),
        "eta_angle": np.arctan2(t, p_ext),
        "phi_angle": np.arctan2(t, e_ext),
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
    cols = {c: flat(c) for c in ("layer_id", "surface_id", "size_loc0", "size_loc1")}
    for c, (arr, _) in cols.items():
        if not arr.offsets.equals(ref.offsets):
            raise RuntimeError(f"tracker_hits.{c}: nesting differs from volume_id")
    val = {c: a for c, (_, a) in cols.items()}
    new = compute(surfaces, vol, val["layer_id"], val["surface_id"], val["size_loc0"], val["size_loc1"])
    for c in ANGLE_COLUMNS:
        field = table.schema.field(c)
        old, _ = flat(c)
        if not old.offsets.equals(ref.offsets):
            raise RuntimeError(f"tracker_hits.{c}: nesting differs from volume_id")
        arr = pa.ListArray.from_arrays(ref.offsets, pa.array(new[c], type=pa.float32()), type=field.type)
        table = table.set_column(table.schema.get_field_index(c), field, arr)
    return table
