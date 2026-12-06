"""Table of the tracker's sensitive surfaces, the source of the published geometry table.

Written by the digitisation stage (config key output_tracker_surfaces) from the tracking geometry and the
digitisation config the run used, as `tracker_surfaces.csv` in the run directory (standard library only: no
pyarrow next to the ACTS Arrow plugin). The geometry is the same for every run of a version; packaging turns
the file of run 0 into the one geometry table of the version (postprocessing/utils/tracker_geometry.py). With
it the cluster columns of reco/tracker_hits have a physical size (size_loc0 * pitch0 by size_loc1 * pitch1
across a sensor of the given thickness) and loc0, loc1 a frame.

Columns: volume_id, layer_id, surface_id (GeometryIdentifier volume, layer, sensitive), cx cy cz (centre, mm),
ux uy uz / vx vy vz (global unit vectors of the local loc0 / loc1 axes), nx ny nz (u x v), thickness (mm, from
the digitisation config), pitch0, pitch1 (mm, cell width of the segmentation along loc0 / loc1; for the long
strips pitch1 is the strip length), n_cells0, n_cells1 (number of cells along loc0 / loc1).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

NAME = "tracker_surfaces.csv"
COLUMNS = ["volume_id", "layer_id", "surface_id", "cx", "cy", "cz", "ux", "uy", "uz", "vx", "vy", "vz",
           "nx", "ny", "nz", "thickness", "pitch0", "pitch1", "n_cells0", "n_cells1"]


def segmentation_by_volume(digi_config: dict) -> dict[int, tuple[float, float, float, int, int]]:
    """{volume: (thickness, pitch0, pitch1, n_cells0, n_cells1)} from an ACTS geometric digitisation config. Only volume-level
    entries with two equidistant bins (binX, binY) are accepted: anything else raises, since the cluster
    extent would then not be size x pitch."""
    out = {}
    for e in digi_config["entries"]:
        g = e["value"].get("geometric")
        if g is None:
            raise ValueError(f"volume {e.get('volume')}: not a geometric digitisation entry")
        extra = sorted(k for k in e if k not in ("volume", "value"))
        if extra:
            raise ValueError(f"volume {e.get('volume')}: entry is not volume-level (keys {extra})")
        bins = {b["value"]: b for b in g["segmentation"]["binningdata"]}
        if sorted(bins) != ["binX", "binY"] or any(b["type"] != "equidistant" for b in bins.values()):
            raise ValueError(f"volume {e['volume']}: segmentation is not equidistant binX, binY")
        pitch = [(bins[k]["max"] - bins[k]["min"]) / bins[k]["bins"] for k in ("binX", "binY")]
        out[int(e["volume"])] = (float(g["thickness"]), float(pitch[0]), float(pitch[1]),
                                 int(bins["binX"]["bins"]), int(bins["binY"]["bins"]))
    return out


def surface_rows(tracking_geometry, segmentation: dict[int, tuple]) -> list[list]:
    """One row per sensitive surface of the volumes in `segmentation` (needs the ACTS python bindings)."""
    import acts

    try:
        gctx = acts.GeometryContext.dangerouslyDefaultConstruct()
    except AttributeError:
        gctx = acts.GeometryContext()
    rows = []

    def vec(v):
        return [float(v[0]), float(v[1]), float(v[2])]

    def visit(surface):
        gid = surface.geometryId
        if gid.sensitive == 0 or gid.volume not in segmentation:
            return
        zero = acts.Vector3(0.0, 0.0, 1.0)   # direction argument: unused by planar surfaces
        c = vec(surface.localToGlobal(gctx, acts.Vector2(0.0, 0.0), zero))
        pu = vec(surface.localToGlobal(gctx, acts.Vector2(1.0, 0.0), zero))
        pv = vec(surface.localToGlobal(gctx, acts.Vector2(0.0, 1.0), zero))
        u = [a - b for a, b in zip(pu, c)]
        v = [a - b for a, b in zip(pv, c)]
        n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
        for name, w in (("u", u), ("v", v), ("n", n)):
            norm = sum(x * x for x in w) ** 0.5
            if abs(norm - 1.0) > 1e-9:
                raise RuntimeError(f"surface {gid}: local axis {name} has length {norm} (not a planar surface?)")
        rows.append([int(gid.volume), int(gid.layer), int(gid.sensitive)] + c + u + v + n
                    + list(segmentation[int(gid.volume)]))

    tracking_geometry.visitSurfaces(visit)
    rows.sort(key=lambda r: tuple(r[:3]))
    keys = [tuple(r[:3]) for r in rows]
    if len(set(keys)) != len(keys):
        raise RuntimeError("duplicated (volume, layer, sensitive) among the sensitive surfaces")
    return rows


def write(tracking_geometry, digi_config_path, out_dir) -> Path:
    seg = segmentation_by_volume(json.loads(Path(digi_config_path).read_text()))
    rows = surface_rows(tracking_geometry, seg)
    if not rows:
        raise RuntimeError("no sensitive surface found in the digitised volumes")
    out = Path(out_dir) / NAME
    tmp = out.with_name(f".{NAME}.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow(r[:3] + [repr(x) for x in r[3:-2]] + r[-2:])
    tmp.replace(out)
    return out
