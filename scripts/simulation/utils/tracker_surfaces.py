"""tracker_surfaces.csv: one row per sensitive tracker surface (key, centre, local axes u, v and normal n = u x v,
thickness, pitches, cell counts), written by the digitisation stage (output_tracker_surfaces) into the run
directory; packaging turns run 0's file into the version's geometry table (postprocessing/utils/tracker_geometry.py).
Standard library only (no pyarrow next to the ACTS Arrow plugin). For the long strips pitch1 is the strip length.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

NAME = "tracker_surfaces.csv"
COLUMNS = ["volume_id", "layer_id", "surface_id", "cx", "cy", "cz", "ux", "uy", "uz", "vx", "vy", "vz",
           "nx", "ny", "nz", "thickness", "pitch0", "pitch1", "n_cells0", "n_cells1"]


def segmentation_by_volume(digi_config: dict) -> dict[int, tuple[float, float, float, int, int]]:
    """{volume: (thickness, pitch0, pitch1, n_cells0, n_cells1)} from an ACTS geometric digitisation config; only
    volume-level entries with equidistant binX, binY are accepted (else the cluster extent is not size x pitch)."""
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
        rows.append([int(gid.volume), int(gid.layer), int(gid.sensitive)] + c + u + v + n
                    + list(segmentation[int(gid.volume)]))

    tracking_geometry.visitSurfaces(visit)
    return sorted(rows, key=lambda r: tuple(r[:3]))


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
