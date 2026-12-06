#!/usr/bin/env python3
"""Regenerate the geometry lookup file of the reduced format from the detector description.

  python build_geometry_lut.py --odd-dir /opt/odd --out odd_geometry_lut.npz [--check odd_geometry_lut.npz]

Runs inside the simulation image (ACTS python bindings, DD4hep, the OpenDataDetector plugin library).

Tracker part: one row per sensitive surface of the ACTS tracking geometry, from
simulation/utils/tracker_surfaces.py (the table the digitisation stage writes as tracker_surfaces.csv): centre,
local axes u (loc0) and v (loc1), sensor thickness and readout pitch.

Calorimeter part: one row per sensitive volume of the DD4hep description (the low 32 bits of a cell id: system,
barrel, module, layer, slice). The cell centre is linear in the two grid indices of the cell id, so three cells
per volume fix it: centre(ix, iy) = origin + ix * ex + iy * ey, read from DDRec CellIDPositionConverter at
(0, 0), (1, 0), (0, 1).

The file is a numpy .npz. Its identity is the content digest of colliderml_reduced.geometry.content_digest (array bytes in
a fixed order), not the file bytes: a zip archive carries timestamps. --check compares the regenerated content
with an existing file and exits 1 on any difference.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "simulation"))

from colliderml_reduced import geometry as rg  # noqa: E402

CALO_READOUTS = {  # readout -> (code family, barrel)
    "ECalBarrelCollection": ("ecal", True), "ECalEndcapCollection": ("ecal", False),
    "HCalBarrelCollection": ("hcal", True), "HCalEndcapCollection": ("hcal", False),
}
CALO_CODES = {"ecal_neg_endcap": 9, "ecal_barrel": 10, "ecal_pos_endcap": 11,
              "hcal_neg_endcap": 12, "hcal_barrel": 13, "hcal_pos_endcap": 14}


def tracker_part(odd_dir: Path) -> dict:
    import acts
    from acts.examples.odd import getOpenDataDetector
    from utils import tracker_surfaces as ts

    digi = odd_dir / "config" / "odd-digi-geometric-config.json"
    det = getOpenDataDetector(odd_dir=odd_dir,
                              materialDecorator=acts.IMaterialDecorator.fromFile(odd_dir / "data/odd-material-maps.root"))
    rows = ts.surface_rows(det.trackingGeometry(), ts.segmentation_by_volume(json.loads(digi.read_text())))
    ids = np.array([r[:3] for r in rows], dtype=np.uint64)
    val = np.array([r[3:] for r in rows], dtype=np.float64)
    key = rg.tracker_key(ids[:, 0], ids[:, 1], ids[:, 2])
    order = np.argsort(key)
    val = val[order]
    # the detector object is returned too: it owns the DD4hep description the calorimeter part reads
    return {"trk_key": key[order], "trk_origin": val[:, 0:3], "trk_u": val[:, 3:6], "trk_v": val[:, 6:9],
            "trk_thickness": val[:, 12], "trk_pitch0": val[:, 13], "trk_pitch1": val[:, 14]}, det


def _fields(desc, readout: str):
    """[(name, offset, width)] of a readout's cell id, parsed from the id descriptor string
    (e.g. "system:8,barrel:3,module:4,layer:6,slice:5,x:32:-16,y:-16")."""
    text = str(desc.readout(readout).idSpec().fieldDescription())
    out, pos = [], 0
    for item in text.split(","):
        parts = item.strip().split(":")
        if len(parts) == 3:
            pos = int(parts[1])
        width = abs(int(parts[-1]))
        out.append((parts[0], pos, width))
        pos += width
    return text, out


def calo_part(odd_dir: Path) -> dict:
    import dd4hep
    import ROOT

    ROOT.gSystem.Load("libDDRec")
    desc = dd4hep.Detector.getInstance()
    try:   # the ACTS detector above has loaded the same description into the DD4hep instance
        loaded = desc.readout("ECalBarrelCollection").isValid()
    except Exception:  # noqa: BLE001
        loaded = False
    if not loaded:
        desc.fromXML(str(odd_dir / "xml" / "OpenDataDetector.xml"))
    ROOT.gInterpreter.Declare('#include "DDRec/CellIDPositionConverter.h"')
    conv = ROOT.dd4hep.rec.CellIDPositionConverter(desc)
    mm = 10.0  # DD4hep lengths are cm
    keys, origin, ex, ey, code = [], [], [], [], []
    for name, (family, barrel) in CALO_READOUTS.items():
        text, fields = _fields(desc, name)
        print(name, text, flush=True)
        # the two grid indices are the last two fields (x, y in the barrels; x, z in the endcaps)
        if [f[1:] for f in fields[-2:]] != [(32, 16), (48, 16)]:
            raise RuntimeError(f"{name}: cell id fields {fields} do not end with two 16-bit grid indices at bits 32, 48")
        vol_fields = fields[:-2]
        found = set()

        def walk(pv, acc):
            acc = dict(acc)
            for vid in pv.volIDs():
                acc[str(vid.first)] = int(vid.second)
            vol = pv.volume()
            if vol.isSensitive():
                low = 0
                for fname, off, width in vol_fields:
                    low |= (acc.get(fname, 0) & ((1 << width) - 1)) << off
                found.add(low)
            for i in range(vol.GetNdaughters()):
                walk(dd4hep.PlacedVolume(vol.GetNode(i)), acc)

        n_det = 0
        for item in desc.detectors():
            dname, de = str(item.first), dd4hep.DetElement(item.second)
            try:
                ro = str(desc.sensitiveDetector(dname).readout().name())
            except Exception:  # noqa: BLE001  (a subdetector without a sensitive detector)
                continue
            if ro != name:
                continue
            n_det += 1
            walk(de.placement(), {})
        if not found:
            raise RuntimeError(f"{name}: no sensitive volume found ({n_det} subdetector(s) with this readout)")
        n_bad = 0
        for low in sorted(found):
            try:
                p = [conv.position(low | (ix << 32) | (iy << 48)) for ix, iy in ((0, 0), (1, 0), (0, 1))]
            except Exception:  # noqa: BLE001
                n_bad += 1
                continue
            p = np.array([[q.x() * mm, q.y() * mm, q.z() * mm] for q in p], dtype=np.float64)
            keys.append(low)
            origin.append(p[0])
            ex.append(p[1] - p[0])
            ey.append(p[2] - p[0])
            if barrel:
                code.append(CALO_CODES[f"{family}_barrel"])
            else:
                code.append(CALO_CODES[f"{family}_pos_endcap" if p[0][2] >= 0 else f"{family}_neg_endcap"])
        print(f"  {len(found)} sensitive volumes, {n_bad} without a position", flush=True)
        if n_bad:
            raise RuntimeError(f"{name}: {n_bad} sensitive volume(s) without a cell position")
    keys = np.array(keys, dtype=np.uint32)
    if len(np.unique(keys)) != len(keys):
        raise RuntimeError("duplicated calorimeter volume id")
    order = np.argsort(keys)
    return {"calo_key": keys[order], "calo_origin": np.array(origin)[order], "calo_ex": np.array(ex)[order],
            "calo_ey": np.array(ey)[order], "calo_detector": np.array(code, dtype=np.uint8)[order]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--odd-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", help="existing lookup file: exit 1 unless the regenerated content is identical")
    a = ap.parse_args(argv)
    odd = Path(a.odd_dir)
    arrays = {}
    trk, keep_alive = tracker_part(odd)
    arrays.update(trk)
    arrays.update(calo_part(odd))
    del keep_alive
    arrays = rg.canonical_arrays(arrays)
    digest = rg.content_digest(arrays)
    np.savez_compressed(a.out, **arrays)
    print(f"wrote {a.out}: {len(arrays['trk_key'])} tracker surfaces, {len(arrays['calo_key'])} calorimeter volumes, "
          f"content sha256 {digest}")
    if a.check:
        old = rg.Geometry.load(a.check)
        same = old.digest == digest
        print(f"check against {a.check}: {'identical' if same else 'DIFFERENT'} ({old.digest})")
        if not same:
            for k in rg.ARRAYS:
                x, y = getattr(old, k), arrays[k]
                if x.shape != y.shape:
                    print(f"  {k}: shape {x.shape} != {y.shape}")
                elif not np.array_equal(x, y):
                    print(f"  {k}: max abs difference {np.max(np.abs(x.astype(np.float64) - y.astype(np.float64))):.3e}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
