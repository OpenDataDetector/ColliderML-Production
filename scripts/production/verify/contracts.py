"""v23 field contracts, written field by field (name, Arrow type, nullability, unit, sentinel/validity note).
DRAFT until Daniel freezes them: `python contracts.py --write` writes contracts/<object>.json and
contracts/MANIFEST.json (sha256 of each file). The schema check compares footers against these files.

Type strings are pyarrow's str(type); "nullable" is the Arrow field flag. Sentinels:
  INVALID = 2**64 - 1 for an unmatched majority particle; -1 truth ids / NaN ratios for unmatched vertices;
  tracker_hits carries no time and var_time columns (P-D3: no time measurement in the geometric digitisation;
  true times are in truth/tracker_simhits true_time).
"""
import hashlib
import json
import sys
from pathlib import Path

SCHEMA_VERSION = "colliderml-release2-v23.1"   # footer key schema_version of every produced table (5c)
DET_NOTE = ("Release 1 code of the hit's volume_id: 0 pixel neg endcap (16), 1 pixel barrel (17), 2 pixel pos endcap (18), 3 short strip neg endcap (23), 4 short strip barrel (24), 5 short strip pos endcap (25), 6 long strip neg endcap (28), 7 long strip barrel (29), 8 long strip pos endcap (30)")

F, U8, U16, U32, U64, I8, I32, I64, B = "float", "uint8", "uint16", "uint32", "uint64", "int8", "int32", "int64", "bool"


def L(t):
    return f"list<element: {t}>"


def LL(t):
    return f"list<element: list<element: {t}>>"


def fld(name, typ, unit="", note="", nullable=True):
    return {"name": name, "type": typ, "nullable": nullable, "unit": unit, "note": note}


EV = fld("event_id", U32, note="global event number = run * run_size + ddsim position; unique per object")
COV = [(a, b) for i, a in enumerate(["d0", "z0", "phi", "theta", "qop"]) for b in ["d0", "z0", "phi", "theta", "qop"][i:]]
COV_UNIT = {"d0": "mm", "z0": "mm", "phi": "rad", "theta": "rad", "qop": "e/GeV"}


def track_fields():
    out = [EV,
           fld("d0", L(F), "mm", "perigee w.r.t. the z axis", nullable=False),
           fld("z0", L(F), "mm", nullable=False),
           fld("phi", L(F), "rad", nullable=False),
           fld("theta", L(F), "rad", nullable=False),
           fld("qop", L(F), "e/GeV", nullable=False),
           fld("majority_particle_id", L(U64), "", "MCParticle index; 2**64-1 = no majority particle"),
           fld("hit_ids", LL(U32), "", "indices into reco/tracker_hits of the same event", nullable=False),
           fld("track_id", L(U16), "", "0..N-1 per event; index used by reco/pfos.track_ids", nullable=False),
           fld("t", L(F), "ns", "no time measurement: carries the seeding prior"),
           fld("hit_outlier", LL(B), "", "same nesting as hit_ids", nullable=False)]
    out += [fld(f"cov_{a}_{b}", L(F), f"{COV_UNIT[a]}*{COV_UNIT[b]}", "upper triangle; PSD") for a, b in COV]
    out += [fld("chi2", L(F)), fld("ndf", L(I32), note="> 0"), fld("n_measurements", L(I32)),
            fld("n_outliers", L(I32)), fld("n_holes", L(I32)),
            fld("n_shared_hits", L(I32), note="v23: distinct non-outlier hits shared with another track of the same "
                                               "collection and event (computed in packaging)")]
    return out


CONTRACTS = {
    "tracks": track_fields(),
    "truth_tracks": track_fields(),
    "tracker_hits": [EV] + [fld(n, L(t), u, note, nullable=nn) for n, t, u, note, nn in [
        ("loc0", F, "mm", "", False), ("loc1", F, "mm", "", False), ("var_loc0", F, "mm^2", "> 0", False),
        ("var_loc1", F, "mm^2", "> 0 for 2D measurements", False),
        ("subspace", U8, "", "", False), ("x", F, "mm", "", False), ("y", F, "mm", "", False), ("z", F, "mm", "", False),
        ("detector", U8, "", DET_NOTE, False), ("volume_id", U8, "", "", False), ("layer_id", U16, "", "", False),
        ("surface_id", U32, "", "", False),
        ("size_loc0", U16, "", "cells along loc0; times pitch0 of geometry/tracker_surfaces: cluster extent in mm", False),
        ("size_loc1", U16, "", "cells along loc1; times pitch1 of geometry/tracker_surfaces: cluster extent in mm", False),
        ("n_channels", U16, "", "", False), ("sum_activation", F, "", "", False)]] + [
        fld("particle_ids", LL(U64), note="MCParticle indices contributing to the measurement; no 0"),
        fld("simhit_ids", LL(U32), note="indices into truth/tracker_simhits of the same event", nullable=False)],
    "tracker_simhits": [EV] + [fld(n, L(t), u, note, nullable=nn) for n, t, u, nn, note in [
        ("true_x", F, "mm", False, ""), ("true_y", F, "mm", False, ""), ("true_z", F, "mm", False, ""),
        ("true_time", F, "ns", True, ""), ("tpx", F, "GeV", False, ""), ("tpy", F, "GeV", False, ""),
        ("tpz", F, "GeV", False, ""), ("tE", F, "GeV", False, ""), ("dE", F, "GeV", False, ""),
        ("particle_id", U64, "", True, ""),
        ("hit_index", U16, "", False, "0..n-1 over the simhits of one particle_id of the event, ordered by true_time; "
                                      "65535 without particle_id"),
        ("detector", U8, "", False, DET_NOTE), ("volume_id", U8, "", False, ""), ("layer_id", U16, "", False, ""),
        ("surface_id", U32, "", False, "")]],
    "vertices": [EV] + [fld(n, L(t), u, note) for n, t, u, note in [
        ("vertex_id", U16, "", "0..N-1, AMVF order"), ("x", F, "mm", ""), ("y", F, "mm", ""), ("z", F, "mm", ""),
        ("cov_xx", F, "mm^2", "> 0"), ("cov_xy", F, "mm^2", ""), ("cov_xz", F, "mm^2", ""), ("cov_yy", F, "mm^2", "> 0"),
        ("cov_yz", F, "mm^2", ""), ("cov_zz", F, "mm^2", "> 0; 3x3 PSD"), ("sum_pt2", F, "GeV^2", ""),
        ("track_weight_sum", F, "", ""), ("truth_match_ratio", F, "", "NaN for class 0 (diagnostic)"),
        ("contamination", F, "", "NaN for class 0 (diagnostic)"), ("n_tracks", I32, "", ">= 1"),
        ("truth_vertex_primary", I32, "", "-1 for class 0 (diagnostic)"),
        ("truth_vertex_secondary", I32, "", "-1 for class 0 (diagnostic)"),
        ("classification", I8, "", "0 unknown, 1 clean, 2 merged, 3 split (ACTS, diagnostic)")]] + [
        fld("track_ids", LL(U16), "", "reco/tracks track_id of every track AMVF attached (any weight)"),
        fld("track_weights", LL(F), "", "AMVF weight per track_ids entry (NaN where AMVF returned a non-finite weight); n_tracks = count(weight > 0.1)"),
        fld("truth_interaction", L(I32), "", "vertex_primary of the position-matched reconstructable interaction, -1 none"),
        fld("truth_interaction_dz", L(F), "mm", "z_reco - z_truth of that match, NaN if none; |dz| <= 0.1")],
    "calo_cells": [EV] + [fld(n, t, u, note) for n, t, u, note in [
        ("detector", L(U8), "", "9 ECAL neg endcap, 10 ECAL barrel, 11 ECAL pos endcap, 12 HCAL neg endcap, 13 HCAL "
                                "barrel, 14 HCAL pos endcap"),
        ("cell_id", L(U64), "", ""), ("energy", L(F), "GeV", ""), ("x", L(F), "mm", ""), ("y", L(F), "mm", ""),
        ("z", L(F), "mm", ""), ("time", L(F), "ns", ""), ("contrib_particle_ids", LL(U64), "", ""),
        ("contrib_energies", LL(F), "GeV", "Geant4 deposit per contributing particle, GeV (not MeV)")]],
    "calo_clusters": [EV] + [fld(n, t, u, note) for n, t, u, note in [
        ("cluster_id", L(U32), "", "0..N-1"), ("energy", L(F), "GeV", "> 0"), ("x", L(F), "mm", ""),
        ("y", L(F), "mm", ""), ("z", L(F), "mm", ""), ("cell_ids", LL(U64), "", "calo_cells.cell_id values")]],
    "pfos": [EV] + [fld(n, t, u, note) for n, t, u, note in [
        ("pfo_id", L(U32), "", "0..N-1"), ("pdg", L(I32), "", ""), ("charge", L(I8), "", ""), ("energy", L(F), "GeV", ""),
        ("px", L(F), "GeV", ""), ("py", L(F), "GeV", ""), ("pz", L(F), "GeV", ""),
        ("cluster_ids", LL(U32), "", "indices into calo_clusters"), ("track_ids", LL(U32), "", "indices = tracks.track_id")]],
    "generator_particles": [EV] + [fld(n, t, u) for n, t, u in [
        ("particle_id", L(U64), ""), ("interaction", L(U16), ""), ("pdg_id", L(I64), ""), ("generator_status", L(I32), ""),
        ("mass", L(F), "GeV"), ("energy", L(F), "GeV"), ("charge", L(F), "e"), ("vx", L(F), "mm"), ("vy", L(F), "mm"),
        ("vz", L(F), "mm"), ("time", L(F), "ns"), ("px", L(F), "GeV"), ("py", L(F), "GeV"), ("pz", L(F), "GeV"),
        ("endpoint_x", L(F), "mm"), ("endpoint_y", L(F), "mm"), ("endpoint_z", L(F), "mm"), ("color_a", L(I32), ""),
        ("color_b", L(I32), ""), ("parent_ids", LL(I64), ""), ("daughter_ids", LL(I64), "")]],
}
# The geometry table of a version (one file, no events): one row per sensitive tracker surface.
CONTRACTS["tracker_surfaces"] = [
    fld("volume_id", U8, "", "key (volume_id, layer_id, surface_id) as in tracker_hits and tracker_simhits", False),
    fld("layer_id", U16, "", "", False), fld("surface_id", U32, "", "", False),
    fld("detector", U8, "", DET_NOTE, False)] + [
    fld(n, "double", u, note, False) for n, u, note in [
        ("cx", "mm", "surface centre (local origin), global"), ("cy", "mm", ""), ("cz", "mm", ""),
        ("ux", "", "unit vector of the loc0 axis, global"), ("uy", "", ""), ("uz", "", ""),
        ("vx", "", "unit vector of the loc1 axis, global"), ("vy", "", ""), ("vz", "", ""),
        ("nx", "", "unit normal, n = u x v"), ("ny", "", ""), ("nz", "", ""),
        ("thickness", "mm", "sensor thickness of the digitisation; > 0"),
        ("pitch0", "mm", "cell width along loc0; > 0"),
        ("pitch1", "mm", "cell width along loc1 (long strips: the strip length); > 0")]] + [
    fld("n_cells0", U32, "", "cells along loc0; > 0", False), fld("n_cells1", U32, "", "cells along loc1; > 0", False)]
_P18 = [EV] + [fld(n, t, u, note) for n, t, u, note in [
    ("particle_id", L(U64), "", "MCParticle index"), ("pdg_id", L(I64), "", ""), ("mass", L(F), "GeV", ""),
    ("energy", L(F), "GeV", ""), ("charge", L(F), "e", ""), ("vx", L(F), "mm", ""), ("vy", L(F), "mm", ""),
    ("vz", L(F), "mm", ""), ("time", L(F), "ns", ""), ("px", L(F), "GeV", ""), ("py", L(F), "GeV", ""),
    ("pz", L(F), "GeV", ""), ("perigee_d0", L(F), "mm", "NaN allowed for neutral particles"),
    ("perigee_z0", L(F), "mm", "NaN allowed for neutral particles"), ("vertex_primary", L(U16), "", "0 = no vertex, 1 = hard scatter"),
    ("parent_id", L(I64), "", ""), ("primary", L(B), "", "")]]
CONTRACTS["particles_pu200"] = _P18
CONTRACTS["particles_pu0"] = _P18 + [fld(n, t, u) for n, t, u in [
    ("generator_status", L(I32), ""), ("simulator_status", L(I32), ""), ("color_a", L(I32), ""), ("color_b", L(I32), ""),
    ("parent_ids", LL(I64), ""), ("daughter_ids", LL(I64), ""), ("endpoint_x", L(F), "mm"), ("endpoint_y", L(F), "mm"),
    ("endpoint_z", L(F), "mm"), ("endpoint_px", L(F), "GeV"), ("endpoint_py", L(F), "GeV"), ("endpoint_pz", L(F), "GeV")]]


# Columns of v22 that v23 does not publish (footer key dropped_columns of the table; checked by `schema`).
_ANGLE_REASON = "dropped in v23 (Daniel 2026-12-06, D16): ATLAS dump features, not defined for ODD hits; ACTS fills the field only in its ATLAS dump reader and the column was 0 for every hit in v22."
DROPPED_COLUMNS = {
    "tracker_hits": {c: _ANGLE_REASON for c in ("local_eta", "local_phi", "global_eta", "global_phi", "eta_angle", "phi_angle")},
    "pfos": {"goodness_of_pid": "dropped in v23 (Daniel 2026-12-06, D15): Pandora sets no such quantity; k4GaudiPandora never fills the edm4hep goodnessOfPID field, and the column was 0 for every PFO in v22."},
}

# Contracts of tables that v23 does not write itself.
CARRIED_NOTE = {
    "particles_pu0": "PU0 truth/particles is carried: each v23 shard is a link, under the v23 name with the "
                     "zero-padded event range, to the hard_scatter v21 file of the same events. The files have no "
                     "schema_version, table or column_notes footer keys (the one exception of the schema check, "
                     "vlib.FOOTER_EXEMPT_CARRIED); columns and units are those of this contract.",
}


def write(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    man = {}
    for name, fields in CONTRACTS.items():
        p = out_dir / f"{name}.json"
        doc = {"object": name, "status": "draft", "schema_version": SCHEMA_VERSION}
        if name in CARRIED_NOTE:
            doc["carried"] = CARRIED_NOTE[name]
        if name in DROPPED_COLUMNS:
            doc["dropped_columns"] = DROPPED_COLUMNS[name]
        doc["fields"] = fields
        p.write_text(json.dumps(doc, indent=1) + "\n")
        man[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    (out_dir / "MANIFEST.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    return man


if __name__ == "__main__":
    if "--write" in sys.argv:
        for k, v in write(Path(__file__).resolve().parent / "contracts").items():
            print(v[:12], k)
