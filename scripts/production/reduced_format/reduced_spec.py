"""The reduced format of the v23 tables, column by column (specification in SPEC.md).

SPEC[object] lists every column of the standard table after event_id, in the standard order, with the codec that
stores it:

  ("plain",)                       stored unchanged
  ("round_rel", bits)              float32 rounded to `bits` mantissa bits: |decoded - x| <= 2**-(bits+1) * |x|
  ("round_abs", log2_step)         float32 rounded to a multiple of 2**log2_step: |decoded - x| <= 2**(log2_step-1)
  ("cell_key_delta",)              calorimeter cell ids as sorted keys, first key and steps (exact; fixes the order)
  ("residual", predictor)          bit-pattern difference to a prediction (exact where the prediction is
                                   reproducible bit for bit; the six angle columns are declared with a bound)

A column that is absent from SPEC makes the converter fail: nothing is dropped silently. Columns marked in
OPTIONAL exist in one campaign only (PU0 truth/particles carries the generator record columns).
"""
from __future__ import annotations

REDUCED_SUFFIX = "-reduced.1"
SOURCE_SCHEMA_VERSION = "colliderml-release2-v23.1"
SCHEMA_VERSION = SOURCE_SCHEMA_VERSION + REDUCED_SUFFIX
REDUCED_DIR = "reduced"            # <version>/parquet/reduced/<group>/<object>/<shard name of the standard table>
ANGLE_BOUND = 2e-6                 # absolute bound of the six cluster-direction columns (rad; eta: unitless)

P, CK = ("plain",), ("cell_key_delta",)


def R(predictor):
    return ("residual", predictor)


GROUP = {"particles": "truth", "tracker_simhits": "truth", "generator_particles": "truth",
         "tracker_hits": "reco", "tracks": "reco", "truth_tracks": "reco", "calo_cells": "reco",
         "calo_clusters": "reco", "pfos": "reco", "vertices": "reco"}

_COV = [f"cov_{a}_{b}" for i, a in enumerate(["d0", "z0", "phi", "theta", "qop"])
        for b in ["d0", "z0", "phi", "theta", "qop"][i:]]
_TRACKS = ([(c, P) for c in ("d0", "z0", "phi", "theta", "qop", "majority_particle_id", "hit_ids", "track_id", "t",
                            "hit_outlier")] + [(c, P) for c in _COV]
           + [(c, P) for c in ("chi2", "ndf", "n_measurements", "n_outliers", "n_holes", "n_shared_hits")])

# Lossy steps of reduced.1. Every entry is a float32 column of one of the four large tables; the bound is
# stated in SPEC.md with its reason. Columns that feed a prediction (px, py, pz, mass, loc0, loc1) are never
# rounded.
ROUNDING = {
    "calo_cells": {"energy": ("round_rel", 12), "time": ("round_abs", -11), "contrib_energies": ("round_rel", 12)},
    "tracker_hits": {"var_loc0": ("round_rel", 12), "var_loc1": ("round_rel", 12), "sum_activation": ("round_rel", 12)},
    "tracker_simhits": {"true_x": ("round_abs", -13), "true_y": ("round_abs", -13), "true_z": ("round_abs", -13),
                        "true_time": ("round_abs", -11), "tpx": ("round_rel", 16), "tpy": ("round_rel", 16),
                        "tpz": ("round_rel", 16), "tE": ("round_rel", 16), "dE": ("round_rel", 12)},
    "particles": {"vx": ("round_abs", -13), "vy": ("round_abs", -13), "vz": ("round_abs", -13),
                  "time": ("round_abs", -11), "perigee_d0": ("round_abs", -13), "perigee_z0": ("round_abs", -13),
                  "endpoint_x": ("round_abs", -13), "endpoint_y": ("round_abs", -13), "endpoint_z": ("round_abs", -13),
                  "endpoint_px": ("round_rel", 16), "endpoint_py": ("round_rel", 16), "endpoint_pz": ("round_rel", 16)},
}

_BASE = {
    "calo_cells": [("detector", R("cell_detector")), ("cell_id", CK), ("energy", P), ("x", R("cell_x")),
                   ("y", R("cell_y")), ("z", R("cell_z")), ("time", P), ("contrib_particle_ids", P),
                   ("contrib_energies", P)],
    "calo_clusters": [("cluster_id", P), ("energy", P), ("x", P), ("y", P), ("z", P), ("cell_ids", CK)],
    "pfos": [(c, P) for c in ("pfo_id", "pdg", "charge", "energy", "px", "py", "pz", "goodness_of_pid",
                              "cluster_ids", "track_ids")],
    "tracker_hits": ([(c, P) for c in ("loc0", "loc1", "var_loc0", "var_loc1", "subspace")]
                     + [("x", R("hit_x")), ("y", R("hit_y")), ("z", R("hit_z"))]
                     + [(c, P) for c in ("detector", "volume_id", "layer_id", "surface_id", "size_loc0", "size_loc1",
                                         "n_channels", "sum_activation")]
                     + [(c, R(f"hit_angle:{c}")) for c in ("local_eta", "local_phi", "global_eta", "global_phi",
                                                           "eta_angle", "phi_angle")]
                     + [("particle_ids", P), ("simhit_ids", P)]),
    "tracks": _TRACKS,
    "truth_tracks": _TRACKS,
    "vertices": [(c, P) for c in ("vertex_id", "x", "y", "z", "cov_xx", "cov_xy", "cov_xz", "cov_yy", "cov_yz",
                                  "cov_zz", "sum_pt2", "track_weight_sum", "truth_match_ratio", "contamination",
                                  "n_tracks", "truth_vertex_primary", "truth_vertex_secondary", "classification",
                                  "track_ids", "track_weights", "truth_interaction", "truth_interaction_dz")],
    "generator_particles": ([(c, P) for c in ("particle_id", "interaction", "pdg_id", "generator_status", "mass")]
                            + [("energy", R("energy_from_p_m"))]
                            + [(c, P) for c in ("charge", "vx", "vy", "vz", "time", "px", "py", "pz", "endpoint_x",
                                                "endpoint_y", "endpoint_z", "color_a", "color_b", "parent_ids",
                                                "daughter_ids")]),
    "particles": ([("particle_id", P), ("pdg_id", P), ("mass", P), ("energy", R("energy_from_p_m"))]
                  + [(c, P) for c in ("charge", "vx", "vy", "vz", "time", "px", "py", "pz", "perigee_d0",
                                      "perigee_z0", "vertex_primary", "parent_id", "primary", "generator_status",
                                      "simulator_status", "color_a", "color_b", "parent_ids", "daughter_ids",
                                      "endpoint_x", "endpoint_y", "endpoint_z", "endpoint_px", "endpoint_py",
                                      "endpoint_pz")]),
    "tracker_simhits": [(c, P) for c in ("true_x", "true_y", "true_z", "true_time", "tpx", "tpy", "tpz", "tE", "dE",
                                         "particle_id", "hit_index", "detector", "volume_id", "layer_id",
                                         "surface_id")],
}
OPTIONAL = {"particles": {"generator_status", "simulator_status", "color_a", "color_b", "parent_ids", "daughter_ids",
                          "endpoint_x", "endpoint_y", "endpoint_z", "endpoint_px", "endpoint_py", "endpoint_pz"}}
CANONICAL_ORDER = {
    "calo_cells": "cells of an event ordered by cell key (volume, iy, ix), ascending",
    "calo_clusters": "cell_ids of a cluster ordered by cell key (volume, iy, ix), ascending",
}
USES_GEOMETRY = {"calo_cells", "tracker_hits"}
# float columns with few distinct values: dictionary pages instead of byte-stream-split
DICTIONARY_FLOATS = {"mass", "charge", "goodness_of_pid"}

NOTES = {
    "cell_key_delta": "calorimeter cell ids in ascending key order; key = (cell_id & 0xFFFFFFFF) << 32 | "
                      "(iy ^ 0x8000) << 16 | (ix ^ 0x8000) with ix = bits 32-47 and iy = bits 48-63 of cell_id; the "
                      "first entry of a list is a key, every other the step from its left neighbour.",
    "__resid": "int32: bit pattern of the standard value minus bit pattern of the prediction named in "
               "reduced_codec, modulo 2**32.",
}


def spec(rounding: bool = True) -> dict:
    """{object: [(column, codec tuple)]}. rounding=False: every float stored exactly (study only: such tables are
    stamped with another schema_version, see convert_reduced.schema_version_of)."""
    out = {}
    for obj, cols in _BASE.items():
        rnd = ROUNDING.get(obj, {}) if rounding else {}
        out[obj] = [(c, rnd.get(c, codec)) for c, codec in cols]
        unknown = set(rnd) - {c for c, _ in cols}
        if unknown:
            raise RuntimeError(f"{obj}: rounding names unknown columns {sorted(unknown)}")
    return out


SPEC = spec()


def bound_of(obj: str, column: str, table_spec=None):
    """("exact",) | ("rel", bound) | ("abs", bound) of a column in the decoded table."""
    codec = dict(table_spec or SPEC[obj])[column]
    if codec[0] == "round_rel":
        return ("rel", 2.0 ** -(codec[1] + 1))
    if codec[0] == "round_abs":
        return ("abs", 2.0 ** (codec[1] - 1))
    if codec[0] == "residual" and codec[1].startswith("hit_angle:"):
        return ("abs", ANGLE_BOUND)
    return ("exact",)
