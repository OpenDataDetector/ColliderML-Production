"""Generate the v23 ttbar configs (PU0 hard_scatter, PU200 full_pileup) from the v20/v22 ones.

v23 = v22 rerun from the tracking stage with (Daniel, 2026-11-21):
  * ACTS seed finder at the detector field (3 T) and seed-finder minPt 0.65 GeV
    (testbed/v23_plan/README.md sections 5, 5b); seed-finder sigmaScattering per campaign (Daniel 2026-11-29,
    PRODUCTION_PLAN_v5): PU0 7.5 (option B, the 2 T scattering window at 3 T; PU0 P5 passes, r5 and r6), PU200 5
    (option B lost 0.7-3.6% in every conclusive PU200 bin, r6; PU200 P5 at 5 accepted as no significant loss);
  * the digitisation seed string of the version each run replaces (D2):
    PU0 runs 0-7 and PU200 runs 0-15 from v20, PU200 runs 16-1562 from v22; PU0 runs 8-999 (no earlier
    version) use the formula of runs 0-7;
  * PU0 extension (Daniel 2026-12-06, decisions 4a and 11a): all 1,000 Release 1 PU0 runs (1,280,000 events,
    1,280 chunks of 1,000). Runs 8-999 have no v21/v22 parent, so truth/particles and truth/generator_particles
    are produced for every PU0 run by the reco_tables stage (truth_tables: convert_particles_full.py on the Geant4
    file and the run's ACTS particles). On run 0 the produced tables equal the v21 and v22 ones in every column
    (testbed/v23_plan/r10/extension/PLAN.md), so runs 0-7 follow the same path and nothing is carried;
  * AMVF primary vertexing, packaged as reco/vertices;
  * packaging: rows sorted by event_id (D3), n_shared_hits from hit_ids,
    Release 1 detector codes for the tracker volumes, tracker_simhits.hit_index filled, pfos.goodness_of_pid and
    the six tracker_hits angle columns dropped, one geometry table per version (geometry/tracker_surfaces),
    schema_version in every footer, zero-padded shard names (Daniel 2026-12-06),
    generator_particles and vertices packaged, PU200 1000 chunks of 100 (events 0-99,999);
  * a provenance record per run and stage, commit must be on a pushed branch,
    .git_commit_success written by the packaging stage only;
  * Pandora in the published optimised reco image colliderml-reco:20261127 (Daniel 2026-11-27);
  * the per-event reset of the CLHEP RandGauss cache in DDCaloDigi (reset_randgauss_per_event, Daniel 2026-11-29);
  * all outputs under data/ColliderML/staging/simulation (VERIFICATION_PLAN_v3_1 II.0);
    publication is a later, separate rename.
Job sizing, images, events, threads and every other physics setting are copied from the parent.

Usage:
  python make_v23_configs.py                        # print what would be written
  python make_v23_configs.py --apply                # write configs_production/*/ttbar/v23/
  python make_v23_configs.py --apply --base DIR --dest DIR2
        # pilot copies: every input/output base dir set to DIR, files written under DIR2
        # (DIR2/<campaign>/ttbar/v23/*.yaml); nothing else differs from the production configs.
Run scripts/cli/verify_config_intent.py on every output afterwards.
"""
import argparse
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
C = REPO / "configs_production"
PUB = "/global/cfs/cdirs/m4958/data/ColliderML/simulation"
ST = "/global/cfs/cdirs/m4958/data/ColliderML/staging/simulation"

# (source, destination, kind)
JOBS = [
    ("hard_scatter/ttbar/v20/digitization_config.yaml", "hard_scatter/ttbar/v23/digitization_config.yaml", "tracking"),
    ("hard_scatter/ttbar/v22/pandora_reco_config.yaml", "hard_scatter/ttbar/v23/pandora_reco_config.yaml", "pandora"),
    ("hard_scatter/ttbar/v22/reco_tables_config.yaml", "hard_scatter/ttbar/v23/reco_tables_config.yaml", "reco_tables"),
    ("hard_scatter/ttbar/v20/package_parquet_config.yaml", "hard_scatter/ttbar/v23/package_parquet_config.yaml", "package"),
    ("full_pileup/ttbar/v22/digitization_config.yaml", "full_pileup/ttbar/v23/digitization_config.yaml", "tracking"),
    ("full_pileup/ttbar/v22/pandora_reco_config.yaml", "full_pileup/ttbar/v23/pandora_reco_config.yaml", "pandora"),
    ("full_pileup/ttbar/v22/reco_tables_config.yaml", "full_pileup/ttbar/v23/reco_tables_config.yaml", "reco_tables"),
    ("full_pileup/ttbar/v22/package_parquet_config.yaml", "full_pileup/ttbar/v23/package_parquet_config.yaml", "package"),
]

# PU0 extension: number of Release 1 hard_scatter ttbar runs (1,280 events each) and of release chunks (1,000 events)
PU0_RUNS = 1000
PU0_RUN_SIZE = 1280
PU0_RELEASE = PU0_RUNS * PU0_RUN_SIZE
PU0_CHUNK = 1000
PU0_CHUNKS = (PU0_RELEASE + PU0_CHUNK - 1) // PU0_CHUNK

SEED_REPLAY = {
    # runs 0-7: the v20 string (D2). Runs 8-999 were never digitised after Release 1; they take the same formula,
    # so that the eight reference runs and the others are one population (one rule, no boundary at run 8).
    "hard_scatter": [((0, PU0_RUNS - 1), "ttbar_v20_run{run}")],
    "full_pileup": [((0, 15), "ttbar_v20_run{run}"), ((16, 1562), "ttbar_v22_run{run}")],
}

# seed-finder sigmaScattering per campaign (Daniel 2026-11-29, PRODUCTION_PLAN_v5 section 2)
SIGMA_SCATTERING = {"hard_scatter": 7.5, "full_pileup": 5.0}
SIGMA_COMMENT = {
    "hard_scatter": "# seeding option B (Daniel 2026-11-29): 5 x 3/2, the 2 T scattering window at 3 T;",
    "full_pileup": "# PU200 (Daniel 2026-11-29): 5 as in v22; 7.5 lost 0.7-3.6% in every PU200 bin (r6);",
}

HEADER = (
    "# ttbar v23 ({pu}): v22 chain rerun from the tracking stage. Seed finder at the detector field\n"
    "# (3 T, seed minPt 0.65 GeV, sigmaScattering {sigma:g}; v20-v22 and Release 1 seeded at the ACTS default 2 T), historical\n"
    "# digitisation seeds, AMVF vertices, shared-hit counts, rows sorted by event_id.\n"
    "# Generated by scripts/production/make_v23_configs.py from {src}.\n"
)

PROVENANCE = {
    "tracking": (
        "provenance:                   # per-run record, scripts/cli/run_provenance.py (via run_stage)\n"
        "  record: true\n"
        "  require_pushed_commit: true  # refuse to run from a dirty tree or an unpushed commit\n"
        "  require_approved_sha: true   # HEAD must equal $COLLIDERML_APPROVED_SHA (set by the launcher)\n"
        "  approved_remote: https://github.com/OpenDataDetector/ColliderML-Production\n"
        "  approved_ref: origin/release/v23\n"
        "  commit_marker: false         # .git_commit_success is written by package_parquet only\n"
        "  inputs: [edm4hep.root]\n"
        "  outputs: [digi_provenance.json, timing.csv, sim_with_tracks.root, measurements.root, particles.root,\n"
        "            tracksummary_ambi.root, tracksummary_truth.root, performance_vertexing.root,\n"
        "            'tracker_hits/*.parquet', 'tracker_simhits/*.parquet', 'particles/*.parquet',\n"
        "            'tracks/*.parquet', 'truth_tracks/*.parquet', vertex_track_links.csv,\n"
        "            tracker_surfaces.csv]\n"
        "  container_json: digi_provenance.json   # field and seed read-back written inside the container\n"
    ),
    "pandora": (
        "provenance:\n"
        "  record: true\n"
        "  require_pushed_commit: true\n"
        "  require_approved_sha: true   # HEAD must equal $COLLIDERML_APPROVED_SHA (set by the launcher)\n"
        "  approved_remote: https://github.com/OpenDataDetector/ColliderML-Production\n"
        "  approved_ref: origin/release/v23\n"
        "  commit_marker: false\n"
        "  inputs: [sim_with_tracks.root]\n"
        "  outputs: [pandora_slices.json, 'reco_parts/reco_part_*.root|reco_edm4hep.root']\n"
        "  image_files: [/opt/k4ODD/k4ODD/options/PandoraSettingsCLD.xml,\n"
        "                /opt/k4ODD/k4ODD/options/PandoraLikelihoodData9EBin_zuds200.xml]\n"
        "  container_json: pandora_slices.json    # source entries and return code of every slice attempt\n"
    ),
    "reco_tables": (
        "provenance:\n"
        "  record: true\n"
        "  require_pushed_commit: true\n"
        "  require_approved_sha: true   # HEAD must equal $COLLIDERML_APPROVED_SHA (set by the launcher)\n"
        "  approved_remote: https://github.com/OpenDataDetector/ColliderML-Production\n"
        "  approved_ref: origin/release/v23\n"
        "  commit_marker: false\n"
        "  inputs: ['reco_parts/reco_part_*.root|reco_edm4hep.root', edm4hep.root]\n"
        "  outputs: ['calo_cells/*.parquet', 'calo_clusters/*.parquet', 'pfos/*.parquet']\n"
    ),
    "package": (
        "provenance:\n"
        "  record: true\n"
        "  require_pushed_commit: true\n"
        "  require_approved_sha: true   # HEAD must equal $COLLIDERML_APPROVED_SHA (set by the launcher)\n"
        "  approved_remote: https://github.com/OpenDataDetector/ColliderML-Production\n"
        "  approved_ref: origin/release/v23\n"
        "  commit_marker: false         # .git_commit_success: scripts/production/finalize_version.py after all chunks\n"
        "  container_json: 'provenance/package_parquet/chunk{unit}_inputs.json'   # files read and written by the chunk\n"
    ),
}

# PU0 reco_tables: the truth tables of the run and their provenance (inputs and outputs of the stage)
PU0_TRUTH_TABLES = (
    "truth_tables:                 # Daniel 2026-12-06: PU0 truth is produced for every run (runs 8-999 have no v21/v22 parent)\n"
    "  particles_full: true        # every MCParticle -> <run>/particles_full, published as truth/particles\n"
    "  generator_particles: hard_scatter   # generator history of the hard scatter -> truth/generator_particles\n"
    "  native_particles: particles # perigee_d0/z0 and vertex_primary from the run's ACTS particles and particles.root\n"
)
PU0_RECO_TABLES_PROVENANCE = (
    "  inputs: ['reco_parts/reco_part_*.root|reco_edm4hep.root', edm4hep.root, 'particles/*.parquet', particles.root]\n"
    "  outputs: ['calo_cells/*.parquet', 'calo_clusters/*.parquet', 'pfos/*.parquet',\n"
    "            'particles_full/*.parquet', 'generator_particles/*.parquet']\n"
)

TRACKING_EXTRA = (
    "seeding_bfield_tesla: 3.0     # ACTS seed finder field = ODD solenoid (v22 and earlier: ACTS default 2 T)\n"
    "seeding_require_detector_match: true   # fail unless the detector field reads back 3 T within 1e-3 T\n"
    "seed_min_pt_gev: 0.65         # seed-finder minPt (v23_plan README 5b: recovers the high-pT seeding loss at 3 T)\n"
    "seed_sigma_scattering: {sigma:<7}{sigma_comment}\n"
    "                              # read back from the seed finder into digi_provenance.json, bound by the launch record\n"
    "vertexing: true               # AMVF on the ambiguity-resolved tracks -> performance_vertexing.root -> reco/vertices\n"
    "vertexing_write_track_info: true\n"
    "vertexing_track_links: true      # vertex -> track_id and AMVF weight (VertexTrackLinkWriter, v23 sim image)\n"
    "output_tracker_surfaces: true    # tracker_surfaces.csv (frame, thickness, pitch, cells per surface): source of geometry/tracker_surfaces\n"
    "digitization_seed_replay_required: true\n"
    "digitization_seed_replay:     # D2: the seed string each run had in the version v23 replaces\n"
    "{replay}"
)


SCHEMA_VERSION = "colliderml-release2-v23.1"   # = postprocessing/utils/tracker_tables.SCHEMA_VERSION


V1_TRUTH = "/global/cfs/cdirs/m4958/data/ColliderML/simulation/full_pileup/ttbar/v1/parquet/truth/particles"


def sub_once(pattern, repl, text, name):
    new, n = re.subn(pattern, repl, text, flags=re.M)
    if n != 1:
        sys.exit(f"{name}: pattern {pattern!r} matched {n} times, expected 1")
    return new


# Tracking and packaging image (Daniel, 2026-12-06): built by the CI of OpenDataDetector/sw from PR 9 (on top of PR 8,
# the sw:pr-8 base of the pilot). Its acts package carries two patches: the EDM4hep covariance order fix (D13b: the
# track covariance is written in the EDM4hep parameter order, so Pandora's sigma(p)/p cut reads var(omega);
# testbed/v23_plan/r10/actscov/RECORD.md) and VertexTrackLinkWriter (module colliderml_vertex_links, source in
# image/vertex_track_links/). x86_64 manifest digest sha256:5c6068955d9fd76920dfa9e5b84f0dada0f2b0d639d1c6068d0106086445e868, image id 6187af94...
# The tag pr-9 can move (new commits, the aarch64 build): the launch record binds the full image id and the digest.
# Tracking outputs equal those of colliderml-sim:20261207 (testbed/v23_plan/r10/swimage/RECORD.md).
# The archive is a save of the pulled image (same id).
SIM_IMAGE = "ghcr.io/opendatadetector/sw:pr-9"
SIM_TARBALL = "/global/cfs/cdirs/m4958/usr/danieltm/ColliderML/images/sw_pr9_20261207.tar"
# Pandora (Daniel, 2026-11-27): the optimised Pandora build, published as
# ghcr.io/opendatadetector/colliderml-reco:20261127 (manifest digest
# sha256:8ff91c13f21353ff04ee6924427a61dd3df523afa06b652072f7420efea24dd9, image id a61ba905..., ECAL gap
# correction off, image/colliderml-reco/), equal to reco:20261106 on 1,817 validation events
# (image/colliderml-reco/validation/RESULTS.md), about 22 s per PU200 event instead of about 15 min. There is no
# archive of this build: the image is taken from the podman-hpc store; the launch record binds its full id and
# the registry digest. Simulation inputs and ddsim are unchanged.
PANDORA_IMAGE = "ghcr.io/opendatadetector/colliderml-reco:20261127"


def build(src, dst, kind, base):
    s = (C / src).read_text()
    # Drop every full-line comment of the parent (they describe v20/v22 runs, chunk counts and
    # dates that are wrong for v23); inline comments on settings are kept.
    body = re.sub(r"^[ \t]*#.*\n", "", s, flags=re.M)
    campaign = src.split("/")[0]
    pu = "PU0" if campaign == "hard_scatter" else "PU200"
    t = HEADER.format(pu=pu, src=src, sigma=SIGMA_SCATTERING[campaign]) + body
    t = sub_once(r'^version: "v2[02]"$', 'version: "v23"', t, dst)
    if kind in ("tracking", "package"):
        t = sub_once(r'^(\s*)container: "ghcr.io/opendatadetector/sw:pr-8"$', lambda m: f'{m.group(1)}container: "{SIM_IMAGE}"', t, dst)
        t = sub_once(r'^(\s*)container_tarball: ".*sw_pr8_image.tar"$', lambda m: f'{m.group(1)}container_tarball: "{SIM_TARBALL}"', t, dst)
    if kind == "pandora":
        t = sub_once(r'^(\s*)container: "localhost/colliderml/reco:20261106"$', lambda m: f'{m.group(1)}container: "{PANDORA_IMAGE}"', t, dst)
        t = sub_once(r'^\s*container_tarball: ".*colliderml_reco_20261106.tar"\n', '', t, dst)   # no archive of this build
        # Daniel 2026-12-06 (D13a): enable the Pandora track cut sigma(p)/p < 0.15. Valid only with the sim image that
        # writes the EDM4hep covariance in EDM4hep order (sw:pr-9); with the earlier image the cut
        # reads var(phi). Study: testbed/v23_plan/r10/trackcut/REPORT.md; fix and checks: r10/actscov/RECORD.md.
        t = sub_once(r"^max_track_sigma_pop: 999 .*$", "max_track_sigma_pop: 0.15      # sigma(p)/p < 0.15 (Daniel 2026-12-06, D13a; testbed/v23_plan/r10/trackcut/REPORT.md).\n"
                     "                               # Needs the EDM4hep-order covariance of sw:pr-9 (r10/actscov, r10/swimage)", t, dst)
        if re.search(r"^reset_randgauss_per_event:", t, re.M):
            sys.exit(f"{dst}: reset_randgauss_per_event already present")
        t = t.rstrip("\n") + (
            "\nreset_randgauss_per_event: true   # Daniel 2026-11-29: k4run gets K4ODD_RESET_RANDGAUSS_PER_EVENT=1, so each\n"
            "                                  # event's calo response is independent of its predecessors (the image\n"
            "                                  # tests the variable's presence only; testbed/v23_plan/r6)\n")
    if campaign == "hard_scatter" and kind in ("tracking", "pandora", "reco_tables"):
        t = sub_once(r"^(\s*)n_runs: 8\b.*$", lambda m: m.group(1) + f"n_runs: {PU0_RUNS}                 # all Release 1 PU0 runs "
                     "(Daniel 2026-12-06)", t, dst)
    if campaign == "hard_scatter" and kind == "reco_tables":
        if re.search(r"^truth_tables:", t, re.M):
            sys.exit(f"{dst}: truth_tables already present")
        t = t.rstrip("\n") + "\n" + PU0_TRUTH_TABLES
    for key in ("output_base_dir", "input_base_dir"):
        t = re.sub(rf'^(\s*){key}: "(?:{re.escape(ST)}|{re.escape(PUB)})".*$',
                   lambda m: f'{m.group(1)}{key}: "{base}"', t, flags=re.M)
    for old in (ST, PUB):
        if old != base and f'"{old}"' in t:
            sys.exit(f"{dst}: base path {old} left in config")
    if kind == "tracking":
        if re.search(r"^(seeding_bfield_tesla|seed_min_pt_gev|seed_sigma_scattering|vertexing|digitization_seed_replay):", t, re.M):
            sys.exit(f"{dst}: a v23 tracking key is already present")
        replay = "".join(
            f"  - {{runs: [{lo}, {hi}], seed_string: \"{tpl}\"}}\n" for (lo, hi), tpl in SEED_REPLAY[campaign]
        )
        extra = TRACKING_EXTRA.format(replay=replay, sigma=repr(SIGMA_SCATTERING[campaign]),
                                      sigma_comment=SIGMA_COMMENT[campaign]).rstrip("\n")
        t = sub_once(r"^(reco: true)$", lambda m: m.group(1) + "\n" + extra, t, dst)
        if campaign == "full_pileup":   # frozen production geometry: 143 nodes x 11 runs, one wave
            t = sub_once(r"^(\s*)runs_per_node: 16\b.*$", lambda m: m.group(1) + "runs_per_node: 11", t, dst)
    if kind == "package":
        # run_stage resolves the version dir (config snapshot, provenance, marker) from
        # common.output_base_dir; without it the site default (the published tree) is used.
        t = sub_once(r"^(common:\n(?:  .*\n)*?)(?=\S|\n)", lambda m: m.group(1) + f'  output_base_dir: "{base}"   # = output_base_dir below (run_stage version dir)\n', t, dst)
        if campaign == "full_pileup":
            t = sub_once(r"^(\s*)n_runs: 1001\b.*$",
                         lambda m: m.group(1) + "n_runs: 1000                 # chunks: events 0-99 ... 99900-99999 (100,000 events)",
                         t, dst)
        gen_note = ("# per-run tables written by reco_tables (truth_tables)" if campaign == "hard_scatter"
                    else "# per-run tables linked from v22 (unchanged)")
        t = sub_once(r"^(\s*- pfos\b.*)$",
                     lambda m: m.group(1)
                     + f"\n  - generator_particles        {gen_note}"
                     + "\n  - vertices                   # AMVF, from performance_vertexing.root", t, dst)
        if campaign == "hard_scatter":
            t = sub_once(r"^(\s*)n_runs: 11\b.*$",
                         lambda m: m.group(1) + f"n_runs: {PU0_CHUNKS}                 # chunks: events 0-999 ... "
                         f"{PU0_RELEASE - PU0_CHUNK}-{PU0_RELEASE - 1} ({PU0_RELEASE:,} events)", t, dst)
            t = sub_once(r"^(\s*- vertices\b.*)$",
                         lambda m: m.group(1) + "\n  - particles_full             # every MCParticle, published as "
                         "truth/particles (written per run by reco_tables)", t, dst)
        release = PU0_RELEASE if campaign == "hard_scatter" else 100000
        t = t.rstrip("\n") + (
            f"\nrelease_events: {release}         # chunks are cut from the release, not the run dirs\n"
            "sort_by_event_id: true         # D3: outer rows strictly ascending in event_id\n"
            "vertex_links: true             # reco/vertices track_ids, track_weights, truth_interaction(_dz)\n"
            "drop_columns:                  # P-D3: no time measurement in the geometric digitisation\n"
            "  tracker_hits: [time, var_time,   # true times: truth/tracker_simhits true_time\n"
            "                 local_eta, local_phi, global_eta, global_phi, eta_angle, phi_angle]\n"
            "                                   # D16 (Daniel 2026-12-06): ATLAS dump features, not defined for ODD hits\n"
            "  pfos: [goodness_of_pid]          # D15 (Daniel 2026-12-06): Pandora sets no such quantity (0 in v22);\n"
            "                                   # per-run tables written before that date still hold the column\n"
            "shared_hits_from_hit_ids: true # n_shared_hits recomputed per event from hit_ids (ACTS leaves it 0)\n"
            "tracker_detector_codes: true   # Daniel 2026-12-06 (5a): Release 1 detector code per tracker volume (0-8)\n"
            "fill_hit_index: true           # 5b: tracker_simhits.hit_index = order of a particle's simhits in true_time\n"
            "tracker_surfaces: true         # D16: geometry/tracker_surfaces, one table per version, from run 0's tracker_surfaces.csv\n"
            f"schema_version: \"{SCHEMA_VERSION}\"   # 5c: footer keys schema_version, table, column_notes\n"
            "event_digits: 7                # 5c: zero-padded shard names (events0000000-0000999; PU0 ids reach 1,279,999)\n"
        )
        if campaign == "full_pileup":
            # D8 (Daniel 2026-11-28): truth/particles is produced, not carried: the Release 1 rows unchanged plus
            # the MCParticles the Release 1 float32-tie join dropped (utils/truth_completion.py)
            t = sub_once(r"^(\s*- vertices\b.*)$",
                         lambda m: m.group(1) + "\n  - particles_completed        # D8: Release 1 truth/particles + dropped rows", t, dst)
            t += ("truth_completion:              # D8: base of particles_completed (Release 1, read-only)\n"
                  f"  base_dir: \"{V1_TRUTH}\"\n")
    prov = PROVENANCE[kind]
    if campaign == "hard_scatter" and kind == "reco_tables":
        a = ("  inputs: ['reco_parts/reco_part_*.root|reco_edm4hep.root', edm4hep.root]\n"
             "  outputs: ['calo_cells/*.parquet', 'calo_clusters/*.parquet', 'pfos/*.parquet']\n")
        if prov.count(a) != 1:
            sys.exit("reco_tables provenance block changed: update PU0_RECO_TABLES_PROVENANCE")
        prov = prov.replace(a, PU0_RECO_TABLES_PROVENANCE)
    return t.rstrip("\n") + "\n\n" + prov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--base", default=ST, help="input/output base dir (default: staging)")
    ap.add_argument("--dest", default=str(C), help="where to write <campaign>/ttbar/v23/*.yaml")
    a = ap.parse_args()
    real = os.path.realpath(a.base)
    if real == PUB or real.startswith(PUB + "/"):
        sys.exit(f"refusing base {a.base}: v23 is produced in staging or a pilot area, never in the published tree")
    dest = Path(a.dest)
    for src, dst, kind in JOBS:
        t = build(src, dst, kind, a.base)
        out = dest / dst
        if out.exists():
            sys.exit(f"refusing to overwrite {out}")
        print(f"{'write' if a.apply else 'would write'} {out}  (from {src})")
        if a.apply:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(t)


if __name__ == "__main__":
    main()
