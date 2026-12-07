# v23 verifier

Independent checks for the ttbar v23 candidates (VERIFICATION_PLAN_v3_1 Part II, PILOT_PLAN_v3 section 5).
pyarrow, numpy, scipy (assignment only) and uproot (vertex ntuple reader only); no import of production
writers, converters or packagers.

| File | Content |
|---|---|
| `vlib.py` | loaders (packaged `parquet/<group>/<object>` or native `<run>/<object>` layout), `Result` |
| `checks.py` | inventory, event_identity, schema, links, pfo_track_kinematics, shared_hits, track_numeric, time_units, vertices_content, identity, provenance_records |
| `tracking_metrics.py` | independent hit vote; efficiency, fake, duplicate per (pT, abs(eta)) bin; paired run-stratified event bootstrap; P4-P6 gates |
| `vertex_bench.py` | vertex benchmark scorer (fixed 0.1 mm z gate, maximum-cardinality assignment, disjoint categories), resolution and pulls, bounds-driven gates, native-run scorer reading the ROOT ntuple |
| `contracts.py`, `contracts/` | field contracts (draft until frozen), `MANIFEST.json` with sha256 per contract |
| `selftest.py` | builds clean fixtures, applies named mutations, known-answer tests; the gate before judging real data |
| `run_checks.py` | runs the structural checks on a candidate and writes a result file |
| `released_endpoint.py` | E1: P11 on the released tables (tracks, hit membership vs tracksummary, PFO edges and payload, cluster cells, calo cells, resources), both Pandora layouts; `mutation_suite` on released relations |
| `chunk_verify.py` | E4: per-chunk verifier over the chunk's own shards and run-local intersections; per-chunk summaries; release-wide `reduce`; frozen production tracking bound (P5 rule per campaign: PU0 signed rule, PU200 no significant loss); `tracking-release`, the full-release P5 check after production; `--workers` reads runs in parallel processes (same result) |
| `selftest_chunks.py` | self-test cases for chunk_verify (window arithmetic, multi-run fixture chunk, mutations, reduce) |
| `extension_checks.py` | acceptance of released runs without a v22 pair, by blocks of runs (`chunk_verify.py extension-block`, settings from the launch record's `extension_acceptance`): per-event summary of the packaged tables, population tests against the reference block, tracking paired event by event with Release 1; one statistic (signed sum of ratios of per-event sums, variance over events), pass rule abs(z) <= z_crit with a two-sided Bonferroni bound over blocks x tests; injected faults for demonstrations (never binding) |
| `selftest_extension.py` | synthetic release with Release 1 tables; clean blocks pass, every injected or built-in fault fails its result |

Self-test (login node, about 1 min):

    cd scripts/production/verify && ~/.conda/envs/collider-env/bin/python selftest.py <work dir> <report.json>

Pass = every clean case passes with 0 skipped, every mutation fails its named check, every known answer
matches. Result files: expected/examined/failed/skipped per check; pass = examined == expected, failed == 0,
skipped == 0.

r7 (2026-11-29): copied from `testbed/reruns_2026-11-18/verify` (unchanged there) and changed in `tracking_metrics.py` (rule `no_significant_loss`, binned P6 table in info), `chunk_verify.py` (per-campaign P5 rule, `tracking-release`, `--workers`) and `selftest_chunks.py` (6 new cases). Self-test: 169 cases pass.

r8 (2026-11-29): moved under version control at `scripts/production/verify` (the production spec's `verifier_dir`,
relative to the repository root; an authorized freeze requires every digested file to be tracked and equal to the
authorization's `verifier_digests`). Changes for the Codex r7 findings: `tracking-release` takes its population
from the frozen launch record (`--launch-record`, no directory or size arguments) and refuses a record with unit
ranges, fewer runs than the release, the same directory or tables on both sides, equal counts in every event, another
rule or another verifier (C1); P5 counts and input sha256 come from one explicit native file list read once
(`read_native_arm`, C2); each run's local event ids are range- and completeness-checked before the merge, run 1562
clipped to entries 0-31 (C3); the full-release check fails on any P4, P6 or P7 failure outside the D2 fake-rate bins.
Self-test: 185 cases pass (also `tests/unit/test_v23_verifier.py`).

r10 (2026-12-06, Daniel's decisions 5a to 5c): `inventory` requires the zero-padded event range
(`events0000000-0000999`, `vlib.EVENT_DIGITS` = 7 = the packager's `event_digits`) in the name of every shard named
after the release, produced or carried; only a carried shard read under its parent's own prefix keeps its name.
`schema` requires the footer keys `schema_version` (the contract's, `contracts.SCHEMA_VERSION`) and `table` on
every shard, with one named exception, `vlib.FOOTER_EXEMPT_CARRIED`: the carried PU0 truth/particles, which are
links to the v21 files (stated in `contracts/particles_pu0.json`, key `carried`); any other carried object without
the footer fails. New check `tracker_columns` (detector equal to the Release 1 code of the hit's volume_id,
`hit_index` 0..n-1 per particle in true_time order), mandatory in the chunk coverage when a tracker table is among the objects. `identity` takes
`recoded=checks.V23_RECODED_VS_V22` for the comparison of v23 native tables with v22: the `detector` column of
tracker_hits and tracker_simhits is named, and checked on both sides (v22 codes in the reference, Release 1
codes in the candidate), every other column must be identical. Contracts regenerated (notes, `schema_version`).
D15 (2026-12-06): `pfos.goodness_of_pid` is dropped (Pandora sets no such quantity; 0 for every PFO in v22). The
pfos contract no longer has the field and names it under `dropped_columns`; `schema` fails a shard that holds it or
whose footer key `dropped_columns` does not name it; `identity` takes `dropped=checks.V23_DROPPED_VS_V22` (the column
must be absent from the candidate and 0 in the reference); the released endpoint fails if the source goodnessOfPID
is not 0.

D16 (2026-12-06): the six tracker_hits angle columns are dropped (ATLAS dump features, not defined for ODD hits):
out of the tracker_hits contract and named under its `dropped_columns`; `tracker_columns` no longer reads them;
`V23_DROPPED_VS_V22` names them for a comparison of packaged tables, `V23_NATIVE_DROPPED_VS_V22` (goodness_of_pid
only) is for per-run tables, where the image still writes the six columns as 0. New contract `tracker_surfaces`
and check `tracker_surfaces` for the version's geometry table (`geometry/tracker_surfaces/`, one file): footer,
unique surface key, Release 1 detector code, orthonormal right-handed frame, positive thickness, pitch and cell
counts, every surface of the chunk's tracker hits and simhits present, no cluster larger than its surface. It runs
with chunk 0. Self-test: 219 cases pass; 23 digested verifier files.
r10 extension (2026-12-06, Daniel's decision 6): `extension_checks.py`, `selftest_extension.py` and the
`extension-block` subcommand of `chunk_verify.py`. PU0 v23 releases 1,000 runs, of which runs 0-7 are paired with v22
(P4-P7). The other runs are accepted block by block (8 runs, 10,240 events): `v23_control.py extension-block <record>
--campaign hard_scatter --block k` runs the frozen verifier and binds the report (launch digest, verifier digests,
the accepted chunk manifests' shard bytes, the Release 1 tables of the reference manifest, the reference block's
summary). Block 0 (runs 0-7) is the reference; block 1 must be accepted before a later run is dispatched; a failing
block stops dispatch. Events 1,000,000 and above have no Release 1 tables: those blocks are accepted by the
population tests alone, and the report says so.
