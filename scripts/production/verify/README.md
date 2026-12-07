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

r10 table fixes (decisions 5a-5c, D15, D16): `inventory` requires zero-padded event ranges (`vlib.shard_name`);
`schema` requires the footer keys `schema_version` and `table`; `tracker_columns` checks the Release 1 detector code
of every hit and `hit_index`; `tracker_surfaces` checks the version's geometry table with chunk 0; the released
endpoint fails if the dropped source goodnessOfPID is not 0.

r10 extension (2026-12-06, Daniel's decision 6): `extension_checks.py`, `selftest_extension.py` and the
`extension-block` subcommand of `chunk_verify.py`. PU0 v23 releases 1,000 runs, of which runs 0-7 are paired with v22
(P4-P7). The other runs are accepted block by block (8 runs, 10,240 events): `v23_control.py extension-block <record>
--campaign hard_scatter --block k` runs the frozen verifier and binds the report (launch digest, verifier digests,
the accepted chunk manifests' shard bytes, the Release 1 tables of the reference manifest, the reference block's
summary). Block 0 (runs 0-7) is the reference; block 1 must be accepted before a later run is dispatched; a failing
block stops dispatch. Events 1,000,000 and above have no Release 1 tables: those blocks are accepted by the
population tests alone, and the report says so.
