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

Self-test (login node, about 1 min):

    ~/.conda/envs/collider-env/bin/python selftest.py <work dir> <report.json>

Pass = every clean case passes with 0 skipped, every mutation fails its named check, every known answer
matches. Result files: expected/examined/failed/skipped per check; pass = examined == expected, failed == 0,
skipped == 0.

r7 (2026-11-29): copied from `testbed/reruns_2026-11-18/verify` (unchanged there) and changed in `tracking_metrics.py` (rule `no_significant_loss`, binned P6 table in info), `chunk_verify.py` (per-campaign P5 rule, `tracking-release`, `--workers`) and `selftest_chunks.py` (6 new cases). Self-test: 169 cases pass.
