# Running the v23 production

How to produce ttbar v23 on Perlmutter, from a clean checkout to a release that can be published. The same commands
run a pilot. `docs/PRODUCTION_WORKFLOW.md` has the background on the stages and their failure modes.

```
Geant4 files (Release 1)
  -> digitization      tracker digitisation and tracking       one unit = one run
  -> pandora_reco      calorimeter digitisation and Pandora    one unit = one run
  -> reco_tables       calorimeter, PFO and truth tables       one unit = one run
  -> package_parquet   the published files                     one unit = one chunk of events
  -> verify            independent checks of every chunk
  -> block             acceptance of 8 runs together (PU0)
  -> final checks, finalize, publish
```

| | PU0 (`hard_scatter`) | PU200 (`full_pileup`) |
|---|---|---|
| Runs x events | 1,000 x 1,280 | 1,563 x 64 (the last chunk stops at event 99,999) |
| Chunks x events | 1,280 x 1,000 | 1,000 x 100 |
| Node-hours | about 80 | about 190 |
| Time on two 4-node jobs | about 11 hours | about 1 day |

Everything that defines the production is in `configs_production/v23_launch_spec.yaml` and the configs it names. The
freeze copies it into a launch record with a digest. Every later command checks that the code, configs, images and
inputs are still those of the record, and refuses otherwise.

## 1. Set up

On a login node:

```bash
git clone -b release/v23 https://github.com/OpenDataDetector/ColliderML-Production.git
cd ColliderML-Production
podman-hpc pull ghcr.io/opendatadetector/sw:pr-9
podman-hpc pull ghcr.io/opendatadetector/colliderml-reco:20261210

PY=/global/homes/d/danieltm/.conda/envs/collider-env/bin/python    # Python 3.11 with pyarrow, pyyaml, numpy, uproot, awkward
C="$PY scripts/production/v23_control.py"
```

The freeze compares the image ids with the spec.

## 2. Pilot

A pilot has the size of the first two acceptance blocks (PU0: 16 runs) or of one chunk (PU200: 2 runs). It takes about
two hours. Nothing is written outside `R`.

```bash
R=/global/cfs/cdirs/m4958/usr/$USER/v23_pilot          # a new folder, outside the checkout
$PY scripts/production/prepare_v23.py --pilot $R --campaign hard_scatter
$C freeze $R/launch_spec.yaml --out $R/launch_record.json        # in a job; prints the digest
setsid nohup $PY scripts/production/run_v23.py $R/launch_record.json --launch-digest DIGEST \
    --campaign hard_scatter --allocations 1 > $R/run.log 2>&1 &
```

The pilot passed when `run.log` ends with `all units accepted and the final checks pass`.

## 3. Freeze the production

1. Make the inputs and reference tables read-only. The freeze refuses writable ones.
2. Hash them: `v23_manifest.py seal --kind inputs` and `--kind reference` (two node-hours, in a job).
3. Create the staging tree: `$PY scripts/production/prepare_v23.py --production`.
4. Write the authorization file. The person named in it reads it and confirms its sha256.

```bash
R=/global/cfs/cdirs/m4958/data/ColliderML/staging/simulation/v23_run; mkdir $R
$PY scripts/production/prepare_v23.py --authorization $R/authorization.json --by "NAME" --decision DECISIONS.md
$C freeze configs_production/v23_launch_spec.yaml --out $R/launch_record.json \
    --authorization $R/authorization.json --authorization-sha256 SHA256 \
    --input-manifest inputs_manifest.json --reference-manifest reference_manifest.json
```

After the freeze, do not change the checkout: a modified or new file in it stops every job.

## 4. Run

```bash
setsid nohup $PY scripts/production/run_v23.py $R/launch_record.json --launch-digest DIGEST \
    --campaign hard_scatter > $R/hard_scatter.log 2>&1 &
```

The driver runs on a login node and requests its own allocations: two interactive jobs of 4 nodes for 4 hours, renewed
until the campaign is complete (`--allocations`, `--nodes`, `--time`, `--qos`). It starts with the runs of the tracking
sample and stops there if their tracking differs from the reference. Then come the first two blocks. All other runs
start only after both blocks are accepted.

- Progress: `hard_scatter.log`, one line per finished wave and a summary every 10 minutes.
- Logs of a wave: `$R/logs/`. Logs of a unit: `<version>/logs/interactive/`.
- Stop: `touch $R/STOP`. Running waves finish first. Remove the file and repeat the command to continue.
- After a login node restart or a crash: repeat the command. Finished units are kept.

## 5. Recovery

The driver retries a failed unit once. After a second failure, a failed P5 check (the tracking sample against the
reference) or a failed block it stops and prints the reason. `status` lists what is not accepted, and why:

```bash
export COLLIDERML_LAUNCH_DIGEST=DIGEST
$C status $R/launch_record.json --campaign hard_scatter --stage pandora_reco
```

| What you see | What to do |
|---|---|
| `stale_lock`, `interrupted` | repeat the driver command: it first clears the locks of ended jobs |
| the same unit failed twice | read its log, fix the cause, run the unit by name (below), repeat the driver command |
| `mismatch` | the unit was made by other code, another config or image: find out why before replacing it |
| a block failed | a physics decision. Nothing else runs until it is resolved |
| an accepted output is damaged | replace the unit by name (below) |

Run one unit by name (here chunk 5), inside an allocation of one node. `COLLIDERML_REPLACE_ACCEPTED` names the unit: it
may then run although it is accepted or has failed twice.

```bash
export COLLIDERML_APPROVED_SHA=$(git rev-parse HEAD) COLLIDERML_CAMPAIGN=hard_scatter COLLIDERML_REPLACE_ACCEPTED=5
export COLLIDERML_LAUNCH_RECORD=$R/launch_record.json COLLIDERML_AUTHORIZATION_SHA256=SHA256     # empty for a pilot
srun -N1 -n1 -c256 bash scripts/cli/run_runs_interactive.sh CONFIG.yaml --units 5
```

`CONFIG.yaml` is the stage config named in the launch spec. The verification and the block of a replaced chunk are no
longer valid, and the driver repeats them. Replacing a run also makes its later stages invalid: replace those in order.

## 6. Release

When the driver reports a complete campaign:

1. `$C rehash $R/launch_record.json --campaign hard_scatter`: the inputs still have the frozen checksums (in a job).
2. `finalize_version.py`: checks every condition again, then marks the version as final. Nothing can be written to it
   afterwards.
3. `$C release inventory`, then `$C release publish`. Publishing needs a separate approval. The inventory is the list
   of files with their sha256.

`$PY scripts/production/finalize_version.py --help` and `$C release --help` list the arguments.
