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
podman-hpc load -i /global/cfs/cdirs/m4958/usr/danieltm/ColliderML/images/colliderml_reco_20261106.tar      # reco tables
podman-hpc migrate localhost/colliderml/reco:20261106

export PY=/global/homes/d/danieltm/.conda/envs/collider-env/bin/python    # Python 3.11 with pyarrow, pyyaml, numpy, uproot, awkward
C="$PY scripts/production/v23_control.py"
```

The freeze compares the image ids with the spec. Pandora needs a scratch folder that you can write to: `work_root` in
`configs_production/*/ttbar/v23/pandora_reco_config.yaml`. Change it on a branch before the pilot if you are not `danieltm`.

## 2. Pilot

A PU0 pilot has 16 runs, the size of the first two acceptance blocks. A PU200 pilot has the 2 runs of one chunk. Either
takes about two hours. Nothing is written outside `R`.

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
2. Hash them (two node-hours, in a job). The commands are below.
3. Create the staging tree: `$PY scripts/production/prepare_v23.py --production`.
4. Write the authorization file. `$R/DECISIONS.md` is the record of the decisions. The person named in it reads it and confirms its sha256.

```bash
R=/global/cfs/cdirs/m4958/data/ColliderML/staging/simulation/v23_run; mkdir $R
for K in inputs reference; do
  $PY scripts/production/v23_manifest.py hash --kind $K --spec configs_production/v23_launch_spec.yaml --journal $R/$K.journal
  $PY scripts/production/v23_manifest.py seal --kind $K --spec configs_production/v23_launch_spec.yaml --journal $R/$K.journal \
      --out $R/${K}_manifest.json
done
$PY scripts/production/prepare_v23.py --production
$PY scripts/production/prepare_v23.py --authorization $R/authorization.json --by "NAME" --decision $R/DECISIONS.md
$C freeze configs_production/v23_launch_spec.yaml --out $R/launch_record.json \
    --authorization $R/authorization.json --authorization-sha256 SHA256 \
    --input-manifest $R/inputs_manifest.json --reference-manifest $R/reference_manifest.json
export COLLIDERML_LAUNCH_DIGEST=DIGEST        # printed by the freeze; every command below reads it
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
- After a login node restart or a crash: repeat the command on any login node, after checking that no other driver
  runs. Finished units are kept. The new driver waits for waves that still run.

## 5. Recovery

The driver retries a failed unit once. A unit that fails twice is set aside and the others go on. The driver stops and
prints the reason after three such units, a failed P5 check (the tracking sample against the reference) or a failed
block. `status` lists what is not accepted, and why:

```bash
$C status $R/launch_record.json --campaign hard_scatter --stage pandora_reco
```

| What you see | What to do |
|---|---|
| `stale_lock`, `interrupted` | repeat the driver command: it first clears the locks of ended jobs |
| the same unit failed twice | read its log, fix the cause, run the unit by name (below), repeat the driver command |
| `mismatch` | the unit was made by other code, another config or image: find out why before replacing it |
| P5 or a block failed | a physics decision: read the report in `<version>/verification/`. `--retry-gates` checks it again. The same holds for a check whose node went down |
| an accepted output is damaged | replace the unit by name (below) |

Run one unit by name (here chunk 5), inside an allocation of one node and with the driver stopped.
`COLLIDERML_REPLACE_ACCEPTED` names the unit: it may then run although it is accepted or has failed twice. Set it for
this one command only.

```bash
export COLLIDERML_APPROVED_SHA=$(git rev-parse HEAD) COLLIDERML_CAMPAIGN=hard_scatter
export COLLIDERML_LAUNCH_RECORD=$R/launch_record.json COLLIDERML_AUTHORIZATION_SHA256=SHA256     # empty for a pilot
COLLIDERML_REPLACE_ACCEPTED=5 srun -N1 -n1 -c256 bash scripts/cli/run_runs_interactive.sh CONFIG.yaml --units 5
```

`CONFIG.yaml` is the stage config named in the launch spec. The verification and the block of a replaced chunk are no
longer valid, and the driver repeats them. Replacing a run also makes its later stages invalid: replace those in order.

### Correcting a check during the production

If a verification check itself is wrong, the correction is a new commit, so it needs a new launch record. The new record
can continue the old one: the data made under the old record stay accepted, and every check runs again (P5,
verification, blocks, final checks). The freeze allows this only if the commits differ in checks, control code, tests and
documents, and if the configs, images and inputs are the same.

Use a second checkout next to the first one (same parent folder), and do not touch the first checkout. `R` is the old run
folder, `R2` a new one. The old driver can run until the freeze has finished.

```bash
cp $R/*_manifest.json $R2/                     # and $R2/DECISIONS.md, with the decision on this correction
$PY scripts/production/prepare_v23.py --authorization $R2/authorization.json --by "NAME" --decision $R2/DECISIONS.md \
    --continues $R/launch_record.json --continues-digest OLD_DIGEST
$C freeze ...                                  # as in section 3, with the files of R2
touch $R/STOP                                  # wait until the old driver has ended
setsid nohup $PY scripts/production/run_v23.py $R2/launch_record.json --launch-digest NEW_DIGEST \
    --campaign hard_scatter > $R2/hard_scatter.log 2>&1 &
```

The new driver does not start work while the old driver or its jobs exist. Use `R2`, its digest and the second checkout
in every later command, the release included. The old chunk reports are kept in `<version>/verification/attempts/`. The
P5 and block reports are replaced.

## 6. Release

When the driver reports a complete campaign, in a job of one node:

```bash
V=/global/cfs/cdirs/m4958/data/ColliderML/staging/simulation/hard_scatter/ttbar/v23; L=$R/launch_record.json
cp $R/DATA_CARD.md $V/README.md; mkdir $V/configs; cp configs_production/hard_scatter/ttbar/v23/*.yaml $V/configs/
$C rehash $L --campaign hard_scatter                       # the inputs still have the frozen checksums
$PY scripts/production/finalize_version.py configs_production/hard_scatter/ttbar/v23/package_parquet_config.yaml \
    --approved-sha $(git rev-parse HEAD) --launch-record $L --campaign hard_scatter --decision $R/DECISIONS.md
$C release inventory $L --campaign hard_scatter --manifest $R/hard_scatter_manifest.json --decision $R/DECISIONS.md
```

`finalize_version.py` checks every condition again and marks the version as final. Nothing can be written to it
afterwards. The inventory lists the files with their sha256 and prints the digest of that list.

Publishing needs a separate approval. It moves the version into the public tree:

```bash
P=/global/cfs/cdirs/m4958/data/ColliderML/simulation
$C release preflight $L --campaign hard_scatter --published-root $P
$C release publish $L --campaign hard_scatter --published-root $P --manifest $R/hard_scatter_manifest.json \
    --manifest-digest MANIFEST_DIGEST
$C release verify-bytes $L --campaign hard_scatter --published-root $P --remote-listing LISTING.json
```

`LISTING.json` maps the path of each file on the web portal to the sha256 of a download.
