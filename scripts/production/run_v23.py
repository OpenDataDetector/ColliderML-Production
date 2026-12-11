#!/usr/bin/env python3
"""Run one campaign of a frozen launch record from the first run to the last check: docs/V23_RUNBOOK.md.

  python scripts/production/run_v23.py LAUNCH.json --launch-digest D --campaign hard_scatter [--allocations 2]

Run it on a login node, detached. It requests the allocations itself (and the next one when one ends), gives every
free node the next wave of units, and goes through the gates in order: tracking sample, P5, reference block, first
block, all other runs, final checks. Every wave repeats the controller's checks on its node before it writes
(v23_control.py unit-check / verify-chunk / extension-block), so this script decides only what runs where.
A unit that fails twice is set aside and the rest goes on; three such units, a failed P5 or a failed block stop it:
running waves finish, the reason is printed, exit 1. A node whose whole wave failed gets no more work. Units of a lost
node or allocation do not count as failed; they wait until their locks are cleared, at the latest when Slurm has ended that job.
To stop it by hand: touch STOP next to the launch record. Start it again with the same command to continue; after a
failed P5 or block, only with --retry-gates (the decision to check it again)."""
import argparse
import datetime
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v23_control as vc  # noqa: E402

P5, BLOCK, FINAL = "p5", "block", "final"
MAX_ERRORS = 100            # polls in a row without Slurm or the file system before the driver gives up, two hours
LOST_LIMIT_S = 1800         # a unit whose job is gone and whose lock cannot be cleared needs the operator
WAVE_LIMIT_MIN = 150        # a wave that hangs is ended by Slurm; the longest one takes under an hour
ORDER = [P5, BLOCK, vc.VERIFY, "package_parquet", "reco_tables", "pandora_reco", "digitization"]   # downstream first
# units per node and wave, and the minutes an allocation must still have when the wave starts
WAVES = {"hard_scatter": {"digitization": (16, 45), "pandora_reco": (8, 30), "reco_tables": (16, 30),
                          "package_parquet": (21, 20), vc.VERIFY: (13, 25), BLOCK: (5, 20), P5: (1, 15), FINAL: (1, 30)},
         "full_pileup": {"digitization": (11, 45), "pandora_reco": (1, 20), "reco_tables": (16, 30),
                         "package_parquet": (11, 25), vc.VERIFY: (14, 45), P5: (1, 30), FINAL: (1, 60)}}

# minutes after which a wave with at most two units left (a slow file) shares its node with one more wave; the usual waves
# are shorter. Memory: the largest wave used 308 GB of 500 (2026-12-10), two units of it at most 77 GB
SLOW_AFTER = {"hard_scatter": {"digitization": 25, "pandora_reco": 18, "reco_tables": 20, "package_parquet": 12, vc.VERIFY: 16}}


def say(*x):
    print(datetime.datetime.now().strftime("%F %T"), *x, flush=True)


class Campaign:
    """What is finished, what may run now, and the command of a wave."""

    def __init__(self, rec: dict, record: Path, cname: str):
        self.rec, self.record, self.cname = rec, record, cname
        self.cr, self.ea = vc.camp(rec, cname), vc.ext_settings(rec, cname)
        self.units = {s: vc.units_of(self.cr, s) for s in vc.STAGES}
        self.units[vc.VERIFY] = self.units["package_parquet"]
        self.units[BLOCK] = list(range(vc.ext_n_blocks(self.cr, self.ea))) if self.ea else []
        self.sample = set(rec["frozen_tracking_sample"][cname])
        self.units[P5] = [0]
        self.vdir = Path(self.cr.get("verification_dir") or Path(self.cr["version_dir"]) / "verification")
        self.done, self.flying = {s: set() for s in self.units}, {s: set() for s in self.units}
        self.aside = {}         # (stage, unit) -> why it needs a decision
        self.gates_first = False        # --retry-gates: nothing else is allowed to run until they pass

    def finished(self, stage: str, u: int, jobs=None) -> bool:
        if stage == P5:
            return not vc.tracking_bound_problems(self.rec, self.cname, self.vdir / "tracking_bound.json")
        if stage == BLOCK:
            return not self.incomplete(u).exists() and not vc.extension_block_problems(self.rec, self.cname, u, None, jobs)
        if stage == vc.VERIFY:
            return vc.verification_current(self.rec, self.cr, u, jobs)[0] is True
        st = vc.unit_state(self.rec, self.cr, stage, u, jobs)
        if st["state"] in ("mismatch", "replacement_incomplete") or (st["state"] != "accepted" and st["n_failed"] >= 2):
            self.aside[stage, u] = f"{st['state']} {st.get('why', '')}"
        return st["state"] == "accepted"

    def nearly_done(self, w: dict, jobs) -> bool:
        """Only reads: finished() would also set units aside, which waits for the end of the wave."""
        ok = [self.finished(w["stage"], u, jobs) if w["stage"] == vc.VERIFY else
              vc.unit_state(self.rec, self.cr, w["stage"], u, jobs)["state"] == "accepted" for u in w["units"]]
        return ok.count(False) <= 2

    def locked(self, stage: str, u: int, jobs) -> bool:
        return stage in vc.STAGES and vc.unit_state(self.rec, self.cr, stage, u, jobs)["state"] in (
            "running", "stale_lock", "lock_undecided")

    def scan(self):
        jobs = vc.live_jobs()
        if jobs is None:
            raise SystemExit("Slurm does not answer: start again later")
        with ThreadPoolExecutor(16) as ex:
            for s in vc.STAGES + [P5, vc.VERIFY, BLOCK, BLOCK]:     # twice: the other blocks need the reference block
                us = [u for u in self.units[s] if self.inputs_done(s, u)]
                self.done[s] = {u for u, ok in zip(us, ex.map(lambda u: self.finished(s, u, jobs), us)) if ok}

    def gate(self, stage: str, u: int) -> Path:
        """Written before a P5 or block check starts, removed when it has passed: what is left needs a decision."""
        return self.record.parent / f"gate_{self.cname}_{stage}_{u}"

    def incomplete(self, u: int) -> Path:
        return vc.ext_paths(self.cr, u)[0].with_suffix(".incomplete")

    def close_gates(self):
        for s in (P5, BLOCK):
            for u in self.done[s]:
                self.gate(s, u).unlink(missing_ok=True)

    def failed_gates(self, stage=None, ended=()) -> list:
        """P5 and block checks that failed, were killed or lost their node: only the operator repeats them.
        ended: units of the stage whose wave is over, still counted as running."""
        flying = {s: self.flying[s] - set(ended if s == stage else ()) for s in (P5, BLOCK)}
        out = {f"{s} {u}" for s in (P5, BLOCK) for u in self.units[s] if u not in flying[s]
               and (self.gate(s, u).exists() or (s == BLOCK and self.incomplete(u).exists()))}
        tb = self.vdir / "tracking_bound.json"
        if not flying[P5] and tb.exists() and not self.finished(P5, 0) and not self.earlier_pass(tb):
            out.add("p5 0")
        return sorted(out | set(vc.ext_stopped(self.cr) if self.ea else []))

    def earlier_pass(self, f: Path) -> bool:
        """A passing report of a record this one continues: made again, like a missing one."""
        try:
            d = json.loads(f.read_text())
            return d.get("all_pass") is True and not vc.result_invariant_problems(d) and \
                d["meta"]["launch_digest"] in [x["digest"] for x in self.rec.get("continues") or []]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False

    def runs_open(self) -> set:
        if not self.done[P5]:
            return self.sample
        if self.ea and not {self.ea["reference_block"], self.ea["first_block"]} <= self.done[BLOCK]:
            return self.sample | vc.ext_early_runs(self.cr, self.ea)
        return set(self.units["digitization"])

    def inputs_done(self, stage: str, u: int) -> bool:
        d = self.done
        if stage == "package_parquet":
            return vc._contributing_runs(self.cr, u) <= d["reco_tables"]
        if stage == vc.VERIFY:          # chunk 0 writes the geometry table every chunk is checked against
            return {0, u} <= d["package_parquet"]
        if stage == BLOCK:
            return set(vc.ext_chunks(self.cr, self.ea, u)) <= d[vc.VERIFY] \
                and (u == self.ea["reference_block"] or self.ea["reference_block"] in d[BLOCK])
        up = {"pandora_reco": "digitization", "reco_tables": "pandora_reco"}.get(stage)
        return self.sample <= d["digitization"] if stage == P5 else up is None or u in d[up]

    def ready(self, stage: str) -> list:
        opened = self.runs_open() if stage in vc.STAGES else None      # later stages too: a continued campaign has their inputs
        runs = (lambda u: vc._contributing_runs(self.cr, u)) if stage == "package_parquet" else (lambda u: {u})
        return [u for u in self.units[stage] if u not in self.done[stage] and u not in self.flying[stage]
                and (stage, u) not in self.aside and (opened is None or runs(u) <= opened) and self.inputs_done(stage, u)]

    def complete(self) -> bool:
        return all(set(self.units[s]) <= self.done[s] for s in self.units)

    def next_wave(self) -> tuple | None:
        """The most downstream full wave; a partial one only when no stage has a full one (the node would idle)."""
        self.gates_first = self.gates_first and bool(self.failed_gates() or self.flying[P5] or self.flying[BLOCK])
        # verification too: a continued campaign needs new chunk reports before it can repeat a block
        ready = {s: self.ready(s) if not self.gates_first or s in (P5, BLOCK, vc.VERIFY) else [] for s in ORDER}
        for full in (True, False):
            for s in ORDER:
                n = WAVES[self.cname].get(s, (1, 0))[0]
                if ready[s] and (len(ready[s]) >= n or not full):
                    return s, ready[s][:n]
        return None

    def command(self, stage: str, us: list) -> list:
        ctl = [sys.executable, str(vc.REPO / "scripts/production/v23_control.py")]
        ver = [sys.executable, "-B", str(Path(self.rec["verifier"]["dir"]) / "chunk_verify.py")]
        rec, camp = str(self.record), ["--campaign", self.cname]
        if stage in vc.STAGES:
            return ["bash", str(vc.REPO / "scripts/cli/run_runs_interactive.sh"), self.cr["stages"][stage]["config"],
                    "--units", ",".join(map(str, us))]
        if stage == P5:
            return ver + ["tracking-bound", *camp, "--ref-version-dir", self.rec["tracking_reference"][self.cname]["version_dir"],
                          "--cand-version-dir", self.cr["version_dir"], "--run-size", str(self.cr["run_size"]), "--launch-record", rec,
                          "--launch-digest", self.rec["digest"], "--workers", "8", "--out", str(self.vdir / "tracking_bound.json")]
        if stage == FINAL:
            steps = [ctl + ["audit", rec, *camp, "--stage", s] for s in vc.STAGES]
            steps += [ver + ["reduce", "--summaries", f"{self.vdir}/chunk*.summary.json", "--release-events",
                             str(self.cr["release_events"]), "--chunk-size", str(self.cr["chunk_size"]), "--pileup-mu",
                             "0" if self.cname == "hard_scatter" else "200", "--out", f"{self.vdir}/release_reductions.json"],
                      ver + ["tracking-release", *camp, "--launch-record", rec, "--launch-digest", self.rec["digest"],
                             "--workers", "16", "--out", f"{self.vdir}/tracking_release.json"]]
            return ["bash", "-c", "set -e\n" + "\n".join(" ".join(f"'{x}'" for x in s) for s in steps)]
        one = (["verify-chunk", rec, *camp, "--tmpdir", "/tmp", "--chunk"] if stage == vc.VERIFY
               else ["extension-block", rec, *camp, "--workers", "11", "--block"])
        return ["bash", "-c", 'n=$1; shift; printf "%s\\n" "${@:1:n}" | xargs -P "$n" -I{} "${@:n+1}" {}', "_",
                str(len(us)), *map(str, us), *ctl, *one]


class Allocations:
    """The Slurm jobs of this campaign. A job has the name of its reservation in the ledger, which starts with
    v23-<campaign>-<record digest>. self.refused: since when there is no job and no request was granted."""

    def __init__(self, rec, cname, a, logs):
        self.rec, self.a, self.logs = rec, a, logs
        self.name, self.request, self.retry_at, self.refused = f"v23-{cname}-{rec['digest'][:8]}", None, 0.0, 0.0
        self.names = {}         # reservation -> job id, as squeue lists them
        self.earlier = tuple(f"v23-{cname}-{x['digest'][:8]}." for x in rec.get("continues") or [])
        self.earlier_jobs = False       # jobs of a record this one continues still exist
        self.over = ""          # the budget has no room for another allocation

    def ledger(self, kind: str, resv: str, **k):
        vc._ledger_append(self.rec, {"kind": kind, "reservation": resv, "utc": datetime.datetime.utcnow().isoformat() + "Z", **k})

    def reserve(self, hours: float) -> str | None:
        """Budget check and reservation under the ledger's lock, shared by the drivers of both campaigns."""
        with open(Path(self.rec["budget"]["ledger"]).with_suffix(".lock"), "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            ok, rep = vc.budget(self.rec, self.a.nodes * hours, verbose=False)
            if not ok:
                self.over = f"budget: {rep['total']} node-hours with another allocation > cap {rep['cap']}"
                return None
            resv = f"{self.name}.{datetime.datetime.utcnow():%Y%m%dT%H%M%S%f}"
            self.ledger("reservation", resv, nodes=self.a.nodes, time_limit_h=hours)
        return resv

    def settle(self):
        """Reservations of an earlier driver without a job id: bound to the jobs Slurm knows under this name, or released."""
        mine = [e for e in vc._ledger_entries(self.rec) if e["reservation"].startswith(self.name + ".")]
        closed = {e["reservation"] for e in mine if e["kind"] != "reservation"}
        if self.jobs() is None:
            raise SystemExit("Slurm does not answer: start again later")
        for e in mine:
            if e["reservation"] in closed:
                continue
            if e["reservation"] in self.names:
                self.ledger("submitted", e["reservation"], job_id=self.names[e["reservation"]])
                continue
            t = datetime.datetime.fromisoformat(e["utc"].rstrip("Z"))
            r = subprocess.run(["sacct", "-X", "-n", "-P", "--name", e["reservation"], "-S", str((t - datetime.timedelta(days=1)).date()),
                                "-o", "JobID"], capture_output=True, text=True, timeout=300, check=True)
            if r.stdout.split():
                self.ledger("submitted", e["reservation"], job_id=r.stdout.split()[0])
            elif datetime.datetime.utcnow() - t > datetime.timedelta(minutes=15):      # younger: charged in full until known
                self.ledger("released", e["reservation"])

    def jobs(self) -> dict | None:
        """{job id: (state, minutes left, [nodes])}; None when Slurm does not answer."""
        try:
            return self._jobs()
        except (OSError, subprocess.TimeoutExpired, ValueError):
            return None

    def _jobs(self) -> dict | None:
        r = subprocess.run(["squeue", "-h", "-u", os.environ["USER"], "-o", "%i|%T|%L|%N|%j"],
                           capture_output=True, text=True, timeout=120)
        if r.returncode:
            return None
        out = {}
        self.earlier_jobs = bool(self.earlier) and any(x.split("|", 4)[4].startswith(self.earlier) for x in r.stdout.splitlines())
        for line in r.stdout.splitlines():
            jid, state, left, nodes, name = line.split("|", 4)
            if not name.startswith(self.name + "."):
                continue
            self.names[name] = jid
            d, hms = left.split("-") if "-" in left else ("0", left)
            p = [int(x) for x in hms.split(":")] if re.fullmatch(r"[\d:]+", hms) else [0]
            p = [0] * (3 - len(p)) + p
            hosts = subprocess.run(["scontrol", "show", "hostnames", nodes], capture_output=True, text=True, timeout=120).stdout.split() \
                if state == "RUNNING" else []
            out[jid] = (state, int(d) * 1440 + p[0] * 60 + p[1], hosts)
        return out

    def cancel(self):
        for j in self.jobs() or {}:
            subprocess.run(["scancel", j], timeout=120)

    def busy(self) -> bool:
        """Steps of an earlier driver still run, jobs of a continued record exist, or Slurm did not say: no node may
        be given work yet."""
        jobs = self.jobs()
        if jobs is None or self.earlier_jobs:
            return True
        try:        # not squeue -s: it leaves out steps started with --overlap, which the waves are
            out = [subprocess.run(["scontrol", "show", "step", j], capture_output=True, text=True, timeout=120, check=True).stdout
                   for j, v in jobs.items() if v[0] == "RUNNING"]
        except (OSError, subprocess.SubprocessError):
            return True
        return any(re.search(r"StepId=\d+\.\d+ ", x) for x in out)

    def want(self, jobs: dict):
        """One more allocation if fewer than --allocations exist (called when units wait for a node)."""
        if self.request is not None:
            p, log, resv = self.request
            if p.poll() is None:
                return
            self.request = None
            m = re.search(r"Granted job allocation (\d+)", log.read_text())
            if m:
                self.refused = 0.0
                self.ledger("submitted", resv, job_id=m[1])
                say(f"allocation {m[1]}: {self.a.nodes} nodes, {self.a.time}")
            else:
                self.refused = self.refused or time.time()
                self.ledger("released", resv)
                say("no allocation, asking again in 5 minutes:", log.read_text().strip()[-200:])
                self.retry_at = time.time() + 300
            return
        if self.over or len(jobs) >= self.a.allocations or time.time() < self.retry_at:
            return
        try:
            resv = self.reserve(vc.parse_time_limit(self.a.time))
        except (OSError, subprocess.TimeoutExpired) as e:       # sacct or the file system did not answer
            say("no budget check, asking again in 5 minutes:", e)
            self.refused = self.refused or time.time()
            self.retry_at = time.time() + 300
            return
        if resv is None:
            say(self.over, "- the running allocations are used to their end")
            return
        log = self.logs / f"salloc_{datetime.datetime.now():%m%dT%H%M%S}.log"
        cmd = ["salloc", "--no-shell", "-A", self.a.account, "-C", "cpu", "-q", self.a.qos, "-N", str(self.a.nodes),
               "-t", self.a.time, "-J", resv]
        self.request = (subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         start_new_session=True), log, resv)


def run(c: Campaign, al: Allocations, logs: Path, poll_s: float = 15) -> int:
    env = {**os.environ, "COLLIDERML_APPROVED_SHA": c.rec["approved_sha"], "COLLIDERML_CAMPAIGN": c.cname,
           "COLLIDERML_LAUNCH_RECORD": str(c.record), vc.DIGEST_ENV: c.rec["digest"],
           vc.AUTH_SHA_ENV: c.rec.get("authorization_sha256") or ""}
    env.pop("COLLIDERML_REPLACE_ACCEPTED", None)        # a decision on one unit, never for the waves of a campaign
    control = [sys.executable, str(vc.REPO / "scripts/production/v23_control.py"), "reconcile", str(c.record),
               "--campaign", c.cname, "--apply"]
    stop_file, waves, fails, bad, stop, final, told = c.record.parent / "STOP", [], {}, set(), None, None, 0.0
    lost, errors = {}, 0        # (stage, unit) -> job whose end decides on the unit's lock

    def reconcile(log, on=()):
        try:
            subprocess.run([*on, *control], env=env, stdout=open(log, "a"), stderr=subprocess.STDOUT, timeout=900)
        except subprocess.TimeoutExpired:
            say("reconcile did not end in 15 minutes")          # the locks say what it did

    def end_wave(w, jobs):
        """Read what a finished wave left; changes nothing in the driver until everything was read."""
        stage, us, rc = w["stage"], w["units"], w["p"].returncode
        if stage == FINAL:
            return set(), rc, set()
        gone = w["job"] not in jobs
        if rc and not gone and stage in vc.STAGES:      # locks of killed units: decided on their node, while the job lives
            reconcile(w["log"], ["srun", f"--jobid={w['job']}", "-N1", "-n1", "-w", w["node"], "--overlap", "-t", "15"])
        live = vc.live_jobs()
        if live is None:
            raise OSError("Slurm does not answer")
        ok = {u for u in us if c.finished(stage, u, live)}
        return ok, rc, {u for u in set(us) - ok if gone or c.locked(stage, u, live)}

    def step() -> int | None:
        nonlocal stop, final, told
        jobs = al.jobs()
        if jobs is None:
            raise OSError("squeue does not answer")
        if any(v[0] == "RUNNING" for v in jobs.values()):       # a pending request is not a grant
            al.refused = 0.0
        for w in [w for w in waves if w["p"].poll() is not None]:
            stage, us = w["stage"], w["units"]
            ok, rc, held = end_wave(w, jobs)
            gates = []
            if stage in (P5, BLOCK):        # decided before the wave is forgotten: an error here repeats this, not the check
                c.done[stage] |= ok
                c.close_gates()
                gates = c.failed_gates(stage, us)
            waves.remove(w)
            c.flying.get(stage, set()).difference_update(us)
            if stage == FINAL:
                final = rc
                stop = None if rc == 0 else f"a final check failed, see {w['log']}"
                continue
            c.done[stage] |= ok
            say(f"{stage} {us[0]}..{us[-1]} on {w['node']}: {len(ok)} of {len(us)} done in {(time.time() - w['t0']) / 60:.0f} min")
            if not ok or held:
                bad.add((w["job"], w["node"]))
            if gates:
                stop = f"failed: {gates}, see {w['log']}"
                continue
            for u in set(us) - ok:
                if u in held:
                    lost[stage, u] = (w["job"], time.time())
                    c.flying[stage].add(u)
                    continue
                fails[stage, u] = fails.get((stage, u), 0) + 1
                if fails[stage, u] >= 2:
                    c.aside.setdefault((stage, u), f"failed twice, see {w['log']}")
        if lost:
            live = vc.live_jobs()
            if any(j not in jobs for j, _ in lost.values()):
                reconcile(logs / "reconcile.log")
            for (stage, u), (j, t0) in list(lost.items()):
                if live is not None and (j not in jobs or stage in vc.STAGES) and not c.locked(stage, u, live):
                    del lost[stage, u]
                    c.flying[stage].discard(u)
                    if c.finished(stage, u, live):
                        c.done[stage].add(u)
                    say(f"{stage} {u} is free again: {'accepted' if u in c.done[stage] else 'it runs again'}")
                elif j in jobs:
                    lost[stage, u] = (j, time.time())           # the clock starts when the job is gone
                elif time.time() - t0 > LOST_LIMIT_S:
                    c.aside[stage, u] = f"still locked after its job ended (see {logs}/reconcile.log and {vc.prov_dir(c.cr, stage, u)[0]})"
                    del lost[stage, u]
        if len(c.aside) >= 3:
            stop = stop or f"three units need a decision: {c.aside}"
        if stop_file.exists():
            stop = f"{stop_file} exists"
        if stop and not waves:
            say("STOPPED:", stop)
            return 1
        if final == 0:
            say("all units accepted and the final checks pass; next: runbook, Release")
            return 0
        used = [w["node"] for w in waves]
        slow = [w for w in waves if not stop and used.count(w["node"]) == 1
                and time.time() - w["t0"] > 60 * SLOW_AFTER.get(c.cname, {}).get(w["stage"], float("inf"))]
        live = vc.live_jobs() if slow else None
        shared = {w["node"] for w in slow if live is not None and c.nearly_done(w, live)}
        used = set(used) - shared
        free = [(left, j, n) for j, (state, left, nodes) in jobs.items() for n in nodes if n not in used and (j, n) not in bad]
        waiting = False
        if not stop and not c.gates_first and c.failed_gates():     # read from disk before anything starts, whatever happened before
            stop = f"failed: {c.failed_gates()}"
            if not waves:
                return None             # the next poll prints the reason and ends
        while not stop:
            nxt = (FINAL, [0]) if c.complete() and not waves else c.next_wave()
            if nxt is None:
                if not waves and not lost:
                    stop = f"nothing more can run; units that need a decision: {c.aside or 'none'}"
                break
            stage, us = nxt
            fit = sorted((x for x in free if x[0] >= WAVES[c.cname][stage][1] and not (x[2] in shared and stage in (P5, BLOCK, FINAL))),
                         key=lambda x: (x[2] in shared, x))         # an empty node first
            if not fit:
                waiting = True
                break
            free.remove(fit[0])
            _, j, node = fit[0]
            for u in us if stage in (P5, BLOCK) else []:
                c.gate(stage, u).touch()
            log = logs / f"{stage}_{us[0]}-{us[-1]}_{datetime.datetime.now():%m%dT%H%M%S}.log"
            p = subprocess.Popen(["srun", f"--jobid={j}", "-N1", "-n1", "-c256", "-w", node, "--overlap",
                                  "-t", str(WAVE_LIMIT_MIN), *c.command(stage, us)],
                                 env=env, cwd=vc.REPO, stdin=subprocess.DEVNULL, stdout=open(log, "w"),
                                 stderr=subprocess.STDOUT, start_new_session=True)
            waves.append({"p": p, "stage": stage, "units": us, "node": node, "job": j, "log": log, "t0": time.time()})
            c.flying.setdefault(stage, set()).update(us)
            if stage == FINAL:
                break
        if not stop and (waiting or al.request is not None):
            al.want(jobs)
            if not jobs and (al.over or (al.refused and time.time() - al.refused > 7200)):
                stop = al.over or "no allocation was granted for two hours"
            if not waves and len(jobs) >= al.a.allocations and {(j, n) for j, v in jobs.items() for n in v[2]} <= bad and \
                    all(v[0] == "RUNNING" for v in jobs.values()):
                stop = "every node failed a wave"
        if time.time() - told > 600:
            told = time.time()
            say("  ".join(f"{s} {len(c.done[s])}/{len(c.units[s])}" for s in reversed(ORDER) if c.units[s]),
                f" waves {len(waves)}, nodes free {len(free)}", *([f" set aside: {c.aside}"] if c.aside else []))
        return None

    while True:
        try:
            rc, errors = step(), 0
            if rc is not None:
                return rc
        except (OSError, ValueError, subprocess.SubprocessError) as e:      # Slurm or the file system, usually for a moment
            errors += 1
            say(f"error {errors} of {MAX_ERRORS} in a row, trying again in a minute: {e!r}")
            if errors >= MAX_ERRORS:            # running waves go on; a restart takes them over
                raise
            time.sleep(60)
        time.sleep(poll_s)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("record", type=Path)
    ap.add_argument("--launch-digest", required=True)
    ap.add_argument("--campaign", required=True, choices=sorted(WAVES))
    ap.add_argument("--allocations", type=int, default=2, help="Slurm jobs held at the same time (default 2)")
    ap.add_argument("--nodes", type=int, default=4)
    ap.add_argument("--time", default="04:00:00")
    ap.add_argument("--qos", default="interactive")
    ap.add_argument("--account", default="m4958")
    ap.add_argument("--retry-gates", action="store_true", help="check a failed P5 or block again")
    a = ap.parse_args(argv)
    a.record = a.record.resolve()
    os.environ[vc.DIGEST_ENV] = a.launch_digest
    rec = vc.load_record(a.record, a.launch_digest)
    v = Path(vc.camp(rec, a.campaign)["version_dir"])
    probs = vc.record_pin_problems(rec, a.record, a.launch_digest) + vc.check(rec, images=False)
    probs += [f"{v / m} exists: the version is frozen or finalized" for m in (vc.rp.FREEZE, vc.rp.MARKER) if (v / m).exists()]
    if probs:
        print("\n".join(probs))
        return 1
    logs = a.record.parent / "logs"
    logs.mkdir(exist_ok=True)
    ledgers = [rec["budget"]["ledger"], *(rec["budget"].get("earlier_ledgers") or [])]
    locks = [open(Path(x).with_suffix(f".{a.campaign}.lock"), "a") for x in ledgers]        # held to the end
    try:
        for lock in locks:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        print(f"another driver runs this campaign, or this is not a login node ({e})")
        return 1
    c, al = Campaign(rec, a.record, a.campaign), Allocations(rec, a.campaign, a, logs)
    t0 = time.time()
    while al.busy():
        if time.time() - t0 > 60 * WAVE_LIMIT_MIN:
            print("the steps of an earlier driver did not end, or Slurm does not answer: start again later")
            return 1
        say("waiting for the steps of an earlier driver to end, or for Slurm to answer")
        time.sleep(30)
    al.settle()
    vc.reconcile(rec, a.campaign, True, False)
    jobs, live = al.jobs() or {}, vc.live_jobs()
    if any(c.locked(s, u, live) for s in vc.STAGES for u in c.units[s]):        # e.g. a login node that went down
        for j, (_, _, nodes) in jobs.items():
            for n in nodes:
                subprocess.run(["srun", f"--jobid={j}", "-N1", "-n1", "-w", n, "--overlap", "-t", "15", sys.executable,
                                str(vc.REPO / "scripts/production/v23_control.py"), "reconcile", str(a.record),
                                "--campaign", a.campaign, "--apply"], timeout=1200)
    c.scan()
    c.close_gates()
    gates = c.failed_gates()
    if gates and not a.retry_gates:
        print(f"failed: {', '.join(gates)}. This needs a decision (runbook, Recovery); --retry-gates checks again")
        al.cancel()
        return 1
    c.gates_first = bool(gates)
    say(f"start: {a.campaign}, record {rec['digest'][:12]}, {sum(map(len, c.done.values()))} of "
        f"{sum(map(len, c.units.values()))} units done")
    rc = run(c, al, logs)
    # only after an ordered end: after a crash the waves may still run, and the next start takes over the allocations
    al.cancel()
    return rc


if __name__ == "__main__":
    sys.exit(main())
