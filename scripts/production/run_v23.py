#!/usr/bin/env python3
"""Run one campaign of a frozen launch record from the first run to the last check: docs/V23_RUNBOOK.md.

  python scripts/production/run_v23.py LAUNCH.json --launch-digest D --campaign hard_scatter [--allocations 2]

Run it on a login node, detached. It requests the allocations itself (and the next one when one ends), gives every
free node the next wave of units, and goes through the gates in order: tracking sample, P5, reference block, first
block, all other runs, final checks. Every wave repeats the controller's checks on its node before it writes
(v23_control.py unit-check / verify-chunk / extension-block), so this script decides only what runs where.
A unit that fails twice, a failed P5 or a failed block stops it: running waves finish, the reason is printed, exit 1.
To stop it by hand: touch STOP next to the launch record. Start it again with the same command to continue."""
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
ORDER = [P5, BLOCK, vc.VERIFY, "package_parquet", "reco_tables", "pandora_reco", "digitization"]   # downstream first
# units per node and wave, and the minutes an allocation must still have when the wave starts
WAVES = {"hard_scatter": {"digitization": (16, 45), "pandora_reco": (8, 30), "reco_tables": (16, 30),
                          "package_parquet": (21, 20), vc.VERIFY: (13, 25), BLOCK: (5, 20), P5: (1, 15), FINAL: (1, 30)},
         "full_pileup": {"digitization": (11, 45), "pandora_reco": (1, 20), "reco_tables": (16, 30),
                         "package_parquet": (11, 25), vc.VERIFY: (14, 45), P5: (1, 30), FINAL: (1, 60)}}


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

    def finished(self, stage: str, u: int, jobs=None) -> bool:
        if stage == P5:
            return not vc.tracking_bound_problems(self.rec, self.cname, self.vdir / "tracking_bound.json")
        if stage == BLOCK:
            return not vc.extension_block_problems(self.rec, self.cname, u, None, jobs)
        if stage == vc.VERIFY:
            return vc.verification_current(self.rec, self.cr, u, jobs)[0] is True
        st = vc.unit_state(self.rec, self.cr, stage, u, jobs)
        if st["state"] in ("mismatch", "replacement_incomplete", "lock_undecided"):
            raise SystemExit(f"{stage} {u}: {st['state']} {st.get('why', '')}: needs a decision (runbook, Recovery)")
        return st["state"] == "accepted"

    def scan(self):
        jobs = vc.live_jobs()
        with ThreadPoolExecutor(16) as ex:
            for s in vc.STAGES + [P5, vc.VERIFY, BLOCK]:
                us = [u for u in self.units[s] if self.inputs_done(s, u)]
                self.done[s] = {u for u, ok in zip(us, ex.map(lambda u: self.finished(s, u, jobs), us)) if ok}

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
        opened = self.runs_open() if stage == "digitization" else None
        return [u for u in self.units[stage] if u not in self.done[stage] and u not in self.flying[stage]
                and (opened is None or u in opened) and self.inputs_done(stage, u)]

    def complete(self) -> bool:
        return all(set(self.units[s]) <= self.done[s] for s in self.units)

    def next_wave(self) -> tuple | None:
        """The most downstream full wave; a partial one only when no stage has a full one (the node would idle)."""
        ready = {s: self.ready(s) for s in ORDER}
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
    """The Slurm jobs of this campaign: found by name, requested when work waits, charged to the ledger."""

    def __init__(self, rec, cname, a, logs):
        self.rec, self.a, self.logs = rec, a, logs
        self.name, self.request, self.retry_at = f"v23-{cname}-{rec['digest'][:8]}", None, 0.0

    def jobs(self) -> dict | None:
        """{job id: (state, minutes left, [nodes])}; None when Slurm does not answer."""
        r = subprocess.run(["squeue", "-h", "-u", os.environ["USER"], "-n", self.name, "-o", "%i|%T|%L|%N"],
                           capture_output=True, text=True)
        if r.returncode:
            return None
        out = {}
        for line in r.stdout.splitlines():
            jid, state, left, nodes = line.split("|")
            d, hms = left.split("-") if "-" in left else ("0", left)
            p = [int(x) for x in hms.split(":")] if re.fullmatch(r"[\d:]+", hms) else [0]
            p = [0] * (3 - len(p)) + p
            hosts = subprocess.run(["scontrol", "show", "hostnames", nodes], capture_output=True, text=True).stdout.split() \
                if state == "RUNNING" else []
            out[jid] = (state, int(d) * 1440 + p[0] * 60 + p[1], hosts)
        return out

    def busy(self, jobs: dict) -> list:
        ids = ",".join(j for j, v in jobs.items() if v[0] == "RUNNING")
        r = subprocess.run(["squeue", "-h", "-s", "-j", ids, "-o", "%i"], capture_output=True, text=True) if ids else None
        return [x for x in r.stdout.split() if x.split(".")[-1].isdigit()] if r else []

    def want(self, jobs: dict):
        """One more allocation if fewer than --allocations exist (called when units wait for a node)."""
        if self.request is not None and self.request[0].poll() is not None:
            p, log, hours = self.request
            self.request = None
            m = re.search(r"Granted job allocation (\d+)", log.read_text())
            if m:
                resv = f"allocation.{m[1]}"
                now = datetime.datetime.utcnow().isoformat() + "Z"
                vc._ledger_append(self.rec, {"kind": "reservation", "reservation": resv, "nodes": self.a.nodes,
                                             "time_limit_h": hours, "utc": now})
                vc._ledger_append(self.rec, {"kind": "submitted", "reservation": resv, "job_id": m[1], "utc": now})
                say(f"allocation {m[1]}: {self.a.nodes} nodes, {self.a.time}")
            else:
                say("no allocation, asking again in 5 minutes:", log.read_text().strip()[-200:])
                self.retry_at = time.time() + 300
            return
        if self.request is not None or len(jobs) >= self.a.allocations or time.time() < self.retry_at:
            return
        hours = vc.parse_time_limit(self.a.time)
        ok, rep = vc.budget(self.rec, self.a.nodes * hours, verbose=False)
        if not ok:
            raise SystemExit(f"budget: {rep['total']} node-hours with this allocation > cap {rep['cap']}")
        log = self.logs / f"salloc_{datetime.datetime.now():%m%dT%H%M%S}.log"
        cmd = ["salloc", "--no-shell", "-A", self.a.account, "-C", "cpu", "-q", self.a.qos, "-N", str(self.a.nodes),
               "-t", self.a.time, "-J", self.name]
        self.request = (subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         start_new_session=True), log, hours)


def run(c: Campaign, al: Allocations, logs: Path, poll_s: float = 15) -> int:
    env = {**os.environ, "COLLIDERML_APPROVED_SHA": c.rec["approved_sha"], "COLLIDERML_CAMPAIGN": c.cname,
           "COLLIDERML_LAUNCH_RECORD": str(c.record), vc.DIGEST_ENV: c.rec["digest"],
           vc.AUTH_SHA_ENV: c.rec.get("authorization_sha256") or ""}
    stop_file, waves, fails, stop, final, told = c.record.parent / "STOP", [], {}, None, None, 0.0
    while True:
        jobs = al.jobs()
        if jobs is None:
            time.sleep(60)
            continue
        for w in [w for w in waves if w["p"].poll() is not None]:
            waves.remove(w)
            stage, us, rc = w["stage"], w["units"], w["p"].returncode
            c.flying.get(stage, set()).difference_update(us)
            if stage == FINAL:
                final = rc
                stop = None if rc == 0 else f"a final check failed, see {w['log']}"
                continue
            if rc and stage in vc.STAGES:       # locks of killed units: decided on their node while the job lives
                rcmd = [sys.executable, str(vc.REPO / "scripts/production/v23_control.py"), "reconcile", str(c.record),
                        "--campaign", c.cname, "--apply"]
                on = ["srun", f"--jobid={w['job']}", "-N1", "-n1", "-w", w["node"], "--overlap"] if w["job"] in jobs else []
                subprocess.run(on + rcmd, env=env, stdout=open(w["log"], "a"), stderr=subprocess.STDOUT)
            ok = {u for u in us if c.finished(stage, u, vc.live_jobs())}
            c.done[stage] |= ok
            say(f"{stage} {us[0]}..{us[-1]} on {w['node']}: {len(ok)} of {len(us)} done in {(time.time() - w['t0']) / 60:.0f} min")
            for u in set(us) - ok:
                fails[stage, u] = fails.get((stage, u), 0) + 1
                if fails[stage, u] >= 2 or stage in (P5, BLOCK):
                    stop = f"{stage} {u} failed, see {w['log']}"
        if stop_file.exists():
            stop = f"{stop_file} exists"
        if stop and not waves:
            say("STOPPED:", stop)
            return 1
        if final == 0:
            say("all units accepted and the final checks pass; next: runbook, Release")
            return 0
        used = {w["node"] for w in waves}
        free = [(left, j, n) for j, (state, left, nodes) in jobs.items() for n in nodes if n not in used]
        waiting = False
        while not stop:
            nxt = (FINAL, [0]) if c.complete() and not waves else c.next_wave()
            if nxt is None:
                if not waves:
                    stop = "nothing can run and the campaign is not complete (v23_control.py status lists the units)"
                break
            stage, us = nxt
            fit = sorted(x for x in free if x[0] >= WAVES[c.cname][stage][1])
            if not fit:
                waiting = True
                break
            free.remove(fit[0])
            _, j, node = fit[0]
            log = logs / f"{stage}_{us[0]}-{us[-1]}_{datetime.datetime.now():%m%dT%H%M%S}.log"
            p = subprocess.Popen(["srun", f"--jobid={j}", "-N1", "-n1", "-c256", "-w", node, "--overlap", *c.command(stage, us)],
                                 env=env, cwd=vc.REPO, stdin=subprocess.DEVNULL, stdout=open(log, "w"),
                                 stderr=subprocess.STDOUT, start_new_session=True)
            waves.append({"p": p, "stage": stage, "units": us, "node": node, "job": j, "log": log, "t0": time.time()})
            c.flying.setdefault(stage, set()).update(us)
            if stage == FINAL:
                break
        if waiting or al.request is not None:
            al.want(jobs)
        if time.time() - told > 600:
            told = time.time()
            say("  ".join(f"{s} {len(c.done[s])}/{len(c.units[s])}" for s in reversed(ORDER) if c.units[s]),
                f" waves {len(waves)}, nodes free {len(free)}")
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
    a = ap.parse_args(argv)
    a.record = a.record.resolve()
    os.environ[vc.DIGEST_ENV] = a.launch_digest
    rec = vc.load_record(a.record, a.launch_digest)
    probs = vc.record_pin_problems(rec, a.record, a.launch_digest) + vc.check(rec, images=False)
    if probs:
        print("\n".join(probs))
        return 1
    logs = a.record.parent / "logs"
    logs.mkdir(exist_ok=True)
    lock = open(Path(rec["budget"]["ledger"]).with_suffix(f".{a.campaign}.lock"), "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        print(f"another driver runs this campaign, or this is not a login node ({e})")
        return 1
    c, al = Campaign(rec, a.record, a.campaign), Allocations(rec, a.campaign, a, logs)
    while al.busy(al.jobs() or {}):
        say("waiting for the steps of an earlier driver to end")
        time.sleep(30)
    vc.reconcile(rec, a.campaign, True, False)
    c.scan()
    say(f"start: {a.campaign}, record {rec['digest'][:12]}, {sum(map(len, c.done.values()))} of "
        f"{sum(map(len, c.units.values()))} units done")
    try:
        return run(c, al, logs)
    finally:
        for j in al.jobs() or {}:
            subprocess.run(["scancel", j])


if __name__ == "__main__":
    sys.exit(main())
