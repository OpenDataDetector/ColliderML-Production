"""run_v23.py: what runs where, with Slurm and the stage code replaced by stand-ins."""
import argparse
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "production"))
import run_v23 as rv  # noqa: E402
import v23_control as vc  # noqa: E402

CAMP = "hard_scatter"


class Fake:
    """A 20-run campaign (26 chunks, 3 blocks). A wave finishes at the next poll and accepts its units."""

    def __init__(self, tmp_path, monkeypatch):
        self.ok, self.started, self.bad, self.n_jobs = set(), [], {}, 1
        cfg = {s: {"config": f"{s}.yaml"} for s in vc.STAGES}
        cr = {"n_runs": 20, "run_size": 1280, "chunk_size": 1000, "release_events": 25600, "stages": cfg,
              "version_dir": str(tmp_path / "v23"), "expected_units": {}}
        self.rec = {"digest": "d" * 64, "approved_sha": "a" * 40, "campaigns": {CAMP: cr}, "verifier": {"dir": "/v"},
                    "frozen_tracking_sample": {CAMP: list(range(8))}, "tracking_reference": {CAMP: {"version_dir": "/ref"}},
                    "extension_acceptance": {CAMP: {"block_runs": 8, "reference_block": 0, "first_block": 1}}}
        monkeypatch.setattr(vc, "units_of", lambda c, s: list(range(26 if s == "package_parquet" else 20)))
        monkeypatch.setattr(vc, "live_jobs", lambda: set())
        monkeypatch.setattr(rv.Campaign, "finished", lambda c, s, u, jobs=None: (s, u) in self.ok)
        self.locks = set()
        monkeypatch.setattr(rv.Campaign, "locked", lambda c, s, u, jobs: (s, u) in self.locks)
        monkeypatch.setattr(rv.subprocess, "Popen", self.popen)
        monkeypatch.setattr(rv.subprocess, "run", lambda *a, **k: argparse.Namespace(returncode=0))
        monkeypatch.setattr(rv.time, "sleep", lambda s: None)
        self.c = rv.Campaign(self.rec, tmp_path / "launch.json", CAMP)
        self.c.command = lambda stage, us: [(stage, us)]
        self.log = tmp_path

    def popen(self, cmd, **k):
        stage, us = cmd[-1]
        node = cmd[cmd.index("-w") + 1]
        self.started.append((stage, us, node))
        fail = [u for u in us if self.bad.get((stage, u), 0) > 0]
        for u in fail:
            self.bad[stage, u] -= 1
        self.ok |= {(stage, u) for u in us if u not in fail}
        return argparse.Namespace(poll=lambda: int(bool(fail)), returncode=int(bool(fail)))

    def run(self, nodes=("n1", "n2"), left=200):
        al = argparse.Namespace(jobs=lambda: {"1": ("RUNNING", left, list(nodes))}, want=lambda jobs: None, request=None, over="", refused=0, a=argparse.Namespace(allocations=1))
        return rv.run(self.c, al, self.log, poll_s=0)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    return Fake(tmp_path, monkeypatch)


def at(started, stage):
    return [i for i, x in enumerate(started) if x[0] == stage]


def test_gates_in_order_and_everything_runs_once(fake):
    assert fake.run() == 0
    s = fake.started
    for stage, n in (("digitization", 20), ("pandora_reco", 20), ("reco_tables", 20), ("package_parquet", 26), ("verify", 26),
                     ("block", 3), ("p5", 1), ("final", 1)):
        assert sorted(u for x in s if x[0] == stage for u in x[1]) == list(range(n)), stage
    digi = [x[1] for x in s if x[0] == "digitization"]
    assert digi[0] == list(range(8)), "the tracking sample alone before P5"
    assert digi[1] == list(range(8, 17)), "then the runs of the first two blocks (chunk 20 needs run 16)"
    assert at(s, "p5")[0] < at(s, "digitization")[1]
    first_bulk = next(i for i, x in enumerate(s) if x[0] == "digitization" and 17 in x[1])
    assert [x for x in s[:first_bulk] if x[0] == "block"] and {u for x in s[:first_bulk] if x[0] == "block" for u in x[1]} >= {0, 1}
    assert s[-1][0] == "final"


def test_a_unit_is_retried_once_then_set_aside(fake):
    fake.bad["pandora_reco", 3] = 1
    assert fake.run() == 0 and sum(3 in x[1] for x in fake.started if x[0] == "pandora_reco") == 2
    fake.ok.clear(); fake.started.clear()
    fake.c = rv.Campaign(fake.rec, fake.log / "launch.json", CAMP); fake.c.command = lambda stage, us: [(stage, us)]
    fake.bad["pandora_reco", 3] = 5
    assert fake.run() == 1 and sum(3 in x[1] for x in fake.started if x[0] == "pandora_reco") == 2
    assert ("reco_tables", 2) in fake.ok and not at(fake.started, "final"), "the other units went on"


@pytest.mark.parametrize("gate", [("p5", 0), ("block", 1)])
def test_a_failed_gate_stops_at_once(fake, gate):
    fake.bad[gate] = 1
    assert fake.run() == 1
    assert not any(x[0] == "digitization" and max(x[1]) > 16 for x in fake.started)


def test_no_wave_starts_without_the_time_for_it_or_after_stop(fake, monkeypatch):
    calls = []
    def jobs():
        calls.append(1)
        if len(calls) > 3:
            (fake.log / "STOP").touch()
        return {"1": ("RUNNING", 10, ["n1"])}
    al = argparse.Namespace(jobs=jobs, want=lambda j: None, request=None, over="", refused=0, a=argparse.Namespace(allocations=1))
    assert rv.run(fake.c, al, fake.log, poll_s=0) == 1 and fake.started == []


def test_a_restart_continues(fake):
    fake.ok = {("digitization", u) for u in range(20)} | {("p5", 0), ("pandora_reco", 0)}
    fake.c.scan()
    assert fake.run() == 0 and not at(fake.started, "digitization") and not at(fake.started, "p5")


def test_commands_name_every_unit(fake, tmp_path):
    c = rv.Campaign(fake.rec, tmp_path / "launch.json", CAMP)
    assert c.command("digitization", [3, 4])[-2:] == ["--units", "3,4"]
    cmd = c.command("verify", [5, 7]); i = cmd.index(sys.executable)
    assert cmd[3:6] == ["_", "2", "5"] and cmd[i + 1].endswith("v23_control.py") and cmd[-1] == "--chunk"
    assert "--cand-version-dir" in c.command("p5", [0]) and "tracking-release" in c.command("final", [0])[-1]


def test_a_campaign_that_cannot_continue_says_so(fake, monkeypatch):
    monkeypatch.setattr(vc, "units_of", lambda c, s: list(range(25 if s == "package_parquet" else 20)))   # chunk 25 missing
    fake.c = rv.Campaign(fake.rec, fake.log / "launch.json", CAMP); fake.c.command = lambda stage, us: [(stage, us)]
    assert fake.run() == 1 and not at(fake.started, "final")


def test_a_node_whose_whole_wave_failed_gets_no_more_work(fake):
    for u in range(8):
        fake.bad["digitization", u] = 1
    assert fake.run() == 0
    first = fake.started[0][2]
    assert all(x[2] != first for x in fake.started[1:])


def test_slurm_silence_starts_nothing_and_loses_nothing(fake):
    n = []
    def jobs():
        n.append(1)
        return None if len(n) % 2 else {"1": ("RUNNING", 200, ["n1", "n2"])}
    al = argparse.Namespace(jobs=jobs, want=lambda j: None, request=None, over="", refused=0, a=argparse.Namespace(allocations=1))
    assert rv.run(fake.c, al, fake.log, poll_s=0) == 0
    assert sorted(u for x in fake.started if x[0] == "digitization" for u in x[1]) == list(range(20))


@pytest.fixture
def al(tmp_path, monkeypatch):
    rec = {"digest": "d" * 64, "budget": {"ledger": str(tmp_path / "ledger.jsonl"), "cap_node_hours": 100}}
    monkeypatch.setattr(vc, "budget", lambda r, nh, verbose: (True, {}))
    return rv.Allocations(rec, CAMP, argparse.Namespace(nodes=4, time="04:00:00", allocations=2, account="a", qos="q"), tmp_path)


def kinds(al):
    return [(e["kind"], e.get("job_id")) for e in vc._ledger_entries(al.rec)]


@pytest.mark.parametrize("text, end", [("salloc: Granted job allocation 77", ("submitted", "77")), ("salloc: error: refused", ("released", None))])
def test_an_allocation_is_charged_before_it_is_requested(al, monkeypatch, text, end):
    def popen(cmd, stdout, **k):
        assert kinds(al) == [("reservation", None)]
        stdout.write(text); stdout.close()
        return argparse.Namespace(poll=lambda: 0)
    monkeypatch.setattr(rv.subprocess, "Popen", popen)
    al.want({}); al.want({})
    assert kinds(al) == [("reservation", None), end]
    if end[0] == "released":
        al.want({})         # waits five minutes before it asks again
        assert len(kinds(al)) == 2


def test_a_restart_binds_or_releases_open_reservations(al, monkeypatch):
    """By the job name, which is the reservation: an earlier refused job of the campaign is never bound to it."""
    old, gone, young = al.reserve(4.0), al.reserve(4.0), al.reserve(4.0)
    f = Path(al.rec["budget"]["ledger"]); rows = [json.loads(x) for x in f.read_text().splitlines()]
    rows[0]["utc"] = rows[1]["utc"] = "2026-12-01T00:00:00Z"
    f.write_text("".join(json.dumps(x) + "\n" for x in rows))
    monkeypatch.setattr(rv.subprocess, "run", lambda cmd, **k: argparse.Namespace(
        stdout="77\n" if "--name" in cmd and cmd[cmd.index("--name") + 1] == old else "", returncode=0))
    al.settle(); al.settle()
    assert {e["reservation"]: (e["kind"], e.get("job_id")) for e in vc._ledger_entries(al.rec)} == {
        old: ("submitted", "77"), gone: ("released", None), young: ("reservation", None)}
    assert len(kinds(al)) == 5


def test_only_jobs_of_this_record_are_adopted(al, monkeypatch):
    def run(cmd, **k):
        out = f"1|RUNNING|3:59:00|n1|{al.name}.x\n2|RUNNING|1:00|n2|other|job\n3|PENDING|4:00:00||{al.name}.y\n" if cmd[0] == "squeue" else "n1\n"
        return argparse.Namespace(stdout=out, returncode=0)
    monkeypatch.setattr(rv.subprocess, "run", run)
    assert al.jobs() == {"1": ("RUNNING", 239, ["n1"]), "3": ("PENDING", 240, [])}


def test_no_node_is_used_while_old_steps_run_or_slurm_is_silent(al, monkeypatch):
    def run(cmd, **k):
        assert cmd[:3] == ["scontrol", "show", "step"]
        if rc:
            raise rv.subprocess.CalledProcessError(rc, cmd)
        return argparse.Namespace(stdout=out, returncode=0)
    monkeypatch.setattr(rv.subprocess, "run", run)
    monkeypatch.setattr(al, "jobs", lambda: {"77": ("RUNNING", 100, ["n1"])})
    out, rc = "StepId=77.extern UserId=1\nStepId=77.3 UserId=1\n", 0
    assert al.busy()
    out = "StepId=77.extern UserId=1\n"
    assert not al.busy()
    rc = 1
    assert al.busy()
    monkeypatch.setattr(al, "jobs", lambda: None)
    assert al.busy()


def test_failed_gates_are_found_at_the_start(fake):
    fake.c.vdir.mkdir(parents=True)
    assert fake.c.failed_gates() == []
    (fake.c.vdir / "tracking_bound.json").write_text("{}")
    fake.ok.discard(("p5", 0))
    rep = vc.ext_paths(fake.c.cr, 1)[0]; rep.parent.mkdir(parents=True, exist_ok=True); rep.write_text("{}")
    assert fake.c.failed_gates() == ["block0001.json", "p5 0"]


def test_units_of_a_lost_allocation_wait_and_are_not_failures(fake, monkeypatch):
    """Job 1 dies while its first wave runs: the units start again in job 2 once job 1 is gone, with no failure counted."""
    real, n = fake.popen, []
    def popen(cmd, **k):
        if n:
            return real(cmd, **k)
        n.append(cmd[-1])
        fake.started.append((*cmd[-1], "n1"))
        return argparse.Namespace(poll=lambda: 1, returncode=1)
    monkeypatch.setattr(rv.subprocess, "Popen", popen)
    al = argparse.Namespace(jobs=lambda: {"2": ("RUNNING", 200, ["n5"])} if n else {"1": ("RUNNING", 200, ["n1"])},
                            want=lambda j: None, request=None, over="", refused=0, a=argparse.Namespace(allocations=1))
    assert rv.run(fake.c, al, fake.log, poll_s=0) == 0 and fake.c.aside == {}
    assert [x[2] for x in fake.started if x[0] == "digitization"][:2] == ["n1", "n5"]


def test_short_errors_do_not_end_the_campaign_and_lasting_ones_do(fake, monkeypatch):
    real, n = fake.c.next_wave, []
    def next_wave():
        n.append(1)
        if len(n) % 3 == 0:
            raise OSError("stale file handle")
        return real()
    monkeypatch.setattr(fake.c, "next_wave", next_wave)
    assert fake.run() == 0
    monkeypatch.setattr(fake.c, "next_wave", lambda: (_ for _ in ()).throw(OSError("gone")))
    fake.c.done["digitization"].clear()
    with pytest.raises(OSError):
        fake.run()


def test_a_full_budget_stops_new_allocations_only(al, monkeypatch):
    monkeypatch.setattr(vc, "budget", lambda r, nh, verbose: (False, {"total": 9, "cap": 8}))
    al.want({"1": ("RUNNING", 10, ["n1"])})
    assert al.over and al.request is None and kinds(al) == []


def test_a_unit_still_locked_on_a_dead_node_waits_for_the_end_of_the_job(fake, monkeypatch):
    fake.bad["digitization", 3] = 1
    fake.locks.add(("digitization", 3))
    n = []
    def jobs():
        n.append(1)
        if len(n) < 10:
            return {"1": ("RUNNING", 200, ["n1", "n2"])}
        fake.locks.clear()
        return {"2": ("RUNNING", 200, ["n5"])}
    al = argparse.Namespace(jobs=jobs, want=lambda j: None, request=None, over="", refused=0, a=argparse.Namespace(allocations=1))
    assert rv.run(fake.c, al, fake.log, poll_s=0) == 0 and fake.c.aside == {}
    assert [x for x in fake.started if x[0] == "digitization"][1] == ("digitization", [3], "n5")


def test_a_unit_that_another_wave_still_runs_is_taken_over_when_its_lock_is_gone(fake):
    fake.bad["digitization", 3] = 1
    fake.locks.add(("digitization", 3))
    n = []
    def jobs():
        n.append(1)
        if len(n) == 10:            # the other wave finished the unit; the job goes on
            fake.locks.clear(); fake.ok.add(("digitization", 3))
        return {"1": ("RUNNING", 200, ["n1", "n2"])}
    al = argparse.Namespace(jobs=jobs, want=lambda j: None, request=None, over="", refused=0, a=argparse.Namespace(allocations=1))
    assert rv.run(fake.c, al, fake.log, poll_s=0) == 0
    assert sum(3 in x[1] for x in fake.started if x[0] == "digitization") == 1


def test_a_killed_block_check_is_a_failed_gate_also_when_its_job_is_gone(fake, monkeypatch):
    real = fake.popen
    def popen(cmd, **k):
        if cmd[-1][0] != "block":
            return real(cmd, **k)
        m = vc.ext_paths(fake.c.cr, 0)[0].with_suffix(".incomplete"); m.parent.mkdir(parents=True, exist_ok=True); m.write_text("failed")
        gone.append(1)
        return argparse.Namespace(poll=lambda: 1, returncode=1)
    gone = []
    monkeypatch.setattr(rv.subprocess, "Popen", popen)
    al = argparse.Namespace(jobs=lambda: {"2": ("RUNNING", 200, ["n5"])} if gone else {"1": ("RUNNING", 200, ["n1"])},
                            want=lambda j: None, request=None, over="", refused=0, a=argparse.Namespace(allocations=1))
    assert rv.run(fake.c, al, fake.log, poll_s=0) == 1 and len(gone) == 1
    assert fake.c.failed_gates() == ["block 0", "block0000.incomplete"]


def test_retry_gates_runs_nothing_else_until_they_pass(fake):
    fake.ok = {("digitization", u) for u in range(9)} | {("p5", 0)}
    fake.c.scan()
    fake.c.gates_first = True
    fake.c.failed_gates = lambda: ["block0000.json"]
    assert fake.c.next_wave() is None
    fake.c.failed_gates = lambda: []
    assert fake.c.next_wave()[0] == "pandora_reco"


@pytest.mark.parametrize("left, minutes, extra", [(2, 90, 1), (3, 90, 0), (1, 15, 0)])
def test_a_wave_with_slow_units_shares_its_node_once(fake, monkeypatch, left, minutes, extra):
    """The last units of every wave never finish. The node takes one more wave, never a third."""
    fake.ok = {("digitization", u) for u in range(20)} | {("p5", 0)} | {("block", k) for k in (0, 1)}
    fake.c.scan()
    polls, clock = [], [0.0]
    monkeypatch.setattr(vc, "unit_state", lambda r, cr, s, u, j: {"state": "accepted" if (s, u) in fake.ok else "running"})
    monkeypatch.setattr(rv.time, "time", lambda: clock[0])

    def popen(cmd, **k):
        stage, us = cmd[-1]
        fake.started.append((stage, us, cmd[cmd.index("-w") + 1]))
        fake.ok |= {(stage, u) for u in us[:-left]}
        return argparse.Namespace(poll=lambda: None, returncode=None)

    monkeypatch.setattr(rv.subprocess, "Popen", popen)
    monkeypatch.setattr(rv.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + 60 * minutes / 12))

    def jobs():
        polls.append(1)
        if len(polls) > 12:
            raise KeyboardInterrupt
        return {"1": ("RUNNING", 200, ["n1"])}
    al = argparse.Namespace(jobs=jobs, want=lambda j: None, request=None, over="", refused=0, a=argparse.Namespace(allocations=1))
    with pytest.raises(KeyboardInterrupt):
        rv.run(fake.c, al, fake.log, poll_s=0)
    assert fake.started[0][0] == "pandora_reco" and len(fake.started) == 1 + extra


def test_a_gate_never_shares_a_node(fake, monkeypatch):
    fake.c.next_wave = lambda: ("p5", [0]) if fake.started else ("digitization", [0])
    clock, n = [0.0], []
    monkeypatch.setattr(vc, "unit_state", lambda r, cr, s, u, j: {"state": "running"})
    monkeypatch.setattr(rv.time, "time", lambda: clock[0])
    monkeypatch.setattr(rv.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + 3600))
    monkeypatch.setattr(rv.subprocess, "Popen", lambda cmd, **k: fake.started.append(cmd[-1]) or argparse.Namespace(poll=lambda: None))

    def jobs():
        n.append(1)
        if len(n) > 4:
            raise KeyboardInterrupt
        return {"1": ("RUNNING", 200, ["n1"])}
    al = argparse.Namespace(jobs=jobs, want=lambda j: None, request=None, over="", refused=0, a=argparse.Namespace(allocations=1))
    with pytest.raises(KeyboardInterrupt):
        rv.run(fake.c, al, fake.log, poll_s=0)
    assert fake.started == [("digitization", [0])]


def test_silent_slurm_is_counted_and_ends_the_driver(fake, monkeypatch):
    n = []
    al = argparse.Namespace(jobs=lambda: n.append(1), want=lambda j: None, request=None, over="", refused=0, a=argparse.Namespace(allocations=1))
    with pytest.raises(OSError):
        rv.run(fake.c, al, fake.log, poll_s=0)
    assert len(n) == rv.MAX_ERRORS and fake.started == []


@pytest.mark.parametrize("stage, n_before", [("p5", 1), ("block", 1)])
def test_a_check_that_lost_its_allocation_stops_for_a_decision_also_after_a_restart(fake, monkeypatch, stage, n_before):
    real, gone = fake.popen, []
    def popen(cmd, **k):
        if cmd[-1][0] != stage or gone:
            return real(cmd, **k)
        gone.append(1)
        if stage == "block":            # killed before it wrote more than its empty marker
            m = fake.c.incomplete(0); m.parent.mkdir(parents=True, exist_ok=True); m.write_text("")
        return argparse.Namespace(poll=lambda: 1, returncode=1)
    monkeypatch.setattr(rv.subprocess, "Popen", popen)
    al = argparse.Namespace(jobs=lambda: {"2": ("RUNNING", 200, ["n5"])} if gone else {"1": ("RUNNING", 200, ["n1"])},
                            want=lambda j: None, request=None, over="", refused=0, a=argparse.Namespace(allocations=1))
    assert rv.run(fake.c, al, fake.log, poll_s=0) == 1
    c = rv.Campaign(fake.rec, fake.log / "launch.json", CAMP); c.command = lambda s, us: [(s, us)]
    c.scan(); c.close_gates()
    assert c.failed_gates() == [f"{stage} 0"]
    c.gates_first = True            # --retry-gates: only the check runs, and what waits for it goes on afterwards
    assert c.next_wave() == (stage, [0])
    if stage == "block":
        fake.c.incomplete(0).unlink()
    assert rv.run(c, al, fake.log, poll_s=0) == 0 and c.failed_gates() == [] and not list(fake.log.glob("gate_*"))


def test_refusals_count_only_while_there_is_no_allocation(fake, monkeypatch):
    al = argparse.Namespace(jobs=lambda: {"1": ("RUNNING", 200, ["n1"])}, want=lambda j: setattr(al, "refused", 1.0), request=None,
                            over="", refused=1.0, a=argparse.Namespace(allocations=2))
    assert rv.run(fake.c, al, fake.log, poll_s=0) == 0


def test_a_grant_that_accounting_does_not_know_yet_is_bound_by_its_live_name(al, monkeypatch):
    resv = al.reserve(4.0)
    monkeypatch.setattr(rv.subprocess, "run", lambda cmd, **k: argparse.Namespace(
        stdout=f"88|RUNNING|3:00:00|n1|{resv}\n" if cmd[0] == "squeue" else "", returncode=0))
    al.settle()
    assert kinds(al)[-1] == ("submitted", "88")


def test_an_error_while_the_end_of_a_check_is_logged_does_not_repeat_it(fake, monkeypatch):
    real, started, broken = fake.popen, [], []
    def popen(cmd, **k):
        if cmd[-1][0] != "p5":
            return real(cmd, **k)
        started.append(1)
        return argparse.Namespace(poll=lambda: 1, returncode=1)
    def say(*x):
        if str(x[0]).startswith("p5") and not broken:
            broken.append(1)
            raise OSError("log not writable")
    monkeypatch.setattr(rv.subprocess, "Popen", popen)
    monkeypatch.setattr(rv, "say", say)
    assert fake.run() == 1 and started == [1] and broken == [1]


def test_an_error_while_a_gate_is_read_does_not_repeat_the_check(fake, monkeypatch):
    real, gone, n, read = fake.popen, [], [], fake.c.failed_gates
    def popen(cmd, **k):
        if cmd[-1][0] != "p5":
            return real(cmd, **k)
        gone.append(1)
        return argparse.Namespace(poll=lambda: 1, returncode=1)
    def failed_gates(*a):
        n.append(1)
        if len(n) == 1:
            raise OSError("stale file handle")
        return read(*a)
    monkeypatch.setattr(rv.subprocess, "Popen", popen)
    monkeypatch.setattr(fake.c, "failed_gates", failed_gates)
    assert fake.run() == 1 and len(gone) == 1


def test_a_block_with_a_marker_left_is_not_finished(fake, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(vc, "extension_block_problems", lambda *a: [])
    m = fake.c.incomplete(2); m.parent.mkdir(parents=True, exist_ok=True)
    assert rv.Campaign.finished(fake.c, "block", 2)
    m.write_text("")
    assert not rv.Campaign.finished(fake.c, "block", 2)


def test_pending_requests_do_not_reset_the_clock_of_refusals(fake, monkeypatch):
    t = [1e9]
    monkeypatch.setattr(rv.time, "time", lambda: t[0])
    monkeypatch.setattr(rv.time, "sleep", lambda s: t.__setitem__(0, t[0] + 60))
    al = argparse.Namespace(jobs=lambda: {"1": ("PENDING", 0, [])} if int(t[0] / 60) % 2 else {}, request=None, over="", refused=0.0,
                            want=lambda j: setattr(al, "refused", al.refused or t[0]), a=argparse.Namespace(allocations=2))
    assert rv.run(fake.c, al, fake.log, poll_s=0) == 1 and 7200 <= t[0] - 1e9 < 8000


def test_a_lock_that_cannot_be_cleared_ends_the_wait(fake, monkeypatch):
    t = [1e9]
    monkeypatch.setattr(rv.time, "time", lambda: t[0])
    monkeypatch.setattr(rv.time, "sleep", lambda s: t.__setitem__(0, t[0] + 60))
    fake.bad["digitization", 3] = 1
    fake.locks.add(("digitization", 3))
    al = argparse.Namespace(jobs=lambda: {"2": ("RUNNING", 200, ["n5"])} if fake.started else {"1": ("RUNNING", 200, ["n1"])},
                            want=lambda j: None, request=None, over="", refused=0, a=argparse.Namespace(allocations=1))
    assert rv.run(fake.c, al, fake.log, poll_s=0) == 1
    assert "still locked" in fake.c.aside["digitization", 3] and t[0] - 1e9 < 3000


def test_a_continued_campaign_repeats_the_checks_and_makes_only_missing_data(fake):
    """The data of the first 12 runs were accepted under the earlier record; its checks do not count."""
    d = "e" * 64
    fake.rec["continues"] = [{"digest": d}]
    fake.ok = {("digitization", u) for u in range(20)} | {("pandora_reco", u) for u in range(12)} | \
              {("reco_tables", u) for u in range(12)} | {("package_parquet", u) for u in range(15)}
    tb = fake.c.vdir / "tracking_bound.json"
    tb.parent.mkdir(parents=True)
    res = [{"check": "x", "expected": 1, "examined": 1, "failed": 0, "skipped": 0, "pass": True}]
    tb.write_text(json.dumps({"all_pass": True, "results": res, "meta": {"launch_digest": d}}))
    fake.c.scan()
    assert fake.c.failed_gates() == [], "the passing report of the earlier record is not a failure"
    assert fake.run(nodes=("n1",)) == 0
    s = fake.started
    assert s[0][0] == "p5" and not at(s, "digitization")
    assert sorted(u for x in s if x[0] == "pandora_reco" for u in x[1]) == list(range(12, 20))
    assert sorted(u for x in s if x[0] == "verify" for u in x[1]) == list(range(26))
    late = next(i for i, x in enumerate(s) if x[0] == "pandora_reco" and max(x[1]) > 16)
    assert {u for x in s[:late] if x[0] == "block" for u in x[1]} >= {0, 1}, "no later run before both blocks pass again"
    for doc in ({"all_pass": False, "results": res, "meta": {"launch_digest": d}},
                {"all_pass": True, "results": res, "meta": {"launch_digest": "f" * 64}}, {}):
        tb.write_text(json.dumps(doc))
        fake.ok.discard(("p5", 0))
        assert fake.c.failed_gates() == ["p5 0"], doc


def test_no_work_while_jobs_of_the_continued_record_exist(tmp_path, monkeypatch):
    rec = {"digest": "d" * 64, "continues": [{"digest": "e" * 64}], "budget": {"ledger": str(tmp_path / "l.jsonl")}}
    al = rv.Allocations(rec, CAMP, argparse.Namespace(nodes=4, time="04:00:00", allocations=2), tmp_path)
    out = f"5|RUNNING|1:00:00|n1|v23-{CAMP}-eeeeeeee.x\n"
    monkeypatch.setattr(rv.subprocess, "run", lambda cmd, **k: argparse.Namespace(stdout=out, returncode=0))
    assert al.busy() and al.jobs() == {}
    out = ""
    assert not al.busy()
