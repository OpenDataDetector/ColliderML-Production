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
        monkeypatch.setattr(rv.subprocess, "Popen", self.popen)
        monkeypatch.setattr(rv.subprocess, "run", lambda *a, **k: None)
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
        al = argparse.Namespace(jobs=lambda: {"1": ("RUNNING", left, list(nodes))}, want=lambda jobs: None, request=None)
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


def test_a_unit_is_retried_once_and_a_second_failure_stops(fake):
    fake.bad["pandora_reco", 3] = 1
    assert fake.run() == 0 and sum(3 in x[1] for x in fake.started if x[0] == "pandora_reco") == 2
    fake.ok.clear(); fake.started.clear()
    fake.c = rv.Campaign(fake.rec, fake.log / "launch.json", CAMP); fake.c.command = lambda stage, us: [(stage, us)]
    fake.bad["pandora_reco", 3] = 2
    assert fake.run() == 1 and ("pandora_reco", 3) not in fake.ok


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
    al = argparse.Namespace(jobs=jobs, want=lambda j: None, request=None)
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
