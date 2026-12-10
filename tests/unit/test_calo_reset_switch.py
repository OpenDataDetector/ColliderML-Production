"""Calorimeter reset switch (Daniel 2026-11-29): reset_randgauss_per_event in the v23 Pandora configs, the k4run
environment it implies, and its binding in the launch record and the controller."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "cli"))
sys.path.insert(0, str(REPO / "scripts" / "production"))
import v23_control as vc  # noqa: E402


def test_v23_pandora_configs_set_the_switch():
    spec = yaml.safe_load((REPO / "configs_production/v23_launch_spec.yaml").read_text())
    for camp in ("hard_scatter", "full_pileup"):
        c = yaml.safe_load((REPO / f"configs_production/{camp}/ttbar/v23/pandora_reco_config.yaml").read_text())
        assert c["reset_randgauss_per_event"] is True
        assert spec["required_pandora_settings"][camp] == {"reset_randgauss_per_event": True, "max_track_sigma_pop": 0.15,
                                                           "simple_timing_cut_all_contributions": True}
        assert c["max_track_sigma_pop"] == 0.15
        assert vc.pandora_settings_problems(camp, c, spec["required_pandora_settings"][camp]) == []


def test_generator_writes_the_switch():
    sp = importlib.util.spec_from_file_location("mk_t", REPO / "scripts/production/make_v23_configs.py")
    gen = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(gen)
    for src, dst, kind in gen.JOBS:
        if kind == "pandora":
            t = gen.build(src, dst, kind, gen.ST)
            assert yaml.safe_load(t)["reset_randgauss_per_event"] is True
            assert yaml.safe_load(t)["max_track_sigma_pop"] == 0.15
            assert t == (REPO / "configs_production" / dst).read_text(), dst


@pytest.mark.parametrize("val", [None, False, "true", 1, 0])
def test_freeze_refuses_other_values(val):
    eff = {} if val is None else {"reset_randgauss_per_event": val}
    assert vc.pandora_settings_problems("x", eff, {"reset_randgauss_per_event": True})


def test_freeze_needs_the_spec_entry():
    eff = {"reset_randgauss_per_event": True}
    assert vc.pandora_settings_problems("x", eff, None)
    assert vc.pandora_settings_problems("x", eff, {})


def test_record_must_report_the_switch_and_env():
    good = {"reset_randgauss_per_event": True, "k4run_env_K4ODD_RESET_RANDGAUSS_PER_EVENT": "1"}
    assert vc.pandora_record_problems(True, good) == []
    assert vc.pandora_record_problems(True, None)
    assert vc.pandora_record_problems(True, good | {"reset_randgauss_per_event": False})
    assert vc.pandora_record_problems(True, good | {"k4run_env_K4ODD_RESET_RANDGAUSS_PER_EVENT": None})
    # the image tests presence: with the switch off the variable must be absent, not "0"
    off = {"reset_randgauss_per_event": False, "k4run_env_K4ODD_RESET_RANDGAUSS_PER_EVENT": "0"}
    assert vc.pandora_record_problems(False, off)
    assert vc.pandora_record_problems(False, off | {"k4run_env_K4ODD_RESET_RANDGAUSS_PER_EVENT": None}) == []
    assert vc.pandora_record_problems(None, {}) == []      # not frozen (older records): no check


def test_unit_state_binds_the_switch(tmp_path):
    v = tmp_path / "v23"
    rd = v / "runs" / "0"
    rd.mkdir(parents=True)
    cr = {"version_dir": str(v), "stages": {s: {"effective_config_sha256": "cfg", "container": "reco"} for s in vc.STAGES}}
    cr["stages"]["pandora_reco"]["reset_randgauss_per_event"] = True
    rec = {"approved_sha": "a" * 40, "images": {"reco": {"id": "2" * 64}}, "campaigns": {"full_pileup": cr}}
    prov = rd / "provenance"
    prov.mkdir()

    def put(k, cj):
        r = {"status": "complete", "return_code": 0, "git": {"sha": "a" * 40}, "effective_config_sha256": "cfg",
             "image_id": "2" * 64, "container_record": cj}
        (prov / f"pandora_reco_attempt{k}.json").write_text(json.dumps(r))
    put(1, {"reset_randgauss_per_event": True, "k4run_env_K4ODD_RESET_RANDGAUSS_PER_EVENT": "1"})
    assert vc.unit_state(rec, cr, "pandora_reco", 0, set())["state"] == "accepted"
    put(2, {"reset_randgauss_per_event": False})
    assert vc.unit_state(rec, cr, "pandora_reco", 0, set())["state"] == "mismatch"


def test_stage_sets_and_removes_the_variable():
    src = (REPO / "scripts/simulation/pandora_reco.py").read_text()
    assert 'env["K4ODD_RESET_RANDGAUSS_PER_EVENT"] = "1"' in src
    assert 'env.pop("K4ODD_RESET_RANDGAUSS_PER_EVENT", None)' in src
    assert '"reset_randgauss_per_event": reset_rg' in src


@pytest.mark.parametrize("val", [None, 999, 0.1, "0.15", True])
def test_freeze_refuses_other_track_cuts(val):
    eff = {"reset_randgauss_per_event": True}
    if val is not None:
        eff["max_track_sigma_pop"] = val
    want = {"reset_randgauss_per_event": True, "max_track_sigma_pop": 0.15}
    assert vc.pandora_settings_problems("x", eff, want)
    assert vc.pandora_settings_problems("x", eff | {"max_track_sigma_pop": 0.15}, want) == []


def test_record_must_report_the_track_cut():
    good = {"reset_randgauss_per_event": True, "k4run_env_K4ODD_RESET_RANDGAUSS_PER_EVENT": "1",
            "k4run_env_K4ODD_MAX_TRACK_SIGMA_POVERP": "0.15"}
    assert vc.pandora_record_problems(True, good, 0.15) == []
    assert vc.pandora_record_problems(True, good | {"k4run_env_K4ODD_MAX_TRACK_SIGMA_POVERP": "999"}, 0.15)
    assert vc.pandora_record_problems(True, good | {"k4run_env_K4ODD_MAX_TRACK_SIGMA_POVERP": None}, 0.15)
    assert vc.pandora_record_problems(True, good | {"k4run_env_K4ODD_MAX_TRACK_SIGMA_POVERP": "x"}, 0.15)
    assert vc.pandora_record_problems(True, good) == []      # no frozen cut (older records): not checked


@pytest.mark.parametrize("val", [None, False, "true", 1])
def test_freeze_and_record_bind_the_time_window(val):
    want = {"reset_randgauss_per_event": True, "simple_timing_cut_all_contributions": True}
    eff = {"reset_randgauss_per_event": True}
    assert vc.pandora_settings_problems("x", eff | {"simple_timing_cut_all_contributions": val}, want)
    assert vc.pandora_settings_problems("x", want, want) == []
    good = {"reset_randgauss_per_event": True, "k4run_env_K4ODD_RESET_RANDGAUSS_PER_EVENT": "1",
            "simple_timing_cut_all_contributions": True, "k4run_window_args": vc.WINDOW_ARGS[::-1]}
    assert vc.pandora_record_problems(True, good, None, True) == []
    assert vc.pandora_record_problems(True, good | {"simple_timing_cut_all_contributions": val}, None, True)
    for args in ([], vc.WINDOW_ARGS[:1] * 4, vc.WINDOW_ARGS[:3]):
        assert vc.pandora_record_problems(True, good | {"k4run_window_args": args}, None, True)
