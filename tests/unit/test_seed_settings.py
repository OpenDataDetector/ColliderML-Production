"""v23 seeding: sigmaScattering from the config (PU0 7.5, PU200 5, Daniel 2026-11-29), validated, read back and bound
by the launch record."""
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ss = _load(REPO / "scripts" / "simulation" / "utils" / "seed_settings.py", "seed_settings_t")


def test_absent_key_keeps_the_historical_value():
    v, src = ss.resolve_sigma_scattering({"seed_min_pt_gev": 0.65})
    assert v == 5.0 and src.startswith("no seed_sigma_scattering")


@pytest.mark.parametrize("val, want", [(7.5, 7.5), (5, 5.0), (1e-3, 1e-3)])
def test_valid_values(val, want):
    assert ss.resolve_sigma_scattering({"seed_sigma_scattering": val}) == (want, "config seed_sigma_scattering")


@pytest.mark.parametrize("val", [0, 0.0, -7.5, float("inf"), float("-inf"), float("nan"), True, False, None, "7.5", [7.5]])
def test_invalid_values_refuse(val):
    with pytest.raises(ss.SeedSettingsError):
        ss.resolve_sigma_scattering({"seed_sigma_scattering": val})


@pytest.mark.parametrize("key", ["seed_sigma_scatering", "sigma_scattering", "seed_sigmaScattering",
                                 "seed_scattering_sigma", "Seed_Sigma_Scattering", "seed_scatter"])
def test_look_alike_key_refuses(key):
    with pytest.raises(ss.SeedSettingsError, match="look like"):
        ss.resolve_sigma_scattering({key: 7.5})
    with pytest.raises(ss.SeedSettingsError):        # also next to the real key
        ss.resolve_sigma_scattering({key: 7.5, "seed_sigma_scattering": 7.5})


def test_unrelated_keys_pass():
    cfg = {"seed_min_pt_gev": 0.65, "seed_impact_max": 3.0, "seeding_bfield_tesla": 3.0, "seed": "x",
           "scatter_plot": True, "sigma": 1}
    assert ss.resolve_sigma_scattering(cfg)[0] == 5.0


def test_readback_float32():
    import numpy as np
    assert ss.readback_matches(7.5, float(np.float32(7.5)))
    assert ss.readback_matches(0.65, float(np.float32(0.65)))
    assert not ss.readback_matches(7.5, 5.0)
    assert not ss.readback_matches(7.5, math.nan)


def test_sigma_readback_is_exact_at_float32():
    """Codex r6 (low): the sigma read-back must be the configured value rounded to float32, not within a tolerance."""
    import numpy as np
    for v in (7.5, 5.0, 5, 6.1, 1e-3):
        assert ss.sigma_readback_matches(v, float(np.float32(v)))
    assert not ss.sigma_readback_matches(7.5, 7.50000715)          # passed the old 1e-6 relative tolerance
    assert not ss.sigma_readback_matches(1e-50, 0.0)               # tiny configured value, zero read-back
    assert not ss.sigma_readback_matches(7.5, math.nan)
    assert not ss.sigma_readback_matches(7.5, True)
    assert not ss.sigma_readback_matches(6.1, 6.1)                 # 6.1 is not a float32 value: the read-back is f32(6.1)
    frozen = {"seed_sigma_scattering": 7.5}
    assert ss.readback_problems(frozen, {"seed_finder_sigmaScattering": 7.50000715})
    assert ss.readback_problems(frozen, {"seed_finder_sigmaScattering": 7.5}) == []


def test_readback_problems():
    frozen = {"seeding_bfield_tesla": 3.0, "seed_min_pt_gev": 0.65, "seed_sigma_scattering": 7.5,
              "seeding_require_detector_match": True, "num_seeds_per_spm": None}
    good = {"seed_finder_bFieldInZ_T": 3.0, "seed_finder_minPt_GeV": 0.6499999761581421,
            "seed_finder_sigmaScattering": 7.5}
    assert ss.readback_problems(frozen, good) == []
    assert "seed_finder_sigmaScattering" in ss.readback_problems(frozen, good | {"seed_finder_sigmaScattering": 5.0})[0]
    missing = dict(good)
    missing.pop("seed_finder_sigmaScattering")
    assert "missing" in ss.readback_problems(frozen, missing)[0]
    assert ss.readback_problems(frozen, None)      # no read-back at all
    # "detector" field: bound by the detector-match guard, not compared here
    assert ss.readback_problems(frozen | {"seeding_bfield_tesla": "detector"}, good) == []


SIGMA = {"hard_scatter": 7.5, "full_pileup": 5.0}     # Daniel 2026-11-29: per-campaign seed settings


def test_v23_campaign_configs_per_campaign_sigma():
    for camp, sigma in SIGMA.items():
        c = yaml.safe_load(open(REPO / f"configs_production/{camp}/ttbar/v23/digitization_config.yaml"))
        assert "seed_sigma_scattering" in c, camp                   # explicit, also where it equals the historical 5
        assert c["seed_sigma_scattering"] == sigma
        assert c["seeding_bfield_tesla"] == 3.0
        assert c["seed_min_pt_gev"] == 0.65
        assert c["seeding_require_detector_match"] is True
        assert c["num_seeds_per_spm"] == 40
        assert ss.resolve_sigma_scattering(c) == (sigma, "config seed_sigma_scattering")


def test_historical_configs_keep_5():
    for p in ("hard_scatter/ttbar/v22/digitization_config.yaml", "full_pileup/ttbar/v22/digitization_config.yaml",
              "hard_scatter/ttbar/v20/digitization_config.yaml"):
        f = REPO / "configs_production" / p
        if f.exists():
            c = yaml.safe_load(open(f))
            assert ss.resolve_sigma_scattering(c)[0] == 5.0


def test_generator_writes_per_campaign_sigma(tmp_path):
    gen = _load(REPO / "scripts" / "production" / "make_v23_configs.py", "make_v23_configs_t")
    for src, dst, kind in gen.JOBS:
        if kind != "tracking":
            continue
        t = gen.build(src, dst, kind, gen.ST)
        c = yaml.safe_load(t)
        assert c["seed_sigma_scattering"] == SIGMA[src.split("/")[0]], dst
        # the committed config is exactly the generator's output
        assert t == (REPO / "configs_production" / dst).read_text(), dst


def test_spec_requires_per_campaign_settings():
    spec = yaml.safe_load(open(REPO / "configs_production" / "v23_launch_spec.yaml"))
    for camp, sigma in SIGMA.items():
        want = spec["required_seed_settings"][camp]
        assert want["seed_sigma_scattering"] == sigma
        assert want["num_seeds_per_spm"] == 40
        assert (want["seeding_bfield_tesla"], want["seed_min_pt_gev"]) == (3.0, 0.65)
    assert spec["tracking_p5_rule"] == {"full_pileup": "no_significant_loss", "hard_scatter": "production"}


def test_digi_and_reco_uses_the_validated_value():
    src = (REPO / "scripts" / "simulation" / "digi_and_reco.py").read_text()
    assert "sigmaScattering=5" not in src
    assert "sigmaScattering=seed_sigma_scattering" in src
    assert 'readback["seed_finder_sigmaScattering"] = float(_sc.sigmaScattering)' in src
    assert "sigma_readback_matches(seed_sigma_scattering" in src


def test_r8_c9_float32_representability_and_integer_cap():
    """C9 (Codex r7, low): a positive sigma that rounds to float32 0 or overflows is refused at validation; the seed
    cap is compared as an integer (40.00001 does not pass for 40)."""
    for bad in (1e-50, 1e39, 3.5e38):
        with pytest.raises(ss.SeedSettingsError):
            ss.resolve_sigma_scattering({ss.KEY: bad})
    assert ss.resolve_sigma_scattering({ss.KEY: 1e-40})[0] == 1e-40          # subnormal float32, still positive
    frozen = {"num_seeds_per_spm": 40}
    assert ss.readback_problems(frozen, {"seed_finder_maxSeedsPerSpM": 40}) == []
    assert ss.readback_problems(frozen, {"seed_finder_maxSeedsPerSpM": 40.0}) == []
    assert ss.readback_problems(frozen, {"seed_finder_maxSeedsPerSpM": 40.00001})
    assert ss.readback_problems(frozen, {"seed_finder_maxSeedsPerSpM": 41})
    assert ss.readback_problems(frozen, {"seed_finder_maxSeedsPerSpM": True})
    assert not ss.int_readback_matches(40.5, 40)
