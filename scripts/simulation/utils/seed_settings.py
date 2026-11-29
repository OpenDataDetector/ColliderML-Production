"""Seed-finder scattering tolerance (sigmaScattering) of the GridTriplet seed finder, validated from the config.

v23 seeding, per campaign (Daniel 2026-11-29): seed-finder field 3 T and minPt 0.65 GeV in both; sigmaScattering 7.5
for PU0 (option B: at fixed triplet geometry the r-z slope test scales its scattering term as (sigmaScattering / Bz)^2,
so 7.5 at 3 T gives the window that 5 gave at 2 T, testbed/v23_plan/r5, r6) and 5 for PU200 (7.5 lost 0.7-3.6% of
the efficiency in every conclusive PU200 bin, r6). Both campaign configs set the key explicitly. Configs written
before v23 have no key and keep the historical 5.

Pure python (no ACTS), so the rules are unit-tested without the image.
"""
import math
import re
import struct

KEY = "seed_sigma_scattering"
HISTORICAL = 5.0          # value hard-coded in digi_and_reco.py up to v23 option A / ctl; ACTS default too


class SeedSettingsError(ValueError):
    pass


def _norm(k: str) -> str:
    return re.sub(r"[^a-z]", "", k.lower())


def misspelled_keys(cfg: dict) -> list:
    """Keys that look like the sigmaScattering key but are not it (a typo would otherwise select 5 silently)."""
    out = []
    for k in cfg:
        if not isinstance(k, str) or k == KEY:
            continue
        n = _norm(k)
        if "scat" in n and ("sigma" in n or "seed" in n):
            out.append(k)
    return sorted(out)


def resolve_sigma_scattering(cfg: dict):
    """(value, source) from a config mapping. Absent -> (5.0, historical source). Present -> a real, finite,
    positive number (YAML int or float; bool, string, null, inf, nan, 0 and negatives raise SeedSettingsError)."""
    bad = misspelled_keys(cfg)
    if bad:
        raise SeedSettingsError(f"config key(s) {bad} look like '{KEY}' but are not it; refusing")
    if KEY not in cfg:
        return HISTORICAL, f"no {KEY} in config: historical {HISTORICAL:g}"
    v = cfg[KEY]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise SeedSettingsError(f"{KEY} must be a number, got {v!r} ({type(v).__name__})")
    v = float(v)
    if not math.isfinite(v) or v <= 0:
        raise SeedSettingsError(f"{KEY} must be finite and positive, got {v!r}")
    f32 = float32_or_none(v)
    if f32 is None or not math.isfinite(f32) or f32 <= 0:
        # C9 (Codex r7, low): the seed finder stores a float32; refuse at config validation (and so at freeze) a value
        # that rounds to 0 or overflows, instead of failing only in the stage
        raise SeedSettingsError(f"{KEY} = {v!r} is not representable as a finite positive float32 ({f32!r})")
    return v, f"config {KEY}"


def readback_matches(configured: float, readback: float) -> bool:
    """Generic float32 read-back (minPt, field): equal within 1e-6 relative."""
    return math.isfinite(readback) and abs(readback - configured) <= 1e-6 * max(1.0, abs(configured))


def float32_or_none(x: float):
    """x rounded to float32, or None when it overflows the float32 range (struct raises OverflowError)."""
    try:
        return struct.unpack("f", struct.pack("f", float(x)))[0]
    except OverflowError:
        return None


def int_readback_matches(configured, readback) -> bool:
    """Integer settings (maxSeedsPerSpM): compared as integers, never with a float tolerance (C9: a recorded 40.00001
    must not pass for 40). An integral float read back (40.0) is accepted, a bool never."""
    for x in (configured, readback):
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or float(x) != int(x):
            return False
    return int(configured) == int(readback)


INT_KEYS = ("num_seeds_per_spm",)


def float32(x: float) -> float:
    """x rounded to IEEE float32 (the type of the ACTS seed-finder config fields), as a python float."""
    return struct.unpack("f", struct.pack("f", float(x)))[0]


def sigma_readback_matches(configured: float, readback: float) -> bool:
    """sigmaScattering is a float32 field set directly from the config value (no unit conversion): the read-back must
    be exactly the configured value rounded to float32, finite and positive (Codex r6: a relative tolerance admitted
    7.50000715 for 7.5 and a zero read-back for a tiny configured value)."""
    if not (isinstance(readback, (int, float)) and not isinstance(readback, bool)):
        return False
    readback = float(readback)
    return math.isfinite(readback) and readback > 0 and readback == float32(configured)


# Seeding settings bound by the v23 launch record (v23_control freeze) and compared with each run's read-back.
CONFIG_KEYS = ("seeding_bfield_tesla", "seed_min_pt_gev", KEY, "seeding_require_detector_match", "num_seeds_per_spm")
READBACK = {"seeding_bfield_tesla": "seed_finder_bFieldInZ_T", "seed_min_pt_gev": "seed_finder_minPt_GeV",
            KEY: "seed_finder_sigmaScattering", "num_seeds_per_spm": "seed_finder_maxSeedsPerSpM"}


def frozen_settings(cfg: dict) -> dict:
    """The seeding settings of a tracking config as the launch record binds them (absent keys as None)."""
    return {k: cfg.get(k) for k in CONFIG_KEYS}


def readback_problems(frozen: dict, container_record: dict) -> list:
    """Differences between the frozen seeding settings and a run's digi_provenance.json read-back."""
    probs = []
    cr = container_record or {}
    for k, rk in READBACK.items():
        want = frozen.get(k)
        if want is None or isinstance(want, bool) or not isinstance(want, (int, float)):
            continue          # absent, or "detector" (bound by seeding_require_detector_match instead)
        got = cr.get(rk)
        if not isinstance(got, (int, float)) or isinstance(got, bool):
            probs.append(f"{rk} missing from the run's read-back")
        elif k in INT_KEYS:
            if not int_readback_matches(want, got):
                probs.append(f"{rk} = {got} read back, frozen {k} = {want} (integer)")
        elif not (sigma_readback_matches if k == KEY else readback_matches)(float(want), float(got)):
            probs.append(f"{rk} = {got} read back, frozen {k} = {want}")
    return probs
