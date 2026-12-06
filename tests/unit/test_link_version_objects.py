"""link_version_objects: parent in another base dir, terminal-file links, refuse to overwrite."""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "scripts" / "cli" / "link_version_objects.py"


def _run(*a):
    return subprocess.run([sys.executable, str(TOOL), *map(str, a)], capture_output=True, text=True)


def test_parent_dir_and_terminal(tmp_path):
    pub = tmp_path / "pub" / "c" / "d"
    real = pub / "v1" / "runs" / "0" / "edm4hep.root"
    real.parent.mkdir(parents=True)
    real.write_bytes(b"x")
    mid = pub / "v22" / "runs" / "0"
    mid.mkdir(parents=True)
    (mid / "edm4hep.root").symlink_to(real)
    st = tmp_path / "staging" / "c" / "d"
    args = ["--dataset-dir", st, "--parent-dataset-dir", pub, "--parent", "v22", "--version", "v23",
            "--runs", 0, 0, "--run-files", "edm4hep.root"]
    r = _run(*args)
    assert r.returncode == 0 and "would link" in r.stdout and not (st / "v23").exists(), "dry run by default"
    r = _run(*args, "--terminal", "--apply")
    assert r.returncode == 0, r.stderr
    link = st / "v23" / "runs" / "0" / "edm4hep.root"
    assert link.is_symlink() and Path(link.readlink()) == real.resolve()
    assert _run(*args, "--terminal", "--apply").returncode == 0, "identical link is accepted"
    r = _run(*args, "--apply")  # non-terminal target differs from the existing link
    assert r.returncode == 1 and "REFUSE" in r.stderr


def test_parquet_expect_files_and_contiguity(tmp_path):
    pub = tmp_path / "pub" / "c" / "d"
    obj = pub / "v1" / "parquet" / "truth" / "particles"
    obj.mkdir(parents=True)
    for s in (0, 100, 200):
        (obj / f"c.d.v1.truth.particles.events{s}-{s + 99}.parquet").write_bytes(b"x")
    st = tmp_path / "st" / "c" / "d"
    base = ["--dataset-dir", st, "--parent-dataset-dir", pub, "--parent", "v1", "--version", "v23",
            "--parquet", "truth/particles", "--events", 0, 299, "--terminal"]
    assert _run(*base, "--expect-files", 3).returncode == 0
    r = _run(*base, "--expect-files", 4)
    assert r.returncode != 0 and "expected 4" in r.stderr


def test_rename_protect_and_gap(tmp_path):
    pub = tmp_path / "pub" / "c" / "d"
    obj = pub / "v1" / "parquet" / "truth" / "particles"
    obj.mkdir(parents=True)
    for s in (0, 100):
        (obj / f"c.d.v1.truth.particles.events{s}-{s + 99}.parquet").write_bytes(b"x")
    st = tmp_path / "st" / "c" / "d"
    base = ["--dataset-dir", st, "--parent-dataset-dir", pub, "--parent", "v1", "--version", "v23",
            "--parquet", "truth/particles", "--terminal"]
    r = _run(*base, "--events", 0, 199, "--expect-files", 2, "--rename-version", "--protect", "--apply")
    assert r.returncode == 0, r.stderr
    link = st / "v23" / "parquet" / "truth" / "particles" / "c.d.v23.truth.particles.events0-99.parquet"
    assert link.is_symlink() and link.resolve() == (obj / "c.d.v1.truth.particles.events0-99.parquet").resolve()
    assert (link.resolve().stat().st_mode & 0o222) == 0, "terminal made read-only"
    (obj / "c.d.v1.truth.particles.events100-199.parquet").chmod(0o644)
    (obj / "c.d.v1.truth.particles.events100-199.parquet").unlink()
    (obj / "c.d.v1.truth.particles.events150-199.parquet").write_bytes(b"x")
    (obj / "c.d.v1.truth.particles.events100-139.parquet").write_bytes(b"x")
    r = _run("--dataset-dir", tmp_path / "st2", "--parent-dataset-dir", pub, "--parent", "v1", "--version", "v23",
             "--parquet", "truth/particles", "--terminal", "--events", 0, 199, "--expect-files", 3)
    assert r.returncode != 0 and "do not tile" in r.stderr


def test_package_config_pads_the_link_name_only(tmp_path):
    """v23 (2026-12-06): carried shards are linked under the zero-padded v23 name, width from the package
    config's event_digits (default 7); the target keeps its name."""
    import yaml
    pub = tmp_path / "pub" / "c" / "d"
    obj = pub / "v21" / "parquet" / "truth" / "particles"
    obj.mkdir(parents=True)
    for s in (0, 1000, 1279000):
        (obj / f"c.d.v21.truth.particles.events{s}-{s + 999}.parquet").write_bytes(b"x")
    cfg = tmp_path / "package_parquet_config.yaml"
    cfg.write_text(yaml.safe_dump({"campaign": "c", "dataset": "d", "version": "v23"}))      # no key: default 7
    st = tmp_path / "st" / "c" / "d"
    base = ["--dataset-dir", st, "--parent-dataset-dir", pub, "--parent", "v21", "--version", "v23",
            "--parquet", "truth/particles", "--terminal", "--events", 0, 1279999]
    r = _run(*base, "--rename-version", "--package-config", cfg, "--apply")
    assert r.returncode == 0, r.stderr
    d = st / "v23" / "parquet" / "truth" / "particles"
    names = sorted(p.name for p in d.iterdir())
    assert names == ["c.d.v23.truth.particles.events0000000-0000999.parquet",
                     "c.d.v23.truth.particles.events0001000-0001999.parquet",
                     "c.d.v23.truth.particles.events1279000-1279999.parquet"]
    assert Path((d / names[2]).readlink()) == (obj / "c.d.v21.truth.particles.events1279000-1279999.parquet").resolve()
    # explicit width, and the two options are alternatives; padding the parent's own name is refused
    st2 = tmp_path / "st2" / "c" / "d"
    base2 = [str(st2) if x is st else x for x in base]
    assert _run(*base2, "--rename-version", "--event-digits", 7, "--apply").returncode == 0
    assert sorted(p.name for p in (st2 / "v23" / "parquet" / "truth" / "particles").iterdir()) == names
    assert _run(*base2, "--rename-version", "--event-digits", 7, "--package-config", cfg).returncode != 0
    assert _run(*base2, "--package-config", cfg).returncode != 0
