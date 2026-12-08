# usr/danieltm/ColliderML/software/colliderml_dev/scripts/cli/run_stage.py
import argparse
import yaml
import subprocess
import sys
import os
from pathlib import Path
import logging
import datetime
import json
import time

# Import shared utilities
import cli_utils

# Import JobSubmitter for SLURM job submission modes
from job_submission import JobSubmitter

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

CONFIG_FILE_NAME = "expanded_config.yaml"
GIT_COMMIT_SUCCESS_FILE = ".git_commit_success"

def get_git_root(start_path):
    """The checkout this file belongs to. A git worktree has a `.git` FILE, so `.git` is accepted as a file or a
    directory (cli_utils.get_git_root, the lookup provenance_preflight uses). With is_dir() only, a worktree resolved to
    the enclosing checkout and the attempt records named its commit (Codex r6 review, finding 1)."""
    return cli_utils.get_git_root(start_path)

def get_software_version_dir(config):
    """Constructs the path to the specific version directory for software snapshot."""
    base_dir = Path(config["common"]["output_base_dir"])
    software_snapshot_base = base_dir / config["dataset"] / config["version"] / "software_snapshots"
    version_specific_software_dir = software_snapshot_base / "current"
    return version_specific_software_dir

def git_commit_and_log_config(config, config_path, git_repo_path, force_commit=False):
    """Commits the software state and logs the config. Returns True on success."""
    try:
        temp_submitter_for_paths = JobSubmitter(config_path=config_path, dry_run=True)
        output_version_dir = temp_submitter_for_paths.version_dir # This is dataset/version/
        
        commit_success_file = output_version_dir / GIT_COMMIT_SUCCESS_FILE

        if not force_commit and commit_success_file.exists():
            logger.info(f"Git commit for this version ({output_version_dir}) already performed. Skipping.")
            # Also ensure the config snapshot exists
            logged_config_path = output_version_dir / CONFIG_FILE_NAME
            if not logged_config_path.exists():
                 logger.warning(f"Git commit marker exists, but config snapshot {logged_config_path} not found. Re-logging config.")
                 with open(logged_config_path, 'w') as f_out:
                    yaml.dump(config, f_out, default_flow_style=False, sort_keys=False)
                 logger.info(f"Config snapshot saved to {logged_config_path}")
            return True, logged_config_path

        logger.info(f"Attempting to git commit changes in {git_repo_path}")
        
        # Check for uncommitted changes
        status_cmd = ["git", "-C", str(git_repo_path), "status", "--porcelain"]
        process = subprocess.run(status_cmd, capture_output=True, text=True)
        if process.returncode != 0:
            logger.error(f"Git status check failed in {git_repo_path}: {process.stderr}")
            return False, None
        
        if not process.stdout.strip() and not force_commit:
            logger.info(f"No changes to commit in {git_repo_path}.")
        else:
            add_cmd = ["git", "-C", str(git_repo_path), "add", "."]
            subprocess.run(add_cmd, check=True)
            
            commit_message = f"Automatic commit for stage: {config['stage']}, dataset: {config['dataset']}, version: {config['version']}"
            commit_cmd = ["git", "-C", str(git_repo_path), "commit", "-m", commit_message]
            subprocess.run(commit_cmd, check=True)
            logger.info(f"Git commit successful in {git_repo_path}.")

        # Log the commit hash
        hash_cmd = ["git", "-C", str(git_repo_path), "rev-parse", "HEAD"]
        git_hash = subprocess.check_output(hash_cmd, text=True, cwd=git_repo_path).strip()
        logger.info(f"Current Git HEAD for {git_repo_path}: {git_hash}")

        # Save the expanded config to the run's output directory
        output_version_dir.mkdir(parents=True, exist_ok=True)
        logged_config_path = output_version_dir / CONFIG_FILE_NAME
        with open(logged_config_path, 'w') as f_out:
            yaml.dump(config, f_out, default_flow_style=False, sort_keys=False)
        logger.info(f"Full configuration snapshot saved to {logged_config_path}")
        
        # Create success marker file
        with open(commit_success_file, 'w') as f_marker:
            f_marker.write(f"Commit successful at {datetime.datetime.now()}\nGit Hash: {git_hash}\nConfig: {logged_config_path.name}\n")
        logger.info(f"Git commit success marker created at {commit_success_file}")
        return True, logged_config_path
        
    except subprocess.CalledProcessError as e:
        logger.error(f"Git operation failed: {e}")
        logger.error(f"Stdout: {e.stdout}")
        logger.error(f"Stderr: {e.stderr}")
        return False, None
    except Exception as e:
        logger.error(f"An unexpected error occurred during git commit and log: {e}")
        return False, None

def get_stage_script_path(config, git_repo_path):
    """Gets the absolute path to the stage script."""
    # This uses the JobSubmitter's method, which should be robust
    relative_script_path = JobSubmitter(config_path=config["config_path"], git_repo_path=git_repo_path).get_stage_script() 
    # job_submitter.get_stage_script() now returns an absolute path
    return Path(relative_script_path)

def run_validation(config, runs_dir, run_ids=None, run_range=None):
    """Run validation and return results."""
    logger.info("Loading validation library...")
    validation_path = Path(__file__).resolve().parent.parent / 'simulation' / 'validation'
    sys.path.insert(0, str(validation_path))
    
    try:
        from validation_lib import validate_stage, load_validation_rules
        
        rules_path = validation_path / 'validation_rules.yaml'
        if not rules_path.exists():
            logger.error(f"Validation rules not found: {rules_path}")
            return None
            
        logger.info(f"Loading validation rules from: {rules_path}")
        validation_rules = load_validation_rules(rules_path)
        
        # Log run filtering info
        if run_ids is not None:
            logger.info(f"Validating {len(run_ids)} specific runs: {run_ids}")
        elif run_range is not None:
            start, end = run_range
            logger.info(f"Validating run range: {start} to {end-1}")
        else:
            logger.info(f"Validating all runs in: {runs_dir}")
        
        result = validate_stage(
            runs_dir=Path(runs_dir),
            stage=config['stage'],
            validation_rules=validation_rules,
            run_ids=run_ids
        )
        
        # Save report
        report_dir = Path(runs_dir).parent / 'validation_reports'
        report_dir.mkdir(exist_ok=True, parents=True)
        report_path = report_dir / f"validation_report_{config['stage']}.json"
        with open(report_path, 'w') as f:
            json.dump(result, f, indent=2)
        logger.info(f"Validation report saved to: {report_path}")
        
        return result
        
    except Exception as e:
        logger.error(f"Validation failed with error: {e}")
        logger.exception("Full traceback:")
        return None

def run_guardian(validation_result, config, runs_dir):
    """Run guardian decision logic and return decision."""
    if validation_result is None:
        logger.error("Cannot run guardian without validation results")
        return {'action': 'FAIL', 'exit_code': 1, 'reason': 'Validation failed to run'}
    
    logger.info("Loading error guardian...")
    validation_path = Path(__file__).resolve().parent.parent / 'simulation' / 'validation'
    
    try:
        from error_guardian import make_decision, load_guardian_policy
        
        policy_path = validation_path / 'guardian_policy.yaml'
        if not policy_path.exists():
            logger.error(f"Guardian policy not found: {policy_path}")
            return {'action': 'FAIL', 'exit_code': 1, 'reason': 'Policy file missing'}
            
        logger.info(f"Loading guardian policy from: {policy_path}")
        guardian_policy = load_guardian_policy(policy_path)
        
        retry_count = int(os.environ.get('SLURM_RESTART_COUNT', '0'))
        max_retries = guardian_policy.get('retry_policy', {}).get('max_retries', 3)
        
        logger.info(f"Making guardian decision (retry {retry_count}/{max_retries})...")
        decision = make_decision(
            validation_result=validation_result,
            runs_dir=Path(runs_dir),
            guardian_policy=guardian_policy,
            retry_count=retry_count,
            max_retries=max_retries
        )
        
        return decision
        
    except Exception as e:
        logger.error(f"Guardian decision failed with error: {e}")
        logger.exception("Full traceback:")
        return {'action': 'FAIL', 'exit_code': 1, 'reason': f'Guardian error: {e}'}

def cli_utils_git_root():
    return get_git_root(Path(__file__).resolve())


def run_interactive(config, config_path_arg, stage_script_path, run_id=None):
    """Runs the stage script interactively with integrated validation + guardian.

    run_id: run ONE numbered run of the version directory (runs/<run_id>) with
    exactly the arguments a batch task gets (--output <runs> --output-subdir N
    --seed <dataset>_<version>_runN). Lets an interactive allocation drive
    several runs in parallel, one run_stage per run, without debug_output_dir.
    """
    
    # Check if validation is enabled (default: true). Skip for interactive debug runs
    # (debug_output_dir): the production validator expects numbered run subdirs
    # (runs/0, runs/1, ...), which a single debug run directory does not have.
    validation_config = config.get('validation_config') or {}
    validation_enabled = validation_config.get('enabled', True) and not config.get("debug_output_dir")
    
    logger.info("=" * 80)
    logger.info(f"STAGE: {config['stage']}")
    logger.info(f"VALIDATION: {'ENABLED' if validation_enabled else 'DISABLED'}")
    logger.info("=" * 80)

    # Create necessary output directories
    debug_output_dir = config.get("debug_output_dir")
    if debug_output_dir:
        run_dir = Path(debug_output_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Using custom debug output directory from config: {run_dir}")
        output_subdir = None
    else:
        logger.info("Creating output directories for interactive run...")
        directories = cli_utils.create_necessary_directories(config)
        run_dir = directories["run_dir"]
        output_subdir = "all" if run_id is None else str(run_id)

    # ===== PHASE 1: Execute Stage =====
    logger.info("")
    logger.info("=" * 80)
    logger.info(f"PHASE 1: Executing stage - {config['stage']}")
    logger.info("=" * 80)
    logger.info(f"Using script: {stage_script_path}")
    
    stage_success = False
    stage_exit_code = 1
    t_start = time.time()

    # Provenance (v23): production configs need a numbered run (or chunk). Order of writes:
    #   1. the unit lock (exclusive create; a concurrent attempt is refused before it writes anything),
    #   2. the version must not be frozen or finalized (checked after the lock: two-phase with the finalizer),
    #   3. an accepted unit is never rerun unless COLLIDERML_REPLACE_ACCEPTED names it,
    #   4. the attempt record ("started"), so retries get distinct numbers and a killed wrapper leaves it,
    #   5. per-run stages write into a private attempt directory; outputs are promoted after exit 0.
    prov = config.get("provenance") or {}
    if not prov.get("record") and not config.get("debug_output_dir"):
        try:
            vd = cli_utils.get_version_directory(config)
        except ValueError:
            vd = None
        if vd is not None and (vd / ".provenance_required").exists():
            logger.error(f"{vd} requires provenance-recording configs (.provenance_required); refusing")
            sys.exit(7)
    attempt_path = None
    attempt_dir = None
    stage_output_dir = run_dir
    if prov.get("record"):
        if run_id is None:
            logger.error("provenance.record needs --run-list N (one numbered run or chunk); refusing")
            sys.exit(2)
        import run_provenance
        import attempt_isolation
        is_post = config["stage"] in cli_utils.POSTPROCESSING_STAGES
        version_dir = cli_utils.get_version_directory(config)
        prov_dir, stem = run_provenance.unit_paths(Path(run_dir), version_dir, int(run_id), is_post, config["stage"])
        # the unit lock and the freeze check run inside the version's control lock, which reconcile (reclaim,
        # cleanup, rollback) and the finalizer (freeze + lock scan) also hold (Codex re-review finding 4)
        ctl = run_provenance.ControlLock(version_dir, f"run_stage {config['stage']} {run_id}")
        if not ctl.acquire():
            logger.error(f"{ctl.path} is held (reconcile or finalization in progress); refusing (nothing written)")
            sys.exit(5)
        try:
            try:
                unit_lock = run_provenance.acquire_unit_lock(prov_dir, stem)
            except FileExistsError:
                logger.error(f"another attempt of {stem} holds {prov_dir / (stem + '.lock')}; refusing (nothing written)")
                sys.exit(5)
            frozen = run_provenance.frozen_error(version_dir)
            if frozen:
                unit_lock.unlink()
                logger.error(f"{frozen}; refusing")
                sys.exit(7)
        finally:
            ctl.release()
        last_path, last = run_provenance.latest_record(prov_dir, stem)
        replacing = None
        # any accepted attempt in the unit's history counts, not only the latest one: after an interrupted
        # replacement the latest record is "interrupted", and a plain retry must not overwrite accepted bytes
        accepted_before = [p for p in run_provenance.attempt_records(prov_dir, stem)
                           if run_provenance.is_accepted(run_provenance.latest_record_at(p))]
        if accepted_before:
            last_path = accepted_before[-1]
            if os.environ.get("COLLIDERML_REPLACE_ACCEPTED") != str(run_id):
                unit_lock.unlink()
                logger.error(f"{stem}: attempt {last_path.name} is accepted; a rerun needs "
                             f"COLLIDERML_REPLACE_ACCEPTED={run_id} (invalidates every downstream acceptance); refusing")
                sys.exit(6)
        if accepted_before:
            replacing = last_path.name
        attempt_path = run_provenance.reserve_attempt(config, Path(run_dir), version_dir, int(run_id), is_post)
        logger.info(f"Provenance attempt reserved: {attempt_path}")
        attempt_no = int(attempt_path.stem.rsplit("attempt", 1)[1])
        # every unit gets its attempt directory (per-run stages work in it; the packager keeps its promotion journal
        # and the replaced generation there): <version>/.attempts/<stage>/<unit>.a<K>
        unit_attempt_dir = attempt_isolation.attempt_root(version_dir, config["stage"], int(run_id), attempt_no)
        os.environ["COLLIDERML_ATTEMPT_DIR"] = str(unit_attempt_dir)
        os.environ["COLLIDERML_ATTEMPT"] = str(attempt_no)
        os.environ["COLLIDERML_UNIT"] = str(run_id)
        pre_inputs = None
        if not is_post and prov.get("isolate_attempts", True):
            attempt_dir = attempt_isolation.attempt_root(version_dir, config["stage"], int(run_id), attempt_no)
            try:
                linked = attempt_isolation.prepare(Path(run_dir) / str(run_id), attempt_dir / str(run_id),
                                                   attempt_isolation.top_names(prov.get("inputs")))
            except OSError as e:
                run_provenance.write_record(attempt_path, {"stage": config["stage"], "unit": int(run_id), "return_code": 8,
                                                           "refused": f"attempt directory: {e}", "git": {"sha": "n/a"}})
                unit_lock.unlink()
                logger.error(f"cannot prepare the attempt directory {attempt_dir}: {e}; refusing")
                sys.exit(8)
            stage_output_dir = attempt_dir
            logger.info(f"Attempt directory {attempt_dir / str(run_id)} (inputs linked: {linked})")
            # the consumed generation is hashed BEFORE the stage runs, from the pinned links; each entry keeps the
            # realpath of the run-dir entry it was pinned from (the audit binds it to that producer output)
            pins = attempt_isolation.pinned_inputs(attempt_dir)
            pre_inputs = run_provenance.hash_paths(attempt_dir / str(run_id), prov.get("inputs"))
            for e in pre_inputs:
                if e.get("path") in (pins.get("files") or {}):
                    e["realpath"] = pins["files"][e["path"]]
                    e["pinned"] = "symlink" if e["path"] in (pins.get("fallback") or []) else "hardlink"
            run_provenance.set_status(attempt_path, "started", attempt_dir=str(attempt_dir), inputs_linked=linked,
                                      replaces_accepted=replacing, inputs_hashed_before_execution=pre_inputs)

    try:
        command_info = cli_utils.build_stage_command(
            config=config,
            config_path=config_path_arg,
            stage_script_path=stage_script_path,
            output_dir=stage_output_dir,
            output_subdir=output_subdir,
            execution_mode="interactive"
        )
        
        final_command_str = command_info["full_command"]
        
        if command_info["use_shifter"]:
            logger.info(f"Running stage '{config['stage']}' with shifter container.")
        else:
            logger.info(f"Running stage '{config['stage']}' in regular environment.")
        
        if not command_info["env_setup_commands"]:
            logger.warning("No environment setup commands found. Running script in current environment.")
        
        logger.info(f"Executing command: {final_command_str}")
        
        # Run stage (don't exit on error if validation is enabled)
        process = subprocess.run(final_command_str, shell=True, check=False)
        stage_exit_code = process.returncode
        
        if stage_exit_code == 0:
            logger.info(f"✓ Stage '{config['stage']}' completed successfully.")
            stage_success = True
        else:
            logger.warning(f"✗ Stage '{config['stage']}' failed with exit code: {stage_exit_code}")
            stage_success = False
            
    except FileNotFoundError:
        logger.error(f"Error: Stage script {stage_script_path} not found.")
        stage_exit_code = 1
        stage_success = False
    except Exception as e:
        logger.error(f"Error building/executing command: {e}")
        logger.exception("Full traceback:")
        stage_exit_code = 1
        stage_success = False
    
    if stage_exit_code < 0:  # killed by a signal: report it as the shell would
        stage_exit_code = 128 - stage_exit_code

    # One provenance record per run (or chunk) and attempt, failed attempts included.
    # A record that cannot be written exits 3; a record with missing evidence (declared output
    # absent, unhashed file, unknown image, unreadable stage JSON) turns a task exit 0 into 4.
    task_rc = stage_exit_code
    if attempt_path is not None:
        try:
            promotion = None
            if is_post:
                base = version_dir
            elif attempt_dir is None:
                base = Path(run_dir) / str(run_id)
            elif stage_exit_code == 0:
                # validate the candidate generation in its own directory first (every declared output present
                # and hashed, embedded stage record ok); only a complete candidate is promoted
                work_n, run_n = attempt_dir / str(run_id), Path(run_dir) / str(run_id)
                container0, _ = cli_utils.resolve_stage_container(config, config["stage"])
                pre = run_provenance.build_record(
                    config=config, config_path=config_path_arg, unit=int(run_id), rc=0, t_start=t_start,
                    t_end=time.time(), repo=cli_utils_git_root(), base=work_n, container=container0,
                    env_setup_path=Path(__file__).resolve().parent / "env_setup.yaml")
                pre_problems = run_provenance.record_problems(pre)
                # the code identity of the record must be the one the preflight approved, before anything is promoted
                pre_problems += run_provenance.code_identity_problems(
                    prov, pre.get("git"), os.environ.get("COLLIDERML_APPROVED_SHA"))
                if pre_problems:
                    logger.error(f"candidate outputs incomplete, nothing promoted: {pre_problems}")
                    stage_exit_code = 4
                    base = work_n
                else:
                    # record the plan first ("promoting"), then one rename per top-level entry; replaced entries
                    # are kept in <attempt>/replaced/ (never purged while this generation is not accepted)
                    the_plan = attempt_isolation.plan(work_n, run_n, attempt_isolation.top_names(prov.get("outputs")),
                                                      inputs=linked)
                    run_provenance.set_status(attempt_path, "promoting", promotion_plan=the_plan)
                    promotion = attempt_isolation.promote(work_n, run_n, the_plan, attempt_dir / "replaced",
                                                          journal_dir=attempt_dir,
                                                          journal_extra={"stage": config["stage"], "unit": int(run_id),
                                                                         "record": str(attempt_path)})
                    base = run_n
            else:
                base = attempt_dir / str(run_id)   # a failed attempt is recorded from its own directory
            container, _ = cli_utils.resolve_stage_container(config, config["stage"])
            rec = run_provenance.build_record(
                config=config, config_path=config_path_arg, unit=int(run_id), rc=stage_exit_code,
                t_start=t_start, t_end=time.time(), repo=cli_utils_git_root(),
                base=base, container=container,
                env_setup_path=Path(__file__).resolve().parent / "env_setup.yaml",
            )
            if attempt_dir is not None:
                rec["attempt_dir"] = str(attempt_dir)
                rec["promotion"] = promotion
                rec["replaces_accepted"] = replacing
                if pre_inputs is not None:
                    rec["inputs"] = pre_inputs          # the consumed generation, hashed before execution
            if is_post:
                # packaging: exactly the files this chunk wrote, as listed in its own manifest (a window glob
                # would also catch carried parent shards, e.g. truth/particles events1000-1999)
                man = rec.get("container_record") or {}
                outs = sorted((man.get("outputs") or {}).keys())
                rec["outputs"] = run_provenance.hash_paths(version_dir, outs) if outs else \
                    [{"pattern": "chunk manifest outputs", "missing": True}]
                for e in rec["outputs"]:
                    mo = man.get("outputs") or {}
                    meta = mo.get(str(version_dir / e["path"])) or mo.get(e.get("realpath") or "") or {} if e.get("path") else {}
                    if e.get("sha256") and meta and e["sha256"] != meta.get("sha256"):
                        e["error"] = "sha256 differs from the chunk manifest"; e.pop("sha256")
                rec["replaces_accepted"] = replacing
            rec["task_return_code"] = task_rc
            problems = run_provenance.record_problems(rec)
            if problems and stage_exit_code == 0:
                logger.error(f"Provenance record incomplete, failing the run: {problems}")
                stage_exit_code = 4
            rec["return_code"] = stage_exit_code
            jdoc = run_provenance.read_journal(unit_attempt_dir)
            if jdoc and jdoc.get("state") == "started" and stage_exit_code != 0:
                # a failed attempt whose promotion started (packager crash mid-promotion, or an incomplete
                # record): back to the previous complete generation before the record is written
                rec["promotion_rolled_back"] = attempt_isolation.rollback(unit_attempt_dir)
            run_provenance.write_record(attempt_path, rec)
            logger.info(f"Provenance record: {attempt_path}")
            if jdoc and jdoc.get("state") == "started" and stage_exit_code == 0:
                attempt_isolation.complete_journal(unit_attempt_dir)
            if attempt_dir is not None and stage_exit_code == 0:
                attempt_isolation.cleanup(attempt_dir)
            elif is_post and stage_exit_code == 0 and unit_attempt_dir.exists():
                attempt_isolation.cleanup(unit_attempt_dir)   # a closed journal without a replaced generation
        except Exception as e:
            logger.error(f"Provenance record failed: {e}")
            logger.exception("Full traceback:")
            try:
                if (run_provenance.read_journal(unit_attempt_dir) or {}).get("state") == "started":
                    logger.error(f"promotion interrupted, rolled back: {attempt_isolation.rollback(unit_attempt_dir)}")
            except Exception as e2:  # noqa: BLE001
                logger.error(f"rollback failed (reconcile rolls the journal back): {e2}")
            if stage_exit_code == 0:
                stage_exit_code = 3
        finally:
            unit_lock.unlink()

    # If validation is disabled, exit with stage result
    if not validation_enabled:
        logger.info(f"Validation disabled. Exiting with stage exit code: {stage_exit_code}")
        sys.exit(stage_exit_code)
    
    # ===== PHASE 2: Validate Outputs =====
    logger.info("")
    logger.info("=" * 80)
    logger.info("PHASE 2: Validating outputs")
    logger.info("=" * 80)
    
    validation_result = run_validation(config, run_dir)
    
    if validation_result:
        logger.info(f"Validation status: {validation_result.get('status', 'UNKNOWN')}")
        logger.info(f"Total runs: {validation_result.get('total_runs', 0)}")
        logger.info(f"Successful: {validation_result.get('successful_runs', 0)}")
        logger.info(f"Failed: {validation_result.get('failed_runs', 0)}")
        if validation_result.get('failed_runs', 0) > 0:
            logger.info(f"Failure rate: {validation_result.get('failure_rate', 0):.1f}%")
    
    # ===== PHASE 3: Guardian Decision =====
    logger.info("")
    logger.info("=" * 80)
    logger.info("PHASE 3: Error guardian decision")
    logger.info("=" * 80)
    
    decision = run_guardian(validation_result, config, run_dir)
    
    logger.info(f"Guardian action: {decision.get('action', 'UNKNOWN')}")
    logger.info(f"Reason: {decision.get('reason', 'No reason provided')}")
    logger.info(f"Exit code: {decision.get('exit_code', 1)}")
    
    # Display any actions taken
    if 'actions_taken' in decision and decision['actions_taken']:
        logger.info("Actions taken:")
        for action in decision['actions_taken']:
            logger.info(f"  - {action}")
    
    logger.info("")
    logger.info("=" * 80)
    logger.info(f"INTERACTIVE RUN COMPLETE - Exiting with code {decision['exit_code']}")
    logger.info("=" * 80)
    
    # Exit with the task's own return code when it failed: the guardian decides about
    # the run directory, it must not turn a failed task into a successful exit.
    final_code = stage_exit_code if stage_exit_code != 0 else decision['exit_code']
    sys.exit(final_code)

def main():
    parser = argparse.ArgumentParser(description="Run a ColliderML data production stage.")
    parser.add_argument("configs", nargs='+', help="Path(s) to YAML configuration file(s). Multiple configs will be combined into one SLURM job.")
    parser.add_argument("--execution-mode", choices=["interactive", "monolithic_slurm", "distributed_slurm", "multi_node_slurm"], 
                        default=None, help="Override execution mode (optional). If not set, derived from config or defaults to distributed_slurm if ambiguous.")
    parser.add_argument("--dry-run", action="store_true", help="Perform a dry run. For SLURM modes, saves batch scripts instead of submitting.")
    parser.add_argument("--force-commit", action="store_true", help="Force git commit even if no changes are detected or if a previous commit marker exists for this version.")
    parser.add_argument("--run-range", type=int, nargs=2, metavar=('START', 'END'),
                       help="Range of runs to process for distributed modes (START inclusive, END exclusive). Overrides config if set.")
    parser.add_argument("--run-list", type=int, nargs='+', metavar='RUN_ID',
                       help="List of specific run IDs to process for distributed modes. Overrides config if set.")
    parser.add_argument("--allow-master", action="store_true", help="Allow running on master/main branch.")
    
    args = parser.parse_args()

    # --- 1. Load all configs and apply processing ---
    env_config_path = Path(__file__).resolve().parent / "env_setup.yaml"
    
    configs = []
    for config_path in args.configs:
        try:
            config = cli_utils.load_and_process_config(config_path, env_config_path)
            logger.info(f"Successfully loaded and processed configuration from: {config_path}")
            configs.append(config)
        except FileNotFoundError:
            logger.error(f"Configuration file not found: {config_path}")
            sys.exit(1)
        except yaml.YAMLError as e:
            logger.error(f"Error parsing YAML configuration file {config_path}: {e}")
            sys.exit(1)
        except Exception as e:
            logger.error(f"Error processing configuration file {config_path}: {e}")
            sys.exit(1)
    
    if not env_config_path.exists():
        logger.warning(f"{env_config_path} not found. Ensure environment is configured if needed.")
    
    # For backward compatibility, use first config for git root detection
    config = configs[0]
    # .provenance_required (v23): checked for every config before the first write of any entry point (config
    # snapshots, directories, logs); Codex re-review finding 6
    import run_provenance as _rp
    for _c in configs:
        _err = _rp.provenance_required_error(_c) or _rp.launch_record_error(_c)   # r9 H4: pinned launch record
        if _err:
            logger.error(_err)
            sys.exit(7)
    # under a launch record, the per-unit rule of the drivers (first-block hold, stop rule, upstream) also holds for
    # a direct run_stage.py call
    if os.environ.get(_rp.LAUNCH_RECORD_ENV) and args.run_list:
        for _p in args.configs:
            if subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "production" / "v23_control.py"),
                               "unit-check", os.environ[_rp.LAUNCH_RECORD_ENV], "--config", str(_p),
                               "--units", ",".join(map(str, args.run_list))]).returncode:
                logger.error(f"unit-check refused {args.run_list} of {_p}")
                sys.exit(7)

    # --- 2. Determine Software Repo Path and Perform Git Commit ---
    git_repo_path = cli_utils.get_git_root(Path(__file__).resolve())
    if git_repo_path:
        # Check if we're on master/main branch 
        try:
            current_branch_cmd = ["git", "-C", str(git_repo_path), "rev-parse", "--abbrev-ref", "HEAD"]
            current_branch_name = subprocess.check_output(current_branch_cmd, text=True, cwd=git_repo_path).strip()
            
            if current_branch_name in ["master", "main"] and not args.allow_master:
                logger.error(f"Cannot run jobs on '{current_branch_name}' branch. Use a config branch or --allow-master flag.")
                sys.exit(1)
                
        except subprocess.CalledProcessError:
            logger.warning("Could not determine git branch, continuing...")

    # --- 3. Perform Git Commit and Save Configs ---
    # Git commit is performed once, but ALL configs are ALWAYS saved to their directories
    processed_config_paths = []
    if git_repo_path:
        # Perform git commit once using first config
        success, first_processed_config_path = cli_utils.git_commit_and_log_config(
            configs[0], args.configs[0], git_repo_path, args.force_commit
        )
        if not success:
            logger.error("Failed to perform git commit and log configuration. Exiting.")
            sys.exit(1)
        processed_config_paths.append(first_processed_config_path)
        logger.info("Git commit successful.")
        logger.info(f"Config 1/{len(configs)} saved to: {first_processed_config_path}")
        
        # For additional configs (if multi-config), ALWAYS save config snapshots to their directories
        if len(configs) > 1:
            logger.info(f"Saving {len(configs)-1} additional config(s)...")
            for i in range(1, len(configs)):
                cfg = configs[i]
                cfg_path = args.configs[i]
                # Always save config snapshot (git commit already done for repo)
                output_version_dir = cli_utils.get_version_directory(cfg)
                output_version_dir.mkdir(parents=True, exist_ok=True)
                config_snapshot_dir = output_version_dir / "configs"
                config_snapshot_dir.mkdir(parents=True, exist_ok=True)
                logged_config_path = config_snapshot_dir / Path(cfg_path).name
                
                # Create clean copy without env_setup and ALWAYS write it
                clean_config = {k: v for k, v in cfg.items() if k != 'env_setup'}
                with open(logged_config_path, 'w') as f_out:
                    yaml.dump(clean_config, f_out, default_flow_style=False, sort_keys=False)
                processed_config_paths.append(logged_config_path)
                logger.info(f"Config {i+1}/{len(configs)} saved to: {logged_config_path}")
    else:
        if any((c.get("provenance") or {}).get("require_pushed_commit") for c in configs):
            logger.error("provenance.require_pushed_commit but no git checkout found; refusing")
            sys.exit(1)
        # No git repo - still save configs to their target locations
        logger.warning("No git repository found. Saving configs without git tracking.")
        for i, (cfg, cfg_path) in enumerate(zip(configs, args.configs)):
            output_version_dir = cli_utils.get_version_directory(cfg)
            output_version_dir.mkdir(parents=True, exist_ok=True)
            config_snapshot_dir = output_version_dir / "configs"
            config_snapshot_dir.mkdir(parents=True, exist_ok=True)
            logged_config_path = config_snapshot_dir / Path(cfg_path).name
            
            # Create clean copy without env_setup and ALWAYS write it
            clean_config = {k: v for k, v in cfg.items() if k != 'env_setup'}
            with open(logged_config_path, 'w') as f_out:
                yaml.dump(clean_config, f_out, default_flow_style=False, sort_keys=False)
            processed_config_paths.append(logged_config_path)
            logger.info(f"Config {i+1}/{len(configs)} saved to: {logged_config_path}")

    # --- 4. Determine Execution Mode --- 
    # Priority: CLI arg > config file > default (e.g., distributed_slurm)
    execution_mode = args.execution_mode
    if not execution_mode:
        execution_mode = config.get("job_config", {}).get("execution_mode", "distributed_slurm")
    
    # For multi-config, enforce multi_node_slurm mode
    if len(configs) > 1:
        if execution_mode != "multi_node_slurm":
            logger.error(
                f"Multi-config jobs only support multi_node_slurm mode. "
                f"Current mode: {execution_mode}. Use --execution-mode multi_node_slurm or set in config."
            )
            sys.exit(1)
        logger.info(f"Multi-config mode: combining {len(configs)} configs into single SLURM job")
    
    logger.info(f"Effective execution mode: {execution_mode}")
    if len(configs) > 1 and any((c.get("provenance") or {}) for c in configs):
        logger.error("provenance configs cannot be combined in a multi-config job; refusing")
        sys.exit(2)
    if (config.get("provenance") or {}).get("record") and execution_mode != "interactive":
        logger.error("provenance.record is implemented for the interactive per-run path only "
                     "(run_runs_interactive.sh / run_blocks_multinode.sh); refusing " + execution_mode)
        sys.exit(2)

    # --- 5. Execute based on mode ---
    if len(configs) > 1:
        # Multi-config mode - combine multiple stages into one job
        from multi_config_job import MultiConfigJobSubmitter
        
        try:
            multi_submitter = MultiConfigJobSubmitter(
                config_paths=[str(p) for p in processed_config_paths],
                config_dicts=configs,
                git_repo_path=git_repo_path,
                dry_run=args.dry_run
            )
            
            job_ids = multi_submitter.submit()
            
            if not args.dry_run and job_ids:
                logger.info(f"Submitted combined multi-config job with ID: {job_ids[0]}")
                
            # Submit validation jobs for each stage
            validation_ids = multi_submitter.submit_validation_jobs(job_ids)
            if validation_ids and not args.dry_run:
                logger.info(f"Submitted {len(validation_ids)} validation jobs")
            elif args.dry_run:
                logger.info(f"Dry run completed. Scripts saved in: {multi_submitter.dry_run_dir}")
                
        except Exception as e:
            logger.error(f"Error in multi-config job submission: {e}")
            import traceback
            logger.error(traceback.format_exc())
            sys.exit(1)
            
    elif execution_mode == "interactive":
        # Single-config interactive mode
        try:
            stage_script_path = cli_utils.get_stage_script_path(config, git_repo_path)
            # Use processed config if available, otherwise fall back to original
            config_to_use = processed_config_paths[0] if processed_config_paths else args.configs[0]
            run_id = None
            if args.run_list:
                if len(args.run_list) != 1 or config.get("debug_output_dir"):
                    logger.error("interactive mode takes exactly one --run-list id and no debug_output_dir")
                    sys.exit(1)
                run_id = args.run_list[0]
            run_interactive(config, config_to_use, stage_script_path, run_id=run_id)
        except (ValueError, FileNotFoundError) as e:
            logger.error(f"Failed to locate script for interactive execution: {e}")
            sys.exit(1)

    elif execution_mode in ["monolithic_slurm", "distributed_slurm", "multi_node_slurm"]:
        # For SLURM modes, use JobSubmitter
        try:
            # Pass run_range and run_list from CLI args to JobSubmitter if provided
            submitter_run_range = args.run_range if args.run_range else None
            submitter_run_list = args.run_list if args.run_list else None
            
            # Start with the processed config (which has env_setup defaults applied)
            effective_config = config.copy()
            
            # For monolithic_slurm mode, we ensure n_runs and runs_per_node are suitable
            if execution_mode == "monolithic_slurm":
                if "job_config" not in effective_config:
                    effective_config["job_config"] = {}
                if "n_runs" not in effective_config["job_config"] or effective_config["job_config"]["n_runs"] > 1:
                    logger.info("Setting n_runs=1 for monolithic_slurm mode (if not already 1)")
                    effective_config["job_config"]["n_runs"] = 1
                if "runs_per_node" not in effective_config["job_config"]:
                    logger.info("Setting runs_per_node=1 for monolithic_slurm mode")
                    effective_config["job_config"]["runs_per_node"] = 1
                
                # Write temporary config file if we made changes
                if effective_config != config:
                    temp_config_path = Path(args.configs[0]).with_suffix('.monolithic.yaml')
                    with open(temp_config_path, 'w') as f:
                        yaml.dump(effective_config, f, default_flow_style=False, sort_keys=False)
                    logger.info(f"Created temporary modified config for monolithic mode: {temp_config_path}")
                    config_path_for_submitter = str(temp_config_path)
                else:
                    # Use processed config if available, otherwise fall back to original
                    config_path_for_submitter = str(processed_config_paths[0]) if processed_config_paths else args.configs[0]
            else:
                # Use processed config if available, otherwise fall back to original
                config_path_for_submitter = str(processed_config_paths[0]) if processed_config_paths else args.configs[0]

            # Initialize JobSubmitter with processed config
            job_submitter = JobSubmitter(
                config_path=config_path_for_submitter,
                config_dict=effective_config,  # Pass the processed config with defaults applied
                git_repo_path=git_repo_path,
                dry_run=args.dry_run,
                run_range=submitter_run_range,
                run_list=submitter_run_list
            )
            logger.info("JobSubmitter initialized.")
            
            # Execute based on mode
            if execution_mode == "monolithic_slurm":
                logger.info(f"Preparing for monolithic SLURM submission for stage: {config['stage']}")
                # In future, we could add a dedicated submit_monolithic_job method to JobSubmitter
                if job_submitter.n_nodes == 1:
                    logger.info("Using standard submit_jobs for monolithic job submission (n_nodes=1).")
                    job_ids = job_submitter.submit_jobs()
                    if not args.dry_run and job_ids:
                        logger.info(f"Submitted monolithic job with ID: {job_ids[0]} (with integrated validation)")
                    elif args.dry_run:
                        logger.info(f"Dry run for monolithic SLURM completed. Script saved in {job_submitter.dry_run_dir}")
                else:
                    logger.error("Configuration resulted in n_nodes > 1, which is inconsistent with monolithic_slurm mode.")
                    sys.exit(1)
            elif execution_mode == "distributed_slurm":
                logger.info(f"Preparing for distributed SLURM submission for stage: {config['stage']}")
                job_ids = job_submitter.submit_jobs()
                if not args.dry_run and job_ids:
                    logger.info(f"Submitted {len(job_ids)} distributed production jobs with integrated validation.")
                elif args.dry_run:
                    logger.info(f"Dry run for distributed SLURM completed. Scripts saved in: {job_submitter.dry_run_dir}")
            else:  # multi_node_slurm
                logger.info(f"Preparing for single multinode SLURM submission for stage: {config['stage']}")
                job_ids = job_submitter.submit_multi_node_job()
                if not args.dry_run and job_ids:
                    logger.info(f"Submitted multinode production job with integrated validation.")
                elif args.dry_run:
                    logger.info(f"Dry run for multinode SLURM completed. Script saved in: {job_submitter.dry_run_dir}")
                        
            # Clean up temporary config file if created
            if execution_mode == "monolithic_slurm" and effective_config != config:
                try:
                    if os.path.exists(temp_config_path):
                        os.remove(temp_config_path)
                        logger.info(f"Removed temporary config file: {temp_config_path}")
                except Exception as e:
                    logger.warning(f"Failed to remove temporary config file: {e}")
                    
        except Exception as e:
            logger.error(f"Error in SLURM job submission: {e}")
            import traceback
            logger.error(traceback.format_exc())
            sys.exit(1)
    else:
        logger.error(f"Unknown execution mode: {execution_mode}")
        sys.exit(1)

    logger.info(f"run_stage.py finished for stage '{config['stage']}'.")

if __name__ == "__main__":
    main() 