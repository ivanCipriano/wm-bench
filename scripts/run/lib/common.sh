#!/usr/bin/env bash
# Shared checks and helpers for the scripts in scripts/run/.
#
# Source it from a phase script, after `set -euo pipefail`:
#
#   source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
#
# Conventions enforced here (see scripts/run/README.md):
#   - default mode only shows what would happen; jobs are submitted only with --run;
#   - at most 10 jobs per user in the queue (queued + running, any branch or folder);
#   - nothing is overwritten: logs and test folders get a new timestamped name, and the
#     script stops if that name already exists; `force=true` and `--allow-concurrent` are refused;
#   - partition, account, QoS and time limits are not set here: `bench submit` takes them from
#     configs/slurm/partitions.yaml and configs/cluster/*.yaml.

# ---------------------------------------------------------------- settings
export WMB="${WMB:-/mnt/beegfs/did_tesi_nlp_330/icipriano/wm_bench}"
USER="${USER:-$(id -un)}"
export USER
# $USER as used in log names (characters other than letters, digits, '.', '_', '-' become '_').
RUN_USER_TAG="${USER//[^A-Za-z0-9_.-]/_}"
RUN_MAX_JOBS=10
RUN_PYTHON_VERSION="3.11"
RUN_LOG_DIR="${RUN_LOG_DIR:-$WMB/logs/run}"
RUN_TEST_PARENT="$WMB/_prove_pulizia"
RUN_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

# Filled by run_parse_common.
RUN_MODE="show"          # show | run
RUN_TEST_ROOT=""         # non-empty in test mode
RUN_ARGS=()              # arguments left for the phase script
BENCH_OVERRIDES=()       # Hydra overrides added in test mode

# ---------------------------------------------------------------- messages
run_info() { printf '[run] %s\n' "$*"; }
run_warn() { printf '[run] WARNING: %s\n' "$*" >&2; }
run_die() {
    printf '[run] ERROR: %s\n' "$*" >&2
    exit 1
}

# ---------------------------------------------------------------- options
# Parse the options shared by all phase scripts and keep the rest in RUN_ARGS.
#   --run         submit for real (default: show only)
#   --test-root   test mode: code of this checkout, outputs in a new folder (see run_test_mode)
#   -h | --help   handled by the caller (run_parse_common returns 2)
run_parse_common() {
    RUN_ARGS=()
    local arg
    # Two historical scripts recompute completed results when FORCE=1 (submit_hpo_l2.sh tune,
    # submit_l3.sh data): refuse FORCE whatever its value, before anything is called.
    if [ -n "${FORCE+x}" ]; then
        run_die "the FORCE variable is set ('$FORCE'): unset it (unset FORCE); these scripts never recompute completed results"
    fi
    for arg in "$@"; do
        case "$arg" in
            --run) RUN_MODE="run" ;;
            --test-root) RUN_TEST_ROOT="pending" ;;
            -h | --help) return 2 ;;
            force=* | +force=* | ++force=*)
                run_die "'$arg' is not allowed: completed cells are never recomputed by these scripts" ;;
            --allow-concurrent)
                run_die "'--allow-concurrent' is not allowed: it could run the same cells twice" ;;
            *) RUN_ARGS+=("$arg") ;;
        esac
    done
    return 0
}

# ---------------------------------------------------------------- environment checks
# Stop unless the script runs on the cluster, from the repository root, with bench-core.
run_check_environment() {
    local need_slurm="${1:-yes}"
    [ "$(pwd -P)" = "$(cd "$RUN_REPO_ROOT" && pwd -P)" ] \
        || run_die "run this script from the repository root: cd $RUN_REPO_ROOT"
    [ -f configs/config.yaml ] || run_die "configs/config.yaml not found in $(pwd)"
    [ -d "$WMB" ] || run_die "WMB=$WMB does not exist"
    if [ "$need_slurm" = "yes" ]; then
        command -v sbatch >/dev/null 2>&1 || run_die "sbatch not found: run this on the cluster login node"
        command -v squeue >/dev/null 2>&1 || run_die "squeue not found: run this on the cluster login node"
    fi
    local py="$WMB/bench-core/bin/python"
    [ -x "$py" ] || run_die "bench-core interpreter not found: $py"
    local version
    version="$("$py" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
    [ "$version" = "$RUN_PYTHON_VERSION" ] \
        || run_die "bench-core runs Python $version, expected $RUN_PYTHON_VERSION"
    export PATH="$WMB/bench-core/bin:$PATH"
    command -v bench >/dev/null 2>&1 || run_die "the 'bench' command is not available in bench-core"
}

# Load the Apptainer module (needed only by phases that build or use the sandbox images).
run_check_apptainer() {
    if ! command -v apptainer >/dev/null 2>&1; then
        # shellcheck disable=SC1091
        module load apptainer/apptainer.module >/dev/null 2>&1 || true
    fi
    command -v apptainer >/dev/null 2>&1 || run_die "apptainer not found (module load apptainer/apptainer.module)"
}

# Print branch, commit and working-tree state; warn when the checkout has local changes,
# because every manifest written by a job records them (repo_dirty).
run_record_git_state() {
    run_info "repository: $RUN_REPO_ROOT"
    run_info "branch: $(git -C "$RUN_REPO_ROOT" branch --show-current 2>/dev/null || echo '?')"
    run_info "commit: $(git -C "$RUN_REPO_ROOT" rev-parse HEAD 2>/dev/null || echo '?')"
    local dirty
    dirty="$(git -C "$RUN_REPO_ROOT" status --porcelain --untracked-files=no 2>/dev/null || true)"
    if [ -n "$dirty" ]; then
        run_warn "the working tree has local changes; job manifests will record repo_dirty=true:"
        printf '%s\n' "$dirty" >&2
    else
        run_info "working tree: clean"
    fi
}

# ---------------------------------------------------------------- queue
# Number of free queue slots for this user (queued + running jobs count, from any folder).
run_free_slots() {
    local active
    active="$(squeue -h -u "$USER" 2>/dev/null | wc -l)"
    echo $((RUN_MAX_JOBS - active))
}

# Stop unless at least $1 slots are free. Prints the free slots on success.
run_require_slots() {
    local need="$1" free
    free="$(run_free_slots)"
    run_info "queue: $((RUN_MAX_JOBS - free)) job(s) of $USER queued or running, $free free slot(s) of $RUN_MAX_JOBS"
    if [ "$free" -lt "$need" ]; then
        run_die "not enough free queue slots: need $need, have $free. Nothing was submitted."
    fi
}

# ---------------------------------------------------------------- logs
# Start a new log file <phase>_<step>_<user>_<YYYYMMDD_HHMMSS>.log (the caller passes
# <phase>_<step>) and copy all output into it. The user is part of the name because several
# users may share $WMB. Stops if the file already exists (noclobber); never appends to a log.
run_start_log() {
    local phase="$1" stamp log
    stamp="$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$RUN_LOG_DIR"
    log="$RUN_LOG_DIR/${phase}_${RUN_USER_TAG}_${stamp}.log"
    ( set -o noclobber; : > "$log" ) 2>/dev/null || run_die "log file already exists: $log"
    RUN_LOG_FILE="$log"
    exec > >(tee -a "$RUN_LOG_FILE") 2>&1
    run_info "log: $RUN_LOG_FILE"
    run_info "mode: $RUN_MODE${RUN_TEST_ROOT:+ (test mode)}"
}

# ---------------------------------------------------------------- test mode
# Test mode: run the code of this checkout and write only under a new folder.
#   - WMB_REPO and PYTHONPATH point at this checkout, so `import bench` loads its code even if
#     bench-core has an editable install of another checkout;
#   - paths.repo, paths.artifacts and paths.tmp are overridden (BENCH_OVERRIDES);
#   - WMB_WRITE_ROOT makes the artifact store refuse any write outside the new folder.
# The folder is created only in run mode. Stops if the checks fail or if the folder already exists.
run_test_mode() {
    local stamp
    stamp="$(date +%Y%m%d_%H%M%S)"
    RUN_TEST_ROOT="$RUN_TEST_PARENT/$stamp"
    if [ "$RUN_MODE" = "run" ]; then
        mkdir -p "$RUN_TEST_PARENT"
        mkdir "$RUN_TEST_ROOT" 2>/dev/null \
            || run_die "test folder already exists or cannot be created: $RUN_TEST_ROOT"
    elif [ -e "$RUN_TEST_ROOT" ]; then
        run_die "test folder already exists: $RUN_TEST_ROOT"
    fi
    export WMB_REPO="$RUN_REPO_ROOT"
    export PYTHONPATH="$RUN_REPO_ROOT/src:$RUN_REPO_ROOT/packages/bench-contracts${PYTHONPATH:+:$PYTHONPATH}"
    export WMB_WRITE_ROOT="$RUN_TEST_ROOT"
    BENCH_OVERRIDES=(
        "paths.repo=$RUN_REPO_ROOT"
        "paths.artifacts=$RUN_TEST_ROOT/artifacts"
        "paths.tmp=$RUN_TEST_ROOT/tmp"
    )
    run_info "test folder: $RUN_TEST_ROOT"
    run_check_code_location
}

# Stop unless bench and bench_contracts are imported from this checkout.
run_check_code_location() {
    local where
    where="$(python -c 'import bench, bench_contracts; print(bench.__file__); print(bench_contracts.__file__)')" \
        || run_die "cannot import bench and bench_contracts"
    local line
    while IFS= read -r line; do
        case "$line" in
            "$RUN_REPO_ROOT"/*) run_info "code: $line" ;;
            *) run_die "code loaded from outside this checkout: $line" ;;
        esac
    done <<< "$where"
}

# ---------------------------------------------------------------- bench submit
# Show the plan of `bench submit` (always) and submit it only in run mode.
#   run_bench_submit <max_jobs_needed> <bench submit arguments...>
# The plan is printed first; in run mode the free slots are checked against the number of
# jobs in the plan, so chained CPU/GPU jobs are counted too.
run_bench_submit() {
    local plan njobs
    plan="$(bench submit --dry-run "$@" ${BENCH_OVERRIDES[@]+"${BENCH_OVERRIDES[@]}"})" || run_die "bench submit --dry-run failed"
    printf '%s\n' "$plan" | grep -v '^  parameters:' || true
    njobs="$(printf '%s\n' "$plan" | grep -c '^SLURM job ' || true)"
    if [ "$RUN_MODE" != "run" ]; then
        run_info "show mode: nothing submitted ($njobs job(s) planned). Add --run to submit."
        return 0
    fi
    [ "$njobs" -gt 0 ] || { run_info "nothing to submit"; return 0; }
    run_require_slots "$njobs"
    bench submit "$@" ${BENCH_OVERRIDES[@]+"${BENCH_OVERRIDES[@]}"}
}

# ---------------------------------------------------------------- argument checks
# Stop unless exactly $1 arguments were given (RUN_ARGS without the step), else print $2.
run_expect_args() {
    local want="$1" usage_line="$2"
    shift 2
    [ "$#" -eq "$want" ] || run_die "wrong arguments; usage: $usage_line"
}

# Stop unless $1 is a share K/M or K/M:k/m (see bench submit --share).
run_check_share() {
    [[ "$1" =~ ^[0-9]+/[0-9]+(:[0-9]+/[0-9]+)?$ ]] \
        || run_die "'$1' is not a share: expected K/M (e.g. 1/1 or 1/2) or K/M:k/m"
}

# Stop unless $1 is a method of the configuration (scripts/run/lib/matrix.py methods).
run_check_method() {
    local methods
    methods=" $(python "$RUN_REPO_ROOT/scripts/run/lib/matrix.py" methods) " \
        || run_die "cannot read the methods from the configuration"
    case "$methods" in
        *" $1 "*) ;;
        *) run_die "unknown method '$1'; methods:$methods" ;;
    esac
}

# ---------------------------------------------------------------- historical submit scripts
# Phases 10-80 call the scripts/submit_*.sh scripts that produced the results, unchanged:
#   run_historical <submit_ids file or -> scripts/submit_X.sh <arguments...>
# 1. in run mode, stop if no queue slot is free (those scripts would still submit one job);
# 2. JOBS = $JOBS if set, else the free slots (at least 1 for a plan);
# 3. print and run the script with --dry-run, and count the jobs of the plan: `bench submit`
#    sends up to JOBS jobs per resource profile (CPU, GPU), so the plan is the reliable count;
# 4. show mode stops here; run mode stops if the plan has more jobs than free slots;
# 5. if the script overwrites a file of $WMB/logs/submit_ids/ (job IDs used by AFTER=), its
#    current content is copied into this log first;
# 6. print and run the same command without --dry-run.
# The arguments must be complete and checked by the caller: --dry-run is appended at the end.
run_historical() {
    local ids_file="$1" script="$2"
    shift 2
    [ -f "$RUN_REPO_ROOT/$script" ] || run_die "$script not found"
    local free jobs plan njobs
    free="$(run_free_slots)"
    run_info "queue: $((RUN_MAX_JOBS - free)) job(s) of $USER queued or running, $free free slot(s) of $RUN_MAX_JOBS"
    if [ "$RUN_MODE" = "run" ] && [ "$free" -lt 1 ]; then
        run_die "no free queue slot: nothing was called or submitted"
    fi
    jobs="${JOBS:-$free}"
    [[ "$jobs" =~ ^[0-9]+$ ]] || run_die "JOBS must be a number, not '$jobs'"
    [ "$jobs" -ge 1 ] || jobs=1
    export WMB
    run_info "plan command: JOBS=$jobs bash $script $* --dry-run"
    plan="$(JOBS="$jobs" bash "$script" "$@" --dry-run)" || {
        printf '%s\n' "$plan"
        run_die "the plan failed (see above); nothing was submitted"
    }
    printf '%s\n' "$plan"
    njobs="$(printf '%s\n' "$plan" | grep -c '^SLURM job ' || true)"
    if [ "$RUN_MODE" != "run" ]; then
        run_info "show mode: nothing submitted ($njobs job(s) planned with JOBS=$jobs). Add --run to submit."
        return 0
    fi
    [ "$njobs" -gt 0 ] || { run_info "the plan has no job: nothing to submit"; return 0; }
    free="$(run_free_slots)"
    if [ "$njobs" -gt "$free" ]; then
        run_die "the plan has $njobs job(s) but only $free slot(s) are free (CPU and GPU cells give up to 2 x JOBS jobs): set a lower JOBS. Nothing was submitted."
    fi
    if [ "$ids_file" != "-" ]; then
        if [ -f "$ids_file" ]; then
            run_info "job IDs in $ids_file before the script overwrites it:"
            sed 's/^/[run]   /' "$ids_file"
        else
            run_info "$ids_file does not exist yet (the script will create it)"
        fi
    fi
    run_info "submit command: JOBS=$jobs bash $script $*"
    JOBS="$jobs" bash "$script" "$@"
}

# ---------------------------------------------------------------- own job scripts
# Submit one job script of scripts/run/ (steps that `bench submit` does not cover):
#   run_sbatch <partition> <HH:MM:SS> <job name> <job log> [sbatch options...] -- <script> <args...>
# Partition, account and QoS come from configs/slurm/partitions.yaml (the file read by
# `bench submit`); the time limit must fit the partition and 09:00:00. Show mode prints the
# command; run mode checks that one queue slot is free, then submits.
run_sbatch() {
    local partition="$1" time="$2" name="$3" output="$4"
    shift 4
    local opts=()
    while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do opts+=("$1"); shift; done
    [ "${1:-}" = "--" ] || run_die "run_sbatch: missing '--' before the job script"
    shift
    [[ "$time" =~ ^([0-9]{2}):([0-9]{2}):([0-9]{2})$ ]] || run_die "bad time limit: $time"
    local minutes=$((10#${BASH_REMATCH[1]} * 60 + 10#${BASH_REMATCH[2]} + (10#${BASH_REMATCH[3]} > 0)))
    [ "$minutes" -le 540 ] || run_die "time limit $time is over 09:00:00"
    local slurm
    slurm="$(python - "$RUN_REPO_ROOT/configs/slurm/partitions.yaml" "$partition" "$minutes" <<'EOF'
import sys

import yaml

with open(sys.argv[1], encoding="utf-8") as handle:
    config = yaml.safe_load(handle)
name, minutes = sys.argv[2], int(sys.argv[3])
spec = config["partitions"].get(name)
if not spec or not spec.get("usable") or not spec.get("qos"):
    sys.exit(f"partition {name} is not usable")
if minutes > int(spec["max_time_min"]):
    sys.exit(f"time limit over the {spec['max_time_min']} minutes of {name}")
print(f"--partition={name} --account={config['account']} --qos={spec['qos']}")
EOF
)" || run_die "cannot use partition $partition (configs/slurm/partitions.yaml)"
    local cmd
    # shellcheck disable=SC2206
    cmd=(sbatch $slurm "--time=$time" "--job-name=$name" "--output=$output" "${opts[@]}" "$@")
    export WMB
    if [ "$RUN_MODE" != "run" ]; then
        run_info "show mode: would submit 1 job: ${cmd[*]}"
        run_info "Add --run to submit."
        return 0
    fi
    run_require_slots 1
    run_info "submit command: ${cmd[*]}"
    "${cmd[@]}"
}

# ---------------------------------------------------------------- local commands
# Commands that run on the login node without jobs.
# run_readonly: commands that only read (status and report scripts); they always run.
run_readonly() {
    run_info "read-only command: $*"
    "$@"
}

# run_local: commands that write something; printed in show mode, run only with --run.
run_local() {
    if [ "$RUN_MODE" = "run" ]; then
        run_info "running: $*"
        "$@"
    else
        run_info "show mode: would run: $*"
        run_info "Add --run to run it."
    fi
}

# Common start of the phase scripts 10-80 (after run_parse_common):
#   run_phase_start <phase name> <step>
# Test mode is allowed only without --run: the historical scripts take no extra Hydra overrides,
# so a submission in test mode would write into the real artifacts.
run_phase_start() {
    local phase="$1" step="$2"
    if [ -n "$RUN_TEST_ROOT" ] && [ "$RUN_MODE" = "run" ]; then
        run_die "--test-root is only for plans (without --run) in phase $phase; use phase 00 'selftest' for a test job"
    fi
    run_check_environment yes
    if [ "$RUN_MODE" = "run" ]; then run_start_log "${phase}_${step}"; fi
    run_record_git_state
    if [ -n "$RUN_TEST_ROOT" ]; then run_test_mode; fi
}
