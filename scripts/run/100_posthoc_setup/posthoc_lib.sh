#!/usr/bin/env bash
# Helpers shared by the post-hoc phases 100-180 (MultiMark: mcss, multimark, multimark_m4..m24).
#
# Source it from a phase script, after `set -euo pipefail`:
#
#   source "$(dirname "${BASH_SOURCE[0]}")/../100_posthoc_setup/posthoc_lib.sh"
#
# It sources scripts/run/lib/common.sh, unchanged, and adds what the post-hoc phases need:
#
#   - Show mode on the real store (the default, without --run). The code of this checkout
#     (PYTHONPATH, WMB_REPO, paths.repo) reads $WMB/artifacts. WMB_WRITE_ROOT points at a folder
#     of $WMB/_prove_refactor_ivan/ that does not exist and is never created, so the artifact
#     store refuses every write. No job is submitted, no log is written, no bytecode is written.
#   - Before any submission, scripts/check_stage_done.py on the same overrides: when all the
#     cells are complete the step stops with "nothing to do", before any sbatch and any write
#     (the jobs would only skip every cell).
#   - With --run and WMB_WRITE_ROOT set by the caller to a missing folder, nothing is submitted:
#     the jobs could not write. This tests --run without effects.
#
# --test-root is refused: it replaces the store with an empty folder, where the frozen methods
# cannot be planned (no freeze record) and nothing can be compared with the results.

# shellcheck source=../lib/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"

POSTHOC_TRIAL_PARENT="$WMB/_prove_refactor_ivan"
# Commit of third_party/multimark used by P6, P7 and P8 (configs/freeze/posthoc.yaml).
POSTHOC_LIBRARY_COMMIT=b2b6c18ea5303ab134f84f11d8b1de1c2bb5ec5a
POSTHOC_METHODS=(mcss multimark)
POSTHOC_P8_METHODS=(multimark_m4 multimark_m8 multimark_m12 multimark_m16 multimark_m20 multimark_m24)
POSTHOC_PHASE=""

# Start of a post-hoc phase, after run_parse_common:
#   posthoc_init <phase> <yes|no: sbatch and squeue needed>
posthoc_init() {
    local phase="$1" need_slurm="${2:-yes}"
    POSTHOC_PHASE="$phase"
    if [ -n "$RUN_TEST_ROOT" ]; then
        run_die "--test-root is not used by phase $phase: the default mode already runs the code of this checkout and only reads the store"
    fi
    run_check_environment "$need_slurm"
    export WMB_REPO="$RUN_REPO_ROOT"
    export PYTHONPATH="$RUN_REPO_ROOT/src:$RUN_REPO_ROOT/packages/bench-contracts${PYTHONPATH:+:$PYTHONPATH}"
    export PYTHONDONTWRITEBYTECODE=1
    BENCH_OVERRIDES=("paths.repo=$RUN_REPO_ROOT")
    run_check_code_location
    if [ "$RUN_MODE" = "run" ]; then
        if [ -n "${WMB_WRITE_ROOT:-}" ]; then
            run_info "WMB_WRITE_ROOT=$WMB_WRITE_ROOT (set by the caller; the jobs inherit it)"
        fi
    else
        WMB_WRITE_ROOT="$POSTHOC_TRIAL_PARENT/$(date +%Y%m%d_%H%M%S)_never_created"
        [ ! -e "$WMB_WRITE_ROOT" ] || run_die "$WMB_WRITE_ROOT exists: wait one second and retry"
        export WMB_WRITE_ROOT
        run_info "show mode: the store is only read; the store refuses writes outside $WMB_WRITE_ROOT, which is never created"
    fi
    run_record_git_state
}

# Stop unless $1 is one of the methods given after it.
posthoc_check_method() {
    local method="$1" m
    shift
    for m in "$@"; do
        [ "$m" = "$method" ] && return 0
    done
    run_die "method '$method' is not one of: $*"
}

# Stop if $1 exists: outputs of the reports and of the analyses always go to a new folder.
posthoc_require_new() {
    [ ! -e "$1" ] || run_die "$1 already exists: choose a new folder (nothing is overwritten)"
    case "$1" in
        /*) ;;
        *) run_die "$1 is not an absolute path" ;;
    esac
}

# In run mode, stop before any job if WMB_WRITE_ROOT names a folder that does not exist.
posthoc_require_writable() {
    if [ -n "${WMB_WRITE_ROOT:-}" ] && [ ! -d "$WMB_WRITE_ROOT" ]; then
        run_die "WMB_WRITE_ROOT=$WMB_WRITE_ROOT does not exist: the jobs could not write. Nothing was submitted or written."
    fi
}

# In run mode, start the log of the step ($1, made safe for a file name).
posthoc_start_log() {
    local step="${1//[^A-Za-z0-9_.-]/_}"
    run_start_log "${POSTHOC_PHASE}_${step}"
    run_record_git_state
}

# GPU of a step, as the chains choose it (src/bench/chains.py, Step.gpu): none | auto | a100.
posthoc_gpu() {
    case "$1" in
        none | "") ;;
        a100) export WMB_GPU=a100 ;;
        auto)
            if [ -z "${WMB_GPU:-}" ]; then
                run_info "GPU step: WMB_GPU is not set, so the GPU jobs go to gpuq (A100); set WMB_GPU=h100 for aiq (the chains took the partition with fewer pending jobs)"
            fi
            ;;
        *) run_die "unknown GPU choice '$1'" ;;
    esac
}

# Run scripts/check_stage_done.py: 0 when all the cells are complete, 1 when some are missing.
# Stops on any other exit code. Arguments: stage=<name> and the overrides of the step.
posthoc_cells_complete() {
    local rc=0
    python scripts/check_stage_done.py --show 5 "$@" ${BENCH_OVERRIDES[@]+"${BENCH_OVERRIDES[@]}"} || rc=$?
    case "$rc" in
        0) return 0 ;;
        1) return 1 ;;
        *) run_die "scripts/check_stage_done.py failed (exit $rc): nothing was submitted" ;;
    esac
}

# One `bench submit` of a post-hoc phase:
#   posthoc_submit <label> <gpu: none|auto|a100> <jobs> stage=<name> <overrides...>
# 1. scripts/check_stage_done.py: if all the cells are complete, run mode stops here, before any
#    sbatch and any write; show mode says so and still prints the plan;
# 2. show mode: the plan of `bench submit --dry-run`;
# 3. run mode: WMB_WRITE_ROOT check, log, then run_bench_submit (queue check, then submission).
posthoc_submit() {
    local label="$1" gpu="$2" jobs="$3"
    shift 3
    run_info "step: $label"
    run_info "bench submit arguments: --jobs $jobs $* ${BENCH_OVERRIDES[*]}"
    if posthoc_cells_complete "$@"; then
        if [ "$RUN_MODE" = "run" ]; then
            run_info "all the cells are complete: nothing to do (nothing submitted, nothing written)"
            return 0
        fi
        run_info "all the cells are complete: with --run this step stops here (nothing to do)"
    elif [ "$RUN_MODE" = "run" ]; then
        posthoc_require_writable
        posthoc_start_log "$label"
        posthoc_gpu "$gpu"
        run_bench_submit --jobs "$jobs" "$@"
        return 0
    fi
    posthoc_gpu "$gpu"
    run_bench_submit --jobs "$jobs" "$@"
}

# A job script of a post-hoc phase (steps that `bench submit` does not cover):
#   posthoc_sbatch <step> <partition> <HH:MM:SS> <sbatch options...> -- <script> <args...>
# Show mode prints the command; run mode checks WMB_WRITE_ROOT, starts the log, then
# run_sbatch checks the queue and submits. The job log goes to $RUN_LOG_DIR with $USER in its name.
posthoc_sbatch() {
    local step="$1" partition="$2" time="$3"
    shift 3
    local safe="${step//[^A-Za-z0-9_.-]/_}"
    local output="$RUN_LOG_DIR/${POSTHOC_PHASE}_${safe}_${RUN_USER_TAG}_$(date +%Y%m%d_%H%M%S)_%j.log"
    if [ "$RUN_MODE" = "run" ]; then
        posthoc_require_writable
        posthoc_start_log "$step"
    fi
    run_sbatch "$partition" "$time" "wmb-${POSTHOC_PHASE}-${safe}" "$output" "$@"
}

# ---------------------------------------------------------------- steps of the chains
# Phases 130, 140 and 150 submit the steps of src/bench/chains.py, read (never changed) by
# scripts/run/130_posthoc_test/chain_steps.py; phase 170 the steps of P8 reconstructed from its
# logs (scripts/run/170_p8/p8_steps.py, family p8):
#   posthoc_chain_step   <family> <method> <part> <key>   one step (posthoc_submit)
#   posthoc_chain_list   <family> <method> <part>         steps in order (read only)
#   posthoc_chain_status <family> <method> <part> <key>   scripts/check_stage_done.py (read only)
#   posthoc_chain_verify <family> <method> <part>         plan and completeness of every step
#                                                         (read only; format of the planning
#                                                         of R2/R4)
POSTHOC_CHAIN_STEPS="$RUN_REPO_ROOT/scripts/run/130_posthoc_test/chain_steps.py"

posthoc_chain_list() {
    local family="$1" method="$2" part="$3"
    run_readonly python "$POSTHOC_CHAIN_STEPS" list "$family" "$method" --part "$part" \
        ${BENCH_OVERRIDES[@]+"${BENCH_OVERRIDES[@]}"}
}

posthoc_chain_verify() {
    local family="$1" method="$2" part="$3"
    run_readonly python "$POSTHOC_CHAIN_STEPS" verify "$family" "$method" --part "$part" \
        ${BENCH_OVERRIDES[@]+"${BENCH_OVERRIDES[@]}"}
}

# Print the arguments of a step (GPU, jobs, stage=..., overrides; one per line) into POSTHOC_STEP.
posthoc_chain_args() {
    local family="$1" method="$2" part="$3" key="$4" keys out k found=no
    keys="$(python "$POSTHOC_CHAIN_STEPS" list "$family" "$method" --part "$part" \
        ${BENCH_OVERRIDES[@]+"${BENCH_OVERRIDES[@]}"})" || run_die "cannot read the steps of $method"
    while IFS=$'\t' read -r k _; do
        [ "$k" = "$key" ] && found=yes
    done <<< "${keys//$'\r'/}"
    [ "$found" = yes ] || run_die "no step '$key' for $method in phase $POSTHOC_PHASE; see the 'list' step"
    out="$(python "$POSTHOC_CHAIN_STEPS" args "$family" "$method" "$key" \
        ${BENCH_OVERRIDES[@]+"${BENCH_OVERRIDES[@]}"})" || run_die "cannot read the step $method/$key"
    mapfile -t POSTHOC_STEP <<< "${out//$'\r'/}"
    [ "${#POSTHOC_STEP[@]}" -ge 3 ] || run_die "unexpected arguments of the step $method/$key"
}

posthoc_chain_step() {
    local family="$1" method="$2" part="$3" key="$4"
    posthoc_chain_args "$family" "$method" "$part" "$key"
    posthoc_submit "$method/$key" "${POSTHOC_STEP[0]}" "${POSTHOC_STEP[1]}" "${POSTHOC_STEP[@]:2}"
}

posthoc_chain_status() {
    local family="$1" method="$2" part="$3" key="$4"
    posthoc_chain_args "$family" "$method" "$part" "$key"
    run_readonly python scripts/check_stage_done.py --show 20 "${POSTHOC_STEP[@]:2}" \
        ${BENCH_OVERRIDES[@]+"${BENCH_OVERRIDES[@]}"}
}

# ---------------------------------------------------------------- freeze records
# 0 if the method has its freeze record (freeze/<method>.json, complete) in the store; read only.
posthoc_frozen() {
    python - "$1" ${BENCH_OVERRIDES[@]+"${BENCH_OVERRIDES[@]}"} <<'PYEOF'
import sys

from bench.config.builder import load_experiment
from bench.hpo.freeze import load_freeze
from bench.store.artifact_store import ArtifactStore

cfg = load_experiment(["paths=cluster", *sys.argv[2:], "stage=freeze"])
sys.exit(0 if load_freeze(ArtifactStore(cfg.paths.artifacts), sys.argv[1]) is not None else 1)
PYEOF
}

# Job script of the post-hoc phases (see its header).
POSTHOC_JOB="$RUN_REPO_ROOT/scripts/run/100_posthoc_setup/posthoc_job.sbatch"
