#!/usr/bin/env bash
# Phase 40: hyperparameter search of a method on L1 dev (provisional, M8), then on L2 dev and the
# final choice on L1+L2 (M9), over the grid of configs/hpo/<method>.yaml.
#
# Usage (from the repository root, on the cluster login node):
#   bash scripts/run/40_hpo/run.sh LEVEL STEP METHOD [K/M] [--run] [--test-root]
#   bash scripts/run/40_hpo/run.sh status LEVEL METHOD
#   bash scripts/run/40_hpo/run.sh replay_l2 [--run]
#
# LEVEL l1 (scripts/submit_hpo_l1.sh STEP METHOD [K/M]), steps in this order:
#   trajectories METHOD K/M  PromptMark only: trajectories (ADR-009)
#   watermark METHOD K/M     watermarked samples per configuration
#   execute METHOD K/M       Pass@1 of the samples (CPU)
#   detect METHOD K/M        scores of positives and negatives
#   calibrate METHOD         thresholds per configuration (after detect)
#   tune METHOD              choice of the configuration (after execute and calibrate)
# LEVEL l2 (scripts/submit_hpo_l2.sh STEP METHOD [K/M]), the same steps plus, first:
#   twin METHOD K/M          MCGMark only: twin baseline of L2 dev
#   calibrate and tune give the FINAL thresholds and choice on L1+L2; they need level l1 complete.
#   tune is never run with FORCE (the variable is refused).
# status LEVEL METHOD        completed cells per step (scripts/check_hpo.py METHOD --level L1|L2;
#                            read-only, no job)
# replay_l2                  check of the rebuilt PromptMark grid on L2 (M9; after
#                            `l2 trajectories promptmark`): 1 GPU job on gpuq (2 h) running
#                            scripts/run/40_hpo/replay_l2.sbatch, the command of
#                            scripts/m9_promptmark_replay_l2.sh in this checkout, with output and
#                            worker files in a new folder of $WMB/logs/run/. Stops before
#                            submitting if paths.repo is not this checkout.
#
# METHOD is one of: python scripts/run/lib/matrix.py methods. K/M: 1/1 for all the cells, or
# K/M:k/m for part k of m of share K/M (see the historical scripts).
#
# Options:
#   --run        submit (default: only show the plan of the jobs)
#   --test-root  plan with the code of this checkout (only without --run)
#   -h, --help   show this help
# Environment: JOBS (default: the free queue slots).
set -euo pipefail
# shellcheck source=../lib/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; }

if ! run_parse_common "$@"; then usage; exit 0; fi
[ "${#RUN_ARGS[@]}" -ge 1 ] || { usage >&2; exit 2; }
FIRST="${RUN_ARGS[0]}"
cd "$RUN_REPO_ROOT"

if [ "$FIRST" = replay_l2 ]; then
    run_expect_args 0 "40_hpo/run.sh replay_l2" "${RUN_ARGS[@]:1}"
    run_phase_start 40_hpo replay_l2
    job=scripts/run/40_hpo/replay_l2.sbatch
    run_readonly bash "$job" --check "$RUN_REPO_ROOT" || run_die "replay_l2: checks failed; nothing was submitted"
    if [ "$RUN_MODE" = "run" ]; then
        out="${RUN_LOG_FILE%.log}"
        mkdir "$out" || run_die "cannot create $out"
    else
        out="$RUN_LOG_DIR/40_hpo_replay_l2_${RUN_USER_TAG}_<timestamp>"
    fi
    run_sbatch gpuq 02:00:00 wmb-replay-l2 "$out/job_%j.out" \
        --gres=gpu:1 --cpus-per-task=4 --mem=48G -- "$job" "$RUN_REPO_ROOT" "$out"
    exit 0
fi
[ "${#RUN_ARGS[@]}" -ge 3 ] || { usage >&2; exit 2; }

if [ "$FIRST" = status ]; then
    run_expect_args 2 "40_hpo/run.sh status l1|l2 METHOD" "${RUN_ARGS[@]:1}"
    LEVEL="${RUN_ARGS[1]}"
    METHOD="${RUN_ARGS[2]}"
    case "$LEVEL" in l1 | l2) ;; *) run_die "LEVEL must be l1 or l2" ;; esac
    run_phase_start 40_hpo "status_$LEVEL"
    run_check_method "$METHOD"
    run_readonly python scripts/check_hpo.py "$METHOD" --level "${LEVEL^^}"
    exit 0
fi

LEVEL="$FIRST"
STEP="${RUN_ARGS[1]}"
ARGS=("${RUN_ARGS[@]:2}")
case "$LEVEL" in
    l1) SCRIPT=scripts/submit_hpo_l1.sh; SHARED_STEPS=" trajectories watermark execute detect " ;;
    l2) SCRIPT=scripts/submit_hpo_l2.sh; SHARED_STEPS=" twin trajectories watermark execute detect " ;;
    *) usage >&2; run_die "LEVEL must be l1, l2 or status" ;;
esac
case "$SHARED_STEPS" in
    *" $STEP "*)
        run_expect_args 2 "40_hpo/run.sh $LEVEL $STEP METHOD K/M" "${ARGS[@]}"
        run_check_share "${ARGS[1]}"
        ;;
    *)
        case "$STEP" in
            calibrate | tune) run_expect_args 1 "40_hpo/run.sh $LEVEL $STEP METHOD" "${ARGS[@]}" ;;
            *) usage >&2; run_die "unknown step for $LEVEL: $STEP" ;;
        esac
        ;;
esac
run_phase_start 40_hpo "${LEVEL}_$STEP"
run_check_method "${ARGS[0]}"
run_historical - "$SCRIPT" "$STEP" "${ARGS[@]}"
