#!/usr/bin/env bash
# Phase 10: benchmark data (problems, splits, negatives) of levels L1, L2 and L3.
#
# Usage (from the repository root, on the cluster login node):
#   bash scripts/run/10_data/run.sh STEP [--run] [--test-root]
#
# Steps:
#   l1      prepare_data for L1 (HumanEval+, MBPP+, MBPP, HumanEvalPack), 1 CPU job:
#           bench submit --jobs 1 stage=prepare_data levels=[L1]
#   l2      prepare_data for L2 (CodeNet) and the combined L1+L2 dev negatives, 1 CPU job
#           (scripts/submit_l2.sh data)
#   l3      prepare_data for L3 (ClassEval, CodeSearchNet, The Stack C++), 1 CPU job
#           (scripts/submit_l3.sh data; never with FORCE)
#   codenet_select
#           CodeNet selection of L2 (M9), before l2: 1 CPU job (32 CPUs, 64 GB, 8.5 h) running
#           scripts/run/10_data/codenet_select.sbatch, the steps of scripts/m9_codenet_select.sh
#           in this checkout, with logs in a new folder of $WMB/logs/run/. It writes
#           configs/dataset/codenet_selected.yaml and stops before submitting if that file
#           exists, if paths.repo is not this checkout, or if $WMB/tmp/codenet exists and was not
#           created by this step. The committed selection was made with
#           scripts/m9_codenet_select.sh, which is not called (it works in a fixed checkout and
#           rewrites logs in docs/milestone_logs/). See REPRODUCING.md.
#   status  completed artifacts per step of L2 and L3 (scripts/check_l2.py, scripts/check_l3.py;
#           read-only, no job)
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
STEP="${RUN_ARGS[0]}"
ARGS=("${RUN_ARGS[@]:1}")
cd "$RUN_REPO_ROOT"

case "$STEP" in
    l1 | l2 | l3 | codenet_select | status) run_expect_args 0 "10_data/run.sh $STEP" "${ARGS[@]}" ;;
    *) usage >&2; run_die "unknown step: $STEP" ;;
esac
run_phase_start 10_data "$STEP"

case "$STEP" in
    l1) run_bench_submit --jobs 1 "stage=prepare_data" "levels=[L1]" ;;
    l2) run_historical - scripts/submit_l2.sh data ;;
    l3) run_historical - scripts/submit_l3.sh data ;;
    codenet_select)
        job=scripts/run/10_data/codenet_select.sbatch
        run_readonly bash "$job" --check "$RUN_REPO_ROOT" || run_die "codenet_select: checks failed; nothing was submitted"
        if [ "$RUN_MODE" = "run" ]; then
            out="${RUN_LOG_FILE%.log}"
            mkdir "$out" || run_die "cannot create $out"
        else
            out="$RUN_LOG_DIR/10_data_codenet_select_${RUN_USER_TAG}_<timestamp>"
        fi
        run_sbatch defq 08:30:00 wmb-codenet-select "$out/job_%j.out" \
            --cpus-per-task=32 --mem=64G -- "$job" "$RUN_REPO_ROOT" "$out"
        ;;
    status)
        run_readonly python scripts/check_l2.py
        run_readonly python scripts/check_l3.py
        ;;
esac
