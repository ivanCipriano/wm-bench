#!/usr/bin/env bash
# Phase 20: unwatermarked baseline generation and execution of the tests (L1, L2, L3).
#
# Usage (from the repository root, on the cluster login node):
#   bash scripts/run/20_baseline/run.sh STEP [ARGS] [--run] [--test-root]
#
# Steps (order: data of phase 10 first; groundtruth before execute_l1; baseline before execute):
#   l1 K/M          baseline L1, dev+test, both models (GPU)  scripts/submit_baseline_l1.sh K/M
#   groundtruth     EvalPlus ground truth, 1 CPU job          scripts/submit_execute_l1.sh groundtruth
#   execute_l1 K/M  canonical solutions and baseline of L1    scripts/submit_execute_l1.sh execute K/M
#   l2_canonical    canonical solutions of L2, 1 CPU job      scripts/submit_l2.sh canonical
#   l2_baseline     baseline L2, dev+test (GPU)               scripts/submit_l2.sh baseline
#   l2_execute      execution of the L2 baseline (CPU)        scripts/submit_l2.sh execute
#   l3_canonical    canonical solutions of L3, 1 CPU job      scripts/submit_l3.sh canonical
#   l3_baseline     baseline L3, test (GPU)                   scripts/submit_l3.sh baseline
#   l3_execute      execution of the L3 baseline (CPU)        scripts/submit_l3.sh execute
#   status          completed artifacts of L2 and L3 (scripts/check_l2.py, scripts/check_l3.py;
#                   read-only, no job)
#
# K/M splits the cells between people: 1/1 for all of them, 1/2 and 2/2 for two halves.
# The L3 steps read MODELS (one model per user, see scripts/submit_l3.sh) and need the
# sandbox_l3 image (phase 00, SANDBOX=l3).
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
    l1 | execute_l1)
        run_expect_args 1 "20_baseline/run.sh $STEP K/M" "${ARGS[@]}"
        run_check_share "${ARGS[0]}"
        ;;
    groundtruth | l2_canonical | l2_baseline | l2_execute | l3_canonical | l3_baseline | l3_execute | status)
        run_expect_args 0 "20_baseline/run.sh $STEP" "${ARGS[@]}"
        ;;
    *) usage >&2; run_die "unknown step: $STEP" ;;
esac
run_phase_start 20_baseline "$STEP"

case "$STEP" in
    l1) run_historical - scripts/submit_baseline_l1.sh "${ARGS[0]}" ;;
    groundtruth) run_historical - scripts/submit_execute_l1.sh groundtruth ;;
    execute_l1) run_historical - scripts/submit_execute_l1.sh execute "${ARGS[0]}" ;;
    l2_*) run_historical - scripts/submit_l2.sh "${STEP#l2_}" ;;
    l3_*) run_historical - scripts/submit_l3.sh "${STEP#l3_}" ;;
    status)
        run_readonly python scripts/check_l2.py
        run_readonly python scripts/check_l3.py
        ;;
esac
