#!/usr/bin/env bash
# Phase 50: freeze the final configuration of a method and run it on L1 test (M10, ADR-013).
#
# Usage (from the repository root, on the cluster login node):
#   bash scripts/run/50_test/run.sh STEP [ARGS] [--run] [--test-root]
#
# Steps (order: freeze -> twin (mcgmark) -> watermark -> execute and detect -> metrics):
#   freeze METHOD          write freeze/<method>.json from the final choice and thresholds on
#                          L1+L2 (python scripts/freeze_method.py METHOD; login node, no job).
#                          On a method already frozen it only prints the existing record.
#   twin METHOD K/M        twin baseline of L1 test (mcgmark only)
#                                                  scripts/submit_test_l1.sh twin METHOD K/M
#   watermark METHOD K/M   watermarked samples      scripts/submit_test_l1.sh watermark METHOD K/M
#   execute METHOD K/M     Pass@1 (CPU)             scripts/submit_test_l1.sh execute METHOD K/M
#   detect METHOD K/M      positives, human and LLM negatives
#                                                  scripts/submit_test_l1.sh detect METHOD K/M
#   metrics METHOD         metrics of L1 test with the L1+L2 thresholds
#                                                  scripts/submit_test_l1.sh metrics METHOD
#   status METHOD          completed cells per step (scripts/check_test.py METHOD; read-only)
#   chains_status          state of the closing chains (L2 test, L3, SWEET, T2.4k) run with
#                          scripts/chains.py (python scripts/chains.py status; read-only)
#
# The closing chains themselves (python scripts/chains.py run|loop) are not started from here:
# see REPRODUCING.md, section 7.
#
# METHOD is one of: python scripts/run/lib/matrix.py methods. K/M: 1/1 for all the cells.
#
# Options:
#   --run        submit or run (default: only show the plan of the jobs or the command)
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
    twin | watermark | execute | detect)
        run_expect_args 2 "50_test/run.sh $STEP METHOD K/M" "${ARGS[@]}"
        run_check_share "${ARGS[1]}"
        ;;
    freeze | metrics | status) run_expect_args 1 "50_test/run.sh $STEP METHOD" "${ARGS[@]}" ;;
    chains_status) run_expect_args 0 "50_test/run.sh chains_status" "${ARGS[@]}" ;;
    *) usage >&2; run_die "unknown step: $STEP" ;;
esac
run_phase_start 50_test "$STEP"
if [ "$STEP" != chains_status ]; then run_check_method "${ARGS[0]}"; fi

case "$STEP" in
    freeze) run_local python scripts/freeze_method.py "${ARGS[0]}" ;;
    status) run_readonly python scripts/check_test.py "${ARGS[0]}" ;;
    chains_status) run_readonly python scripts/chains.py status ;;
    *) run_historical - scripts/submit_test_l1.sh "$STEP" "${ARGS[@]}" ;;
esac
