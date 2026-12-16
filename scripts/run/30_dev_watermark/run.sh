#!/usr/bin/env bash
# Phase 30: watermarked generation, execution, detection and provisional calibration on L1 dev
# with the default configuration of each method (milestones M6 and M7).
#
# Usage (from the repository root, on the cluster login node):
#   bash scripts/run/30_dev_watermark/run.sh STEP [ARGS] [--run] [--test-root]
#
# Steps (order: promptmark_freq before watermark promptmark; watermark (and twin) -> execute and
# detect together -> calibrate after detect -> metrics after execute and calibrate):
#   promptmark_freq        PromptMark frequency list, 1 CPU job:
#                          bench submit --jobs 1 stage=promptmark_freq
#   watermark METHOD K/M   watermarked samples, L1 dev   scripts/submit_watermark_l1.sh METHOD K/M
#   twin METHOD K/M        twin baseline (mcgmark only)  scripts/submit_baseline_twin_l1.sh METHOD K/M
#   execute METHOD K/M     Pass@1 of the samples         scripts/submit_m7_l1.sh execute METHOD K/M
#   detect METHOD K/M      scores of positives and negatives  scripts/submit_m7_l1.sh detect METHOD K/M
#   calibrate METHOD       provisional thresholds        scripts/submit_m7_l1.sh calibrate METHOD
#   metrics METHOD         metrics with intervals        scripts/submit_m7_l1.sh metrics METHOD
#   report METHOD          thresholds and metrics of L1 dev (scripts/report_metrics.py --method
#                          METHOD; read-only, no job)
#
# METHOD is one of: python scripts/run/lib/matrix.py methods. K/M: 1/1 for all the cells.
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
    promptmark_freq) run_expect_args 0 "30_dev_watermark/run.sh $STEP" "${ARGS[@]}" ;;
    watermark | twin | execute | detect)
        run_expect_args 2 "30_dev_watermark/run.sh $STEP METHOD K/M" "${ARGS[@]}"
        run_check_share "${ARGS[1]}"
        ;;
    calibrate | metrics | report) run_expect_args 1 "30_dev_watermark/run.sh $STEP METHOD" "${ARGS[@]}" ;;
    *) usage >&2; run_die "unknown step: $STEP" ;;
esac
run_phase_start 30_dev_watermark "$STEP"
if [ "$STEP" != promptmark_freq ]; then run_check_method "${ARGS[0]}"; fi

case "$STEP" in
    promptmark_freq) run_bench_submit --jobs 1 "stage=promptmark_freq" ;;
    watermark) run_historical - scripts/submit_watermark_l1.sh "${ARGS[@]}" ;;
    twin) run_historical - scripts/submit_baseline_twin_l1.sh "${ARGS[@]}" ;;
    execute | detect | calibrate | metrics) run_historical - scripts/submit_m7_l1.sh "$STEP" "${ARGS[@]}" ;;
    report) run_readonly python scripts/report_metrics.py --method "${ARGS[0]}" ;;
esac
