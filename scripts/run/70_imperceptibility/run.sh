#!/usr/bin/env bash
# Phase 70: imperceptibility and capacity on the watermarked samples of L1 test of a frozen
# method (M12, ADR-015).
#
# Usage (from the repository root, on the cluster login node):
#   bash scripts/run/70_imperceptibility/run.sh STEP [ARGS] [--run] [--test-root]
#
# Steps (scripts/submit_m12.sh STEP METHOD [K/M]); perplexity, logreg and unixcoder together,
# metrics after all three:
#   perplexity METHOD K/M         NLL with StarCoder2-7B (GPU): watermarked, baseline and twin
#   logreg METHOD K/M             logistic-regression classifier (CPU)
#   unixcoder METHOD K/M          UniXcoder classifier (GPU)
#   metrics METHOD                CodeBLEU, delta NLL/PPL, AUROC (CPU)
# ACW only, secondary measures without formatting (ADR-015 section 7):
#   logreg_fmtfree acw K/M, unixcoder_fmtfree acw K/M, then acw_format acw
#   status METHOD                 completed artifacts per step (scripts/check_m12.py; read-only)
#
# AFTER=step[,step] makes the jobs wait for the jobs of earlier steps (see the historical script).
# Each submission rewrites $WMB/logs/submit_ids/m12_<step>_<method>_$USER.txt (the job IDs that
# AFTER reads); its previous content is copied into the log of this script first.
#
# Options:
#   --run        submit (default: only show the plan of the jobs)
#   --test-root  plan with the code of this checkout (only without --run)
#   -h, --help   show this help
# Environment: JOBS (default: the free queue slots), AFTER.
set -euo pipefail
# shellcheck source=../lib/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; }

if ! run_parse_common "$@"; then usage; exit 0; fi
[ "${#RUN_ARGS[@]}" -ge 2 ] || { usage >&2; exit 2; }
STEP="${RUN_ARGS[0]}"
ARGS=("${RUN_ARGS[@]:1}")
cd "$RUN_REPO_ROOT"

case "$STEP" in
    perplexity | logreg | unixcoder | logreg_fmtfree | unixcoder_fmtfree)
        run_expect_args 2 "70_imperceptibility/run.sh $STEP METHOD K/M" "${ARGS[@]}"
        run_check_share "${ARGS[1]}"
        ;;
    metrics | acw_format | status) run_expect_args 1 "70_imperceptibility/run.sh $STEP METHOD" "${ARGS[@]}" ;;
    *) usage >&2; run_die "unknown step: $STEP" ;;
esac
run_phase_start 70_imperceptibility "$STEP"
run_check_method "${ARGS[0]}"

case "$STEP" in
    status) run_readonly python scripts/check_m12.py "${ARGS[0]}" ;;
    *)
        ids="$WMB/logs/submit_ids/m12_${STEP}_${ARGS[0]}_${USER}.txt"
        run_historical "$ids" scripts/submit_m12.sh "$STEP" "${ARGS[@]}"
        ;;
esac
