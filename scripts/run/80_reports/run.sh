#!/usr/bin/env bash
# Phase 80: reports, from the artifacts only (no job; on the login node).
#
# Usage (from the repository root, on the cluster login node):
#   bash scripts/run/80_reports/run.sh STEP [ARGS] [--run]
#
# Read-only steps (they only print; they always run):
#   metrics [OPTIONS]          thresholds and metrics per cell (scripts/report_metrics.py), e.g.
#                              --method stone --split test --final
#   hpo [OPTIONS]              chosen configuration per cell (scripts/report_hpo.py), e.g.
#                              --method stone --final
#   attacks METHOD ATTACKS     results of the attacks (scripts/check_attacks.py METHOD ATTACKS --report)
#   control METHOD ATTACKS     the same with the negative control (... --control --report)
#   m12 METHOD                 imperceptibility metrics (scripts/check_m12.py METHOD --report)
#   l3                         L3 baseline (scripts/check_l3.py --report)
# Step that writes files (only with --run):
#   final DIR                  tables and figures of the final report (scripts/report.py --out DIR).
#                              DIR must not exist; $WMB/report and report/ of the repository are
#                              never written from here (no --repo-copy).
#
# OPTIONS are passed unchanged to the report script; see its --help.
#
# Options:
#   --run        run the 'final' step (default: only show the command)
#   -h, --help   show this help
set -euo pipefail
# shellcheck source=../lib/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; }

if ! run_parse_common "$@"; then usage; exit 0; fi
[ "${#RUN_ARGS[@]}" -ge 1 ] || { usage >&2; exit 2; }
STEP="${RUN_ARGS[0]}"
ARGS=("${RUN_ARGS[@]:1}")
cd "$RUN_REPO_ROOT"
[ -z "$RUN_TEST_ROOT" ] || run_die "--test-root is not used by phase 80 (it only reads, or writes to DIR)"

case "$STEP" in
    metrics | hpo)
        for a in ${ARGS[@]+"${ARGS[@]}"}; do
            case "$a" in --repo-copy | --out | --out=*) run_die "'$a' is not allowed here" ;; esac
        done
        ;;
    attacks | control) run_expect_args 2 "80_reports/run.sh $STEP METHOD ATTACKS" "${ARGS[@]}" ;;
    m12) run_expect_args 1 "80_reports/run.sh m12 METHOD" "${ARGS[@]}" ;;
    l3) run_expect_args 0 "80_reports/run.sh l3" "${ARGS[@]}" ;;
    final)
        run_expect_args 1 "80_reports/run.sh final DIR" "${ARGS[@]}"
        [ ! -e "${ARGS[0]}" ] || run_die "${ARGS[0]} already exists: choose a new folder"
        ;;
    *) usage >&2; run_die "unknown step: $STEP" ;;
esac
run_check_environment no
if [ "$RUN_MODE" = "run" ]; then run_start_log "80_reports_$STEP"; fi
run_record_git_state

case "$STEP" in
    metrics) run_readonly python scripts/report_metrics.py ${ARGS[@]+"${ARGS[@]}"} ;;
    hpo) run_readonly python scripts/report_hpo.py ${ARGS[@]+"${ARGS[@]}"} ;;
    attacks) run_readonly python scripts/check_attacks.py "${ARGS[0]}" "${ARGS[1]}" --report ;;
    control) run_readonly python scripts/check_attacks.py "${ARGS[0]}" "${ARGS[1]}" --control --report ;;
    m12) run_readonly python scripts/check_m12.py "${ARGS[0]}" --report ;;
    l3) run_readonly python scripts/check_l3.py --report ;;
    final) run_local python scripts/report.py --out "${ARGS[0]}" ;;
esac
