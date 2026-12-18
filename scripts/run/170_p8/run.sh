#!/usr/bin/env bash
# Phase 170: P8, message length of MultiMark (multimark_m4 ... multimark_m24, ADR-020).
#
# Usage (from the repository root, on the cluster login node):
#   bash scripts/run/170_p8/run.sh STEP [METHOD] [ARGS] [--run]
#
# METHOD is multimark_m4, _m8, _m12, _m16, _m20 or _m24. P8 needs the copy
# build/patched/multimark_p8 (phase 100: patches multimark_p8, then check).
#
# RECONSTRUCTED STEPS. The driver of P8 (scripts/run_p8.sh) is not in the repository: the steps of
# this phase are rebuilt from the logs docs/milestone_logs/P8_*.txt and from ADR-020, in
# scripts/run/170_p8/p8_steps.py (where each group of steps names its sources), and read by
# scripts/run/130_posthoc_test/chain_steps.py (family p8). The verify step checks them against the
# store. KEY examples: dev/watermark, L12/metrics, L3/attacks/attack, check/detect (m24 only).
# Run a step only when the steps in its 'after:' column are complete.
#
# Read-only steps (they always run; nothing is written):
#   list METHOD          the steps, in order, with stage, jobs, GPU and 'after:'
#   status METHOD KEY    outputs of the step found complete (scripts/check_stage_done.py)
#   verify METHOD        plan and completeness of every step, in the format of the planning of
#                        R2/R4 (### chain:<key> lines and cell keys with config_hash)
#   check_m24            24-bit check of phase 1: multimark_m24 against multimark on L1 test
#                        (scripts/p8_check_m24.py; P8_phase1_check_m24.txt)
# Steps that submit or write (only with --run):
#   submit METHOD KEY    one `bench submit`. If all its cells are complete it stops with
#                        "nothing to do" before any sbatch and any write.
#   freeze [METHOD ...]  freeze of the P8 methods on the login node (scripts/p8_freeze.py; default
#                        all six; P8_phase2b_freeze.txt). It needs FREEZE_APPROVED=yes; if every
#                        method asked for is frozen it stops with "nothing to do".
#
# Without --run every step only reads: the code of this checkout reads $WMB/artifacts, and the
# store refuses every write (WMB_WRITE_ROOT at a folder that is never created).
# The report of P8 is phase 180 (step p8).
#
# Options:
#   --run        submit or write (default: show the check and the plan of bench submit --dry-run)
#   -h, --help   show this help
set -euo pipefail
# shellcheck source=../100_posthoc_setup/posthoc_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/../100_posthoc_setup/posthoc_lib.sh"

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; }

P8=(multimark_m4 multimark_m8 multimark_m12 multimark_m16 multimark_m20 multimark_m24)

if ! run_parse_common "$@"; then usage; exit 0; fi
[ "${#RUN_ARGS[@]}" -ge 1 ] || { usage >&2; exit 2; }
STEP="${RUN_ARGS[0]}"
ARGS=("${RUN_ARGS[@]:1}")
cd "$RUN_REPO_ROOT"

case "$STEP" in
    list | verify)
        run_expect_args 1 "170_p8/run.sh $STEP METHOD" ${ARGS[@]+"${ARGS[@]}"}
        posthoc_check_method "${ARGS[0]}" "${P8[@]}"
        ;;
    status | submit)
        run_expect_args 2 "170_p8/run.sh $STEP METHOD KEY" ${ARGS[@]+"${ARGS[@]}"}
        posthoc_check_method "${ARGS[0]}" "${P8[@]}"
        ;;
    check_m24) run_expect_args 0 "170_p8/run.sh check_m24" ${ARGS[@]+"${ARGS[@]}"} ;;
    freeze)
        [ "${#ARGS[@]}" -gt 0 ] || ARGS=("${P8[@]}")
        for m in "${ARGS[@]}"; do posthoc_check_method "$m" "${P8[@]}"; done
        ;;
    *) usage >&2; run_die "unknown step: $STEP" ;;
esac
case "$STEP" in
    submit | freeze) posthoc_init 170_p8 yes ;;
    *) posthoc_init 170_p8 no ;;
esac

case "$STEP" in
    list) posthoc_chain_list p8 "${ARGS[0]}" all ;;
    verify) posthoc_chain_verify p8 "${ARGS[0]}" all ;;
    status) posthoc_chain_status p8 "${ARGS[0]}" all "${ARGS[1]}" ;;
    submit) posthoc_chain_step p8 "${ARGS[0]}" all "${ARGS[1]}" ;;
    check_m24) run_readonly python scripts/p8_check_m24.py "${BENCH_OVERRIDES[@]}" ;;
    freeze)
        todo=()
        for m in "${ARGS[@]}"; do
            if posthoc_frozen "$m"; then run_info "$m is already frozen"; else todo+=("$m"); fi
        done
        if [ "${#todo[@]}" -eq 0 ]; then
            run_info "every method asked for is frozen: nothing to do (nothing written)"
            exit 0
        fi
        if [ "$RUN_MODE" = "run" ]; then
            [ "${FREEZE_APPROVED:-}" = yes ] || run_die "the freeze needs the approval of the user: FREEZE_APPROVED=yes"
            posthoc_require_writable
            posthoc_start_log freeze_p8
        fi
        run_local python scripts/p8_freeze.py "${todo[@]}" --base paths=cluster "${BENCH_OVERRIDES[@]}"
        ;;
esac
