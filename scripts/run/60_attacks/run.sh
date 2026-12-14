#!/usr/bin/env bash
# Phase 60: attacks on the watermarked samples of L1 test of a frozen method (M10, M11;
# ADR-012, ADR-014), with execution, detection and metrics after the attack.
#
# Usage (from the repository root, on the cluster login node):
#   bash scripts/run/60_attacks/run.sh STEP [ARGS] [--run] [--test-root]
#
# Before: phase 50 complete for the method, the attack tools (phase 00 'tools') and the pools.
#   pools                      comment and name pools for T1.3(b) and T1.4, up to 4 CPU jobs
#                              (scripts/submit_attack_pools.sh)
# Attack steps (scripts/submit_attacks_l1.sh STEP METHOD ATTACKS [K/M]); ATTACKS is one ID or
# several separated by commas, e.g. T1.4 or T1.1,T1.2 (grids in configs/attack/*.yaml).
# Order: attack -> execute and detect together -> metrics.
#   attack METHOD ATTACKS K/M    attacked samples (T1, T2.1, T2.4 on CPU; T2.2, T3 on GPU)
#   execute METHOD ATTACKS K/M   Pass@1 of the attacked samples
#   detect METHOD ATTACKS K/M    scores of the attacked samples
#   metrics METHOD ATTACKS       metrics with the frozen L1+L2 thresholds
# Negative control (D34; points with negative_control, T2.2):
#   control_attack all T2.2 K/M, control_detect METHOD T2.2 K/M, control_metrics METHOD T2.2
# Second key of T3.1 (ADR-014 section 3), in this order:
#   k2_detect_dev METHOD T3.1 K/M, k2_calibrate METHOD T3.1, k2_freeze METHOD T3.1,
#   k2_detect_test METHOD T3.1 K/M, attack METHOD T3.1 K/M, then execute, detect,
#   k2_detect METHOD T3.1 K/M, metrics, and last k2_metrics METHOD T3.1
#   status METHOD ATTACKS        completed cells per step (scripts/check_attacks.py; read-only)
#
# AFTER=step[,step] makes the jobs wait for the jobs of earlier steps (see the historical script).
# Each submission rewrites $WMB/logs/submit_ids/<step>_<method>_<attacks>_$USER.txt (the job IDs
# that AFTER reads); its previous content is copied into the log of this script first.
#
# Options:
#   --run        submit (default: only show the plan of the jobs)
#   --test-root  plan with the code of this checkout (only without --run)
#   -h, --help   show this help
# Environment: JOBS (default: the free queue slots), AFTER, WMB_EXCLUDE_NODES.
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
    pools) run_expect_args 0 "60_attacks/run.sh pools" "${ARGS[@]}" ;;
    attack | execute | detect | control_attack | control_detect | k2_detect_dev | k2_detect_test | k2_detect)
        run_expect_args 3 "60_attacks/run.sh $STEP METHOD ATTACKS K/M" "${ARGS[@]}"
        run_check_share "${ARGS[2]}"
        ;;
    metrics | control_metrics | k2_calibrate | k2_freeze | k2_metrics | status)
        run_expect_args 2 "60_attacks/run.sh $STEP METHOD ATTACKS" "${ARGS[@]}"
        ;;
    *) usage >&2; run_die "unknown step: $STEP" ;;
esac
if [ "$STEP" != pools ]; then
    [[ "${ARGS[1]}" =~ ^T[0-9]+\.[0-9]+[a-z]*(,T[0-9]+\.[0-9]+[a-z]*)*$ ]] \
        || run_die "'${ARGS[1]}' is not a list of attack IDs (e.g. T1.4 or T1.1,T1.2)"
fi
run_phase_start 60_attacks "$STEP"
if [ "$STEP" != pools ]; then
    if [ "${ARGS[0]}" = all ]; then
        [ "$STEP" = control_attack ] || run_die "METHOD 'all' is only for control_attack"
    else
        run_check_method "${ARGS[0]}"
    fi
fi

case "$STEP" in
    pools) run_historical - scripts/submit_attack_pools.sh ;;
    status) run_readonly python scripts/check_attacks.py "${ARGS[0]}" "${ARGS[1]}" ;;
    *)
        attacks="${ARGS[1]}"
        ids="$WMB/logs/submit_ids/${STEP}_${ARGS[0]}_${attacks//,/-}_${USER}.txt"
        run_historical "$ids" scripts/submit_attacks_l1.sh "$STEP" "${ARGS[@]}"
        ;;
esac
