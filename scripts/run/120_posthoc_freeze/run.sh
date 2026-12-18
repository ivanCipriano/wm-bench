#!/usr/bin/env bash
# Phase 120: checks on dev before the freeze, and freeze of mcss and multimark (P6).
#
# Usage (from the repository root, on the cluster login node):
#   bash scripts/run/120_posthoc_freeze/run.sh STEP [ARGS] [--run]
#
# The same commands as scripts/run_p6.sh (which writes into docs/milestone_logs/ and is not
# called from here), in this order. Configurations of configs/freeze/posthoc.yaml, library
# b2b6c18: mcss main 1d3087c73439; multimark prudent e52b040770df, high_capacity 3fed1f1c1e24.
# The development rounds that chose them are in phase 110.
#
# Read-only step (it always runs; nothing is written):
#   status METHOD                detect_k2, calibrate_k2 and freeze_k2 complete; freeze record
# Steps that submit or write (only with --run); each stops with "nothing to do" when its outputs
# are already complete or the method is already frozen, before any sbatch and any write:
#   k2_detect METHOD             detection with the key k2 on L1+L2 dev (T3.1; 1 job for mcss,
#                                2 for multimark, as run_p6.sh)
#   k2_calibrate METHOD          thresholds of k2 on L1+L2 (after k2_detect)
#   aggregated_verify DIR        checks of the aggregated detection on dev
#                                (scripts/report_aggregated.py verify; report
#                                P6_aggregated_dev_v2.txt in the new folder DIR; 1 CPU job,
#                                2 h at most)
#   aggregated_calibrate DIR     thresholds tau_k of the aggregated detection on L1+L2 dev
#                                (scripts/report_aggregated.py calibrate, which writes them into the
#                                store and refuses if a method is frozen; report in DIR; 1 CPU job)
#   freeze METHOD                freeze record (scripts/freeze_method.py METHOD); needs
#                                FREEZE_APPROVED=yes, as run_p6.sh
#   freeze_k2 METHOD             freeze of the key k2 (after freeze)
#
# METHOD is mcss or multimark. DIR is an absolute path that must not exist.
#
# Options:
#   --run        submit or write (default: show the checks and the plan)
#   -h, --help   show this help
set -euo pipefail
# shellcheck source=../100_posthoc_setup/posthoc_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/../100_posthoc_setup/posthoc_lib.sh"

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; }

K2_DEV=("levels=[L1,L2]" "splits=[dev]" "languages=[python]" "attacks=[]")
K2_CAL=("levels=[L1,L2]" "languages=[python]" "attacks=[]")

if ! run_parse_common "$@"; then usage; exit 0; fi
[ "${#RUN_ARGS[@]}" -ge 1 ] || { usage >&2; exit 2; }
STEP="${RUN_ARGS[0]}"
ARGS=("${RUN_ARGS[@]:1}")
cd "$RUN_REPO_ROOT"

case "$STEP" in
    status | k2_detect | k2_calibrate | freeze | freeze_k2)
        run_expect_args 1 "120_posthoc_freeze/run.sh $STEP METHOD" ${ARGS[@]+"${ARGS[@]}"}
        posthoc_check_method "${ARGS[0]}" "${POSTHOC_METHODS[@]}"
        ;;
    aggregated_verify | aggregated_calibrate)
        run_expect_args 1 "120_posthoc_freeze/run.sh $STEP DIR" ${ARGS[@]+"${ARGS[@]}"}
        posthoc_require_new "${ARGS[0]}"
        ;;
    *) usage >&2; run_die "unknown step: $STEP" ;;
esac
case "$STEP" in
    status) posthoc_init 120_posthoc_freeze no ;;
    *) posthoc_init 120_posthoc_freeze yes ;;
esac
M="${ARGS[0]}"

# Run one of the commands of report_aggregated.py in a CPU job (srun -c 2 --mem 16G -t 120 in
# run_p6.sh): $1 = verify | calibrate, $2 = new folder, $3 = name of the report.
aggregated_job() {
    local command="$1" dir="$2" name="$3"
    if [ "$RUN_MODE" = "run" ]; then
        posthoc_require_writable
        run_require_slots 1
        mkdir -p -- "$(dirname "$dir")"
        mkdir -- "$dir" || run_die "cannot create $dir"
    fi
    posthoc_sbatch "aggregated_$command" defq 02:00:00 --cpus-per-task=2 --mem=16G \
        -- "$POSTHOC_JOB" "$RUN_REPO_ROOT" -- scripts/report_aggregated.py "$command" \
        --report "$dir/$name" "${BENCH_OVERRIDES[@]}"
}

case "$STEP" in
    status)
        for stage in detect_k2 calibrate_k2 freeze_k2; do
            if [ "$stage" = detect_k2 ]; then extra=("${K2_DEV[@]}"); else extra=("${K2_CAL[@]}"); fi
            run_readonly python scripts/check_stage_done.py --show 5 "stage=$stage" "methods=[$M]" \
                "${extra[@]}" "${BENCH_OVERRIDES[@]}" || true
        done
        if posthoc_frozen "$M"; then run_info "$M is frozen"; else run_info "$M is NOT frozen"; fi
        ;;
    k2_detect)
        if [ "$M" = mcss ]; then jobs=1; else jobs=2; fi
        posthoc_submit "$M/k2_detect" none "$jobs" stage=detect_k2 "methods=[$M]" "${K2_DEV[@]}"
        ;;
    k2_calibrate) posthoc_submit "$M/k2_calibrate" none 1 stage=calibrate_k2 "methods=[$M]" "${K2_CAL[@]}" ;;
    freeze_k2) posthoc_submit "$M/freeze_k2" none 1 stage=freeze_k2 "methods=[$M]" "${K2_CAL[@]}" ;;
    aggregated_verify) aggregated_job verify "${ARGS[0]}" P6_aggregated_dev_v2.txt ;;
    aggregated_calibrate)
        frozen=()
        for m in "${POSTHOC_METHODS[@]}"; do
            if posthoc_frozen "$m"; then frozen+=("$m"); fi
        done
        if [ "${#frozen[@]}" -gt 0 ]; then
            run_info "already frozen: ${frozen[*]}; the aggregated thresholds are fixed: nothing to do (nothing submitted, nothing written)"
            exit 0
        fi
        aggregated_job calibrate "${ARGS[0]}" P6_aggregated_calibrate.txt
        ;;
    freeze)
        if posthoc_frozen "$M"; then
            run_info "$M is already frozen: nothing to do (nothing written)"
            exit 0
        fi
        if [ "$RUN_MODE" = "run" ]; then
            [ "${FREEZE_APPROVED:-}" = yes ] || run_die "the freeze needs the approval of the user: FREEZE_APPROVED=yes"
            posthoc_require_writable
            posthoc_start_log "freeze_$M"
        fi
        run_local python scripts/freeze_method.py "$M"
        ;;
esac
