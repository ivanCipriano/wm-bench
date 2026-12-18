#!/usr/bin/env bash
# Phase 160: P7.b (post-hoc methods on human code) and P7.c (flip rate, T2.1 by type).
#
# Usage (from the repository root, on the cluster login node):
#   bash scripts/run/160_p7_analyses/run.sh STEP [ARGS] [--run]
#
# Both analyses read the frozen cells of P6 (phases 120-140) and write only into a new folder
# OUT: the job sets WMB_WRITE_ROOT=OUT, so the artifact store is only read. The results of the
# thesis are in $WMB/p7b_human_code (L1, L2), $WMB/p7b_human_code_v2 (L3), $WMB/p7c_flip_rate_v2
# and $WMB/p7c_t2_1_by_type_v2. Each job prints a header and the command; its log goes to
# $WMB/logs/run/ (nothing is copied into docs/milestone_logs/).
#
# Read-only steps (they always run; nothing is written):
#   human_code_status LEVEL AREA   plan of P7.b on a level and the views already in AREA
#                                  (scripts/human_code_experiment.py --dry-run)
#   human_code_report LEVEL AREA   report of P7.b from the views in AREA (... --report)
#   flip_check_sites               sites availability of P7.c
#                                  (scripts/p7c_flip_rate.py --check-sites)
# Steps that submit one CPU job on defq (only with --run):
#   human_code LEVEL OUT [LIMIT]   P7.b on L1, L2 or L3 (scripts/human_code_experiment.py
#                                  --level LEVEL --out OUT [--limit LIMIT]; Apptainer; 16 CPUs,
#                                  64 GB, 9 h at most, as scripts/cluster/human_code_experiment.sh).
#                                  LIMIT items per level is for a trial.
#   flip_rate OUT                  P7.c(1) flip rate per channel (scripts/p7c_flip_rate.py --out)
#   by_type OUT                    P7.c(2) T2.1 by applied type (scripts/p7c_flip_rate.py --by-type)
#
# OUT is an absolute path that must not exist; it is created just before the submission.
#
# Options:
#   --run        submit (default: show the command)
#   -h, --help   show this help
set -euo pipefail
# shellcheck source=../100_posthoc_setup/posthoc_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/../100_posthoc_setup/posthoc_lib.sh"

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; }

if ! run_parse_common "$@"; then usage; exit 0; fi
[ "${#RUN_ARGS[@]}" -ge 1 ] || { usage >&2; exit 2; }
STEP="${RUN_ARGS[0]}"
ARGS=("${RUN_ARGS[@]:1}")
cd "$RUN_REPO_ROOT"

check_level() {
    case "$1" in L1 | L2 | L3) ;; *) run_die "unknown level '$1'" ;; esac
}

case "$STEP" in
    human_code_status | human_code_report)
        run_expect_args 2 "160_p7_analyses/run.sh $STEP LEVEL AREA" ${ARGS[@]+"${ARGS[@]}"}
        check_level "${ARGS[0]}"
        [ -d "${ARGS[1]}" ] || run_die "${ARGS[1]} is not a folder"
        ;;
    flip_check_sites) run_expect_args 0 "160_p7_analyses/run.sh flip_check_sites" ${ARGS[@]+"${ARGS[@]}"} ;;
    human_code)
        [ "${#ARGS[@]}" -eq 2 ] || [ "${#ARGS[@]}" -eq 3 ] \
            || run_die "wrong arguments; usage: 160_p7_analyses/run.sh human_code LEVEL OUT [LIMIT]"
        check_level "${ARGS[0]}"
        posthoc_require_new "${ARGS[1]}"
        if [ "${#ARGS[@]}" -eq 3 ]; then
            [[ "${ARGS[2]}" =~ ^[1-9][0-9]*$ ]] || run_die "LIMIT must be a positive number"
        fi
        ;;
    flip_rate | by_type)
        run_expect_args 1 "160_p7_analyses/run.sh $STEP OUT" ${ARGS[@]+"${ARGS[@]}"}
        posthoc_require_new "${ARGS[0]}"
        ;;
    *) usage >&2; run_die "unknown step: $STEP" ;;
esac
case "$STEP" in
    human_code | flip_rate | by_type) posthoc_init 160_p7_analyses yes ;;
    *) posthoc_init 160_p7_analyses no ;;
esac

# Submit one job that writes only into the new folder $1:
#   p7_job <step> <out> <cpus> <memory> <time> [--apptainer] -- <script> <args...>
p7_job() {
    local step="$1" out="$2" cpus="$3" mem="$4" time="$5"
    shift 5
    local opts=()
    while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do opts+=("$1"); shift; done
    shift
    if [ "$RUN_MODE" = "run" ]; then
        posthoc_require_writable
        run_require_slots 1
        mkdir -p -- "$(dirname "$out")"
        mkdir -- "$out" || run_die "cannot create $out"
    fi
    posthoc_sbatch "$step" defq "$time" "--cpus-per-task=$cpus" "--mem=$mem" \
        -- "$POSTHOC_JOB" "$RUN_REPO_ROOT" ${opts[@]+"${opts[@]}"} --write-root "$out" -- "$@"
}

case "$STEP" in
    human_code_status)
        run_readonly python scripts/human_code_experiment.py --dry-run --level "${ARGS[0]}" --out "${ARGS[1]}"
        ;;
    human_code_report)
        run_readonly python scripts/human_code_experiment.py --report --level "${ARGS[0]}" --out "${ARGS[1]}"
        ;;
    flip_check_sites) run_readonly python scripts/p7c_flip_rate.py --check-sites ;;
    human_code)
        limit=()
        if [ "${#ARGS[@]}" -eq 3 ]; then limit=(--limit "${ARGS[2]}"); fi
        p7_job "human_code_${ARGS[0]}" "${ARGS[1]}" 16 64G 09:00:00 --apptainer \
            -- scripts/human_code_experiment.py --level "${ARGS[0]}" --out "${ARGS[1]}" ${limit[@]+"${limit[@]}"}
        ;;
    flip_rate) p7_job flip_rate "${ARGS[0]}" 4 32G 03:00:00 -- scripts/p7c_flip_rate.py --out "${ARGS[0]}" ;;
    by_type) p7_job by_type "${ARGS[0]}" 4 32G 03:00:00 -- scripts/p7c_flip_rate.py --by-type "${ARGS[0]}" ;;
esac
