#!/usr/bin/env bash
# Phase 180: reports of the post-hoc part, from the artifacts only.
#
# Usage (from the repository root, on the cluster login node):
#   bash scripts/run/180_posthoc_reports/run.sh STEP DIR [ARGS] [--run]
#
# Every step submits one CPU job on defq that reads the store and writes only into the new
# folder DIR (absolute path, must not exist; WMB_WRITE_ROOT=DIR in the job). The job log goes to
# $WMB/logs/run/; nothing is written into docs/milestone_logs/, $WMB/report or report/.
# The historical outputs are listed in docs/reproducing/multimark.md (reported numbers).
#
# Steps (only with --run; without it they show the command):
#   thesis DIR               report of the thesis: the five methods with P7.a and the capacity of
#                            MCGMark (scripts/report.py --with-p7a --with-capacity --out DIR/report;
#                            $WMB/report_tesi_20261128_v2)
#   posthoc DIR              report of P6 with mcss and multimark
#                            (scripts/report.py --with-posthoc --out DIR/report;
#                            P6_report_test_v3.txt)
#   aggregated DIR           aggregated detection on the test split
#                            (scripts/report_aggregated.py evaluate --split test --levels L1 L2 L3;
#                            P6_aggregated_test.txt)
#   capacity DIR METHOD HASH capacity by number of sites of a frozen configuration on L1-L3 test,
#                            with the attacked cells (scripts/report_capacity.py;
#                            P6_capacity_test_<METHOD>_<HASH>_v3.txt). HASH: mcss 1d3087c73439,
#                            multimark e52b040770df or 3fed1f1c1e24
#   examples DIR             code examples of P6 (scripts/report_attack_examples.py;
#                            P6_examples_test.md)
#   p8 DIR                   report of P8 (scripts/report_p8.py --out DIR/report; P8_report.txt and
#                            $WMB/p8_message_length/report)
#
# Options:
#   --run        submit (default: only show the command)
#   -h, --help   show this help
set -euo pipefail
# shellcheck source=../100_posthoc_setup/posthoc_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/../100_posthoc_setup/posthoc_lib.sh"

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; }

if ! run_parse_common "$@"; then usage; exit 0; fi
[ "${#RUN_ARGS[@]}" -ge 2 ] || { usage >&2; exit 2; }
STEP="${RUN_ARGS[0]}"
DIR="${RUN_ARGS[1]}"
ARGS=("${RUN_ARGS[@]:2}")
cd "$RUN_REPO_ROOT"

case "$STEP" in
    thesis | posthoc | aggregated | examples | p8)
        run_expect_args 0 "180_posthoc_reports/run.sh $STEP DIR" ${ARGS[@]+"${ARGS[@]}"}
        ;;
    capacity)
        run_expect_args 2 "180_posthoc_reports/run.sh capacity DIR METHOD HASH" ${ARGS[@]+"${ARGS[@]}"}
        case "${ARGS[0]}:${ARGS[1]}" in
            mcss:1d3087c73439 | multimark:e52b040770df | multimark:3fed1f1c1e24) ;;
            *) run_die "'${ARGS[0]} ${ARGS[1]}' is not a frozen configuration of P6" ;;
        esac
        ;;
    *) usage >&2; run_die "unknown step: $STEP" ;;
esac
posthoc_require_new "$DIR"
posthoc_init 180_posthoc_reports yes

# Submit one report job that writes only into the new folder DIR:
#   report_job <cpus> <memory> <time> <script> <args...>
report_job() {
    local cpus="$1" mem="$2" time="$3"
    shift 3
    if [ "$RUN_MODE" = "run" ]; then
        posthoc_require_writable
        run_require_slots 1
        mkdir -p -- "$(dirname "$DIR")"
        mkdir -- "$DIR" || run_die "cannot create $DIR"
    fi
    posthoc_sbatch "$STEP" defq "$time" "--cpus-per-task=$cpus" "--mem=$mem" \
        -- "$POSTHOC_JOB" "$RUN_REPO_ROOT" --write-root "$DIR" -- "$@"
}

case "$STEP" in
    thesis) report_job 4 16G 02:00:00 scripts/report.py --with-p7a --with-capacity --out "$DIR/report" ;;
    posthoc) report_job 4 16G 02:00:00 scripts/report.py --with-posthoc --out "$DIR/report" ;;
    aggregated)
        report_job 2 16G 02:00:00 scripts/report_aggregated.py evaluate --split test \
            --levels L1 L2 L3 --out "$DIR/tables" --report "$DIR/P6_aggregated_test.txt" \
            "${BENCH_OVERRIDES[@]}"
        ;;
    capacity)
        m="${ARGS[0]}"
        h="${ARGS[1]}"
        report_job 2 16G 02:00:00 scripts/report_capacity.py --method "$m" --config-hash "$h" \
            --levels L1 L2 L3 --threshold-levels L1 L2 --split test --attacks \
            --out-dir "$DIR/capacity_v3_${m}_$h" --report "$DIR/P6_capacity_test_${m}_${h}_v3.txt" \
            "${BENCH_OVERRIDES[@]}"
        ;;
    examples)
        report_job 2 16G 01:00:00 scripts/report_attack_examples.py --md "$DIR/P6_examples_test.md" \
            --tex-dir "$DIR/tex"
        ;;
    p8) report_job 4 32G 04:00:00 scripts/report_p8.py --out "$DIR/report" "${BENCH_OVERRIDES[@]}" ;;
esac
