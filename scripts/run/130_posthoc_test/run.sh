#!/usr/bin/env bash
# Phase 130: clean test of the post-hoc methods mcss and multimark on L1, L2 and L3 (P6).
#
# Usage (from the repository root, on the cluster login node):
#   bash scripts/run/130_posthoc_test/run.sh STEP METHOD [KEY] [--run]
#
# METHOD is mcss or multimark. Both must be frozen (phase 120): the test split of a post-hoc
# method is refused before the freeze (src/bench/hpo/posthoc_freeze.py).
#
# The steps are those of the chains that produced the results (src/bench/chains.py,
# posthoc_steps), read by chain_steps.py: the same stage, overrides and parallel jobs. KEY is
# L1/watermark, L1/execute, L1/detect, L1/metrics, and the same for L2 and L3 (on L3 only the
# ClassEval problems). Run a step only when the steps in its 'after:' column are complete.
#
# Read-only steps (they always run; nothing is written):
#   list METHOD          the steps, in order, with stage, jobs, GPU and 'after:'
#   status METHOD KEY    outputs of the step found complete (scripts/check_stage_done.py)
#   check METHOD LEVEL   summary of the test of the method on a level (scripts/check_test.py)
#   verify METHOD        plan and completeness of every step, in the format of the planning of
#                        R2/R4 (### chain:<key> lines and cell keys with config_hash)
# Step that submits (only with --run):
#   submit METHOD KEY    one `bench submit`. If all its cells are complete it stops with
#                        "nothing to do" before any sbatch and any write.
#
# Without --run every step only reads: the code of this checkout reads $WMB/artifacts, and the
# store refuses every write (WMB_WRITE_ROOT at a folder that is never created).
#
# Options:
#   --run        submit (default: show the check and the plan of bench submit --dry-run)
#   -h, --help   show this help
set -euo pipefail
# shellcheck source=../100_posthoc_setup/posthoc_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/../100_posthoc_setup/posthoc_lib.sh"

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; }

if ! run_parse_common "$@"; then usage; exit 0; fi
[ "${#RUN_ARGS[@]}" -ge 2 ] || { usage >&2; exit 2; }
STEP="${RUN_ARGS[0]}"
METHOD="${RUN_ARGS[1]}"
ARGS=("${RUN_ARGS[@]:2}")
cd "$RUN_REPO_ROOT"
posthoc_check_method "$METHOD" "${POSTHOC_METHODS[@]}"

case "$STEP" in
    list | verify) run_expect_args 0 "130_posthoc_test/run.sh $STEP METHOD" ${ARGS[@]+"${ARGS[@]}"} ;;
    status | submit) run_expect_args 1 "130_posthoc_test/run.sh $STEP METHOD KEY" ${ARGS[@]+"${ARGS[@]}"} ;;
    check)
        run_expect_args 1 "130_posthoc_test/run.sh check METHOD L1|L2|L3" ${ARGS[@]+"${ARGS[@]}"}
        case "${ARGS[0]}" in L1 | L2 | L3) ;; *) run_die "unknown level '${ARGS[0]}'" ;; esac
        ;;
    *) usage >&2; run_die "unknown step: $STEP" ;;
esac
if [ "$STEP" = submit ]; then posthoc_init 130_posthoc_test yes; else posthoc_init 130_posthoc_test no; fi

case "$STEP" in
    list) posthoc_chain_list posthoc "$METHOD" clean ;;
    verify) posthoc_chain_verify posthoc "$METHOD" clean ;;
    status) posthoc_chain_status posthoc "$METHOD" clean "${ARGS[0]}" ;;
    check) run_readonly python scripts/check_test.py "$METHOD" --level "${ARGS[0]}" ;;
    submit) posthoc_chain_step posthoc "$METHOD" clean "${ARGS[0]}" ;;
esac
