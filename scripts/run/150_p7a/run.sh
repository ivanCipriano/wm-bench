#!/usr/bin/env bash
# Phase 150: P7.a, attacks T1.6 and T2.5 on L1 and L2 test for ACW, STONE and MCGMark.
#
# Usage (from the repository root, on the cluster login node):
#   bash scripts/run/150_p7a/run.sh STEP METHOD [ARGS] [--run]
#
# METHOD is acw, stone or mcgmark, with its L1 and L2 test done (REPRODUCING.md, phases 50 and
# 60, and the chains of section 7.6). ACW also has the "-reduced" points (ADR-018 §5).
#
# The steps are those of the chains that produced the results (src/bench/chains.py, p7a_steps),
# read by scripts/run/130_posthoc_test/chain_steps.py: the same stage, overrides and parallel
# jobs. KEY examples: L1/T1.6/attack, L2/T2.5/metrics, L1/T1.6-reduced/detect. Run a step only
# when the steps in its 'after:' column are complete.
#
# Read-only steps (they always run; nothing is written):
#   list METHOD          the steps, in order, with stage, jobs, GPU and 'after:'
#   status METHOD KEY    outputs of the step found complete (scripts/check_stage_done.py)
#   attacks METHOD LEVEL summary of T1.6 and T2.5 on L1 or L2 (scripts/check_attacks.py)
#   cost METHOD          cost of the missing cells (scripts/estimate_closing_cost.py --only)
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
posthoc_check_method "$METHOD" acw stone mcgmark

case "$STEP" in
    list | verify | cost) run_expect_args 0 "150_p7a/run.sh $STEP METHOD" ${ARGS[@]+"${ARGS[@]}"} ;;
    status | submit) run_expect_args 1 "150_p7a/run.sh $STEP METHOD KEY" ${ARGS[@]+"${ARGS[@]}"} ;;
    attacks)
        run_expect_args 1 "150_p7a/run.sh attacks METHOD L1|L2" ${ARGS[@]+"${ARGS[@]}"}
        case "${ARGS[0]}" in L1 | L2) ;; *) run_die "unknown level '${ARGS[0]}'" ;; esac
        ;;
    *) usage >&2; run_die "unknown step: $STEP" ;;
esac
if [ "$STEP" = submit ]; then posthoc_init 150_p7a yes; else posthoc_init 150_p7a no; fi

case "$STEP" in
    list) posthoc_chain_list p7a "$METHOD" all ;;
    verify) posthoc_chain_verify p7a "$METHOD" all ;;
    status) posthoc_chain_status p7a "$METHOD" all "${ARGS[0]}" ;;
    attacks) run_readonly python scripts/check_attacks.py "$METHOD" T1.6,T2.5 --level "${ARGS[0]}" ;;
    cost)
        run_readonly python scripts/estimate_closing_cost.py --only "$METHOD/L1/T1.6" \
            --only "$METHOD/L1/T2.5" --only "$METHOD/L2/T1.6" --only "$METHOD/L2/T2.5"
        ;;
    submit) posthoc_chain_step p7a "$METHOD" all "${ARGS[0]}" ;;
esac
