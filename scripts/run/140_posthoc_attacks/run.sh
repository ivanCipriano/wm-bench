#!/usr/bin/env bash
# Phase 140: attacks, T3.1, control of T2.2 and imperceptibility of mcss and multimark (P6).
#
# Usage (from the repository root, on the cluster login node):
#   bash scripts/run/140_posthoc_attacks/run.sh STEP METHOD [ARGS] [--run]
#
# METHOD is mcss or multimark, frozen (phase 120), with the clean test done (phase 130).
#
# The steps are those of the chains that produced the results (src/bench/chains.py,
# posthoc_steps: attacks per level with the points of POSTHOC_POINTS, T3.1 with detect_k2,
# negative control of T2.2, M12), read by scripts/run/130_posthoc_test/chain_steps.py: the same
# stage, overrides and parallel jobs. KEY examples: L1/T1.4/attack, L2/T2.4k/metrics,
# L1/T3.1/k2_detect, L1/T2.2/control_detect, M12/perplexity. The negative control of T2.2 also
# needs the attacked baseline base/L1/T2.2/control_attack of the five methods (REPRODUCING.md,
# phase 60). Run a step only when the steps in its 'after:' column are complete.
#
# Read-only steps (they always run; nothing is written):
#   list METHOD          the steps, in order, with stage, jobs, GPU and 'after:'
#   status METHOD KEY    outputs of the step found complete (scripts/check_stage_done.py)
#   attacks METHOD ATTACKS LEVEL
#                        summary of the attacks on a level (scripts/check_attacks.py; ATTACKS
#                        is one attack or a comma-separated list, e.g. T1.4,T2.5)
#   m12 METHOD           summary of the imperceptibility metrics (scripts/check_m12.py)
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
    list | verify) run_expect_args 0 "140_posthoc_attacks/run.sh $STEP METHOD" ${ARGS[@]+"${ARGS[@]}"} ;;
    status | submit) run_expect_args 1 "140_posthoc_attacks/run.sh $STEP METHOD KEY" ${ARGS[@]+"${ARGS[@]}"} ;;
    attacks)
        run_expect_args 2 "140_posthoc_attacks/run.sh attacks METHOD ATTACKS L1|L2|L3" ${ARGS[@]+"${ARGS[@]}"}
        case "${ARGS[1]}" in L1 | L2 | L3) ;; *) run_die "unknown level '${ARGS[1]}'" ;; esac
        ;;
    m12) run_expect_args 0 "140_posthoc_attacks/run.sh m12 METHOD" ${ARGS[@]+"${ARGS[@]}"} ;;
    *) usage >&2; run_die "unknown step: $STEP" ;;
esac
if [ "$STEP" = submit ]; then posthoc_init 140_posthoc_attacks yes; else posthoc_init 140_posthoc_attacks no; fi

case "$STEP" in
    list) posthoc_chain_list posthoc "$METHOD" rest ;;
    verify) posthoc_chain_verify posthoc "$METHOD" rest ;;
    status) posthoc_chain_status posthoc "$METHOD" rest "${ARGS[0]}" ;;
    attacks) run_readonly python scripts/check_attacks.py "$METHOD" "${ARGS[0]}" --level "${ARGS[1]}" ;;
    m12) run_readonly python scripts/check_m12.py "$METHOD" ;;
    submit) posthoc_chain_step posthoc "$METHOD" rest "${ARGS[0]}" ;;
esac
