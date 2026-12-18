#!/usr/bin/env bash
# Phase 110: development of the post-hoc methods (P0-P4), read only.
#
# Usage (from the repository root, on the cluster login node or on any copy of the repository):
#   bash scripts/run/110_posthoc_dev/run.sh logs [ROUND]
#
# The development rounds chose the configurations frozen in P6 (phase 120); no number of the
# thesis comes from them. They are not submitted again from scripts/run/: the historical scripts
# below write into docs/milestone_logs/, and several report scripts check the patched copy at
# the commit of their round (--expect-commit 0664817 for round 4, and the commits of P3 and P4),
# while third_party/multimark is now at b2b6c18. This phase prints, for each round, the
# historical script that produced it and its logs, with their first line (date, commit) and
# their sha256, so that every result can be found and checked.
#
# Read-only step (it only reads docs/milestone_logs/; nothing is written):
#   logs [ROUND]   ROUND is one of: p0_p1 round2 round3 attacks imperceptibility snake mcssfix
#                  round4 p3 p4 common other (default: all)
#
# Options:
#   -h, --help   show this help
set -euo pipefail
# shellcheck source=../100_posthoc_setup/posthoc_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/../100_posthoc_setup/posthoc_lib.sh"

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; }

# round | historical script(s) | logs (in docs/milestone_logs/)
ROUNDS=(
    "p0_p1|scripts/inventory_sites.sh, scripts/codenet_extra.sh, scripts/mcss_band_detail.py, scripts/single_letter_choice.py|P0_candidates.txt P0_inventory.txt P0_inventory_extra.txt P0_mcss_selftest.txt P1_candidates_modlevel.txt P1_codenet_extra.txt P1_inventory_modlevel.txt P1_mcss_band_detail.txt P1_mcss_selftest_eel.txt P1_mcss_selftest_extra.txt P1_mcss_selftest_modlevel.txt P1_single_letter.txt"
    "round2|scripts/run_p2_round2.sh|P2_r2_dev.txt P2_r2_mcss_paper_attacks_none.txt P2_r2_mcss_selftest.txt"
    "round3|scripts/run_p2_round3.sh|P2_round3.txt"
    "attacks|scripts/run_p2_attacks_dev.sh, scripts/check_rename_t1_4.py|P2_attacks_dev.txt P2_rename_check_t1_4.txt"
    "imperceptibility|scripts/run_p2_imperceptibility_dev.sh, scripts/diag_imperceptibility_dev.py|P2_imperceptibility_dev.txt P2_imperceptibility_diag_dev.txt"
    "snake|scripts/run_p2_snake_dev.sh|P2_snake_dev.txt"
    "mcssfix|scripts/run_p2_mcssfix.sh|P2_attacks_dev_mcssfix.txt P2_imperceptibility_mcssfix.txt P2_rename_check_dev.txt P2_rename_check_mcssfix.txt P2_round3_mcssfix.txt P2_snake_mcssfix.txt P2_thresholds_mcssfix.txt"
    "round4|scripts/run_p2_round4.sh, scripts/inventory_sites.sh|P2_inventory_r4.txt P2_imperceptibility_round4.txt P2_rename_check_round4.txt P2_round4.txt P2_round4_capacity.txt P2_snake_round4.txt"
    "p3|scripts/run_p2_p3.sh|P3_capacity_dev.txt P3_dev.txt P3_imperceptibility_dev.txt P3_rename_check_dev.txt P3_snake_dev.txt"
    "p4|scripts/run_p4_dev.sh|P4_capacity_dev.txt P4_dev.txt P4_embed_identity_dev.txt P4_imperceptibility_dev.txt P4_mcss_table5.txt P4_rename_check_dev.txt P4_snake_dev.txt P4_t2_5_canonical.txt"
    "common|scripts/check_metrics_compat.py, scripts/mcss_paper_attacks.py|P2_metrics_compat.txt P2_metrics_compat_errors.txt P2_mcss_paper_attacks_none.txt"
    "other|the command is in the first lines of each log|P2_dev.txt P2_t1_6_canonical.txt"
)

if ! run_parse_common "$@"; then usage; exit 0; fi
[ "$RUN_MODE" = "show" ] || run_die "phase 110 only reads: --run is not used"
[ -z "$RUN_TEST_ROOT" ] || run_die "--test-root is not used by phase 110"
[ "${#RUN_ARGS[@]}" -ge 1 ] && [ "${RUN_ARGS[0]}" = logs ] || { usage >&2; exit 2; }
[ "${#RUN_ARGS[@]}" -le 2 ] || run_die "wrong arguments; usage: 110_posthoc_dev/run.sh logs [ROUND]"
WANT="${RUN_ARGS[1]:-all}"
cd "$RUN_REPO_ROOT"
run_record_git_state

found=no
missing=0
for row in "${ROUNDS[@]}"; do
    IFS='|' read -r round scripts logs <<< "$row"
    [ "$WANT" = all ] || [ "$WANT" = "$round" ] || continue
    found=yes
    printf '\n### %s: %s\n' "$round" "$scripts"
    for log in $logs; do
        path="docs/milestone_logs/$log"
        if [ -f "$path" ]; then
            sum="$(sha256sum "$path" | cut -c1-16)"
            first="$(grep -m1 -v -e '^srun:' -e '^ *$' "$path" | cut -c1-110 || true)"
            printf '  %-36s sha256 %s  %s\n' "$log" "$sum" "$first"
        else
            printf '  %-36s MISSING\n' "$log"
            missing=$((missing + 1))
        fi
    done
done
[ "$found" = yes ] || run_die "unknown round '$WANT'"
[ "$missing" -eq 0 ] || run_die "$missing log(s) missing"
run_info "all the logs are present"
