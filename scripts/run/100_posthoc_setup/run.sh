#!/usr/bin/env bash
# Phase 100: MultiMark library and patched copies of the post-hoc methods (no job; login node).
#
# Usage (from the repository root, on the cluster login node):
#   bash scripts/run/100_posthoc_setup/run.sh STEP [ARGS] [--run]
#
# The submodules, the environments and `bench doctor` are in phase 00 (00_setup), as for the
# other methods. This phase checks and creates what only the post-hoc methods use.
#
# Read-only step (it always runs):
#   check               third_party/multimark recorded and checked out at b2b6c18; the copy of
#                       P6 (build/patched/multimark) at the same commit and with the fingerprint
#                       of P6/P8; the copy of P8 (build/patched/multimark_p8) identical to
#                       patches/multimark_p8/tree_3ffc8ff.txt; config_hash of the frozen
#                       configurations recomputed with this library
#                       (scripts/posthoc_config_hashes.py)
# Step that writes files (only with --run):
#   patches COPY        create build/patched/COPY with scripts/apply_patches.sh COPY, where COPY is
#                       multimark (mcss and multimark, P6 and P7) or multimark_p8 (P8). Refused
#                       if the copy already exists: scripts/apply_patches.sh would delete and
#                       rebuild it.
#
# Options:
#   --run        run the 'patches' step (default: only show the command)
#   -h, --help   show this help
set -euo pipefail
# shellcheck source=posthoc_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/posthoc_lib.sh"

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; }

# Values recorded by P6 and P8 (configs/freeze/posthoc.yaml, docs/milestone_logs/P8_*.txt).
P6_FINGERPRINT=f204ef4b29b88f30a3a46967d9317469bd2eaecca7bdb37816546eb90d63de9b
P8_TREE=patches/multimark_p8/tree_3ffc8ff.txt
MCSS_HASH=1d3087c73439
PRUDENT_HASH=e52b040770df
HIGH_CAPACITY_HASH=3fed1f1c1e24

if ! run_parse_common "$@"; then usage; exit 0; fi
[ "${#RUN_ARGS[@]}" -ge 1 ] || { usage >&2; exit 2; }
STEP="${RUN_ARGS[0]}"
ARGS=("${RUN_ARGS[@]:1}")
cd "$RUN_REPO_ROOT"

case "$STEP" in
    check) run_expect_args 0 "100_posthoc_setup/run.sh check" ${ARGS[@]+"${ARGS[@]}"} ;;
    patches)
        run_expect_args 1 "100_posthoc_setup/run.sh patches multimark|multimark_p8" "${ARGS[@]}"
        case "${ARGS[0]}" in
            multimark | multimark_p8) ;;
            *) run_die "unknown copy '${ARGS[0]}': multimark or multimark_p8" ;;
        esac
        ;;
    *) usage >&2; run_die "unknown step: $STEP" ;;
esac
posthoc_init 100_posthoc_setup no

case "$STEP" in
    check)
        status=0
        link="$(git ls-files --stage -- third_party/multimark | awk '$1 == "160000" {print $2}')"
        head="$(git -C third_party/multimark rev-parse HEAD 2>/dev/null || echo none)"
        copy="$(cat build/patched/multimark.source_commit 2>/dev/null || echo none)"
        for pair in "submodule recorded:$link" "submodule checked out:$head" "copy build/patched/multimark:$copy"; do
            if [ "${pair#*:}" = "$POSTHOC_LIBRARY_COMMIT" ]; then
                run_info "OK   ${pair%%:*} at $POSTHOC_LIBRARY_COMMIT"
            else
                run_warn "FAIL ${pair%%:*} at ${pair#*:}, expected $POSTHOC_LIBRARY_COMMIT"
                status=1
            fi
        done
        if [ -d build/patched/multimark ]; then
            fingerprint="$(python scripts/p8_copy_check.py fingerprint build/patched/multimark | awk '{print $1}')"
            if [ "$fingerprint" = "$P6_FINGERPRINT" ]; then
                run_info "OK   build/patched/multimark has the fingerprint of P6 ($P6_FINGERPRINT)"
            else
                run_warn "FAIL build/patched/multimark fingerprint $fingerprint, expected $P6_FINGERPRINT"
                status=1
            fi
        fi
        if [ -d build/patched/multimark_p8 ]; then
            run_readonly python scripts/p8_copy_check.py tree build/patched/multimark_p8 "$P8_TREE" || status=1
        else
            run_info "build/patched/multimark_p8 does not exist (needed only by P8, phase 170): patches multimark_p8"
        fi
        if [ "$copy" = "$POSTHOC_LIBRARY_COMMIT" ]; then
            hashes="$(python scripts/posthoc_config_hashes.py --methods mcss multimark --expect-commit "$POSTHOC_LIBRARY_COMMIT" "${BENCH_OVERRIDES[@]}")" || status=1
            printf '%s\n' "$hashes"
            for h in "$MCSS_HASH" "$PRUDENT_HASH" "$HIGH_CAPACITY_HASH"; do
                case "$hashes" in
                    *"$h"*) run_info "OK   frozen configuration $h found" ;;
                    *) run_warn "FAIL frozen configuration $h not found"; status=1 ;;
                esac
            done
        fi
        [ "$status" -eq 0 ] || run_die "some checks failed (see above)"
        run_info "all checks passed"
        ;;
    patches)
        name="${ARGS[0]}"
        dest="build/patched/$name"
        if [ -e "$dest" ] || [ -e "$dest.source_commit" ]; then
            run_info "$dest already exists: nothing to do (use 'check' to compare it with P6/P8)"
            exit 0
        fi
        if [ "$RUN_MODE" = "run" ]; then posthoc_start_log "patches_$name"; fi
        run_local bash scripts/apply_patches.sh "$name"
        ;;
esac
