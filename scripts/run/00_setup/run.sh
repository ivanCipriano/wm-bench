#!/usr/bin/env bash
# Phase 00: set up a checkout and check the installation on the cluster.
#
# Usage (from the repository root, on the cluster login node):
#   bash scripts/run/00_setup/run.sh STEP [--run] [--test-root]
#
# Steps:
#   submodules  git submodule sync + update --init on the pinned commits (scripts/setup_submodules.sh;
#               never --remote) and check that each submodule is at its commit and clean
#   patches     create build/patched/<method>/ with scripts/apply_patches.sh, only for methods whose
#               patched copy does not exist yet; existing copies are checked, never rebuilt
#   contracts   check (read-only) that bench_contracts imports in every environment of
#               configs/envs/envs.yaml and print where it comes from; it never installs
#   tools       non-Python attack tools (scripts/setup_tools.sh; needs internet; idempotent)
#   sandbox     build $WMB/containers/sandbox.sif (and with SANDBOX=l3 the L3 image) with
#               scripts/build_sandbox.sh, only if the image does not exist; an existing image is
#               checked against its .sha256 file and never rebuilt
#   doctor      bench doctor: checks of paths, environments, submodules, patches and images. Not
#               read-only: it creates the artifacts and tmp folders of the paths configuration
#               if they are missing, and writes and deletes a temporary file in each
#   selftest    one CPU job running the `selftest` stage (no model, data or GPU); use it with
#               --test-root to check that jobs run the code of this checkout
#   all         submodules, patches, contracts, tools, sandbox, doctor (not selftest)
#
# Options:
#   --run        do it (default: only print what would be done)
#   --test-root  test mode: code of this checkout and outputs in a new $WMB/_prove_pulizia/<timestamp>/
#   -h, --help   show this help
#
# Safety: nothing existing is overwritten or deleted. Steps that would replace something that
# already exists (patched copies, container images, method environments) stop or only check.
set -euo pipefail
# shellcheck source=../lib/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; }

if ! run_parse_common "$@"; then usage; exit 0; fi
[ "${#RUN_ARGS[@]}" -eq 1 ] || { usage >&2; exit 2; }
STEP="${RUN_ARGS[0]}"
cd "$RUN_REPO_ROOT"

METHODS_PATCHED=(sweet acw stone promptmark mcgmark)

# Run a command in run mode, print it in show mode.
do_or_show() {
    if [ "$RUN_MODE" = "run" ]; then
        run_info "running: $*"
        "$@"
    else
        run_info "would run: $*"
    fi
}

step_submodules() {
    do_or_show bash scripts/setup_submodules.sh
}

step_patches() {
    local m missing=()
    for m in "${METHODS_PATCHED[@]}"; do
        if [ -d "build/patched/$m" ]; then
            check_patched_copy "$m"
        else
            missing+=("$m")
        fi
    done
    if [ "${#missing[@]}" -eq 0 ]; then
        run_info "patches: every patched copy already exists; nothing to create"
        return 0
    fi
    do_or_show bash scripts/apply_patches.sh "${missing[@]}"
}

# Compare build/patched/<m>.patches.sha256 with the numbered patches in patches/<m>/.
check_patched_copy() {
    local m="$1" recorded current
    recorded="build/patched/$m.patches.sha256"
    [ -f "$recorded" ] || { run_warn "$m: $recorded missing"; return 0; }
    current="$(find "patches/$m" -maxdepth 1 -type f -name '[0-9][0-9][0-9][0-9]-*.patch' -print0 \
        | LC_ALL=C sort -z | xargs -0 -r sha256sum)"
    if [ "$current" = "$(cat "$recorded")" ]; then
        run_info "patches: $m copy exists and matches patches/$m/ (not rebuilt)"
    else
        run_warn "patches: $m copy exists but $recorded differs from patches/$m/; it is NOT rebuilt here"
    fi
}

step_contracts() {
    local name python line
    while IFS= read -r line; do
        name="${line%% *}"
        python="${line#* }"
        if [ ! -x "$python" ]; then
            run_warn "contracts: $name interpreter not found: $python"
            continue
        fi
        (cd / && env -u PYTHONPATH "$python" -c \
            'import sys, bench_contracts as b; print(sys.version.split()[0], b.__version__, b.__file__)') \
            | sed "s|^|[run] contracts: $name |" \
            || run_warn "contracts: $name cannot import bench_contracts"
    done < <(sed -n 's/^  \([A-Za-z0-9_-]*\): *{python: *\([^}]*\)}.*$/\1 \2/p' configs/envs/envs.yaml)
    run_info "contracts: check only. To install into a NEW environment see REPRODUCING.md (scripts/install_contracts.sh)."
}

step_tools() {
    do_or_show bash scripts/setup_tools.sh
}

step_sandbox() {
    local which="${SANDBOX:-}" name
    case "$which" in
        "") name=sandbox ;;
        l3) name=sandbox_l3 ;;
        *) run_die "SANDBOX must be empty or l3" ;;
    esac
    local sif="$WMB/containers/$name.sif"
    if [ -e "$sif" ]; then
        run_info "sandbox: $sif exists; checking its sha256 (not rebuilt)"
        [ -f "$sif.sha256" ] || run_die "$sif.sha256 missing"
        local expected actual
        expected="$(awk '{print $1}' "$sif.sha256")"
        actual="$(sha256sum "$sif" | awk '{print $1}')"
        [ "$expected" = "$actual" ] || run_die "sha256 mismatch for $sif: $actual != $expected"
        run_info "sandbox: sha256 OK ($actual)"
        return 0
    fi
    run_check_apptainer
    do_or_show bash scripts/build_sandbox.sh ${which:+"$which"}
}

step_doctor() {
    do_or_show bench doctor ${BENCH_OVERRIDES[@]+"${BENCH_OVERRIDES[@]}"}
}

step_selftest() {
    run_bench_submit "stage=selftest"
    if [ "$RUN_MODE" = "run" ] && [ -n "$RUN_TEST_ROOT" ]; then
        run_info "when the job ends, check the manifest written by the job:"
        run_info "  python -m json.tool $RUN_TEST_ROOT/artifacts/_selftest/selftest.parquet.manifest.json | grep -E '\"repo_(commit|dirty)\"'"
        run_info "  expected repo_commit: $(git rev-parse HEAD)"
    fi
}

case "$STEP" in
    submodules | patches | contracts | tools | sandbox | doctor | all) need_slurm=no ;;
    selftest) need_slurm=yes ;;
    *) usage >&2; run_die "unknown step: $STEP" ;;
esac
run_check_environment "$need_slurm"
if [ "$RUN_MODE" = "run" ]; then run_start_log "00_setup_$STEP"; fi
run_record_git_state
if [ -n "$RUN_TEST_ROOT" ]; then run_test_mode; fi

case "$STEP" in
    all)
        for s in submodules patches contracts tools sandbox doctor; do
            run_info "===== $s"
            "step_$s"
        done
        ;;
    *) "step_$STEP" ;;
esac
