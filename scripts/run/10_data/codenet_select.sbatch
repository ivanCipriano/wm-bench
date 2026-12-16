#!/usr/bin/env bash
# Job of the step `codenet_select` of phase 10: the CodeNet selection of L2 (M9, ADR-011).
# Submitted by scripts/run/10_data/run.sh, which sets the partition, resources and job log.
#
# It runs the same five steps, with the same commands, as scripts/m9_codenet_select.sh (the
# script that made the committed selection), with these differences:
#   - it works in the checkout given as first argument, not in a fixed path;
#   - its logs go to the new folder given as second argument, not to docs/milestone_logs/;
#   - the archive is extracted with --skip-old-files, so no file already extracted is replaced;
#   - before doing anything it stops unless:
#       * paths.repo and paths.wmb (configs/paths/cluster.yaml) are this checkout and $WMB,
#         because codenet_select.py writes the selection into paths.repo;
#       * configs/dataset/codenet_selected.yaml does not exist in this checkout;
#       * the CodeNet work folder ($WMB/tmp/codenet) does not exist, or was created by this
#         step for this same checkout (then a job that reached its time limit resumes there).
#
# Usage:
#   codenet_select.sbatch --check REPO   only the checks above (login node, writes nothing)
#   codenet_select.sbatch REPO OUT_DIR   the job (OUT_DIR must exist and be empty)
set -euo pipefail
umask 002

MARKER_NAME=".created_by_scripts_run_codenet_select"

die() { printf '[codenet_select] ERROR: %s\n' "$*" >&2; exit 1; }
info() { printf '[codenet_select] %s\n' "$*"; }

CHECK_ONLY=no
if [ "${1:-}" = "--check" ]; then CHECK_ONLY=yes; shift; fi
REPO="${1:?usage: codenet_select.sbatch [--check] REPO [OUT_DIR]}"
WMB="${WMB:?WMB is not set}"
cd "$REPO"
export PATH="$WMB/bench-core/bin:$PATH" WMB_REPO="$REPO"
export PYTHONPATH="$REPO/src:$REPO/packages/bench-contracts"

CONF="$(python - <<'EOF'
from bench.config.builder import load_experiment

cfg = load_experiment(["paths=cluster", "stage=prepare_data"])
spec = cfg.datasets["codenet"]
print(cfg.paths.repo, cfg.paths.wmb, spec.dirs["work"], spec.file("selected"), sep="\t")
EOF
)" || die "cannot read the configuration of $REPO"
IFS=$'\t' read -r PATHS_REPO PATHS_WMB WORK SELECTED <<< "$CONF"
ARCHIVE="$WMB/datasets/Project_CodeNet.tar.gz"
same_dir() { [ -d "$1" ] && [ -d "$2" ] && [ "$(cd "$1" && pwd -P)" = "$(cd "$2" && pwd -P)" ]; }

info "checkout: $REPO"
info "paths.repo: $PATHS_REPO"
info "paths.wmb: $PATHS_WMB"
info "work folder: $WORK"
info "selection file: $SELECTED"
same_dir "$PATHS_REPO" "$REPO" \
    || die "paths.repo is not this checkout: set 'repo:' in configs/paths/cluster.yaml (REPRODUCING.md section 2)"
same_dir "$PATHS_WMB" "$WMB" \
    || die "paths.wmb is not WMB=$WMB: set 'wmb:' in configs/paths/cluster.yaml"
[ ! -e "$SELECTED" ] \
    || die "$SELECTED exists: move the committed copy away first (REPRODUCING.md, CodeNet selection)"
[ -f "$ARCHIVE" ] || die "archive not found: $ARCHIVE"
if [ -e "$WORK" ]; then
    [ -f "$WORK/$MARKER_NAME" ] \
        || die "$WORK exists and was not created by this step: it is not touched"
    [ "$(cat "$WORK/$MARKER_NAME")" = "$REPO" ] \
        || die "$WORK was created for another checkout ($(cat "$WORK/$MARKER_NAME"))"
    info "work folder created by this step for this checkout: the job resumes there"
else
    info "work folder does not exist: the job creates it"
fi
if [ "$CHECK_ONLY" = yes ]; then info "checks passed"; exit 0; fi

OUT="${2:?usage: codenet_select.sbatch REPO OUT_DIR}"
[ -d "$OUT" ] || die "output folder not found: $OUT"
[ -z "$(ls -A "$OUT" | grep -v '^job_.*\.out$' || true)" ] || die "output folder not empty: $OUT"
set -o noclobber
LOG="$OUT/M9_codenet_select.txt"
module load apptainer/apptainer.module
if [ ! -e "$WORK" ]; then
    mkdir -p "$WORK"
    printf '%s\n' "$REPO" > "$WORK/$MARKER_NAME"
fi
echo "##### node $(hostname), $(date), commit $(git rev-parse HEAD)"

if [ ! -f "$WORK/candidates.json" ]; then
    echo "##### 1. candidates"
    python scripts/codenet_select.py candidates | tee -a "$LOG"
fi

if [ ! -f "$WORK/extracted.ok" ]; then
    echo "##### 2. extraction"
    first=$(tar -tzf "$ARCHIVE" | head -1 || true)
    case "$first" in
        Project_CodeNet/*) ;;
        *) die "unexpected archive prefix: $first" ;;
    esac
    (cd "$WMB/datasets" && tar -xzf "$ARCHIVE" --skip-old-files -T "$WORK/extract_list.txt")
    wanted=$(wc -l < "$WORK/extract_list.txt")
    found=$(sed 's#^#'"$WMB"'/datasets/#' "$WORK/extract_list.txt" | xargs -d '\n' ls 2>/dev/null | wc -l)
    echo "extracted $found of $wanted files" | tee -a "$LOG"
    [ "$found" -eq "$wanted" ] || die "missing files after extraction"
    : > "$WORK/extracted.ok"
fi

echo "##### 3. validate"
python scripts/codenet_select.py validate | tee -a "$LOG"

echo "##### 4. finalize"
if ! python scripts/codenet_select.py finalize | tee -a "$LOG"; then
    echo "##### STOP: fewer than 250 eligible problems; preview and comparison skipped"
    exit 0
fi
[ -f "$SELECTED" ] || { echo "STOP (see the log)"; exit 0; }

echo "##### 5. preview and dev negatives comparison"
python scripts/codenet_preview.py > "$OUT/M9_codenet_preview.txt"
python scripts/compare_dev_negatives.py > "$OUT/M9_negatives_compare.txt"
echo "##### done $(date)"
