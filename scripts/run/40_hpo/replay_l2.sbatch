#!/usr/bin/env bash
# Job of the step `replay_l2` of phase 40: check of the PromptMark grid rebuilt from its
# trajectories (ADR-009) on L2, with the correctness loop off (D27; M9). A check, not a result.
# Submitted by scripts/run/40_hpo/run.sh, which sets the partition, resources and job log.
#
# It runs the same command as scripts/m9_promptmark_replay_l2.sh,
#   python scripts/verify_promptmark_replay.py --level L2,
# with these differences:
#   - it works in the checkout given as first argument, not in a fixed path;
#   - the output goes to the new folder given as second argument (M9_promptmark_replay_l2.txt),
#     not to docs/milestone_logs/;
#   - the files of the method worker go to OUT_DIR/work (--out), not to
#     $WMB/tmp/promptmark_replay_L2;
#   - it stops unless paths.repo and paths.wmb (configs/paths/cluster.yaml) are this checkout
#     and $WMB.
#
# Usage:
#   replay_l2.sbatch --check REPO   only the checks above (login node, writes nothing)
#   replay_l2.sbatch REPO OUT_DIR   the job (OUT_DIR must exist and be empty)
set -euo pipefail
umask 002

die() { printf '[replay_l2] ERROR: %s\n' "$*" >&2; exit 1; }
info() { printf '[replay_l2] %s\n' "$*"; }

CHECK_ONLY=no
if [ "${1:-}" = "--check" ]; then CHECK_ONLY=yes; shift; fi
REPO="${1:?usage: replay_l2.sbatch [--check] REPO [OUT_DIR]}"
WMB="${WMB:?WMB is not set}"
cd "$REPO"
export PATH="$WMB/bench-core/bin:$PATH" WMB_REPO="$REPO" WMB
export PYTHONPATH="$REPO/src:$REPO/packages/bench-contracts"

CONF="$(python - <<'EOF'
from bench.config.builder import load_experiment

cfg = load_experiment(["paths=cluster", "stage=watermark"])
print(cfg.paths.repo, cfg.paths.wmb, sep="\t")
EOF
)" || die "cannot read the configuration of $REPO"
IFS=$'\t' read -r PATHS_REPO PATHS_WMB <<< "$CONF"
same_dir() { [ -d "$1" ] && [ -d "$2" ] && [ "$(cd "$1" && pwd -P)" = "$(cd "$2" && pwd -P)" ]; }

info "checkout: $REPO"
info "paths.repo: $PATHS_REPO"
info "paths.wmb: $PATHS_WMB"
same_dir "$PATHS_REPO" "$REPO" \
    || die "paths.repo is not this checkout: set 'repo:' in configs/paths/cluster.yaml (REPRODUCING.md section 2)"
same_dir "$PATHS_WMB" "$WMB" \
    || die "paths.wmb is not WMB=$WMB: set 'wmb:' in configs/paths/cluster.yaml"
if [ "$CHECK_ONLY" = yes ]; then info "checks passed"; exit 0; fi

OUT="${2:?usage: replay_l2.sbatch REPO OUT_DIR}"
[ -d "$OUT" ] || die "output folder not found: $OUT"
[ ! -e "$OUT/work" ] || die "$OUT/work exists"
[ ! -e "$OUT/M9_promptmark_replay_l2.txt" ] || die "$OUT/M9_promptmark_replay_l2.txt exists"
echo "##### node $(hostname), $(date), commit $(git rev-parse HEAD)"
python scripts/verify_promptmark_replay.py --level L2 --out "$OUT/work" \
    | tee "$OUT/M9_promptmark_replay_l2.txt"
echo "##### done $(date)"
