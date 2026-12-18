#!/usr/bin/env bash
# Job of the post-hoc phases for the steps that `bench submit` does not cover (aggregated
# detection, P7.b, P7.c, reports): one Python script of the checkout, in bench-core.
# Submitted by posthoc_sbatch (posthoc_lib.sh), which sets partition, account, QoS, time limit,
# resources and job log.
#
# Usage:
#   posthoc_job.sbatch REPO [--apptainer] [--write-root DIR] -- SCRIPT [ARGS...]
#
#   REPO              the checkout: its code is used (PYTHONPATH, WMB_REPO)
#   --apptainer       load the Apptainer module (P7.b runs the tests of the code in the sandbox)
#   --write-root DIR  WMB_WRITE_ROOT=DIR: the artifact store of the job writes only under DIR
#                     (a folder created by the phase; without the option the job inherits
#                     WMB_WRITE_ROOT, if any)
#   SCRIPT [ARGS...]  the script, relative to REPO, and its arguments
#
# It prints node, commit, local changes, job and command before running the script, as the
# logs of P6 and P7 did. Its output goes to the job log only: nothing is copied into
# docs/milestone_logs/.
set -euo pipefail
umask 002

die() { printf '[posthoc_job] ERROR: %s\n' "$*" >&2; exit 1; }

REPO="${1:?usage: posthoc_job.sbatch REPO [--apptainer] [--write-root DIR] -- SCRIPT [ARGS...]}"
shift
APPTAINER=no
while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do
    case "$1" in
        --apptainer) APPTAINER=yes; shift ;;
        --write-root)
            [ -d "${2:-}" ] || die "--write-root ${2:-}: not an existing folder"
            export WMB_WRITE_ROOT="$2"
            shift 2
            ;;
        *) die "unknown option $1" ;;
    esac
done
[ "${1:-}" = "--" ] || die "missing '--' before the script"
shift
[ "$#" -ge 1 ] || die "missing script"
WMB="${WMB:?WMB is not set}"
cd "$REPO"
[ -f "$1" ] || die "$1 not found in $REPO"
if [ "$APPTAINER" = yes ]; then
    # shellcheck disable=SC1091
    module load apptainer/apptainer.module >/dev/null 2>&1 || true
    command -v apptainer >/dev/null 2>&1 || die "apptainer not found"
fi
export PATH="$WMB/bench-core/bin:$PATH" WMB_REPO="$REPO" WMB PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg  # figures without a display, as scripts/cluster/report_tesi_v2.sh
export PYTHONPATH="$REPO/src:$REPO/packages/bench-contracts"
echo "##### node $(hostname)  HEAD $(git rev-parse --short=12 HEAD)  dirty $(git status --porcelain --untracked-files=no | wc -l)  job ${SLURM_JOB_ID:-none}  cpus ${SLURM_CPUS_PER_TASK:-?}  WMB_WRITE_ROOT=${WMB_WRITE_ROOT:-}"
echo "##### python $*"
exec python "$@"
