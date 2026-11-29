WMB=/mnt/beegfs/did_tesi_nlp_330/icipriano/wm_bench
REPO=/mnt/beegfs/did_tesi_nlp_330/icipriano/repo_wm_bench
SRUN=(srun -p defq -A did_tesi_nlp_330 --qos did_tesi_nlp_330_defq_qos -c 4 --mem 16G -t 120)
EXPECTED=24d349b
OUTDIR="$WMB/report_tesi_20261128_v2"
LOG="$WMB/logs/P7_report_tesi_20261128_v2.txt"
cd "$REPO"
HEAD7="$(git rev-parse --short=7 HEAD)"
if [ "$HEAD7" != "$EXPECTED" ]; then echo "[STOP] HEAD is $HEAD7, expected $EXPECTED (git pull first)"
elif [ -e "$OUTDIR" ]; then echo "[SKIP] $OUTDIR exists (not overwritten)"
elif [ -e "$LOG" ] || [ -e "$LOG.tmp" ]; then echo "[SKIP] $LOG or $LOG.tmp exists (not overwritten)"
else
"${SRUN[@]}" bash -c '
  PY="$1"; cd "$2" || exit 9; OUTDIR="$3"; export MPLBACKEND=Agg
  echo "# P7 thesis report $(date -Is) $(hostname) HEAD $(git rev-parse --short=12 HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l)"
  echo "## scripts/report.py --with-p7a --with-capacity --out $OUTDIR"
  "$PY" scripts/report.py --with-p7a --with-capacity --out "$OUTDIR"; rc=$?
  echo "## exit $rc"; exit $rc
' _ "$WMB/bench-core/bin/python" "$REPO" "$OUTDIR" > "$LOG.tmp" 2>&1
rc=$?; if [ $rc -eq 0 ]; then mv -n "$LOG.tmp" "$LOG"; tail -n 25 "$LOG"; else echo "[FAIL] exit $rc: kept $LOG.tmp"; tail -n 60 "$LOG.tmp"; fi
fi
