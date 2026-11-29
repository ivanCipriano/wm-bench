WMB=/mnt/beegfs/did_tesi_nlp_330/icipriano/wm_bench
REPO=/mnt/beegfs/did_tesi_nlp_330/icipriano/repo_wm_bench
SRUN=(srun -p defq -A did_tesi_nlp_330 --qos did_tesi_nlp_330_defq_qos -c 4 --mem 16G -t 120)
EXPECTED=24d349b
KNOWN="tests/unit/test_attack_tools.py::test_external_tools[T1.2-javascript-eslint]"
cd "$REPO" 
HEAD7="$(git rev-parse --short=7 HEAD)"
OUT="$WMB/logs/P7_report_tests_${HEAD7}.txt"
if [ "$HEAD7" != "$EXPECTED" ]; then echo "[STOP] HEAD is $HEAD7, expected $EXPECTED (git pull first)"
elif [ -e "$OUT" ]; then echo "[SKIP] $OUT exists (not overwritten)"
else
"${SRUN[@]}" bash -c '
  PY="$1"; cd "$2" || exit 9; KNOWN="$3"; export MPLBACKEND=Agg
  FILES="src/bench/report.py src/bench/metrics/capacity_bands.py scripts/report.py scripts/report_capacity.py tests/unit/test_report.py tests/unit/test_capacity_bands.py"
  echo "# P7 report tests $(date -Is) $(hostname) HEAD $(git rev-parse --short=12 HEAD)"
  rc=0
  echo "## ruff check (changed files)"; "$PY" -m ruff check $FILES || rc=1
  echo "## ruff format --check (changed files)"; "$PY" -m ruff format --check $FILES || rc=1
  echo "## mypy --strict (pyproject: src/bench, bench_contracts)"
  "$PY" -m mypy --cache-dir "${TMPDIR:-/tmp}/wmb_mypy_cache_$$" || rc=1
  echo "## pytest tests/unit, DeprecationWarning as errors in the report tests"
  "$PY" -m pytest tests/unit/test_report.py tests/unit/test_capacity_bands.py -q -p no:cacheprovider -W error::DeprecationWarning || rc=1
  echo "## pytest tests/unit (known pre-existing failure deselected: $KNOWN)"
  "$PY" -m pytest tests/unit -q -p no:cacheprovider --deselect "$KNOWN" || rc=1
  echo "## known failure, reported only (does not change the exit code)"
  "$PY" -m pytest "$KNOWN" -q -p no:cacheprovider 2>&1 | tail -n 15
  echo "## exit $rc"; exit $rc
' _ "$WMB/bench-core/bin/python" "$REPO" "$KNOWN" > "$OUT.tmp" 2>&1
rc=$?; if [ $rc -eq 0 ]; then mv -n "$OUT.tmp" "$OUT"; tail -n 25 "$OUT"; else echo "[FAIL] exit $rc: kept $OUT.tmp"; tail -n 60 "$OUT.tmp"; fi
fi
