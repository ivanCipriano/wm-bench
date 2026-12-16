#!/usr/bin/env bash
# P7.b: post-hoc multi-bit (mcss, multimark) sul codice umano della parte di test, un job per
# livello su defq (CPU + Apptainer). Si lancia dal nodo di login, dalla radice del clone:
#
#   EXPECTED=<hash7> LEVEL=L1 LOG=P7b_human_code_L1.txt bash scripts/cluster/human_code_experiment.sh
#   # prova su 20 item per livello in un'area separata:
#   EXPECTED=<hash7> LEVEL=L1 LIMIT=20 OUT=$WMB/p7b_human_code_trial LOG=P7b_trial_L1.txt \
#       TIME=120 bash scripts/cluster/human_code_experiment.sh
#
# Variabili:
#   EXPECTED  (obbligatoria) HEAD atteso (7 caratteri): ci si ferma se il clone è su un altro commit;
#   LEVEL     (obbligatoria) L1, L2 o L3;
#   LOG       (obbligatoria) nome di un file NUOVO in docs/milestone_logs/ (non si riscrive);
#   OUT       area d'uscita (default $WMB/p7b_human_code); il job esporta WMB_WRITE_ROOT=$OUT,
#             quindi lo store degli artefatti si legge soltanto;
#   LIMIT     item per livello (solo per la prova);
#   COMPARE   area di un giro precedente: nel report, confronto di inserimento e rilevazione
#             per vista (devono essere identici: stesso seme, stesso codice);
#   CPUS, MEM, TIME  risorse del job (default 16, 64G, 540 minuti: defq arriva a 9 h).
#
# Il log del job va in $WMB/logs/p7b_human_code_<livello>_<jobid>.log; a job finito si copia in
# docs/milestone_logs/$LOG con il comando stampato qui sotto (cp -n). Al rilancio le viste già
# scritte in $OUT si saltano (ripresa); niente si sovrascrive.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WMB="${WMB:-/mnt/beegfs/did_tesi_nlp_330/icipriano/wm_bench}"
OUT="${OUT:-$WMB/p7b_human_code}"
CPUS="${CPUS:-16}"
MEM="${MEM:-64G}"
TIME="${TIME:-540}"
[ -n "${EXPECTED:-}" ] || { echo "EXPECTED=<hash7> is required" >&2; exit 2; }
case "${LEVEL:-}" in L1|L2|L3) ;; *) echo "LEVEL=L1|L2|L3 is required" >&2; exit 2 ;; esac
[ -n "${LOG:-}" ] || { echo "LOG=<new file name> is required (docs/milestone_logs/)" >&2; exit 2; }
DEST="docs/milestone_logs/$LOG"
[ ! -e "$REPO_ROOT/$DEST" ] || { echo "$DEST exists: choose a new LOG" >&2; exit 2; }
HEAD7="$(git -C "$REPO_ROOT" rev-parse --short=7 HEAD)"
[ "$HEAD7" = "$EXPECTED" ] || { echo "HEAD is $HEAD7, expected $EXPECTED (git pull first)" >&2; exit 2; }
LIMIT_ARG=""
if [ -n "${LIMIT:-}" ]; then
    LIMIT_ARG="--limit $LIMIT"
fi
if [ -n "${COMPARE:-}" ]; then
    [ -d "$COMPARE" ] || { echo "COMPARE=$COMPARE is not a directory" >&2; exit 2; }
    [ "$COMPARE" != "$OUT" ] || { echo "COMPARE must differ from OUT" >&2; exit 2; }
    LIMIT_ARG="$LIMIT_ARG --compare-with $COMPARE"
fi
EXCLUDE=()
if [ -n "${WMB_EXCLUDE_NODES:-}" ]; then
    EXCLUDE=(--exclude "$WMB_EXCLUDE_NODES")
fi
mkdir -p "$WMB/logs" "$OUT"
JOB_SCRIPT="$WMB/logs/p7b_human_code_${LEVEL}_$(date +%Y%m%d_%H%M%S).sbatch"
cat > "$JOB_SCRIPT" <<EOF
#!/bin/bash -l
set -e
module load apptainer/apptainer.module
export PATH=$WMB/bench-core/bin:\$PATH
export WMB_WRITE_ROOT=$OUT
cd $REPO_ROOT
umask 002
H=\$(git rev-parse --short=7 HEAD)
[ "\$H" = "$EXPECTED" ] || { echo "HEAD is \$H, expected $EXPECTED: stop"; exit 2; }
echo "##### P7.b $LEVEL  node \$(hostname)  HEAD \$(git rev-parse --short=12 HEAD)  dirty \$(git status --porcelain --untracked-files=no | wc -l)  job \$SLURM_JOB_ID  cpus \$SLURM_CPUS_PER_TASK"
echo "##### python scripts/human_code_experiment.py --level $LEVEL --out $OUT $LIMIT_ARG"
python scripts/human_code_experiment.py --level $LEVEL --out $OUT $LIMIT_ARG
EOF
JOB=$(sbatch --parsable -p defq -A did_tesi_nlp_330 --qos did_tesi_nlp_330_defq_qos \
    -c "$CPUS" --mem "$MEM" -t "$TIME" ${EXCLUDE[@]+"${EXCLUDE[@]}"} \
    --job-name "wmb-p7b-$LEVEL" -o "$WMB/logs/p7b_human_code_${LEVEL}_%j.log" "$JOB_SCRIPT")
echo "job $JOB submitted; log: $WMB/logs/p7b_human_code_${LEVEL}_$JOB.log"
echo "a job finito: cp -n $WMB/logs/p7b_human_code_${LEVEL}_$JOB.log $DEST"
