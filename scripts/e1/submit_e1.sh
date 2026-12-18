#!/bin/bash
# Submit the E1 grid (datasets x encoders x seeds) as one OAR array job on
# sophia, one half-node (1 L40) per run. Writes the parameter file next to the
# logs and prints the array id.
#   DATASETS="spacenet7 pastis" ENCODERS="e1_vit_b e1_ptv3_b" SEEDS="0 1 2" \
#     scripts/e1/submit_e1.sh [extra hydra overrides...]
# Needs DATA_ROOT, WORK_DIR, VENV; optional WALLTIME (default 8:00:00),
# OAR_PROP (default "host like 'esterel41%'"), OAR_QUEUE (default production).
set -euo pipefail
: "${DATA_ROOT:?}" "${WORK_DIR:?}" "${VENV:?}"
DATASETS=${DATASETS:-"spacenet7 sen1floods11 ai4smallfarms pastis"}
ENCODERS=${ENCODERS:-"e1_vit_b e1_swin_b e1_resnet_b e1_unet_b e1_ptv3_b e1_ptv3_s4_b e1_litept_l e1_litept_l_s4"}
SEEDS=${SEEDS:-"0 1 2"}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$WORK_DIR/oar"
PARAMS=$WORK_DIR/oar/params_$(date +%Y%m%d_%H%M%S).txt
for d in $DATASETS; do for e in $ENCODERS; do for s in $SEEDS; do
  echo "$d $e $s"; done; done; done > "$PARAMS"
EXTRA="$*"
JOB="bash -c 'cd $REPO && source $VENV/bin/activate && OMP_NUM_THREADS=8 DATA_ROOT=$DATA_ROOT WORK_DIR=$WORK_DIR scripts/e1/run_e1.sh \$0 \$1 \$2 $EXTRA'"
echo "$(wc -l < "$PARAMS") runs -> $PARAMS"
oarsub -q "${OAR_QUEUE:-production}" -p "${OAR_PROP:-host like 'esterel41%'}" \
  -l gpu=1,walltime="${WALLTIME:-8:00:00}" -n e1 \
  -O "$WORK_DIR/oar/e1_%jobid%.out" -E "$WORK_DIR/oar/e1_%jobid%.err" \
  --array-param-file "$PARAMS" "$JOB"
