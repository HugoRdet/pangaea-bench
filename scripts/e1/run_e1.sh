#!/bin/bash
# E1 from-scratch benchmark: one run = one dataset x one encoder x one seed.
#   scripts/e1/run_e1.sh DATASET ENCODER SEED [extra hydra overrides...]
# DATASET in {spacenet7, sen1floods11, ai4smallfarms, pastis, mados, hlsburnscars,
#   msa-crop-type, mcashew-plantation}; ENCODER = an
# encoder config (e1_vit_b, e1_swin_b, e1_resnet_b, e1_unet_b, e1_ptv3_b,
# e1_litept_l, e1_litept_l_s4, or the small tier; e1_litept_b / _s4_b are the
# superseded custom LitePT Base). Needs DATA_ROOT and WORK_DIR.
#
# Fixed for every model (fairness): generic UNet decoder, every band of every
# modality, bf16 AMP for training and inference, validation every epoch,
# PANGAEA's default optimizer / schedule / epochs (recipe still to be tuned).
set -euo pipefail
DATASET=$1; ENCODER=$2; SEED=$3; shift 3
: "${DATA_ROOT:?set DATA_ROOT}" "${WORK_DIR:?set WORK_DIR}"
NPROC=${NPROC:-1}  # NUM_WORKERS (default 8): data workers per run

COMMON=(
  --config-name=train task=segmentation
  dataset=$DATASET encoder=$ENCODER finetune=True seed=$SEED
  preprocessing=seg_default
  task.trainer.precision=bfp16 task.evaluator.precision=bfp16
  task.trainer.eval_interval=1
  dataset.auto_download=False
  work_dir=$WORK_DIR num_workers=${NUM_WORKERS:-8} test_num_workers=${NUM_WORKERS:-8}
)
case $DATASET in
  spacenet7)      # 256 px tiles = crop size: whole-tile inference in batches
    DS=(dataset.root_path=$DATA_ROOT/spacenet7 decoder=seg_unet_generic criterion=dice
        test_batch_size=16 task.evaluator.inference_mode=whole) ;;
  ai4smallfarms)  # 496 px tiles: train on 256 crops, sliding-window inference
    DS=(dataset.root_path=$DATA_ROOT/ai4smallfarms decoder=seg_unet_generic criterion=dice
        encoder.input_size=256 data_replicate=2) ;;
  sen1floods11)   # 512 px tiles: train on 256 crops, sliding-window inference
    DS=(dataset.root_path=$DATA_ROOT/sen1floods11_v1.1 decoder=seg_unet_generic
        criterion=cross_entropy encoder.input_size=256) ;;
  pastis)         # 6 dates at native 128 px; encoder per date, one L-TAE per level
    DS=(dataset.root_path=$DATA_ROOT/PASTIS-HD decoder=seg_unet_generic_mt_ltae
        criterion=cross_entropy encoder.input_size=128
        test_batch_size=16 task.evaluator.inference_mode=whole) ;;
  mados)          # 240 px S2 tiles, 15 classes: train on 224 crops (Swin needs even
                  # stage sizes), sliding-window inference; CE, as Dice collapses on rare classes
    DS=(dataset.root_path=$DATA_ROOT/mados decoder=seg_unet_generic
        criterion=cross_entropy encoder.input_size=224) ;;
  hlsburnscars)   # 512 px HLS tiles: train on 256 crops, sliding-window inference
    DS=(dataset.root_path=$DATA_ROOT/hlsburnscars decoder=seg_unet_generic
        criterion=cross_entropy encoder.input_size=256) ;;
  msa-crop-type)  # GEO-Bench m-SA-crop-type: 256 px S2 tiles, whole-tile inference
    DS=(dataset.root_path=$DATA_ROOT/geobench/segmentation_v1.0/m-SA-crop-type
        decoder=seg_unet_generic criterion=cross_entropy
        test_batch_size=16 task.evaluator.inference_mode=whole) ;;
  mcashew-plantation)  # GEO-Bench m-cashew-plant: 256 px S2 tiles, whole-tile inference
    DS=(dataset.root_path=$DATA_ROOT/geobench/segmentation_v1.0/m-cashew-plant
        decoder=seg_unet_generic criterion=cross_entropy
        test_batch_size=16 task.evaluator.inference_mode=whole) ;;
  *) echo "unknown dataset $DATASET" >&2; exit 1 ;;
esac

exec torchrun --nnodes=1 --nproc_per_node=$NPROC pangaea/run.py "${COMMON[@]}" "${DS[@]}" "$@"
