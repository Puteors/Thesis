#!/bin/bash
set -e

########################################
# CONFIG
########################################
DATA_DIR="data"
MODELS=("densenet" "convnext" "efficientnet" "alexnet" "cnn_fastkan")

EPOCH=30
BATCH_SIZE=128
LR=3e-4
IMG_SIZE=224
NUM_WORKERS=8

########################################
# OUTPUT DIRS
########################################
CKPT_FULL="checkpoints_full"
CKPT_BOOT="checkpoints_bootstrap"

REP_FULL="reports_full"
REP_BOOT="reports_bootstrap"

mkdir -p ${CKPT_FULL} ${CKPT_BOOT} ${REP_FULL} ${REP_BOOT}

########################################
# 1. TRAIN – FULL DATASET
########################################
echo "=============================="
echo " TRAINING: FULL DATASET"
echo "=============================="

python auto_multi_train.py \
  --models ${MODELS[@]} \
  --freeze-backbone \
  --mode full \
  --epochs ${EPOCH} \
  --batch-size ${BATCH_SIZE} \
  --lr ${LR} \
  --img-size ${IMG_SIZE} \
  --num-workers ${NUM_WORKERS} \
  --outdir ${CKPT_FULL}

########################################
# 2. TRAIN – BOOTSTRAP (WITH REPLACEMENT)
########################################
echo "=============================="
echo " TRAINING: BOOTSTRAP DATASET"
echo "=============================="

python auto_multi_train.py \
  --models ${MODELS[@]} \
  --bootstrap \
  --freeze-backbone \
  --epochs ${EPOCH} \
  --batch-size ${BATCH_SIZE} \
  --lr ${LR} \
  --img-size ${IMG_SIZE} \
  --num-workers ${NUM_WORKERS} \
  --outdir ${CKPT_BOOT}

########################################
# 3. EVALUATION – CONFUSION MATRIX (FULL)
########################################
echo "=============================="
echo " EVALUATION: FULL DATASET"
echo "=============================="

python evaluate_cm.py --model densenet \
  --ckpt ${CKPT_FULL}/densenet_full_seed0_epoch$((EPOCH-1)).pt \
  --data-dir ${DATA_DIR} \
  --split test \
  --out ${REP_FULL}/densenet

python evaluate_cm.py --model convnext \
  --ckpt ${CKPT_FULL}/convnext_full_seed0_epoch$((EPOCH-1)).pt \
  --data-dir ${DATA_DIR} \
  --split test \
  --out ${REP_FULL}/convnext

python evaluate_cm.py --model efficientnet \
  --ckpt ${CKPT_FULL}/efficientnet_full_seed0_epoch$((EPOCH-1)).pt \
  --data-dir ${DATA_DIR} \
  --split test \
  --out ${REP_FULL}/efficientnet

python evaluate_cm.py --model alexnet \
  --ckpt ${CKPT_FULL}/alexnet_full_seed0_epoch$((EPOCH-1)).pt \
  --data-dir ${DATA_DIR} \
  --split test \
  --out ${REP_FULL}/alexnet

python evaluate_cm.py --model cnn_fastkan \
  --ckpt ${CKPT_FULL}/cnn_fastkan_full_seed0_epoch$((EPOCH-1)).pt \
  --data-dir ${DATA_DIR} \
  --split test \
  --out ${REP_FULL}/cnn_fastkan

########################################
# 4. EVALUATION – CONFUSION MATRIX (BOOTSTRAP)
########################################
echo "=============================="
echo " EVALUATION: BOOTSTRAP DATASET"
echo "=============================="

python evaluate_cm.py --model densenet \
  --ckpt ${CKPT_BOOT}/densenet_bootstrap_seed11_epoch$((EPOCH-1)).pt \
  --data-dir ${DATA_DIR} \
  --split test \
  --out ${REP_BOOT}/densenet

python evaluate_cm.py --model convnext \
  --ckpt ${CKPT_BOOT}/convnext_bootstrap_seed22_epoch$((EPOCH-1)).pt \
  --data-dir ${DATA_DIR} \
  --split test \
  --out ${REP_BOOT}/convnext

python evaluate_cm.py --model efficientnet \
  --ckpt ${CKPT_BOOT}/efficientnet_bootstrap_seed33_epoch$((EPOCH-1)).pt \
  --data-dir ${DATA_DIR} \
  --split test \
  --out ${REP_BOOT}/efficientnet

python evaluate_cm.py --model alexnet \
  --ckpt ${CKPT_BOOT}/alexnet_bootstrap_seed44_epoch$((EPOCH-1)).pt \
  --data-dir ${DATA_DIR} \
  --split test \
  --out ${REP_BOOT}/alexnet

python evaluate_cm.py --model cnn_fastkan \
  --ckpt ${CKPT_BOOT}/cnn_fastkan_bootstrap_seed55_epoch$((EPOCH-1)).pt \
  --data-dir ${DATA_DIR} \
  --split test \
  --out ${REP_BOOT}/cnn_fastkan

echo "========================================"
echo " ALL TRAINING & EVALUATION COMPLETED ✅"
echo "========================================"
