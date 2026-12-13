#!/usr/bin/env bash
# 2-epoch end-to-end test of the JTT pipeline on Waterbirds (~15-30 min on an A4500).
# Checks that every stage runs and the files connect. Accuracy numbers here are NOT results.
set -euo pipefail
cd /workspace/jtt
export WANDB_MODE=disabled   # the generated jobs pass --wandb; this turns it into a no-op

EXP=smoke
ERM=ERM_upweight_0_epochs_300_lr_1e-05_weight_decay_1.0
rm -rf results/CUB/$EXP

echo "=== Stage 1: ERM (2 epochs) ==="
python generate_downstream.py --exp_name $EXP --dataset CUB --n_epochs 2 \
  --lr 1e-5 --weight_decay 1.0 --method ERM
sed -i "s/--n_epochs 300/--n_epochs 2/" results/CUB/$EXP/$ERM/job.sh
bash -e results/CUB/$EXP/$ERM/job.sh
python check_results.py results/CUB/$EXP/$ERM/model_outputs

echo "=== Build error set from ERM epoch 1 and generate JTT jobs ==="
python process_training.py --exp_name $EXP --dataset CUB --folder_name $ERM \
  --lr 1e-05 --weight_decay 1.0 --final_epoch 1 --deploy

echo "=== Stage 2: JTT (upweight 20, shortened to 2 epochs) ==="
JTT_DIR=results/CUB/$EXP/train_downstream_$ERM/final_epoch1/JTT_upweight_20_epochs_300_lr_1e-05_weight_decay_1.0
sed -i 's/--n_epochs 300/--n_epochs 2/' $JTT_DIR/job.sh
bash -e $JTT_DIR/job.sh
grep -E "^len|Up-weight factor" $JTT_DIR/model_outputs/log.txt || true
python check_results.py $JTT_DIR/model_outputs

echo
echo "SMOKE TEST PASSED: both stages ran end to end."
