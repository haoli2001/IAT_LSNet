#!/bin/bash

# Training script for IAT_LSNet on LOL-v1 dataset
# Activate conda environment first:
# conda activate /home/hao/miniconda3/envs/cwnet/envs/IAT

cd /mnt/d/GraduateDesign/IAT_LSNet

# Default paths
TRAIN_PATH="/mnt/d/GraduateDesign/lol_dataset/our485/low/"
VAL_PATH="/mnt/d/GraduateDesign/lol_dataset/eval15/low/"

# Train IAT_LSNet with LSConv (Recommended)
echo "Training IAT_LSNet (ls type)..."
python train_lol_v1.py \
    --model iat_lsnet \
    --local_type ls \
    --train_path $TRAIN_PATH \
    --val_path $VAL_PATH \
    --epochs 300 \
    --batch_size 8 \
    --lr 2e-4 \
    --num_workers 4 \
    --save_freq 50 \
    --gpu 0

# Alternative: Train with hybrid blocks (Original + LSConv)
# echo "Training IAT_LSNet (hybrid type)..."
# python train_lol_v1.py \
#     --model iat_lsnet \
#     --local_type hybrid \
#     --train_path $TRAIN_PATH \
#     --val_path $VAL_PATH \
#     --epochs 300 \
#     --batch_size 8 \
#     --lr 2e-4 \
#     --num_workers 4 \
#     --gpu 0

# Alternative: Train original IAT for comparison
# echo "Training original IAT..."
# python train_lol_v1.py \
#     --model iat \
#     --train_path $TRAIN_PATH \
#     --val_path $VAL_PATH \
#     --epochs 300 \
#     --batch_size 8 \
#     --lr 2e-4 \
#     --num_workers 4 \
#     --gpu 0
