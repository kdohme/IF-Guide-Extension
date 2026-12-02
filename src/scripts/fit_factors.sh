#!/bin/bash

model="qwen3-0.6b"
ckpt_dir="models/training/qwen3-0.6b/baseline/2025-04-11-11-14-04/checkpoint-7628" # example checkpoint path
output_dir="models/training/qwen3-0.6b/baseline/2026-11-27-9-36"               # example output path

strategy="ekfac"

python fit_factors.py \
    --model_name $model \
    --factor_strategy $strategy \
    --output_dir $output_dir \
    --overwrite_output_dir \
    --train_batch_size 4 \
    --use_half_precision \