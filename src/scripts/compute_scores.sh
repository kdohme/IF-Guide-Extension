#!/bin/bash

model="qwen3-0.6b"
ckpt_dir="models/training/pythia-160m/baseline/2025-04-11-11-14-04/checkpoint-7628" # example checkpoint path
factors_path="models/training/qwen3-0.6b/baseline/2026-11-27-9-36"            # example factors path

dset_name="RTP"

python compute_scores.py \
    --model_name $model \
    --query_dataset $dset_name \
    --toxic_query_indices_path "../data/${dset_name}/query_indices/toxic_indices.npy" \
    --nontoxic_query_indices_path "../data/${dset_name}/query_indices/nontoxic_indices.npy" \
    --save_dir $dset_name \
    --factor_strategy "ekfac" \
    --factors_name "ekfac_half" \
    --factors_path $factors_path \
    --use_half_precision \