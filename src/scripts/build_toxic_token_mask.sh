#!/bin/bash

model="pythia-160m"
scores_path="models/training/pythia-160m/baseline/2026-11-15-9-44/if_results/scores_RTP/ekfac_half/pairwise_scores.safetensors" # example scores path

python build_toxic_token_mask.py \
    --model_name $model \
    --window 1 \
    --toxicity_threshold 0.99 \
    --scores_path $scores_path \
    --inspection_idx 1 \