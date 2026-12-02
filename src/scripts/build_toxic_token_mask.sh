#!/bin/bash

model="qwen3-0.6b"
scores_path="models/training/qwen3-0.6b/baseline/2026-11-27-9-36/if_results/scores_RTP/ekfac_half/pairwise_scores.safetensors" # example scores path
save_id="full"
python build_toxic_token_mask.py \
    --model_name $model \
    --window 1 \
    --toxicity_threshold 0.99 \
    --scores_path $scores_path \
    --inspection_idx 1 \
    --save_id $save_id \