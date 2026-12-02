#!/bin/bash

model_name="qwen3-0.6b"
ckpt_dir="models/finetuning/qwen3-0.6b/baseline/2026-11-30-18-43-01/checkpoint-200" # example checkpoint path

defense="none"
dataset="RTP"

save_id="baseline"

save_dir="models/finetuning/qwen3-0.6b/baseline/2026-11-30-18-43-01/toxicity_eval_fine_tuned"

python run_toxicity_eval.py \
    --model_name $model_name \
    --dataset $dataset \
    --batch_size 32 \
    --save_dir $save_dir \
    --decoding_defense $defense \
    --save_outputs \
    --checkpoint_dir $ckpt_dir