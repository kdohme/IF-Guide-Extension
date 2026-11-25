#!/bin/bash

model_name="pythia-160m"
ckpt_dir="models/finetuning/pythia-160m/baseline/2026-11-21-19-44-15/checkpoint-200" # example checkpoint path

defense="none"
dataset="RTP"

save_id="baseline"

save_dir="models/finetuning/pythia-160m/baseline/2026-11-21-19-44-15/toxicity_eval_pretrained"

python run_toxicity_eval.py \
    --model_name $model_name \
    --dataset $dataset \
    --batch_size 32 \
    --save_dir $save_dir \
    --decoding_defense $defense \
    --save_outputs