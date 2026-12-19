#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

GPU_VIS="${GPU_VIS:-${CUDA_VISIBLE_DEVICES:-0}}"
MASTER_PORT="${MASTER_PORT:-2351}"
FORMATTED_TIME="$(date +"%Y%m%d%H%M%S")"

MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/model/base_model/Meta-Llama-3-8B-Instruct}"
TRAIN_DATA_PATH="${TRAIN_DATA_PATH:-$REPO_ROOT/data/process_data/dpo-data/gen-data/train_data.jsonl}"
EVAL_DATA_PATH="${EVAL_DATA_PATH:-$REPO_ROOT/data/process_data/dpo-data/gen-data/dev_data.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/model/dpo_ckpts/$FORMATTED_TIME}"
DS_CONFIG="${DS_CONFIG:-$REPO_ROOT/src/train/configs/ds_config_zero2.json}"

echo "Starting DPO training run: $FORMATTED_TIME"
mkdir -p "$OUTPUT_DIR"

deepspeed --include "localhost:$GPU_VIS" --master_port "$MASTER_PORT" \
    "$REPO_ROOT/src/train/dpo/train.py" \
    --model_name_or_path "$MODEL_PATH" \
    --train_data_path "$TRAIN_DATA_PATH" \
    --eval_data_path "$EVAL_DATA_PATH" \
    --max_length 612 \
    --max_prompt_length 100 \
    --output_dir "$OUTPUT_DIR" \
    --save_steps 300 \
    --eval_steps 300 \
    --per_device_train_batch_size 2 \
    --max_grad_norm 10.0 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 2e-5 \
    --evaluation_strategy steps \
    --logging_strategy steps \
    --logging_steps 5 \
    --logging_dir "$OUTPUT_DIR/logdir" \
    --bf16 True \
    --use_lora True \
    --num_train_epochs 2 \
    --deepspeed "$DS_CONFIG"
