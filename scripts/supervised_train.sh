#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO_ROOT/src/train:${PYTHONPATH:-}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
MASTER_PORT="${MASTER_PORT:-29501}"
FORMATTED_TIME="$(date +"%Y%m%d%H%M%S")"

MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/model/base_model/AnchorDR}"
TRAIN_DATA="${TRAIN_DATA:-$REPO_ROOT/data/process_data/supervised-data/gen-data/train_data.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/model/supervised_ckpts/$FORMATTED_TIME}"

# AnchorDR requires --use_t5_decoder and --use_converted (FairseqT5Tokenizer)
opts=(--use_t5_decoder --use_converted)

echo "Starting supervised retriever training run: $FORMATTED_TIME"
mkdir -p "$OUTPUT_DIR"

CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" torchrun \
    --nproc_per_node "$NPROC_PER_NODE" \
    --master_port "$MASTER_PORT" \
    "$REPO_ROOT/src/train/supervised/run.py" \
    "${opts[@]}" \
    --output_dir "$OUTPUT_DIR" \
    --model_name_or_path "$MODEL_PATH" \
    --train_data "$TRAIN_DATA" \
    --learning_rate 1e-5 \
    --train_group_size 2 \
    --num_train_epochs 3 \
    --sentence_pooling_method mean \
    --per_device_train_batch_size 64 \
    --gradient_accumulation_steps 8 \
    --per_device_eval_batch_size 64 \
    --normlized True \
    --temperature 0.02 \
    --use_inbatch_neg True \
    --query_max_len 512 \
    --passage_max_len 512 \
    --logging_steps 3 \
    --save_steps 200 \
    --eval_steps 200 \
    --report_to tensorboard \
    --logging_dir "$OUTPUT_DIR/logdir"
