#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
LLM_MODEL_PATH="${LLM_MODEL_PATH:-$REPO_ROOT/model/base_model/Meta-Llama-3-8B-Instruct}"
QUERY_PATH="${QUERY_PATH:-$REPO_ROOT/data/process_data/supervised-data/split_70w.jsonl}"
OUTFILE_DIR="${OUTFILE_DIR:-$REPO_ROOT/data/process_data/supervised-data/gen-data}"
TASK_TYPE="${TASK_TYPE:-q2d}"
DEV_NUM="${DEV_NUM:-70874}"

mkdir -p "$OUTFILE_DIR"

# Step 1: Generate query expansions and build supervised contrastive dataset
CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" python "$REPO_ROOT/src/generator/vllm_inference_supervised.py" \
    --model_name_or_path "$LLM_MODEL_PATH" \
    --query_path "$QUERY_PATH" \
    --task_type "$TASK_TYPE" \
    --outfile_dir "$OUTFILE_DIR"

# Step 2: Split into train and dev sets
python "$REPO_ROOT/src/shuf_data_train_dev.py" \
    --input_file "$OUTFILE_DIR/supervised_data.jsonl" \
    --train_file "$OUTFILE_DIR/train_data.jsonl" \
    --dev_file "$OUTFILE_DIR/dev_data.jsonl" \
    --dev_num "$DEV_NUM"
