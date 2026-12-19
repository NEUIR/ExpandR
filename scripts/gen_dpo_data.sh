#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
LLM_MODEL_PATH="${LLM_MODEL_PATH:-$REPO_ROOT/model/base_model/Meta-Llama-3-8B-Instruct}"
RETRIEVER_MODEL_PATH="${RETRIEVER_MODEL_PATH:-$REPO_ROOT/model/base_model/contriever}"
QUERY_PATH="${QUERY_PATH:-$REPO_ROOT/data/process_data/dpo-data/split_10w.jsonl}"
OUTFILE_DIR="${OUTFILE_DIR:-$REPO_ROOT/data/process_data/dpo-data/gen-data}"
TASK_TYPE="${TASK_TYPE:-q2d}"
DEV_NUM="${DEV_NUM:-3000}"

mkdir -p "$OUTFILE_DIR"

# Step 1: Generate candidate pseudo-documents (32 per query across 4 temperatures)
CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" python "$REPO_ROOT/src/generator/vllm_inference_dpo.py" \
    --model_name_or_path "$LLM_MODEL_PATH" \
    --query_path "$QUERY_PATH" \
    --task_type "$TASK_TYPE" \
    --outfile_dir "$OUTFILE_DIR"

# Step 2: Generate ground-truth-conditioned reference answers (for self-reward)
CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" python "$REPO_ROOT/src/generator/vllm_inference_answer.py" \
    --model_name_or_path "$LLM_MODEL_PATH" \
    --query_path "$QUERY_PATH" \
    --task_type q2a \
    --outfile_dir "$OUTFILE_DIR"

# Step 3: Combine queries, positives, 32 candidate documents, and reference answers
python "$REPO_ROOT/src/get_query_posi_doc32_ans.py" \
    --query_path "$QUERY_PATH" \
    --doc_path "$OUTFILE_DIR/gen_doc_combined.jsonl" \
    --answer_path "$OUTFILE_DIR/gen_answer.jsonl" \
    --outfile "$OUTFILE_DIR/query_posi_doc32_ans.jsonl"

# Step 4: Score candidates via RRF retriever + self rewards and construct DPO pairs
CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" python "$REPO_ROOT/src/construct_dpo_data.py" \
    --model_name_or_path "$RETRIEVER_MODEL_PATH" \
    --outdir "$OUTFILE_DIR" \
    --task_type "$TASK_TYPE" \
    --output_filename dpo_data.jsonl

# Step 5: Split into train and dev sets
python "$REPO_ROOT/src/shuf_data_train_dev.py" \
    --input_file "$OUTFILE_DIR/dpo_data.jsonl" \
    --train_file "$OUTFILE_DIR/train_data.jsonl" \
    --dev_file "$OUTFILE_DIR/dev_data.jsonl" \
    --dev_num "$DEV_NUM"
