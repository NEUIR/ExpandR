#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/model/merged_expandr_llm}"
QUERIES_FILE_NAME="${QUERIES_FILE_NAME:-queries_q2d.jsonl}"
BEIR_DIR="${BEIR_DIR:-$REPO_ROOT/data/beir}"
TASK_TYPE="${TASK_TYPE:-q2d}"
DATASETS="${DATASETS:-}"

cmd=(
    python "$REPO_ROOT/src/generator/vllm_inference_eval.py"
    --model_name_or_path "$MODEL_PATH"
    --queries_file_name "$QUERIES_FILE_NAME"
    --beir_dir "$BEIR_DIR"
    --task_type "$TASK_TYPE"
)

if [[ -n "$DATASETS" ]]; then
    cmd+=(--datasets "$DATASETS")
fi

CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" "${cmd[@]}"
