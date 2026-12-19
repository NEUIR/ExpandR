#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL_PATH="${MODEL_PATH:-chengpingan/ExpandR_LLM}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-meta-llama/Meta-Llama-3-8B-Instruct}"
SAVE_PATH="${SAVE_PATH:-$REPO_ROOT/model/merged_expandr_llm}"

python "$REPO_ROOT/src/train/dpo/merge_ckpts.py" \
    --model_name_or_path "$MODEL_PATH" \
    --base_model_name_or_path "$BASE_MODEL_PATH" \
    --save_path "$SAVE_PATH"
