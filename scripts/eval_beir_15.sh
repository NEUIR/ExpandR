#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
BEIR_DIR="${BEIR_DIR:-$REPO_ROOT/data/beir}"
EMBEDDINGS_FILE_DIR="${EMBEDDINGS_FILE_DIR:-$REPO_ROOT/data/corpus_embeddings}"
MODEL_PATH="${MODEL_PATH:-chengpingan/ExpandR_Retriever}"
OUTPUT_DIR_BASE="${OUTPUT_DIR_BASE:-$REPO_ROOT/outputs/beir_eval}"
QUERY_FILE_NAME="${QUERY_FILE_NAME:-queries_q2d.jsonl}"
CAQD_PATH_DIR="${CAQD_PATH_DIR:-$BEIR_DIR/cqadupstack}"

# Override DATASETS to evaluate a subset, e.g. DATASETS="quora scifact"
DATASETS="${DATASETS:-msmarco trec-covid nfcorpus nq hotpotqa fiqa arguana webis-touche2020 cqadupstack quora dbpedia-entity scidocs fever climate-fever scifact}"

mkdir -p "$EMBEDDINGS_FILE_DIR" "$OUTPUT_DIR_BASE"

default_batch_size() {
    case "$1" in
        msmarco|fever|climate-fever) echo 256 ;;
        nq|hotpotqa|quora) echo 512 ;;
        *) echo 1024 ;;
    esac
}

for dataset in $DATASETS; do
    batch_size="${PER_GPU_BATCH_SIZE:-$(default_batch_size "$dataset")}"
    extra_args=()
    if [[ "$dataset" == "cqadupstack" ]]; then
        extra_args=(--caqd_path "$CAQD_PATH_DIR")
    fi

    echo "=== Evaluating $dataset (query_file=$QUERY_FILE_NAME, batch_size=$batch_size) ==="
    CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" python "$REPO_ROOT/src/evaluate/eval_beir.py" \
        --beir_dir "$BEIR_DIR" \
        --model_name_or_path "$MODEL_PATH" \
        --embeddings_file "$EMBEDDINGS_FILE_DIR/${dataset}_embeddings.npy" \
        --dataset "$dataset" \
        --output_dir "$OUTPUT_DIR_BASE/$dataset" \
        --per_gpu_batch_size "$batch_size" \
        --query_file_name "$QUERY_FILE_NAME" \
        ${extra_args[@]+"${extra_args[@]}"}
done
