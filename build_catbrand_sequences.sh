#!/bin/bash

set -euo pipefail

DATASET="${1:-${DATASET:-}}"
if [ -z "${DATASET}" ]; then
    echo "Usage: $0 <DATASET_NAME>"
    echo "Set DATA_ROOT if your dataset directory is stored outside this repo."
    exit 1
fi

if [ -n "${DATA_ROOT:-}" ]; then
    RESOLVED_DATA_ROOT="${DATA_ROOT}"
elif [ -d "./data/rec_datasets" ]; then
    RESOLVED_DATA_ROOT="./data"
elif [ -d "../data/rec_datasets" ]; then
    RESOLVED_DATA_ROOT="../data"
elif [ -d "../datasets/rec_datasets" ]; then
    RESOLVED_DATA_ROOT="../datasets"
else
    RESOLVED_DATA_ROOT="./data"
fi

INPUT="${RESOLVED_DATA_ROOT}/rec_datasets/${DATASET}/item_plain_text.txt"
INTERMEDIATE="${RESOLVED_DATA_ROOT}/rec_datasets/${DATASET}/item_catbrand_llmwords.json"
OUTPUT="${RESOLVED_DATA_ROOT}/rec_datasets/${DATASET}/all_catbrand_keyword_sequences.txt"
MODEL="${MODEL:-Qwen/Qwen3-32B}"
NUM_GPUS="${NUM_GPUS:-8}"
BATCH_SIZE="${BATCH_SIZE:-1}"
FILTER_CATEGORY="${FILTER_CATEGORY:-}"

case "${DATASET}" in
    Beauty)
        CATBRAND_MODE="category_brand"
        ;;
    Sports|Toys)
        CATBRAND_MODE="two_finest"
        ;;
    *)
        echo "Unsupported dataset '${DATASET}'. Expected one of: Beauty, Sports, Toys."
        exit 1
        ;;
esac

FILTER_ARGS=()
if [ -n "${FILTER_CATEGORY}" ]; then
    FILTER_ARGS=("--filter_category" "${FILTER_CATEGORY}")
    INTERMEDIATE="${RESOLVED_DATA_ROOT}/rec_datasets/${DATASET}/item_catbrand_llmwords_test.json"
    OUTPUT="${RESOLVED_DATA_ROOT}/rec_datasets/${DATASET}/all_catbrand_keyword_sequences_test.txt"
fi

echo "=== Step 1+2: LLM keyword extraction + BM25 re-scoring ==="
python build_catbrand_json.py \
    --input "${INPUT}" \
    --output "${INTERMEDIATE}" \
    --model "${MODEL}" \
    --num_gpus "${NUM_GPUS}" \
    --batch_size "${BATCH_SIZE}" \
    --catbrand_mode "${CATBRAND_MODE}" \
    "${FILTER_ARGS[@]}"

echo "=== Step 3: Build catbrand keyword sequences ==="
python scripts/catbrand_keyword_split_all.py \
    --data "${INTERMEDIATE}" \
    --output "${OUTPUT}" \
    --plain_text "${INPUT}"

echo "=== Done: ${OUTPUT} ==="
