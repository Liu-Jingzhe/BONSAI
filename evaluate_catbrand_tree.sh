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
elif [ -d "./data/rec_datasets" ] || [ -d "./data/text_sft_keywords_text" ]; then
    RESOLVED_DATA_ROOT="./data"
elif [ -d "../data/rec_datasets" ] || [ -d "../data/text_sft_keywords_text" ]; then
    RESOLVED_DATA_ROOT="../data"
elif [ -d "../datasets/rec_datasets" ] || [ -d "../datasets/text_sft_keywords_text" ]; then
    RESOLVED_DATA_ROOT="../datasets"
else
    RESOLVED_DATA_ROOT="./data"
fi

MODEL_PATH="${MODEL_PATH:-output_dir/rl_catbrand_tree_${DATASET,,}}"
TEST_FILE="${TEST_FILE:-${RESOLVED_DATA_ROOT}/text_sft_keywords_text/${DATASET}/test.csv}"
REP_FILE="${REP_FILE:-${RESOLVED_DATA_ROOT}/rec_datasets/${DATASET}/all_catbrand_keyword_sequences.txt}"
NUM_SAMPLES="${NUM_SAMPLES:-1000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
# Omit --num_beams to evaluate both widths independently.
beam_args=()
if [ -n "${NUM_BEAMS:-}" ]; then
    beam_args=(--num_beams "${NUM_BEAMS}")
fi
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
SEED="${SEED:-42}"

python evaluate_catbrand_tree_beam.py \
    --model_path "${MODEL_PATH}" \
    --test_file "${TEST_FILE}" \
    --rep_file "${REP_FILE}" \
    --num_samples "${NUM_SAMPLES}" \
    --batch_size "${BATCH_SIZE}" \
    "${beam_args[@]}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --seed "${SEED}"
