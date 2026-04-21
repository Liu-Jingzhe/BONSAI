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

export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-4B}"
TRAIN_FILE="${RESOLVED_DATA_ROOT}/text_sft_keywords_text/${DATASET}/train.csv"
TEST_FILE="${RESOLVED_DATA_ROOT}/text_sft_keywords_text/${DATASET}/test.csv"
REP_FILE="${RESOLVED_DATA_ROOT}/rec_datasets/${DATASET}/all_catbrand_keyword_sequences.txt"
OUTPUT_DIR="${OUTPUT_DIR:-output_dir/sft_catbrand_tree_${DATASET,,}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
BATCH_SIZE="${BATCH_SIZE:-128}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-2}"
NUM_EPOCHS="${NUM_EPOCHS:-5}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-4}"
EVAL_NUM_BEAMS="${EVAL_NUM_BEAMS:-10}"
EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-128}"
WANDB_PROJECT="${WANDB_PROJECT:-}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-}"

CMD=(
    torchrun
    --nproc_per_node "${NPROC_PER_NODE}"
    sft_catbrand_tree.py
    --model_path "${MODEL_PATH}"
    --train_file "${TRAIN_FILE}"
    --test_file "${TEST_FILE}"
    --rep_file "${REP_FILE}"
    --output_dir "${OUTPUT_DIR}"
    --batch_size "${BATCH_SIZE}"
    --micro_batch_size "${MICRO_BATCH_SIZE}"
    --num_epochs "${NUM_EPOCHS}"
    --learning_rate "${LEARNING_RATE}"
    --warmup_ratio "${WARMUP_RATIO}"
    --eval_batch_size "${EVAL_BATCH_SIZE}"
    --eval_num_beams "${EVAL_NUM_BEAMS}"
    --eval_max_new_tokens "${EVAL_MAX_NEW_TOKENS}"
)

if [ -n "${WANDB_PROJECT}" ]; then
    CMD+=(--wandb_project "${WANDB_PROJECT}")
fi

if [ -n "${WANDB_RUN_NAME}" ]; then
    CMD+=(--wandb_run_name "${WANDB_RUN_NAME}")
fi

"${CMD[@]}"
