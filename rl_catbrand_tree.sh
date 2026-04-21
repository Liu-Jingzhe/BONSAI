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

MODEL_PATH="${MODEL_PATH:-output_dir/sft_catbrand_tree_${DATASET,,}/final_checkpoint}"
TRAIN_FILE="${RESOLVED_DATA_ROOT}/text_sft_keywords_text/${DATASET}/train.csv"
EVAL_FILE="${RESOLVED_DATA_ROOT}/text_sft_keywords_text/${DATASET}/valid.csv"
REP_FILE="${RESOLVED_DATA_ROOT}/rec_datasets/${DATASET}/all_catbrand_keyword_sequences.txt"
OUTPUT_DIR="${OUTPUT_DIR:-output_dir/rl_catbrand_tree_${DATASET,,}}"
KEYWORD_INFO_FILE="${KEYWORD_INFO_FILE:-${OUTPUT_DIR}/catbrand_tree_info.txt}"
NUM_PROCESSES="${NUM_PROCESSES:-8}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29506}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-40}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-40}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-2}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
NUM_GENERATIONS="${NUM_GENERATIONS:-10}"
LEARNING_RATE="${LEARNING_RATE:-1e-6}"
WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
BETA="${BETA:-5e-3}"
WANDB_PROJECT="${WANDB_PROJECT:-}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-}"

CMD=(
    accelerate launch
    --config_file ./config/zero2_opt.yaml
    --num_processes "${NUM_PROCESSES}"
    --main_process_port "${MAIN_PROCESS_PORT}"
    rl_catbrand_tree.py
    --model_path "${MODEL_PATH}"
    --train_file "${TRAIN_FILE}"
    --eval_file "${EVAL_FILE}"
    --rep_file "${REP_FILE}"
    --keyword_info_file "${KEYWORD_INFO_FILE}"
    --output_dir "${OUTPUT_DIR}"
    --train_batch_size "${TRAIN_BATCH_SIZE}"
    --eval_batch_size "${EVAL_BATCH_SIZE}"
    --num_train_epochs "${NUM_TRAIN_EPOCHS}"
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}"
    --num_generations "${NUM_GENERATIONS}"
    --beam_search True
    --vanilla_beam_search True
    --test_during_training False
    --disable_eval True
    --temperature 1.0
    --learning_rate "${LEARNING_RATE}"
    --warmup_ratio "${WARMUP_RATIO}"
    --warmup_steps 0
    --beta "${BETA}"
    --dapo False
    --gspo False
    --sync_ref_model False
)

if [ -n "${WANDB_PROJECT}" ]; then
    CMD+=(--wandb_project "${WANDB_PROJECT}")
fi

if [ -n "${WANDB_RUN_NAME}" ]; then
    CMD+=(--wandb_run_name "${WANDB_RUN_NAME}")
fi

"${CMD[@]}"
