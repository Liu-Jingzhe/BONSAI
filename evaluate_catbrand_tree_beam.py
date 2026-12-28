#!/usr/bin/env python3
"""
Evaluate catbrand-tree generation with constrained beam search.

Metrics:
  - Run an independent beam search of width K for each cutoff (5 and 10).
  - Score Recall@K and NDCG@K using the first match in that search.
"""

import argparse
import json
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessorList

from LogitProcessor import ConstrainedLogitsProcessor


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_hash(x: List[int]) -> str:
    return "-".join(str(_) for _ in x)


def build_hash_dict_from_sequences(
    sequences: List[str],
    tokenizer,
    prefix_index: int,
    base_model: str,
) -> Dict[str, List[int]]:
    hash_dict: Dict[str, set] = {}
    eos_id = tokenizer.eos_token_id
    for seq in sequences:
        seq = str(seq).strip()
        if not seq:
            continue
        text = f"### Response:\n{seq}\n"
        ids = tokenizer(text).input_ids
        if base_model.lower().find("llama") > -1 and ids and ids[0] == tokenizer.bos_token_id:
            ids = ids[1:]
        if eos_id is not None:
            while ids and ids[-1] == eos_id:
                ids = ids[:-1]
        ids = list(ids)
        if eos_id is not None:
            ids.append(eos_id)
        for i in range(prefix_index, len(ids)):
            if i == prefix_index:
                hash_number = get_hash(ids[:i])
            else:
                hash_number = get_hash(ids[prefix_index:i])
            if hash_number not in hash_dict:
                hash_dict[hash_number] = set()
            hash_dict[hash_number].add(ids[i])
    return {k: list(v) for k, v in hash_dict.items()}


def load_item_representations(path: str, seed: int) -> Tuple[Dict[str, List[str]], Dict[str, str], List[str]]:
    item2reps: Dict[str, List[str]] = {}
    all_reps: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            item_id = parts[0].strip()
            if item_id.endswith(":"):
                item_id = item_id[:-1]
            rep = " ".join(parts[1:]).strip()
            if not rep:
                continue
            item2reps.setdefault(item_id, []).append(rep)
            all_reps.append(rep)

    rng = random.Random(seed)
    item2chosen: Dict[str, str] = {}
    for item_id, reps in item2reps.items():
        max_len = max(len(r.split()) for r in reps)
        longest = [r for r in reps if len(r.split()) == max_len]
        item2chosen[item_id] = rng.choice(longest)
    return item2reps, item2chosen, all_reps


def _safe_load_list(value):
    try:
        return json.loads(value)
    except Exception:
        try:
            return eval(value)
        except Exception:
            return []


def generate_prompt(data_point) -> str:
    return f"""### User Input: 
{data_point["input"]}

### Response:\n{data_point["output"]}"""


def build_prompts(
    df: pd.DataFrame,
    item2chosen: Dict[str, str],
    item2reps: Dict[str, List[str]],
    dedup: bool = False,
) -> Tuple[List[str], List[str]]:
    instruction = (
        "Below is an instruction that describes a task, paired with an input that provides further context. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n"
        "You are a helpful recommendation assistant on an online retail platform. "
        "Your task is to understand users' preferences and predict the category, brand, and attributes of the next item a user will buy based on their interaction history.\n\n"
    )
    prompts: List[str] = []
    target_ids: List[str] = []

    for _, row in df.iterrows():
        history_titles = _safe_load_list(row.get("history_item_title", "[]"))
        history_titles = history_titles if isinstance(history_titles, list) else []
        if len(history_titles) == 0:
            continue

        history_item_ids = _safe_load_list(row.get("history_item_id", "[]"))
        history_items = []
        for idx, title in enumerate(history_titles):
            rep = ""
            if idx < len(history_item_ids):
                item_id = str(history_item_ids[idx]).strip()
                rep = item2chosen.get(item_id, "")
            if rep:
                history_items.append(f"\"{rep}\"")
            else:
                history_items.append(f"\"{title}\"")
        history_str = ", ".join(history_items)

        target_id = str(row.get("item_id", "")).strip()
        if not target_id:
            continue
        if target_id not in item2reps:
            continue

        last_history_id = None
        if isinstance(history_item_ids, list) and history_item_ids:
            last_history_id = str(history_item_ids[-1]).strip()
        if dedup and (target_id == last_history_id):
            continue

        data_point = {
            "input": (
                "The user has interacted with the following items in order: "
                f"{history_str}. Please predict the category, brand, and attributes of the next item the user will buy."
            ),
            "output": "",
        }
        prompt = instruction + generate_prompt(data_point)
        prompts.append(prompt)
        target_ids.append(target_id)

    return prompts, target_ids


def _extract_text(completion) -> str:
    if isinstance(completion, list):
        if completion and isinstance(completion[-1], dict) and "content" in completion[-1]:
            return str(completion[-1].get("content", ""))
        return " ".join(str(x) for x in completion)
    return str(completion)


def _parse_completion(text: str) -> str:
    lines = [line.strip("\n\" ").strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    return lines[0]


CUTOFFS = (5, 10)


def _decode_batch(model, tokenizer, prompt_ids, prompt_mask, prefix_allowed_tokens_fn,
                  base_model, max_new_tokens, width):
    config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        num_beams=width,
        num_return_sequences=width,
        length_penalty=0.0,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    # The processor counts decoding steps, so each search needs a fresh instance.
    processor = ConstrainedLogitsProcessor(
        prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
        num_beams=width,
        base_model=base_model,
        eos_token_id=tokenizer.eos_token_id,
    )
    with torch.no_grad():
        output_ids = model.generate(
            prompt_ids,
            attention_mask=prompt_mask,
            generation_config=config,
            logits_processor=LogitsProcessorList([processor]),
        )

    batch_size, prompt_len = prompt_ids.shape
    if output_ids.shape[0] != batch_size * width:
        raise ValueError(f"Expected {batch_size * width} sequences for beam width {width}")
    decoded = tokenizer.batch_decode(output_ids[:, prompt_len:], skip_special_tokens=True)
    predictions = [_parse_completion(_extract_text(text)) for text in decoded]
    return [predictions[i:i + width] for i in range(0, len(predictions), width)]


def evaluate(
    model_path: str,
    test_file: str,
    rep_file: str,
    num_samples: int = 1000,
    start_index: int = -1,
    end_index: int = -1,
    seed: int = 42,
    batch_size: int = 8,
    num_beams: Optional[int] = None,
    max_new_tokens: int = 128,
    base_model: str = "",
    dedup: bool = False,
    print_samples: int = 0,
    print_file: str = "",
) -> None:
    if num_beams is not None and num_beams not in CUTOFFS:
        raise ValueError(f"num_beams must be one of {CUTOFFS}")
    widths = CUTOFFS if num_beams is None else (num_beams,)
    set_seed(seed)
    item2reps, item2chosen, all_reps = load_item_representations(rep_file, seed)

    df = pd.read_csv(test_file)
    if start_index >= 0 or end_index >= 0:
        if end_index < 0:
            end_index = len(df)
        df = df.iloc[start_index:end_index].reset_index(drop=True)
    elif num_samples > 0 and len(df) > num_samples:
        df = df.sample(n=num_samples, random_state=seed).reset_index(drop=True)

    prompts, target_ids = build_prompts(df, item2chosen, item2reps, dedup=dedup)
    n = len(prompts)
    if n == 0:
        print("No valid samples found.")
        return

    if not base_model:
        base_model = model_path

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else None,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    prefix_index = 4 if base_model.lower().find("gpt2") > -1 else 3
    hash_dict = build_hash_dict_from_sequences(all_reps, tokenizer, prefix_index, base_model)

    def prefix_allowed_tokens_fn(batch_id, input_ids):
        hash_number = get_hash(input_ids)
        return hash_dict.get(hash_number, [])

    hit_at = dict.fromkeys(widths, 0)
    ndcg_at = dict.fromkeys(widths, 0.0)
    sample_logs = []

    blocks = (n + batch_size - 1) // batch_size
    for i in tqdm(range(blocks), desc="Evaluating", unit="batch"):
        batch_prompts = prompts[i * batch_size : (i + 1) * batch_size]
        batch_targets = target_ids[i * batch_size : (i + 1) * batch_size]
        if not batch_prompts:
            continue

        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        prompt_ids = enc["input_ids"].to(device)
        prompt_mask = enc["attention_mask"].to(device)

        # A wider search can prune different paths, even with sampling disabled.
        rankings = {
            k: _decode_batch(
                model, tokenizer, prompt_ids, prompt_mask, prefix_allowed_tokens_fn,
                base_model, max_new_tokens, k,
            )
            for k in widths
        }
        for b, target_id in enumerate(batch_targets):
            target_reps = set(item2reps[target_id])
            for k, groups in rankings.items():
                for rank, pred in enumerate(groups[b], start=1):
                    if pred in target_reps:
                        hit_at[k] += 1
                        ndcg_at[k] += 1.0 / np.log2(rank + 1)
                        break

            if len(sample_logs) < print_samples:
                sample_lines = [
                    "PROMPT:", batch_prompts[b],
                    f"TARGET {target_id}: " + " | ".join(item2reps[target_id]),
                ]
                for k, groups in rankings.items():
                    sample_lines.append(f"BEAM WIDTH {k}:")
                    for rank, pred in enumerate(groups[b], start=1):
                        sample_lines.append(f"BEAM {rank}: {pred}")
                sample_logs.append("\n".join(sample_lines))

    print(f"samples: {n}")
    for k in widths:
        print(f"Recall@{k}: {hit_at[k] / n:.6f}")
    for k in widths:
        print(f"NDCG@{k}: {ndcg_at[k] / n:.6f}")
    if sample_logs:
        if print_file:
            with open(print_file, "w", encoding="utf-8") as f:
                for log in sample_logs:
                    f.write(log + "\n\n")
            print(f"sample_logs_saved: {print_file}")
        else:
            print("sample_logs:")
            for log in sample_logs:
                print(log)
                print("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--test_file", required=True)
    ap.add_argument("--rep_file", required=True)
    ap.add_argument("--num_samples", type=int, default=1000)
    ap.add_argument("--start_index", type=int, default=-1)
    ap.add_argument("--end_index", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument(
        "--num_beams", type=int, choices=CUTOFFS,
        help="Run only this beam width and cutoff (default: run 5 and 10 independently).",
    )
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--base_model", default="")
    ap.add_argument("--dedup", action="store_true")
    ap.add_argument("--print_samples", type=int, default=0)
    ap.add_argument("--print_file", default="")
    args = ap.parse_args()

    evaluate(
        model_path=args.model_path,
        test_file=args.test_file,
        rep_file=args.rep_file,
        num_samples=args.num_samples,
        start_index=args.start_index,
        end_index=args.end_index,
        seed=args.seed,
        batch_size=args.batch_size,
        num_beams=args.num_beams,
        max_new_tokens=args.max_new_tokens,
        base_model=args.base_model,
        dedup=args.dedup,
        print_samples=args.print_samples,
        print_file=args.print_file,
    )


if __name__ == "__main__":
    main()
