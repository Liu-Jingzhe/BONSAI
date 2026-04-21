import json
import os
import random
import shutil
from typing import Dict, List, Optional, Tuple

import fire
import numpy as np
import pandas as pd
import torch
import transformers
from datasets import Dataset as HFDataset
from torch.utils.data import Dataset as TorchDataset
from tqdm import tqdm
from transformers import (
    AutoConfig, AutoModelForCausalLM, AutoTokenizer,
    GenerationConfig, LogitsProcessorList, TrainerCallback,
)

from evaluate_catbrand_tree_beam import (
    build_hash_dict_from_sequences,
    build_prompts,
    _parse_completion,
    _extract_text,
)
from LogitProcessor import ConstrainedLogitsProcessor


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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


def _encode(tokenizer, text: str, bos: bool = False, eos: bool = False) -> List[int]:
    ids = list(tokenizer.encode(text))
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    while ids and bos_id is not None and ids[0] == bos_id:
        ids = ids[1:]
    while ids and eos_id is not None and ids[-1] == eos_id:
        ids = ids[:-1]
    if bos and bos_id is not None:
        ids = [bos_id] + ids
    if eos and eos_id is not None:
        ids = ids + [eos_id]
    return ids


INSTRUCTION = (
    "Below is an instruction that describes a task, paired with an input that provides further context. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n"
    "You are a helpful recommendation assistant on an online retail platform. "
    "Your task is to understand users' preferences and predict the category, brand, and attributes of the next item a user will buy based on their interaction history.\n\n"
)


def _generate_prompt(user_input: str, output: str = "") -> str:
    return f"""### User Input:
{user_input}

### Response:\n{output}"""


class CatbrandTreeSFTDataset(TorchDataset):
    def __init__(
        self,
        train_file: str,
        item2chosen: Dict[str, str],
        item2reps: Dict[str, List[str]],
        tokenizer,
        max_len: int = 512,
        sample: int = -1,
        seed: int = 0,
        dedup: bool = False,
    ):
        self.data = pd.read_csv(train_file)
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        self.item2chosen = item2chosen
        self.item2reps = item2reps
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.dedup = dedup
        self._build()

    def _make_item(self, idx: int):
        row = self.data.iloc[idx]
        history_titles = _safe_load_list(row.get("history_item_title", "[]"))
        if not isinstance(history_titles, list) or len(history_titles) == 0:
            return None
        history_item_ids = _safe_load_list(row.get("history_item_id", "[]"))
        history_items = []
        for i, title in enumerate(history_titles):
            rep = ""
            if i < len(history_item_ids):
                rep = self.item2chosen.get(str(history_item_ids[i]).strip(), "")
            history_items.append(f'"{rep}"' if rep else f'"{title}"')
        history_str = ", ".join(history_items)

        target_id = str(row.get("item_id", "")).strip()
        if not target_id or target_id not in self.item2reps:
            return None

        last_history_id = None
        if isinstance(history_item_ids, list) and history_item_ids:
            last_history_id = str(history_item_ids[-1]).strip()
        if self.dedup and target_id == last_history_id:
            return None

        target_rep = self.item2chosen[target_id]
        user_input = (
            "The user has interacted with the following items in order: "
            f"{history_str}. Please predict the category, brand, and attributes of the next item the user will buy."
        )
        prompt_text = INSTRUCTION + _generate_prompt(user_input, output="")
        prompt_ids = _encode(self.tokenizer, prompt_text, bos=True, eos=False)
        golden_ids = _encode(self.tokenizer, target_rep + "\n", bos=False, eos=True)
        all_ids = prompt_ids + golden_ids
        all_mask = [1] * len(all_ids)
        labels = [-100] * len(prompt_ids) + golden_ids
        return {
            "input_ids": all_ids[-self.max_len:],
            "attention_mask": all_mask[-self.max_len:],
            "labels": labels[-self.max_len:],
        }

    def _build(self):
        inputs = []
        for i in tqdm(range(len(self.data)), desc="Building dataset"):
            item = self._make_item(i)
            if item is not None:
                inputs.append(item)
        self.inputs = inputs

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx]


class BestRecallCallback(TrainerCallback):
    """
    At end of each epoch (before Trainer writes anything to disk):
      - All ranks evaluate their shard of the test set in parallel with the
        current in-memory model.
      - Rank 0 aggregates metrics.
      - If better than current best: rank 0 saves the model, deletes the old best.
      - If not better: nothing is saved.
      - control.should_save is set to False so the Trainer never auto-saves.
    At training end, best checkpoint is renamed to final_checkpoint/.
    """

    def __init__(
        self,
        item2reps: Dict[str, List[str]],
        item2chosen: Dict[str, str],
        all_reps: List[str],
        prompts: List[str],
        target_ids: List[str],
        tokenizer,
        output_dir: str,
        base_model: str,
        num_beams: int,
        eval_batch_size: int,
        max_new_tokens: int,
        metrics_path: str,
        world_size: int,
        local_rank: int,
    ):
        self.item2reps = item2reps
        self.prompts = prompts
        self.target_ids = target_ids
        self.tokenizer = tokenizer
        self.output_dir = output_dir
        self.num_beams = num_beams
        self.eval_batch_size = eval_batch_size
        self.max_new_tokens = max_new_tokens
        self.metrics_path = metrics_path
        self.world_size = world_size
        self.local_rank = local_rank
        self.base_model = base_model

        self.best_recall5 = -1.0
        self.best_ckpt_path: Optional[str] = None
        self.all_metrics: Dict[str, dict] = {}

        # Build constrained decoding hash dict once (same on all ranks)
        prefix_index = 4 if "gpt2" in base_model.lower() else 3
        self.hash_dict = build_hash_dict_from_sequences(all_reps, tokenizer, prefix_index, base_model)
        self.prefix_index = prefix_index

        # Shard test data by rank
        n = len(prompts)
        shard_prompts = prompts[local_rank::world_size]
        shard_targets = target_ids[local_rank::world_size]
        self.shard_prompts = shard_prompts
        self.shard_targets = shard_targets

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        # Prevent Trainer from auto-saving (we handle saves manually below)
        control.should_save = False

        if model is None:
            return control

        epoch = int(state.epoch)
        ckpt_name = f"checkpoint-epoch-{epoch}"
        print(f"\n[Rank {self.local_rank}] Evaluating epoch {epoch} "
              f"on {len(self.shard_prompts)} samples...")

        # Unwrap DDP model for generation
        eval_model = model.module if hasattr(model, "module") else model
        device = next(eval_model.parameters()).device
        eval_model.eval()

        hash_dict = self.hash_dict
        base_model = self.base_model
        num_beams = self.num_beams

        def prefix_allowed_tokens_fn(batch_id, input_ids):
            from evaluate_catbrand_tree_beam import get_hash
            return hash_dict.get(get_hash(input_ids), [])

        hit5 = hit10 = 0
        ndcg5 = ndcg10 = 0.0
        total = len(self.shard_prompts)

        blocks = (total + self.eval_batch_size - 1) // self.eval_batch_size
        for i in tqdm(range(blocks), desc=f"Eval rank{self.local_rank}", leave=False):
            batch_prompts = self.shard_prompts[i * self.eval_batch_size:(i + 1) * self.eval_batch_size]
            batch_targets = self.shard_targets[i * self.eval_batch_size:(i + 1) * self.eval_batch_size]

            enc = self.tokenizer(batch_prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            prompt_ids = enc["input_ids"].to(device)
            prompt_mask = enc["attention_mask"].to(device)

            gen_config = GenerationConfig(
                max_new_tokens=self.max_new_tokens,
                num_beams=num_beams,
                num_return_sequences=num_beams,
                length_penalty=0.0,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            logits_processor = LogitsProcessorList([
                ConstrainedLogitsProcessor(
                    prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
                    num_beams=num_beams,
                    base_model=base_model,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            ])

            with torch.no_grad():
                output_ids = eval_model.generate(
                    prompt_ids,
                    attention_mask=prompt_mask,
                    generation_config=gen_config,
                    logits_processor=logits_processor,
                )

            prompt_len = prompt_ids.shape[1]
            decoded = []
            for b in range(len(batch_prompts)):
                for beam_idx in range(num_beams):
                    out_idx = b * num_beams + beam_idx
                    gen_ids = output_ids[out_idx, prompt_len:]
                    decoded.append(self.tokenizer.decode(gen_ids, skip_special_tokens=True))

            for b in range(len(batch_prompts)):
                group = decoded[b * num_beams:(b + 1) * num_beams]
                target_reps = set(self.item2reps.get(batch_targets[b], []))
                rank = None
                for idx, completion in enumerate(group):
                    pred = _parse_completion(_extract_text(completion))
                    if pred in target_reps:
                        rank = idx + 1
                        break
                if rank is not None:
                    if rank <= 5:
                        hit5 += 1
                        ndcg5 += 1.0 / np.log2(rank + 1)
                    if rank <= 10:
                        hit10 += 1
                        ndcg10 += 1.0 / np.log2(rank + 1)

        eval_model.train()

        # Aggregate across all ranks
        results = torch.tensor(
            [hit5, hit10, ndcg5, ndcg10, total], dtype=torch.float64, device=device
        )
        if self.world_size > 1:
            import torch.distributed as dist
            dist.all_reduce(results, op=dist.ReduceOp.SUM)
        hit5, hit10, ndcg5, ndcg10, total = results.cpu().tolist()
        total = int(total)

        if total == 0:
            return control

        metrics = {
            "samples": total,
            "recall@5":  hit5  / total,
            "recall@10": hit10 / total,
            "ndcg@5":    ndcg5  / total,
            "ndcg@10":   ndcg10 / total,
        }

        if self.local_rank == 0:
            self.all_metrics[ckpt_name] = metrics
            print(
                f"\n  epoch {epoch}: samples={total}  "
                f"Recall@5={metrics['recall@5']:.6f}  Recall@10={metrics['recall@10']:.6f}  "
                f"NDCG@5={metrics['ndcg@5']:.6f}  NDCG@10={metrics['ndcg@10']:.6f}"
            )

            # Save running metrics after each eval
            with open(self.metrics_path, "w") as f:
                json.dump(self.all_metrics, f, indent=2)

            if metrics["recall@5"] > self.best_recall5:
                # New best — save model, delete old best
                ckpt_path = os.path.join(self.output_dir, ckpt_name)
                save_model = model.module if hasattr(model, "module") else model
                save_model.save_pretrained(ckpt_path)
                self.tokenizer.save_pretrained(ckpt_path)
                if self.best_ckpt_path and os.path.exists(self.best_ckpt_path):
                    shutil.rmtree(self.best_ckpt_path)
                    print(f"  Deleted previous best: {os.path.basename(self.best_ckpt_path)}")
                self.best_recall5 = metrics["recall@5"]
                self.best_ckpt_path = ckpt_path
                print(f"  New best! Saved to {ckpt_name}")
            else:
                print(f"  Not better (best Recall@5={self.best_recall5:.6f}), skipping save.")

        return control


def train(
    model_path: str = "",
    train_file: str = "",
    test_file: str = "",
    rep_file: str = "",
    output_dir: str = "",
    seed: int = 42,
    batch_size: int = 128,
    micro_batch_size: int = 4,
    num_epochs: int = 3,
    learning_rate: float = 1e-4,
    cutoff_len: int = 512,
    warmup_ratio: float = 0.05,
    group_by_length: bool = False,
    wandb_project: str = "",
    wandb_run_name: str = "",
    resume_from_checkpoint: Optional[str] = None,
    train_from_scratch: bool = False,
    dedup: bool = False,
    sample: int = -1,
    eval_num_beams: int = 10,
    eval_batch_size: int = 4,
    eval_max_new_tokens: int = 128,
):
    set_seed(seed)
    assert model_path and train_file and rep_file and output_dir
    assert test_file, "test_file is required"

    if wandb_project:
        os.environ["WANDB_PROJECT"] = wandb_project

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    ddp = world_size != 1
    device_map = {"": local_rank} if ddp else "auto"

    gradient_accumulation_steps = batch_size // micro_batch_size
    if ddp:
        gradient_accumulation_steps = gradient_accumulation_steps // world_size

    item2reps, item2chosen, all_reps = load_item_representations(rep_file, seed)
    if local_rank == 0:
        print(f"Loaded {len(item2reps)} items with representations.")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    # Build test prompts once (same on all ranks, sharding is done in callback)
    df_test = pd.read_csv(test_file)
    prompts, target_ids = build_prompts(df_test, item2chosen, item2reps, dedup=dedup)
    if local_rank == 0:
        print(f"Test samples: {len(prompts)}")

    if not train_from_scratch:
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16)
    else:
        config = AutoConfig.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_config(config)

    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True

    train_data = CatbrandTreeSFTDataset(
        train_file=train_file,
        item2chosen=item2chosen,
        item2reps=item2reps,
        tokenizer=tokenizer,
        max_len=cutoff_len,
        sample=sample,
        seed=seed,
        dedup=dedup,
    )
    if local_rank == 0:
        print(f"Train samples: {len(train_data)}")

    hf_train_dataset = HFDataset.from_dict({k: [v[k] for v in train_data] for k in train_data[0].keys()})
    hf_train_dataset = hf_train_dataset.shuffle(seed=seed)

    metrics_path = os.path.join(output_dir, "eval_metrics.json")
    eval_callback = BestRecallCallback(
        item2reps=item2reps,
        item2chosen=item2chosen,
        all_reps=all_reps,
        prompts=prompts,
        target_ids=target_ids,
        tokenizer=tokenizer,
        output_dir=output_dir,
        base_model=model_path,
        num_beams=eval_num_beams,
        eval_batch_size=eval_batch_size,
        max_new_tokens=eval_max_new_tokens,
        metrics_path=metrics_path,
        world_size=world_size,
        local_rank=local_rank,
    )

    trainer = transformers.Trainer(
        model=model,
        train_dataset=hf_train_dataset,
        args=transformers.TrainingArguments(
            run_name=wandb_run_name,
            per_device_train_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_ratio=warmup_ratio,
            num_train_epochs=num_epochs,
            learning_rate=learning_rate,
            bf16=True,
            logging_steps=1,
            optim="adamw_torch",
            eval_strategy="no",
            save_strategy="no",
            output_dir=output_dir,
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            report_to="wandb" if wandb_project else "none",
        ),
        callbacks=[eval_callback],
        data_collator=transformers.DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        ),
    )
    model.config.use_cache = False
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    # Rename best checkpoint to final_checkpoint
    if local_rank == 0:
        final_path = os.path.join(output_dir, "final_checkpoint")
        if eval_callback.best_ckpt_path and os.path.exists(eval_callback.best_ckpt_path):
            if os.path.exists(final_path):
                shutil.rmtree(final_path)
            os.rename(eval_callback.best_ckpt_path, final_path)
            print(f"\nBest checkpoint (Recall@5={eval_callback.best_recall5:.6f}) → {final_path}")
        print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    fire.Fire(train)
