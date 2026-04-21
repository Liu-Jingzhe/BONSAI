import json
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import Dataset as HFDataset
from fire import Fire
from torch.utils.data import Dataset as TorchDataset
from trl import GRPOConfig

from minionerec_trainer import ReReTrainer


def set_seed(seed: int) -> None:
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


def write_sequence_info_file(path: str, sequences: List[str]) -> str:
    dir_name = os.path.dirname(path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for seq in sequences:
            seq = str(seq).strip()
            if seq:
                f.write(f"{seq}\n")
    return path


class CatbrandTreeRLDataset(TorchDataset):
    def __init__(
        self,
        train_file: str,
        item2reps: Dict[str, List[str]],
        item2chosen: Dict[str, str],
        sample: int = -1,
        seed: int = 0,
        dedup: bool = False,
    ):
        self.data = pd.read_csv(train_file)
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        self.item2reps = item2reps
        self.item2chosen = item2chosen
        self.dedup = dedup
        self.prompt2history: Dict[str, str] = {}
        self.history2target: Dict[str, str] = {}
        self.prompt2item: Dict[str, str] = {}
        self.instruction = (
            "Below is an instruction that describes a task, paired with an input that provides further context. "
            "Write a response that appropriately completes the request.\n\n"
            "### Instruction:\n"
            "You are a helpful recommendation assistant on an online retail platform. "
            "Your task is to understand users' preferences and predict the category, brand, and attributes of the next item a user will buy based on their interaction history.\n\n"
        )
        self.get_inputs()

    def __len__(self) -> int:
        if hasattr(self, "inputs"):
            return len(self.inputs)
        return len(self.data)

    def _safe_load_list(self, value):
        try:
            return json.loads(value)
        except Exception:
            try:
                return eval(value)
            except Exception:
                return []

    def generate_prompt(self, data_point) -> str:
        return f"""### User Input: 
{data_point["input"]}

### Response:\n{data_point["output"]}"""

    def get_history(self, row):
        history_titles = self._safe_load_list(row.get("history_item_title", "[]"))
        history_titles = history_titles if isinstance(history_titles, list) else []
        if len(history_titles) == 0:
            return None

        history_item_ids = self._safe_load_list(row.get("history_item_id", "[]"))
        history_items = []
        for idx, title in enumerate(history_titles):
            rep = ""
            if idx < len(history_item_ids):
                item_id = str(history_item_ids[idx]).strip()
                rep = self.item2chosen.get(item_id, "")
            if rep:
                history_items.append(f"\"{rep}\"")
            else:
                history_items.append(f"\"{title}\"")
        history_str = ", ".join(history_items)

        target_id = str(row.get("item_id", "")).strip()
        if not target_id:
            return None
        last_history_id = None
        if isinstance(history_item_ids, list) and history_item_ids:
            last_history_id = str(history_item_ids[-1]).strip()

        return {
            "input": (
                "The user has interacted with the following items in order: "
                f"{history_str}. Please predict the category, brand, and attributes of the next item the user will buy."
            ),
            "output": "",
            "history_str": history_str,
            "target_id": target_id,
            "dedup": self.dedup and (target_id == last_history_id),
        }

    def pre(self, idx):
        history = self.get_history(self.data.iloc[idx])
        if history is None or history["dedup"]:
            return None
        target_id = history["target_id"]
        if target_id not in self.item2reps:
            return None

        prompt = self.generate_prompt(history)
        prompt = self.instruction + prompt

        self.prompt2history[prompt] = target_id
        self.history2target[target_id] = self.item2chosen.get(target_id, "")
        self.prompt2item[prompt] = target_id

        return {
            "prompt": prompt,
            "completion": "",
        }

    def get_inputs(self):
        inputs = []
        for i in range(len(self.data)):
            result = self.pre(i)
            if result is not None:
                inputs.append(result)
        self.inputs = inputs

    def __getitem__(self, idx):
        if hasattr(self, "inputs"):
            return self.inputs[idx]
        return self.pre(idx)


def train(
    model_path: str = "",
    train_file: str = "",
    eval_file: str = "",
    rep_file: str = "",
    keyword_info_file: str = "",
    output_dir: str = "",
    seed: int = 42,
    train_batch_size: int = 20,
    eval_batch_size: int = 20,
    gradient_accumulation_steps: int = 1,
    temperature: float = 1.0,
    eval_step: float = 0.199,
    num_generations: int = 10,
    num_train_epochs: int = 1,
    learning_rate: float = 1e-6,
    warmup_ratio: float = 0.03,
    warmup_steps: int = 0,
    beta: float = 0.04,
    beam_search: bool = True,
    vanilla_beam_search: bool = True,
    test_during_training: bool = True,
    add_gt: bool = False,
    test_beam: int = 10,
    dapo: bool = False,
    gspo: bool = False,
    dedup: bool = False,
    disable_eval: bool = False,
    sync_ref_model: bool = False,
    wandb_project: str = "",
    wandb_run_name: str = "",
):
    set_seed(seed)
    assert model_path and train_file and eval_file and rep_file and output_dir

    item2reps, item2chosen, all_reps = load_item_representations(rep_file, seed)
    base_dir = output_dir
    if not keyword_info_file:
        keyword_info_file = os.path.join(base_dir, "catbrand_tree_info.txt")
    keyword_info_file = write_sequence_info_file(keyword_info_file, all_reps)

    train_data = CatbrandTreeRLDataset(
        train_file=train_file,
        item2reps=item2reps,
        item2chosen=item2chosen,
        sample=-1,
        seed=seed,
        dedup=dedup,
    )
    train_dataset = HFDataset.from_dict({k: [elm[k] for elm in train_data] for k in train_data[0].keys()})
    train_dataset = train_dataset.shuffle(seed=seed)
    prompt2history = {}
    history2target = {}
    prompt2item = {}
    prompt2history.update(train_data.prompt2history)
    history2target.update(train_data.history2target)
    prompt2item.update(train_data.prompt2item)

    if not disable_eval:
        eval_data = CatbrandTreeRLDataset(
            train_file=eval_file,
            item2reps=item2reps,
            item2chosen=item2chosen,
            sample=-1,
            seed=seed,
            dedup=dedup,
        )
        eval_dataset = HFDataset.from_dict({k: [elm[k] for elm in eval_data] for k in eval_data[0].keys()})
        eval_dataset = eval_dataset.shuffle(seed=seed)
        prompt2history.update(eval_data.prompt2history)
        history2target.update(eval_data.history2target)
        prompt2item.update(eval_data.prompt2item)
    else:
        eval_dataset = None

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

    pred_log_file = os.path.join(output_dir, "beam_predictions.jsonl")

    def reward_func(prompts, completions):
        rewards = [0.0] * len(completions)
        group_size = num_generations
        log_entries = []
        for start in range(0, len(completions), group_size):
            prompt = prompts[start]
            if not isinstance(prompt, str):
                continue
            item_id = prompt2item.get(prompt, "")
            target_reps = set(item2reps.get(item_id, []))
            if not target_reps:
                continue
            target_canonical = item2chosen.get(item_id, "")
            group_completions = completions[start : start + group_size]
            predictions = []
            for idx, completion in enumerate(group_completions):
                pred = _parse_completion(_extract_text(completion))
                hit = pred in target_reps
                if hit:
                    rewards[start + idx] = 1.0 + (1.0 / (idx + 1))
                predictions.append({"beam": idx + 1, "pred": pred, "hit": hit})
            log_entries.append({
                "prompt": prompt,
                "target_id": item_id,
                "target_canonical": target_canonical,
                "predictions": predictions,
            })
        with open(pred_log_file, "a", encoding="utf-8") as f:
            for entry in log_entries:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return rewards

    if wandb_project:
        os.environ["WANDB_PROJECT"] = wandb_project

    training_args = GRPOConfig(
        output_dir=output_dir,
        run_name=wandb_run_name,
        save_steps=0.5,
        save_total_limit=2,
        eval_strategy="no" if disable_eval else "steps",
        max_completion_length=128,
        num_generations=num_generations,
        temperature=temperature,
        gradient_accumulation_steps=gradient_accumulation_steps,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        beta=beta,
        max_grad_norm=0.1,
        eval_steps=eval_step,
        logging_steps=1,
        report_to="wandb" if wandb_project else "none",
        sync_ref_model=sync_ref_model,
    )

    trainer = ReReTrainer(
        model=model_path,
        base_model=model_path,
        reward_funcs=reward_func,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=None,
        prompt2history=prompt2history,
        history2target=history2target,
        add_gt=add_gt,
        beam_search=beam_search,
        vanilla_beam_search=vanilla_beam_search,
        length_penalty=0.0,
        test_during_training=test_during_training,
        test_beam=test_beam,
        dapo=dapo,
        gspo=gspo,
        info_file=keyword_info_file,
        bm25_file=None,
    )

    trainer.train()
    trainer.save_model(output_dir)


if __name__ == "__main__":
    Fire(train)
