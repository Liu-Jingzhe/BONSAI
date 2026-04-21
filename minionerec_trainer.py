# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import textwrap
import warnings
from collections import defaultdict, Counter
from typing import Any, Callable, Optional, Sized, Union, Dict, List, Tuple
from unittest.mock import patch

import torch
import torch.utils.data
import transformers
from accelerate.utils import broadcast_object_list, gather, gather_object, is_peft_model, set_seed
from accelerate.utils.other import is_compiled_module
from datasets import Dataset, IterableDataset
from packaging import version
from torch import nn
from torch.utils.data import Sampler
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
    is_wandb_available,
)
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.utils import is_peft_available

from trl import apply_chat_template, is_conversational, maybe_apply_chat_template
# from trl import is_vllm_available
from trl.models import create_reference_model, prepare_deepspeed, unwrap_model_for_generation
from trl import SyncRefModelCallback
from trl import GRPOConfig
from trl.trainer.utils import generate_model_card, get_comet_experiment_url, pad, selective_log_softmax

import random

from transformers import (
        is_wandb_available, 
        AutoTokenizer, 
        AutoModelForCausalLM,
        TemperatureLogitsWarper, 
        LogitsProcessorList,
        Trainer
    )

from LogitProcessor import ConstrainedLogitsProcessor
from transformers.generation import LogitsProcessor
import math

if is_peft_available():
    from peft import PeftConfig, get_peft_model

# if is_vllm_available():
    # from vllm import LLM, SamplingParams

if is_wandb_available():
    import wandb
# What we call a reward function is a callable that takes a list of prompts and completions and returns a list of
# rewards. When it's a string, it's a model ID, so it's loaded as a pretrained model.
RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]


class RepeatRandomSampler(Sampler):
    """
    Sampler that repeats the indices of a dataset N times.

    Args:
        data_source (`Sized`):
            Dataset to sample from.
        repeat_count (`int`):
            Number of times to repeat each index.
        seed (`Optional[int]`):
            Random seed for reproducibility (only affects this sampler).

    Example:
    ```python
    >>> sampler = RepeatRandomSampler(["a", "b", "c", "d"], repeat_count=2)
    >>> list(sampler)
    [2, 2, 0, 0, 3, 3, 1, 1]
    ```
    """

    def __init__(self, data_source: Sized, repeat_count: int, seed: Optional[int] = None):
        self.data_source = data_source
        self.repeat_count = repeat_count
        self.num_samples = len(data_source)
        self.seed = seed
        self.generator = torch.Generator()  # Create a local random generator
        if seed is not None:
            self.generator.manual_seed(seed)

    def __iter__(self):
        indexes = [
            idx
            for idx in torch.randperm(self.num_samples, generator=self.generator).tolist()
            for _ in range(self.repeat_count)
        ]
        return iter(indexes)

    def __len__(self):
        return self.num_samples * self.repeat_count


class ReReTrainer(Trainer):
    """
    Trainer for the Group Relative Policy Optimization (GRPO) method adapted to recommendation. This algorithm was initially proposed in the
    paper [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://huggingface.co/papers/2402.03300).

    Example:

    ```python
    from datasets import load_dataset
    from trl import GRPOTrainer

    dataset = load_dataset("trl-lib/tldr", split="train")

    def reward_func(completions, **kwargs):
        # Dummy reward function that rewards completions with more unique letters.
        return [float(len(set(completion))) for completion in completions]

    trainer = GRPOTrainer(
        model="Qwen/Qwen2-0.5B-Instruct",
        reward_funcs=reward_func,
        train_dataset=dataset,
    )

    trainer.train()
    ```

    Args:
        model (`Union[str, PreTrainedModel]`):
            Model to be trained. Can be either:

            - A string, being the *model id* of a pretrained model hosted inside a model repo on huggingface.co, or
              a path to a *directory* containing model weights saved using
              [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is
              loaded using [`~transformers.AutoModelForCausalLM.from_pretrained`] with the keywork arguments
              in `args.model_init_kwargs`.
            - A [`~transformers.PreTrainedModel`] object. Only causal language models are supported.
        reward_funcs (`Union[RewardFunc, list[RewardFunc]]`):
            Reward functions to be used for computing the rewards. To compute the rewards, we call all the reward
            functions with the prompts and completions and sum the rewards. Can be either:

            - A single reward function, such as:
                - A string: The *model ID* of a pretrained model hosted inside a model repo on huggingface.co, or a
                path to a *directory* containing model weights saved using
                [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is loaded
                using [`~transformers.AutoModelForSequenceClassification.from_pretrained`] with `num_labels=1` and the
                keyword arguments in `args.model_init_kwargs`.
                - A [`~transformers.PreTrainedModel`] object: Only sequence classification models are supported.
                - A custom reward function: The function is provided with the prompts and the generated completions,
                  plus any additional columns in the dataset. It should return a list of rewards. For more details, see
                  [Using a custom reward function](#using-a-custom-reward-function).
            - A list of reward functions, where each item can independently be any of the above types. Mixing different
            types within the list (e.g., a string model ID and a custom reward function) is allowed.
        args ([`GRPOConfig`], *optional*, defaults to `None`):
            Configuration for this trainer. If `None`, a default configuration is used.
        train_dataset ([`~datasets.Dataset`] or [`~datasets.IterableDataset`]):
            Dataset to use for training. It must include a column `"prompt"`. Any additional columns in the dataset is
            ignored. The format of the samples can be either:

            - [Standard](dataset_formats#standard): Each sample contains plain text.
            - [Conversational](dataset_formats#conversational): Each sample contains structured messages (e.g., role
              and content).
        eval_dataset ([`~datasets.Dataset`], [`~datasets.IterableDataset`] or `dict[str, Union[Dataset, IterableDataset]]`):
            Dataset to use for evaluation. It must meet the same requirements as `train_dataset`.
        processing_class ([`~transformers.PreTrainedTokenizerBase`], *optional*, defaults to `None`):
            Processing class used to process the data. The padding side must be set to "left". If `None`, the
            processing class is loaded from the model's name with [`~transformers.AutoTokenizer.from_pretrained`].
        reward_processing_classes (`Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]`, *optional*, defaults to `None`):
            Processing classes corresponding to the reward functions specified in `reward_funcs`. Can be either:

            - A single processing class: Used when `reward_funcs` contains only one reward function.
            - A list of processing classes: Must match the order and length of the reward functions in `reward_funcs`.
            If set to `None`, or if an element of the list corresponding to a [`~transformers.PreTrainedModel`] is
            `None`, the tokenizer for the model is automatically loaded using [`~transformers.AutoTokenizer.from_pretrained`].
            For elements in `reward_funcs` that are custom reward functions (not [`~transformers.PreTrainedModel`]),
            the corresponding entries in `reward_processing_classes` are ignored.
        callbacks (list of [`~transformers.TrainerCallback`], *optional*, defaults to `None`):
            List of callbacks to customize the training loop. Will add those to the list of default callbacks
            detailed in [here](https://huggingface.co/docs/transformers/main_classes/callback).

            If you want to remove one of the default callbacks used, use the [`~transformers.Trainer.remove_callback`]
            method.
        optimizers (`tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]`, *optional*, defaults to `(None, None)`):
            A tuple containing the optimizer and the scheduler to use. Will default to an instance of [`AdamW`] on your
            model and a scheduler given by [`get_linear_schedule_with_warmup`] controlled by `args`.
        peft_config ([`~peft.PeftConfig`], *optional*, defaults to `None`):
            PEFT configuration used to wrap the model. If `None`, the model is not wrapped.
    """

    _tag_names = ["trl", "grpo"]

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        base_model: str,
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: GRPOConfig = None,

        #* sample
        add_gt: bool = False,
        dynamic_sampling: bool = False,
        beam_search: bool = False,
        length_penalty: float = 0.0,
        #* eval
        test_during_training: bool = True,
        test_beam: int = 20,
        vanilla_beam_search: bool = False,
        grouped_vanilla_beam_search: bool = False,
        beam_group_sizes: Optional[tuple[int, int, int]] = None,
        beam_group_multiplier: int = 1,

        #*loss
        dapo: bool = False,
        gspo: bool = False,

        #* others
        info_file: str = None,
        bm25_file: Optional[str] = None,
        # logits_processor: Optional[LogitsProcessor] = None,
        prompt2history: dict[str, str] = None,
        history2target: dict[str, str] = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
        peft_config: Optional["PeftConfig"] = None,
    ):
        # Args
        if args is None:
            model_name = model if isinstance(model, str) else model.config._name_or_path
            model_name = model_name.split("/")[-1]
            args = GRPOConfig(f"{model_name}-GRPO")

        # Models
        # Trained model
        self.base_model = base_model
        self.bm25_file = bm25_file
        model_init_kwargs = args.model_init_kwargs or {}
        if isinstance(model, str):
            model_id = model
            torch_dtype = model_init_kwargs.get("torch_dtype")
            if isinstance(torch_dtype, torch.dtype) or torch_dtype == "auto" or torch_dtype is None:
                pass  # torch_dtype is already a torch.dtype or "auto" or None
            elif isinstance(torch_dtype, str):  # it's a str, but not "auto"
                torch_dtype = getattr(torch, torch_dtype)
                model_init_kwargs["torch_dtype"] = torch_dtype
            else:
                raise ValueError(
                    "Invalid `torch_dtype` passed to `GRPOConfig`. Expected either 'auto' or a string representing "
                    f"a `torch.dtype` (e.g., 'float32'), but got {torch_dtype}."
                )
            # Disable caching if gradient checkpointing is enabled (not supported)
            model_init_kwargs["use_cache"] = (
                False if args.gradient_checkpointing else model_init_kwargs.get("use_cache")
            )
            model = AutoModelForCausalLM.from_pretrained(model, **model_init_kwargs)
        else:
            model_id = model.config._name_or_path
            if args.model_init_kwargs is not None:
                raise ValueError(
                    "You passed `model_init_kwargs` to the `GRPOConfig`, but your model is already instantiated. "
                    "This argument can only be used when the `model` argument is a string."
                )

        if peft_config is not None:
            model = get_peft_model(model, peft_config)

        # Reference model
        if is_deepspeed_zero3_enabled():
            self.ref_model = AutoModelForCausalLM.from_pretrained(model_id, **model_init_kwargs)
        elif not is_peft_model(model):
            # If PEFT configuration is not provided, create a reference model based on the initial model.
            self.ref_model = create_reference_model(model)
        else:
            # If PEFT is used, the reference model is not needed since the adapter can be disabled
            # to revert to the initial model.
            self.ref_model = None

        # Processing class
        if processing_class is None:
            processing_class = AutoTokenizer.from_pretrained(self.base_model, padding_side="left")
            processing_class.pad_token = processing_class.eos_token


        # Reward functions
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        for i, reward_func in enumerate(reward_funcs):
            if isinstance(reward_func, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(
                    reward_func, num_labels=1, **model_init_kwargs
                )
        self.reward_funcs = reward_funcs

        # Reward weights
        if args.reward_weights is not None:
            if len(args.reward_weights) != len(reward_funcs):
                raise ValueError(
                    f"Number of reward weights ({len(args.reward_weights)}) must match number of reward "
                    f"functions ({len(reward_funcs)})"
                )
            self.reward_weights = torch.tensor(args.reward_weights, dtype=torch.float32)
        else:
            self.reward_weights = torch.ones(len(reward_funcs), dtype=torch.float32)

        # Reward processing class
        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        else:
            if len(reward_processing_classes) != len(reward_funcs):
                raise ValueError("The number of reward processing classes must match the number of reward functions.")

        for i, (reward_processing_class, reward_func) in enumerate(zip(reward_processing_classes, reward_funcs)):
            if isinstance(reward_func, PreTrainedModel):
                if reward_processing_class is None:
                    reward_processing_class = AutoTokenizer.from_pretrained(reward_func.config._name_or_path)
                if reward_processing_class.pad_token_id is None:
                    reward_processing_class.pad_token = reward_processing_class.eos_token
                # The reward model computes the reward for the latest non-padded token in the input sequence.
                # So it's important to set the pad token ID to the padding token ID of the processing class.
                reward_func.config.pad_token_id = reward_processing_class.pad_token_id
                reward_processing_classes[i] = reward_processing_class
        self.reward_processing_classes = reward_processing_classes

        # Data collator
        def data_collator(features):  # No data collation is needed in GRPO
            return features

        # Training arguments
        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length  # = |o_i| in the GRPO paper
        print(f"max_completion_length: {self.max_completion_length}")
        self.num_generations = args.num_generations  # = G in the GRPO paper 
        self.use_vllm = args.use_vllm

        self.beta = args.beta
        

        # The trainer estimates the number of FLOPs (floating-point operations) using the number of elements in the
        # input tensor associated with the key "input_ids". However, in GRPO, the sampled data does not include the
        # "input_ids" key. Instead, the available keys is "prompt". As a result, the trainer issues the warning:
        # "Could not estimate the number of tokens of the input, floating-point operations will not be computed." To
        # suppress this warning, we set the "estimate_tokens" key in the model's "warnings_issued" dictionary to True.
        # This acts as a flag to indicate that the warning has already been issued.
        model.warnings_issued["estimate_tokens"] = True

        # Initialize the metrics
        self._metrics = defaultdict(list)   
        self.log_completions = args.log_completions

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )

        self.prompt2history = prompt2history
        self.history2target = history2target
        self.add_gt = add_gt
        self.beam_search = beam_search
        self.grouped_hash_dicts = None
        self.beam_group_sizes = None
        self._grouped_forced = False
        self._forced_group_name = None
        self.info_file = info_file
        self.temperature = args.temperature
        self.length_penalty = length_penalty
        self.test_during_training = test_during_training
        self.test_beam = test_beam
        self.dynamic_sampling = dynamic_sampling
        self.dapo = dapo
        self.gspo = gspo
        self.vanilla_beam_search = vanilla_beam_search
        self.grouped_vanilla_beam_search = grouped_vanilla_beam_search
        self.beam_group_sizes_override = beam_group_sizes
        self.beam_group_multiplier = max(1, beam_group_multiplier)
        # self.logits_processor = logits_processor

        # Check if the per_device_train/eval_batch_size * num processes can be divided by the number of generations
        num_processes = self.accelerator.num_processes
        global_batch_size = args.per_device_train_batch_size * num_processes
        possible_values = [n_gen for n_gen in range(2, global_batch_size + 1) if (global_batch_size) % n_gen == 0]
        if self.num_generations not in possible_values:
            raise ValueError(
                f"The global train batch size ({num_processes} x {args.per_device_train_batch_size}) must be evenly "
                f"divisible by the number of generations per prompt ({self.num_generations}). Given the current train "
                f"batch size, the valid values for the number of generations are: {possible_values}."
            )
        if self.args.eval_strategy != "no":
            global_batch_size = args.per_device_eval_batch_size * num_processes
            possible_values = [n_gen for n_gen in range(2, global_batch_size + 1) if (global_batch_size) % n_gen == 0]
            if self.num_generations not in possible_values:
                raise ValueError(
                    f"The global eval batch size ({num_processes} x {args.per_device_eval_batch_size}) must be evenly "
                    f"divisible by the number of generations per prompt ({self.num_generations}). Given the current "
                    f"eval batch size, the valid values for the number of generations are: {possible_values}."
                )

        # Ensure each process receives a unique seed to prevent duplicate completions when generating with
        # transformers if num_generations exceeds per_device_train_batch_size. We could skip it if we use vLLM, but
        # it's safer to set it in all cases.
        set_seed(args.seed, device_specific=True)

        if self.use_vllm:
            if not is_vllm_available():
                raise ImportError(
                    "vLLM is not available and `use_vllm` is set to True. Please install vLLM with "
                    "`pip install vllm` to use it."
                )

            if self.accelerator.is_main_process:
                vllm_device = self.args.vllm_device
                if vllm_device == "auto":
                    if torch.cuda.device_count() == 1:
                        vllm_device = "cuda:0"  # particular case when training with onyl 1 GPU: share it
                    else:
                        vllm_device = f"cuda:{self.accelerator.num_processes}"  # take the next GPU idx
                # Check that the requested device is available
                if vllm_device.split(":")[0] == "cuda" and int(vllm_device.split(":")[1]) >= torch.cuda.device_count():
                    raise ValueError(
                        f"The requested device for vllm ({vllm_device}) is not available. You are likely using vLLM "
                        "without restricting the number of GPUs for training. Set the `--num_processes` argument to a "
                        "value lower than the number of GPUs available on your machine—typically, reducing it by one "
                        f"is sufficient. In your case: `--num_processes {torch.cuda.device_count() - 1}`."
                    )
                # Check that the requested device is not also used for training
                if vllm_device in {f"cuda:{idx}" for idx in range(self.accelerator.num_processes)}:
                    warnings.warn(
                        f"The requested device {vllm_device} is also being used for training. For higher throughput "
                        "and to avoid out-of-memory errors, it is recommended to use a dedicated device for vLLM. "
                        "If this is intentional, you may ignore this warning but should adjust "
                        "`vllm_gpu_memory_utilization` accordingly."
                    )
                # vLLM is not compatible with accelerate. So we need to patch it to make sure we can (1) place the vLLM
                # model on the desired device (world_size_patch) and (2) avoid a test that is not designed for our
                # setting (profiling_patch).
                world_size_patch = patch("torch.distributed.get_world_size", return_value=1)
                profiling_patch = patch(
                    "vllm.worker.worker.Worker._assert_memory_footprint_increased_during_profiling", return_value=None
                )
                with world_size_patch, profiling_patch:
                    self.llm = LLM(
                        model=model.name_or_path,
                        device=vllm_device,
                        gpu_memory_utilization=self.args.vllm_gpu_memory_utilization,
                        dtype=self.args.vllm_dtype,
                        # Automatic Prefix Caching caches the KV cache of existing queries, so that a new query can
                        # directly reuse the KV cache if it shares the same prefix with one of the existing queries.
                        # This is particularly useful here because we generate completions from the same prompts.
                        enable_prefix_caching=True,
                        max_model_len=self.args.vllm_max_model_len,
                    )
                self.sampling_params = SamplingParams(
                    temperature=args.temperature,
                    max_tokens=self.max_completion_length,
                )

            self._last_loaded_step = 0  # tag to avoid useless loading during grad accumulation

            # When using vLLM, the main process is responsible for loading the model weights. This can cause process
            # desynchronization and seems to lead to DeepSpeed hanging during initialization. To prevent this, we
            # synchronize all processes after vLLM has been fully initialized.
            self.accelerator.wait_for_everyone()
        else:
            if self.beam_search:
                 #* temperature 默认为 1.0
                print(f"self.temperature: {self.temperature}")
                self.generation_config = GenerationConfig(
                    max_new_tokens=self.max_completion_length,
                    length_penalty=self.length_penalty,
                    num_beams=self.num_generations,
                    num_return_sequences=self.num_generations,
                    pad_token_id=processing_class.pad_token_id,
                    eos_token_id=processing_class.eos_token_id,
                    do_sample=False,
                )
            else:
                self.generation_config = GenerationConfig(
                    max_new_tokens=self.max_completion_length,
                    length_penalty=self.length_penalty,
                    do_sample=True,
                    temperature=args.temperature,
                    pad_token_id=processing_class.pad_token_id,
                    eos_token_id=processing_class.eos_token_id,
                )

        # Gradient accumulation requires scaled loss. Normally, loss scaling in the parent class depends on whether the
        # model accepts loss-related kwargs. Since we compute our own loss, this check is irrelevant. We set
        # self.model_accepts_loss_kwargs to False to enable scaling.
        self.model_accepts_loss_kwargs = False

        # Add tags to the model
        self.model.add_model_tags(self._tag_names)

        if self.ref_model is not None:
            if self.is_deepspeed_enabled:
                self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)

        if args.sync_ref_model:
            # print("Sync Begin")
            self.add_callback(SyncRefModelCallback(ref_model=self.ref_model, accelerator=self.accelerator))

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                self.reward_funcs[i] = self.accelerator.prepare_model(reward_func, evaluation_mode=True)

        tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        if self.base_model.lower().find("gpt2") > -1:
            prefix_index = 4
        else:
            prefix_index = 3

        if self.bm25_file:
            category_keywords, brand_keywords, word_keywords = self._load_grouped_keywords(self.bm25_file)
            self.grouped_hash_dicts = {
                "category": self._build_hash_dict_from_keywords(category_keywords, tokenizer, prefix_index),
                "brand": self._build_hash_dict_from_keywords(brand_keywords, tokenizer, prefix_index),
                "word": self._build_hash_dict_from_keywords(word_keywords, tokenizer, prefix_index),
            }
            self.hash_dict = self._merge_hash_dicts(self.grouped_hash_dicts)
            if self.beam_group_sizes_override:
                self.beam_group_sizes = self.beam_group_sizes_override
            else:
                n_cat = self.num_generations // 4
                n_brand = self.num_generations // 4
                n_word = self.num_generations - n_cat - n_brand
                self.beam_group_sizes = (n_cat, n_brand, n_word)
        else:
            with open(self.info_file, "r") as f:
                info = f.readlines()
            semantic_ids = [line.split("\t")[0].strip() for line in info]
            self.hash_dict = self._build_hash_dict_from_keywords(semantic_ids, tokenizer, prefix_index)

        self.test_generation_config = GenerationConfig(max_new_tokens=self.max_completion_length,
                                                            length_penalty=self.length_penalty,
                                                            num_beams=self.test_beam,
                                                            num_return_sequences=self.test_beam,
                                                            do_sample=False,
                                                            pad_token_id=self.processing_class.pad_token_id,
                                                            eos_token_id=self.processing_class.eos_token_id,)

    def get_hash(self, x):
            x = [str(_) for _ in x]
            return '-'.join(x)

    def _load_grouped_keywords(self, bm25_file: str):
        with open(bm25_file, "r") as f:
            data = json.load(f)
        category_keywords = set()
        brand_keywords = set()
        word_keywords = set()
        for entry in data:
            for w in entry.get("words", []) or []:
                kw = str(w.get("word", "")).strip()
                if kw:
                    word_keywords.add(kw)
            brand = entry.get("brand")
            if isinstance(brand, dict):
                kw = str(brand.get("word", "")).strip()
                if kw:
                    brand_keywords.add(kw)
            category = entry.get("category")
            if isinstance(category, dict):
                kw = str(category.get("word", "")).strip()
                if kw:
                    category_keywords.add(kw)
        return sorted(category_keywords), sorted(brand_keywords), sorted(word_keywords)

    def _build_hash_dict_from_keywords(self, keywords, tokenizer, prefix_index):
        hash_dict = {}
        eos_id = tokenizer.eos_token_id
        for kw in keywords:
            kw = str(kw).strip()
            if not kw:
                continue
            text = f"### Response:\n{kw}\n"
            ids = tokenizer(text).input_ids
            if self.base_model.lower().find("llama") > -1 and ids and ids[0] == tokenizer.bos_token_id:
                ids = ids[1:]
            if eos_id is not None:
                while ids and ids[-1] == eos_id:
                    ids = ids[:-1]
            ids = list(ids)
            if eos_id is not None:
                ids.append(eos_id)
            for i in range(prefix_index, len(ids)):
                if i == prefix_index:
                    hash_number = self.get_hash(ids[:i])
                else:
                    hash_number = self.get_hash(ids[prefix_index:i])
                if hash_number not in hash_dict:
                    hash_dict[hash_number] = set()
                hash_dict[hash_number].add(ids[i])
        for key in list(hash_dict.keys()):
            hash_dict[key] = list(hash_dict[key])
        return hash_dict

    def _merge_hash_dicts(self, grouped_hash_dicts):
        merged = {}
        for _, group_dict in grouped_hash_dicts.items():
            for key, vals in group_dict.items():
                if key not in merged:
                    merged[key] = set()
                merged[key].update(vals)
        for key in list(merged.keys()):
            merged[key] = list(merged[key])
        return merged

    def _beam_group_for_index(self, beam_idx: int) -> str:
        if not self.beam_group_sizes:
            return "word"
        n_cat, n_brand, _ = self.beam_group_sizes
        if beam_idx < n_cat:
            return "category"
        if beam_idx < n_cat + n_brand:
            return "brand"
        return "word"

    def _beam_group_specs(self):
        if not self.beam_group_sizes:
            return [("word", self.num_generations)]
        n_cat, n_brand, n_word = self.beam_group_sizes
        return [("category", n_cat), ("brand", n_brand), ("word", n_word)]

    def _sequence_key(self, seq: torch.Tensor, pad_id: int, eos_id: Optional[int]) -> tuple:
        seq_list = seq.tolist()
        if eos_id is not None and eos_id in seq_list:
            seq_list = seq_list[: seq_list.index(eos_id) + 1]
        if pad_id is not None:
            seq_list = [t for t in seq_list if t != pad_id]
        return tuple(seq_list)

    def _select_unique_sequences(
        self, seqs: torch.Tensor, desired: int, pad_id: int, eos_id: Optional[int]
    ) -> torch.Tensor:
        selected = []
        seen = set()
        for seq in seqs:
            key = self._sequence_key(seq, pad_id, eos_id)
            if key in seen:
                continue
            selected.append(seq)
            seen.add(key)
            if len(selected) == desired:
                break
        if len(selected) < desired:
            for seq in seqs:
                if len(selected) == desired:
                    break
                selected.append(seq)
        return torch.stack(selected, dim=0)

    def _allowed_tokens_for_group(self, group: str, hash_key):
        hash_number = self.get_hash(hash_key)
        if self.grouped_hash_dicts and group in self.grouped_hash_dicts:
            return self.grouped_hash_dicts[group].get(hash_number, [])
        return self.hash_dict.get(hash_number, [])

    def prefix_allowed_tokens_fn(self, batch_id, input_ids):
        hash_number = self.get_hash(input_ids)
        if self.grouped_hash_dicts and self._forced_group_name:
            return self.grouped_hash_dicts.get(self._forced_group_name, {}).get(hash_number, [])
        if self.grouped_hash_dicts and self._grouped_forced:
            beam_pos = batch_id % self.num_generations
            group = self._beam_group_for_index(beam_pos)
            return self.grouped_hash_dicts.get(group, {}).get(hash_number, [])
        if hash_number in self.hash_dict:
            return self.hash_dict[hash_number]
        return []
    
    def _set_signature_columns_if_needed(self):
        # If `self.args.remove_unused_columns` is True, non-signature columns are removed.
        # By default, this method sets `self._signature_columns` to the model's expected inputs.
        # In GRPOTrainer, we preprocess data, so using the model's signature columns doesn't work.
        # Instead, we set them to the columns expected by the `training_step` method, hence the override.
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]

    # def _get_train_sampler(self,  *args, **kwargs) -> Sampler:
    #     # Returns a sampler that ensures each prompt is repeated across multiple processes. This guarantees that
    #     # identical prompts are distributed to different GPUs, allowing rewards to be computed and normalized correctly
    #     # within each prompt group. Using the same seed across processes ensures consistent prompt assignment,
    #     # preventing discrepancies in group formation.
    #     sampler = super()._get_train_sampler(*args, **kwargs)
    #     return RepeatRandomSampler(self.train_dataset, self.num_generations, seed=self.args.seed)
    
    def _get_train_sampler(self, train_dataset=None) -> Sampler:
        # Returns a sampler that ensures each prompt is repeated across multiple processes. This guarantees that
        # identical prompts are distributed to different GPUs, allowing rewards to be computed and normalized correctly
        # within each prompt group. Using the same seed across processes ensures consistent prompt assignment,
        # preventing discrepancies in group formation.
        if train_dataset is None:
            train_dataset = self.train_dataset
        return RepeatRandomSampler(self.train_dataset, self.num_generations, seed=self.args.seed)

    def _get_eval_sampler(self, eval_dataset) -> Sampler:
        # Returns a sampler that ensures each prompt is repeated across multiple processes. This guarantees that
        # identical prompts are distributed to different GPUs, allowing rewards to be computed and normalized correctly
        # within each prompt group. Using the same seed across processes ensures consistent prompt assignment,
        # preventing discrepancies in group formation.
        return RepeatRandomSampler(eval_dataset, self.num_generations, seed=self.args.seed)

    # Get the per-token log probabilities for the completions for the model and the reference model
    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep):
        # We add 1 to `logits_to_keep` because the last logits of the sequence is later excluded
        logits = model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=logits_to_keep + 1).logits
        logits = logits[:, :-1, :]  # (B, L-1, V), exclude the last logit: it corresponds to the next token pred

        input_ids = input_ids[:, -logits_to_keep:]
        # For transformers<=4.48, logits_to_keep argument isn't supported, so here we drop logits ourselves.
        # See https://github.com/huggingface/trl/issues/2770
        logits = logits[:, -logits_to_keep:]
        return selective_log_softmax(logits, input_ids)  #  compute logprobs for the input tokens

    def _move_model_to_vllm(self):
        with unwrap_model_for_generation(
            self.model, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
        ) as unwrapped_model:
            if is_compiled_module(unwrapped_model):
                unwrapped_model = unwrapped_model._orig_mod
            if is_peft_model(unwrapped_model):
                unwrapped_model.merge_adapter()
                state_dict = unwrapped_model.state_dict()
                unwrapped_model.unmerge_adapter()
                # Remove base_model and base_layer prefixes
                state_dict = {
                    k.removeprefix("base_model.model.").replace(".base_layer", ""): v for k, v in state_dict.items()
                }
                # Remove values with adapter prefix (example: "_lora")
                state_dict = {k: v for k, v in state_dict.items() if unwrapped_model.prefix not in k}
                # When module to save, remove its prefix and discard the original module
                state_dict = {
                    k.replace("modules_to_save.default.", ""): v
                    for k, v in state_dict.items()
                    if "original_module" not in k
                }
            else:
                state_dict = unwrapped_model.state_dict()
        if self.accelerator.is_main_process:
            llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
            llm_model.load_weights(state_dict.items())
    def _prepare_inputs(self, inputs: dict[str, Union[torch.Tensor, Any]]) -> dict[str, Union[torch.Tensor, Any]]:
        device = self.accelerator.device
        prompts = [x["prompt"] for x in inputs]

        if self.add_gt or self.test_during_training or self.dynamic_sampling:
            histories = [self.prompt2history[x["prompt"]] for x in inputs]
            targets = [self.history2target[x] for x in histories]
            # print(f"targets: {targets}")
            num_categories = len(set(targets)) 
        # target_ids = self.processing_class(targets, return_tensors="pt", padding=True, padding_side="left")["input_ids"]
        # target_ids = target_ids.to(device)
        
        prompts_text = [maybe_apply_chat_template(example, self.processing_class)["prompt"] for example in inputs]
        prompt_inputs = self.processing_class(
            prompts_text, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False
        )
        prompt_inputs = {k: v.to(device) for k, v in prompt_inputs.items()}
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]

        
        if self.max_prompt_length is not None:
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_mask = prompt_mask[:, -self.max_prompt_length :]

        ccc = ConstrainedLogitsProcessor(
                # guidance_scale=1.0,
                # cf_logits=None,
                prefix_allowed_tokens_fn=self.prefix_allowed_tokens_fn,
                # cf_dict=sasrec_dict,
                # unconditional_ids=None,
                num_beams=self.num_generations if self.beam_search else 1,
                base_model=self.base_model,
                eos_token_id=self.processing_class.eos_token_id,
            )
        self.logits_processor = LogitsProcessorList([TemperatureLogitsWarper(temperature=self.temperature), ccc])
        self.test_lp_list = LogitsProcessorList([ccc])

        # Generate completions using either vLLM or regular generation
        if self.args.use_vllm:
            # First, have main process load weights if needed
            if self.state.global_step != self._last_loaded_step:
                self._move_model_to_vllm()
                self._last_loaded_step = self.state.global_step

            # Generate completions using vLLM: gather all prompts and use them in a single call in the main process
            all_prompts_text = gather_object(prompts_text)
            if self.accelerator.is_main_process:
                outputs = self.llm.generate(all_prompts_text, sampling_params=self.sampling_params, use_tqdm=False)
                completion_ids = [out.token_ids for completions in outputs for out in completions.outputs]
            else:
                completion_ids = [None] * len(all_prompts_text)
            # Broadcast the completions from the main process to all processes, ensuring each process receives its
            # corresponding slice.
            completion_ids = broadcast_object_list(completion_ids, from_process=0)
            process_slice = slice(
                self.accelerator.process_index * len(prompts),
                (self.accelerator.process_index + 1) * len(prompts),
            )
            completion_ids = completion_ids[process_slice]

            # Pad the completions, and concatenate them with the prompts
            completion_ids = [torch.tensor(ids, device=device) for ids in completion_ids]
            completion_ids = pad(completion_ids, padding_value=self.processing_class.pad_token_id)
            prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        else:
            # Regular generation path
            with unwrap_model_for_generation(self.model, self.accelerator) as unwrapped_model:
                topk = [3, 5, 10, 20]
                ndcg = [0 , 0, 0, 0]
                hr = [0, 0, 0, 0]

                if self.test_during_training:
                    dedup_prompt = []
                    dedup_mask = []
                    dedup_target = []

                    for i in range(len(prompt_ids)):
                        if i % self.num_generations == 0:
                            dedup_prompt.append(prompt_ids[i])
                            dedup_mask.append(prompt_mask[i])
                            dedup_target.append(targets[i])
                    
                    dedup_prompt_ids = torch.stack(dedup_prompt).to(device)
                    dedup_prompt_mask = torch.stack(dedup_mask).to(device)
                    # print(f"dedup_prompt_ids: {dedup_prompt_ids.shape}")
                
                    # print(f"test_beam: {self.test_beam}")
                    with torch.no_grad():
                        test_completion_ids = unwrapped_model.generate(
                            dedup_prompt_ids, attention_mask=dedup_prompt_mask, generation_config=self.test_generation_config,
                            logits_processor=self.test_lp_list,
                        )
                    
                    # print(f"test_completion_ids: {test_completion_ids.shape}")
                    if self.base_model.lower().find("llama")>-1:
                        test_completions = self.processing_class.batch_decode(test_completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    else:
                        test_completions = self.processing_class.batch_decode(test_completion_ids, skip_special_tokens=True)
                    test_completions = [_.split("Response:\n")[-1] for _ in test_completions]
                    test_comp_lis = [test_completions[i:i+self.test_beam] for i in range(0, len(test_completions), self.test_beam)]
                    for i, comp_lis in enumerate(test_comp_lis):
                        target = dedup_target[i]
                        for j in range(len(comp_lis)):
                            if comp_lis[j].strip("\n\"") == target.strip("\n\""):
                                for index, k in enumerate(topk):
                                    if j < k:
                                        hr[index] += 1
                                        ndcg[index] += 1 / math.log2(j+2) 
                                break
                    hr = [elm/len(dedup_target) for elm in hr]
                    ndcg = [elm/len(dedup_target) for elm in ndcg]

               

                if self.beam_search:
                    dedup_prompt = []
                    dedup_mask = []
                    for i in range(len(prompt_ids)):
                        if i % self.num_generations == 0:
                            dedup_prompt.append(prompt_ids[i])
                            dedup_mask.append(prompt_mask[i])
                    dedup_prompt_ids = torch.stack(dedup_prompt).to(device)
                    dedup_prompt_mask = torch.stack(dedup_mask).to(device)
                    if self.grouped_vanilla_beam_search and self.grouped_hash_dicts:
                        group_specs = self._beam_group_specs()
                        group_outputs = []
                        for group_name, group_size in group_specs:
                            if group_size <= 0:
                                continue
                            internal_beams = group_size * self.beam_group_multiplier
                            group_config = GenerationConfig(
                                max_new_tokens=self.max_completion_length,
                                length_penalty=self.length_penalty,
                                num_beams=internal_beams,
                                num_return_sequences=internal_beams,
                                do_sample=False,
                                pad_token_id=self.processing_class.pad_token_id,
                                eos_token_id=self.processing_class.eos_token_id,
                            )
                            group_lp = LogitsProcessorList([
                                ConstrainedLogitsProcessor(
                                    prefix_allowed_tokens_fn=self.prefix_allowed_tokens_fn,
                                    num_beams=internal_beams,
                                    base_model=self.base_model,
                                    eos_token_id=self.processing_class.eos_token_id,
                                )
                            ])
                            self._forced_group_name = group_name
                            try:
                                group_ids = unwrapped_model.generate(
                                    dedup_prompt_ids,
                                    attention_mask=dedup_prompt_mask,
                                    generation_config=group_config,
                                    logits_processor=group_lp,
                                )
                            finally:
                                self._forced_group_name = None
                            group_outputs.append((group_name, group_size, group_ids))
                        grouped_per_sample = [
                            ids.view(dedup_prompt_ids.size(0), -1, ids.size(-1)) for _, _, ids in group_outputs
                        ]
                        combined = []
                        for s in range(dedup_prompt_ids.size(0)):
                            beams = []
                            for g, (_, group_size, _) in enumerate(group_outputs):
                                deduped = self._select_unique_sequences(
                                    grouped_per_sample[g][s],
                                    group_size,
                                    self.processing_class.pad_token_id,
                                    self.processing_class.eos_token_id,
                                )
                                beams.append(deduped)
                            max_len = max(b.shape[1] for b in beams)
                            if max_len:
                                padded = []
                                for b in beams:
                                    if b.shape[1] == max_len:
                                        padded.append(b)
                                    else:
                                        pad_len = max_len - b.shape[1]
                                        padded.append(
                                            torch.nn.functional.pad(
                                                b,
                                                (0, pad_len),
                                                value=self.processing_class.pad_token_id,
                                            )
                                        )
                                beams = padded
                            combined.append(torch.cat(beams, dim=0))
                        prompt_completion_ids = torch.cat(combined, dim=0)
                    elif self.vanilla_beam_search or self.grouped_hash_dicts is None:
                        prompt_completion_ids = unwrapped_model.generate(
                            dedup_prompt_ids,
                            attention_mask=dedup_prompt_mask,
                            generation_config=self.generation_config,
                            logits_processor=self.logits_processor,
                        )
                    else:
                        with torch.no_grad():
                            first_logits = unwrapped_model(
                                dedup_prompt_ids, attention_mask=dedup_prompt_mask
                            ).logits[:, -1, :]
                        first_log_probs = torch.nn.functional.log_softmax(first_logits, dim=-1)
                        prefix_index = 4 if self.base_model.lower().find("gpt2") > -1 else 3
                        group_specs = self._beam_group_specs()
                        first_tokens = []
                        for i in range(dedup_prompt_ids.size(0)):
                            hash_key = dedup_prompt_ids[i, -prefix_index:].tolist()
                            prompt_first_tokens = []
                            for group_name, group_size in group_specs:
                                if group_size <= 0:
                                    continue
                                allowed = self._allowed_tokens_for_group(group_name, hash_key)
                                if self.processing_class.eos_token_id is not None:
                                    allowed = [t for t in allowed if t != self.processing_class.eos_token_id]
                                if len(allowed) < group_size:
                                    raise ValueError(
                                        f"Not enough allowed root tokens to initialize {group_size} {group_name} beams: "
                                        f"got {len(allowed)}."
                                    )
                                allowed_scores = first_log_probs[i, torch.tensor(allowed, device=device)]
                                topk_idx = torch.topk(allowed_scores, k=group_size).indices.tolist()
                                prompt_first_tokens.extend([allowed[j] for j in topk_idx])
                            if len(prompt_first_tokens) != self.num_generations:
                                raise ValueError(
                                    f"Expected {self.num_generations} first tokens, got {len(prompt_first_tokens)}."
                                )
                            first_tokens.extend(prompt_first_tokens)

                        prompt_ids_rep = dedup_prompt_ids.repeat_interleave(self.num_generations, dim=0)
                        prompt_mask_rep = dedup_prompt_mask.repeat_interleave(self.num_generations, dim=0)
                        first_tokens_tensor = torch.tensor(first_tokens, device=device).unsqueeze(1)
                        prompt_ids_with_first = torch.cat([prompt_ids_rep, first_tokens_tensor], dim=1)
                        prompt_mask_with_first = torch.cat(
                            [prompt_mask_rep, torch.ones_like(first_tokens_tensor)], dim=1
                        )

                        if self.max_completion_length > 1:
                            greedy_config = GenerationConfig(
                                max_new_tokens=self.max_completion_length - 1,
                                length_penalty=self.length_penalty,
                                do_sample=False,
                                num_beams=1,
                                num_return_sequences=1,
                                pad_token_id=self.processing_class.pad_token_id,
                                eos_token_id=self.processing_class.eos_token_id,
                            )
                            greedy_lp = LogitsProcessorList([
                                ConstrainedLogitsProcessor(
                                    prefix_allowed_tokens_fn=self.prefix_allowed_tokens_fn,
                                    num_beams=1,
                                    base_model=self.base_model,
                                    eos_token_id=self.processing_class.eos_token_id,
                                    start_count=1,
                                )
                            ])
                            self._grouped_forced = self.grouped_hash_dicts is not None
                            try:
                                prompt_completion_ids = unwrapped_model.generate(
                                    prompt_ids_with_first,
                                    attention_mask=prompt_mask_with_first,
                                    generation_config=greedy_config,
                                    logits_processor=greedy_lp,
                                )
                            finally:
                                self._grouped_forced = False
                        else:
                            prompt_completion_ids = prompt_ids_with_first
                else:
                    if self.dynamic_sampling:
                        lis1 = []
                        lis2 = []
                        extended_targets = []
                        for i in range(0, len(prompt_ids), self.num_generations):
                            lis1.extend([prompt_ids[i]]*int(1.5*self.num_generations))
                            lis2.extend([prompt_mask[i]]*int(1.5*self.num_generations))
                            extended_targets.extend([targets[i]]*int(1.5*self.num_generations))
                        extended_prompt_ids = torch.stack(lis1).to(device)
                        extended_prompt_mask = torch.stack(lis2).to(device)
                        # print(f"extended_prompt_ids: {extended_prompt_ids.shape}")
                        # print(f"extended_prompt_mask: {extended_prompt_mask.shape}")
                        prompt_completion_ids = unwrapped_model.generate(
                            extended_prompt_ids, attention_mask=extended_prompt_mask, generation_config=self.generation_config,
                            logits_processor=self.logits_processor,
                        )
                        prompt_length = prompt_ids.size(1)
                        extended_completion_ids = prompt_completion_ids[:, prompt_length:]
                        if self.base_model.lower().find("llama")>-1:
                            extended_completions_text = self.processing_class.batch_decode(extended_completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                        else:
                            extended_completions_text = self.processing_class.batch_decode(extended_completion_ids, skip_special_tokens=True)
                        # print(f"extended_completions_text: {extended_completions_text}")

                        def select_completion(completions, target):
                            from collections import Counter
                            selected = []
                            completion_times = Counter(completions)
                            completion_times = dict(sorted(completion_times.items(), key=lambda x: x[1], reverse=True))
                            if target in completions:
                                selected.extend([target]*min(completion_times[target], self.num_generations))
                            if len(selected) == self.num_generations:
                                return selected
                            for item in completion_times:
                                if item != target and completion_times[item] > 0:
                                    selected.append(item)
                                    completion_times[item] -= 1
                                    if len(selected) == self.num_generations:
                                        return selected
                            while len(selected) < self.num_generations:
                                for item in completion_times:
                                    if item != target and completion_times[item] > 0:
                                        selected.append(item)
                                        completion_times[item] -= 1
                                        if len(selected) == self.num_generations:
                                            return selected
                        selected_completion = []
                        for i in range(0, len(extended_completions_text), int(self.num_generations*1.5)):
                            selected_completion.extend(select_completion(extended_completions_text[i:i+int(self.num_generations*1.5)], extended_targets[i]))
                        # print(f"selected_completion: {len(selected_completion)}")
                        selected_completion_ids = self.processing_class(selected_completion, return_tensors="pt", padding=True, padding_side="right", \
                            add_special_tokens=True)["input_ids"].to(device)
                        # print(f"selected_completion_ids: {selected_completion_ids.shape}")
                        prompt_completion_ids = torch.cat([prompt_ids, selected_completion_ids], dim=1)
                        # print(f"dynSam_prompt_completion_ids: {prompt_completion_ids.shape}")
                            
                    else:
                        prompt_completion_ids = unwrapped_model.generate(
                            prompt_ids, attention_mask=prompt_mask, generation_config=self.generation_config,
                            logits_processor=self.logits_processor,
                        )

            if self.add_gt:
                repeat = len(prompts) // num_categories
                new_prompt_completions = []
                flag = False
                # rep_ind = [random.randint(i, i+repeat-1) for i in range(0, len(prompts), repeat)]
                for i in range(len(prompts)):
                    if (i+1)%repeat == 0:
                        target_ids = self.processing_class(targets[i], return_tensors="pt", padding=True, padding_side="left", \
                            add_special_tokens=True)["input_ids"].squeeze()
                        # print(f"target_ids: {target_ids.shape}")
                        # print(f"prompt_ids: {prompt_ids[idx].shape}")
                        target_ids = target_ids.to(device)
                        added_ids = torch.cat([prompt_ids[i], target_ids], dim=0)
                        # print(f"added_ids: {added_ids.shape}")
                        new_prompt_completions.append(added_ids)
                    else:
                        new_prompt_completions.append(prompt_completion_ids[i])
                prompt_completion_ids = pad(new_prompt_completions, padding_value=self.processing_class.pad_token_id)
                
                    
            prompt_length = prompt_ids.size(1)
            prompt_ids = prompt_completion_ids[:, :prompt_length]
            
            completion_ids = prompt_completion_ids[:, prompt_length:]


        # Mask everything after the first EOS token
        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()
        # completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        # print(completions_text)
        
        # Concatenate prompt_mask with completion_mask for logit computation
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)  # (B*G, P+C)

        logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens
        with torch.inference_mode():
            if self.ref_model is not None:
                ref_per_token_logps = self._get_per_token_logps(
                    self.ref_model, prompt_completion_ids, attention_mask, logits_to_keep
                )
            else:
                with self.accelerator.unwrap_model(self.model).disable_adapter():
                    ref_per_token_logps = self._get_per_token_logps(
                        self.model, prompt_completion_ids, attention_mask, logits_to_keep
                    )

        # Decode the generated completions
        if self.base_model.lower().find("llama")>-1:
            completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        else:
            completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        # print(completions_text)
        if is_conversational(inputs[0]):
            completions = []
            for prompt, completion in zip(prompts, completions_text):
                bootstrap = prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
                completions.append([{"role": "assistant", "content": bootstrap + completion}])
        else:
            completions = completions_text
        
        div_lis = [len(set(completions_text[i:i+self.num_generations]))/self.num_generations for i in range(0, len(completions_text), self.num_generations)]
        # cate_diversity = len(set(completions_text))/len(completions_text)
        cate_diversity = sum(div_lis)/len(div_lis)
        completion_ids_cpu = completion_ids.cpu().numpy()
        total_ids = set()
        num_tokens = 0
        for ids in completion_ids_cpu:
            ids = ids[ids != self.processing_class.pad_token_id]
            total_ids.update(set(ids))
            num_tokens += len(ids)        
        num_unique_tokens = len(total_ids)
        token_diversity = num_unique_tokens / num_tokens if num_tokens > 0 else 0.0

        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
        for i, (reward_func, reward_processing_class) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes)
        ):
            if isinstance(reward_func, nn.Module):  # Module instead of PretrainedModel for compat with compiled models
                if is_conversational(inputs[0]):
                    messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
                    texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
                else:
                    texts = [p + c for p, c in zip(prompts, completions)]
                reward_inputs = reward_processing_class(
                    texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False
                )
                reward_inputs = super()._prepare_inputs(reward_inputs)
                with torch.inference_mode():
                    rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]  # Shape (B*G,)
            else:
                # Repeat all input columns (but "prompt" and "completion") to match the number of generations
                keys = [key for key in inputs[0] if key not in ["prompt", "completion"]]
                reward_kwargs = {key: [example[key] for example in inputs] for key in keys}
                output_reward_func = reward_func(prompts=prompts, completions=completions, **reward_kwargs)
                rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        # Gather the reward per function: this part is crucial, because the rewards are normalized per group and the
        # completions may be distributed across processes
        rewards_per_func = gather(rewards_per_func)

        # Apply weights to each reward function's output and sum
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).sum(dim=1)

        # Compute grouped-wise rewards
        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
        std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)

        # Normalize the rewards to compute the advantages
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)
        # print(f"advantages: {advantages}")

        # Slice to keep only the local part of the data
        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        advantages = advantages[process_slice]
        sliced_rewards = rewards[process_slice]



        # Log the metrics
        reward_per_func = rewards_per_func.mean(0)
        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, nn.Module):  # Module instead of PretrainedModel for compat with compiled models
                reward_func_name = reward_func.config._name_or_path.split("/")[-1]
            else:
                reward_func_name = reward_func.__name__
            self._metrics[f"rewards/{reward_func_name}"].append(reward_per_func[i].item())


        self._metrics["reward"].append(rewards.mean().item())
        self._metrics["reward_std"].append(std_grouped_rewards.mean().item())
        self._metrics["categorical_diversity"].append(cate_diversity)
        self._metrics["token_diversity"].append(token_diversity)

        if self.test_during_training:
            for i in range(len(topk)):
                self._metrics[f"NDCG@{topk[i]}"].append(ndcg[i])
                self._metrics[f"HR@{topk[i]}"].append(hr[i])

        if (
            self.log_completions
            and self.state.global_step % self.args.logging_steps == 0
            and "wandb" in self.args.report_to
        ):
            import pandas as pd

            # For logging
            table = {
                "step": [str(self.state.global_step)] * len(rewards),
                "prompt": gather_object(prompts_text),
                "completion": gather_object(completions_text),
                "reward": rewards.tolist(),
            }
            df = pd.DataFrame(table)

            if wandb.run is not None and self.accelerator.is_main_process:
                wandb.log({"completions": wandb.Table(dataframe=df)})

        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "ref_per_token_logps": ref_per_token_logps,
            "advantages": advantages,
            "sliced_rewards": sliced_rewards,
        }
    

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")


        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens

        per_token_logps = self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)

        ref_per_token_logps = inputs["ref_per_token_logps"]
        per_token_kl = torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1

        advantages = inputs["advantages"]

        per_token_loss = torch.exp(per_token_logps - per_token_logps.detach()) * advantages.unsqueeze(1)
        per_token_loss = -(per_token_loss - self.beta * per_token_kl)

        if self.dapo:
            loss = (per_token_loss * completion_mask).sum() / completion_mask.sum()
        elif self.gspo:
            per_token_ratio = per_token_logps - per_token_logps.detach()
            s_score = torch.exp((per_token_ratio*completion_mask).sum(dim=1)/completion_mask.sum(dim=1)) 
            sequence_kl = (per_token_kl * completion_mask).sum(dim=1)/completion_mask.sum(dim=1)
            loss = -(s_score*advantages - self.beta*sequence_kl).mean()
        else:
            loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
        # Log the metrics

        completion_length = self.accelerator.gather_for_metrics(completion_mask.sum(1)).float().mean().item()
        self._metrics["completion_length"].append(completion_length)
        
        mean_kl = ((per_token_kl * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
        self._metrics["kl"].append(self.accelerator.gather_for_metrics(mean_kl).mean().item())
                
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys: Optional[list[str]] = None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            loss = loss.mean().detach()
        return loss, None, None

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        metrics = {key: sum(val) / len(val) for key, val in self._metrics.items()}  # average the metrics

        # This method can be called both in training and evaluation. When called in evaluation, the keys in `logs`
        # start with "eval_". We need to add the prefix "eval_" to the keys in `metrics` to match the format.
        if next(iter(logs.keys())).startswith("eval_"):
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs = {**logs, **metrics}
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:  # transformers<=4.46
            super().log(logs)
        self._metrics.clear()

    def create_model_card(
        self,
        model_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        tags: Union[str, list[str], None] = None,
    ):
        """
        Creates a draft of a model card using the information available to the `Trainer`.

        Args:
            model_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the model.
            dataset_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the dataset used for training.
            tags (`str`, `list[str]` or `None`, *optional*, defaults to `None`):
                Tags to be associated with the model card.
        """
        if not self.is_world_process_zero():
            return

        if hasattr(self.model.config, "_name_or_path") and not os.path.isdir(self.model.config._name_or_path):
            base_model = self.model.config._name_or_path
        else:
            base_model = None

        tags = tags or []
        if isinstance(tags, str):
            tags = [tags]

        if hasattr(self.model.config, "unsloth_version"):
            tags.append("unsloth")

        citation = "Reference metadata omitted in this anonymous release."

        model_card = generate_model_card(
            base_model=base_model,
            model_name=model_name,
            hub_model_id=self.hub_model_id,
            dataset_name=dataset_name,
            tags=tags,
            wandb_url=wandb.run.get_url() if is_wandb_available() and wandb.run is not None else None,
            comet_url=get_comet_experiment_url(),
            trainer_name="GRPO",
            trainer_citation=citation,
            paper_title="Reference omitted in anonymous release",
            paper_id="",
        )

        model_card.save(os.path.join(self.args.output_dir, "README.md"))


class CatbrandSampleTrainer(ReReTrainer):
    def __init__(self, *args, num_word_keywords: int = 3, **kwargs):
        self.num_word_keywords = num_word_keywords
        super().__init__(*args, **kwargs)
        self._init_catbrand_word_maps()

    def _init_catbrand_word_maps(self) -> None:
        if not self.bm25_file:
            raise ValueError("bm25_file is required for CatbrandSampleTrainer.")
        with open(self.bm25_file, "r") as f:
            data = json.load(f)
        if self.base_model.lower().find("gpt2") > -1:
            self._prefix_index = 4
        else:
            self._prefix_index = 3

        catbrand_keywords = set()
        word_keywords = set()
        catbrand_to_words = defaultdict(set)
        catbrand_item_wordsets = defaultdict(dict)
        item2catbrand = {}
        for entry in data:
            combined = entry.get("category and brand")
            catbrand = ""
            if isinstance(combined, dict):
                catbrand = str(combined.get("word", "")).strip()
            if not catbrand:
                continue
            catbrand_keywords.add(catbrand)
            item_id = str(entry.get("id", "")).strip()
            if item_id:
                item2catbrand[item_id] = catbrand
            word_set = set()
            for w in entry.get("words", []) or []:
                kw = str(w.get("word", "")).strip()
                bm = w.get("bm25", None)
                if not kw or bm is None:
                    continue
                catbrand_to_words[catbrand].add(kw)
                word_keywords.add(kw)
                word_set.add(kw)
            if item_id:
                catbrand_item_wordsets[catbrand][item_id] = word_set

        self.catbrand_to_words = {k: sorted(v) for k, v in catbrand_to_words.items()}
        self.catbrand_item_wordsets = catbrand_item_wordsets
        self.item2catbrand = item2catbrand
        self.catbrand_isolated_words = {}
        for catbrand, items in catbrand_item_wordsets.items():
            word_to_items = defaultdict(set)
            for item_id, word_set in items.items():
                for kw in word_set:
                    word_to_items[kw].add(item_id)
            isolated_words = set()
            for item_id, word_set in items.items():
                has_shared = any(len(word_to_items[kw]) > 1 for kw in word_set)
                if not has_shared:
                    isolated_words.update(word_set)
            self.catbrand_isolated_words[catbrand] = isolated_words
        self._catbrand_trie = self._build_keyword_trie(sorted(catbrand_keywords))
        self._word_trie_cache: Dict[str, Tuple[Dict[Tuple[int, ...], List[int]], set]] = {}
        self._all_word_trie = self._build_keyword_trie(sorted(word_keywords))

    def _keyword_sequences(self, keywords: List[str]) -> List[List[int]]:
        seqs = []
        eos_id = self.processing_class.eos_token_id
        for kw in keywords:
            kw = str(kw).strip()
            if not kw:
                continue
            text = f"### Response:\n{kw}\n"
            ids = self.processing_class(text).input_ids
            if self.base_model.lower().find("llama") > -1 and ids and ids[0] == self.processing_class.bos_token_id:
                ids = ids[1:]
            if eos_id is not None:
                while ids and ids[-1] == eos_id:
                    ids = ids[:-1]
            seq = ids[self._prefix_index :]
            if seq:
                seqs.append(seq)
        return seqs

    def _build_keyword_trie(
        self, keywords: List[str]
    ) -> Tuple[Dict[Tuple[int, ...], List[int]], set]:
        next_tokens: Dict[Tuple[int, ...], set] = {}
        terminals = set()
        for seq in self._keyword_sequences(keywords):
            prefix: Tuple[int, ...] = ()
            for tok in seq:
                if prefix not in next_tokens:
                    next_tokens[prefix] = set()
                next_tokens[prefix].add(tok)
                prefix = prefix + (tok,)
            terminals.add(prefix)
        trie = {k: list(v) for k, v in next_tokens.items()}
        return trie, terminals

    def _get_word_trie(
        self, catbrand: str
    ) -> Tuple[Dict[Tuple[int, ...], List[int]], set]:
        if catbrand in self._word_trie_cache:
            return self._word_trie_cache[catbrand]
        words = self.catbrand_to_words.get(catbrand, [])
        if not words:
            return self._all_word_trie
        trie = self._build_keyword_trie(words)
        self._word_trie_cache[catbrand] = trie
        return trie

    def _select_balanced_keywords(
        self,
        catbrand: str,
        candidate_items: List[str],
        top_k: int = 10,
        extra_words: Optional[set] = None,
    ) -> List[str]:
        words = self.catbrand_to_words.get(catbrand, [])
        if not words:
            return []
        if not candidate_items:
            return words
        item_wordsets = self.catbrand_item_wordsets.get(catbrand, {})
        word_counts = Counter()
        for item_id in candidate_items:
            for kw in item_wordsets.get(item_id, set()):
                word_counts[kw] += 1
        n = len(candidate_items)
        scored = []
        for kw in words:
            c = word_counts.get(kw, 0)
            if c <= 0:
                continue
            score = abs(c - (n - c))
            scored.append((score, kw))
        scored.sort(key=lambda x: (x[0], x[1]))
        if top_k <= 0 or len(scored) <= top_k:
            selected = [kw for _, kw in scored]
        else:
            cutoff = scored[top_k - 1][0]
            selected = [kw for score, kw in scored if score <= cutoff]
        if extra_words:
            selected = list({*selected, *extra_words})
        return selected

    def _decode_keyword(self, tokens: List[int]) -> str:
        if not tokens:
            return ""
        text = self.processing_class.decode(tokens, skip_special_tokens=True).strip()
        return text.splitlines()[0].strip()

    def _sample_first_token(
        self,
        logits: torch.Tensor,
        allowed: List[int],
        temperature: float,
        top_k: int = 10,
    ) -> Optional[int]:
        if not allowed:
            return None
        logits_allowed = logits[torch.tensor(allowed, device=logits.device)]
        if top_k and len(allowed) > top_k:
            topk_idx = torch.topk(logits_allowed, k=top_k).indices
            logits_allowed = logits_allowed[topk_idx]
            allowed = [allowed[i] for i in topk_idx.tolist()]
        if temperature and temperature > 0:
            logits_allowed = logits_allowed / temperature
        probs = torch.softmax(logits_allowed, dim=-1)
        idx = torch.multinomial(probs, 1).item()
        return allowed[idx]

    def _batch_generate_keyword_tokens(
        self,
        unwrapped_model,
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        tries: List[Dict[Tuple[int, ...], List[int]]],
        terminals_list: List[set],
        temperature: float,
        used_first_tokens_list: Optional[List[set]] = None,
        max_steps: Optional[int] = None,
        sample_first_token: bool = True,
        forced_first_tokens: Optional[List[Optional[int]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[List[int]], List[Optional[int]]]:
        if max_steps is None:
            max_steps = self.max_completion_length
        batch_size = prompt_ids.size(0)
        generated: List[List[int]] = [[] for _ in range(batch_size)]
        prefixes: List[List[int]] = [[] for _ in range(batch_size)]
        first_tokens: List[Optional[int]] = [None] * batch_size
        finished = [False] * batch_size
        pad_id = self.processing_class.pad_token_id
        for step in range(max_steps):
            if all(finished):
                break
            with torch.no_grad():
                logits = unwrapped_model(prompt_ids, attention_mask=prompt_mask).logits[:, -1, :]
            next_tokens = []
            next_mask = []
            for i in range(batch_size):
                if finished[i]:
                    next_tokens.append(pad_id)
                    next_mask.append(0)
                    continue
                allowed = tries[i].get(tuple(prefixes[i]), [])
                if not allowed:
                    finished[i] = True
                    next_tokens.append(pad_id)
                    next_mask.append(0)
                    continue
                if step == 0 and used_first_tokens_list and used_first_tokens_list[i]:
                    filtered = [t for t in allowed if t not in used_first_tokens_list[i]]
                    if filtered:
                        allowed = filtered
                if step == 0:
                    if forced_first_tokens is not None and forced_first_tokens[i] is not None:
                        forced = int(forced_first_tokens[i])
                        if forced in allowed:
                            token = forced
                        elif sample_first_token:
                            token = self._sample_first_token(logits[i], allowed, temperature)
                        else:
                            allowed_logits = logits[i, torch.tensor(allowed, device=logits.device)]
                            token = allowed[int(torch.argmax(allowed_logits).item())]
                    elif sample_first_token:
                        token = self._sample_first_token(logits[i], allowed, temperature)
                    else:
                        allowed_logits = logits[i, torch.tensor(allowed, device=logits.device)]
                        token = allowed[int(torch.argmax(allowed_logits).item())]
                else:
                    allowed_logits = logits[i, torch.tensor(allowed, device=logits.device)]
                    token = allowed[int(torch.argmax(allowed_logits).item())]
                generated[i].append(int(token))
                if first_tokens[i] is None:
                    first_tokens[i] = int(token)
                prefixes[i].append(int(token))
                if tuple(prefixes[i]) in terminals_list[i]:
                    finished[i] = True
                next_tokens.append(int(token))
                next_mask.append(1)
            token_tensor = torch.tensor(next_tokens, device=prompt_ids.device, dtype=prompt_ids.dtype).unsqueeze(1)
            mask_tensor = torch.tensor(next_mask, device=prompt_mask.device, dtype=prompt_mask.dtype).unsqueeze(1)
            prompt_ids = torch.cat([prompt_ids, token_tensor], dim=1)
            prompt_mask = torch.cat([prompt_mask, mask_tensor], dim=1)
        return prompt_ids, prompt_mask, generated, first_tokens

    def _generate_completions_batch(
        self,
        unwrapped_model,
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        temperature: float,
    ) -> List[torch.Tensor]:
        prompt_ids_rep = prompt_ids.repeat_interleave(self.num_generations, dim=0)
        prompt_mask_rep = prompt_mask.repeat_interleave(self.num_generations, dim=0)
        total = prompt_ids_rep.size(0)
        completion_tokens: List[List[int]] = [[] for _ in range(total)]

        catbrand_texts = []
        if hasattr(self, "_batch_catbrands") and self._batch_catbrands:
            for cb in self._batch_catbrands:
                catbrand_texts.extend([cb] * self.num_generations)
        else:
            cat_trie, cat_terminals = self._catbrand_trie
            cat_tries = [cat_trie] * total
            cat_terms = [cat_terminals] * total
            prompt_ids_rep, prompt_mask_rep, cat_tokens, _ = self._batch_generate_keyword_tokens(
                unwrapped_model,
                prompt_ids_rep,
                prompt_mask_rep,
                cat_tries,
                cat_terms,
                temperature,
                used_first_tokens_list=None,
            )
            for i in range(total):
                completion_tokens[i].extend(cat_tokens[i])
                catbrand_texts.append(self._decode_keyword(cat_tokens[i]))

        used_first_tokens_list = [set() for _ in range(total)]
        for word_idx in range(self.num_word_keywords):
            tries = []
            terms = []
            for i, catbrand in enumerate(catbrand_texts):
                trie, terminals = self._get_word_trie(catbrand)
                tries.append(trie)
                terms.append(terminals)
            forced_first_tokens = None
            if word_idx == 0 and self.num_generations > 1:
                with torch.no_grad():
                    logits = unwrapped_model(prompt_ids_rep, attention_mask=prompt_mask_rep).logits[:, -1, :]
                forced_first_tokens = [None] * total
                num_prompts = total // self.num_generations
                for g in range(num_prompts):
                    base = g * self.num_generations
                    allowed = tries[base].get((), [])
                    if not allowed:
                        continue
                    allowed_tensor = torch.tensor(allowed, device=logits.device)
                    allowed_logits = logits[base, allowed_tensor]
                    order = torch.argsort(allowed_logits, descending=True).tolist()
                    ordered_tokens = [allowed[i] for i in order]
                    for r in range(self.num_generations):
                        if r < len(ordered_tokens):
                            forced_first_tokens[base + r] = int(ordered_tokens[r])
            prompt_ids_rep, prompt_mask_rep, word_tokens, first_tokens = self._batch_generate_keyword_tokens(
                unwrapped_model,
                prompt_ids_rep,
                prompt_mask_rep,
                tries,
                terms,
                temperature,
                used_first_tokens_list=used_first_tokens_list,
                sample_first_token=False,
                forced_first_tokens=forced_first_tokens,
            )
            for i in range(total):
                completion_tokens[i].extend(word_tokens[i])
                if first_tokens[i] is not None:
                    used_first_tokens_list[i].add(first_tokens[i])

        eos_id = self.processing_class.eos_token_id
        completion_ids_list = []
        for toks in completion_tokens:
            if eos_id is not None:
                toks = list(toks) + [eos_id]
            completion_ids_list.append(torch.tensor(toks, device=prompt_ids.device, dtype=prompt_ids.dtype))
        return completion_ids_list

    def _prepare_inputs(self, inputs: dict[str, Union[torch.Tensor, Any]]) -> dict[str, Union[torch.Tensor, Any]]:
        device = self.accelerator.device
        prompts = [example["prompt"] for example in inputs]
        histories = [self.prompt2history.get(prompt, "") for prompt in prompts]
        targets = [self.history2target.get(history, "") for history in histories]
        num_categories = len(set(targets))

        self._batch_catbrands = []
        for history in histories:
            item_id = str(history).strip()
            self._batch_catbrands.append(self.item2catbrand.get(item_id, ""))

        prompts_text = [maybe_apply_chat_template(example, self.processing_class)["prompt"] for example in inputs]
        prompt_inputs = self.processing_class(
            prompts_text, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False
        )
        prompt_inputs = {k: v.to(device) for k, v in prompt_inputs.items()}
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]

        if self.max_prompt_length is not None:
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_mask = prompt_mask[:, -self.max_prompt_length :]

        ccc = ConstrainedLogitsProcessor(
            prefix_allowed_tokens_fn=self.prefix_allowed_tokens_fn,
            num_beams=self.num_generations if self.beam_search else 1,
            base_model=self.base_model,
            eos_token_id=self.processing_class.eos_token_id,
        )
        self.logits_processor = LogitsProcessorList([TemperatureLogitsWarper(temperature=self.temperature), ccc])
        self.test_lp_list = LogitsProcessorList([ccc])

        if self.args.use_vllm:
            raise NotImplementedError("CatbrandSampleTrainer does not support vLLM generation.")

        with unwrap_model_for_generation(self.model, self.accelerator) as unwrapped_model:
            topk = [3, 5, 10, 20]
            ndcg = [0, 0, 0, 0]
            hr = [0, 0, 0, 0]

            if self.test_during_training:
                dedup_prompt = []
                dedup_mask = []
                dedup_target = []
                for i in range(len(prompt_ids)):
                    if i % self.num_generations == 0:
                        dedup_prompt.append(prompt_ids[i])
                        dedup_mask.append(prompt_mask[i])
                        dedup_target.append(targets[i])
                dedup_prompt_ids = torch.stack(dedup_prompt).to(device)
                dedup_prompt_mask = torch.stack(dedup_mask).to(device)
                with torch.no_grad():
                    test_completion_ids = unwrapped_model.generate(
                        dedup_prompt_ids,
                        attention_mask=dedup_prompt_mask,
                        generation_config=self.test_generation_config,
                        logits_processor=self.test_lp_list,
                    )
                if self.base_model.lower().find("llama") > -1:
                    test_completions = self.processing_class.batch_decode(
                        test_completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                    )
                else:
                    test_completions = self.processing_class.batch_decode(test_completion_ids, skip_special_tokens=True)
                test_completions = [_.split("Response:\n")[-1] for _ in test_completions]
                test_comp_lis = [
                    test_completions[i : i + self.test_beam] for i in range(0, len(test_completions), self.test_beam)
                ]
                for i, comp_lis in enumerate(test_comp_lis):
                    target = dedup_target[i]
                    for j in range(len(comp_lis)):
                        if comp_lis[j].strip("\n\"") == target.strip("\n\""):
                            for index, k in enumerate(topk):
                                if j < k:
                                    hr[index] += 1
                                    ndcg[index] += 1 / math.log2(j + 2)
                            break
                hr = [elm / len(dedup_target) for elm in hr]
                ndcg = [elm / len(dedup_target) for elm in ndcg]

            dedup_prompt = []
            dedup_mask = []
            for i in range(len(prompt_ids)):
                if i % self.num_generations == 0:
                    dedup_prompt.append(prompt_ids[i])
                    dedup_mask.append(prompt_mask[i])
            dedup_prompt_ids = torch.stack(dedup_prompt).to(device)
            dedup_prompt_mask = torch.stack(dedup_mask).to(device)

            completion_ids_list = self._generate_completions_batch(
                unwrapped_model,
                dedup_prompt_ids,
                dedup_prompt_mask,
                self.temperature,
            )

            completion_ids = pad(completion_ids_list, padding_value=self.processing_class.pad_token_id)
            prompt_ids_rep = dedup_prompt_ids.repeat_interleave(self.num_generations, dim=0)
            prompt_mask_rep = dedup_prompt_mask.repeat_interleave(self.num_generations, dim=0)
            prompt_completion_ids = torch.cat([prompt_ids_rep, completion_ids], dim=1)

            if self.add_gt:
                repeat = len(prompts) // num_categories
                new_prompt_completions = []
                for i in range(len(prompts)):
                    if (i + 1) % repeat == 0:
                        target_ids = self.processing_class(
                            targets[i],
                            return_tensors="pt",
                            padding=True,
                            padding_side="left",
                            add_special_tokens=True,
                        )["input_ids"].squeeze()
                        target_ids = target_ids.to(device)
                        added_ids = torch.cat([prompt_ids[i], target_ids], dim=0)
                        new_prompt_completions.append(added_ids)
                    else:
                        new_prompt_completions.append(prompt_completion_ids[i])
                prompt_completion_ids = pad(
                    new_prompt_completions, padding_value=self.processing_class.pad_token_id
                )

            prompt_length = prompt_ids.size(1)
            prompt_ids = prompt_completion_ids[:, :prompt_length]
            completion_ids = prompt_completion_ids[:, prompt_length:]

        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)

        logits_to_keep = completion_ids.size(1)
        with torch.inference_mode():
            if self.ref_model is not None:
                ref_per_token_logps = self._get_per_token_logps(
                    self.ref_model, prompt_completion_ids, attention_mask, logits_to_keep
                )
            else:
                with self.accelerator.unwrap_model(self.model).disable_adapter():
                    ref_per_token_logps = self._get_per_token_logps(
                        self.model, prompt_completion_ids, attention_mask, logits_to_keep
                    )

        if self.base_model.lower().find("llama") > -1:
            completions_text = self.processing_class.batch_decode(
                completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        else:
            completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        if is_conversational(inputs[0]):
            completions = []
            for prompt, completion in zip(prompts, completions_text):
                bootstrap = prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
                completions.append([{"role": "assistant", "content": bootstrap + completion}])
        else:
            completions = completions_text

        div_lis = [
            len(set(completions_text[i : i + self.num_generations])) / self.num_generations
            for i in range(0, len(completions_text), self.num_generations)
        ]
        cate_diversity = sum(div_lis) / len(div_lis)
        completion_ids_cpu = completion_ids.cpu().numpy()
        total_ids = set()
        num_tokens = 0
        for ids in completion_ids_cpu:
            ids = ids[ids != self.processing_class.pad_token_id]
            total_ids.update(set(ids))
            num_tokens += len(ids)
        num_unique_tokens = len(total_ids)
        token_diversity = num_unique_tokens / num_tokens if num_tokens > 0 else 0.0

        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
        for i, (reward_func, reward_processing_class) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes)
        ):
            if isinstance(reward_func, nn.Module):
                if is_conversational(inputs[0]):
                    messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
                    texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
                else:
                    texts = [p + c for p, c in zip(prompts, completions)]
                reward_inputs = reward_processing_class(
                    texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False
                )
                reward_inputs = super()._prepare_inputs(reward_inputs)
                with torch.inference_mode():
                    rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]
            else:
                keys = [key for key in inputs[0] if key not in ["prompt", "completion"]]
                reward_kwargs = {key: [example[key] for example in inputs] for key in keys}
                output_reward_func = reward_func(prompts=prompts, completions=completions, **reward_kwargs)
                rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        rewards_per_func = gather(rewards_per_func)
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).sum(dim=1)

        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
        std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)

        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        advantages = advantages[process_slice]
        sliced_rewards = rewards[process_slice]

        reward_per_func = rewards_per_func.mean(0)
        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, nn.Module):
                reward_func_name = reward_func.config._name_or_path.split("/")[-1]
            else:
                reward_func_name = reward_func.__name__
            self._metrics[f"rewards/{reward_func_name}"].append(reward_per_func[i].item())

        self._metrics["reward"].append(rewards.mean().item())
        self._metrics["reward_std"].append(std_grouped_rewards.mean().item())
        self._metrics["categorical_diversity"].append(cate_diversity)
        self._metrics["token_diversity"].append(token_diversity)

        if self.test_during_training:
            for i in range(len(topk)):
                self._metrics[f"NDCG@{topk[i]}"].append(ndcg[i])
                self._metrics[f"HR@{topk[i]}"].append(hr[i])

        if (
            self.log_completions
            and self.state.global_step % self.args.logging_steps == 0
            and "wandb" in self.args.report_to
        ):
            import pandas as pd

            table = {
                "step": [str(self.state.global_step)] * len(rewards),
                "prompt": gather_object(prompts_text),
                "completion": gather_object(completions_text),
                "reward": rewards.tolist(),
            }
            df = pd.DataFrame(table)

            if wandb.run is not None and self.accelerator.is_main_process:
                wandb.log({"completions": wandb.Table(dataframe=df)})

        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "ref_per_token_logps": ref_per_token_logps,
            "advantages": advantages,
            "sliced_rewards": sliced_rewards,
        }
