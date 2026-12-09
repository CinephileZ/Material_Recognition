"""Streaming reward manager that loads a local LM and scores responses in
a dedicated background thread. This enables fast repeated scoring without
blocking on model initialization for the first call.

Usage: set `reward_model.reward_manager=streaming` and pass
`reward_model.reward_kwargs.model_path` pointing to the local model dir.
"""
from __future__ import annotations

import queue
import threading
from typing import Any, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from verl import DataProto
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager


@register("streaming")
class StreamingRewardManager(AbstractRewardManager):
    def __init__(
        self,
        tokenizer: Any,
        num_examine: int,
        compute_score=None,
        reward_fn_key: str = "data_source",
        model_path: str | None = None,
        device: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score
        self.reward_fn_key = reward_fn_key

        self.model_path = model_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._task_q: "queue.Queue[tuple]" = queue.Queue()
        self._ready_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def _load_model(self):
        if not self.model_path:
            raise ValueError("model_path must be provided for StreamingRewardManager")

        tokenizer = AutoTokenizer.from_pretrained(self.model_path, use_fast=False)
        model = AutoModelForCausalLM.from_pretrained(self.model_path, trust_remote_code=True)
        model.eval()
        model.to(self.device)
        return tokenizer, model

    def _worker_loop(self):
        try:
            tok, model = self._load_model()
            self._model = model
            self._tok = tok
            self._ready_event.set()

            while not self._stop_event.is_set():
                try:
                    # Batch dequeue
                    tasks = []
                    while len(tasks) < BATCH_SIZE:
                        try:
                            task = self._task_q.get(timeout=0.5)
                            tasks.append(task)
                        except queue.Empty:
                            break

                    if not tasks:
                        continue

                    # Process tasks with timeout and retry
                    for prompt_str, response_str, result_q in tasks:
                        retries = 3
                        for attempt in range(retries):
                            try:
                                score = self._score_single(prompt_str, response_str)
                                break  # Exit retry loop on success
                            except Exception as e:
                                if attempt < retries - 1:
                                    continue  # Retry
                                score = 0.0  # Final failure
                        result_q.put(score)
                        self._task_q.task_done()

                except Exception:
                    continue  # Ignore worker loop errors
        except Exception:
            self._ready_event.set()
            raise

    def _score_single(self, prompt_str: str, response_str: str) -> float:
        # Tokenize separately to get prompt length
        with torch.no_grad():
            prompt_ids = self._tok(prompt_str, return_tensors="pt", add_special_tokens=False)
            resp_ids = self._tok(response_str, return_tensors="pt", add_special_tokens=False)

            input_ids = torch.cat([prompt_ids["input_ids"], resp_ids["input_ids"]], dim=1).to(self.device)
            attention_mask = torch.ones_like(input_ids, device=self.device)

            outputs = self._model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits  # (1, seq_len, vocab)

            # compute log probs
            log_probs = torch.log_softmax(logits, dim=-1)

            prompt_len = prompt_ids["input_ids"].size(1)
            resp_len = resp_ids["input_ids"].size(1)

            if resp_len == 0:
                return 0.0

            # for each response token at position i, the model's prediction is logits at position prompt_len + i - 1
            # so we pick token at index k = prompt_len + i - 1 and get prob of token id at k+1
            # shift: target token ids are input_ids[:, 1:]
            # we compute token log-probs for response tokens
            # get indices of response tokens in the concatenated sequence
            target_ids = input_ids

            # compute logprob for each response token: use logits at positions upto -1
            # logits for position t predict token at t
            # so for token at position idx (0-based), prediction logits at idx-1 predict it; for first token prediction is logits at 0 predicting token1
            # To simplify, compute token log-probs by taking log_probs[:, :-1, :] and gather target_ids[:, 1:]
            if input_ids.size(1) < 2:
                return 0.0

            shifted_log_probs = log_probs[:, :-1, :]
            shifted_targets = target_ids[:, 1:]

            # response token positions in shifted arrays start at prompt_len
            resp_start = prompt_len
            resp_end = prompt_len + resp_len

            resp_log_probs = shifted_log_probs[0, resp_start:resp_end, :].gather(1, shifted_targets[:, resp_start:resp_end].unsqueeze(-1)).squeeze(-1)

            # aggregate: average log-prob
            mean_logprob = float(resp_log_probs.mean().item())
            return mean_logprob

    def __call__(self, data: DataProto, return_dict: bool = False):
        # ensure background thread finished model load
        self._ready_event.wait()

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = {}

        for i in range(len(data)):
            data_item = data[i]
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)

            # submit task and wait for result
            result_q: "queue.Queue[float]" = queue.Queue()
            self._task_q.put((prompt_str, response_str, result_q))
            try:
                score = result_q.get(timeout=30.0)
            except queue.Empty:
                score = 0.0

            reward_tensor[i, valid_response_length - 1] = float(score)

        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
        else:
            return reward_tensor

    def shutdown(self):
        self._stop_event.set()
        self._thread.join(timeout=2.0)
