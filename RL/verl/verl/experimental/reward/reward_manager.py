# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import logging
import os
import asyncio

import ray
from omegaconf import DictConfig

from verl.experimental.reward.reward_loop import get_reward_loop_manager_cls
from verl.protocol import DataProto
from verl.trainer.ppo.reward import get_custom_reward_fn
from verl.utils import hf_tokenizer
from verl.utils.fs import copy_to_local

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@ray.remote
class RewardManagerWorker:
    def __init__(self, config: DictConfig, reward_router_address: str = None):
        self.config = config
        self.reward_router_address = reward_router_address
        self.batch_max_size = int(self.config.reward_model.get("reward_kwargs", {}).get("batch_max_size", 32))
        self.batch_timeout_s = float(self.config.reward_model.get("reward_kwargs", {}).get("batch_timeout_s", 0.01))
        self._pending_batch_requests: list[tuple[DataProto, asyncio.Future]] = []
        self._batch_lock: asyncio.Lock | None = None
        self._batch_flush_task: asyncio.Task | None = None
        self._init_reward_fn()

    def _init_reward_fn(self):
        input_tokenizer_local_path = copy_to_local(self.config.actor_rollout_ref.model.path)
        self.input_tokenizer = hf_tokenizer(input_tokenizer_local_path, trust_remote_code=True)
        self.reward_model_tokenizer = None
        if self.config.reward_model.enable:
            reward_model_tokenizer_local_path = copy_to_local(self.config.reward_model.model.path)
            self.reward_model_tokenizer = hf_tokenizer(reward_model_tokenizer_local_path, trust_remote_code=True)
        self.reward_fn = get_custom_reward_fn(self.config)
        reward_loop_manager_cls = get_reward_loop_manager_cls(self.config.reward_model.reward_manager)
        self.reward_loop = reward_loop_manager_cls(
            self.config, self.input_tokenizer, self.reward_fn, self.reward_router_address, self.reward_model_tokenizer
        )

    async def compute_score(self, data: DataProto) -> DataProto:
        if not hasattr(self.reward_loop, "run_batch"):
            return await self.reward_loop.run_single(data)
        return await self._compute_score_batched(data)

    async def _compute_score_batched(self, data: DataProto) -> dict:
        loop = asyncio.get_running_loop()
        if self._batch_lock is None:
            self._batch_lock = asyncio.Lock()
        future: asyncio.Future = loop.create_future()

        async with self._batch_lock:
            self._pending_batch_requests.append((data, future))
            if self._batch_flush_task is None or self._batch_flush_task.done():
                self._batch_flush_task = asyncio.create_task(self._flush_batch_requests())

        return await future

    async def _flush_batch_requests(self):
        # Wait briefly to accumulate nearby requests into one micro-batch.
        if self.batch_timeout_s > 0:
            await asyncio.sleep(self.batch_timeout_s)

        while True:
            assert self._batch_lock is not None
            async with self._batch_lock:
                if not self._pending_batch_requests:
                    self._batch_flush_task = None
                    return

                current_batch = self._pending_batch_requests[: self.batch_max_size]
                self._pending_batch_requests = self._pending_batch_requests[self.batch_max_size :]

            batch_data = [item[0] for item in current_batch]
            batch_futures = [item[1] for item in current_batch]

            try:
                results = await self.reward_loop.run_batch(batch_data)
                if len(results) != len(batch_futures):
                    raise ValueError(
                        f"batch result length mismatch: got {len(results)}, expected {len(batch_futures)}"
                    )
                for result, future in zip(results, batch_futures, strict=True):
                    if not future.done():
                        future.set_result(result)
            except Exception as e:
                for future in batch_futures:
                    if not future.done():
                        future.set_exception(e)
