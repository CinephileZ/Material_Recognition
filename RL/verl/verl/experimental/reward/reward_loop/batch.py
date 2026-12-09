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

import asyncio
import inspect
from typing import Any

from verl import DataProto
from verl.experimental.reward.reward_loop import register
from verl.experimental.reward.reward_loop.base import RewardLoopManagerBase
from verl.utils.reward_score import default_compute_score


@register("batch")
class BatchRewardLoopManager(RewardLoopManagerBase):
    """Reward loop manager with optional batch score interface."""

    def __init__(self, config, tokenizer, compute_score=None, reward_router_address=None, reward_model_tokenizer=None):
        super().__init__(config, tokenizer)
        self.compute_score = compute_score or default_compute_score
        self.is_async_reward_score = inspect.iscoroutinefunction(self.compute_score)
        self.reward_router_address = reward_router_address
        self.reward_model_tokenizer = reward_model_tokenizer
        self.reward_kwargs = dict(config.reward_model.get("reward_kwargs", {}))

    def _extract_single(self, data: DataProto) -> tuple[str, str, str, dict]:
        assert len(data) == 1, "Only support single data item"
        data_item = data[0]
        response_ids = data_item.batch["responses"]
        response_length = response_ids.shape[-1]
        valid_response_length = int(data_item.batch["attention_mask"][-response_length:].sum().item())
        valid_response_ids = response_ids[:valid_response_length]

        data_source = data_item.non_tensor_batch["data_source"]
        ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
        extra_info = dict(data_item.non_tensor_batch.get("extra_info", {}))
        tool_extra_fields = data_item.non_tensor_batch.get("tool_extra_fields", None)
        if tool_extra_fields is not None:
            extra_info.update(tool_extra_fields.items())

        num_turns = data_item.non_tensor_batch.get("__num_turns__", None)
        rollout_reward_scores = data_item.non_tensor_batch.get("reward_scores", {})
        extra_info["num_turns"] = num_turns
        extra_info["rollout_reward_scores"] = rollout_reward_scores

        response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
        return data_source, response_str, ground_truth, extra_info

    @staticmethod
    def _normalize_result(result: Any) -> dict[str, Any]:
        reward_extra_info = {}
        if isinstance(result, dict):
            score = result["score"]
            reward_extra_info.update(result)
        else:
            score = result
            reward_extra_info["acc"] = score
        return {"reward_score": score, "reward_extra_info": reward_extra_info}

    async def _run_fallback_single(self, items: list[tuple[str, str, str, dict]]) -> list[dict[str, Any]]:
        data_sources = [item[0] for item in items]
        response_strs = [item[1] for item in items]
        ground_truths = [item[2] for item in items]
        extra_infos = [item[3] for item in items]

        if self.is_async_reward_score:
            coro_list = [
                self.compute_score(
                    data_source=data_source,
                    solution_str=response_str,
                    ground_truth=ground_truth,
                    extra_info=extra_info,
                    reward_router_address=self.reward_router_address,
                    reward_model_tokenizer=self.reward_model_tokenizer,
                )
                for data_source, response_str, ground_truth, extra_info in zip(
                    data_sources, response_strs, ground_truths, extra_infos, strict=True
                )
            ]
            raw_results = await asyncio.gather(*coro_list)
        else:
            tasks = [
                self.loop.run_in_executor(
                    None,
                    lambda ds=data_source, rs=response_str, gt=ground_truth, ei=extra_info: self.compute_score(
                        data_source=ds,
                        solution_str=rs,
                        ground_truth=gt,
                        extra_info=ei,
                        reward_router_address=self.reward_router_address,
                        reward_model_tokenizer=self.reward_model_tokenizer,
                    ),
                )
                for data_source, response_str, ground_truth, extra_info in zip(
                    data_sources, response_strs, ground_truths, extra_infos, strict=True
                )
            ]
            raw_results = await asyncio.gather(*tasks)

        return [self._normalize_result(result) for result in raw_results]

    async def run_batch(self, data_list: list[DataProto]) -> list[dict[str, Any]]:
        if not data_list:
            return []

        items = [self._extract_single(data) for data in data_list]
        data_sources = [item[0] for item in items]
        response_strs = [item[1] for item in items]
        ground_truths = [item[2] for item in items]
        extra_infos = [item[3] for item in items]

        try:
            if self.is_async_reward_score:
                raw_results = await self.compute_score(
                    data_sources=data_sources,
                    solution_strs=response_strs,
                    ground_truths=ground_truths,
                    extra_infos=extra_infos,
                    reward_router_address=self.reward_router_address,
                    reward_model_tokenizer=self.reward_model_tokenizer,
                    **self.reward_kwargs,
                )
            else:
                raw_results = await self.loop.run_in_executor(
                    None,
                    lambda: self.compute_score(
                        data_sources=data_sources,
                        solution_strs=response_strs,
                        ground_truths=ground_truths,
                        extra_infos=extra_infos,
                        reward_router_address=self.reward_router_address,
                        reward_model_tokenizer=self.reward_model_tokenizer,
                        **self.reward_kwargs,
                    ),
                )
            if not isinstance(raw_results, list) or len(raw_results) != len(data_list):
                raise ValueError("batch reward function must return a list with the same length as inputs")
            return [self._normalize_result(result) for result in raw_results]
        except Exception:
            return await self._run_fallback_single(items)

    async def run_single(self, data: DataProto) -> dict:
        return (await self.run_batch([data]))[0]
