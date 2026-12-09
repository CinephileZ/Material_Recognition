from typing import Any

from verl.utils.reward_score import default_compute_score


def _to_result_dict(res: Any) -> dict[str, float]:
    if isinstance(res, dict):
        return dict(res)
    if isinstance(res, (int, float, bool)):
        return {"score": float(res)}
    return {"score": float(res[0])}


def compute_score_batch(
    data_sources: list[str],
    solution_strs: list[str],
    ground_truths: list[str],
    extra_infos: list[dict],
    max_workers: int = 16,
    **kwargs,
) -> list[dict[str, Any]]:
    """Batch scoring entry for BatchRewardManager."""
    n = len(solution_strs)
    if not (len(data_sources) == len(ground_truths) == len(extra_infos) == n):
        raise ValueError("data_sources/solution_strs/ground_truths/extra_infos must have the same length")

    idx_vendor = [i for i, ds in enumerate(data_sources) if ds == "vendor"]

    results: list[dict[str, Any] | None] = [None] * n

    if idx_vendor:
        from verl.utils.reward_score import vendor

        predict_strs = [solution_strs[i] for i in idx_vendor]
        gts = [ground_truths[i] for i in idx_vendor]
        vendor_extra_infos = [extra_infos[i] for i in idx_vendor]
        vendor_scores = vendor.compute_score_batch(
            predict_strs=predict_strs,
            ground_truths=gts,
            extra_infos=vendor_extra_infos,
            max_workers=max_workers,
            **kwargs,
        )
        for k, i in enumerate(idx_vendor):
            # score, format_reward, acc_reward, acc = vendor_scores[k]
            # score, format_reward, acc_reward, cot_reward, acc = vendor_scores[k]
            score, format_reward, acc_reward, des_reward, acc = vendor_scores[k]
            results[i] = {
                "score": float(score),
                "format_reward": float(format_reward),
                "acc_reward": float(acc_reward),
                "des_reward": float(des_reward),
                "acc": bool(acc),
            }

    for i in range(n):
        if results[i] is None:
            results[i] = _to_result_dict(
                default_compute_score(
                    data_source=data_sources[i],
                    solution_str=solution_strs[i],
                    ground_truth=ground_truths[i],
                    extra_info=extra_infos[i],
                )
            )

    return results  # type: ignore[return-value]


def batch_compute_score(
    data_sources: list[str],
    solution_strs: list[str],
    ground_truths: list[str],
    extra_infos: list[dict],
    max_workers: int = 16,
    **kwargs,
) -> list[dict[str, Any]]:
    """Backward-compatible alias."""
    return compute_score_batch(
        data_sources=data_sources,
        solution_strs=solution_strs,
        ground_truths=ground_truths,
        extra_infos=extra_infos,
        max_workers=max_workers,
        **kwargs,
    )
