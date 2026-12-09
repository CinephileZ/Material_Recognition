from collections import deque
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from itertools import islice
from threading import local
import re
from typing import Any, Callable, List, Optional
from tqdm import tqdm
import json
import requests
import time
import os

_worker = local()


def log(*args, **kwargs):
    print(*args, file=getattr(_worker, "log_buffer", None), **kwargs)


def _get_session():
    if not hasattr(_worker, "session"):
        _worker.session = requests.Session()
    return _worker.session

_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>", flags=re.DOTALL | re.IGNORECASE)

_FINAL_ANSWER_MARKER_RE = re.compile(
    r"(?i)(?:standard_answer|final[_\s-]*answer|答案|answer|结论|导航指令|result)\s*[:：]\s*(.+)$"
)
_ACTION_HINT_RE = re.compile(
    r"(?i)(直行|直走|前进|向前|左转|右转|向左|向右|向后|后退|上楼|下楼|上楼梯|下楼梯|继续|朝|沿|进入|到达|转弯|移动)"
)
_GENERIC_INSTRUCTION_RE = re.compile(
    r"(?i)(请根据|根据.*给出|代入.*结论|提取符号|识别出|给出导航指令|输出|判断|分析|任务|步骤|说明|指示牌上.*对应的箭头方向|对应的箭头方向)"
)
_UNKNOWN_RESULT_RE = re.compile(
    r'(?i)(无法识别|未识别|无法判断|不确定|无[“”"\]?.*[“”"\]?对应符号|未找到.*(符号|方向)|无法执行导航指令|无法生成导航指令)'.replace("\u0017", "'")
)
_EXAMPLE_LINE_RE = re.compile(r"(?i)(例如|比如|如\s*[:：])")


def strip_think(text: str) -> str:
    if text is None:
        return ""
    
    s = str(text)
    s = _THINK_BLOCK_RE.sub("", s)
    s = s.strip()

    return s


def extract_final_answer(text: str) -> str:
    if text is None:
        return ""

    s = strip_think(text)
    if not s:
        return ""

    lines = [line.strip() for line in s.splitlines() if line.strip()]
    marker_re = re.compile(
        r"(?i)(?:standard_answer|final[_\s-]*answer|答案|answer|结论|导航指令|result)\s*[:：]\s*(.+)$"
    )

    for line in reversed(lines):
        match = marker_re.search(line)
        if match:
            candidate = match.group(1).strip()
            candidate = re.sub(r"^[\s\-\*•→]+", "", candidate).strip()
            candidate = candidate.rstrip("。.!！?？；;，,")
            return candidate

    for line in reversed(lines):
        candidate = re.sub(r"^[\s\-\*•→]+", "", line).strip()
        candidate = candidate.rstrip("。.!！?？；;，,")
        if candidate:
            return candidate

    return ""


def _rm_call_model(message: list[dict[str, Any]], model_name: Optional[str] = None) -> str:
    # Choice 1: 用模型打分
    resolved_model_name = (model_name or "").strip()
    url = os.environ.get("RM_API_URL", "http://localhost:2233/v1/chat/completions")
    payload = {
        "model": resolved_model_name,
        "messages": message,
        # "max_tokens": 256,
        "max_tokens": 1024,
        "temperature": 0.0,
    }

    last_err = None
    for attempt in range(2):
        t0 = time.time()
        try:
            resp = _get_session().post(url, json=payload, timeout=(5, 60))
            dt = time.time() - t0

            if resp.status_code != 200:
                log(f"[rm_reward pid={os.getpid()}] HTTP {resp.status_code} in {dt:.2f}s: {resp.text[:1000]}")
                last_err = RuntimeError(f"HTTP {resp.status_code}")
                time.sleep(0.2 * (2 ** attempt))
                continue

            try:
                data = resp.json()
            except Exception as e:
                log(f"[rm_reward pid={os.getpid()}] JSON decode failed in {dt:.2f}s: {resp.text[:1000]}")
                last_err = e
                time.sleep(0.2 * (2 ** attempt))
                continue

            if "choices" not in data:
                log(f"[rm_reward pid={os.getpid()}] Missing 'choices' in {dt:.2f}s. keys={list(data.keys())} body={str(data)[:1000]}")
                last_err = KeyError("choices")
                time.sleep(0.2 * (2 ** attempt))
                continue

            response_text = data["choices"][0]["message"]["content"]
            return response_text

        except Exception as e:
            dt = time.time() - t0
            log(f"[rm_reward pid={os.getpid()}] Exception in {dt:.2f}s: {repr(e)}")
            last_err = e
            time.sleep(0.2 * (2 ** attempt))

    log(f"[rm_reward] Failed after retries, return 0.0. last_err={repr(last_err)}")
    return ""

    # # Choice 2: 调用Qwen API打分
    # from openai import OpenAI

    # MODEL_NAME = "qwen3-vl-plus"
    # BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    # API_KEY = os.environ.get("DASHSCOPE_API_KEY")

    # client = OpenAI(
    #     base_url=BASE_URL,
    #     api_key=API_KEY,
    # )

    # last_err = None
    # for attempt in range(2):
    #     t0 = time.time()
    #     try:
    #         response = client.responses.create(
    #             model=MODEL_NAME,
    #             input=prompt,
    #             extra_body={
    #                 "enable_thinking": False
    #             },
    #             max_tokens=256,
    #             temperature=0.0,
    #         )

    #         response_text = response.output[0].content[0].text
    #         return response_text

    #     except Exception as e:
    #         dt = time.time() - t0
    #         print(f"[rm_reward pid={os.getpid()}] Exception in {dt:.2f}s: {repr(e)}")
    #         last_err = e
    #         time.sleep(0.2 * (2 ** attempt))

    # print(f"[rm_reward] Failed after retries, return 0.0. last_err={repr(last_err)}")
    # return ""


def rm_reward(message: list[dict[str, Any]], model_name: Optional[str] = None) -> float:
    last_err = None
    for attempt in range(2):
        t0 = time.time()
        try:            
            response_text = _rm_call_model(message, model_name=model_name)
            log(f"[rm_reward] raw response_text: {response_text!r}")
            m = re.search(r"SCORE\s*=\s*(\d+)", response_text)
            if not m:
                log(f"[rm_reward pid={os.getpid()}] No number found, content={response_text!r}")
                return 0.0

            result = float(m.group(1)) / 100.0
            log(f"[rm_reward pid={os.getpid()}] return rm_reward:{result}")
            return result

        except Exception as e:
            dt = time.time() - t0
            log(f"[rm_reward pid={os.getpid()}] Exception in {dt:.2f}s: {repr(e)}")
            last_err = e
            time.sleep(0.2 * (2 ** attempt))

    log(f"[rm_reward] Failed after retries, return 0.0. last_err={repr(last_err)}")
    return 0.0


def rm_reward_full(message: list[dict[str, Any]], model_name: Optional[str] = None) -> tuple[float, str]:
    last_err = None
    for attempt in range(2):
        t0 = time.time()
        try:
            response_text = _rm_call_model(message, model_name=model_name)
            if not response_text:
                log(f"[rm_reward_full pid={os.getpid()}] Empty response")
                return 0.0, ""

            # 匹配 SCORE
            m_score = re.search(r"SCORE\s*=\s*(\d+(?:\.\d+)?)", response_text)
            # 匹配 board_direction
            m_board_direction = re.search(r"board_direction\s*=\s*([^,，\s]+)", response_text)
            board_direction = m_board_direction.group(1) if m_board_direction else ""

            # SCORE 处理
            if not m_score:
                log(f"[rm_reward_full pid={os.getpid()}] No SCORE found, content={response_text!r}")
                return 0.0, board_direction

            try:
                result = float(m_score.group(1)) / 100.0
            except Exception:
                log(f"[rm_reward_full pid={os.getpid()}] Invalid SCORE value: {m_score.group(1)!r}")
                return 0.0, board_direction

            log(f"[rm_reward_full pid={os.getpid()}] return rm_reward:{result} and board_direction={board_direction}")
            return result, board_direction

        except Exception as e:
            dt = time.time() - t0
            log(f"[rm_reward_full pid={os.getpid()}] Exception in {dt:.2f}s: {repr(e)}")
            last_err = e
            time.sleep(0.2 * (2 ** attempt))

    log(f"[rm_reward_full] Failed after retries, return 0.0. last_err={repr(last_err)}")
    return 0.0, ""

def count_lines(path: str) -> int:
    """Count non-empty lines in a text file."""
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def evaluate_jsonl_return_array(file_path: str, item_evaluator: Callable[..., int], show_progress: bool = True) -> List[int]:
    """Generic helper: read a jsonl file and apply `item_evaluator(predict, label)` to each line.

    Returns a list of ints (1/0).
    """
    log("="*100)
    log("Processing file: ", file_path)
    log("="*100)
    workers = int(os.environ.get("EVAL_CONCURRENCY", "1"))
    if workers < 1:
        raise ValueError("EVAL_CONCURRENCY must be at least 1")

    def evaluate_item(item):
        predict = str(item.get("predict", ""))
        label = str(item.get("label", ""))
        image_path = item.get("image_path", "")
        log(image_path)
        if image_path != "":
            return int(item_evaluator(predict, label, str(image_path)))
        return int(item_evaluator(predict, label))

    def evaluate_with_log(item):
        with StringIO() as buffer:
            _worker.log_buffer = buffer
            try:
                log(f"[eval] sample id: {item.get('id', '(unavailable)')}")
                return evaluate_item(item), buffer.getvalue()
            finally:
                del _worker.log_buffer

    results: List[int] = []
    total = count_lines(file_path)
    with open(file_path, "r", encoding="utf-8") as f, tqdm(
        total=total, desc="Evaluating", unit="lines", disable=not show_progress
    ) as progress:
        def items():
            for line in f:
                if line.strip():
                    yield json.loads(line)
                else:
                    progress.update()

        rows = items()
        if workers == 1:
            for item in rows:
                results.append(evaluate_item(item))
                progress.update()
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                pending = deque(pool.submit(evaluate_with_log, item) for item in islice(rows, workers))
                for item in rows:
                    result, output = pending.popleft().result()
                    pending.append(pool.submit(evaluate_with_log, item))
                    print(output, end="")
                    results.append(result)
                    progress.update()
                for future in pending:
                    result, output = future.result()
                    print(output, end="")
                    results.append(result)
                    progress.update()
    return results


def calculate_success_rate(results) -> float:
    """Calculate accuracy percentage from a list/iterable of 1/0 correctness values.

    Args:
        results: Iterable of ints (1 for correct, 0 for incorrect)

    Returns:
        accuracy as percentage (0-100)
    """
    results_list = list(results)
    total = len(results_list)
    if total == 0:
        log("No results provided.")
        return 0.0
    correct = sum(int(x) for x in results_list)
    acc = (correct / total) * 100
    log(f"\n总计: {total} 条数据")
    log(f"正确: {correct} 条")
    log(f"成功率: {acc:.2f}%")
    return acc
