import base64
import io
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import requests
from PIL import Image

_thread_local = threading.local()

DEFAULT_RM_URL = "http://localhost:2232/v1/chat/completions"
DEFAULT_TEXT_RM_MODEL = "Qwen/Qwen3-8B"
DEFAULT_VLM_RM_MODEL = "Qwen/Qwen3-VL-8B-Instruct"


def _get_session() -> requests.Session:
    """Use one Session per thread to avoid cross-thread Session sharing."""
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        _thread_local.session = session
    return session


def _parse_score(response_text: str) -> float:
    m = re.search(r"SCORE\s*=\s*(\d+(?:\.\d+)?)", response_text)
    if not m:
        return 0.0
    return float(m.group(1)) / 100.0


def _image_to_data_url(image_obj: Any) -> str:
    if isinstance(image_obj, str):
        if image_obj.startswith("data:image"):
            return image_obj
        if os.path.exists(image_obj):
            with open(image_obj, "rb") as f:
                raw = f.read()
            ext = os.path.splitext(image_obj)[1].lower()
            mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
            return f"data:{mime};base64,{base64.b64encode(raw).decode('utf-8')}"

    if isinstance(image_obj, dict):
        if "bytes" in image_obj:
            image_obj = Image.open(io.BytesIO(image_obj["bytes"]))
        elif "image" in image_obj:
            image_obj = image_obj["image"]

    if isinstance(image_obj, Image.Image):
        buf = io.BytesIO()
        image_obj.convert("RGB").save(buf, format="JPEG", quality=90)
        return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"

    raise TypeError(f"Unsupported image payload type: {type(image_obj)!r}")


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content", "")
        if not isinstance(content, list):
            normalized.append(msg)
            continue

        normalized_content: list[dict[str, Any]] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type in ("image", "image_pil"):
                data_url = _image_to_data_url(item.get("image"))
                normalized_content.append({"type": "image_url", "image_url": {"url": data_url}})
            elif item_type == "image_url":
                normalized_content.append(item)
            elif item_type == "text":
                normalized_content.append({"type": "text", "text": str(item.get("text", ""))})

        normalized.append({**msg, "content": normalized_content})

        # print(f"[rm_reward] Normalized message content: {normalized_content}")
    return normalized


def _rm_call_messages(
    messages: list[dict[str, Any]],
    model_name: str,
    url: str,
    timeout_s: float,
    max_tokens: int,
    temperature: float,
) -> str:
    payload = {
        "model": model_name,
        "messages": _normalize_messages(messages),
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    last_err = None
    for attempt in range(2):
        t0 = time.time()
        try:
            resp = _get_session().post(url, json=payload, timeout=(5, timeout_s))
            dt = time.time() - t0

            if resp.status_code != 200:
                print(f"[rm_reward pid={os.getpid()}] HTTP {resp.status_code} in {dt:.2f}s: {resp.text[:1000]}")
                last_err = RuntimeError(f"HTTP {resp.status_code}")
                time.sleep(0.2 * (2 ** attempt))
                continue

            try:
                data = resp.json()
            except Exception as e:
                print(f"[rm_reward pid={os.getpid()}] JSON decode failed in {dt:.2f}s: {resp.text[:1000]}")
                last_err = e
                time.sleep(0.2 * (2 ** attempt))
                continue

            if "choices" not in data:
                print(f"[rm_reward pid={os.getpid()}] Missing 'choices' in {dt:.2f}s. keys={list(data.keys())} body={str(data)[:1000]}")
                last_err = KeyError("choices")
                time.sleep(0.2 * (2 ** attempt))
                continue

            content = data["choices"][0]["message"].get("content", "")
            if isinstance(content, list):
                text_parts = []
                for item in content:
                    if isinstance(item, dict):
                        text_parts.append(str(item.get("text", "")))
                    else:
                        text_parts.append(str(item))
                return "\n".join(text_parts)
            return str(content)

        except Exception as e:
            dt = time.time() - t0
            print(f"[rm_reward pid={os.getpid()}] Exception in {dt:.2f}s: {repr(e)}")
            last_err = e
            time.sleep(0.2 * (2 ** attempt))

    print(f"[rm_reward] Failed after retries. last_err={repr(last_err)}")
    return ""


def _rm_call_model(
    prompt: str,
    model_name: str = DEFAULT_TEXT_RM_MODEL,
    url: str = DEFAULT_RM_URL,
    timeout_s: float = 60.0,
) -> str:
    return _rm_call_messages(
        messages=[{"role": "user", "content": prompt + "/no_think"}],
        model_name=model_name,
        url=url,
        timeout_s=timeout_s,
        max_tokens=256,
        temperature=0.0,
    )


def rm_reward(
    prompt: str,
    model_name: str = DEFAULT_TEXT_RM_MODEL,
    url: str = DEFAULT_RM_URL,
    timeout_s: float = 60.0,
) -> float:
    last_err = None
    for attempt in range(2):
        t0 = time.time()
        try:            
            response_text = _rm_call_model(prompt, model_name=model_name, url=url, timeout_s=timeout_s)
            # print(f"[rm_reward pid={os.getpid()}] return rm_response:{response_text}")
            result = _parse_score(response_text)
            print(f"[rm_reward pid={os.getpid()}] return rm_reward:{result}")
            return result

        except Exception as e:
            dt = time.time() - t0
            print(f"[rm_reward pid={os.getpid()}] Exception in {dt:.2f}s: {repr(e)}")
            last_err = e
            time.sleep(0.2 * (2 ** attempt))

    print(f"[rm_reward] Failed after retries, return 0.0. last_err={repr(last_err)}")
    return 0.0


def rm_reward_full(prompt: str) -> tuple[float, str]:
    last_err = None
    for attempt in range(2):
        t0 = time.time()
        try:
            response_text = _rm_call_model(prompt)
            if not response_text:
                print(f"[rm_reward_full pid={os.getpid()}] Empty response")
                return 0.0, ""

            # 匹配 SCORE
            m_score = re.search(r"SCORE\s*=\s*(\d+(?:\.\d+)?)", response_text)
            # 匹配 board_direction
            m_board_direction = re.search(r"board_direction\s*=\s*([^,，\s]+)", response_text)
            board_direction = m_board_direction.group(1) if m_board_direction else ""

            # SCORE 处理
            if not m_score:
                print(f"[rm_reward_full pid={os.getpid()}] No SCORE found, content={response_text!r}")
                return 0.0, board_direction

            try:
                result = float(m_score.group(1)) / 100.0
            except Exception:
                print(f"[rm_reward_full pid={os.getpid()}] Invalid SCORE value: {m_score.group(1)!r}")
                return 0.0, board_direction

            print(f"[rm_reward_full pid={os.getpid()}] return rm_reward:{result} and board_direction={board_direction}")
            return result, board_direction

        except Exception as e:
            dt = time.time() - t0
            print(f"[rm_reward_full pid={os.getpid()}] Exception in {dt:.2f}s: {repr(e)}")
            last_err = e
            time.sleep(0.2 * (2 ** attempt))

    print(f"[rm_reward_full] Failed after retries, return 0.0. last_err={repr(last_err)}")
    return 0.0, ""


def rm_reward_batch(
    prompts: list[str],
    max_workers: int = 16,
    model_name: str = DEFAULT_TEXT_RM_MODEL,
    url: str = DEFAULT_RM_URL,
    timeout_s: float = 60.0,
) -> list[float]:
    """Batch helper over single-request API with client-side concurrency."""
    worker_num = max(1, int(max_workers))
    if worker_num == 1:
        return [rm_reward(prompt, model_name=model_name, url=url, timeout_s=timeout_s) for prompt in prompts]

    with ThreadPoolExecutor(max_workers=worker_num) as executor:
        return list(
            executor.map(
                lambda prompt: rm_reward(prompt, model_name=model_name, url=url, timeout_s=timeout_s),
                prompts,
            )
        )
    

def rm_reward_full_batch(prompts: list[str], max_workers: int = 16) -> list[tuple[float, str]]:
    """Batch helper for rm_reward_full with concurrency."""
    worker_num = max(1, int(max_workers))
    if worker_num == 1:
        return [rm_reward_full(prompt) for prompt in prompts]

    with ThreadPoolExecutor(max_workers=worker_num) as executor:
        return list(executor.map(rm_reward_full, prompts))


def rm_reward_messages(
    messages: list[dict[str, Any]],
    model_name: str = DEFAULT_VLM_RM_MODEL,
    url: str = DEFAULT_RM_URL,
    timeout_s: float = 60.0,
) -> float:
    response_text = _rm_call_messages(
        messages=messages,
        model_name=model_name,
        url=url,
        timeout_s=timeout_s,
        max_tokens=512,
        temperature=0.0,
    )
    # print(f"[rm_reward_messages pid={os.getpid()}] response_text={response_text!r}")
    return _parse_score(response_text)


def rm_reward_messages_batch(
    messages_list: list[list[dict[str, Any]]],
    max_workers: int = 16,
    model_name: str = DEFAULT_VLM_RM_MODEL,
    url: str = DEFAULT_RM_URL,
    timeout_s: float = 60.0,
    **kwargs
) -> list[float]:
    worker_num = max(1, int(max_workers))

    rm_timeout_s = kwargs.get("rm_timeout_s", timeout_s)
    rm_url = kwargs.get("rm_api_url", url)
    rm_type = kwargs.get("rm_type", "vl")

    rm_model_name = model_name
    if rm_type is not None:
        rm_type = rm_type.lower().strip()
        if rm_type not in {"text", "vl"}:
            raise ValueError(f"Unsupported rm_type={rm_type!r}, expected 'text' or 'vl'")
        if rm_type == "text":
            rm_model_name = kwargs.get("rm_text_model", DEFAULT_TEXT_RM_MODEL)
        elif rm_type == "vl":
            rm_model_name = kwargs.get("rm_vl_model", DEFAULT_VLM_RM_MODEL)

    if worker_num == 1:
        return [
            rm_reward_messages(messages, model_name=rm_model_name, url=rm_url, timeout_s=rm_timeout_s)
            for messages in messages_list
        ]

    with ThreadPoolExecutor(max_workers=worker_num) as executor:
        return list(
            executor.map(
                lambda messages: rm_reward_messages(messages, model_name=rm_model_name, url=rm_url, timeout_s=rm_timeout_s),
                messages_list,
            )
        )
