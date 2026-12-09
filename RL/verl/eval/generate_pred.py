import argparse
import json
import math
import os
import sys
import subprocess
from pathlib import Path
from typing import List, Optional

import yaml
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import io
from typing import Any, Dict
import re

def extract_coords(pred_text: str):
    m = re.search(r"\\?boxed\{\s*\(?\s*([+-]?\d*\.?\d+)\s*,\s*([+-]?\d*\.?\d+)\s*\)?\s*\}", pred_text)
    if not m:
        return None
    try:
        x = float(m.group(1))
        y = float(m.group(2))
        return x, y
    except Exception:
        return None

def extract_bbox(label_text: str):
    m = re.search(r'[\d\.\-]+\s*,\s*[\d\.\-]+\s*,\s*[\d\.\-]+\s*,\s*[\d\.\-]+', label_text)
    if not m:
        return None
    coords = m.group(0).split(',')
    try:
        x1, y1, x2, y2 = map(float, coords)
        print(f"Extracted bbox: {x1}, {y1}, {x2}, {y2}")
        return x1, y1, x2, y2
    except Exception:
        return None

def draw_point_and_bbox(image: Image.Image, coords: tuple, bbox: Optional[tuple], draw_point: bool = True, draw_bbox: bool = True) -> Image.Image:
    draw = ImageDraw.Draw(image)
    w, h = image.size
    x, y = coords

    # scaled coordinates (dataset uses 0..1000 normalized coords)
    px = int(round(x) * w / 1000)
    py = int(round(y) * h / 1000)

    # draw bbox if requested and bbox is valid
    if draw_bbox and bbox:
        try:
            x1, y1, x2, y2 = bbox
            bx1 = int(round(x1) * w / 1000)
            by1 = int(round(y1) * h / 1000)
            bx2 = int(round(x2) * w / 1000)
            by2 = int(round(y2) * h / 1000)
            draw.rectangle([bx1, by1, bx2, by2], outline=(0, 255, 0), width=2)
        except Exception:
            pass

    # draw point if requested
    if draw_point:
        r = max(3, int(min(w, h) * 0.01))
        draw.ellipse((px - r, py - r, px + r, py + r), fill=(255, 0, 0))
        try:
            font = ImageFont.load_default()
        except Exception:
            font = None
        label = f"({px},{py})"
        text_x = px + r + 2
        text_y = py - r - 2
        draw.text((text_x, text_y), label, fill=(255, 255, 255), font=font)

    return image

def to_pil(x):
    # 0) already PIL
    if isinstance(x, Image.Image):
        return x.convert("RGB")

    # 1) bytes -> PIL
    if isinstance(x, (bytes, bytearray)):
        return Image.open(io.BytesIO(x)).convert("RGB")

    # 2) dict -> try common keys
    if isinstance(x, dict):
        # bytes-like
        for k in ["bytes", "data", "image", "blob"]:
            if k in x and isinstance(x[k], (bytes, bytearray)):
                return Image.open(io.BytesIO(x[k])).convert("RGB")
        # path-like
        for k in ["path", "file", "filepath", "filename"]:
            if k in x and isinstance(x[k], str) and x[k]:
                return Image.open(x[k]).convert("RGB")
        # sometimes HF image dict is {"array": np.ndarray}
        if "array" in x:
            return to_pil(x["array"])
        raise TypeError(f"Unsupported dict image format. keys={list(x.keys())}")

    # 3) numpy array
    if isinstance(x, np.ndarray):
        arr = x

        # 3.1) object array: unwrap element(s) and recurse
        if arr.dtype == object:
            # very common: shape (1,) holds a dict or another ndarray
            if arr.size == 1:
                return to_pil(arr.item())
            # if it's a list of images, you probably should handle outside;
            # but as a fallback (pick first):
            return to_pil(arr.flat[0])

        # 3.2) handle CHW -> HWC
        if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
            arr = np.transpose(arr, (1, 2, 0))

        # 3.3) float -> uint8
        if arr.dtype != np.uint8:
            arr = arr.astype(np.float32)
            if arr.max() <= 1.0:
                arr = arr * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        # 3.4) channel handling
        if arr.ndim == 2:
            return Image.fromarray(arr, mode="L").convert("RGB")
        if arr.ndim == 3 and arr.shape[2] == 1:
            return Image.fromarray(arr.squeeze(2), mode="L").convert("RGB")
        if arr.ndim == 3 and arr.shape[2] == 4:
            return Image.fromarray(arr, mode="RGBA").convert("RGB")

        return Image.fromarray(arr).convert("RGB")

    raise TypeError(f"Unsupported image type in parquet: {type(x)}")



def extract_user_text(prompt_field: Any) -> str:
    """
    Your parquet 'prompt' is like:
      [{"role":"user","content": "..."}]
    """
    if isinstance(prompt_field, list):
        # find last user content
        for msg in reversed(prompt_field):
            if isinstance(msg, dict) and msg.get("role") == "user":
                return str(msg.get("content", ""))
        # fallback
        return str(prompt_field[-1].get("content", "")) if prompt_field else ""
    # fallback
    return str(prompt_field)


def build_vllm_input(processor, user_text: str, images: Optional[List[Image.Image]] = None) -> Dict[str, Any]:
    # Build messages in HF multimodal chat-template style.
    # vLLM example uses {"type":"image","image": url} placeholders + multi_modal_data with real PIL images. :contentReference[oaicite:2]{index=2}
    content = []
    if images:
        # placeholders: value usually URL/path; using a dummy string is fine because real pixels go via multi_modal_data
        for _ in images:
            content.append({"type": "image", "image": "dummy"})
    content.append({"type": "text", "text": user_text})

    # SYSTEM_PROMPT = "You are a helpful assistant."

    SYSTEM_PROMPT = '''
你是一名视觉材质分析助手。

任务：
1. 分析图像指定区域的视觉特征
2. 推理材质类别
3. 生成一句简洁自然的电商风格描述

要求：
- reasoning基于视觉信息。给出材质推理过程，以<think><SUMMARY></SUMMARY><CAPTION></CAPTION><REASONING></REASONING><CONCLUSION></CONCLUSION></think>的格式。其中：
     - <SUMMARY>简要总结图像内容，突出与材质相关的视觉特征</SUMMARY>
     - <CAPTION>对图像中指定坐标处的视觉细节进行描述，突出与材质相关的特征</CAPTION>
     - <REASONING>基于视觉特征进行材质推理，说明为什么这些特征指向某种材质</REASONING>
     - <CONCLUSION>给出最终的材质判断结果</CONCLUSION>
- description符合材质属性
- description控制在40字以内
- 不要夸张营销
- 输出格式严格一致

material必须从以下类别中选择：
Fabric/cloth
Carpet/rug
Paint/plaster/enamel
Plastic, non-clear
Wood
Glass
Tile
Metal
Leather
Ceramic
Paper
Cardboard
Mirror
Water
Stone, polished
Stone, natural
Concrete
Rubber/latex
Food
Foliage
Sky
Snow
Ice

输出格式：

<think>
...(reasoning过程，必须包含对图像视觉特征的分析和推理过程。必须包含对材质类别的分析和推理过程。可以包含对图像中其他元素的分析，但必须与材质分析相关。必须包含对最终描述的分析和推理过程。)
</think>
material: ...
description: ...

    '''.strip()


    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]

    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    mm_data = {}
    if images:
        mm_data["image"] = images if len(images) > 1 else images[0]

    return {"prompt": prompt, "multi_modal_data": mm_data}

def as_list(x):
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def load_cfg(cfg_path: str) -> dict:
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as cf:
        try:
            cfg = yaml.safe_load(cf)
        except Exception as e:
            raise RuntimeError(f"Failed to parse config file as YAML: {cfg_path}. err={repr(e)}")
    return cfg or {}


def compute_out_file(args_out: str, model: str, parquet: str) -> Path:
    p = Path(args_out)
    model_name = Path(model).name.replace(os.sep, "_")
    parquet_stem = Path(parquet).parent.name

    # If args_out looks like a file (has .json or .jsonl suffix), use its name as filename
    if p.suffix.lower() in (".jsonl", ".json"):
        filename = p.name
        root = p.parent
    else:
        # treat args_out as a directory root; default filename is generate_prediction.json
        root = p
        filename = "generate_prediction.jsonl"

    out_dir = root / model_name / parquet_stem
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / filename


def resolve_image_save_dir(out_file: Path, save_image_dir: Optional[str]) -> Path:
    """
    Resolve where images should be saved for this run.

    - empty / None / "auto": out_file.parent / "images"
    - absolute path: use as-is
    - relative path: resolve under out_file.parent
    """
    s = (save_image_dir or "").strip()
    if not s or s.lower() == "auto":
        return out_file.parent / "images"

    p = Path(s)
    if p.is_absolute():
        return p
    return out_file.parent / p


def worker_run_one_model_all_parquets(args, model: str, parquets: List[str]):
    """
    子进程：加载一次模型，跑完所有 parquets。
    """
    # heavy imports only in worker
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    sampling = SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    processor = AutoProcessor.from_pretrained(model, trust_remote_code=True)
    llm = LLM(
        model=model,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_model_len,
        trust_remote_code=True,
    )

    # run all parquets
    for parquet in parquets:
        df = pd.read_parquet(parquet)
        if args.limit and args.limit > 0:
            df = df.iloc[: args.limit].copy()
        if args.world_size > 1:
            df = df.iloc[args.rank::args.world_size].reset_index(drop=True)

        n = len(df)
        steps = math.ceil(n / args.batch)

        out_file = compute_out_file(args.out, model, parquet)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        # image dir defaults to the same output folder tree as generate_prediction.jsonl
        if args.save_image:
            save_image_dir_run = resolve_image_save_dir(out_file, args.save_image_dir)
            save_image_dir_run.mkdir(parents=True, exist_ok=True)
        else:
            save_image_dir_run = None

        with open(out_file, "w", encoding="utf-8") as f:
            base_id = args.rank * 10_000_000
            global_idx = 0

            for s in range(steps):
                chunk = df.iloc[s * args.batch : (s + 1) * args.batch]

                llm_inputs = []
                metas = []

                for _, row in chunk.iterrows():
                    user_text = extract_user_text(row.get("prompt"))
                    images_raw = row.get("images", None)

                    images: Optional[List[Image.Image]] = None
                    if images_raw is not None:
                        if isinstance(images_raw, np.ndarray) and images_raw.dtype == object:
                            images_raw = images_raw.tolist()
                        if isinstance(images_raw, list):
                            images = [to_pil(im) for im in images_raw]
                        else:
                            images = [to_pil(images_raw)]

                    image_path = ""
                    if args.save_image and save_image_dir_run and images and len(images) > 0:
                        img_id = base_id + global_idx
                        filename = f"{img_id:08d}.png"
                        image_path = str(save_image_dir_run / filename)
                        images[0].save(image_path, format="PNG")

                    llm_inputs.append(build_vllm_input(processor, user_text, images))

                    gt = ""
                    rm = row.get("reward_model", None)
                    if isinstance(rm, dict):
                        gt = rm.get("ground_truth", "") or ""

                    metas.append(
                        {
                            "id": base_id + global_idx,
                            "prompt_text": user_text,
                            "label": gt,
                            "data_source": row.get("data_source", ""),
                            "image_path": image_path,
                        }
                    )
                    global_idx += 1

                outputs = llm.generate(llm_inputs, sampling_params=sampling)

                for out, meta in zip(outputs, metas):
                    pred = out.outputs[0].text

                    coords = None
                    bbox = None
                    if args.draw_point:
                        coords = extract_coords(pred)
                    if args.draw_bbox:
                        bbox = extract_bbox(meta["label"])

                    rec = {
                        "id": meta["id"],
                        "prompt": meta["prompt_text"],
                        "predict": pred,
                        "label": meta["label"],
                        "data_source": meta["data_source"],
                        "image_path": meta.get("image_path", ""),
                    }

                    if (coords or bbox) and meta.get("image_path"):
                        img_path = meta.get("image_path")
                        try:
                            if os.path.exists(img_path):
                                im = Image.open(img_path).convert("RGB")
                                if args.draw_point or args.draw_bbox:
                                    im = draw_point_and_bbox(
                                        im, coords, bbox,
                                        draw_point=args.draw_point, draw_bbox=args.draw_bbox
                                    )
                                    im.save(img_path)
                        except Exception:
                            pass

                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        print(f"[worker] Done parquet={parquet} -> {out_file}")

    print(f"[worker] Done ALL parquets for model={model}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="./eval/config/generate_pred.yaml", help="path to yaml config")
    ap.add_argument("--cuda_visible_devices", default=None, help="optional override CUDA_VISIBLE_DEVICES for workers")

    # internal worker mode
    ap.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--model", default=None, help="(worker) model path")

    args = ap.parse_args()

    cfg = load_cfg(args.config)

    def _cfg(key, default=None):
        return cfg.get(key, default)

    # common args from cfg
    args.out = _cfg("out", "saves/generate_prediction.jsonl")
    args.tp = int(_cfg("tp", 1))
    args.gpu_mem = float(_cfg("gpu_mem", 0.85))
    max_model_len = _cfg("max_model_len")
    args.max_model_len = int(max_model_len) if max_model_len is not None else None
    args.max_tokens = int(_cfg("max_tokens", 1024))
    args.temperature = float(_cfg("temperature", 0.0))
    args.top_p = float(_cfg("top_p", 1.0))
    args.batch = int(_cfg("batch", 32))
    args.limit = int(_cfg("limit", 200))
    args.rank = int(_cfg("rank", 0))
    args.world_size = int(_cfg("world_size", 1))
    args.save_image = bool(_cfg("save_image", False))
    args.draw_point = bool(_cfg("draw_point", True))
    args.draw_bbox = bool(_cfg("draw_bbox", False))
    args.save_image_dir = _cfg("save_image_dir", "images")

    # lists
    parquets = as_list(cfg.get("parquets")) or as_list(cfg.get("parquet"))
    models = as_list(cfg.get("models")) or as_list(cfg.get("model"))

    assert parquets and all(isinstance(p, str) for p in parquets), f"bad parquets: {parquets}"
    assert models and all(isinstance(m, str) for m in models), f"bad models: {models}"

    if args._worker:
        if not args.model:
            raise ValueError("Worker mode requires --model")
        worker_run_one_model_all_parquets(args, args.model, parquets)
        return

    # launcher: one worker per model
    script_path = Path(__file__).resolve()
    for m in models:
        cmd = [
            sys.executable, str(script_path),
            "--config", args.config,
            "--_worker",
            "--model", m,
        ]

        env = os.environ.copy()
        cvd = _cfg("cuda_visible_devices", None)
        if args.cuda_visible_devices is not None:
            cvd = args.cuda_visible_devices
        if cvd:
            env["CUDA_VISIBLE_DEVICES"] = str(cvd)

        print(f"[launcher] spawn worker for model={m} (will run {len(parquets)} parquets)")
        subprocess.run(cmd, check=True, env=env)

    print("[launcher] All done.")


if __name__ == "__main__":
    main()
