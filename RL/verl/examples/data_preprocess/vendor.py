import argparse
import json
import random
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import datasets
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[4]
RAW_DATA_DIR = PROJECT_DIR / "RL/data/dms_raw"

USER_PROMPT = """
请判断图像中指定位置的材质，并生成一句电商描述。
问题：{question}
""".strip()

FEATURES = datasets.Features({
    "data_source": datasets.Value("string"),
    "prompt": [{"role": datasets.Value("string"), "content": datasets.Value("string")}],
    "images": [datasets.Image()],
    "ability": datasets.Value("string"),
    "reward_model": {
        "style": datasets.Value("string"),
        "ground_truth": datasets.Value("string"),
    },
})


def build_prompt(question: str):
    return f"<image>\n {USER_PROMPT.format(question=question)}"


def load_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def question_text(question):
    return question.strip().removesuffix("只回答材质名。").rstrip()


def load_splits(data_dir, test_samples):
    stage2 = data_dir / "stage2"
    full = defaultdict(list)
    paths_by_name = defaultdict(set)
    for item in load_json(data_dir / "final.json"):
        path = Path(item["imagePath"])
        full[path].extend(item["qa_pairs"])
        paths_by_name[path.name].add(path)

    described = defaultdict(list)
    vendor_paths = {}
    for item in load_json(stage2 / "vendor.json"):
        name = Path(item["imagePath"]).name
        paths = paths_by_name[name]
        if len(paths) != 1:
            raise ValueError(f"Expected one source path for stage2 image {name}, found {len(paths)}")
        path = next(iter(paths))
        vendor_paths[name] = path
        described[path].extend(item["qa_pairs"])

    with test_samples.open(encoding="utf-8") as file:
        excluded = {
            (vendor_paths[Path(sample["vendor_image_path"]).name], question_text(sample["question"]))
            for sample in map(json.loads, file)
        }

    splits = {"train": [], "validation": []}
    sources = {}
    excluded_keys = set()
    excluded_rows = 0
    for path, original in full.items():
        candidates = defaultdict(list)
        replacements = defaultdict(list)
        for qa in original:
            candidates[(question_text(qa["question"]), qa["standard_answer"])].append(qa)

        for qa in described.pop(path, []):
            question = question_text(qa["question"])
            key = (question, qa["standard_answer"])
            matches = candidates[key]
            if not matches:
                raise ValueError(f"Stage2 QA absent from final.json: {path} / {question}")
            match_index = next(
                (index for index, row in enumerate(matches)
                 if row["cot_reasoning"].strip() == qa["cot_reasoning"].strip()),
                0,
            )
            matches.pop(match_index)
            replacements[key].append({**qa, "_stage2": True})

        split = "validation" if path.parent.name == "validation" else "train"
        for (question, material), rows in candidates.items():
            rows.extend(replacements[(question, material)])
            if (path, question) in excluded:
                excluded_keys.add((path, question))
                excluded_rows += len(rows)
                continue

            for qa in rows:
                has_description = qa.get("_stage2", False)
                image_key = (path, has_description)
                sources[image_key] = stage2 / "10k_images" / path.name if has_description else None
                description = qa["final_answer"] if has_description else ""
                splits[split].append((image_key, {
                    "data_source": "vendor",
                    "prompt": [{"role": "user", "content": build_prompt(question)}],
                    "ability": "material",
                    "reward_model": {
                        "style": "rule",
                        "ground_truth": (
                            f"cot:{qa['cot_reasoning']}\n"
                            f"material:{material}\n"
                            f"description:{description}\n"
                            f"question:{question}"
                        ),
                    },
                }))

    if excluded_keys != excluded:
        raise ValueError(f"Unmatched test pairs: {len(excluded - excluded_keys)}")
    print(f"Excluded {excluded_rows} rows covering {len(excluded_keys)} test pairs.", flush=True)
    return splits, sources


def prepare_images(sources, images_root, cache, workers):
    encoded_paths = {}
    for index, key in enumerate(sources):
        encoded_paths[key] = cache / f"{index}.png"

    def encode(key):
        path, _ = key
        source = sources[key] or images_root / path.relative_to("DMS_v1")
        with Image.open(source) as image:
            resized = image.resize((640, 360), Image.Resampling.LANCZOS)
            if resized.mode not in {"1", "L", "LA", "I", "I;16", "P", "RGB", "RGBA"}:
                resized = resized.convert("RGB")
            resized.save(encoded_paths[key], format="PNG", compress_level=1)

    print(f"Resizing {len(sources)} image sources.", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for count, _ in enumerate(executor.map(encode, sources), 1):
            if count % 5000 == 0:
                print(f"Resized {count}/{len(sources)} image sources.", flush=True)
    return encoded_paths


def write_parquet(rows, encoded_paths, output):
    schema = FEATURES.arrow_schema
    batch_size = 128
    with pq.ParquetWriter(output, schema) as writer:
        for start in range(0, len(rows), batch_size):
            batch = [
                {**record, "images": [{"bytes": encoded_paths[image_key].read_bytes(), "path": None}]}
                for image_key, record in rows[start:start + batch_size]
            ]
            writer.write_table(pa.Table.from_pylist(batch, schema=schema))
            if (start // batch_size + 1) % 100 == 0:
                print(f"{output.name} wrote {start + len(batch)}/{len(rows)} rows.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Prepare DMS vendor train and validation Parquet files.")
    parser.add_argument("--data_dir", type=Path, default=RAW_DATA_DIR / "vqa_output_qwen3")
    parser.add_argument("--images_root", type=Path, help="DMS_v1 directory with extracted images/.")
    parser.add_argument("--test_samples", type=Path, default=RAW_DATA_DIR / "test_samples.jsonl")
    parser.add_argument("--local_dir", type=Path, default=PROJECT_DIR / "RL/data/dms_stage2")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    splits, sources = load_splits(args.data_dir, args.test_samples)
    for name, rows in splits.items():
        random.Random(16).shuffle(rows)
        print(f"{name}: {len(rows)} rows.", flush=True)

    args.local_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="dms-vendor-") as workspace:
        workspace = Path(workspace)
        images_root = args.images_root or args.data_dir.parent / "DMS_v1"
        if args.images_root is None and not (images_root / "images").is_dir():
            print(f"Extracting {images_root / 'images.rar'}.", flush=True)
            subprocess.run(["bsdtar", "-xf", images_root / "images.rar", "-C", workspace], check=True)
            images_root = workspace

        cache = workspace / "resized"
        cache.mkdir()
        encoded_paths = prepare_images(sources, images_root, cache, args.workers)
        with TemporaryDirectory(dir=args.local_dir) as staging:
            for name, rows in splits.items():
                write_parquet(rows, encoded_paths, Path(staging) / f"{name}.parquet")
            for name in splits:
                filename = f"{name}.parquet"
                (Path(staging) / filename).replace(args.local_dir / filename)
    print(f"Saved Parquet files to {args.local_dir}.", flush=True)


if __name__ == "__main__":
    main()
