# after adding vendor description

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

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


RAW_DATA_DIR = Path("data/material_stage2_raw")
PARQUET_SCHEMA = pa.schema([
    ("system", pa.string()),
    ("conversations", pa.list_(pa.struct([("from", pa.string()), ("value", pa.string())]))),
    ("images", pa.list_(pa.struct([("bytes", pa.binary()), ("path", pa.string())]))),
])
GROUND_TRUTH = re.compile(
    r"cot:(?P<reasoning>.*)\nmaterial:(?P<material>[^\n]+)\n"
    r"description:(?P<description>.*?)\nquestion:(?P<question>.+)",
    re.DOTALL,
)


def build_prompt(question: str):
    return f"""<image>\n {question}""".strip()


def build_record(question, cot, answer, description, image):
    return {
        "system": SYSTEM_PROMPT,
        "conversations": [
            {"from": "human", "value": build_prompt(question)},
            {"from": "gpt", "value": f"{cot}\n material: {answer}\n description: {description}"},
        ],
        "images": [image],
    }


def process_dataset(input_json: Path, image_dir: Path | None):
    with input_json.open(encoding="utf-8") as file:
        items = json.load(file)

    image_dirs = [image_dir] if image_dir else [
        input_json.parent / "10k_images",
        input_json.parent.parent / "10k_images",
        Path.cwd(),
    ]
    records = []
    missing_fields = 0
    for item in items:
        image_name = item.get("imagePath")
        if not image_name:
            print("Warning: skipping input item without imagePath.")
            continue

        candidates = (directory / image_name for directory in image_dirs)
        image_path = next((path for path in candidates if path.is_file()), None)
        if image_path is None:
            print(f"Warning: could not find image {image_name}, skipping.")
            continue
        try:
            with Image.open(image_path) as image:
                image.verify()
        except OSError as error:
            print(f"Warning: cannot read image {image_path}: {error}")
            continue

        for qa in item.get("qa_pairs", []):
            question = qa.get("question")
            answer = qa.get("standard_answer") or qa.get("cot_answer")
            if not question or not answer:
                missing_fields += 1
                continue

            cot = qa.get("cot_reasoning", "")
            description = qa.get("final_answer", "")
            records.append(build_record(question, cot, answer, description, image_path))

    if missing_fields:
        print(f"Skipped {missing_fields} rows without a question or answer.")
    return records


def write_parquet(records, output: Path):
    batch_size = 64
    with pq.ParquetWriter(output, PARQUET_SCHEMA) as writer:
        for start in range(0, len(records), batch_size):
            batch = [
                {**record, "images": [{"bytes": record["images"][0].read_bytes(), "path": None}]}
                for record in records[start:start + batch_size]
            ]
            writer.write_table(pa.Table.from_pylist(batch, schema=PARQUET_SCHEMA))


def convert_rl_shard(path: Path, writer: pq.ParquetWriter) -> int:
    columns = ["reward_model", "images"]
    rows_written = 0
    with pq.ParquetFile(path) as source:
        if set(columns).difference(source.schema_arrow.names):
            raise ValueError(f"{path}: expected reward_model and images columns.")

        for batch in source.iter_batches(batch_size=64, columns=columns):
            records = []
            for row_number, row in enumerate(batch.to_pylist(), start=rows_written + 1):
                reward_model = row["reward_model"] or {}
                reference = GROUND_TRUTH.fullmatch(reward_model.get("ground_truth") or "")
                if not reference or not reference["material"].strip() or not reference["question"].strip():
                    raise ValueError(f"{path}, row {row_number}: invalid Material-CoT ground truth.")
                images = row["images"]
                if not images or len(images) != 1 or not images[0]["bytes"]:
                    raise ValueError(f"{path}, row {row_number}: expected one embedded image.")

                records.append(build_record(
                    reference["question"],
                    reference["reasoning"],
                    reference["material"],
                    reference["description"],
                    {"bytes": images[0]["bytes"], "path": None},
                ))

            writer.write_table(pa.Table.from_pylist(records, schema=PARQUET_SCHEMA))
            rows_written += len(records)

    return rows_written


def convert_rl_training_data(inputs: list[Path], output_dir: Path):
    for path in inputs:
        if not path.is_file():
            raise ValueError(f"Parquet file does not exist: {path}")
    output = output_dir / "train.parquet"
    if output.exists():
        raise ValueError(f"Output already exists: {output}. Choose a new --local_dir.")

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as staging:
        temporary = Path(staging) / output.name
        total = 0
        with pq.ParquetWriter(temporary, PARQUET_SCHEMA) as writer:
            for path in inputs:
                rows = convert_rl_shard(path, writer)
                total += rows
                print(f"{path.name}: {rows:,} SFT rows", flush=True)
        if not total:
            raise ValueError("No SFT rows found in the input files.")
        temporary.replace(output)
    print(f"Saved {total:,} rows to {output}")


def main():
    parser = argparse.ArgumentParser(description="Convert vendor QA or Material-CoT training Parquet to LLaMA-Factory format.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--rl-parquet", nargs="+", type=Path, help="Material-CoT training shards or merged train.parquet.")
    inputs.add_argument("--input_json", type=Path, default=RAW_DATA_DIR / "vendor.json")
    parser.add_argument("--image_dir", type=Path, help="Directory containing the images referenced by imagePath.")
    parser.add_argument("--local_dir", type=Path, help="Output directory. Defaults to data/material_stage1 for RL input.")
    args = parser.parse_args()
    if args.rl_parquet:
        if args.image_dir is not None:
            parser.error("--image_dir is only used with vendor JSON input.")
        try:
            convert_rl_training_data(args.rl_parquet, args.local_dir or Path("data/material_stage1"))
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return

    args.local_dir = args.local_dir or Path("data/material_stage2")
    if not args.input_json.is_file():
        parser.error(f"JSON input does not exist: {args.input_json}. Set --input_json to the current vendor.json.")
    if args.image_dir is not None and not args.image_dir.is_dir():
        parser.error(f"Image directory does not exist: {args.image_dir}")

    records = process_dataset(args.input_json, args.image_dir)
    if len(records) < 2:
        parser.error("Need at least two valid QA rows to create both train and test splits.")

    random.Random(16).shuffle(records)
    split = int(len(records) * 0.8)
    args.local_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.local_dir) as staging:
        train_output = Path(staging) / "train.parquet"
        test_output = Path(staging) / "test.parquet"
        write_parquet(records[:split], train_output)
        write_parquet(records[split:], test_output)
        train_output.replace(args.local_dir / train_output.name)
        test_output.replace(args.local_dir / test_output.name)

    print(f"Saved {split} train rows and {len(records) - split} test rows to {args.local_dir}")


if __name__ == "__main__":
    main()
