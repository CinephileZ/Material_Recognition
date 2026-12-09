import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


PROJECT_DIR = Path(__file__).resolve().parents[4]
DEFAULT_PARQUET = PROJECT_DIR / "RL/data/material-cot/train.parquet"


def main():
    parser = argparse.ArgumentParser(description="导出 vendor Parquet 的前 3 条样本。")
    parser.add_argument("parquet", nargs="?", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output_dir = args.output_dir or PROJECT_DIR / f"extracted_{args.parquet.stem}_first3"
    parquet = pq.ParquetFile(args.parquet)
    batch = next(parquet.iter_batches(batch_size=3), None)
    if batch is None:
        parser.error(f"Parquet 文件没有样本：{args.parquet}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(batch.to_pylist()):
        sample_name = f"sample_{index:03d}"
        image_names = []
        for image_index, image in enumerate(row["images"]):
            image_name = f"{sample_name}_{image_index:02d}.png"
            (output_dir / image_name).write_bytes(image["bytes"])
            image_names.append(image_name)

        row["images"] = image_names
        row["record_index"] = index
        with (output_dir / f"{sample_name}.json").open("w", encoding="utf-8") as file:
            json.dump(row, file, ensure_ascii=False, indent=2)
            file.write("\n")

    print(f"已导出 {batch.num_rows} 条样本到 {output_dir}")


if __name__ == "__main__":
    main()
