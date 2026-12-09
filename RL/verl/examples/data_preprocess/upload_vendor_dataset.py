import argparse
import fcntl
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, get_token
from huggingface_hub.utils import validate_repo_id


PROJECT_DIR = Path(__file__).resolve().parents[4]
DEFAULT_DATA_DIR = PROJECT_DIR / "RL/data/dms_stage2"
SPLITS = ("train", "validation")
GIB = 1024 ** 3


def plan_shards(parquet, target_bytes):
    shards = []
    groups = []
    size = 0
    for index in range(parquet.num_row_groups):
        group = parquet.metadata.row_group(index)
        group_size = sum(group.column(i).total_compressed_size for i in range(group.num_columns))
        if groups and size + group_size > target_bytes:
            shards.append(groups)
            groups = []
            size = 0
        groups.append(index)
        size += group_size
    if groups:
        shards.append(groups)
    return shards


def prepare_split(parquet, split, folder, target_bytes):
    plan = plan_shards(parquet, target_bytes)
    paths = []
    for index, groups in enumerate(plan):
        path = folder / f"{split}-{index:05d}-of-{len(plan):05d}.parquet"
        paths.append(path)
        if path.exists():
            continue
        temporary = path.with_suffix(".partial")
        with pq.ParquetWriter(temporary, parquet.schema_arrow, compression="snappy") as writer:
            for group in groups:
                writer.write_table(parquet.read_row_group(group))
        temporary.replace(path)
        print(f"{split}: {index + 1}/{len(plan)} 分片已生成", flush=True)
    return paths


def prepare_dataset(source_dir, staging, target_bytes, repo_id):
    sources = {split: (source_dir / f"{split}.parquet").resolve() for split in SPLITS}
    config = {"repo_id": repo_id, "target_bytes": target_bytes, "sources": {}}
    for split, path in sources.items():
        stat = path.stat()
        config["sources"][split] = {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    manifest = staging / ".sources.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != config:
            raise ValueError("目标仓库、输入文件或分片大小已变更，请使用新的 --staging-dir。")
    else:
        temporary = manifest.with_suffix(".partial")
        temporary.write_text(json.dumps(config, indent=2), encoding="utf-8")
        temporary.replace(manifest)

    folder = staging / "data"
    folder.mkdir(exist_ok=True)
    card = ["---", "configs:", "- config_name: default", "  data_files:"]
    counts = []
    upload_paths = ["README.md"]
    for split, path in sources.items():
        parquet = pq.ParquetFile(path)
        if not parquet.metadata.num_rows:
            raise ValueError(f"空数据集：{path}")
        shards = prepare_split(parquet, split, folder, target_bytes)
        paths = [shard.relative_to(staging).as_posix() for shard in shards]
        upload_paths.extend(paths)
        card.extend([f"  - split: {split}", "    path:"])
        card.extend(f"    - {path}" for path in paths)
        counts.append(f"- {split}: {parquet.metadata.num_rows:,} rows")

    card.extend([
        "---", "", "# DMS Material Recognition", "",
        "This dataset contains image-based material recognition questions, reference reasoning and",
        "material labels. Stage 2 examples also include product descriptions.", "",
        *counts, "",
        "The annotations are derived from the Dense Material Segmentation dataset by",
        "Paul Upchurch and Ransen Niu (ECCV 2022). [Paper](https://arxiv.org/abs/2207.10614)",
        "The DMS annotations are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).",
        "The embedded RGB images retain their respective original licenses.",
        "[Open Images](https://storage.googleapis.com/openimages/web/index.html)",
        "",
    ])
    readme = staging / "README.md"
    text = "\n".join(card)
    if not readme.exists() or readme.read_text(encoding="utf-8") != text:
        readme.write_text(text, encoding="utf-8")
    return upload_paths


def main():
    parser = argparse.ArgumentParser(description="自动分批上传 DMS Parquet 分片到 Hugging Face。")
    parser.add_argument("repo_id", help="Hugging Face 仓库名，例如 username/dms-material-recognition")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--staging-dir", type=Path, help="分片和续传缓存的本地目录")
    parser.add_argument("--shard-gib", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=2, help="每批最多上传的 Parquet 分片数（默认 2）")
    parser.add_argument("--prepare-only", action="store_true", help="生成分片但不连接 Hugging Face")
    args = parser.parse_args()
    validate_repo_id(args.repo_id)
    if "/" not in args.repo_id or not args.shard_gib > 0:
        parser.error("请使用 namespace/dataset 格式的仓库名和正数分片大小。")
    if args.batch_size < 1:
        parser.error("--batch-size 必须至少为 1。")
    staging = args.staging_dir or PROJECT_DIR / ".hf-upload" / args.repo_id

    if not args.prepare_only:
        token = get_token()
        if not token:
            parser.error("请先用 hf auth login 登录，或设置 HF_TOKEN。")
        api = HfApi(token=token)
        api.create_repo(args.repo_id, repo_type="dataset", private=True, exist_ok=True)
        if not api.repo_info(args.repo_id, repo_type="dataset").private:
            parser.error("目标仓库已公开，请使用私有数据集仓库。")

    staging.mkdir(parents=True, exist_ok=True)
    with (staging / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("已有进程正在使用这个分片目录，请先停止旧任务或等它结束。")
        paths = prepare_dataset(args.data_dir, staging, int(args.shard_gib * GIB), args.repo_id)
        if args.prepare_only:
            print(f"分片保存在 {staging}")
            return

        readme, *shards = paths
        remote = set(api.list_repo_files(args.repo_id, repo_type="dataset"))
        pending = [path for path in shards if path not in remote]

        while pending or readme not in remote:
            batch = pending[:args.batch_size]
            print(f"本批上传 {len(batch)} 个分片。", flush=True)
            if len(pending) <= args.batch_size:
                batch.append(readme)
            for path in batch:
                print(f"  {path}", flush=True)
            api.upload_folder(
                repo_id=args.repo_id,
                folder_path=staging,
                repo_type="dataset",
                allow_patterns=batch,
            )
            remote = set(api.list_repo_files(args.repo_id, repo_type="dataset"))
            if missing := set(batch) - remote:
                raise RuntimeError(f"本批文件尚未出现在远端：{sorted(missing)}")
            pending = [path for path in pending if path not in remote]
            print(f"远端已有 {len(shards) - len(pending)}/{len(shards)} 个分片。", flush=True)

        print(f"数据集已上传到 https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
