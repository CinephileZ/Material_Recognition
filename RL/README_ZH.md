# RL 训练（GRPO 与实时 judge）

[English](README.md)

GRPO 使用单机 **7 张 A100 80GB**。先用 GPU `6` 启动 Qwen3-VL-8B-Instruct 奖励模型，再用 GPU `0–5` 运行六卡训练。 [训练环境安装参考](verl/scripts/install_vllm_sglang_mcore.sh)

## 1. 下载并整合数据分片

训练集来自公开数据集 `Cinephile28/Material-CoT`。`data/` 下的分片使用 veRL 的 `prompt`、`images`、`data_source` 和 `reward_model.ground_truth` 字段。 [Material-CoT](https://huggingface.co/datasets/Cinephile28/Material-CoT)

从项目根目录进入 `RL/verl/`。将数据集的 34 个训练分片合成 `train.parquet`，6 个验证分片合成 `validation.parquet`，保持原有划分。下面用 PyArrow 分批合并，磁盘需同时容纳分片和合并后的文件。需要固定数据版本时，设置 `MATERIAL_COT_REVISION`。 [PyArrow ParquetWriter](https://arrow.apache.org/docs/15.0/python/generated/pyarrow.parquet.ParquetWriter.html)

```bash
cd RL/verl
RL_DATA_DIR="${RL_DATA_DIR:-../data/material-cot}"
hf download Cinephile28/Material-CoT --repo-type dataset \
  --revision "${MATERIAL_COT_REVISION:-main}" --local-dir "$RL_DATA_DIR" \
  --include 'data/train-*.parquet' 'data/validation-*.parquet'

python - "$RL_DATA_DIR" <<'PY'
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

root = Path(sys.argv[1])
with TemporaryDirectory(dir=root) as staging:
    for split, count in (("train", 34), ("validation", 6)):
        shards = [root / "data" / f"{split}-{i:05d}-of-{count:05d}.parquet" for i in range(count)]
        output = Path(staging) / f"{split}.parquet"
        with pq.ParquetWriter(output, pq.read_schema(shards[0])) as writer:
            for shard in shards:
                with pq.ParquetFile(shard) as parquet:
                    for batch in parquet.iter_batches(batch_size=64):
                        writer.write_batch(batch)
    for split in ("train", "validation"):
        (Path(staging) / f"{split}.parquet").replace(root / f"{split}.parquet")
PY
```

手头已有原实验的 `train.parquet` 和 `test.parquet` 时，可以通过 `TRAIN_DATA_PATH` 和 `VAL_DATA_PATH` 指定这两个文件。从原始标注构建时，把 `vqa_output_qwen3/`、`DMS_v1/` 和用于排除评测样本的 `test_samples.jsonl` 放到项目内的 `RL/data/dms_raw/`。运行 `vendor.py` 后，输出位于 `RL/data/dms_stage2/`。也可用 `--data_dir`、`--images_root` 和 `--test_samples` 指定现有数据位置。 [veRL 数据预处理](verl/examples/data_preprocess/vendor.py)

## 2. 启动奖励模型

在单独的终端进入 `RL/verl/` 后运行下面的 Bash 脚本。默认用 GPU `6` 加载项目根目录 `models/Qwen3-VL-8B-Instruct/` 中的模型，监听 `0.0.0.0:2232`。模型放在其他位置时，设置 `MODEL_PATH`。

```bash
#!/bin/bash
set -euo pipefail

GPU_ID=${GPU_ID:-6}
MODEL_PATH=${MODEL_PATH:-../../models/Qwen3-VL-8B-Instruct}
RM_VL_MODEL=${RM_VL_MODEL:-Qwen/Qwen3-VL-8B-Instruct}
PORT=${PORT:-2232}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-5000}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.90}
TP_SIZE=${TP_SIZE:-1}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

echo "Starting vLLM RM server with:"
echo "  GPU_ID=${GPU_ID}"
echo "  MODEL_PATH=${MODEL_PATH}"
echo "  PORT=${PORT}"
echo "  MAX_MODEL_LEN=${MAX_MODEL_LEN}"
echo "  GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION}"
echo "  TP_SIZE=${TP_SIZE}"
echo "  MAX_NUM_SEQS=${MAX_NUM_SEQS}"

vllm serve "${MODEL_PATH}" \
  --served-model-name "${RM_VL_MODEL}" \
  --dtype auto \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --max-num-seqs "${MAX_NUM_SEQS}"
```

## 3. 运行原训练脚本

`train.sh` 从 `RL/verl/` 读取 `../data/material-cot/train.parquet`、`../data/material-cot/validation.parquet` 和 SFT 导出的 `../../SFT/LlamaFactory/saves/Qwen3-VL-4B-lora2`，将 checkpoint 写到 `./checkpoints/Verl/qwen3-vl-4b-rl-stage`。如需改路径，分别设置 `TRAIN_DATA_PATH`、`VAL_DATA_PATH`、`MODEL_PATH` 或 `CHECKPOINT_DIR`。训练通过 `http://localhost:2232/v1/chat/completions` 调用 judge。自定义 `RM_VL_MODEL` 时，在训练和 judge 两个终端使用同一个服务名。 [GRPO 启动脚本](verl/examples/grpo_trainer/train.sh) · [SFT 模型合并](../SFT/README.md#训练和合并)

现有 `train.sh` 已配置 GPU `0–5` 和 rollout tensor parallel size `2`。若使用 W&B，先在自己的运行环境中配置凭据并移除脚本的占位赋值。

等 judge 启动后，在另一个终端从项目根目录运行。

```bash
cd RL/verl
bash examples/grpo_trainer/train.sh
```

导出时，在 veRL 训练环境中从项目根目录进入外层 `RL/verl/`，直接执行内层的 `verl/trainer/merge.py`。`PYTHONPATH` 中的 `./verl` 是内层目录，`.` 是外层目录，供脚本导入 `verl` 包。

脚本中的路径均相对于 `RL/verl/`。默认从 `./checkpoints/Verl/qwen3-vl-4b-rl-stage/global_step_100/actor` 读取 checkpoint，从其 `huggingface/` 子目录读取模型配置，并导出到 `./model_rl_100`。训练输出目录或保存步数有变化时，同步修改脚本中的 `local_dir` 和 `hf_model_config_path`。 [合并脚本](verl/verl/trainer/merge.py)

```bash
cd RL/verl
export PYTHONPATH=./verl:.:$PYTHONPATH
python verl/trainer/merge.py
```
