# RL Training with GRPO and a Real-Time Judge

[中文](README_ZH.md)

GRPO uses **seven A100 80 GB GPUs on a single machine**. Start the Qwen3-VL-8B-Instruct reward model on GPU `6`, then run training on GPUs `0–5`. [Training environment installation reference](verl/scripts/install_vllm_sglang_mcore.sh)

## 1. Download and Merge the Data Shards

The training data comes from the public `Cinephile28/Material-CoT` dataset. The shards under `data/` use the veRL fields `prompt`, `images`, `data_source`, and `reward_model.ground_truth`. [Material-CoT](https://huggingface.co/datasets/Cinephile28/Material-CoT)

From the project root, enter `RL/verl/`. Merge the 34 training shards into `train.parquet` and the six validation shards into `validation.parquet` to preserve the original split. The commands below use PyArrow to merge the data in batches. Allow enough disk space for both the shards and the merged files. Set `MATERIAL_COT_REVISION` to pin the dataset revision. [PyArrow ParquetWriter](https://arrow.apache.org/docs/15.0/python/generated/pyarrow.parquet.ParquetWriter.html)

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

If you have `train.parquet` and `test.parquet` from the original experiment, point `TRAIN_DATA_PATH` and `VAL_DATA_PATH` to those files, respectively. To build the dataset from raw annotations, put `vqa_output_qwen3/`, `DMS_v1/`, and `test_samples.jsonl` in `RL/data/dms_raw/`. The preprocessing script uses `test_samples.jsonl` to exclude evaluation samples. Run `vendor.py` to write the output to `RL/data/dms_stage2/`. You can also specify existing data locations with `--data_dir`, `--images_root`, and `--test_samples`. [veRL data preprocessing script](verl/examples/data_preprocess/vendor.py)

## 2. Start the Reward Model

In a separate terminal, enter `RL/verl/` and run the Bash script below. By default it uses GPU `6`, loads the model from `models/Qwen3-VL-8B-Instruct/` at the project root, and listens on `0.0.0.0:2232`. Set `MODEL_PATH` if the model is stored elsewhere.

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

## 3. Run the Original Training Script

From `RL/verl/`, `train.sh` loads `../data/material-cot/train.parquet`, `../data/material-cot/validation.parquet`, and the SFT export at `../../SFT/LlamaFactory/saves/Qwen3-VL-4B-lora2`. It writes checkpoints to `./checkpoints/Verl/qwen3-vl-4b-rl-stage`. To override these paths, set `TRAIN_DATA_PATH`, `VAL_DATA_PATH`, `MODEL_PATH`, or `CHECKPOINT_DIR`. Training calls the judge at `http://localhost:2232/v1/chat/completions`. If you override `RM_VL_MODEL`, use the same served model name in the training and judge terminals. [GRPO launch script](verl/examples/grpo_trainer/train.sh) · [SFT model merging](../SFT/README_en.md#train-and-merge)

The existing `train.sh` uses GPUs `0–5` and a rollout tensor parallel size of `2`. If you use W&B, configure credentials in your environment and remove the placeholder assignment from the script.

Once the judge is running, run the following commands from the project root in another terminal.

```bash
cd RL/verl
bash examples/grpo_trainer/train.sh
```

To export the model, activate the veRL training environment, enter the outer `RL/verl/` directory from the project root, and run `verl/trainer/merge.py` directly. In `PYTHONPATH`, `./verl` points to the inner directory and `.` points to the outer directory so the script can import the `verl` package.

The script's paths are relative to `RL/verl/`. It reads the checkpoint from `./checkpoints/Verl/qwen3-vl-4b-rl-stage/global_step_100/actor` and the model configuration from its `huggingface/` subdirectory by default. It exports the result to `./model_rl_100`. If the training output directory or checkpoint step changes, update both `local_dir` and `hf_model_config_path` in the script. [Merge script](verl/verl/trainer/merge.py)

```bash
cd RL/verl
export PYTHONPATH=./verl:.:$PYTHONPATH
python verl/trainer/merge.py
```
