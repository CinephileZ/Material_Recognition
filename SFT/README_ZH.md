# SFT 训练与 LoRA 合并

[English](README.md)

复现推理和评测时，可以直接使用已训练的 `material-sft` 权重。 [Hugging Face 模型](https://huggingface.co/Cinephile28/qwen3-vl-4b-material-sft)

原实验使用 Python **3.10.19** 和 LLaMA-Factory **0.9.4.dev0**。`SFT/LlamaFactory/` 使用同版本的上游提交 `b44f651`，支持 Python 3.10。原服务器安装的确切提交尚未确认。 [源码的 Python 版本要求](LlamaFactory/pyproject.toml)

## 准备第一阶段训练数据

已有原始 SFT 训练包时，将 `dataset_info.json` 和它引用的数据文件放到 `SFT/LlamaFactory/data/material_stage1/`，保留原来的 `test` 注册条目。`data/material_stage1` 相对于 `SFT/LlamaFactory/`。 [训练 YAML](LlamaFactory/examples/train_lora/lora_train.yaml)

从 RL 使用的 `Cinephile28/Material-CoT` 重建 SFT 数据时，**只运行 `data_preprocess.py --rl-parquet`**。它一次完成字段提取、SFT prompt 和答案组装、内嵌图片和 Parquet 写入。源分片里的空描述原样保留，图片沿用分片中的缩放版本。 [Material-CoT](https://huggingface.co/datasets/Cinephile28/Material-CoT) · [SFT 数据转换脚本](LlamaFactory/scripts/data_preprocess/data_preprocess.py)

在 Python 环境中安装 `pyarrow` 和 Pillow。尚未下载分片时，安装 `huggingface-hub==0.36.0`，用有读取权限的账号执行 `hf auth login`，然后从项目根目录下载训练分片。

```bash
hf download Cinephile28/Material-CoT --repo-type dataset \
  --revision "${MATERIAL_COT_REVISION:-main}" --local-dir RL/data/material-cot \
  --include 'data/train-*.parquet'
```

分片下载好后，从项目根目录执行这一条转换命令。手头已有合并后的训练文件时，把分片参数替换为 `../../RL/data/material-cot/train.parquet`。

```bash
cd SFT/LlamaFactory
python scripts/data_preprocess/data_preprocess.py \
  --rl-parquet ../../RL/data/material-cot/data/train-*.parquet \
  --local_dir data/material_stage1
```

转换结果是 `SFT/LlamaFactory/data/material_stage1/train.parquet`。在同一目录单独创建 `dataset_info.json`，填入以下内容。

```json
{
  "test": {
    "file_name": "train.parquet",
    "formatting": "sharegpt",
    "columns": {
      "system": "system",
      "messages": "conversations",
      "images": "images"
    }
  }
}
```

`test` 是现有训练 YAML 使用的注册名。LLaMA-Factory 按 `val_size: 0.1` 从转换后的数据划分验证集。

## 训练和合并

在配有 **A100 80GB** 的 Linux 服务器上运行，训练配置使用 DeepSpeed ZeRO-3。激活已安装 CUDA 版 PyTorch 的 Python 3.10.19 环境。原服务器上的环境名为 `factory`。

首次安装时，从项目根目录进入 `SFT/LlamaFactory/` 并安装依赖。

```bash
cd SFT/LlamaFactory
python -m pip install . 'transformers==4.57.1' 'deepspeed==0.16.9' 'wandb==0.23.0'
```

将 Qwen3-VL-4B-Instruct 放到项目根目录的 `models/Qwen3-VL-4B-Instruct/`。训练和合并 YAML 从 `SFT/LlamaFactory/` 读取 `../../models/Qwen3-VL-4B-Instruct`。底模或数据放在其他位置时，在 YAML 中填写实际路径，`dataset_dir` 指向包含 `dataset_info.json` 的目录。 [底模版本](../README.md#最终实验使用的模型版本)

先用 `wandb login` 登录自己的账号，或在当前 shell 中设置自己的 `WANDB_API_KEY`。在 `SFT/LlamaFactory/` 下运行训练命令。

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export WANDB_PROJECT="COT-SFT"
export WANDB_NAME="qwen3vl_4b_lora"
llamafactory-cli train examples/train_lora/lora_train.yaml
```

训练结束后在同一目录合并 LoRA。如果出现 `BrokenPipeError` 且本次训练的 `launcher.py` 进程仍在运行，先结束该进程。合并默认读取 `saves/material_stage1/checkpoint-200`，导出到 `saves/Qwen3-VL-4B-lora2`。要使用其他 checkpoint，在合并 YAML 中修改 `adapter_name_or_path`。

```bash
llamafactory-cli export examples/merge_lora/lora_merge.yaml
```

## 第二阶段原始 JSON 数据预处理

输入是 `vendor.json` 和它引用的 `10k_images/`，输出是打包了图片的 `train.parquet` 与 `test.parquet`，包含 `system`、`conversations` 和 `images` 列。脚本使用随机种子 16，按问答样本做 80/20 划分。 [SFT 数据转换脚本](LlamaFactory/scripts/data_preprocess/data_preprocess.py)

将第二阶段原始标注和图片放到 `SFT/LlamaFactory/data/material_stage2_raw/`，然后从项目根目录运行。Python 环境需要 Pillow 和 PyArrow。

```bash
cd SFT/LlamaFactory
python3 scripts/data_preprocess/data_preprocess.py \
  --input_json data/material_stage2_raw/vendor.json \
  --image_dir data/material_stage2_raw/10k_images \
  --local_dir data/material_stage2
```

若要将输出接回 LoRA 训练，在输出目录的 `dataset_info.json` 中注册以下配置，并让训练的 `dataset_dir` 指向这个目录。`dataset: trial` 读取 `train.parquet`，训练 YAML 的 `val_size: 0.1` 再从其中划分验证集；预处理生成的 `test.parquet` 单独保留。

```json
{
  "trial": {
    "file_name": "train.parquet",
    "formatting": "sharegpt",
    "columns": {
      "messages": "conversations",
      "images": "images",
      "system": "system"
    }
  }
}
```

