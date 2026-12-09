# Material Recognition 复现指南

[English](README.md)

这个项目根据图像指定位置判断材质，并生成电商描述。小组已在 Modal 上验证推理和评测可复现，建议使用 [Modal 快速复现](#modal-快速复现推理与评测-推荐)。如需使用自己的设备，参见[自有 Linux GPU 服务器](#自有服务器的推理与评测)。如需重新训练，参见[训练流程](#训练流程)。

## 模型与数据

- **底模与基线**使用 `Qwen/Qwen3-VL-4B-Instruct`。**视觉 judge** 使用 `Qwen/Qwen3-VL-8B-Instruct`，用于 GRPO 的实时描述评分和推理后的离线评测。 [4B 模型卡](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) · [8B 模型卡](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
- **项目模型**可以直接选 `material-sft`、`material-rl`、`material-acc_prior` 或 `material-even` 运行推理。下文以 `material-rl` 为例。 [SFT](https://huggingface.co/Cinephile28/qwen3-vl-4b-material-sft) · [RL](https://huggingface.co/Cinephile28/qwen3-vl-4b-material-rl) · [acc_prior](https://huggingface.co/Cinephile28/qwen3-vl-4b-material-acc_prior) · [even](https://huggingface.co/Cinephile28/qwen3-vl-4b-material-even)
- **TA 测试集**有 500 条样本，位于 `Cinephile28/Material-CoT` 的 `data/test500.parquet`。Modal 示例把这份文件放到数据卷的 `/samples.parquet`，容器内读取 `/mnt/data/samples.parquet`。复现推理和评测需要这份测试集、选定的 4B 模型和 8B judge。 [TA 测试集](https://huggingface.co/datasets/Cinephile28/Material-CoT/blob/main/data/test500.parquet)

### 最终实验使用的模型版本

以下是最终实验使用的 Hugging Face commit SHA，取自 Modal 的 `material-models` 卷。

- `Cinephile28/qwen3-vl-4b-material-sft` · `a9d9d8aece8fc9067a628cd6188bd391a55c7822`
- `Cinephile28/qwen3-vl-4b-material-rl` · `f52fd74b3c6e44d56e3e08c98606c407a1f37043`
- `Cinephile28/qwen3-vl-4b-material-acc_prior` · `0e3cec446ba763629c20e94cf1b87f8937dbd286`
- `Cinephile28/qwen3-vl-4b-material-even` · `5b20d1b3cd932bc81321683f88180ca0256fdaee`
- `Qwen/Qwen3-VL-4B-Instruct` · `ebb281ec70b05090aa6165b016eac8ec08e71b17`
- `Qwen/Qwen3-VL-8B-Instruct` · `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`

重新下载时，将对应的 SHA 用作 `revision`。 [Hugging Face 下载说明](https://huggingface.co/docs/huggingface_hub/en/guides/download)

## Modal 快速复现推理与评测 (推荐)

### 注册账号和配置 Workspace

1. 打开 [Modal 注册页面](https://modal.com/signup)，使用 GitHub 或 Google 注册并登录。切换到本次复现要使用的 workspace，个人账号可以使用自己的 workspace。 [Modal 入门指南](https://modal.com/docs/guide/getting-started)
2. 打开 `https://modal.com/settings/<your_user_name>/image-builder-version`，把 `<your_user_name>` 换成自己的用户名。使用团队 workspace 时，从所选 workspace 的设置进入 **Image Builder Version**。把 **Workspace default** 改为 **`2025.06`**。如果运行作业的 Environment 单独设置了构建器版本，让它继承 Workspace default。 [Modal 镜像构建器说明](https://modal.com/docs/guide/images#image-builder-updates)
3. 安装 **Python 3.10.19** 后，从项目根目录创建本地虚拟环境。如果 `python3.10` 指向其他版本，将 `PYTHON_31019` 设置为 3.10.19 解释器的完整路径。在提交作业的机器上安装 `requirements-modal.txt` 里的客户端依赖，运行 `modal setup`，然后在浏览器中选择 workspace。Modal 的 Linux 镜像通过 `requirements.txt` 安装推理和评测依赖。 [Python 3.10.19](https://www.python.org/downloads/release/python-31019/) · [Modal 客户端依赖](ta-reproduction/requirements-modal.txt) · [Linux 运行依赖](ta-reproduction/requirements.txt)

```bash
PYTHON_31019="${PYTHON_31019:-python3.10}"
"$PYTHON_31019" --version  # 确认为 Python 3.10.19
"$PYTHON_31019" -m venv .repro-venv
source .repro-venv/bin/activate
python -m pip install -r ta-reproduction/requirements-modal.txt
modal setup
```

### 准备模型与测试集

模型和测试集下载脚本会在所选 Modal workspace 中创建或复用 `material-models` 和 `material-datasets` 卷。 [Modal Volumes](https://modal.com/docs/guide/volumes)

首次准备模型时，从项目根目录运行下面的命令。脚本会将清单中的 **6 个模型**从 Hugging Face 直接下载到 `material-models` 卷，包括上面列出的 4 个项目模型、Qwen 4B 底模和 8B judge。卷里已有所需权重时，跳过这条命令。在 `ta-reproduction/` 目录内运行时，命令写作 `modal run pull_model_to_server.py`。 [模型下载脚本](ta-reproduction/pull_model_to_server.py) · [Modal 模型权重存储](https://modal.com/docs/guide/model-weights)

```bash
modal run ta-reproduction/pull_model_to_server.py
```

这条命令会准备所有可选权重。换测另一个模型时，先用 `modal volume ls material-models /` 查看卷根目录。可作为推理模型选择的目录有 `qwen3-vl-4b-material-sft`、`qwen3-vl-4b-material-rl`、`qwen3-vl-4b-material-acc_prior`、`qwen3-vl-4b-material-even` 和基线 `qwen3-vl-4b-instruct`。目标目录已存在时，直接切换推理配置。`qwen3-vl-8b-instruct` 是评测用的 judge 目录。 [模型下载清单](ta-reproduction/pull_model_to_server.py)

从项目根目录运行测试集下载脚本。它在 Modal 中直接从 Hugging Face 下载 `data/test500.parquet`，并写入 `material-datasets` 卷的 `/samples.parquet`。卷里已有同一份测试集时可以跳过。命令默认使用 `main`，需要固定版本时加 `--revision` 并填写 commit SHA。 [测试集下载脚本](ta-reproduction/pull_test_to_server.py) · [Material-CoT 测试文件](https://huggingface.co/datasets/Cinephile28/Material-CoT/blob/main/data/test500.parquet)

```bash
modal run ta-reproduction/pull_test_to_server.py
```

### 运行推理和评测

更新 [推理配置](RL/verl/eval/config/generate_pred.yaml) 中的 `model`，并保留 `parquet` 和 `out` 指向数据卷。下面只列出涉及路径的字段，原有推理参数继续使用。

```yaml
parquet:
  - /mnt/data/samples.parquet
out: /mnt/data/results
model:
  - /mnt/models/qwen3-vl-4b-material-rl
```

更新 [评测配置](RL/verl/eval/config/eval_modal.yaml) 中的 `pred_paths` 和 `model_name`。推理入口把模型卷挂在 `/mnt/models`，评测入口把同一个卷挂在 `/vol_models`。评测入口会在容器内启动 2233 端口的 judge。

```yaml
pred_paths:
  - /mnt/data/results/qwen3-vl-4b-material-rl/data/generate_prediction.jsonl
model_name:
  - /vol_models/qwen3-vl-8b-instruct
```

先生成预测，再评分并下载结果。`generate_prediction.jsonl` 保存逐条预测，`generate_prediction.eval.log` 保存材质准确率和描述评分所需的记录。

```bash
MODEL_DIR=qwen3-vl-4b-material-rl
modal run ta-reproduction/model_infer.py
modal run ta-reproduction/model_eval.py
mkdir -p repro-output
modal volume get material-datasets "/results/$MODEL_DIR" "repro-output/$MODEL_DIR"
python ta-reproduction/parse_eval_logs.py "repro-output/$MODEL_DIR"
```

#### 换测其他模型

以 `material-even` 为例，先确认 `material-models` 卷里有 `qwen3-vl-4b-material-even`。然后将下面三处的模型目录名改为同一个值。

1. 在 [推理配置](RL/verl/eval/config/generate_pred.yaml) 中，将 `model` 的启用项换成 `/mnt/models/qwen3-vl-4b-material-even`。
2. 在 [评测配置](RL/verl/eval/config/eval_modal.yaml) 中，将 `pred_paths` 的启用项换成 `/mnt/data/results/qwen3-vl-4b-material-even/data/generate_prediction.jsonl`。`model_name` 继续使用 `/vol_models/qwen3-vl-8b-instruct` 作为 judge。
3. 将上面命令中的 `MODEL_DIR` 改成 `qwen3-vl-4b-material-even`，再运行推理、评测和结果下载命令。

测试多个模型时，按上述步骤逐个运行。每个模型的预测和评测日志保存在自己的 `results/<模型目录名>/data/` 下，可以使用同一份测试集比较结果。 [预测输出路径](RL/verl/eval/generate_pred.py)

## 训练流程

训练指南使用单机 **A100 80GB 多卡**配置。先完成 SFT 和 LoRA 合并，再用合并后的模型启动 RL 训练。

- [SFT 训练与 LoRA 合并](SFT/README_ZH.md)
- [RL 训练与实时 judge](RL/README_ZH.md)

## 自有服务器的推理与评测

小组没有可用的本机 GPU 资源，因此尚未在自有 Linux GPU 机器上验证以下流程。

在配有 **NVIDIA GPU** 和 **Python 3.10.19** 的 Linux 机器上，从 `requirements.txt` 安装固定版本的依赖，然后直接运行推理和评测脚本。在项目根目录创建虚拟环境并复制两份 YAML 模板。 [Linux 运行依赖](ta-reproduction/requirements.txt)

```bash
PYTHON_31019="${PYTHON_31019:-python3.10}"
"$PYTHON_31019" --version
"$PYTHON_31019" -m venv .repro-venv
source .repro-venv/bin/activate
python -m pip install -r ta-reproduction/requirements.txt
cd RL/verl
cp -n eval/config/generate_pred.yaml eval/config/generate_pred.local.yaml
cp -n eval/config/eval_modal.yaml eval/config/eval.local.yaml
```

按[最终实验使用的模型版本](#最终实验使用的模型版本)下载用于推理的 4B 模型和 8B judge，再从 `Cinephile28/Material-CoT` 下载 `data/test500.parquet`。在 `generate_pred.local.yaml` 中，将 `parquet`、`model` 和 `out` 分别指向本地测试文件、模型目录和结果目录。保留其余推理参数，在 `RL/verl/` 下运行。

```bash
python eval/generate_pred.py --config eval/config/generate_pred.local.yaml
```

在另一个终端激活同一个虚拟环境，再启动 8B judge。将示例中的模型路径换成本地目录。推理和 judge 共用一张 GPU 时，等推理结束后再启动。

```bash
vllm serve /path/to/qwen3-vl-8b-instruct \
  --served-model-name Qwen/Qwen3-VL-8B-Instruct \
  --host 127.0.0.1 --port 2233 \
  --max-model-len 5000 --max-num-seqs 32
```

在 `eval.local.yaml` 中，将 `pred_paths` 指向推理生成的 `generate_prediction.jsonl`，将 `model_name` 设为 `Qwen/Qwen3-VL-8B-Instruct`。回到第一个终端，在 `RL/verl/` 下运行评测。复用已有 judge 时，将 `model_name` 和 `RM_API_URL` 改为实际服务名和接口地址。评测日志会写到预测文件旁边。

```bash
EVAL_CONCURRENCY=8 RM_API_URL=http://127.0.0.1:2233/v1/chat/completions \
  python -m eval.eval --config eval/config/eval.local.yaml
```
