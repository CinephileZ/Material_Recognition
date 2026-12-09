# SFT Training and LoRA Merging

[中文](README_ZH.md)

To reproduce inference and evaluation, you can use the pretrained `material-sft` weights directly. [Hugging Face model](https://huggingface.co/Cinephile28/qwen3-vl-4b-material-sft)

The original experiment used Python **3.10.19** and LLaMA-Factory **0.9.4.dev0**. The copy in `SFT/LlamaFactory/` is based on upstream commit `b44f651`, which has the same version and supports Python 3.10. The exact commit installed on the original server is unconfirmed. [Python version requirement](LlamaFactory/pyproject.toml)

## Prepare the Stage 1 Training Data

If you have the original SFT training package, put `dataset_info.json` and the data files it references in `SFT/LlamaFactory/data/material_stage1/` and keep the existing `test` registration. The path `data/material_stage1` is relative to `SFT/LlamaFactory/`. [Training YAML](LlamaFactory/examples/train_lora/lora_train.yaml)

To rebuild the SFT data from the RL dataset `Cinephile28/Material-CoT`, **run only `data_preprocess.py --rl-parquet`**. It extracts fields, assembles SFT prompts and answers, embeds images, and writes Parquet in one pass. It preserves empty descriptions and uses the resized images from the source shards. [Material-CoT](https://huggingface.co/datasets/Cinephile28/Material-CoT) · [SFT preprocessing script](LlamaFactory/scripts/data_preprocess/data_preprocess.py)

Install `pyarrow` and Pillow in your Python environment. If you still need the shards, install `huggingface-hub==0.36.0`, run `hf auth login` with an account that has read access, and download the training shards from the project root.

```bash
hf download Cinephile28/Material-CoT --repo-type dataset \
  --revision "${MATERIAL_COT_REVISION:-main}" --local-dir RL/data/material-cot \
  --include 'data/train-*.parquet'
```

Once the shards are available, run the conversion below from the project root. If you already have a merged training file, replace the shard pattern with `../../RL/data/material-cot/train.parquet`.

```bash
cd SFT/LlamaFactory
python scripts/data_preprocess/data_preprocess.py \
  --rl-parquet ../../RL/data/material-cot/data/train-*.parquet \
  --local_dir data/material_stage1
```

The conversion writes `SFT/LlamaFactory/data/material_stage1/train.parquet`. Create a separate `dataset_info.json` in the same directory with the following contents.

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

The existing training YAML uses the dataset name `test`. LLaMA-Factory splits off 10% of the converted dataset for validation using `val_size: 0.1`.

## Train and Merge

Run on a Linux server equipped with **A100 80 GB GPUs**. The training configuration uses DeepSpeed ZeRO-3. Activate a Python 3.10.19 environment with a CUDA build of PyTorch installed. On the original server, this environment was named `factory`.

For the initial installation, enter `SFT/LlamaFactory/` from the project root and install the dependencies.

```bash
cd SFT/LlamaFactory
python -m pip install . 'transformers==4.57.1' 'deepspeed==0.16.9' 'wandb==0.23.0'
```

Put Qwen3-VL-4B-Instruct in `models/Qwen3-VL-4B-Instruct/` at the project root. Both the training and merge YAML files read the base model from `../../models/Qwen3-VL-4B-Instruct` relative to `SFT/LlamaFactory/`. If you store the base model or data elsewhere, update the paths in the YAML files. Set `dataset_dir` to the directory containing `dataset_info.json`. [Base model revision](../README_en.md#model-revisions-used-in-the-final-experiments)

Run `wandb login` or set your `WANDB_API_KEY` in the current shell. Run the training command from `SFT/LlamaFactory/`.

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export WANDB_PROJECT="COT-SFT"
export WANDB_NAME="qwen3vl_4b_lora"
llamafactory-cli train examples/train_lora/lora_train.yaml
```

After training, merge the LoRA adapter from the same directory. If you encounter a `BrokenPipeError` and the `launcher.py` process for this run is still active, stop that process first. By default, the merge reads `saves/material_stage1/checkpoint-200` and exports to `saves/Qwen3-VL-4B-lora2`. To use a different checkpoint, update `adapter_name_or_path` in the merge YAML.

```bash
llamafactory-cli export examples/merge_lora/lora_merge.yaml
```

## Preprocess the Stage 2 Raw JSON Data

The script takes `vendor.json` and the images it references in `10k_images/`. It writes `train.parquet` and `test.parquet` with embedded images in the `system`, `conversations`, and `images` schema. It splits the question-answer samples 80/20 using random seed 16. [SFT preprocessing script](LlamaFactory/scripts/data_preprocess/data_preprocess.py)

Put the raw stage 2 annotations and images in `SFT/LlamaFactory/data/material_stage2_raw/`, then run the commands below from the project root. Your Python environment needs Pillow and PyArrow.

```bash
cd SFT/LlamaFactory
python3 scripts/data_preprocess/data_preprocess.py \
  --input_json data/material_stage2_raw/vendor.json \
  --image_dir data/material_stage2_raw/10k_images \
  --local_dir data/material_stage2
```

To use the output for LoRA training, add the configuration below to `dataset_info.json` in the output directory, then point `dataset_dir` to that directory in the training YAML. With `dataset: trial`, training reads `train.parquet` and splits off 10% for validation using `val_size: 0.1`. Keep the `test.parquet` generated during preprocessing as a separate file.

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
