# Material Recognition Reproduction Guide

[中文](README_ZH.md)

This project identifies the material at a specified location in an image and generates an e-commerce description. We verified that inference and evaluation can be reproduced on Modal and recommend [using Modal](#reproduce-inference-and-evaluation-on-modal-recommended) to reproduce the results. For other workflows, see [inference and evaluation on your own Linux GPU server](#inference-and-evaluation-on-your-own-server) and the [training workflow](#training-workflow).

## Models and Data

- **Base model and baseline.** Both use `Qwen/Qwen3-VL-4B-Instruct`. The **vision judge**, `Qwen/Qwen3-VL-8B-Instruct`, scores descriptions during GRPO training and in offline evaluation after inference. [4B model card](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) · [8B model card](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
- **Project models.** You can run inference with `material-sft`, `material-rl`, `material-acc_prior`, or `material-even`. The examples below use `material-rl`. [SFT](https://huggingface.co/Cinephile28/qwen3-vl-4b-material-sft) · [RL](https://huggingface.co/Cinephile28/qwen3-vl-4b-material-rl) · [acc_prior](https://huggingface.co/Cinephile28/qwen3-vl-4b-material-acc_prior) · [even](https://huggingface.co/Cinephile28/qwen3-vl-4b-material-even)
- **TA test set.** The 500 samples are stored in `data/test500.parquet` in `Cinephile28/Material-CoT`. The Modal example places this file at `/samples.parquet` on the data volume and reads it from `/mnt/data/samples.parquet` inside the container. To reproduce inference and evaluation, you need this test set, your chosen 4B model, and the 8B judge. [TA test set](https://huggingface.co/datasets/Cinephile28/Material-CoT/blob/main/data/test500.parquet)

### Model Revisions Used in the Final Experiments

These Hugging Face commit SHAs were retrieved from the Modal `material-models` volume.

- `Cinephile28/qwen3-vl-4b-material-sft` · `a9d9d8aece8fc9067a628cd6188bd391a55c7822`
- `Cinephile28/qwen3-vl-4b-material-rl` · `f52fd74b3c6e44d56e3e08c98606c407a1f37043`
- `Cinephile28/qwen3-vl-4b-material-acc_prior` · `0e3cec446ba763629c20e94cf1b87f8937dbd286`
- `Cinephile28/qwen3-vl-4b-material-even` · `5b20d1b3cd932bc81321683f88180ca0256fdaee`
- `Qwen/Qwen3-VL-4B-Instruct` · `ebb281ec70b05090aa6165b016eac8ec08e71b17`
- `Qwen/Qwen3-VL-8B-Instruct` · `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`

When downloading a model again, use the corresponding SHA as its `revision`. [Hugging Face download guide](https://huggingface.co/docs/huggingface_hub/en/guides/download)

## Reproduce Inference and Evaluation on Modal (Recommended)

### Create an Account and Configure Your Workspace

1. Sign up for Modal with GitHub or Google, then sign in and switch to the workspace you want to use for reproduction. You can use your personal workspace. [Modal sign-up](https://modal.com/signup) · [Modal getting started guide](https://modal.com/docs/guide/getting-started)
2. Open `https://modal.com/settings/<your_user_name>/image-builder-version`, replacing `<your_user_name>` with your username. For a team workspace, open **Image Builder Version** from the selected workspace's settings. Set **Workspace default** to **`2025.06`**. If the Environment that runs the jobs specifies its own builder version, configure it to inherit the workspace default. [Modal image builder documentation](https://modal.com/docs/guide/images#image-builder-updates)
3. Install **Python 3.10.19** and create a local virtual environment from the project root. If `python3.10` points to a different version, set `PYTHON_31019` to the full path to your 3.10.19 interpreter. Install `requirements-modal.txt` on the machine that submits the job, then run `modal setup` and select your workspace in the browser. The Modal Linux image installs the inference and evaluation dependencies from `requirements.txt`. [Python 3.10.19](https://www.python.org/downloads/release/python-31019/) · [Modal client requirements](ta-reproduction/requirements-modal.txt) · [Linux runtime requirements](ta-reproduction/requirements.txt)

```bash
PYTHON_31019="${PYTHON_31019:-python3.10}"
"$PYTHON_31019" --version  # Confirm this is Python 3.10.19
"$PYTHON_31019" -m venv .repro-venv
source .repro-venv/bin/activate
python -m pip install -r ta-reproduction/requirements-modal.txt
modal setup
```

### Prepare the Models and Test Set

The download scripts create or reuse the `material-models` and `material-datasets` volumes in the selected Modal workspace. [Modal Volumes](https://modal.com/docs/guide/volumes)

For initial setup, run the command below from the project root. The script downloads all **six models** directly from Hugging Face into the `material-models` volume, including the four project models, the Qwen 4B base model, and the 8B judge. Skip this command if the volume already contains the weights you need. From inside `ta-reproduction/`, run `modal run pull_model_to_server.py`. [Model download script](ta-reproduction/pull_model_to_server.py) · [Storing model weights on Modal](https://modal.com/docs/guide/model-weights)

```bash
modal run ta-reproduction/pull_model_to_server.py
```

To evaluate another model, run `modal volume ls material-models /` to check the root of the volume. The inference model directories are `qwen3-vl-4b-material-sft`, `qwen3-vl-4b-material-rl`, `qwen3-vl-4b-material-acc_prior`, `qwen3-vl-4b-material-even`, and the baseline `qwen3-vl-4b-instruct`. If the target directory already exists, update the inference configuration to use it. Evaluation uses the judge in `qwen3-vl-8b-instruct`. [Model download list](ta-reproduction/pull_model_to_server.py)

Run the test set download script from the project root. It downloads `data/test500.parquet` directly from Hugging Face on Modal and writes it to `/samples.parquet` on the `material-datasets` volume. Skip this step if the volume already contains the same test set. The command defaults to `main`. To pin a revision, pass `--revision` with the commit SHA. [Test set download script](ta-reproduction/pull_test_to_server.py) · [Material-CoT test file](https://huggingface.co/datasets/Cinephile28/Material-CoT/blob/main/data/test500.parquet)

```bash
modal run ta-reproduction/pull_test_to_server.py
```

### Run Inference and Evaluation

Update `model` in the inference configuration and keep `parquet` and `out` pointing to the data volume. The snippet shows the path fields. Keep the existing inference settings. [Inference configuration](RL/verl/eval/config/generate_pred.yaml)

```yaml
parquet:
  - /mnt/data/samples.parquet
out: /mnt/data/results
model:
  - /mnt/models/qwen3-vl-4b-material-rl
```

Update `pred_paths` and `model_name` in the evaluation configuration. The inference entry point mounts the model volume at `/mnt/models`, and the evaluation entry point mounts the same volume at `/vol_models`. The evaluation entry point starts the judge on port 2233 inside the container. [Evaluation configuration](RL/verl/eval/config/eval_modal.yaml)

```yaml
pred_paths:
  - /mnt/data/results/qwen3-vl-4b-material-rl/data/generate_prediction.jsonl
model_name:
  - /vol_models/qwen3-vl-8b-instruct
```

Generate predictions, score them, and download the results. `generate_prediction.jsonl` contains the prediction for each sample, and `generate_prediction.eval.log` contains the records used to compute material accuracy and description scores.

```bash
MODEL_DIR=qwen3-vl-4b-material-rl
modal run ta-reproduction/model_infer.py
modal run ta-reproduction/model_eval.py
mkdir -p repro-output
modal volume get material-datasets "/results/$MODEL_DIR" "repro-output/$MODEL_DIR"
python ta-reproduction/parse_eval_logs.py "repro-output/$MODEL_DIR"
```

#### Evaluate a Different Model

To evaluate `material-even`, first confirm that the `material-models` volume contains `qwen3-vl-4b-material-even`. Then use that directory name in all three places below.

1. Set the active `model` entry to `/mnt/models/qwen3-vl-4b-material-even`. [Inference configuration](RL/verl/eval/config/generate_pred.yaml)
2. Set the active `pred_paths` entry to `/mnt/data/results/qwen3-vl-4b-material-even/data/generate_prediction.jsonl`. Keep `model_name` set to `/vol_models/qwen3-vl-8b-instruct` for the judge. [Evaluation configuration](RL/verl/eval/config/eval_modal.yaml)
3. Set `MODEL_DIR` to `qwen3-vl-4b-material-even` in the commands above, then run inference, evaluation, and the results download again.

To compare multiple models on the same test set, run these steps for each model in turn. Each model's predictions and evaluation logs are stored under its own `results/<model-directory>/data/` directory. [Prediction output path](RL/verl/eval/generate_pred.py)

## Training Workflow

The training guides use multiple **A100 80 GB GPUs on a single machine**. Complete SFT and merge the LoRA adapter, then start RL training from the merged model.

- [SFT Training and LoRA Merging](SFT/README.md)
- [RL Training with a Real-Time Judge](RL/README.md)

## Inference and Evaluation on Your Own Server

The project team had no local GPU resources, so we did not verify this workflow on a separate Linux GPU machine.

On a **Linux machine with an NVIDIA GPU** and **Python 3.10.19**, install the pinned runtime dependencies from `requirements.txt` and run the scripts directly. From the project root, create the environment and copy the two YAML templates. [Linux runtime requirements](ta-reproduction/requirements.txt)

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

Download the [pinned model revisions](#model-revisions-used-in-the-final-experiments) for the 4B inference model and 8B judge, and `data/test500.parquet` from `Cinephile28/Material-CoT`. In `generate_pred.local.yaml`, set `parquet`, `model`, and `out` to the local test file, model directory, and results directory, respectively. Keep the other inference settings and run the command below from `RL/verl/`.

```bash
python eval/generate_pred.py --config eval/config/generate_pred.local.yaml
```

Open a second terminal and activate the same virtual environment. Start the 8B judge with the command below, replacing the model path with its local directory. If both processes use the same GPU, wait for inference to finish first.

```bash
vllm serve /path/to/qwen3-vl-8b-instruct \
  --served-model-name Qwen/Qwen3-VL-8B-Instruct \
  --host 127.0.0.1 --port 2233 \
  --max-model-len 5000 --max-num-seqs 32
```

In `eval.local.yaml`, set `pred_paths` to the generated `generate_prediction.jsonl` and `model_name` to `Qwen/Qwen3-VL-8B-Instruct`. Run evaluation from `RL/verl/` in the first terminal. To reuse an existing judge, set `model_name` and `RM_API_URL` to its served name and endpoint. The evaluation log is written beside the predictions.

```bash
EVAL_CONCURRENCY=8 RM_API_URL=http://127.0.0.1:2233/v1/chat/completions \
  python -m eval.eval --config eval/config/eval.local.yaml
```
