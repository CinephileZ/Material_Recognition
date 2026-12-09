# modal run pull_model_to_server.py

import modal

app = modal.App("pull-hf-to-vol")
vol_models = modal.Volume.from_name("material-models", create_if_missing=True)
# image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub", "hf_transfer")
image = modal.Image.debian_slim(python_version="3.10").pip_install("huggingface_hub", "hf_transfer")

@app.function(
    image=image,
    volumes={"/vol_models": vol_models},
    env={"HF_HUB_ENABLE_HF_TRANSFER": "1"},
    timeout=3600,
)
def pull_models():
    from huggingface_hub import snapshot_download
    for repo_id, target_dir in [
        ("Cinephile28/qwen3-vl-4b-material-sft", "/vol_models/qwen3-vl-4b-material-sft"),
        ("Cinephile28/qwen3-vl-4b-material-rl", "/vol_models/qwen3-vl-4b-material-rl"),
        ("Cinephile28/qwen3-vl-4b-material-acc_prior", "/vol_models/qwen3-vl-4b-material-acc_prior"),
        ("Cinephile28/qwen3-vl-4b-material-even", "/vol_models/qwen3-vl-4b-material-even"),
        ("Qwen/Qwen3-VL-4B-Instruct", "/vol_models/qwen3-vl-4b-instruct"),
        ("Qwen/Qwen3-VL-8B-Instruct", "/vol_models/qwen3-vl-8b-instruct"),
    ]:
        snapshot_download(repo_id=repo_id, local_dir=target_dir, local_dir_use_symlinks=False)
    vol_models.commit()

@app.local_entrypoint()
def main():
    pull_models.remote()
