from pathlib import Path
import subprocess

import modal

# ROOT = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "RL/verl/eval/generate_pred.py"
CONFIG = ROOT / "RL/verl/eval/config/generate_pred.yaml"
REQUIREMENTS = ROOT / "ta-reproduction/requirements.txt"

app = modal.App("qwen3-vl-generate")
data_volume = modal.Volume.from_name("material-datasets", create_if_missing=False)
model_volume = modal.Volume.from_name("material-models", create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install_from_requirements(str(REQUIREMENTS))
    .add_local_file(str(SCRIPT), remote_path="/opt/infer/generate_pred.py")
    .add_local_file(str(CONFIG), remote_path="/opt/infer/eval/config/generate_pred.yaml")
)

@app.function(
    image=image,
    gpu="L40S",
    timeout=60 * 60,
    volumes={"/mnt/data": data_volume, "/mnt/models": model_volume},
)
def infer():
    subprocess.run(
        [
            "python",
            "/opt/infer/generate_pred.py",
            "--config",
            "/opt/infer/eval/config/generate_pred.yaml",
        ],
        check=True,
    )
    data_volume.commit()

@app.local_entrypoint()
def main():
    infer.remote()
