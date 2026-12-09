from pathlib import Path
import os
import subprocess
import time
from urllib.error import URLError
from urllib.request import urlopen

import modal

# ROOT = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "RL/verl/eval"
CONFIG = EVAL_DIR / "config/eval_modal.yaml"
REQUIREMENTS = ROOT / "ta-reproduction/requirements.txt"
REMOTE_CONFIG = "/opt/infer/eval_config.yaml"

app = modal.App("material-eval")
data_volume = modal.Volume.from_name("material-datasets", create_if_missing=False)
model_volume = modal.Volume.from_name("material-models", create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install_from_requirements(str(REQUIREMENTS))
    .add_local_dir(str(EVAL_DIR), remote_path="/opt/infer/eval")
    .add_local_file(str(CONFIG), remote_path=REMOTE_CONFIG)
)


def _wait_for_vllm(server: subprocess.Popen, host: str, port: int, timeout: int) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM server exited with status {server.returncode}")
        try:
            with urlopen(f"http://{host}:{port}/v1/models", timeout=5):
                return
        except (URLError, TimeoutError, OSError):
            time.sleep(2)
    raise TimeoutError(f"Timed out waiting for the vLLM server at {host}:{port}")


@app.function(
    image=image,
    gpu="L40S",
    timeout=60 * 60,
    volumes={"/mnt/data": data_volume, "/vol_models": model_volume},
)
def evaluate():
    import yaml

    config = yaml.safe_load(Path(REMOTE_CONFIG).read_text(encoding="utf-8")) or {}
    vllm_config = config.get("vllm")
    if not isinstance(vllm_config, dict):
        raise ValueError("Config must contain a vllm mapping")

    configured_models = config.get("model_name", [])
    if isinstance(configured_models, str):
        configured_models = [name.strip() for name in configured_models.split(",") if name.strip()]
    elif isinstance(configured_models, list):
        configured_models = [str(name).strip() for name in configured_models if name is not None]
    else:
        raise ValueError("Config model_name must be a string or list")
    if len(configured_models) != 1 or not configured_models[0]:
        raise ValueError("Modal evaluation requires exactly one model_name in the config")
    model_path = configured_models[0]
    if model_path.lower() == "none":
        raise ValueError("Modal evaluation requires an RM model; model_name cannot be 'none'")
    if not Path(model_path).is_dir():
        raise FileNotFoundError(f"RM model directory not found: {model_path}")

    host = str(vllm_config["host"])
    port = int(vllm_config["port"])
    startup_timeout = int(config["startup_timeout"])
    vllm_args = [
        f"--{name.replace('_', '-')}={value}"
        for name, value in vllm_config.items()
    ]
    server = subprocess.Popen(["vllm", "serve", model_path, *vllm_args])
    try:
        _wait_for_vllm(server, host, port, startup_timeout)
        command = [
            "python",
            "-m",
            "eval.eval",
            "--config",
            REMOTE_CONFIG,
        ]
        env = os.environ.copy()
        env["PYTHONPATH"] = "/opt/infer" + os.pathsep + env.get("PYTHONPATH", "")
        env["EVAL_CONCURRENCY"] = str(config.get("eval_concurrency", 1))
        env["RM_API_URL"] = f"http://{host}:{port}/v1/chat/completions"
        subprocess.run(command, check=True, cwd="/opt/infer", env=env)
        data_volume.commit()
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


@app.local_entrypoint()
def main():
    evaluate.remote()
