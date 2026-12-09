from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import modal


DATA_ROOT = Path("/mnt/data")

app = modal.App("pull-material-test-to-vol")
data_volume = modal.Volume.from_name("material-datasets", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.10").pip_install("huggingface-hub==0.36.0")


@app.function(image=image, volumes={str(DATA_ROOT): data_volume}, timeout=1800)
def pull_test(revision: str):
    from huggingface_hub import hf_hub_download

    source = hf_hub_download(
        repo_id="Cinephile28/Material-CoT",
        repo_type="dataset",
        filename="data/test500.parquet",
        revision=revision,
    )
    target = DATA_ROOT / "samples.parquet"
    with TemporaryDirectory(dir=DATA_ROOT) as staging:
        pending = Path(staging) / target.name
        copyfile(source, pending)
        pending.replace(target)

    data_volume.commit()
    print(f"Saved test500.parquet from {revision} to {target}")


@app.local_entrypoint()
def main(revision: str = "main"):
    pull_test.remote(revision)
