#!/usr/bin/env python3
"""Upload a local model directory to a Hugging Face model repository."""

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="Local model directory to upload")
    parser.add_argument("--repo-id", required=True, help="Destination, for example username/model-name")
    parser.add_argument("--commit-message", default="Upload fine-tuned model")
    parser.add_argument(
        "--public",
        action="store_true",
        help="Create a public repository; uploads are private by default",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dir = Path(args.model_dir).expanduser().resolve(strict=True)
    if not model_dir.is_dir():
        raise NotADirectoryError(f"Model directory does not exist: {model_dir}")

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.whoami()
    expected_private = not args.public
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="model",
        private=expected_private,
        exist_ok=True,
    )
    repo = api.repo_info(repo_id=args.repo_id, repo_type="model")
    if repo.private != expected_private:
        visibility = "private" if repo.private else "public"
        requested = "private" if expected_private else "public"
        raise ValueError(
            f"{args.repo_id} already exists as a {visibility} repository, not {requested}. "
            "Choose a repository with the intended visibility."
        )

    print(f"Uploading {model_dir} to {args.repo_id} ({'private' if expected_private else 'public'})")
    result = api.upload_folder(
        folder_path=str(model_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message=args.commit_message,
        ignore_patterns=[".DS_Store", "._*", "**/.DS_Store", "**/._*"],
    )
    print(f"Upload complete: {result}")


if __name__ == "__main__":
    main()
