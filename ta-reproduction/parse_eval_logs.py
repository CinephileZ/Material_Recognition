"""Summarize strict material accuracy and mean description scores from eval logs."""

import argparse
import json
import math
from pathlib import Path, PurePosixPath


DOWNLOAD_ROOT = Path(__file__).resolve().parents[1] / "repro-output" / "modal-logs"
METRICS_PREFIX = "[eval] metrics: "
PREDICTION_PREFIX = "[eval] pred_path: "
SCORE_PREFIX = "description_reward score: "


def find_logs(directory: Path) -> list[Path]:
    return sorted(
        path for path in directory.rglob("*.eval.log")
        if path.is_file() and not path.name.startswith("._")
    )


def summarize_log(path: Path) -> str:
    model = path.stem
    metrics = None
    scores = []
    with path.open(encoding="utf-8") as log:
        for raw_line in log:
            line = raw_line.rstrip()
            if line.startswith(PREDICTION_PREFIX):
                prediction = PurePosixPath(line[len(PREDICTION_PREFIX):])
                if len(prediction.parents) >= 2:
                    model = prediction.parents[1].name or model
            elif line.startswith(METRICS_PREFIX):
                if metrics is not None:
                    raise ValueError("multiple evaluation summaries in one log")
                metrics = json.loads(line[len(METRICS_PREFIX):])
            elif line.startswith(SCORE_PREFIX):
                score = float(line[len(SCORE_PREFIX):])
                if not 0 <= score <= 1:
                    raise ValueError(f"description score is outside 0–1: {score}")
                scores.append(score)

    if not isinstance(metrics, dict):
        raise ValueError("missing or invalid [eval] metrics summary")
    flags = metrics.get("per_item")
    if not isinstance(flags, list) or not flags or any(flag not in (0, 1) for flag in flags):
        raise ValueError("per_item must be a nonempty list of 0/1 results")

    total = len(flags)
    correct = sum(flags)
    accuracy = 100 * correct / total
    reported_accuracy = metrics.get("accuracy")
    if not isinstance(reported_accuracy, (int, float)) or not math.isclose(accuracy, reported_accuracy):
        raise ValueError("reported accuracy does not match per_item")
    if len(scores) > total:
        raise ValueError("more description scores than evaluated samples")

    mean = f"{math.fsum(scores) * 100 / len(scores):.2f}" if scores else "N/A"
    return (
        f"{model}  acc={accuracy:.2f}% ({correct:g}/{total})"
        f"  average_score={mean}  scored={len(scores)}/{total}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        help="Evaluation log or directory to search. Defaults to the latest Modal download with eval logs.",
    )
    args = parser.parse_args()

    source = args.path
    if source is None:
        for result_dir in sorted(DOWNLOAD_ROOT.glob("*/volume/results"), reverse=True):
            if logs := find_logs(result_dir):
                source = result_dir
                break
        else:
            parser.error(f"no evaluation logs found under {DOWNLOAD_ROOT}")
    elif source.is_file():
        logs = [source]
    else:
        logs = find_logs(source)
        if not logs:
            parser.error(f"no evaluation logs found under {source}")

    summaries = []
    for path in logs:
        try:
            summaries.append(summarize_log(path))
        except (OSError, ValueError) as error:
            parser.exit(1, f"{path}: {error}\n")

    print(f"Logs: {source}")
    print("average_score is on a 0–1 scale and includes recorded zero scores.")
    print("\n".join(summaries))


if __name__ == "__main__":
    main()
