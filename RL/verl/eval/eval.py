# eval/eval.py
import argparse
import contextlib
import json
from pathlib import Path
import sys
from typing import Any, List

from eval.registry import get_evaluator


class _TeeStream:
    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for s in self._streams:
            s.write(data)
        return len(data)

    def flush(self):
        for s in self._streams:
            s.flush()


@contextlib.contextmanager
def _tee_terminal_to_file(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        tee_out = _TeeStream(sys.stdout, lf)
        tee_err = _TeeStream(sys.stderr, lf)
        with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
            yield


def _expand_arg_list(values: List[str]) -> List[str]:
    """Expand repeated args and comma-separated entries into a flat list."""
    out: List[str] = []
    if not values:
        return out
    for v in values:
        if not v:
            continue
        # allow comma-separated
        parts = [p.strip() for p in v.split(",") if p.strip()]
        out.extend(parts)
    return out


def _expand_model_names(values: Any) -> List[str]:
    if values is None:
        return []
    if isinstance(values, str):
        return _expand_arg_list([values])
    if isinstance(values, list):
        normalized = [("none" if v is None else str(v)) for v in values]
        return _expand_arg_list(normalized)
    return _expand_arg_list([str(values)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="eval/config/eval.yaml", help="path to json or yaml config with keys: data_sources, pred_paths, model_name (optional), extra (optional)")
    ap.add_argument("--data_source", action="append", help="data source name; can be repeated or comma-separated")
    ap.add_argument("--pred_path", action="append", help="prediction jsonl file; can be repeated or comma-separated")
    ap.add_argument("--model_name", action="append", help="RM model name/path per data source; 'none' disables RM")
    ap.add_argument("--out_path", default=None, help="write metrics json")
    ap.add_argument("--extra", default="{}", help="json string for evaluator extra args (applied to all evaluations)")
    args = ap.parse_args()

    # load config if provided
    config = None
    if args.config:
        p = Path(args.config)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {args.config}")
        text = p.read_text(encoding="utf-8")
        try:
            import yaml  # type: ignore

            config = yaml.safe_load(text)
        except Exception:
            config = json.loads(text)

    if config:
        data_sources = config.get("data_sources", [])
        pred_paths = config.get("pred_paths", [])
        model_names = _expand_model_names(config.get("model_name", []))
        extra = config.get("extra", {}) or {}
    else:
        data_sources = _expand_arg_list(args.data_source)
        pred_paths = _expand_arg_list(args.pred_path)
        model_names = _expand_model_names(args.model_name)
        extra = json.loads(args.extra) if args.extra else {}

    out_path = args.out_path or (config.get("out_path") if config else None)

    if not data_sources:
        raise ValueError("No data_sources provided (use --data_source or --config)")
    if not pred_paths:
        raise ValueError("No pred_paths provided (use --pred_path or --config)")

    # match lengths: if single data_source provided, reuse for all pred_paths
    if len(data_sources) == 1:
        data_sources = data_sources * len(pred_paths)

    if len(data_sources) != len(pred_paths):
        raise ValueError("Number of data_sources must be 1 or equal to number of pred_paths")

    # match lengths for model_name
    if not model_names:
        model_names = [""] * len(pred_paths)
    elif len(model_names) == 1:
        model_names = model_names * len(pred_paths)
    elif len(model_names) != len(pred_paths):
        raise ValueError("Number of model_name values must be 1 or equal to number of pred_paths")

    results = {}
    for ds, pp, mn in zip(data_sources, pred_paths, model_names):
        pred_path = Path(pp)
        log_path = pred_path.parent / f"{pred_path.stem}.eval.log"
        evaluator = get_evaluator(ds)
        eval_extra = dict(extra or {})
        resolved_mn = (mn or "").strip()
        if resolved_mn.lower() == "none":
            # none -> do not use RM judgment
            eval_extra["use_model"] = False
            eval_extra.pop("model_name", None)
        elif resolved_mn:
            eval_extra["model_name"] = resolved_mn

        with _tee_terminal_to_file(log_path):
            print(f"[eval] data_source: {ds}")
            print(f"[eval] pred_path: {pp}")
            if resolved_mn:
                print(f"[eval] model_name: {resolved_mn}")
            else:
                print("[eval] model_name: (default)")
            print(f"[eval] log_path: {log_path}")
            metrics = evaluator.evaluate(pred_path=pp, **eval_extra)
            print(f"[eval] metrics: {json.dumps(metrics, ensure_ascii=False)}")

        print(f"[eval] saved log: {log_path}")
        results[pp] = {"data_source": ds, "metrics": metrics}

    out_text = json.dumps(results, ensure_ascii=False, indent=2)
    # print(out_text)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(out_text, encoding="utf-8")


if __name__ == "__main__":
    main()
