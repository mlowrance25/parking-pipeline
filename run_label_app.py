"""Run the labeling app locally.

    uv run run_label_app.py [signs file]

The signs file is plain text (one sign per line) or JSONL with a "sign" field.
"""
import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from evals.suites import get_suite
from pipeline import label_app

ROOT = Path(__file__).parent
DATA = ROOT / "data"


def read_signs(path):
    lines = [l.strip() for l in path.read_text().splitlines() if l.strip()]
    if path.suffix == ".jsonl":
        return [json.loads(l)["sign"] for l in lines]
    return lines


def main():
    load_dotenv(Path(__file__).parent / ".env")  # HF_TOKEN, LANGFUSE_*
    ap = argparse.ArgumentParser(description="Run the labeling app locally.")
    ap.add_argument("signs", nargs="?", type=Path, default=DATA / "labeled.jsonl")
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash")
    ap.add_argument("--source", default="review", choices=["review", "random_sample"],
                    help="recorded on items added to the eval suite")
    ap.add_argument("--reviewer", default="unknown")
    args = ap.parse_args()

    label_app.FEEDBACK_PATH = DATA / "feedback.jsonl"
    # Export rewrites its file from this app's reviews only, so keep it off data/labeled.jsonl.
    label_app.LABELED_PATH = DATA / "labeled_export.jsonl"

    label_app.build_app(
        read_signs(args.signs), model_id=args.model, reviewer=args.reviewer,
        vocab_path=ROOT / "vocab" / "sf.json", tokens_path=ROOT / "config" / "tokens.json",
        resolutions_path=ROOT / "config" / "resolutions.jsonl",
        suite=get_suite("sf"), suite_source=args.source,
        langfuse_client=label_app._langfuse(),
    ).launch()


if __name__ == "__main__":
    main()
