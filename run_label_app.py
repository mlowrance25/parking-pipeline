"""Run the labeling app locally.

    uv run run_label_app.py                  # parking signs from the Hugging Face dataset
    uv run run_label_app.py my_signs.txt     # or a local file

A local file is plain text (one sign per line) or JSONL with a "sign" field.
"""
import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from evals.suites import get_suite
from pipeline import label_app
from pipeline.signs import CATEGORIES, DATASET, sign_counts

ROOT = Path(__file__).parent
DATA = ROOT / "data"


def read_signs(source, categories=None):
    """A dataset (hf://... , .parquet, .csv) or a local .txt / .jsonl file."""
    if source.startswith("hf://") or source.endswith((".parquet", ".csv")):
        return list(sign_counts(source, categories=categories or CATEGORIES).index)
    path = Path(source)
    lines = [l.strip() for l in path.read_text().splitlines() if l.strip()]
    if path.suffix == ".jsonl":
        return [json.loads(l)["sign"] for l in lines]
    return lines


def main():
    load_dotenv(Path(__file__).parent / ".env")  # HF_TOKEN, LANGFUSE_*
    ap = argparse.ArgumentParser(description="Run the labeling app locally.")
    ap.add_argument("signs", nargs="?", default=DATASET, help="dataset path or local file")
    ap.add_argument("--category", action="append",
                    help=f"dataset category to keep, repeatable, or 'all' (default: {', '.join(CATEGORIES)})")
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash")
    ap.add_argument("--source", default="review", choices=["review", "random_sample"],
                    help="recorded on items added to the eval suite")
    ap.add_argument("--reviewer", default="unknown")
    args = ap.parse_args()

    label_app.FEEDBACK_PATH = DATA / "feedback.jsonl"
    label_app.LABELED_PATH = DATA / "labeled.jsonl"      # output: Export merges into it

    signs = read_signs(args.signs, args.category)
    print(f"{len(signs)} unique signs from {args.signs}")
    label_app.build_app(
        signs, model_id=args.model, reviewer=args.reviewer,
        vocab_path=ROOT / "vocab" / "sf.json", tokens_path=ROOT / "config" / "tokens.json",
        resolutions_path=ROOT / "config" / "resolutions.jsonl",
        suite=get_suite("sf"), suite_source=args.source,
        langfuse_client=label_app._langfuse(),
    ).launch()


if __name__ == "__main__":
    main()
