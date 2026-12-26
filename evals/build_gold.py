"""Bulk-add reviewed labels to an eval suite's draft (stage 1, without the UI).

    python evals/build_gold.py data/labeled.jsonl --signs evals/samples/sf_random_150.txt --source random_sample
    python -m evalkit.suite evals/suites sf --project parking-pipeline --task token_labeling diff
    python -m evalkit.suite evals/suites sf --project parking-pipeline --task token_labeling publish --notes "..."

Only human-reviewed, complete records are added: no auto labels, no holds. Span text goes
through label_app.clean_span, the same clean-up the app applies. Publishing is a separate step.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import label_app as la  # noqa: E402
from evals.suites import get_suite  # noqa: E402


def reviewed_records(labeled_path, only=None):
    seen = set()
    for line in Path(labeled_path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        sign = " ".join(r["sign"].split())
        if r.get("source") != "human" or r.get("status") != "complete" or sign in seen:
            continue
        if only is not None and sign not in only:
            continue
        seen.add(sign)
        yield r["sign"], [[t["type"], la.clean_span(t["text"])] for t in r["tokens"]], r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("labeled")
    ap.add_argument("--suite", default="sf")
    ap.add_argument("--signs", help="only signs listed in this file, e.g. a random sample")
    ap.add_argument("--source", default="review", help="random_sample | review | production_trace | manual")
    ap.add_argument("--by", default="unknown")
    a = ap.parse_args()
    only = None
    if a.signs:
        only = {" ".join(l.split()) for l in Path(a.signs).read_text().splitlines() if l.strip()}
    suite, counts = get_suite(a.suite), {"added": 0, "updated": 0, "unchanged": 0}
    for sign, tokens, r in reviewed_records(a.labeled, only):
        _, how = suite.add(sign, tokens, source=a.source, added_by=r.get("reviewer", a.by),
                           trace_id=r.get("trace_id"))
        counts[how] += 1
    total = sum(counts.values())
    if only is not None and total < len(only):
        print(f"warning: {len(only) - total} listed signs are not reviewed and complete yet")
    print(f"{counts} -> draft now {len(suite.draft())} items {suite.composition()}")
