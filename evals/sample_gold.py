"""Draw a random sample of signs to review as gold: dataset -> evals/samples/<name>.txt

    python evals/sample_gold.py hf://datasets/lowlow25/eams_parquet --name sf_random_150 -n 150
    python evals/sample_gold.py data/eams.parquet --name sf_random_150 --exclude data/labeled.jsonl

Why random: the label app shows one sign per new pattern, so the signs you've reviewed so far
over-represent rare formats. A random sample of unique sign texts measures the signs the
pipeline will actually see. Then review the sample in label_app and build the gold set from it:

    texts = open("evals/samples/sf_random_150.txt").read().splitlines()
    demo = build_app(texts, ...)                      # review every sign by hand
    python evals/build_gold.py data/labeled.jsonl --name sf_v2 --signs evals/samples/sf_random_150.txt

Unique texts are sampled uniformly (each distinct sign once), matching labeling work. The
number of rows each text appears on is written alongside, for row-weighted accuracy later.
"""
import argparse
import json
import random
import re
from pathlib import Path


def norm(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def load(path, column, category_column=None, categories=None):
    import pandas as pd
    df = pd.read_csv(path) if str(path).endswith(".csv") else pd.read_parquet(path)
    if column not in df.columns:
        raise SystemExit(f"no column {column!r}; columns are {list(df.columns)}")
    if categories:
        df = df[df[category_column].isin(categories)]
    texts = df[column].dropna().map(norm)
    return texts[texts != ""].value_counts()        # unique text -> row count


def reviewed(paths):
    seen = set()
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                seen.add(norm(r.get("sign") or r.get("input") or ""))
    return seen


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="parquet/csv path or hf://datasets/... URL")
    ap.add_argument("--name", required=True)
    ap.add_argument("-n", type=int, default=150)
    ap.add_argument("--column", default="legend")
    ap.add_argument("--category-column", default="sign_category")
    ap.add_argument("--category", action="append", help="keep only these categories (repeatable)")
    ap.add_argument("--exclude", action="append", default=[],
                    help="jsonl of signs already reviewed or in gold (repeatable)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(__file__).parent / "samples" / f"{a.name}.txt"
    if out.exists():
        raise SystemExit(f"{out} exists; samples are frozen. Use a new --name.")
    counts = load(a.source, a.column, a.category_column, a.category)
    skip = reviewed(a.exclude)
    pool = sorted(t for t in counts.index if t not in skip)
    if len(pool) < a.n:
        print(f"only {len(pool)} unreviewed unique signs; taking all of them")
    picked = random.Random(a.seed).sample(pool, min(a.n, len(pool)))
    out.parent.mkdir(exist_ok=True)
    out.write_text("".join(t + "\n" for t in picked))
    out.with_suffix(".counts.json").write_text(json.dumps({t: int(counts[t]) for t in picked}, indent=1))
    print(f"{len(counts)} unique signs ({int(counts.sum())} rows), {len(skip & set(counts.index))} "
          f"already reviewed; sampled {len(picked)} with seed {a.seed} -> {out}")
