"""Run the token-labeling eval as a LangFuse experiment, one model per run.

    python evals/run_experiment.py --model deepseek-ai/DeepSeek-V4.1-Flash               # suite sf, latest version
    python evals/run_experiment.py --model Qwen/Qwen3-235B-A22B --version 2 --limit 5     # smoke test
    python evals/run_experiment.py --model qwen2.5:7b --base-url http://localhost:11434/v1 --concurrency 1

The items come from a published suite version (evals/suites/<suite>/vN.jsonl). If that version
was pushed to LangFuse, the run uses the LangFuse dataset so runs line up item by item;
otherwise it uses the local file. Never runs against the draft.

Results appear under Experiments in LangFuse: chart the run scores across runs, select two
runs to compare sign by sign, open any sign's trace. Each run's summary is also appended to
evals/history/eval_history.jsonl: LangFuse keeps 30 days on the free plan, this file keeps all.

What is measured
- The production prompt (label_app.build_prompt) and production caller, with no reviewer
  corrections in the prompt (they come from the same reviews as the gold, so they would leak).
- By default the spans after the app's own clean-up (what a reviewer sees); --raw scores the
  model's spans as returned.
- One sign per call. Production sends 10; accuracy in batches can differ.
- Runs are comparable only with the same suite version and prompt_version.
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline"))
import label_app as la  # noqa: E402

from evalkit.langfuse_eval import span_evaluator, span_run_evaluator, summarize  # noqa: E402

from evals.suites import get_suite  # noqa: E402

EVALS = Path(__file__).parent
HISTORY = EVALS / "history" / "eval_history.jsonl"


def load_items(suite, version, limit=None):
    rows = suite.load(version)
    rows = rows[:limit] if limit else rows
    return [{"input": r["input"], "expected_output": r["expected_output"],
             "metadata": {"item_id": r["id"], **r["metadata"]}} for r in rows]


def parse_spans(completion, sign, pipeline=True):
    data = la.parse(completion)
    tokens = next((s.get("tokens", []) for s in data.get("signs", []) if s.get("id") in (0, "0")), [])
    if not pipeline:
        return [[t.get("type"), t.get("text")] for t in tokens]
    kept, _uncovered, why = la.locate(sign, tokens)
    kept, _why, _ev, _lt = la.split_joined(sign, kept, why, [None] * len(kept))
    return [list(k) for k in kept]


def make_task(caller, pipeline=True):
    def task(*, item, **kwargs):
        sign = item["input"] if isinstance(item, dict) else item.input
        text, meta = la.call_llm(caller, la.build_prompt([sign], corrections=[]))
        out = {"input_tokens": meta.get("input_tokens", 0), "output_tokens": meta.get("output_tokens", 0),
               "parse_error": None, "pred": []}
        try:
            out["pred"] = parse_spans(text, sign, pipeline)
        except Exception as e:
            out["parse_error"] = str(e)[:300]
        return out
    return task


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def run(model, suite_name="sf", version="latest", caller=None, pipeline=True, limit=None,
        concurrency=4, lf=None, use_dataset=True, base_url=None):
    from langfuse import get_client
    lf = lf or get_client()
    suite = get_suite(suite_name)
    v = suite.latest() if version == "latest" else int(version)
    if v is None:
        raise SystemExit(f"suite {suite_name!r} has no published version; publish one first")
    entry = next(e for e in suite.manifest()["versions"] if e["version"] == v)
    caller = caller or la.make_caller(model, own_trace=False, environment="eval",
                                      base_url=base_url)
    gold = f"{suite_name}/v{v}"
    meta = {"project": la.PROJECT, "task": "token_labeling", "task_family": la.TASK_FAMILY,
            "gold": gold, "suite_hash": entry["hash"], "model": model,
            "prompt_version": la.prompt_version(), "app_version": la.APP_VERSION,
            "git_sha": git_sha(), "pipeline": str(pipeline),
            "base_url": base_url or "huggingface"}
    common = dict(
        run_name=f"{model.split('/')[-1]} · {meta['prompt_version']} · "
                 f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M}",
        description="Token labeling with the production prompt, one sign per call",
        task=make_task(caller, pipeline), evaluators=[span_evaluator()],
        run_evaluators=[span_run_evaluator()], max_concurrency=concurrency, metadata=meta)
    if use_dataset and entry.get("dataset") and not limit:
        meta["data_source"] = "langfuse_dataset"
        result = lf.get_dataset(entry["dataset"]).run_experiment(name=f"{la.PROJECT}/token_labeling/{gold}", **common)
    else:
        meta["data_source"] = "local"
        result = lf.run_experiment(name=f"{la.PROJECT}/token_labeling/{gold}",
                                   data=load_items(suite, v, limit), **common)
    lf.flush()
    summary = summarize(result.item_results)
    record = {"at": datetime.now(timezone.utc).isoformat(), **meta,
              **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()
                 if k != "confusions"},
              "top_confusions": _top(summary["confusions"])}
    HISTORY.parent.mkdir(exist_ok=True)
    with HISTORY.open("a") as f:
        f.write(json.dumps(record) + "\n")
    return result, record


def _top(confusions, k=10):
    from collections import Counter
    return [{"gold": g, "pred": p, "n": n}
            for (g, p), n in Counter((c["gold"], c["pred"]) for c in confusions).most_common(k)]


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")  # HF_TOKEN, LANGFUSE_*
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--suite", default="sf")
    ap.add_argument("--version", default="latest")
    ap.add_argument("--local", action="store_true", help="use the local file even if a LangFuse dataset exists")
    ap.add_argument("--raw", action="store_true", help="score the model's spans before app clean-up")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=4, help="parallel calls; keep low for HF rate limits")
    ap.add_argument("--base-url", help="OpenAI-compatible server, e.g. http://localhost:11434/v1 for Ollama")
    a = ap.parse_args()
    _, rec = run(a.model, a.suite, a.version, pipeline=not a.raw, limit=a.limit,
                 concurrency=a.concurrency, use_dataset=not a.local, base_url=a.base_url)
    print(json.dumps({k: rec[k] for k in ("model", "gold", "data_source", "prompt_version", "n", "exact_rate",
                                         "span_precision", "span_recall", "abstain_rate",
                                         "parse_fail_rate", "tokens_per_item", "top_confusions")}, indent=1))
