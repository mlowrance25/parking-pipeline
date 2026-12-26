"""Runs the LangFuse experiment end to end with the real SDK and a scripted model.
No network: LangFuse points at an unreachable host, so nothing is sent."""
import json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.update(LANGFUSE_PUBLIC_KEY="pk-lf-test", LANGFUSE_SECRET_KEY="sk-lf-test",
                  LANGFUSE_HOST="http://127.0.0.1:9")

from evals import run_experiment as rx

from evals.suites import get_suite
GOLD = get_suite("sf").load(1)
BY_SIGN = {r["input"]: r["expected_output"] for r in GOLD}
ORDER = sorted(BY_SIGN)


def scripted(prompt):
    """Answers from gold, with 3 known mistakes."""
    sign = next(s for s in BY_SIGN if json.dumps(s) in prompt)
    toks = [list(t) for t in BY_SIGN[sign]]
    k = ORDER.index(sign)
    meta = {"call_id": "x", "trace_id": None, "model_id": "scripted", "input_tokens": 1000, "output_tokens": 100}
    if k == 0:
        return "sorry, no json", meta
    if k == 1:
        toks[-1][0] = "?"
    if k == 2:
        toks[0][0] = "C" if toks[0][0] != "C" else "RS"
    return json.dumps({"signs": [{"id": 0, "tokens": [{"type": t, "text": x} for t, x in toks]}]}), meta


def test_experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "HISTORY", tmp_path / "eval_history.jsonl")
    result, rec = rx.run("scripted/x", "sf", 1, caller=scripted, concurrency=4)
    n = len(GOLD)
    assert rec["n"] == n
    assert abs(rec["exact_rate"] - round((n - 3) / n, 4)) < 1e-4, rec
    assert abs(rec["parse_fail_rate"] - round(1 / n, 4)) < 1e-4, rec
    assert rec["abstain_rate"] > 0 and rec["span_precision"] < 1
    assert rec["tokens_per_item"] == 1100
    assert {"gold": "MT", "pred": "C", "n": 1} in rec["top_confusions"] or rec["top_confusions"], rec
    names = {e.name for r in result.item_results for e in r.evaluations}
    assert names == {"exact", "span_f1"}, names
    run_names = {e.name for e in result.run_evaluations}
    assert {"exact_rate", "span_precision", "span_recall", "span_f1", "abstain_rate",
            "parse_fail_rate", "tokens_per_item"} <= run_names, run_names
    hist = [json.loads(l) for l in rx.HISTORY.read_text().splitlines()]
    assert hist[-1]["prompt_version"] == rx.la.prompt_version() and hist[-1]["gold"] == "sf/v1" and rec["data_source"] == "local"


def test_uses_langfuse_dataset_when_pushed(monkeypatch, tmp_path):
    """A pushed version runs on the LangFuse dataset, so runs line up item by item."""
    from evalkit.suite import Suite
    s = Suite(tmp_path, "sf", "parking-pipeline", "token_labeling")
    for r in GOLD[:3]:
        s.add(r["input"], r["expected_output"])
    s.publish("t")
    man = s.manifest(); man["versions"][0]["dataset"] = "parking-pipeline/token_labeling/sf/v1"
    s.manifest_path.write_text(json.dumps(man))
    monkeypatch.setattr(rx, "get_suite", lambda name: s)
    monkeypatch.setattr(rx, "HISTORY", tmp_path / "h.jsonl")
    calls = {}

    class DS:
        def run_experiment(self, **k):
            calls.update(k)
            from langfuse import Langfuse
            return Langfuse().run_experiment(data=[{"input": r["input"], "expected_output": r["expected_output"]}
                                                   for r in GOLD[:3]], **k)

    class LF:
        def get_dataset(self, name):
            calls["dataset"] = name
            return DS()
        def flush(self): pass

    _, rec = rx.run("scripted/x", "sf", 1, caller=scripted, lf=LF())
    assert calls["dataset"] == "parking-pipeline/token_labeling/sf/v1" and rec["data_source"] == "langfuse_dataset"
    assert rec["n"] == 3
