"""LangFuse experiment evaluators for typed-span tasks. Reusable across projects.

The task function must return a dict: {"pred": [[type, text], ...], "parse_error": str|None,
"input_tokens": int, "output_tokens": int}. Each item's expected_output is [[type, text], ...].

Item scores (one per sign, visible in the experiment's item-by-item comparison):
    exact, span_f1
Run scores (one per run, charted across runs on the Experiments page):
    exact_rate, span_precision, span_recall, span_f1, abstain_rate, parse_fail_rate,
    tokens_per_item

Run scores are computed from summed counts (micro), not by averaging per-item scores.
"""
from langfuse import Evaluation

from .spans import compare, micro


def _counts(output, expected, abstain):
    pred = (output or {}).get("pred") or []
    return compare([tuple(x) for x in pred], [tuple(x) for x in expected], abstain=abstain)


def span_evaluator(abstain="?"):
    def evaluate(*, input, output, expected_output, metadata=None, **kwargs):
        c = _counts(output, expected_output, abstain)
        m = micro([c])
        if (output or {}).get("parse_error"):
            comment = f"parse error: {output['parse_error'][:200]}"
        elif c["exact"]:
            comment = "exact"
        else:
            parts = [f"{x['text']}: gold {x['gold']} got {x['pred']}" for x in c["confusions"]]
            shown = {x["text"] for x in c["confusions"]}
            parts += [f"missed {t} '{x}'" for t, x in c["missed_gold"] if x not in shown]
            parts += [f"extra {t} '{x}'" for t, x in c["unmatched_pred"] if x not in shown]
            comment = "; ".join(parts)[:1000]
        counts = {k: c[k] for k in ("tp", "fp", "fn", "abstained", "n_pred", "n_gold")}
        return [
            Evaluation(name="exact", value=bool(c["exact"]), data_type="BOOLEAN", comment=comment,
                       metadata={"confusions": c["confusions"], **counts}),
            Evaluation(name="span_f1", value=round(m["f1"], 4)),
        ]
    return evaluate


def summarize(item_results, abstain="?"):
    """Aggregate metrics for a run. Also used to write the permanent history record."""
    rows, parse_fail, tokens, n = [], 0, 0, 0
    for r in item_results:
        item = r.item if isinstance(r.item, dict) else {"expected_output": r.item.expected_output}
        out = r.output or {}
        rows.append(_counts(out, item.get("expected_output") or [], abstain))
        parse_fail += 1 if out.get("parse_error") or r.output is None else 0
        tokens += (out.get("input_tokens") or 0) + (out.get("output_tokens") or 0)
        n += 1
    m = micro(rows)
    n_pred = sum(x["n_pred"] for x in rows)
    return {
        "n": n,
        "exact_rate": sum(x["exact"] for x in rows) / n if n else 0.0,
        "span_precision": m["precision"], "span_recall": m["recall"], "span_f1": m["f1"],
        "abstain_rate": sum(x["abstained"] for x in rows) / n_pred if n_pred else 0.0,
        "parse_fail_rate": parse_fail / n if n else 0.0,
        "tokens_per_item": tokens / n if n else 0.0,
        "confusions": [c for x in rows for c in x["confusions"]],
    }


def span_run_evaluator(abstain="?"):
    def evaluate(*, item_results, **kwargs):
        s = summarize(item_results, abstain)
        return [Evaluation(name=k, value=round(v, 4)) for k, v in s.items()
                if k not in ("n", "confusions")]
    return evaluate
