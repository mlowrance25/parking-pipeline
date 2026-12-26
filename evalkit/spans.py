"""Compare typed spans (type, text) against gold. No dependencies, so it is easy to test
and reuse outside evals (e.g. to score shadow-mode labels against human reviews).

A span is correct when its type AND its normalized text match a gold span (multiset matching,
so a sign with two TIs needs two matching TIs). The abstain type (default "?") is special:
- predicted "?" where gold has a real type  -> abstention: not an error, but a miss for recall
- predicted "?" where gold is also "?"      -> correct
Precision is measured on committed (non-abstain) predictions only, which is the number the
auto-approval gate cares about: "when the model commits, how often is it right?"
"""
import re
from collections import Counter

SEPARATORS = "/,;&|"


def norm(text):
    t = re.sub(r"\s+", " ", (text or "").upper()).strip()
    return t.strip(SEPARATORS).strip()


def compare(pred, gold, abstain="?"):
    """pred, gold: lists of (type, text). Returns counts plus a diff for drill-down."""
    pred = [(t, norm(x)) for t, x in pred]
    gold = [(t, norm(x)) for t, x in gold]
    g = Counter(gold)
    tp, matched = 0, Counter()
    for p in pred:
        if g[p] > 0:
            g[p] -= 1
            tp += 1
            matched[p] += 1
    unmatched_pred = list((Counter(pred) - matched).elements())
    missed_gold = list(g.elements())

    # Same text, different type: a type confusion (the most useful thing to look at).
    gold_by_text = {}
    for t, x in missed_gold:
        gold_by_text.setdefault(x, []).append(t)
    confusions, abstained, fp = [], 0, 0
    for t, x in unmatched_pred:
        if t == abstain:
            abstained += 1
            if x in gold_by_text and gold_by_text[x]:
                gold_by_text[x].pop()
            continue
        fp += 1
        if gold_by_text.get(x):
            confusions.append({"text": x, "gold": gold_by_text[x].pop(), "pred": t})

    committed = sum(1 for t, _ in pred if t != abstain)
    committed_tp = sum(n for (t, _), n in matched.items() if t != abstain)
    return {
        "tp": tp, "fp": fp, "fn": len(missed_gold), "abstained": abstained,
        "n_pred": len(pred), "n_gold": len(gold), "committed": committed, "committed_tp": committed_tp,
        "exact": int(not unmatched_pred and not missed_gold),
        "confusions": confusions,
        "unmatched_pred": unmatched_pred, "missed_gold": missed_gold, "gold": gold,
    }


def micro(rows):
    """Aggregate compare() results: micro precision / recall / F1 over all spans."""
    tp = sum(r["committed_tp"] for r in rows)
    committed = sum(r["committed"] for r in rows)
    all_tp = sum(r["tp"] for r in rows)
    gold = sum(r["n_gold"] for r in rows)
    p = tp / committed if committed else 0.0
    r = all_tp / gold if gold else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def per_type(rows, abstain="?"):
    """Recall per gold type: of the gold spans of type T, how many were labeled T."""
    hit, total = Counter(), Counter()
    for r in rows:
        missed = Counter(t for t, _ in r["missed_gold"])
        types = Counter()
        for t, _ in r.get("gold", []):
            types[t] += 1
        for t, n in types.items():
            total[t] += n
            hit[t] += n - missed[t]
    return {t: hit[t] / total[t] for t in sorted(total)}
