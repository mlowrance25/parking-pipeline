"""Stage 2: decompose labeled tokens into JSON values. Deterministic: no LLM, same input -> same output.

    labeled.jsonl (stage 1)  +  vocab/<city>.json  ->  values.jsonl  +  report

Two kinds of token:
- VALUE tokens (TI, DW, DI, DE, DO, HI, MT, BR, R, UE-permits, C-measurements) are parsed by
  universal rules below. These formats are the same in every city, so they live in code.
- VOCABULARY tokens (RS, S, E, and UE/C text the rules can't read) mean whatever the city says
  they mean (NPRK = no parking). Code can't infer that, so it is looked up in vocab/<city>.json,
  which is reviewed data, not code.

Anything that can't be parsed or looked up is a HOLD, never a guess. Holds name what's missing.

Usage (from the repo root):
    python -m pipeline.decompose data/labeled.jsonl --vocab vocab/sf.json --out data/values.jsonl
    python -m pipeline.decompose data/labeled.jsonl --vocab vocab/sf.json --add-missing-vocab
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

DECOMPOSER_VERSION = "decompose 0.3"

DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
DAY_ALIAS = {
    "MO": "mon", "MON": "mon", "MONDAY": "mon",
    "TU": "tue", "TUE": "tue", "TUES": "tue", "TUESDAY": "tue",
    "WED": "wed", "WEDS": "wed", "WEDNESDAY": "wed",
    "TH": "thu", "THU": "thu", "THUR": "thu", "THURS": "thu", "THURSDAY": "thu",
    "FR": "fri", "FRI": "fri", "FRIDAY": "fri", "FRIDAYS": "fri",
    "SAT": "sat", "SATURDAY": "sat",
    "SU": "sun", "SUN": "sun", "SUNDAY": "sun",
}
ALL_DAYS_WORDS = {"DAILY", "EVERYDAY", "EVERY DAY", "7 DAYS"}
VOCAB_TYPES = ("RS", "S", "E", "UE", "C")


class Hold(Exception):
    """A token that can't be decomposed. `reason` groups holds; `detail` says what's missing."""
    def __init__(self, reason, detail):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


def norm(text):
    return re.sub(r"\s+", " ", text.strip().upper())


# --- times ----------------------------------------------------------------------------------

_CLOCK = re.compile(r"^(\d{1,2})(?:[:;.](\d{2}))?\s*(AM|PM|A|P)$")


def parse_time(s):
    """'7AM' -> '07:00', '8:30PM' -> '20:30', '12NN'/'NOON' -> '12:00', '12MN'/'MIDNIGHT' -> '00:00'."""
    t = norm(s).replace(" ", "")
    if t in ("NOON", "12NN", "12N"):
        return "12:00"
    if t in ("MIDNIGHT", "12MN", "12M"):
        return "00:00"
    m = _CLOCK.match(t)
    if not m:
        raise Hold("unparsed_value", f"time {s!r}")
    h, mins, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3)[0]
    if not (1 <= h <= 12 and mins < 60):
        raise Hold("unparsed_value", f"time out of range {s!r}")
    h = (0 if h == 12 else h) + (12 if ap == "P" else 0)
    return f"{h:02d}:{mins:02d}"


def parse_TI(text):
    t = norm(text)
    if t in ("AT ALL TIMES", "ANYTIME", "ANY TIME", "24 HRS", "24 HR", "24HRS", "24 HOURS"):
        return {"all_day": True}
    if t in ("ALL OTHER TIMES",):
        # Its meaning depends on the sign's other rule; composition resolves it.
        return {"relative": "all_other_times"}
    parts = re.split(r"\s*-\s*", t)
    if len(parts) != 2:
        raise Hold("unparsed_value", f"time range {text!r}")
    start, end = parse_time(parts[0]), parse_time(parts[1])
    if end == "00:00":
        end = "24:00"          # a range ending at midnight runs to the end of the day
    return {"start_time": start, "end_time": end}


def parse_TIL(text):
    """'7AM-9:30AM/1PM-6PM' -> {"windows": [{start, end}, {start, end}]}: several TIs sharing the days."""
    parts = [x for x in re.split(r"\s*/\s*", norm(text)) if x]
    if len(parts) < 2:
        raise Hold("unparsed_value", f"time interval list needs 2+ ranges: {text!r}")
    return {"windows": [parse_TI(x) for x in parts]}


# --- days -----------------------------------------------------------------------------------

def day_of(word):
    d = DAY_ALIAS.get(norm(word))
    if not d:
        raise Hold("unparsed_value", f"day {word!r}")
    return d


def day_range(a, b):
    s, e = DAYS.index(day_of(a)), DAYS.index(day_of(b))
    return DAYS[s:e + 1] if s <= e else DAYS[s:] + DAYS[:e + 1]     # wraps: FRI-MON


def parse_DW(text):
    t = norm(text)
    if t in ALL_DAYS_WORDS:
        return {"days": list(DAYS)}
    if re.fullmatch(r"SCHOOL DAYS?", t):
        return {"day_set": "school_days"}       # a calendar, not weekdays: composition/translation decide
    words = re.split(r"[\s,&/]+|\bAND\b", t)
    return {"days": [day_of(w) for w in words if w]}


def parse_DI(text):
    parts = re.split(r"\s*-\s*", norm(text))
    if len(parts) != 2:
        raise Hold("unparsed_value", f"day range {text!r}")
    return {"days": day_range(*parts)}


def parse_DE(text):
    t = re.sub(r"^EXC(EPT)?\.?\s+", "", norm(text))
    days, holidays = [], False
    for part in re.split(r"\s*(?:&|,|\bAND\b)\s*", t):
        if not part:
            continue
        if re.fullmatch(r"HOLIDAYS?", part):
            holidays = True
        elif "-" in part:
            days += day_range(*re.split(r"\s*-\s*", part))
        else:
            days.append(day_of(part))
    return {"except_days": [d for d in DAYS if d in days], "except_holidays": holidays}


def parse_DO(text):
    m = re.fullmatch(r"(.+?)\s+([A-Z]+)\s+OF\s+(?:THE\s+)?MONTH", norm(text))
    if not m:
        raise Hold("unparsed_value", f"day occurrence {text!r}")
    nums = [int(n) for n in re.findall(r"(\d+)(?:ST|ND|RD|TH)", m.group(1))]
    if not nums or any(n < 1 or n > 5 for n in nums):
        raise Hold("unparsed_value", f"occurrences in {text!r}")
    return {"day": day_of(m.group(2)), "occurrences": nums}


def parse_HI(text):
    if re.fullmatch(r"INCL(UDING|UDES|\.)?\s+HOLIDAYS?", norm(text)):
        return {"holidays": "included"}
    raise Hold("unparsed_value", f"holiday inclusion {text!r}")


# --- durations, prices ----------------------------------------------------------------------

def parse_MT(text):
    m = re.fullmatch(r"(\d+)\s*(HR|HRS|HOUR|HOURS|MIN|MINS|MINUTE|MINUTES)", norm(text))
    if not m:
        raise Hold("unparsed_value", f"duration {text!r}")
    n = int(m.group(1))
    return {"minutes": n * 60 if m.group(2).startswith("H") else n}


def parse_price(text):
    m = re.fullmatch(r"\$\s*(\d+(?:\.\d{1,2})?)\s*(?:(?:/|PER)\s*(HR|HOUR|MIN|DAY))?", norm(text))
    if not m:
        raise Hold("unparsed_value", f"price {text!r}")
    per = {"HR": "hour", "HOUR": "hour", "MIN": "minute", "DAY": "day"}.get(m.group(2) or "")
    return {"amount": float(m.group(1)), "per": per}


# --- who: user exceptions, conditions -------------------------------------------------------

def parse_UE(text, vocab):
    t = norm(text)
    m = re.fullmatch(r'EXC(?:EPT)?\.?\s+"?([A-Z0-9]{1,4})"?\s+PERMITS?(?:\s+HOLDERS?)?', t)
    if m:
        return {"user_class": "permit", "code": m.group(1)}
    # Who else is exempt ("AUTHORIZED MUNI VEHICLES") is city vocabulary.
    who = re.sub(r"^EXC(?:EPT)?\.?\s+", "", t)
    return {"exempt": lookup(vocab, "UE", who)}


def parse_C(text, vocab):
    t = norm(text)
    m = re.search(r"OVER\s+(\d+(?:\.\d+)?)\s*(FT|FEET|')\s*(HIGH|TALL|LONG|WIDE)?", t)
    if m:
        dim = {"HIGH": "height", "TALL": "height", "LONG": "length", "WIDE": "width"}.get(m.group(3) or "", "size")
        return {f"{dim}_over_ft": float(m.group(1))}
    return lookup(vocab, "C", t)


# --- vocabulary -----------------------------------------------------------------------------

def lookup(vocab, typ, text):
    """Meaning of a city term. Missing or not-yet-defined (null) entries are holds."""
    key = norm(text)
    table = vocab.get(typ, {})
    if key not in table:
        raise Hold("unmapped_vocab", f"{typ} {key!r} is not in the vocabulary")
    if table[key] is None:
        raise Hold("unmapped_vocab", f"{typ} {key!r} is listed but not defined yet")
    return table[key]


PARSERS = {
    "TI": parse_TI, "TIL": parse_TIL, "DW": parse_DW, "DI": parse_DI, "DE": parse_DE, "DO": parse_DO,
    "HI": parse_HI, "MT": parse_MT, "BR": parse_price, "R": parse_price,
}


def strip_punctuation(text):
    """'/8AM-7PM' -> '8AM-7PM', '(5 MIN)' -> '5 MIN'. Only edge separators and one pair of wrapping
    parentheses are removed (older exports kept them); nothing inside the value changes."""
    t = text.strip().strip("/,;&|").strip()
    if t.startswith("(") and t.endswith(")"):
        t = t[1:-1].strip()
    return t


def decompose_token(typ, text, vocab):
    if typ in PARSERS:
        return PARSERS[typ](strip_punctuation(text)), "parser"
    if typ == "UE":
        return parse_UE(text, vocab), "parser+vocab"
    if typ == "C":
        return parse_C(text, vocab), "parser+vocab"
    if typ == "?":
        raise Hold("unknown_type", "held span (?) should not reach decomposition")
    # RS, S, E, and any token type added during review: its meaning is city vocabulary.
    return lookup(vocab, typ, text), "vocab"


def decompose_record(rec, vocab):
    out_tokens, holds = [], []
    for tok in rec["tokens"]:
        typ, text = tok["type"], tok["text"]
        entry = {"type": typ, "text": text, "label_strategy": tok.get("strategy"),
                 "label_confidence": tok.get("confidence")}
        try:
            entry["value"], entry["value_source"] = decompose_token(typ, text, vocab)
        except Hold as h:
            entry["hold"] = {"reason": h.reason, "detail": h.detail}
            holds.append({"type": typ, "text": text, "reason": h.reason, "detail": h.detail})
        out_tokens.append(entry)
    return {"sign": rec["sign"], "label_source": rec.get("source"),
            "status": "held" if holds else "decomposed", "holds": holds, "tokens": out_tokens,
            "decomposer_version": DECOMPOSER_VERSION,
            "vocab_revision": vocab.get("_meta", {}).get("revision", vocab.get("_meta", {}).get("version"))}


# --- run --------------------------------------------------------------------------------------

def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def run(labeled_path, vocab_path, out_path=None, add_missing_vocab=False):
    vocab = json.loads(Path(vocab_path).read_text())
    recs = load_jsonl(labeled_path)
    ready = [r for r in recs if r.get("status", "complete") == "complete"]
    skipped = len(recs) - len(ready)
    results = [decompose_record(r, vocab) for r in ready]

    if out_path:
        Path(out_path).write_text("".join(json.dumps(r) + "\n" for r in results))

    if add_missing_vocab:
        added = 0
        for r in results:
            for h in r["holds"]:
                if h["reason"] == "unmapped_vocab":
                    key = h["text"] if h["type"] != "UE" else re.sub(r"^EXC(?:EPT)?\.?\s+", "", norm(h["text"]))
                    table = vocab.setdefault(h["type"], {})
                    if norm(key) not in table:
                        table[norm(key)] = None
                        added += 1
        Path(vocab_path).write_text(json.dumps(vocab, indent=2, ensure_ascii=False) + "\n")
        print(f"Added {added} undefined terms to {vocab_path} (set to null). Fill them in and rerun.")

    report(results, skipped)
    return results


def report(results, skipped=0):
    n = len(results)
    done = sum(r["status"] == "decomposed" for r in results)
    print(f"\nPolicies decomposed: {done}/{n}" + (f"  ({skipped} skipped: still held in labeling)" if skipped else ""))
    by_type, ok_type = Counter(), Counter()
    holds = defaultdict(Counter)
    for r in results:
        for t in r["tokens"]:
            by_type[t["type"]] += 1
            if "hold" in t:
                holds[t["hold"]["reason"]][f'{t["type"]} {norm(t["text"])!r}'] += 1
            else:
                ok_type[t["type"]] += 1
    print("Tokens with a value, by type: " +
          ", ".join(f"{k} {ok_type[k]}/{by_type[k]}" for k in sorted(by_type)))
    for reason, items in holds.items():
        print(f"\n{reason} ({sum(items.values())} tokens, {len(items)} distinct):")
        for item, c in items.most_common():
            print(f"  {c:>3}x  {item}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labeled")
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--out")
    ap.add_argument("--add-missing-vocab", action="store_true",
                    help="list every unmapped term in the vocab file as null, ready to fill in")
    a = ap.parse_args()
    run(a.labeled, a.vocab, a.out, a.add_missing_vocab)


if __name__ == "__main__":
    main()
