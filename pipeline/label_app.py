"""Label policies with tokens. Confirmed patterns auto-label; you review only new ones.

Colab:
    import sys; sys.path.insert(0, "/content/token_folder")
    from label_app import build_app
    demo = build_app(unique_texts, model_id="deepseek-ai/DeepSeek-V4.1-Flash")
    demo.launch(share=True, debug=True)

How it works
- The LLM labels a batch; you fix token types and Save.
- Each saved policy becomes a TEMPLATE: vocabulary tokens (RS, S, E, C, ?) are kept
  as literal text; value tokens (times, days, durations, prices) become slots.
- Universal formats (times, days, day ranges, exceptions, durations, prices) come from
  a built-in LIBRARY. Formats it doesn't cover are learned from approved spans.
  Dataset-specific vocabulary (restrictions, symbols, conditions) is always learned.
- The library also checks the LLM: '7AM-6PM' labeled DW gets a hint that it looks like TI.
  'TA (SYM) NO PARKING 6AM-2PM TUESDAY' -> TA (SYM) | NO PARKING | <time range> | <day>
- After a template is approved N times with no corrections it is TRUSTED, and every
  matching policy is labeled automatically (source="auto").
- Batches pick one policy per not-yet-covered pattern, biggest patterns first.
"""
import hashlib
import json
import random
import uuid
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import gradio as gr

# --- tokens ----------------------------------------------------------------------

TOKENS = {
    "RS": ("Restriction", "Curb activity allowed or prohibited, incl. who it's for",
           "NO PARKING, NPRK, PRK, TOUR BUS PRK ONLY, PLO (passenger loading only), NO STOPPING"),
    "C":  ("Condition",   "Vehicle property limiting which vehicles it applies to", "VEH OVER 6 FT HIGH"),
    "S":  ("Symbol",      "Symbol or enforcement marker on the sign", "TA (SYM)"),
    "E":  ("Event",       "Named recurring activity the rule exists for", "STREET CLEANING"),
    "MT": ("Max time",    "Duration limit", "2 HR, 30 MIN, 5 MIN"),
    "TI": ("Time interval", "ONE time-of-day range or all-times phrase (no days)",
           "7AM-6PM, 8:30AM-12PM, ANYTIME"),
    "DW": ("Day word",    "Single day or named set of days", "THURSDAY, EVERYDAY, DAILY, SCHOOL DAYS"),
    "DI": ("Day interval", "Day range with a dash", "MON-FRI"),
    "DE": ("Day exception", "Excluded days/holidays after EXC", "EXC SUN, EXC SAT & SUN"),
    "DO": ("Day occurrence", "Specific occurrences of a weekday within a month (one token, keep whole)",
           "1ST & 3RD TUE OF MONTH, 2ND & 4TH FRI OF MONTH"),
    "UE": ("User exception", "Users exempt from the rule: permit holders, authorized vehicles, a "
           "vehicle class, introduced by EXC/EXCEPT (the 'who' counterpart of DE)",
           "EXC \"Q\" PERMITS, EXCEPT AUTHORIZED MUNI VEHICLES"),
    "HI": ("Holiday inclusion", "The rule also applies on holidays (opposite of EXC HOLIDAYS, which is DE)",
           "INCLUDING HOLIDAY, INCL HOLIDAYS"),
    "BR": ("Base rate",   "Standard price; the only price on a sign is BR", "$2/HR"),
    "R":  ("Rate",        "Price for a special interval when a base rate also exists", "$1/HR 6PM-10PM"),
    "?":  ("Hold",        "Not sure, or combines several tokens. Always give a reason", "EXC PERMIT XX"),
}

# Why a span is held as "?". Short and fixed so holds group well; "other" + detail finds new ones.
REASONS = {
    "multi_token":    "span holds several recognizable tokens (e.g. two time ranges joined by '/')",
    "unknown_term":   "abbreviation or word the system doesn't know",
    "ambiguous":      "fits more than one token",
    "informational":  "text that doesn't change the rule",
    "non_regulatory": "not a parking regulation (directions, destinations)",
    "malformed":      "typo or garbled source text",
    "other":          "none of these; explain in detail",
}
CODES = list(TOKENS)          # built-in codes; tokens added during review are in tokens.json

# Value tokens: their slot accepts any value FORMAT learned for that type.
# Vocabulary tokens (RS, S, E, C, ?): their slot must match the approved text.
VALUE_TYPES = {"TI", "DW", "DI", "DE", "DO", "UE", "MT", "BR", "R"}

# Universal format library: the same in every city's data. Dataset-specific vocabulary
# (restrictions, symbols, conditions) is NOT here; it is learned from reviews.
_TIME = r'(?:\d{1,2}(?:[:;.]\d{2})?\s*(?:AM|PM|A|P)|NOON|MIDNIGHT)'
_RANGE = rf'{_TIME}\s*-\s*{_TIME}'
_DAY = (r'(?:MONDAY|TUESDAY|WEDNESDAY|THURSDAY|FRIDAYS?|SATURDAY|SUNDAY|'
        r'MON|TUES|TUE|WEDS|WED|THURS|THU|FRI|SAT|SUN|MO|TU|TH|FR|SU)')
_DAYS = rf'(?:{_DAY}|HOLIDAYS?)(?:\s*(?:&|AND|,)\s*(?:{_DAY}|HOLIDAYS?))*'
_PRICE = r'\$\s*\d+(?:\.\d{2})?(?:\s*(?:/|PER)\s*(?:HR|HOUR))?'
LIBRARY = {
    "TI": rf'(?:{_RANGE}|AT ALL TIMES|ANYTIME|24\s*HRS?)',           # one range per TI
    "DI": rf'{_DAY}\s*-\s*{_DAY}',
    "DE": rf'EXC(?:EPT)?\s+{_DAYS}',
    "DW": rf'(?:{_DAY}|DAILY|EVERYDAY|SCHOOL\s+DAYS?)',
    "MT": r'\d+\s*(?:HR|HRS|HOURS?|MIN|MINS|MINUTES?)',
    "BR": _PRICE,
    "R":  _PRICE,      # same shape as BR: context decides, not format
}
_LIB_RE = {k: re.compile(v, re.I) for k, v in LIBRARY.items()}
SEED_SHAPES = {k: {v} for k, v in LIBRARY.items()}

def infer_types(text):
    """Token types whose universal format matches this exact text (empty = vocabulary/unknown)."""
    return [t for t, rx in _LIB_RE.items() if rx.fullmatch(text.strip())]

FEEDBACK_PATH = Path("feedback.jsonl")
LABELED_PATH = Path("labeled.jsonl")

# --- registries that grow during review ----------------------------------------------------
# Tokens and city vocabulary are added from the review screen and saved as data, not code.

SEED_TOKENS = dict(TOKENS)
SEED_VALUE_TYPES = set(VALUE_TYPES)
_PERMIT_UE = re.compile(r'EXC(?:EPT)?\.?\s+"?[A-Z0-9]{1,4}"?\s+PERMITS?(?:\s+HOLDERS?)?$', re.I)


def _set_tokens(new):
    """Replace TOKENS in place, keeping '?' last."""
    hold = new.pop("?", TOKENS.get("?"))
    TOKENS.clear()
    TOKENS.update(new)
    TOKENS["?"] = hold


def load_token_registry(path):
    """Add tokens saved during review (tokens.json) to the built-in ones."""
    if not path or not Path(path).exists():
        return []
    data = json.loads(Path(path).read_text())
    merged = {k: v for k, v in TOKENS.items() if k != "?"}
    for code, d in data.items():
        merged[code] = (d["name"], d["definition"], d.get("examples", ""))
        (VALUE_TYPES.add if d.get("value") else VALUE_TYPES.discard)(code)
    _set_tokens(merged)
    return list(data)


def save_token_registry(path):
    added = {c: {"name": n, "definition": d, "examples": ex, "value": c in VALUE_TYPES}
             for c, (n, d, ex) in TOKENS.items() if c not in SEED_TOKENS}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(added, indent=2) + "\n")


def _norm(text):
    return re.sub(r"\s+", " ", text.strip().upper())


def vocab_key(typ, text):
    """The vocabulary term a token needs a meaning for, or None if code can read its value.
    Same rules as decompose.py: permit codes and measurements are parsed, not looked up."""
    if typ == "?":
        return None
    if typ == "UE":
        if _PERMIT_UE.match(_norm(text)):
            return None
        return re.sub(r"^EXC(?:EPT)?\.?\s+", "", _norm(text))
    if typ in VALUE_TYPES:
        return None
    if typ == "C" and re.search(r"OVER\s+\d", _norm(text)):
        return None
    return _norm(text)


def parse_meaning(s):
    """'activity=no parking; user_class=passenger' -> dict. Blank -> None."""
    s = (s or "").strip()
    if not s:
        return None
    out = {}
    for part in s.split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"'{part}' needs the form key=value")
        k, v = (x.strip() for x in part.split("=", 1))
        if not k or not v:
            raise ValueError(f"'{part}' needs both a key and a value")
        out[k] = v
    return out or None


def format_meaning(d):
    return "; ".join(f"{k}={v}" for k, v in d.items() if k != "note") if d else ""


def load_vocab(path):
    if path and Path(path).exists():
        return json.loads(Path(path).read_text())
    return {"_meta": {"version": "0", "note": "City terms. Added from the review screen; "
                                              "null = seen but not defined yet."}}


def save_vocab(vocab, path):
    meta = vocab.setdefault("_meta", {})
    meta["revision"] = int(meta.get("revision", 0)) + 1      # bumps on every saved change
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(vocab, indent=2, ensure_ascii=False) + "\n")


def vocab_version(vocab):
    return _short_hash({k: v for k, v in vocab.items() if k != "_meta"})


def suggest_code(name, taken):
    """'Permit exception' -> 'PE' (unique among existing codes)."""
    words = re.findall(r"[A-Za-z]+", name or "") or ["X"]
    base = "".join(w[0] for w in words[:2]).upper()
    if len(base) < 2:
        base = words[0][:2].upper()
    if base not in taken:
        return base
    for extra in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        if base[:2] + extra not in taken:
            return base[:2] + extra
    return base + "X"


# --- learned shapes ----------------------------------------------------------------

def _literal(text):
    """Escape text, but let whitespace vary."""
    return r'\s+'.join(re.escape(w) for w in text.split())

class _Shift:
    """View of a match with group numbers shifted by one (group 1 is the quoted-code group)."""
    def __init__(self, m):
        self.m = m
    def group(self, i):
        return self.m.group(i + 1)

def shape_of(text):
    r"""Generalize an approved span into a format:
    quoted codes ("Q") -> any short code ; digits -> \d+ ; ordinals (1ST, 4TH) -> any ordinal ; weekday names -> any weekday
    (from the universal day list) ; spacing around - / & , may vary ; other letters literal.
    '6AM-2PM' -> \d+AM\s*-\s*\d+PM ; '2ND & 4TH FRI OF MONTH' -> <ordinal> & <ordinal> <day> OF MONTH"""
    out = []
    for m in re.finditer(r'("[A-Z0-9]{1,4}")|(\d+)(?:ST|ND|RD|TH)(?![A-Z])|(\d+(?:[:;.]\d{2})?)|([A-Z]+)|(\s+)|(.)',
                         text.strip(), re.I):
        if m.group(1) is not None:
            out.append(r'"[A-Z0-9]{1,4}"')          # quoted code, e.g. a permit area
            continue
        m = _Shift(m)
        if m.group(1) is not None:
            out.append(r'\d+(?:ST|ND|RD|TH)')
        elif m.group(2) is not None:
            out.append(r'\d+(?:[:;.]\d{2})?')            # 7AM and 7:30AM are the same format
        elif m.group(3) is not None:
            w = m.group(3)
            out.append(f'(?:{_DAY})' if re.fullmatch(_DAY, w, re.I) else re.escape(w))
        elif m.group(4) is not None:
            out.append(r'\s*')
        else:
            c = m.group(5)
            out.append(rf'\s*{re.escape(c)}\s*' if c in "-/&," else re.escape(c))
    return re.sub(r'(?:\\s\*)+', r'\\s*', "".join(out))

class Shapes:
    """Value formats per token type, learned from human-approved spans."""
    def __init__(self):
        self.by_type = defaultdict(set, {k: set(v) for k, v in SEED_SHAPES.items()})
        self.words = defaultdict(set)      # digit-free values, for grouping (e.g. TUESDAY)
        self.version = 0

    def learn(self, tokens):
        for typ, text in tokens:
            if typ in VALUE_TYPES:
                if typ in infer_types(text):
                    continue                     # already covered by the library
                s = shape_of(text)
                if s not in self.by_type[typ]:
                    self.by_type[typ].add(s)
                    self.version += 1
                if not re.search(r'\d', text):
                    self.words[typ].add(text.strip().upper())

    def slot(self, typ):
        alts = sorted(self.by_type[typ], key=len, reverse=True)
        return "(?:" + "|".join(alts) + ")" if alts else r"(?!)"

# --- templates ---------------------------------------------------------------------

def template_parts(sign, tokens):
    """[('gap', text) | ('tok', type, text)] in sign order, from an approved labeling."""
    parts, pos = [], 0
    for typ, text in tokens:
        i = sign.find(text, pos)
        if sign[pos:i].strip():
            parts.append(("gap", sign[pos:i].strip()))
        parts.append(("tok", typ, text))
        pos = i + len(text)
    if sign[pos:].strip():
        parts.append(("gap", sign[pos:].strip()))
    return parts

def template_key(parts):
    """Identity + readable form: value tokens -> <TYPE>, vocabulary stays as text."""
    out = []
    for p in parts:
        if p[0] == "gap":
            out.append(p[1])
        elif p[1] in VALUE_TYPES:
            out.append(f"<{p[1]}>")
        else:
            out.append(shape_of(p[2]) if re.search(r'\d', p[2]) else p[2].upper())
    return " | ".join(out)

def template_regex(parts, shapes):
    rx = [r'\s*']
    for p in parts:
        if p[0] == "gap":
            rx.append(_literal(p[1]))
        elif p[1] in VALUE_TYPES:
            rx.append(f"({shapes.slot(p[1])})")
        else:
            rx.append(f"({shape_of(p[2])})")
        rx.append(r'\s*')
    return "".join(rx)

def pattern_key(sign, shapes):
    """Coarse grouping for batching: hide digits and any day/value words learned so far."""
    k = re.sub(r'\s+', " ", sign.upper()).strip()
    for typ in ("TI", "DE", "DI", "MT", "BR", "DW"):          # longest formats first
        k = re.sub(rf'(?<!\w){LIBRARY[typ]}(?!\w)', f"<{'$' if typ == 'BR' else typ}>", k, flags=re.I)
    for typ in sorted(shapes.words, key=lambda t: t):
        for w in sorted(shapes.words[typ], key=len, reverse=True):
            k = re.sub(rf'(?<!\w){re.escape(w)}(?!\w)', f"<{typ}>", k)
    return re.sub(r'\d+', "<N>", k)

class Templates:
    def __init__(self, shapes, trust_after=3):
        self.shapes, self.trust_after = shapes, trust_after
        self.t = {}            # key -> {"parts","types","approved","corrected","example"}
        self._cache = (None, {})

    def record(self, sign, final_tokens, corrected, reasons=None):
        self.shapes.learn([x for x in final_tokens if x[0] != "?"])
        parts = template_parts(sign, final_tokens)
        key = template_key(parts)
        t = self.t.setdefault(key, {"parts": parts, "types": [x[0] for x in final_tokens],
                                    "reasons": [dict(r) if r else None for r in (reasons or [None] * len(final_tokens))],
                                    "approved": 0, "corrected": 0, "example": sign})
        if corrected:
            t["corrected"] += 1
            t["approved"] = 0          # a correction resets confidence
        else:
            t["approved"] += 1
        self._cache = (None, {})

    def trusted(self):
        return {k: t for k, t in self.t.items() if t["approved"] >= self.trust_after}

    def _compiled(self):
        ver, comp = self._cache
        if ver != self.shapes.version or not comp:
            comp = {k: re.compile(template_regex(t["parts"], self.shapes), re.I)
                    for k, t in self.trusted().items()}
            self._cache = (self.shapes.version, comp)
        return comp

    def match(self, sign):
        comp = self._compiled()
        for k in sorted(comp, key=lambda k: -self.t[k]["approved"]):
            m = comp[k].fullmatch(sign)
            if m:
                return k, [[typ, m.group(i + 1)] for i, typ in enumerate(self.t[k]["types"])]
        return None, None

# --- confidence + strategy ----------------------------------------------------------
# Starting scores are priors, not measurements. The app measures each strategy's real
# accuracy from your reviews (see "Strategy accuracy") so you can tell if they hold up.

PRIOR = {
    "library":            0.95,  # LLM type agrees with a universal format
    "library (price)":    0.60,  # it's a price, but BR vs R depends on context
    "learned format":     0.85,  # matches a value format learned from your approvals
    "approved before":    0.90,  # same text approved with this type before (scaled by count)
    "llm only":           0.50,  # no evidence beyond the LLM
    "conflict":           0.20,  # library or past approvals disagree with the LLM
    "resolution":         0.90,  # a held span matching a hold group you turned into a token
}

def vocab_counts(feedback):
    """(TEXT, type) -> times a human approved that text with that type."""
    c = Counter()
    for f in feedback:
        for typ, text in f["final"]:
            c[(text.strip().upper(), typ)] += 1
    return c

def score_token(typ, text, shapes, vocab):
    """Return (strategy, confidence, note) for one LLM label."""
    lib = list(dict.fromkeys(infer_types(text)))
    if lib:
        if typ not in lib:
            return "conflict", PRIOR["conflict"], f"format says {' or '.join(lib)}"
        if set(lib) == {"BR", "R"}:
            return "library (price)", PRIOR["library (price)"], "BR vs R needs context"
        return "library", PRIOR["library"], ""
    mt = multi_token(text)
    if mt and typ != "?":
        return "conflict", PRIOR["conflict"], f"contains {mt[1]} {mt[0]} values (multi_token)"
    for other in VALUE_TYPES:                     # a format you've approved as another type
        if other != typ and other in shapes.by_type:
            for s in shapes.by_type[other] - SEED_SHAPES.get(other, set()):
                if re.fullmatch(s, text.strip(), re.I):
                    return "conflict", PRIOR["conflict"], f"this format was approved as {other}"
    if typ in VALUE_TYPES:
        for s in shapes.by_type[typ] - SEED_SHAPES.get(typ, set()):
            if re.fullmatch(s, text.strip(), re.I):
                return "learned format", PRIOR["learned format"], ""
    seen = {t: n for (x, t), n in vocab.items() if x == text.strip().upper()}
    if seen:
        total = sum(seen.values())
        if typ in seen:
            share = seen[typ] / total
            conf = round(PRIOR["approved before"] * share * total / (total + 1), 2)
            return "approved before", conf, f"approved as {typ} {seen[typ]}x"
        top = max(seen, key=seen.get)
        return "conflict", PRIOR["conflict"], f"previously approved as {top}"
    return "llm only", PRIOR["llm only"], ""

def template_confidence(t):
    return round(t["approved"] / (t["approved"] + 1), 2)

# --- prompt + LLM ------------------------------------------------------------------

PROMPT = """Label each curb sign with tokens.

TOKENS
{tokens}

RULES
- Split the sign into spans; every word belongs to exactly one span.
- Copy each span's text EXACTLY from the sign. Leave separators like "/" out of spans.
- If a span combines several tokens, or you're not sure, label it "?" and add
  "reason" (one of: {reasons}) and "detail" (a few words). Don't guess.
  e.g. {{"type": "?", "text": "7AM-9AM/2PM-6PM", "reason": "multi_token", "detail": "two time ranges"}}
- Return JSON only: {{"signs": [{{"id": 0, "tokens": [{{"type": "RS", "text": "NO PARKING"}}]}}]}}
{examples}
SIGNS
{signs}"""

def build_prompt(batch, corrections):
    tokens = "\n".join(f"{c} = {n}: {d}. e.g. {ex}" for c, (n, d, ex) in TOKENS.items())
    examples = ""
    if corrections:
        examples = "\nCORRECTED EXAMPLES (a reviewer fixed these; follow them)\n" + "\n".join(
            json.dumps({"sign": c["sign"], "tokens": [{"type": t, "text": x} for t, x in c["final"]]})
            for c in corrections[-10:]) + "\n"
    signs = "\n".join(json.dumps({"id": i, "sign": s}) for i, s in enumerate(batch))
    return PROMPT.format(tokens=tokens, examples=examples, signs=signs, reasons=", ".join(REASONS))

# --- versions ------------------------------------------------------------------------
SCHEMA_VERSION = 3   # v3 adds proposed, reasons, route, audit, source, mode
APP_VERSION = "label_app 0.16"

def _short_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:10]

def prompt_version():
    """Changes automatically whenever the prompt text or token definitions change."""
    return _short_hash([PROMPT, TOKENS, REASONS])

def rules_version(templates, shapes):
    """Fingerprint of the rules in force: trusted patterns, learned formats, the library."""
    return _short_hash([sorted(templates.trusted()), sorted((k, sorted(v)) for k, v in shapes.by_type.items()),
                        LIBRARY])

# --- LLM caller ----------------------------------------------------------------------

def _langfuse():
    """LangFuse client if installed and configured (LANGFUSE_* env vars), else None."""
    try:
        from langfuse import get_client
        client = get_client()
        return client if client.auth_check() else None
    except Exception:
        return None

PROJECT = "parking-pipeline"
TASK_FAMILY = "typed_spans"


def make_caller(model_id, max_tokens=16000, task="token_labeling", own_trace=True,
                environment=None, base_url=None):
    """Returns call(prompt) -> (text, meta). meta has call_id, trace_id, model_id,
    finish_reason, input_tokens, output_tokens.

    Every LangFuse trace is tagged with project / task / task_family, so one LangFuse project
    can hold all your apps and dashboards can filter by app. own_trace=False nests the
    generation under the trace already open (an eval experiment) instead of starting one."""
    from huggingface_hub import InferenceClient
    if base_url:     # an OpenAI-compatible server, e.g. Ollama; the dummy key keeps HF_TOKEN off it
        client, send = InferenceClient(base_url=base_url, api_key="local"), {"model": model_id}
    else:
        client, send = InferenceClient(model=model_id), {}
    lf = _langfuse()
    tags = [f"project:{PROJECT}", f"task:{task}", f"family:{TASK_FAMILY}"]
    trace_md = {"project": PROJECT, "task": task, "task_family": TASK_FAMILY,
                "app_version": APP_VERSION}

    def _complete(prompt):
        r = client.chat_completion(messages=[{"role": "user", "content": prompt}],
                                   temperature=0, max_tokens=max_tokens, **send)
        ch = r.choices[0]
        if not ch.message.content:
            raise RuntimeError(f"LLM returned no text (finish_reason={ch.finish_reason!r})")
        u = getattr(r, "usage", None)
        usage = {"input": getattr(u, "prompt_tokens", None) or 0,
                 "output": getattr(u, "completion_tokens", None) or 0}
        return ch.message.content, ch.finish_reason, usage

    def call(prompt):
        meta = {"call_id": uuid.uuid4().hex, "trace_id": None, "model_id": model_id}
        if lf is None:
            text, meta["finish_reason"], usage = _complete(prompt)
            meta.update(input_tokens=usage["input"], output_tokens=usage["output"])
            return text, meta
        from langfuse import propagate_attributes
        kw = dict(as_type="generation", name="label-batch", model=model_id, input=prompt,
                  model_parameters={"temperature": 0, "max_tokens": max_tokens})
        if own_trace:   # a fresh trace per call, so calls don't nest under an open trace
            kw["trace_context"] = {"trace_id": lf.create_trace_id(seed=meta["call_id"])}
        with lf.start_as_current_observation(**kw) as gen:
            with propagate_attributes(tags=tags, metadata=trace_md,
                                      **({"environment": environment} if environment else {})):
                meta["trace_id"] = lf.get_current_trace_id()
                try:
                    text, meta["finish_reason"], usage = _complete(prompt)
                except Exception as e:     # shows as an error in LangFuse, filterable by level
                    gen.update(level="ERROR", status_message=str(e)[:500])
                    raise
                # HF calls aren't auto-instrumented: without usage_details LangFuse shows
                # no tokens or cost for them.
                gen.update(output=text, usage_details=usage,
                           metadata={"prompt_version": prompt_version(),
                                     "finish_reason": meta["finish_reason"]})
        meta.update(input_tokens=usage["input"], output_tokens=usage["output"])
        if own_trace:
            lf.flush()
        return text, meta
    return call

def call_llm(caller, prompt):
    """Accept callers that return text, or (text, meta)."""
    out = caller(prompt)
    if isinstance(out, tuple):
        return out
    return out, {"call_id": uuid.uuid4().hex, "trace_id": None, "model_id": None}

def parse(raw):
    m = re.search(r'\{.*\}', raw or "", re.DOTALL)
    if not m:
        raise ValueError(f"No JSON in LLM output: {(raw or '')[:200]!r}")
    return json.loads(m.group())

SEPARATORS = "/,;&|"

def clean_span(text):
    """Trim separators off a span's edges, and unwrap '(5 MIN)' -> '5 MIN' when the inside is a
    universal format. Symbols like '(H/C SYM)' or '(LA)' keep their parentheses."""
    t = text.strip().strip(SEPARATORS).strip()
    if t.startswith("(") and t.endswith(")") and infer_types(t[1:-1].strip()):
        t = t[1:-1].strip()
    return t

def locate(sign, tokens):
    pos, taken, kept, why = 0, [False] * len(sign), [], []
    for t in tokens:
        raw = t.get("text") or ""
        i = sign.find(raw, pos) if raw else -1
        if i < 0:
            continue
        text = clean_span(raw)
        if not text:                 # the span was only a separator, e.g. "/": leave it unlabeled
            continue                 # (don't advance: a later span may start with the same "/")
        i = i + raw.find(text)
        taken[i:i + len(text)] = [True] * len(text)
        pos = i + len(text)
        typ = t.get("type") if t.get("type") in TOKENS else "?"
        kept.append([typ, text])
        if typ == "?":
            r = t.get("reason") if t.get("reason") in REASONS else "other"
            why.append({"reason": r, "detail": (t.get("detail") or "").strip()})
        else:
            why.append(None)
    uncovered = [w for w in "".join(" " if taken[k] else c for k, c in enumerate(sign)).split()
                 if re.search(r'\w', w)]
    return kept, uncovered, why

_LIB_WORD = {k: re.compile(rf'(?<!\w)(?:{v})(?!\w)', re.I) for k, v in LIBRARY.items()}

def split_joined(sign, kept, why, evidence, split_types=("TI",)):
    """A span holding several values of a split type joined by '/' becomes one token per value:
    '7:30AM-9:30AM/2PM-6PM' -> TI '7:30AM-9:30AM', TI '2PM-6PM' ('/' left unlabeled).
    Consecutive TIs then share the day token that follows; composition applies that rule."""
    llm_types = [t for t, _ in kept]       # what the LLM said for each span, kept aligned after splitting
    out_k, out_w, out_e, out_t = [], [], [], []
    for (typ, text), w, ev, lt in zip(kept, why, evidence, llm_types):
        mt = multi_token(text)
        if mt and mt[0] in split_types:
            parts = [m.group() for m in _LIB_WORD[mt[0]].finditer(text)]
            rest = _LIB_WORD[mt[0]].sub("", text)
            if len(parts) > 1 and re.fullmatch(r"[\s/]*", rest):
                for p in parts:
                    out_k.append([mt[0], p])
                    out_w.append(None)
                    out_e.append(["library", PRIOR["library"], "split from joined ranges"])
                    out_t.append(lt)
                continue
        out_k.append([typ, text]); out_w.append(w); out_e.append(ev); out_t.append(lt)
    return out_k, out_w, out_e, out_t


def multi_token(text):
    """(type, count) if the span is NOT one library value but holds several of one type.
    'MON-FRI' is one DI (not two DWs); '7AM-9AM/2PM-6PM' is two TIs."""
    if infer_types(text):
        return None
    for typ in ("TI", "DI", "DE", "MT", "BR", "DW"):
        n = len(_LIB_WORD[typ].findall(text))
        if n > 1:
            return typ, n
    return None

def load_jsonl(path):
    if not Path(path).exists():
        return []
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]

def merge_labeled(path, rows, flagged=()):
    """Exported rows plus earlier labels for signs this session didn't cover, so a different
    input file never drops them. Flagged signs are removed."""
    new = {r["sign"] for r in rows} | set(flagged)
    return [r for r in load_jsonl(path) if r["sign"] not in new] + rows

# --- app ---------------------------------------------------------------------------

MODES = {"shadow": "Review everything (shadow)",
         "auto":   "Auto-approve (audit a sample)"}

def build_app(texts, model_id=None, caller=None, trust_after=3, reviewer="unknown",
              threshold=0.80, min_tokens=30, min_accuracy=0.98, audit_rate=0.10,
              vocab_path="vocab.json", tokens_path="tokens.json",
              resolutions_path="resolutions.jsonl", suggest_after=3,
              suite=None, suite_source="review", langfuse_client=None):
    """threshold: every token must score at least this to auto-approve.
    min_tokens / min_accuracy: a strategy unlocks auto-approval only after this many
    human-reviewed labels at this accuracy. audit_rate: share of eligible policies
    still sent to review in auto mode.
    suite: an evalkit Suite. Adds a "Save + add to eval suite" button (stage 1) and a publish
    panel (stage 2). suite_source records where items came from, e.g. "random_sample" when
    reviewing a random sample, "review" otherwise."""
    texts = list(dict.fromkeys(texts))
    caller = caller or make_caller(model_id)
    session_id = uuid.uuid4().hex[:12]
    S = {"batch": [], "pos": 0, "feedback": load_jsonl(FEEDBACK_PATH),
         "auto": {}, "shapes": Shapes(), "mode": "shadow"}
    S["templates"] = Templates(S["shapes"], trust_after)
    added_tokens = load_token_registry(tokens_path)
    S["vocab"] = load_vocab(vocab_path)
    S["resolutions"] = load_jsonl(resolutions_path)      # hold groups you turned into tokens

    def is_human(f):
        return f.get("source", "human") == "human"

    def trusted_feedback():
        """Reviews that may teach: human-reviewed and not flagged."""
        return [f for f in S["feedback"] if is_human(f) and not f.get("flagged")]

    # --- recurring holds -> recommended tokens ------------------------------------------
    def resolution_for(text):
        for r in S["resolutions"]:
            if re.fullmatch(r["shape"], text.strip(), re.I):
                return r["token"]
        return None

    def hold_groups(min_size=1):
        """Held spans grouped by FORMAT (shape), not by the reason picked, so the same kind of
        span lands in one group even when it was held for different reasons."""
        groups = {}
        for f in trusted_feedback():
            reasons = f.get("reasons") or [None] * len(f["final"])
            for (t, x), r in zip(f["final"], reasons):
                if t != "?":
                    continue
                key = shape_of(x)
                g = groups.setdefault(key, {"shape": key, "texts": Counter(), "details": Counter(),
                                            "reasons": Counter(), "signs": set()})
                g["texts"][x] += 1
                g["signs"].add(f["sign"])
                if r:
                    g["reasons"][r["reason"]] += 1
                    if r.get("detail"):
                        g["details"][r["detail"].strip().lower()] += 1
        out = [g for g in groups.values() if len(g["signs"]) >= min_size]
        return sorted(out, key=lambda g: -len(g["signs"]))

    def group_suggestion(g):
        name = (g["details"].most_common(1)[0][0] if g["details"] else
                (g["reasons"].most_common(1)[0][0] if g["reasons"] else "new token")).strip().capitalize()
        examples = [t for t, _ in g["texts"].most_common(4)]
        varies = len(g["texts"]) > 1 and any(re.search(r'\d|"', t) or re.fullmatch(_DAY, w, re.I)
                                             for t in examples for w in t.split())
        return {"code": suggest_code(name, set(TOKENS)), "name": name,
                "definition": f"{name}. Spans like: " + "; ".join(examples[:3]),
                "examples": ", ".join(examples), "value": bool(varies)}

    def rebuild_learning():
        S["shapes"] = Shapes()
        S["templates"] = Templates(S["shapes"], trust_after)
        for f in trusted_feedback():
            S["templates"].record(f["sign"], f["final"], f["corrected"], f.get("reasons"))

    for f in trusted_feedback():                      # rebuild confidence from past reviews
        S["templates"].record(f["sign"], f["final"], f["corrected"], f.get("reasons"))

    def done_signs():
        return {f["sign"] for f in S["feedback"]}

    def auto_label():
        """Label every not-yet-labeled policy that matches a trusted template."""
        done = done_signs()
        S["auto"] = {}
        for sign in texts:
            if sign in done:
                continue
            key, toks = S["templates"].match(sign)
            if key:
                t = S["templates"].t[key]
                S["auto"][sign] = {"sign": sign, "final": toks, "template": key,
                                   "reasons": t["reasons"],
                                   "evidence": [["template", template_confidence(t), key] for _ in toks]}
        return len(S["auto"])

    def remaining():
        done = done_signs() | set(S["auto"])
        return [t for t in texts if t not in done]

    def current():
        return S["batch"][S["pos"]] if S["batch"] else None

    # --- auto-approval gate ---------------------------------------------------------
    def strategy_stats():
        n, wrong, stated = Counter(), Counter(), defaultdict(list)
        held_by_llm = 0
        for f in trusted_feedback():
            for (lt, _), (ft, _), ev in zip(f["llm"], f["final"], f.get("llm_evidence", [])):
                if lt == "?":                 # the LLM abstained; that's not a wrong label
                    held_by_llm += 1
                    continue
                n[ev[0]] += 1
                wrong[ev[0]] += lt != ft
                stated[ev[0]].append(ev[1])
        out = {"_held_by_llm": held_by_llm}
        for s in n:
            acc = 1 - wrong[s] / n[s]
            stated_s = stated[s]
            unlocked = s != "conflict" and n[s] >= min_tokens and acc >= min_accuracy
            out[s] = {"n": n[s], "wrong": wrong[s], "acc": acc,
                      "stated": sum(stated_s) / len(stated_s), "unlocked": unlocked}
        return out

    # "approved before" and "learned format" are LLM labels WITH extra corroboration, so until
    # they have their own track record they're at least as trustworthy as "llm only".
    FALLBACK = {"approved before": "llm only", "learned format": "llm only"}

    def effective(stats_, strat):
        s = stats_.get(strat)
        if s and s["n"] >= min_tokens:
            return strat, s
        fb = FALLBACK.get(strat)
        if fb and stats_.get(fb, {}).get("n", 0) >= min_tokens:
            return fb, stats_[fb]
        return strat, s

    def calibrate(ev, stats_):
        """Once a strategy has enough reviewed labels, its confidence is its measured accuracy
        (smoothed), not the starting estimate."""
        if ev[0] == "conflict":
            return ev
        src_name, s = effective(stats_, ev[0])
        if s and s["n"] >= min_tokens:
            ev[1] = max(ev[1], round((s["n"] - s["wrong"] + 1) / (s["n"] + 2), 2))
            via = "" if src_name == ev[0] else f" via {src_name}"
            ev[2] = (ev[2] + "; " if ev[2] else "") + f"measured over {s['n']}{via}"
        return ev

    def eligibility(item, stats_):
        why = []
        if item["uncovered"]:
            why.append("LLM skipped or changed text")
        for (typ, text), ev in zip(item["tokens"], item["evidence"]):
            strat, conf = ev[0], ev[1]
            if typ == "?":
                why.append(f"`{text}` is held (?)")
            elif strat == "conflict":
                why.append(f"`{text}`: conflict")
            elif not (effective(stats_, strat)[1] or {}).get("unlocked"):
                why.append(f"`{text}`: '{strat}' not unlocked yet")
            elif conf < threshold:
                why.append(f"`{text}`: {conf:.0%} < {threshold:.0%}")
        return not why, why

    # --- display ---------------------------------------------------------------------
    def highlighted(item):
        if not item:
            return []
        sign, out, pos = item["sign"], [], 0
        for typ, text in item["tokens"]:
            i = sign.find(text, pos)
            if i > pos:
                out.append((sign[pos:i], None))
            out.append((text, typ))
            pos = i + len(text)
        if pos < len(sign):
            out.append((sign[pos:], None))
        return out

    def held(rec_tokens):
        return any(t == "?" for t, _ in rec_tokens)

    def stats():
        """Counts cover only the signs in this run: feedback.jsonl also holds reviews of others."""
        here, total = set(texts), len(texts)
        fb = [f for f in S["feedback"] if f["sign"] in here]
        human = [f for f in fb if is_human(f)]
        auto = [a for a in S["auto"].values() if a["sign"] in here]
        unchecked = len(fb) - len(human) + len(auto)
        holds = sum(held(f["final"]) for f in fb) + sum(held(a["final"]) for a in auto)
        flagged = sum(bool(f.get("flagged")) for f in fb)
        fixed = sum(f["corrected"] for f in human)
        reviewed = sum(1 for b in S["batch"] if b["status"])
        line = (f"**Reviewed by you: {len(human)} of {total} signs** · "
                f"Auto-labeled, not checked: {unchecked} ({len(auto)} by pattern, "
                f"{len(fb) - len(human)} by confidence) · Not labeled yet: {len(remaining())}")
        if holds:
            line += f" · ⏸ {holds} with holds"
        if flagged:
            line += f" · 🚩 {flagged} flagged"
        line += f"\n\n**Mode:** {MODES[S['mode']]} · **This batch:** {reviewed}/{len(S['batch'])} reviewed"
        if human:
            line += f" · **Labels kept as proposed:** {1 - fixed / len(human):.0%} of {len(human)}"
        return line

    def templates_table():
        hits = Counter(a["template"] for a in S["auto"].values())
        trust = S["templates"].trust_after
        return [[k, t["approved"], t["corrected"],
                 "✅ trusted" if t["approved"] >= trust else "learning", hits.get(k, 0)]
                for k, t in sorted(S["templates"].t.items(), key=lambda kv: -kv[1]["approved"])]

    def strategy_table():
        rows = []
        st = strategy_stats()
        st.pop("_held_by_llm", None)
        for s, v in sorted(st.items(), key=lambda kv: -kv[1]["n"]):
            if v["unlocked"]:
                gate = "✅ unlocked"
            elif s in FALLBACK and (effective(st, s)[1] or {}).get("unlocked"):
                gate = f"✅ via {FALLBACK[s]} (own: {v['n']}/{min_tokens})"
            elif s == "conflict":
                gate = "never"
            elif v["n"] < min_tokens:
                gate = f"🔒 needs {min_tokens - v['n']} more"
            else:
                gate = f"🔒 accuracy < {min_accuracy:.0%}"
            rows.append([s, v["n"], v["wrong"], f"{v['acc']:.0%}", f"{v['stated']:.0%}", gate])
        return rows

    def experiment_md():
        human = [f for f in S["feedback"] if is_human(f) and not f.get("flagged")]
        shadow = [f for f in human if f.get("route") == "auto-eligible" and not f.get("audit")]
        audits = [f for f in human if f.get("audit")]
        auto_llm = [f for f in S["feedback"] if not is_human(f)]
        def rate(rs):
            bad = sum(r["corrected"] for r in rs)
            return f"{len(rs)} reviewed, **{bad} corrected**" + (f" ({bad / len(rs):.0%})" if rs else "")
        held = strategy_stats().get("_held_by_llm", 0)
        return ("**Would-auto-approve, then reviewed by you (shadow):** " + rate(shadow) +
                f"\n\n**Spans the LLM held as ? (not counted as errors):** {held}" +
                "\n\n**Audits of auto-approvals:** " + rate(audits) +
                f"\n\n**Auto-approved without review:** {len(auto_llm)}"
                f"\n\nGate: every token ≥ {threshold:.0%}, strategy unlocked after {min_tokens} "
                f"labels at ≥ {min_accuracy:.0%}, no holds, no conflicts. "
                "Switch to auto only when shadow corrections are 0 (or close) over a few dozen policies.")

    def view():
        item = current()
        if item and item.get("shown_at") is None:
            item["shown_at"] = time.time()
        if not item:
            return ([], "**Next step:** label a batch of signs to review.", stats(), S["pos"],
                    templates_table(), strategy_table(), experiment_md())
        head = f"### Policy {S['pos'] + 1} of {len(S['batch'])} in this batch"
        confs = [e[1] for e in item.get("evidence", []) if e[1] is not None]
        if confs:
            head += f"  ·  confidence {min(confs):.0%}"
        if item["status"]:
            head += f"  ·  ✅ {item['status']}"
        if item.get("audit"):
            head += "\n\n🔍 **Audit**: this would have been auto-approved. Check it carefully."
        elif item.get("route") == "auto-eligible":
            head += "\n\n🤖 **Would auto-approve** (shadow mode). Correct anything that's wrong."
        elif item.get("why"):
            head += "\n\n👀 Needs review: " + "; ".join(item["why"][:4])
        if item.get("group_size", 1) > 1:
            head += f"\n\nPattern covers ~{item['group_size']} unlabeled policies"
        if item["uncovered"]:
            head += f"\n\n⚠️ LLM skipped or changed: `{' '.join(item['uncovered'])}`"
        for h in item.get("hints", []):
            head += f"\n\n🔎 {h}"
        sizes = {g["shape"]: len(g["signs"]) for g in hold_groups()}
        for typ, text in item["tokens"]:
            n = sizes.get(shape_of(text), 0)
            if typ == "?" and n + 1 >= suggest_after:
                head += (f"\n\n🧩 `{text}` is a recurring hold ({n} saved policies with the same format). "
                         "Open **Recurring holds → suggested tokens** to define it once.")
        return (highlighted(item), head, stats(), S["pos"], templates_table(),
                strategy_table(), experiment_md())

    # --- records ---------------------------------------------------------------------
    def make_record(item, source, flagged=False, flag_note=None):
        now = time.time()
        return {"schema_version": SCHEMA_VERSION, "app_version": APP_VERSION,
                "sign": item["sign"], "llm": item["llm"], "proposed": item["proposed"],
                "final": [list(t) for t in item["tokens"]],
                "reasons": [dict(r) if r else None for r in item["reasons"]],
                "llm_evidence": item.get("evidence", []),
                "corrected": item["tokens"] != item["proposed"] or item["reasons"] != item["proposed_reasons"],
                "uncovered": item["uncovered"],
                "route": item.get("route"), "audit": bool(item.get("audit")),
                "source": source, "mode": S["mode"],
                **item.get("provenance", {}),
                "reviewer": reviewer if source == "human" else "auto", "session_id": session_id,
                "review_seconds": (round(now - item["shown_at"], 1)
                                   if source == "human" and item.get("shown_at") else None),
                "flagged": flagged, "flag_note": flag_note,
                "vocab_version": vocab_version(S["vocab"]), "ts": now}

    def write_feedback():
        FEEDBACK_PATH.write_text("".join(json.dumps(f) + "\n" for f in S["feedback"]))

    # --- batch -----------------------------------------------------------------------
    def label_batch(n):
        auto_label()
        groups = defaultdict(list)
        for t in remaining():
            groups[pattern_key(t, S["shapes"])].append(t)
        if not groups:
            raise gr.Error("Every policy is labeled. Use Export.")
        picks = sorted(groups.values(), key=len, reverse=True)[:int(n)]
        batch = [(random.choice(g), len(g)) for g in picks]
        # holds never become examples: they'd teach "?" as an answer
        corrections = [f for f in trusted_feedback() if f["corrected"] and not held(f["final"])]
        vocab = vocab_counts(trusted_feedback())
        gate = strategy_stats()
        batch_id = uuid.uuid4().hex[:12]
        p_ver, r_ver = prompt_version(), rules_version(S["templates"], S["shapes"])
        items = []
        for b in range(0, len(batch), 10):
            chunk = batch[b:b + 10]
            meta = {"call_id": None, "trace_id": None, "model_id": model_id}
            try:
                raw, meta = call_llm(caller, build_prompt([s for s, _ in chunk], corrections))
                out = {s.get("id"): s.get("tokens", []) for s in parse(raw).get("signs", [])}
            except Exception as e:
                gr.Warning(f"Batch of {len(chunk)} failed: {e}")
                out = {}
            for i, (sign, size) in enumerate(chunk):
                kept, uncovered, why = locate(sign, out.get(i, []))
                evidence = [calibrate(list(score_token(typ, text, S["shapes"], vocab)), gate)
                            for typ, text in kept]
                llm_raw = [list(t) for t in kept]           # the LLM's output exactly as returned
                kept, why, evidence, llm_types = split_joined(sign, [list(t) for t in kept], why, evidence)
                llm_aligned = [[lt, x] for lt, (_, x) in zip(llm_types, kept)]
                proposed = [list(t) for t in kept]
                for k, (typ, text) in enumerate(proposed):       # code-assigned holds
                    mt = multi_token(text)
                    if mt and typ != "?":
                        proposed[k][0] = "?"
                        why[k] = {"reason": "multi_token", "detail": f"{mt[1]} {mt[0]} values in one span"}
                    tok = resolution_for(text) if proposed[k][0] == "?" else None
                    if tok and tok in TOKENS:                    # a hold group you already resolved
                        proposed[k][0] = tok
                        why[k] = None
                        evidence[k] = ["resolution", PRIOR["resolution"],
                                       f"held spans like this were made {tok}"]
                hints = [f"`{text}`: LLM said {typ}, but {ev[2]}"
                         for (typ, text), ev in zip(kept, evidence) if ev[0] == "conflict"]
                item = {"sign": sign, "llm": llm_aligned, "llm_raw": llm_raw,
                        "proposed": [list(t) for t in proposed], "tokens": [list(t) for t in proposed],
                        "proposed_reasons": [dict(w) if w else None for w in why],
                        "reasons": [dict(w) if w else None for w in why],
                        "uncovered": uncovered, "status": "", "group_size": size, "hints": hints,
                        "evidence": evidence, "shown_at": None,
                        "meanings": [None] * len(proposed), "provenance": {
                            "batch_id": batch_id, "call_id": meta.get("call_id"),
                            "trace_id": meta.get("trace_id"),
                            "model_id": meta.get("model_id") or model_id,
                            "prompt_version": p_ver, "rules_version": r_ver,
                            "n_examples_in_prompt": min(len(corrections), 10)}}
                ok, reasons_not = eligibility(item, gate)
                item["route"], item["why"] = ("auto-eligible" if ok else "review"), reasons_not
                items.append(item)

        if S["mode"] == "auto":
            to_review, n_auto = [], 0
            for it in items:
                if it["route"] == "auto-eligible" and random.random() >= audit_rate:
                    S["feedback"].append(make_record(it, source="auto-llm"))
                    n_auto += 1
                else:
                    it["audit"] = it["route"] == "auto-eligible"
                    to_review.append(it)
            if n_auto:
                write_feedback()
                gr.Info(f"{n_auto} policies auto-approved; {len(to_review)} need review.")
            items = to_review
            if not items:
                S["batch"], S["pos"] = [], 0
                return view()
        S["batch"], S["pos"] = items, 0
        return view()

    def move(step):
        if S["batch"]:
            S["pos"] = max(0, min(len(S["batch"]) - 1, S["pos"] + step))
        return view()

    def library_conflicts(tokens):
        out = []
        for typ, text in tokens:
            lib = list(dict.fromkeys(infer_types(text)))
            if typ != "?" and lib and typ not in lib:
                out.append(f"`{text}` matches {' or '.join(lib)}, saved as {typ}")
            elif typ != "?" and multi_token(text):
                mt = multi_token(text)
                out.append(f"`{text}` holds {mt[1]} {mt[0]} values in one token")
        return out

    def refuse(message):
        """Say why nothing was saved. gr.Error would paint an "Error" badge over every panel."""
        gr.Warning(message)
        return view()

    def save(flag_note=None, add_to_suite=False):
        item = current()
        if not item:
            raise gr.Error("Nothing to save.")
        flagged = flag_note is not None
        if add_to_suite:
            if suite is None:
                raise gr.Error("No eval suite configured (build_app(..., suite=Suite(...))).")
            if any(t == "?" for t, _ in item["tokens"]):
                return refuse("Not saved: a gold answer can't contain ?. Pick a type for each ? span, or use Save to keep the hold.")
        if flagged and not flag_note.strip():
            return refuse("Add a note saying what needs review.")
        for (typ, text), r in zip(item["tokens"], item["reasons"]):
            if typ == "?" and (not r or (r["reason"] == "other" and not r["detail"])):
                return refuse(f"`{text}` is ?: pick a reason (or 'other' with a detail).")
        vocab_changes = []
        if not flagged:                       # a flagged policy doesn't teach vocabulary either
            pending = []
            for k, (typ, text) in enumerate(item["tokens"]):
                key = vocab_key(typ, text)
                if key is None:
                    continue
                try:
                    meaning = parse_meaning(item.get("meanings", [None] * 99)[k])
                except ValueError as e:
                    return refuse(f"Meaning for `{text}`: {e}")
                pending.append((typ, key, meaning))
            for typ, key, meaning in pending:
                table = S["vocab"].setdefault(typ, {})
                if meaning is not None and table.get(key) != meaning:
                    table[key] = meaning
                    vocab_changes.append({"type": typ, "term": key, "meaning": meaning})
                elif key not in table:
                    table[key] = None            # seen, not defined yet: decompose.py holds it
                    vocab_changes.append({"type": typ, "term": key, "meaning": None})
            if vocab_changes:
                save_vocab(S["vocab"], vocab_path)
        rec = make_record(item, "human", flagged, (flag_note or "").strip() or None)
        rec["vocab_changes"] = vocab_changes
        S["feedback"] = [f for f in S["feedback"] if f["sign"] != item["sign"]] + [rec]
        if not item["status"] and not flagged:
            S["templates"].record(item["sign"], item["tokens"], rec["corrected"], item["reasons"])
        write_feedback()
        if add_to_suite:
            _, how = suite.add(item["sign"], [[t, x] for t, x in item["tokens"]], source=suite_source,
                               added_by=reviewer, trace_id=rec.get("trace_id"),
                               metadata={"prompt_version": rec.get("prompt_version"),
                                         "corrected": rec.get("corrected")})
            gr.Info({"added": "Added to the eval suite draft.", "updated": "Updated in the eval suite draft.",
                     "unchanged": "Already in the eval suite draft, unchanged."}[how])
        item["status"] = "🚩 flagged" if flagged else ("corrected" if rec["corrected"] else "approved")
        if not flagged:
            for c in library_conflicts(item["tokens"]):
                gr.Warning(f"Saved, but {c}. Re-open with ◀ Prev if that was a slip, or Flag it.")
        defined = [c["term"] for c in vocab_changes if c["meaning"]]
        if defined:
            gr.Info(f"Vocabulary updated: {', '.join(defined)}")
        newly = auto_label()
        if newly:
            gr.Info(f"{newly} policies now auto-labeled by trusted patterns.")
        return move(1)

    def flagged_table():
        return [[f["sign"], f.get("flag_note") or "", " ".join(t for t, _ in f["final"])]
                for f in S["feedback"] if f.get("flagged")]

    def requeue_flagged():
        n = sum(bool(f.get("flagged")) for f in S["feedback"])
        S["feedback"] = [f for f in S["feedback"] if not f.get("flagged")]
        write_feedback()
        gr.Info(f"{n} flagged policies returned to the queue. The next batch can relabel them.")
        return flagged_table(), stats()

    def set_mode(label):
        S["mode"] = next(k for k, v in MODES.items() if v == label)
        return stats()

    def tokens_table():
        return [[c, n, d, ex, "value" if c in VALUE_TYPES else "vocabulary",
                 "built-in" if c in SEED_TOKENS else "added in review"]
                for c, (n, d, ex) in TOKENS.items()]

    def vocab_table():
        rows = []
        for typ, table in S["vocab"].items():
            if typ == "_meta":
                continue
            for term, meaning in table.items():
                rows.append([typ, term, format_meaning(meaning) if meaning else "— not defined yet —"])
        return sorted(rows, key=lambda r: (not r[2].startswith("—"), r[0], r[1]))

    def suggestion_choices():
        return [(f"{len(g['signs'])}× · {g['texts'].most_common(1)[0][0]}"
                 + (f" · {g['details'].most_common(1)[0][0]}" if g["details"] else ""), g["shape"])
                for g in hold_groups(suggest_after)]

    def suggestions_md():
        gs = hold_groups(suggest_after)
        if not gs:
            return (f"No recurring holds yet. A held format becomes a suggestion once it appears in "
                    f"{suggest_after}+ saved policies.")
        return f"**{len(gs)} recurring hold format(s)** blocking {sum(len(g['signs']) for g in gs)} policies."

    def pick_suggestion(shape):
        g = next((g for g in hold_groups() if g["shape"] == shape), None)
        if not g:
            return "", "", "", "", False, ""
        s = group_suggestion(g)
        texts = "\n".join(f"- `{t}` ×{c}" for t, c in g["texts"].most_common(8))
        why = ", ".join(f"{r} ×{c}" for r, c in g["reasons"].most_common()) or "none given"
        info = (f"**{len(g['signs'])} policies** · held as: {why}\n\n{texts}\n\n"
                f"Format: `{g['shape'][:120]}`")
        return s["code"], s["name"], s["definition"], s["examples"], s["value"], info

    def apply_group(shape, code, name, definition, examples, is_value, existing, rev):
        """Create a token (or map to an existing one) for a recurring hold, relabel every saved
        span with that format, and remember the decision for future batches."""
        if not shape:
            raise gr.Error("Pick a recurring hold first.")
        if existing:
            code = existing
        else:
            code = (code or "").strip().upper()
            if not re.fullmatch(r"[A-Z]{1,3}", code):
                raise gr.Error("Code must be 1-3 letters.")
            if code in TOKENS:
                raise gr.Error(f"{code} already exists. Use 'Map to existing token' instead.")
            if not (name or "").strip() or not (definition or "").strip():
                raise gr.Error("Name and definition are required: the LLM reads them in every prompt.")
            merged = {k: v for k, v in TOKENS.items() if k != "?"}
            merged[code] = (name.strip(), definition.strip(), (examples or "").strip())
            _set_tokens(merged)
            (VALUE_TYPES.add if is_value else VALUE_TYPES.discard)(code)
            save_token_registry(tokens_path)
        n_spans, n_policies = 0, 0
        for f in S["feedback"]:
            if not is_human(f):
                continue
            hit = False
            reasons = f.get("reasons") or [None] * len(f["final"])
            for k, (t, x) in enumerate(f["final"]):
                if t == "?" and re.fullmatch(shape, x.strip(), re.I):
                    f["final"][k] = [code, x]
                    reasons[k] = None
                    n_spans += 1
                    hit = True
            if hit:
                f["reasons"] = reasons
                f["resolved_by"] = {"token": code, "shape": shape}
                n_policies += 1
        for it in S["batch"]:                       # the policies on screen too
            for k, (t, x) in enumerate(it["tokens"]):
                if t == "?" and re.fullmatch(shape, x.strip(), re.I):
                    it["tokens"][k][0] = code
                    it["reasons"][k] = None
        res = {"shape": shape, "token": code, "spans": n_spans, "policies": n_policies,
               "created": not existing, "reviewer": reviewer, "ts": time.time()}
        S["resolutions"].append(res)
        Path(resolutions_path).write_text("".join(json.dumps(r) + "\n" for r in S["resolutions"]))
        write_feedback()
        rebuild_learning()
        newly = auto_label()
        gr.Info(f"{'Created' if not existing else 'Mapped to'} {code}: relabeled {n_spans} held span(s) in "
                f"{n_policies} policies. Future spans in this format get {code} automatically"
                + (f"; {newly} policies now auto-labeled." if newly else "."))
        return (gr.update(choices=suggestion_choices(), value=None), suggestions_md(), "", "", "", "",
                False, None, "", rev + 1, tokens_table())

    def add_token(code, name, definition, examples, is_value, rev):
        code = (code or "").strip().upper()
        if not re.fullmatch(r"[A-Z]{1,3}", code):
            raise gr.Error("Code must be 1-3 letters, e.g. UX.")
        if code in TOKENS:
            raise gr.Error(f"{code} already exists.")
        if not (name or "").strip() or not (definition or "").strip():
            raise gr.Error("Name and definition are required: the LLM reads them in every prompt.")
        merged = {k: v for k, v in TOKENS.items() if k != "?"}
        merged[code] = (name.strip(), definition.strip(), (examples or "").strip())
        _set_tokens(merged)
        (VALUE_TYPES.add if is_value else VALUE_TYPES.discard)(code)
        save_token_registry(tokens_path)
        gr.Info(f"Added {code}. It's in every Type dropdown now and in the next batch's prompt.")
        return ("", "", "", "", False, rev + 1, tokens_table())

    def export():
        auto_label()
        def tok_rows(final, reasons, strategy, confs):
            return [{"type": t, "text": x, "strategy": strategy, "confidence": c,
                     **({"reason": r["reason"], "detail": r["detail"]} if r else {})}
                    for (t, x), r, c in zip(final, reasons or [None] * len(final), confs)]
        rows = []
        for f in S["feedback"]:
            if f.get("flagged"):
                continue
            human = is_human(f)
            confs = ([1.0] * len(f["final"]) if human else [e[1] for e in f["llm_evidence"]])
            rows.append({"sign": f["sign"], "source": f.get("source", "human"),
                         "status": "held" if held(f["final"]) else "complete",
                         "tokens": tok_rows(f["final"], f.get("reasons"),
                                            "human" if human else "llm (auto-approved)", confs)})
        for a in S["auto"].values():
            rows.append({"sign": a["sign"], "source": "auto (pattern)", "template": a["template"],
                         "status": "held" if held(a["final"]) else "complete",
                         "tokens": tok_rows(a["final"], a.get("reasons"), "template",
                                            [e[1] for e in a["evidence"]])})
        covered = len(rows)
        rows = merge_labeled(LABELED_PATH, rows, [f["sign"] for f in S["feedback"] if f.get("flagged")])
        LABELED_PATH.write_text("".join(json.dumps(r) + "\n" for r in rows))
        n_held = sum(r["status"] == "held" for r in rows)
        gr.Info(f"Wrote {len(rows)} policies to {LABELED_PATH}: {len(rows) - n_held} complete, "
                f"{n_held} with holds; {max(len(texts) - covered, 0)} still unlabeled.")
        return str(LABELED_PATH.resolve())

    def spot_check():
        sample = random.sample(list(S["auto"].values()), min(15, len(S["auto"])))
        return [[a["sign"], " ".join(t for t, _ in a["final"]), a["template"],
                 f"{a['evidence'][0][1]:.0%}" if a["evidence"] else ""] for a in sample]

    # --- layout ----------------------------------------------------------------------
    with gr.Blocks(title="Policy token labeling") as demo:
        gr.Markdown("## Label policy tokens\nFix wrong token types, then save. Use **? (Hold)** when "
                    f"unsure. A pattern approved {trust_after}× without corrections labels matching "
                    "policies automatically.")
        with gr.Row(equal_height=True):
            mode_radio = gr.Radio(list(MODES.values()), value=MODES["shadow"], label="Mode", scale=4,
                                  min_width=300)
            n_box = gr.Number(value=10, precision=0, label="Patterns per batch", scale=1, min_width=140)
        stats_md = gr.Markdown()
        head_md = gr.Markdown()
        label_btn = gr.Button("▶ Label new batch", variant="primary", size="lg")
        with gr.Column(visible=False) as policy_col:
            sign_view = gr.HighlightedText(label="Policy", show_legend=True, combine_adjacent=False)
        pos_state = gr.State(0)
        rev_state = gr.State(0)          # bumped when tokens change, to redraw the rows

        @gr.render(inputs=[pos_state, head_md, rev_state])
        def token_rows(_pos, _head, _rev):
            item = current()
            if not item:
                return
            for k, ((typ, text), ev) in enumerate(zip(item["tokens"], item["evidence"])):
                strategy, conf, note = ev
                flag = "🔴" if conf < 0.5 else ("🟡" if conf < 0.8 else "🟢")
                label = f"Token {k + 1}  ·  {flag} {conf:.0%}  ·  {strategy}" + (f" ({note})" if note else "")
                r = item["reasons"][k] or {}
                with gr.Row():
                    gr.Textbox(value=text, label=label, interactive=False, scale=3)
                    dd = gr.Dropdown(choices=[(f"{c} · {TOKENS[c][0]}", c) for c in TOKENS],
                                     value=typ, label="Type", scale=2, interactive=True)
                with gr.Row(visible=typ == "?") as reason_row:
                    rdd = gr.Dropdown(choices=[(f"{c} · {d}", c) for c, d in REASONS.items()],
                                      value=r.get("reason"), label="Why is it held?", scale=3,
                                      interactive=True)
                    rdet = gr.Textbox(value=r.get("detail", ""), label="Detail", scale=2,
                                      interactive=True)

                def meaning_view(typ_, text_, pending):
                    key = vocab_key(typ_, text_)
                    if key is None:
                        return False, "", ""
                    table = S["vocab"].get(typ_, {})
                    known = table.get(key)
                    if known:
                        lab = f"Meaning of {key} ✓ in vocabulary (edit to change)"
                    elif key in table:
                        lab = f"Meaning of {key}: listed, not defined yet"
                    else:
                        lab = f"Meaning of {key}: new term (e.g. activity=no parking; user_class=passenger)"
                    return True, lab, pending if pending is not None else format_meaning(known)

                vis, mlab, mval = meaning_view(typ, text, item["meanings"][k])
                with gr.Row(visible=vis) as meaning_row:
                    mbox = gr.Textbox(value=mval, label=mlab or "Meaning", interactive=True,
                                      placeholder="key=value; key=value")

                def set_type(v, k=k, it=item):
                    if it is not current():
                        raise gr.Error("That row belongs to a different policy; it has been refreshed.")
                    it["tokens"][k][0] = v
                    if v == "?" and not it["reasons"][k]:
                        it["reasons"][k] = {"reason": "other", "detail": ""}
                    if v != "?":
                        it["reasons"][k] = None
                    r_ = it["reasons"][k] or {}
                    it["meanings"][k] = None
                    vis_, lab_, val_ = meaning_view(v, it["tokens"][k][1], None)
                    return (highlighted(it), gr.update(visible=v == "?"),
                            gr.update(value=r_.get("reason")), gr.update(value=r_.get("detail", "")),
                            gr.update(visible=vis_), gr.update(label=lab_ or "Meaning", value=val_))

                def set_meaning(v, k=k, it=item):
                    if it is current():
                        it["meanings"][k] = v

                def set_reason(v, k=k, it=item):
                    if it is current():
                        it["reasons"][k] = {**(it["reasons"][k] or {"detail": ""}), "reason": v}

                def set_detail(v, k=k, it=item):
                    if it is current():
                        it["reasons"][k] = {**(it["reasons"][k] or {"reason": "other"}), "detail": v.strip()}

                dd.input(set_type, dd, [sign_view, reason_row, rdd, rdet, meaning_row, mbox])
                mbox.input(set_meaning, mbox, None)
                mbox.blur(set_meaning, mbox, None)          # also on leaving the box, so Save never misses it
                mbox.submit(set_meaning, mbox, None)
                rdd.input(set_reason, rdd, None)
                rdet.input(set_detail, rdet, None)

        sample_review = suite is not None and suite_source == "random_sample"
        with gr.Column(visible=False) as action_col:
            with gr.Row():
                prev_btn = gr.Button("◀ Prev", scale=1, min_width=60)
                save_btn = gr.Button("Save ✓", variant="secondary" if sample_review else "primary", scale=2,
                                     min_width=60)
                suite_btn = gr.Button("Save + add to eval suite", visible=suite is not None, scale=2, min_width=60,
                                      variant="primary" if sample_review else "secondary")
                next_btn = gr.Button("Next ▶", scale=1, min_width=60)
            with gr.Accordion("🚩 Flag for review", open=False):
                with gr.Row(equal_height=True):
                    flag_note = gr.Textbox(label="Why? (kept, but won't teach the LLM or patterns until "
                                                 "resolved)", scale=4)
                    flag_btn = gr.Button("🚩 Flag", scale=1)

        with gr.Accordion("Export", open=False):
            export_btn = gr.Button("Export labeled policies")
            export_path = gr.Textbox(label="Exported to", interactive=False)

        with gr.Accordion("Auto-approval experiment", open=False):
            exp_md = gr.Markdown()
            strat_df = gr.Dataframe(headers=["Strategy", "Labels", "Corrected", "Actual accuracy",
                                             "Stated confidence", "Auto-approve"], interactive=False)
        with gr.Accordion("Recurring holds → suggested tokens", open=False):
            sug_md = gr.Markdown()
            with gr.Row():
                sug_dd = gr.Dropdown(label="Recurring hold", choices=[], scale=3)
                sug_refresh = gr.Button("Refresh", scale=1)
            sug_info = gr.Markdown()
            with gr.Row():
                sg_code = gr.Textbox(label="New token code", scale=1)
                sg_name = gr.Textbox(label="New token name", scale=2)
                sg_value = gr.Checkbox(label="Value varies", scale=1)
            sg_def = gr.Textbox(label="New token definition (the LLM reads this)")
            sg_ex = gr.Textbox(label="New token examples")
            with gr.Row():
                sg_existing = gr.Dropdown(label="…or map to an existing token instead",
                                          choices=[], value=None, scale=2)
                sg_btn = gr.Button("Apply to all held spans in this format", variant="primary", scale=2)
        with gr.Accordion("Add a token type", open=False):
            gr.Markdown("When a kind of span keeps coming back as ?, define a token for it. It's saved to "
                        "`tokens.json`, added to every Type dropdown, and described to the LLM in the next batch.")
            with gr.Row():
                tk_code = gr.Textbox(label="Code (1-3 letters)", scale=1)
                tk_name = gr.Textbox(label="Name", scale=2)
                tk_value = gr.Checkbox(label="Value varies (times, numbers, codes)", scale=1)
            tk_def = gr.Textbox(label="Definition (the LLM reads this)")
            tk_ex = gr.Textbox(label="Examples, comma separated")
            tk_btn = gr.Button("Add token")
            tok_df = gr.Dataframe(headers=["Code", "Name", "Definition", "Examples", "Kind", "Source"],
                                  value=tokens_table(), wrap=True, interactive=False)
        with gr.Accordion("Vocabulary", open=False):
            gr.Markdown(f"City terms and their meanings, saved to `{vocab_path}` and read by decompose.py. "
                        "Undefined terms are listed first.")
            vocab_df = gr.Dataframe(headers=["Type", "Term", "Meaning"], wrap=True, interactive=False)
        with gr.Accordion("Flagged for review", open=False):
            flag_df = gr.Dataframe(headers=["Policy", "Note", "Tokens as saved"], wrap=True,
                                   interactive=False)
            requeue_btn = gr.Button("Return flagged policies to the queue")
        with gr.Accordion("Patterns learned", open=False):
            tmpl_df = gr.Dataframe(headers=["Pattern", "Approved", "Corrected", "Status", "Auto-labeled"],
                                   wrap=True, interactive=False)
        with gr.Accordion("Spot-check auto-labeled policies", open=False):
            spot_btn = gr.Button("Show 15 random auto-labeled policies")
            spot_df = gr.Dataframe(headers=["Policy", "Tokens", "Pattern", "Confidence"],
                                   wrap=True, interactive=False)
        suite_ui = None
        if suite is not None:
            from evalkit.suite_app import suite_panel
            with gr.Accordion("Eval suite: review the draft and publish a version", open=False):
                suite_ui = suite_panel(suite, langfuse_client=langfuse_client, user=reviewer)

        outs = [sign_view, head_md, stats_md, pos_state, tmpl_df, strat_df, exp_md]
        # Review controls only show while a batch is loaded, and "Label new batch" is highlighted
        # only when it is the next thing to do.
        def next_step():
            loaded = current() is not None
            done = loaded and all(b["status"] for b in S["batch"])
            text = ("✅ Batch done: label the next one" if done else
                    "Skip to a new batch" if loaded else "▶ Label new batch")
            return (gr.update(visible=loaded), gr.update(visible=loaded),
                    gr.update(value=text, variant="secondary" if loaded and not done else "primary"))
        head_md.change(next_step, None, [policy_col, action_col, label_btn])
        mode_radio.change(set_mode, mode_radio, stats_md)
        label_btn.click(label_batch, [n_box], outs)
        prev_btn.click(lambda: move(-1), None, outs)
        next_btn.click(lambda: move(1), None, outs)
        save_btn.click(save, None, outs).then(flagged_table, None, flag_df).then(vocab_table, None, vocab_df)
        tk_btn.click(add_token, [tk_code, tk_name, tk_def, tk_ex, tk_value, rev_state],
                     [tk_code, tk_name, tk_def, tk_ex, tk_value, rev_state, tok_df])
        refresh_sug = lambda: (gr.update(choices=suggestion_choices(), value=None), suggestions_md(),
                               gr.update(choices=[c for c in TOKENS if c != "?"], value=None))
        sug_refresh.click(refresh_sug, None, [sug_dd, sug_md, sg_existing])
        sug_dd.change(pick_suggestion, sug_dd, [sg_code, sg_name, sg_def, sg_ex, sg_value, sug_info])
        sg_btn.click(apply_group, [sug_dd, sg_code, sg_name, sg_def, sg_ex, sg_value, sg_existing, rev_state],
                     [sug_dd, sug_md, sg_code, sg_name, sg_def, sg_ex, sg_value, sg_existing, sug_info,
                      rev_state, tok_df]).then(lambda: view(), None, outs).then(vocab_table, None, vocab_df)
        save_btn.click(refresh_sug, None, [sug_dd, sug_md, sg_existing])
        if suite is not None:
            ev = suite_btn.click(lambda: save(None, add_to_suite=True), None, outs).then(
                flagged_table, None, flag_df).then(vocab_table, None, vocab_df)
            if suite_ui:
                ev.then(suite_ui["refresh_fn"], None, suite_ui["outputs"])
        flag_btn.click(lambda note: save(note or ""), [flag_note], outs).then(
            lambda: ("", flagged_table()), None, [flag_note, flag_df])
        requeue_btn.click(requeue_flagged, None, [flag_df, stats_md])
        spot_btn.click(spot_check, None, spot_df)
        export_btn.click(export, None, export_path)
        demo.load(lambda: (auto_label(), view())[1], None, outs).then(flagged_table, None, flag_df).then(
            vocab_table, None, vocab_df).then(refresh_sug, None, [sug_dd, sug_md, sg_existing])

    return demo
