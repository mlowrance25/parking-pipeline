import re
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Optional

from services.classifiers.line_token import LineToken


class MissingPatternError(ValueError):
    """
    Raised when a classifier version's config does not define every regex
    pattern the parser needs. Subclasses ValueError so existing
    ``except ValueError`` handlers still catch it, but carries the list of
    missing pattern keys on ``.missing`` so callers (e.g. the API layer) can
    tell the client exactly which patterns to add to the config.
    """

    def __init__(self, missing: list[str]):
        self.missing = list(missing)
        super().__init__(
            f"Classifier config is missing required pattern(s): {', '.join(self.missing)}. "
            "Add a regex for each to this classifier version's config before parsing."
        )


class MinnTariffLineParser:
    """
    Generic rate line parser driven entirely by a versioned classifier config.

    Instantiate with a config dict loaded from PolicyClassifierVersion.config.
    The same class handles any city's rate line format — the config defines
    what patterns to recognize. Only 'active' classifier versions should be
    passed here.

    Config schema:
        {
            "patterns": {
                "max_time":   <regex>,
                "rate":       <regex with named group 'rate'>,
                "event":      <regex>,
                "money":      <regex>,
                "condition":  <regex with named group 'condition'>,
                "day_word":   <regex with named group 'day'>,
                "day_range":  <regex with named groups 'start_day', 'end_day'>,
                "time_range": <regex>
            }
        }
    """

    # classify_line() looks these up unconditionally (not via .get()), so a
    # missing or empty pattern here would otherwise surface as a raw
    # KeyError/AttributeError deep inside classification.
    REQUIRED_PATTERN_KEYS = (
        "max_time", "rate", "event", "money", "condition", "day_word", "time_range",
    )

    @dataclass
    class ParseState:
        max_stay: int | None = None
        base_rate: float | None = None
        current_rate: float | None = None
        current_day_interval: list[str] | None = None
        current_time_interval: list[tuple[str, str]] | None = None
        condition_type: str | None = None
        class_type: str | None = None  # "R" or "C"
        base_intervals: list[dict] = field(default_factory=list)
        restrictions: list[dict] = field(default_factory=list)
        events: list[dict] = field(default_factory=list)

    def __init__(self, config: dict):
        self.config = config
        self.patterns = self._compile_patterns(config["patterns"])
        missing = [key for key in self.REQUIRED_PATTERN_KEYS if not self.patterns.get(key)]
        if missing:
            raise MissingPatternError(missing)
        self.parse_strategy = config.get("parse_strategy", "cond_split")

    # ------------------
    # PATTERN COMPILATION
    # ------------------

    def _compile_patterns(self, patterns: dict) -> dict:
        compiled = {}
        for key, pattern in patterns.items():
            compiled[key] = re.compile(pattern, re.IGNORECASE) if pattern else None
        return compiled

    # ------------------
    # NORMALIZATION
    # ------------------

    def _normalize_line(self, line: str) -> str:
        line = line.strip()
        line = re.sub(r"\s+", " ", line)
        line = line.replace("\u2013", "-").replace("\u2014", "-")
        return line

    # ------------------
    # TOKENIZATION
    # ------------------

    def rateline_tokens(self, lines: List[str]) -> List[LineToken]:
        return [
            self.classify_line(raw)
            for raw in lines
            if raw and raw.strip()
        ]

    def classify_line(self, line: str) -> LineToken:
        l = self._normalize_line(line)
        has_money = bool(self.patterns["money"].search(l))
        has_event = bool(self.patterns["event"].search(l))
        has_condition = bool(self.patterns["condition"].search(l))
        has_day = bool(self.patterns["day_word"].search(l))
        has_time = bool(self.patterns["time_range"].search(l))
        has_colon = ":" in l

        if self.patterns["max_time"].search(l):
            return LineToken(kind="MT", text=l, has_rate=False, rate_binding=None)

        if has_event and has_money:
            return LineToken(kind="E:R", text=l, has_rate=True,
                             rate_binding="colon_inline" if has_colon else "inline")

        # BR = Base Rate — global rate that propagates to all following intervals
        # R  = Interval rate — paired with one specific interval only
        # Both share the "Rate:" prefix format; distinction is resolved at parse time by position
        if self.patterns["rate"].search(l):
            return LineToken(kind="BR", text=l, has_rate=True,
                             rate_binding="colon_inline" if has_colon else "inline")

        if has_condition:
            if has_day and has_time:
                if has_colon:
                    if "," in l:
                        return LineToken(kind="C:DI,TI", text=l, has_rate=has_money,
                                         rate_binding="colon_inline" if has_money else None)
                    return LineToken(kind="C:I", text=l, has_rate=has_money,
                                     rate_binding="colon_inline" if has_money else None)
                return LineToken(kind="C:I", text=l, has_rate=has_money,
                                 rate_binding="inline" if has_money else None)
            elif has_day:
                return LineToken(kind="C:DI", text=l, has_rate=False, rate_binding=None)
            elif has_time:
                return LineToken(kind="C:TI", text=l, has_rate=False, rate_binding=None)
            else:
                return LineToken(kind="C", text=l, has_rate=False, rate_binding=None)

        if has_day and has_time:
            return LineToken(kind="I:R" if has_money else "I", text=l, has_rate=has_money,
                             rate_binding="inline" if has_money else None)

        if has_day and not has_time:
            return LineToken(kind="DI:R" if has_money else "DI", text=l, has_rate=has_money,
                             rate_binding="inline" if has_money else None)

        if has_time and not has_day:
            return LineToken(kind="TI:R" if has_money else "TI", text=l, has_rate=has_money,
                             rate_binding="inline" if has_money else None)

        if has_money and not (has_time or has_day or has_event or has_condition):
            return LineToken(kind="R", text=l, has_rate=True, rate_binding="inline")

        return LineToken(kind="?", text=l, has_rate=has_money,
                         rate_binding="inline" if has_money else None)

    # ------------------
    # PATTERN DETECTION
    # ------------------

    def signature_from_tokens(self, tokens: List[LineToken]) -> str:
        kinds = [t.kind for t in tokens if t.kind and t.kind != "?"]
        return ",".join(kinds)

    def choose_pattern_key(self, tokens: List[LineToken]) -> str:
        kinds = [t.kind for t in tokens if t.kind and t.kind != "?"]
        if not kinds:
            return "Unknown"

        has_event = "E:R" in kinds
        has_cond = any(k.startswith("C") for k in kinds)

        if has_event and has_cond:
            return "Base_Condition_Event"
        if has_event:
            return "Base_Event"
        if has_cond:
            return "Base_Condition"
        return "Base"

    def classify_modifiers(self, tokens: List[LineToken]) -> dict:
        kinds = [t.kind for t in tokens if t.kind and t.kind != "?"]
        has_di_ti = any(k in ("DI", "TI") for k in kinds)
        i_like_count = sum(1 for k in kinds if k in ("I", "DI", "TI"))

        split_cond = False
        for i, k in enumerate(kinds):
            if not k.startswith("C"):
                continue
            if k.startswith("C:DI") or k.startswith("C:TI"):
                split_cond = True
                break
            lookahead = kinds[i + 1:i + 3]
            if any(x in ("DI", "TI") for x in lookahead):
                split_cond = True
                break

        inverse_base = False
        if "MT" in kinds and "BR" in kinds and "I" in kinds:
            i_mt = kinds.index("MT")
            i_br = kinds.index("BR")
            i_i = kinds.index("I")
            inverse_base = i_i < i_br < i_mt

        return {
            "split_interval": split_cond or has_di_ti,
            "multi_interval": i_like_count > 1,
            "inverse_base": inverse_base,
        }

    # ------------------
    # PARSE DISPATCH
    # ------------------

    def parse(self,  tokens: List[LineToken]) -> list:
        strategy_map = {
            "cond_split": self.parse_cond_split,
        }
        fn = strategy_map.get(self.parse_strategy)
        if fn is None:
            raise ValueError(f"Unknown parse_strategy '{self.parse_strategy}' in classifier config")
        return fn(tokens)

    def parse_cond_split(self, tokens: List[LineToken]) -> list:
        st = self.ParseState()
        for index, t in enumerate(tokens):
            next1 = tokens[index + 1] if index + 1 < len(tokens) else None
            kind = t.kind
            if kind == "MT":
                self._handle_Max_Time(t.text, st)
            elif kind == "BR":
                self._handle_Base_Rate(t.text, st)
            elif kind == "R":
                self._handle_Rate(t.text, st)
            elif kind.startswith("I"):
                self._handle_Interval(t.text, st, kind)
            elif kind.startswith("DI"):
                self._handle_Day_Interval(t.text, st, kind)
            elif kind.startswith("TI"):
                self._handle_Time_Interval(t.text, st, kind)
            elif kind == "C:DI" and next1 is None:
                self._handle_Classification_Day_Only(t.text, st, kind)
            elif kind.startswith("C"):
                self._handle_Classification(t.text, st, kind)
            elif kind.startswith("E"):
                self._handle_Event(t.text, st, kind)
        return {
            "max_time_minutes": st.max_stay,
            "base_rules": st.base_intervals,
            "event_rules": st.events,
            "restrictions": st.restrictions,
        }

    # ------------------
    # STEP HANDLERS
    # ------------------

    def _handle_Max_Time(self, line, st):
        st.max_stay = self._extract_max_time(line)

    def _handle_Base_Rate(self, line, st):
        # BR can appear before OR after its interval.
        # Either way it is a base rate — sets st.base_rate for all subsequent intervals.
        # If an interval is already waiting (inverted case: MT,I,BR,...), write it now.
        st.base_rate = self._extract_base_rate(line)
        st.current_rate = st.base_rate
        st.class_type = "R"
        if st.current_time_interval and st.current_day_interval:
            for ti in st.current_time_interval:
                st.base_intervals.append({
                    "max_stay_minutes": st.max_stay,
                    "day_of_week": st.current_day_interval,
                    "start_time": ti[0],
                    "end_time": ti[1],
                    "hourly_rate": st.base_rate,
                })

    def _handle_Rate(self, line, st):
        # Rate arrives after its interval (inverted case: MT,I,R,...).
        # Applies only to the stored interval — does not propagate as a base rate.
        rate = self._extract_base_rate(line) or self._extract_rate(self._normalize_line(line))
        st.current_rate = rate
        st.class_type = "R"
        if st.current_time_interval and st.current_day_interval:
            for ti in st.current_time_interval:
                st.base_intervals.append({
                    "max_stay_minutes": st.max_stay,
                    "day_of_week": st.current_day_interval,
                    "start_time": ti[0],
                    "end_time": ti[1],
                    "hourly_rate": rate,
                })
            # Clear interval state — this rate was specific to that interval only
            st.current_day_interval = None
            st.current_time_interval = None

    def _handle_Interval(self, line, st, kind):
        st.current_day_interval, st.current_time_interval = self._extract_interval(self._normalize_line(line))
        if "R" in kind:
            st.current_rate = self._extract_rate(self._normalize_line(line))
            for ti in st.current_time_interval:
                st.base_intervals.append({
                    "max_stay_minutes": st.max_stay,
                    "day_of_week": st.current_day_interval,
                    "start_time": ti[0],
                    "end_time": ti[1],
                    "hourly_rate": st.current_rate,
                })
        elif st.class_type == "C":
            for ti in st.current_time_interval:
                st.restrictions.append({
                    "restriction": st.condition_type,
                    "day_of_week": st.current_day_interval,
                    "start_time": ti[0],
                    "end_time": ti[1],
                })
        elif st.base_rate:
            for ti in st.current_time_interval:
                st.base_intervals.append({
                    "max_stay_minutes": st.max_stay,
                    "day_of_week": st.current_day_interval,
                    "start_time": ti[0],
                    "end_time": ti[1],
                    "hourly_rate": st.base_rate,
                })

    def _handle_Day_Interval(self, line, st, kind):
        st.current_day_interval = self._extract_day_interval(self._normalize_line(line))
        if "R" in kind:
            st.current_rate = self._extract_rate(self._normalize_line(line))

    def _handle_Time_Interval(self, line, st, kind):
        st.current_time_interval = self._extract_time_interval(self._normalize_line(line))
        if "R" in kind:
            st.current_rate = self._extract_rate(self._normalize_line(line))
            for ti in st.current_time_interval:
                st.base_intervals.append({
                    "max_stay_minutes": st.max_stay,
                    "day_of_week": st.current_day_interval,
                    "start_time": ti[0],
                    "end_time": ti[1],
                    "hourly_rate": st.current_rate,
                })
            st.class_type = None
        elif st.class_type == "C":
            for ti in st.current_time_interval:
                st.restrictions.append({
                    "restriction": st.condition_type,
                    "day_of_week": st.current_day_interval,
                    "start_time": ti[0],
                    "end_time": ti[1],
                })
            st.class_type = None
        elif st.class_type == "R":
            for ti in st.current_time_interval:
                st.base_intervals.append({
                    "max_stay_minutes": st.max_stay,
                    "day_of_week": st.current_day_interval,
                    "start_time": ti[0],
                    "end_time": ti[1],
                    "hourly_rate": st.current_rate or st.base_rate,
                })
            st.class_type = None

    def _handle_Classification(self, line, st, kind):
        st.class_type = "C"
        st.condition_type = self._extract_condition(line)
        if "DI" in kind:
            st.current_day_interval = self._extract_day_interval(self._normalize_line(line))
        elif "I" in kind:
            st.current_day_interval, st.current_time_interval = self._extract_interval(self._normalize_line(line))
            for ti in st.current_time_interval:
                st.restrictions.append({
                    "restriction": st.condition_type,
                    "day_of_week": st.current_day_interval,
                    "start_time": ti[0],
                    "end_time": ti[1],
                })
            st.class_type = None

    def _handle_Classification_Day_Only(self, line, st, kind):
        st.class_type = "C"
        st.condition_type = self._extract_condition(line)
        st.current_day_interval = self._extract_day_interval(self._normalize_line(line))
        if st.current_time_interval:
            for ti in st.current_time_interval:
                st.restrictions.append({
                    "restriction": st.condition_type,
                    "day_of_week": st.current_day_interval,
                })
        st.class_type = None

    def _handle_Event(self, line, st, kind):
        event = self._extract_event(line)
        if "R" in kind:
            st.current_rate = self._extract_rate(self._normalize_line(line))
            st.events.append({
                "event": event,
                "hourly_rate": st.current_rate,
            })

    # ------------------
    # EXTRACTORS
    # ------------------

    def _extract_max_time(self, line: str) -> int | None:
        pat = self.patterns.get("max_time")
        if not pat:
            return None
        m = pat.search(line)
        if not m:
            return None
        amount = int(m.group("amount"))
        unit = m.group("unit").lower()
        return amount if unit.startswith("min") else amount * 60

    def _extract_base_rate(self, line: str) -> float | None:
        pat = self.patterns.get("rate")
        if not pat:
            return None
        m = pat.search(line)
        if m:
            return float(m.group("rate").replace(",", "."))
        return None

    def _extract_rate(self, line: str) -> float | None:
        pat = self.patterns.get("money")
        if not pat:
            return None
        m = pat.search(line)
        if m:
            value = m.group(0).replace("$", "").replace(",", ".").strip()
            return float(value)
        return None

    def _extract_condition(self, line: str) -> str | None:
        pat = self.patterns.get("condition")
        if not pat:
            return None
        m = pat.search(line)
        if m:
            return m.group("condition")
        return None

    def _extract_event(self, line: str) -> str | None:
        pat = self.patterns.get("event")
        if not pat:
            return None
        m = pat.search(line)
        if m:
            return m.group(0)
        return None

    def _extract_interval(self, line: str):
        return self._extract_day_interval(line), self._extract_time_interval(line)

    def _extract_day_interval(self, line: str) -> list[str] | None:
        day_range_pat = self.patterns.get("day_range")
        if day_range_pat:
            m = day_range_pat.search(line)
            if m:
                return self._expand_day_range(m.group("start_day"), m.group("end_day"))

        day_word_pat = self.patterns.get("day_word")
        if not day_word_pat:
            return None
        m = day_word_pat.search(line)
        if not m:
            return None
        day = m.group("day")
        if not day:
            return None
        if day.lower() == "daily":
            return self._expand_day_range("mon", "sun")
        return self._expand_day_range(day.lower(), day.lower())

    def _extract_time_interval(self, line: str) -> list[tuple[str, str]]:
        pattern = re.compile(
            r"(?P<start>\d{1,2}\s*(?:am|pm)|midnight|noon)\s*-\s*(?P<end>\d{1,2}\s*(?:am|pm)|midnight|noon)",
            re.IGNORECASE,
        )
        return [
            (self._parse_time(m.group("start")), self._parse_time(m.group("end")))
            for m in pattern.finditer(line)
        ]

    def _parse_time(self, s: str) -> str:
        s = s.strip().lower().replace(" ", "")
        s = s.replace("midnight", "12am").replace("noon", "12pm")
        dt = datetime.strptime(s, "%I%p")
        return dt.strftime("%H:%M")

    def _expand_day_range(self, start_raw: str, end_raw: str) -> list[str]:
        ALIAS = {
            "mo": "mon", "mon": "mon", "monday": "mon",
            "tu": "tue", "tue": "tue", "tues": "tue",
            "wed": "wed",
            "th": "thu", "thu": "thu", "thurs": "thu",
            "fr": "fri", "fri": "fri", "friday": "fri", "fridays": "fri",
            "sat": "sat",
            "su": "sun", "sun": "sun",
        }
        DAY_ORDER = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
        start = ALIAS.get(start_raw.lower())
        end = ALIAS.get(end_raw.lower())
        if not start or not end:
            return []
        s_idx = DAY_ORDER.index(start)
        e_idx = DAY_ORDER.index(end)
        if s_idx <= e_idx:
            return DAY_ORDER[s_idx:e_idx + 1]
        return DAY_ORDER[s_idx:] + DAY_ORDER[:e_idx + 1]