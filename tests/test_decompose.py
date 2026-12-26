import pytest

from pipeline.decompose import (Hold, parse_TIL, decompose_record, parse_C, parse_DE, parse_DI, parse_DO,
                                parse_DW, parse_HI, parse_MT, parse_TI, parse_UE, parse_price,
                                parse_time)

VOCAB = {"RS": {"NPRK": {"activity": "no parking"}, "GENERAL LOADING": None},
         "E": {"STCL": {"event": "street cleaning"}}, "UE": {"AUTHORIZED MUNI VEHICLES": {"user_class": "muni"}}}


@pytest.mark.parametrize("s,expected", [
    ("7AM", "07:00"), ("8:30PM", "20:30"), ("12AM", "00:00"), ("12PM", "12:00"),
    ("12NN", "12:00"), ("NOON", "12:00"), ("12MN", "00:00"), ("MIDNIGHT", "00:00"), ("7P", "19:00"),
])
def test_times(s, expected):
    assert parse_time(s) == expected


def test_time_ranges():
    assert parse_TI("8AM-6PM") == {"start_time": "08:00", "end_time": "18:00"}
    assert parse_TI("7:30AM - 9:30AM") == {"start_time": "07:30", "end_time": "09:30"}
    assert parse_TI("12MN-6AM") == {"start_time": "00:00", "end_time": "06:00"}
    assert parse_TI("6PM-12MN") == {"start_time": "18:00", "end_time": "24:00"}     # ends at midnight
    assert parse_TI("AT ALL TIMES") == {"all_day": True}
    assert parse_TI("ALL OTHER TIMES") == {"relative": "all_other_times"}


def test_bad_time_is_a_hold():
    with pytest.raises(Hold) as e:
        parse_TI("6AM-4APM")
    assert e.value.reason == "unparsed_value"


def test_days():
    assert parse_DW("THUR") == {"days": ["thu"]}
    assert parse_DW("DAILY") == {"days": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]}
    assert parse_DW("SCHOOL DAYS") == {"day_set": "school_days"}
    assert parse_DI("MON-FRI") == {"days": ["mon", "tue", "wed", "thu", "fri"]}
    assert parse_DI("MON-FRIDAY") == {"days": ["mon", "tue", "wed", "thu", "fri"]}
    assert parse_DI("FRI-MON") == {"days": ["fri", "sat", "sun", "mon"]}          # wraps


def test_day_exceptions():
    assert parse_DE("EXC SUN") == {"except_days": ["sun"], "except_holidays": False}
    assert parse_DE("EXC SAT & SUN") == {"except_days": ["sat", "sun"], "except_holidays": False}
    assert parse_DE("EXC SUN & HOLIDAYS") == {"except_days": ["sun"], "except_holidays": True}


def test_day_occurrence_and_holidays():
    assert parse_DO("1ST & 3RD TUE OF MONTH") == {"day": "tue", "occurrences": [1, 3]}
    assert parse_DO("2ND & 4TH THUR OF MONTH") == {"day": "thu", "occurrences": [2, 4]}
    assert parse_HI("INCLUDING HOLIDAY") == {"holidays": "included"}


def test_durations_and_prices():
    assert parse_MT("2 HR") == {"minutes": 120}
    assert parse_MT("5 MIN") == {"minutes": 5}
    assert parse_price("$2/HR") == {"amount": 2.0, "per": "hour"}
    assert parse_price("$3.50 PER HOUR") == {"amount": 3.5, "per": "hour"}


def test_user_exceptions():
    assert parse_UE('EXC "Q" PERMITS', VOCAB) == {"user_class": "permit", "code": "Q"}
    assert parse_UE('EXC "AK" PERMITS', VOCAB) == {"user_class": "permit", "code": "AK"}
    assert parse_UE("EXCEPT AUTHORIZED MUNI VEHICLES", VOCAB) == {"exempt": {"user_class": "muni"}}


def test_conditions():
    assert parse_C("VEH OVER 6 FT HIGH", VOCAB) == {"height_over_ft": 6.0}


def test_vocab_missing_and_undefined_are_holds():
    rec = {"sign": "x", "tokens": [{"type": "RS", "text": "GENERAL LOADING"},
                                   {"type": "RS", "text": "ZOO PRK"},
                                   {"type": "E", "text": "STCL"}]}
    out = decompose_record(rec, VOCAB)
    assert out["status"] == "held"
    assert [h["reason"] for h in out["holds"]] == ["unmapped_vocab", "unmapped_vocab"]
    assert out["tokens"][2]["value"] == {"event": "street cleaning"}


def test_full_record():
    rec = {"sign": 'NPRK 12NN-2PM 2ND & 4TH FRI OF MONTH STCL', "tokens": [
        {"type": "RS", "text": "NPRK"}, {"type": "TI", "text": "12NN-2PM"},
        {"type": "DO", "text": "2ND & 4TH FRI OF MONTH"}, {"type": "E", "text": "STCL"}]}
    out = decompose_record(rec, VOCAB)
    assert out["status"] == "decomposed"
    assert [t["value"] for t in out["tokens"]] == [
        {"activity": "no parking"}, {"start_time": "12:00", "end_time": "14:00"},
        {"day": "fri", "occurrences": [2, 4]}, {"event": "street cleaning"}]


def test_older_exports_with_punctuation():
    rec = {"sign": "x", "tokens": [{"type": "MT", "text": "(5 MIN)"}, {"type": "TI", "text": "/8AM-7PM"}]}
    out = decompose_record(rec, VOCAB)
    assert [t["value"] for t in out["tokens"]] == [{"minutes": 5}, {"start_time": "08:00", "end_time": "19:00"}]


def test_token_added_in_review_uses_vocab():
    vocab = {"XZ": {"LOADING ZONE ONLY": {"activity": "loading"}}}
    out = decompose_record({"sign": "x", "tokens": [{"type": "XZ", "text": "LOADING ZONE ONLY"},
                                                     {"type": "XZ", "text": "SOMETHING ELSE"}]}, vocab)
    assert out["tokens"][0]["value"] == {"activity": "loading"}
    assert out["holds"][0]["reason"] == "unmapped_vocab"


def test_time_interval_list():
    assert parse_TIL("7AM-9:30AM/1PM-6PM") == {"windows": [{"start_time": "07:00", "end_time": "09:30"},
                                                           {"start_time": "13:00", "end_time": "18:00"}]}
    assert parse_TIL("7:30AM-11:30AM / 2:30PM-6:30PM")["windows"][1] == {"start_time": "14:30", "end_time": "18:30"}
    with pytest.raises(Hold):
        parse_TIL("7AM-9AM")
