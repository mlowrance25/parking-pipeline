from evalkit.spans import compare, micro


def test_exact():
    g = [("RS", "NO PARKING"), ("TI", "7AM-6PM")]
    c = compare([("RS", "no  parking"), ("TI", "7AM-6PM/")], g)
    assert c["exact"] == 1 and c["tp"] == 2 and c["fp"] == 0


def test_two_same_spans_need_two_matches():
    g = [("TI", "7AM-9AM"), ("TI", "7AM-9AM")]
    c = compare([("TI", "7AM-9AM")], g)
    assert c["tp"] == 1 and c["fn"] == 1 and not c["exact"]


def test_confusion_and_abstain():
    g = [("MT", "4 HR"), ("RS", "PRK"), ("DE", "EXC SUN")]
    c = compare([("C", "4 HR"), ("RS", "PRK"), ("?", "EXC SUN")], g)
    assert c["confusions"] == [{"text": "4 HR", "gold": "MT", "pred": "C"}]
    assert c["abstained"] == 1 and c["fp"] == 1 and c["committed"] == 2 and c["committed_tp"] == 1


def test_abstain_on_gold_hold_is_correct():
    c = compare([("?", "EXC PERMIT XX")], [("?", "EXC PERMIT XX")])
    assert c["exact"] and c["tp"] == 1 and c["abstained"] == 0


def test_micro_precision_ignores_abstentions():
    rows = [compare([("RS", "PRK"), ("?", "X")], [("RS", "PRK"), ("C", "X")])]
    m = micro(rows)
    assert m["precision"] == 1.0 and m["recall"] == 0.5
