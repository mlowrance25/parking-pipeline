import pytest
pytest.importorskip("gradio")
from evalkit.suite import Suite
from evalkit.suite_app import _history, _rows, _summary, suite_app


def test_panel_text_every_state(tmp_path):
    s = Suite(tmp_path, "sf", "p", "t")
    assert "No published version" in _summary(s)
    s.add("A", [["RS", "A"]], source="random_sample")
    s.publish("v1")
    s.add("A", [["RS", "B"]]); s.add("C", [["RS", "C"]])
    out = _summary(s)
    assert "+1 added" in out and "~1 changed" in out and "random_sample 1, review 1" in out
    assert "| v1 | 1 |" in _history(s) and len(_rows(s)) == 2
    suite_app(s)          # builds without error
