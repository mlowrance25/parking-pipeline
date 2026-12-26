import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from label_app import merge_labeled  # noqa: E402


def test_export_keeps_earlier_labels_and_drops_flagged(tmp_path):
    path = tmp_path / "labeled.jsonl"
    path.write_text("".join(json.dumps({"sign": s, "v": 1}) + "\n" for s in ("A", "B", "C")))
    out = merge_labeled(path, [{"sign": "B", "v": 2}, {"sign": "D", "v": 2}], flagged=["C"])
    assert [(r["sign"], r["v"]) for r in out] == [("A", 1), ("B", 2), ("D", 2)]
