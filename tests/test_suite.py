import json
import pytest
from evalkit.suite import Suite


class FakeLF:
    def __init__(self): self.datasets, self.items = [], []
    def create_dataset(self, **k): self.datasets.append(k)
    def create_dataset_item(self, **k): self.items.append(k)
    def flush(self): pass


def test_two_stages(tmp_path):
    s = Suite(tmp_path, "sf", "proj", "task")
    a, how = s.add("NPRK 8AM-10AM MON", [["RS", "NPRK"], ["TI", "8AM-10AM"], ["DW", "MON"]], source="random_sample")
    assert how == "added" and a["metadata"]["source"] == "random_sample"
    assert s.add("NPRK  8AM-10AM MON", [["RS", "NPRK"], ["TI", "8AM-10AM"], ["DW", "MON"]])[1] == "unchanged"
    s.add("4 HR PRK", [["MT", "4 HR"], ["RS", "PRK"]], trace_id="t1")
    with pytest.raises(FileNotFoundError):
        s.load()
    with pytest.raises(ValueError):
        s.publish("  ")                                        # notes required
    lf = FakeLF()
    e1 = s.publish("first", lf=lf)
    assert e1["version"] == 1 and e1["n"] == 2 and s.manifest()["versions"][0]["dataset"] == "proj/task/sf/v1"
    assert lf.items[1]["source_trace_id"] == "t1" and len(lf.datasets) == 1
    with pytest.raises(ValueError, match="identical"):
        s.publish("again")
    # stage 1 again: fix one answer, remove one, add one; v1 must not change
    s.add("4 HR PRK", [["MT", "4 HR"], ["RS", "PRK"], ["?", "x"]])
    s.remove("NPRK 8AM-10AM MON")
    s.add("TOW AWAY", [["S", "TOW AWAY"]], source="production_trace")
    d = s.diff()
    assert (len(d["added"]), len(d["removed"]), len(d["changed"])) == (1, 1, 1)
    e2 = s.publish("second")
    assert (e2["version"], e2["added"], e2["removed"], e2["changed"]) == (2, 1, 1, 1)
    assert len(s.load(1)) == 2 and len(s.load()) == 2 and s.load(1) != s.load(2)
    assert e2["dataset"] is None and s.composition() == {"review": 1, "production_trace": 1}


def test_bad_source(tmp_path):
    with pytest.raises(ValueError):
        Suite(tmp_path, "x", "p", "t").add("a", [], source="guess")
