"""Eval suites with two stages: add items to a draft, then publish frozen versions.

Layout (in the project's repo; git is the source of truth):

    evals/suites/<suite>/
        draft.jsonl      editable: add, update, remove while reviewing
        v1.jsonl, v2...  frozen published versions, never rewritten
        manifest.json    one entry per version: count, hash, composition, notes, dataset name

Stage 1 (add):     suite.add(input, expected_output, source=..., ...)  -> draft
Stage 2 (publish): suite.publish(notes)  -> vN.jsonl + manifest entry + LangFuse dataset
Runners:           suite.load("latest") / suite.load(2) / suite.dataset_name(2)

Items are task-agnostic: input and expected_output can be any JSON. An item's id is a hash of
its input, so adding the same input again updates it instead of duplicating it.
Publishing never overwrites: each publish is a new version number, and publishing an
unchanged draft is refused.
"""
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SOURCES = ("random_sample", "review", "production_trace", "manual", "imported")


def item_id(input):
    key = json.dumps(input, sort_keys=True) if not isinstance(input, str) else " ".join(input.split())
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def _hash_items(items):
    body = json.dumps(sorted(([i["id"], i["expected_output"]] for i in items), key=str), sort_keys=True)
    return hashlib.sha1(body.encode()).hexdigest()[:10]


def _read(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _write(path, items):
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items))
    tmp.replace(path)


class Suite:
    def __init__(self, root, name, project, task):
        self.name, self.project, self.task = name, project, task
        self.dir = Path(root) / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.draft_path = self.dir / "draft.jsonl"
        self.manifest_path = self.dir / "manifest.json"

    # --- stage 1: draft ---------------------------------------------------------------
    def draft(self):
        return _read(self.draft_path)

    def get(self, input):
        iid = item_id(input)
        return next((i for i in self.draft() if i["id"] == iid), None)

    def add(self, input, expected_output, *, source="review", added_by="unknown", notes="",
            trace_id=None, metadata=None):
        """Add or update an item in the draft. Returns (item, "added" | "updated" | "unchanged")."""
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")
        items = self.draft()
        iid = item_id(input)
        old = next((i for i in items if i["id"] == iid), None)
        if old and old["expected_output"] == expected_output and not notes:
            return old, "unchanged"
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        item = {"id": iid, "input": input, "expected_output": expected_output,
                "metadata": {**(old or {}).get("metadata", {}), **(metadata or {}),
                             "source": (old or {}).get("metadata", {}).get("source", source),
                             "added_by": added_by, "updated_at": now,
                             **({"notes": notes} if notes else {}),
                             **({"trace_id": trace_id} if trace_id else {})}}
        item["metadata"].setdefault("added_at", now)
        items = [item if i["id"] == iid else i for i in items] if old else items + [item]
        _write(self.draft_path, items)
        return item, "updated" if old else "added"

    def remove(self, input_or_id):
        iid = input_or_id if self._is_id(input_or_id) else item_id(input_or_id)
        items = self.draft()
        kept = [i for i in items if i["id"] != iid]
        _write(self.draft_path, kept)
        return len(items) - len(kept)

    def _is_id(self, x):
        return isinstance(x, str) and len(x) == 12 and all(c in "0123456789abcdef" for c in x)

    # --- versions ---------------------------------------------------------------------
    def manifest(self):
        if not self.manifest_path.exists():
            return {"suite": self.name, "project": self.project, "task": self.task, "versions": []}
        return json.loads(self.manifest_path.read_text())

    def versions(self):
        return [v["version"] for v in self.manifest()["versions"]]

    def latest(self):
        v = self.versions()
        return v[-1] if v else None

    def load(self, version="latest"):
        v = self.latest() if version == "latest" else int(version)
        if v is None:
            raise FileNotFoundError(f"suite {self.name!r} has no published version")
        return _read(self.dir / f"v{v}.jsonl")

    def dataset_name(self, version="latest"):
        v = self.latest() if version == "latest" else int(version)
        return f"{self.project}/{self.task}/{self.name}/v{v}"

    def diff(self, version="latest"):
        """Draft vs a published version: what publishing would change."""
        base = {i["id"]: i for i in (self.load(version) if self.latest() else [])}
        cur = {i["id"]: i for i in self.draft()}
        return {"added": [cur[k] for k in cur if k not in base],
                "removed": [base[k] for k in base if k not in cur],
                "changed": [{"before": base[k], "after": cur[k]} for k in cur
                            if k in base and base[k]["expected_output"] != cur[k]["expected_output"]]}

    def composition(self, items=None):
        items = self.draft() if items is None else items
        return dict(Counter(i["metadata"].get("source", "unknown") for i in items))

    # --- stage 2: publish ---------------------------------------------------------------
    def publish(self, notes, published_by="unknown", lf=None, min_items=1):
        """Freeze the draft as the next version. Pushes a LangFuse dataset when lf is given.
        Returns the manifest entry."""
        items = self.draft()
        if len(items) < min_items:
            raise ValueError(f"draft has {len(items)} items; need at least {min_items}")
        if not notes.strip():
            raise ValueError("publish notes are required (what changed and why)")
        h = _hash_items(items)
        man = self.manifest()
        if man["versions"] and man["versions"][-1]["hash"] == h:
            raise ValueError(f"draft is identical to v{man['versions'][-1]['version']}; nothing to publish")
        d = self.diff() if man["versions"] else {"added": items, "removed": [], "changed": []}
        v = (man["versions"][-1]["version"] + 1) if man["versions"] else 1
        path = self.dir / f"v{v}.jsonl"
        if path.exists():
            raise FileExistsError(f"{path} exists; versions are never overwritten")
        _write(path, items)
        entry = {"version": v, "hash": h, "n": len(items), "composition": self.composition(items),
                 "added": len(d["added"]), "removed": len(d["removed"]), "changed": len(d["changed"]),
                 "notes": notes.strip(), "published_by": published_by,
                 "published_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "dataset": None}
        man["versions"].append(entry)
        self.manifest_path.write_text(json.dumps(man, indent=1))
        if lf is not None:
            self.push(v, lf)
        return entry

    def push(self, version, lf):
        """Upload a published version to LangFuse as its own dataset. Safe to retry."""
        name = self.dataset_name(version)
        items = self.load(version)
        entry = next(e for e in self.manifest()["versions"] if e["version"] == version)
        lf.create_dataset(name=name, description=entry["notes"][:500],
                          metadata={"suite": self.name, "project": self.project, "task": self.task,
                                    "version": version, "hash": entry["hash"], "n": entry["n"]})
        for i in items:
            md = {k: v for k, v in i["metadata"].items() if k != "trace_id"}
            lf.create_dataset_item(dataset_name=name, id=f"{entry['hash']}-{i['id']}",
                                   input=i["input"], expected_output=i["expected_output"],
                                   metadata={"item_id": i["id"], **md},
                                   source_trace_id=i["metadata"].get("trace_id"))
        lf.flush()
        man = self.manifest()
        for e in man["versions"]:
            if e["version"] == version:
                e["dataset"] = name
        self.manifest_path.write_text(json.dumps(man, indent=1))
        return name


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Eval suite: status / diff / publish / push")
    ap.add_argument("root")
    ap.add_argument("suite")
    ap.add_argument("--project", required=True)
    ap.add_argument("--task", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("diff")
    p = sub.add_parser("publish")
    p.add_argument("--notes", required=True)
    p.add_argument("--by", default="unknown")
    p.add_argument("--no-push", action="store_true")
    q = sub.add_parser("push")
    q.add_argument("version", type=int)
    a = ap.parse_args()
    s = Suite(a.root, a.suite, a.project, a.task)
    if a.cmd == "status":
        print(f"draft: {len(s.draft())} items {s.composition()}")
        for e in s.manifest()["versions"]:
            print(f"v{e['version']}: {e['n']} items, +{e['added']} -{e['removed']} ~{e['changed']}, "
                  f"{e['published_at']}, dataset={e['dataset']}  {e['notes']}")
    elif a.cmd == "diff":
        d = s.diff()
        for k in ("added", "removed"):
            for i in d[k]:
                print(f"{'+' if k == 'added' else '-'} {i['input']}")
        for c in d["changed"]:
            print(f"~ {c['after']['input']}\n    {c['before']['expected_output']}\n -> {c['after']['expected_output']}")
    elif a.cmd == "publish":
        lf = None
        if not a.no_push:
            from langfuse import get_client
            lf = get_client()
        print(json.dumps(s.publish(a.notes, a.by, lf=lf), indent=1))
    elif a.cmd == "push":
        from langfuse import get_client
        print(s.push(a.version, get_client()))


if __name__ == "__main__":
    main()
