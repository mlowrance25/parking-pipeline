"""Gradio UI for stage 2 of an eval suite: look over the draft, then publish a version.

Standalone:   suite_app(suite, langfuse_client=lf, user="you").launch()
Embedded:     with gr.Tab("Eval suite"): suite_panel(suite, ...)     # inside any gr.Blocks

Stage 1 (adding items) belongs in the app where you review, e.g. an "Add to eval suite"
button that calls suite.add(...). This panel never edits expected outputs: fix an item by
re-reviewing it there, so the suite only contains answers that went through review.
"""
import json

import gradio as gr


def _fmt(x, width=90):
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    return s if len(s) <= width else s[:width - 1] + "…"


def _rows(suite):
    return [[i["id"], _fmt(i["input"], 60), _fmt(i["expected_output"]),
             i["metadata"].get("source", ""), i["metadata"].get("added_by", ""),
             i["metadata"].get("updated_at", "")[:16]] for i in suite.draft()]


def _sources(c):
    return ", ".join(f"{k} {v}" for k, v in sorted(c.items())) or "none"


def _summary(suite):
    draft, latest = suite.draft(), suite.latest()
    lines = [f"**Draft:** {len(draft)} items · sources: {_sources(suite.composition())}", ""]
    if latest:
        d = suite.diff()
        lines += [f"**Compared with v{latest}:** +{len(d['added'])} added, "
                  f"−{len(d['removed'])} removed, ~{len(d['changed'])} changed", ""]
        for c in d["changed"][:10]:
            lines.append(f"- ~ `{_fmt(c['after']['input'], 60)}`: "
                         f"`{_fmt(c['before']['expected_output'], 60)}` → "
                         f"`{_fmt(c['after']['expected_output'], 60)}`")
        for i in d["removed"][:10]:
            lines.append(f"- − `{_fmt(i['input'], 60)}`")
    else:
        lines += ["**No published version yet.** Publishing makes v1.", ""]
    review = sum(1 for i in draft if i["metadata"].get("source") == "review")
    if draft and review / len(draft) > 0.5:
        lines.append("⚠️ Over half the items came from normal review, which over-represents unusual "
                     "formats. Add a random sample before treating scores as representative.")
    return "\n".join(lines)


def _history(suite):
    vs = suite.manifest()["versions"]
    if not vs:
        return "No versions published."
    out = ["| Version | Items | Change | Sources | Published | Dataset | Notes |",
           "|---|---|---|---|---|---|---|"]
    for e in reversed(vs):
        out.append(f"| v{e['version']} | {e['n']} | +{e['added']} −{e['removed']} ~{e['changed']} | "
                   f"{_sources(e['composition'])} | {e['published_at'][:16]} {e['published_by']} | "
                   f"{e['dataset'] or 'not pushed'} | {e['notes']} |")
    return "\n".join(out)


def suite_panel(suite, langfuse_client=None, user="unknown"):
    """Adds the panel's components to the current gr.Blocks context."""
    gr.Markdown(f"### Eval suite `{suite.name}` ({suite.project} / {suite.task})")
    summary = gr.Markdown(_summary(suite))
    table = gr.Dataframe(value=_rows(suite), interactive=False, wrap=True,
                         headers=["id", "input", "expected output", "source", "added by", "updated"])
    with gr.Row():
        refresh = gr.Button("Refresh", size="sm")
        remove_id = gr.Textbox(label="Remove item by id", scale=3)
        remove = gr.Button("Remove from draft", size="sm")
    gr.Markdown("#### Publish")
    notes = gr.Textbox(label="Release notes (required): what changed and why", lines=2)
    push = gr.Checkbox(label="Push to LangFuse as a dataset", value=langfuse_client is not None,
                       interactive=langfuse_client is not None)
    publish = gr.Button("Publish new version", variant="primary")
    status = gr.Markdown()
    gr.Markdown("#### Versions")
    history = gr.Markdown(_history(suite))

    def _all(msg=""):
        return _summary(suite), _rows(suite), _history(suite), msg

    outs = [summary, table, history, status]
    refresh.click(lambda: _all(), outputs=outs)

    def do_remove(iid):
        n = suite.remove(iid.strip()) if iid.strip() else 0
        return (*_all(f"Removed {n} item." if n else "No item with that id in the draft."), "")
    remove.click(do_remove, inputs=remove_id, outputs=outs + [remove_id])

    def do_publish(text, to_lf):
        try:
            e = suite.publish(text, published_by=user, lf=langfuse_client if to_lf else None)
        except Exception as ex:
            return (*_all(f"❌ Not published: {ex}"), text)
        where = f", LangFuse dataset `{e['dataset'] or suite.dataset_name(e['version'])}`" if to_lf else ""
        return (*_all(f"✅ Published **v{e['version']}** ({e['n']} items){where}."), "")
    publish.click(do_publish, inputs=[notes, push], outputs=outs + [notes])
    # Host apps call refresh_fn after adding items so the panel stays current.
    return {"outputs": outs, "refresh_fn": _all}


def suite_app(suite, langfuse_client=None, user="unknown"):
    with gr.Blocks(title=f"Eval suite: {suite.name}") as demo:
        suite_panel(suite, langfuse_client, user)
    return demo
