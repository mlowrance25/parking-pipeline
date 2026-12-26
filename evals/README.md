# Evals

These evals measure how well a model labels sign tokens with the **production prompt** and caller. Test items live in an eval suite (`evals/suites/sf/`), managed with `evalkit.suite`. Results go to LangFuse Experiments, and each run's summary is also kept in `history/eval_history.jsonl`.

## Setup

```bash
uv sync
```

Put `HF_TOKEN`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST=https://us.cloud.langfuse.com`
in `.env` (gitignored). `run_label_app.py` and `run_experiment.py` load it. Prefix the other commands
below with `uv run`, and use `uv run --env-file .env` for anything that talks to LangFuse.

`evalkit` is the folder at the repo root, so there's nothing extra to install.

## Stage 1: review and add items

**Random sample.** This is the representative part of the suite, so do it first:

```bash
python evals/sample_gold.py --name sf_random_150 -n 150 --exclude data/labeled.jsonl
```

```python
from langfuse import get_client
from evals.suites import get_suite
texts = open("evals/samples/sf_random_150.txt").read().splitlines()
demo = build_app(texts, model_id=..., reviewer="you", suite=get_suite("sf"),
                 suite_source="random_sample", langfuse_client=get_client())
```

Review in shadow mode, and use **Save + add to eval suite** for each sign. It refuses signs with `?` holds and flagged signs.

**During normal review,** build the app the same way with `suite_source="review"` and add only the signs worth testing.

**Bulk add,** without the UI, from signs you've already reviewed:

```bash
python evals/build_gold.py data/labeled.jsonl --signs evals/samples/sf_random_150.txt --source random_sample
```

## Stage 2: publish a version

In the app, open **Eval suite: review the draft and publish a version**. It shows the draft, its sources and what changed since the last version. Write release notes, then press Publish. Or use the CLI:

```bash
python -m evalkit.suite evals/suites sf --project parking-pipeline --task token_labeling status
python -m evalkit.suite evals/suites sf --project parking-pipeline --task token_labeling diff
python -m evalkit.suite evals/suites sf --project parking-pipeline --task token_labeling publish --notes "..."
```

Publishing writes `vN.jsonl` and pushes the LangFuse dataset `parking-pipeline/token_labeling/sf/vN`. Commit `evals/suites/` to git after publishing.

**v1** is the old `sf_v1`: 32 pattern-biased signs, too few to choose a model on.

## Run models (published versions only)

```bash
python evals/run_experiment.py --model deepseek-ai/DeepSeek-V4.1-Flash --limit 5      # smoke test
python evals/run_experiment.py --model deepseek-ai/DeepSeek-V4.1-Flash                # latest version
python evals/run_experiment.py --model Qwen/Qwen3-235B-A22B --version 2
python evals/run_experiment.py --model qwen2.5:7b --base-url http://localhost:11434/v1 --concurrency 1   # local (Ollama)
```

If a version was pushed, runs use its LangFuse dataset, so runs line up sign by sign. Otherwise they use the local file. `--local` forces the file.

## Compare in LangFuse

Open **Experiments** and select `parking-pipeline/token_labeling/sf/vN`.

- Chart the run scores (`exact_rate`, `span_precision`, `abstain_rate`, `tokens_per_item`) across runs.
- Select two runs to compare sign by sign. Each `exact` score comment lists what went wrong.
- Eval traces use `environment=eval`.

## Reading the numbers

- **exact_rate**: the share of signs where every span is right. This is what auto-approval needs.
- **span_precision**: accuracy when the model commits, with `?` excluded. It corresponds to the gate's ≥98% rule.
- **abstain_rate**: a high value is safe but costs review time.
- **Comparability:** compare only runs with the same `gold` (suite version) and `prompt_version`.
- **Noise:** with 150 signs, one sign is about 0.7 points of exact_rate. Treat gaps under about 5 points as noise.

## Tests

```bash
uv run python -m pytest tests     # scripted model, real LangFuse SDK, no network
```
