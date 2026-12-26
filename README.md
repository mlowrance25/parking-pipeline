# parking-pipeline

Turns curb sign text into structured rules in stages. Each stage reads the previous stage's file.

| Stage | Code | Reads | Writes | LLM? |
|---|---|---|---|---|
| 1. Label | `pipeline/label_app.py` (Colab) | raw signs | `labeled.jsonl` | yes, reviewed |
| 2. Decompose | `pipeline/decompose.py` | `labeled.jsonl` + `vocab/<city>.json` | `values.jsonl` | no |
| 3. Compose | (next) | `values.jsonl` | `rules.jsonl` | no |
| 4. Translate | (later) | `rules.jsonl` | CDS | no |

## Decompose

```bash
python -m pipeline.decompose data/labeled.jsonl --vocab vocab/sf.json --out output/decomposed_v2.jsonl
```

- Value tokens (times, days, durations, prices, permit codes) are parsed by universal rules in code.
- City terms (RS, S, E, and some UE/C) are looked up in `vocab/<city>.json`. That file is data you
  review, not code. `null` means "seen but not defined yet".
- Anything that can't be parsed or looked up becomes a hold in `values.jsonl` and in the report.
- `--add-missing-vocab` lists every unmapped term in the vocab file as `null`, ready to fill in.

## While you review

- Meanings you enter for city terms are saved to `vocab/sf.json`, which decompose reads.
- Token types you add are saved to `config/tokens.json`; resolved recurring holds go to
  `config/resolutions.jsonl`.
- **Save + add to eval suite** adds a sign to the gold draft.

## Evals

Gold suites and model experiments are described in [evals/README.md](evals/README.md).

## Tests

```bash
uv run python -m pytest tests
```

## Run locally

Needs [uv](https://docs.astral.sh/uv/) and a Hugging Face token (`hf auth login`, or `HF_TOKEN=...` in `.env`).
`run_label_app.py` loads `.env`, which is gitignored.

```bash
uv run run_label_app.py                 # parking signs from the Hugging Face dataset
uv run run_label_app.py my_signs.txt    # your own signs, one per line
uv run run_label_app.py evals/samples/sf_random_150.txt --source random_sample --reviewer you
```

Then open http://127.0.0.1:7860. Both of these are outputs: reviews are saved to
`data/feedback.jsonl`, and Export merges into `data/labeled.jsonl`, keeping earlier labels for signs
not in the current input.

### Arguments

| Command | Argument | Default | Meaning |
|---|---|---|---|
| `run_label_app.py` | signs file (positional) | the pinned dataset | dataset path (`hf://`, `.parquet`, `.csv`), or a `.txt` / `.jsonl` file |
| | `--category` | `PARKING`, `STREET CLEANING` | dataset categories to keep (repeatable, or `all`) |
| | `--model` | `deepseek-ai/DeepSeek-V4.1-Flash` | Hugging Face model used for labeling |
| | `--source` | `review` | recorded on items added to the eval suite (`review` or `random_sample`) |
| | `--reviewer` | `unknown` | your name on saved reviews |
| `pipeline.decompose` | labeled file (positional) | required | stage 1 output |
| | `--vocab` | required | city vocabulary file |
| | `--out` | none | where to write the results |
| | `--add-missing-vocab` | off | adds unmapped terms to the vocab file as `null` |

### PyCharm Run / Debug

Pick `label_app` or `decompose` in the run menu, then press Run or Debug. To change arguments,
open **Run > Edit Configurations** and edit **Script parameters**.

The configurations are in `.idea/runConfigurations/` and use `.venv`, so run `uv sync` first
on a fresh checkout. `.idea/` is gitignored, so on another machine create them with:

| Name | Run | Script parameters | Working directory |
|---|---|---|---|
| `label_app` | script `run_label_app.py` | none | project root |
| `decompose` | module `pipeline.decompose` | `data/labeled.jsonl --vocab vocab/sf.json --out output/decomposed_v2.jsonl --add-missing-vocab` | project root |
