"""Raw sign texts, read from the Hugging Face dataset (or a local parquet/csv file)."""
import pandas as pd

# Pinned so a run can be repeated. Change it on purpose when the dataset is updated.
DATASET = "hf://datasets/lowlow25/eams_parquet@55630bcd7a3260e879b8ae198138c766510658de"
COLUMN, CATEGORY_COLUMN = "legend", "sign_category"
CATEGORIES = ("PARKING", "STREET CLEANING")      # a name also covers its "NAME:..." subtypes


def sign_counts(path=DATASET, column=COLUMN, categories=CATEGORIES, category_column=CATEGORY_COLUMN):
    """Unique sign text -> number of rows it appears on, most common first.
    categories=None or ("all",) reads every row."""
    df = pd.read_csv(path) if str(path).endswith(".csv") else pd.read_parquet(path)
    if column not in df.columns:
        raise SystemExit(f"no column {column!r}; columns are {list(df.columns)}")
    if categories and "all" not in categories:
        if category_column not in df.columns:
            raise SystemExit(f"no column {category_column!r} to filter on; use --category all")
        cat = df[category_column].fillna("")
        df = df[cat.isin(categories) | cat.str.split(":").str[0].isin(categories)]
    texts = df[column].dropna().astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    return texts[texts != ""].value_counts()
