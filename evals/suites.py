"""The project's eval suites. Suites live in evals/suites/<name>/ (git is the source of truth)."""
from pathlib import Path

from evalkit.suite import Suite

ROOT = Path(__file__).parent / "suites"
PROJECT, TASK = "parking-pipeline", "token_labeling"


def get_suite(name="sf"):
    return Suite(ROOT, name, PROJECT, TASK)
