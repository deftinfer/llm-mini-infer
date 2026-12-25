"""The repository's paths for the tests and their tools. The standard library only: the image's checks import it with
pytest alone."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data"  # the tests' committed data
# The model fixtures (tokenizers, chat templates, configuration files; no weights) and the chat-template corpora, in
# the git-ignored tests/.fixtures/: uv run tests/scripts/fetch_fixtures.py
FIXTURES = ROOT / "tests" / ".fixtures"
MODELS_DIR = FIXTURES / "models"
# Every tool's default output folder (git-ignored): results/<tool>/
RESULTS = ROOT / "results"


def new_results(*tool: str) -> Path:
    """A new folder for one run of a tool, results/<tool>/<UTC time>-<a few letters>: two runs that start in one second
    get a folder each."""
    parent = RESULTS.joinpath(*tool)
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-", time.gmtime()), dir=parent))
