import contextlib
import io

import pytest

from machine_learning.__main__ import main
from machine_learning.data import load_dataset


@pytest.fixture(scope="session")
def ds():
    return load_dataset()


@pytest.fixture(scope="session")
def run(tmp_path_factory):
    """One full pipeline run: (results folder, printed text)."""
    out = tmp_path_factory.mktemp("results")
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        assert main(["--results-dir", str(out)]) == 0
    return out, text.getvalue()
