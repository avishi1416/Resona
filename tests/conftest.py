"""Shared test setup: point Resona at a temporary folder with fake audio, in FAST_DEBUG mode.

The environment variables must be set before resona.config is imported.
"""
import os
import tempfile
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="resona_test_"))
os.environ["RESONA_WORK"] = str(_TMP / "work")
os.environ["RESONA_INPUT"] = str(_TMP / "input")
os.environ["RESONA_FAST_DEBUG"] = "1"


@pytest.fixture(scope="session")
def built_data():
    """Fake wavs -> Stage 1 arrays, built once for the whole test session."""
    from resona import config as C, data
    data.make_fake_dataset(C.INPUT)
    split = data.build(C.INPUT, C.DATA)
    return C.DATA, split
