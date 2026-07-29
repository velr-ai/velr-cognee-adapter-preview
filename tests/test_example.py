import subprocess
import sys

import pytest

pytest.importorskip("velr")


def test_getting_started_example_runs():
    result = subprocess.run(
        [sys.executable, "examples/example.py"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Velr node: Velr (Database)" in result.stdout
    assert "Cognee -> Velr edge exists: True" in result.stdout
    assert "Vector search hit: velr-doc" in result.stdout
    assert "BM25/full-text hit: velr-doc" in result.stdout
