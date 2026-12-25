"""Runs the proofs in catboost/metal/proofs; needs z3-solver, but no GPU."""

import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("z3")


def test_fast_engine_proofs_hold_and_catch_broken_models():
    script = pathlib.Path(__file__).resolve().parents[1] / "proofs" / "prove_fast_engine.py"
    result = subprocess.run([sys.executable, str(script), "--self-test"], capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
