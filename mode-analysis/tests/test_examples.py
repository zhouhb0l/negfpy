"""Smoke checks for the checkout guide and its two small example datasets."""

import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from mode_analysis import reference
from mode_analysis.config import read_json, validate_config

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_quickstart_works_outside_source_and_refuses_overwrite(tmp_path, pytestconfig):
    out = tmp_path / "example output"
    root = pytestconfig.getoption("--harmonic-root").resolve()
    args = [
        sys.executable,
        "-B",
        "-W",
        "error",
        str(EXAMPLES / "quickstart.py"),
        "--harmonic-root",
        str(root),
        "--output-dir",
        str(out),
    ]
    run = subprocess.run(args, cwd=tmp_path, text=True, capture_output=True)
    assert run.returncode == 0, run.stderr
    assert "0.581134 nW/K" in run.stdout
    assert "Solver matched the analytic matrices" in run.stdout
    for path in ["by_frequency.png", "conversion/mode_conversion.png"]:
        assert (out / path).read_bytes().startswith(b"\x89PNG")
    target = out / "ranked_samples.csv"
    original = target.read_bytes()
    with target.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 64
    assert float(rows[0]["frequency_cm1"]) == pytest.approx(212.5)
    g = np.array([float(row["contribution_W_per_K"]) for row in rows])
    assert (np.diff(g) <= 0).all()
    assert g.sum() == pytest.approx(5.811338795800661e-10, rel=1e-9, abs=0)
    repeat = subprocess.run(args, cwd=tmp_path, text=True, capture_output=True)
    assert repeat.returncode == 2 and "already exists" in repeat.stderr
    assert target.read_bytes() == original


def test_config_and_reference_provenance_must_match(pytestconfig, monkeypatch):
    validate_config(read_json(EXAMPLES / "graphene-input.json"))
    root = pytestconfig.getoption("--harmonic-root").resolve()
    identity = reference.verify_reference(root)
    version = json.loads((root / "SOURCE_PROVENANCE.json").read_text())["version"]
    other = (
        reference.PROVENANCE_DIGEST if version == "1.0.1" else reference.HARMONIC_101[1]
    )
    monkeypatch.setattr(
        reference,
        "source_identity",
        lambda _: {
            **identity,
            "source_provenance_sha256": other,
        },
    )
    with pytest.raises(ValueError, match="differs"):
        reference.verify_reference(root)
