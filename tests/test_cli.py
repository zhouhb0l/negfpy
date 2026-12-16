from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


def _run(*arguments: str, cwd: Path):
    return subprocess.run(
        [sys.executable, "-m", "negfpy", *arguments],
        cwd=cwd, capture_output=True, text=True, check=False,
    )


def test_module_command_is_available_outside_source_tree(tmp_path):
    result = _run("--help", cwd=tmp_path)
    assert result.returncode == 0
    assert "INPUT.json" in result.stdout


def test_bad_input_fails_with_actionable_message(tmp_path):
    path = tmp_path / "input.json"
    path.write_text("{invalid", encoding="utf-8")
    result = _run(str(path), cwd=tmp_path)
    assert result.returncode == 1
    assert "negf-harmonic:" in result.stderr
    assert "Traceback" not in result.stderr


def test_template_creation_and_overwrite_protection(tmp_path):
    path = tmp_path / "input.json"
    result = _run("--write-template", str(path), cwd=tmp_path)
    assert result.returncode == 0
    original = path.read_bytes()
    assert json.loads(original)["ifc"]["reader"] in {"qe", "phonopy"}
    second = _run("--write-template", str(path), cwd=tmp_path)
    assert second.returncode != 0
    assert path.read_bytes() == original


def test_template_rejects_a_dangling_symlink(tmp_path):
    target = tmp_path / "absent.json"
    path = tmp_path / "input.json"
    path.symlink_to(target)
    result = _run("--write-template", str(path), cwd=tmp_path)
    assert result.returncode != 0
    assert path.is_symlink()
    assert not target.exists()
