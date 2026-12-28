"""Command-line entry points for the standalone mode-analysis extension."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from .config import read_json, validate_config


def _command(argv, *, plot):
    parser = argparse.ArgumentParser(description=(
        "Plot a qualified saved lead-mode analysis." if plot else
        "Run a bounded physical lead-mode analysis from one JSON input."))
    if plot:
        parser.add_argument("--input", type=Path, required=True)
        parser.add_argument("--results", type=Path, required=True)
    else:
        parser.add_argument("input", type=Path)
    parser.add_argument("--saved-ifc2", type=Path, help="Override the locator, retaining the JSON hash")
    parser.add_argument("--harmonic-root", type=Path, help="Location of the selected harmonic checkout")
    parser.add_argument("--output-dir", type=Path, required=plot, help="New output directory")
    args = parser.parse_args(argv)
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.dont_write_bytecode = True
    try:
        path = args.input.resolve()
        cfg = read_json(path)
        validate_config(cfg)
        root = (args.harmonic_root or path.parent / cfg["harmonic_root"]).resolve()
        output = args.output_dir or path.parent / cfg["run"]["output_dir"]
        if output.exists() or output.is_symlink():
            raise ValueError(f"Output already exists. Choose a fresh --output-dir ({output}).")
        if plot:
            from .publication import make_publication_figures
            result = make_publication_figures(config_path=path, results=args.results.resolve(),
                                              output=output, harmonic_root=root,
                                              saved_archive_override=args.saved_ifc2)
            print(json.dumps(result, indent=2))
            return 0
        from .runner import run
        result = run(cfg, config_path=path, harmonic_root=root, output=output,
                     saved_archive_override=args.saved_ifc2)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"status": result["status"], "output": str(output.resolve()),
                      "qualified_points": result["summary"]["qualified_points"],
                      "total_points": result["summary"]["total_points"]}, indent=2))
    return 0 if result["status"] == "passed_bounded_analysis" else 2


def main(argv=None):
    return _command(argv, plot=False)


def plot_main(argv=None):
    return _command(argv, plot=True)
