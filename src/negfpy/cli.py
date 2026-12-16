"""Command-line interface for harmonic phonon transport."""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

from .workflows import run_ifc_bulk, write_input_template


def main(argv: list[str] | None = None) -> int:
    """Run one calculation described by a JSON input file."""
    parser = argparse.ArgumentParser(
        prog="negf-harmonic",
        description="Harmonic phonon NEGF from one JSON input file.",
    )
    parser.add_argument("input_file", nargs="?", type=Path, metavar="INPUT.json")
    parser.add_argument(
        "--input", dest="input_option", type=Path,
        help="JSON input file (alternative to the positional argument).",
    )
    parser.add_argument(
        "--write-template", type=Path, metavar="INPUT.json",
        help="Write a JSON input template and exit.",
    )
    try:
        package_version = version("negfpy-harmonic")
    except PackageNotFoundError:
        package_version = "1.0.1"
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {package_version}"
    )
    args = parser.parse_args(argv)
    if args.input_file is not None and args.input_option is not None:
        parser.error("provide the input file once")
    input_file = args.input_file or args.input_option
    if args.write_template is not None:
        if input_file is not None:
            parser.error("--write-template cannot be combined with a calculation input")
        try:
            if args.write_template.exists() or args.write_template.is_symlink():
                parser.error(f"template destination already exists: {args.write_template}")
            output = write_input_template(args.write_template)
        except (OSError, ValueError) as exc:
            print(f"negf-harmonic: {exc}", file=sys.stderr)
            return 1
        print(f"Input template: {output}")
        return 0
    if input_file is None:
        parser.error("provide INPUT.json or --write-template INPUT.json")
    try:
        report = run_ifc_bulk(input_file)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"negf-harmonic: {exc}", file=sys.stderr)
        return 1
    print(f"Completed: {report['run']['name']}")
    print(f"Calculation: {report['run']['calculation']}")
    print(f"Elapsed: {report['run']['runtime_seconds']:.3f} s")
    for name, path in report["outputs"].items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
