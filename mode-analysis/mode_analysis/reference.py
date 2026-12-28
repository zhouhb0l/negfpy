"""Bind the material workflow to verified NEGFPy Harmonic source snapshots."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

from .adapter import source_identity

# Harmonic 1.0.0 for the original graphene example. The source digest covers
# the sorted mapping of relative paths to SHA256, independent of Git or location.
PYTHON_DIGEST = "271c97cd031fd8680083907e61531427ee20a52609bc255e5409d05dc8d736b3"
PROVENANCE_DIGEST = "0c0f4764938c4473f16550e45f638fb3fb7d15cd3df5ddb6782a6086de5a92c3"


# Harmonic 1.0.1 at the upstream release tag. Keep source and provenance paired.
HARMONIC_101 = (
    "e6ebda636d4e0a87ce90d562de53e9098abe990f5b64f2a32b416fe7f1ec438b",
    "2f45572a69b8757536aafd6758a8ebbe218dbdba5effe780ce9899a0a7866124",
)


def verify_reference(root: Path) -> dict:
    source = root.resolve() / "src"
    if not (source / "negfpy/core/negf.py").is_file():
        raise ValueError("harmonic_root must identify the selected harmonic checkout.")
    identity = source_identity(root)
    manifest = json.dumps(identity["python_sources"], sort_keys=True, separators=(",", ":"))
    pair = (hashlib.sha256(manifest.encode()).hexdigest(), identity["source_provenance_sha256"])
    if pair not in (HARMONIC_101, (PYTHON_DIGEST, PROVENANCE_DIGEST)):
        raise ValueError("Harmonic source differs from the verified 1.0.0 and 1.0.1 references.")
    for name, module in tuple(sys.modules.items()):
        if name == "negfpy" or name.startswith("negfpy."):
            filename = getattr(module, "__file__", None)
            if not filename or not Path(filename).resolve().is_relative_to(source / "negfpy"):
                raise ValueError("A different negfpy implementation is already loaded.")
    if str(source) not in sys.path[:1]:
        sys.path.insert(0, str(source))
    return identity
