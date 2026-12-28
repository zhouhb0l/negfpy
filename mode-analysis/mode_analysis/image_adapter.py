"""Read an existing complete image IFC2 archive without numerical repairs.

The archive schema fixes force constants in eV/Angstrom², masses in amu,
and lattice rows in Angstrom. Conversion uses the selected harmonic product's
CODATA constants and existing IFC-to-principal-layer builder. No anharmonic
package, potential evaluator, fitting or campaign controller is imported.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np

from .adapter import (HarmonicModel, _complete_grouping, pin_inputs,
                      source_identity, validate_adapter_controls, verify_inputs)


AMU_KG = 1.66053906660e-27
ANGSTROM_M = 1e-10
SCHEMA = "negfpy.material-test-ifc2.v1"


def _metadata_json(text) -> dict:
    from .config import parse_json
    if not isinstance(text, (str, bytes)):
        raise ValueError("Saved IFC2 metadata must be a JSON string.")
    result = parse_json(text)
    if not isinstance(result, dict):
        raise ValueError("Saved IFC2 metadata must be a JSON object.")
    return result


def _declared_units(handle) -> None:
    """Reject declarations contradicting the fixed archive schema's SI units."""
    def canonical(text):
        if isinstance(text, bytes):
            text = text.decode("utf-8")
        if not isinstance(text, str):
            raise ValueError("Saved IFC2 unit declarations must be strings.")
        return (text.lower().replace("å", "angstrom").replace("²", "2")
                .replace("^", "").replace(" ", ""))

    specifications = (
        (handle["blocks_ev_A2"].attrs, ("unit", "units"), {"ev/angstrom2", "ev/a2"}),
        (handle["masses_amu"].attrs, ("unit", "units"), {"amu", "u", "da"}),
        (handle["cell_rows_angstrom"].attrs, ("unit", "units"), {"angstrom", "a"}),
        (handle["fractional_positions"].attrs, ("unit", "units"), {"fractional", "dimensionless", "1"}),
        (handle.attrs, ("force_constant_units", "force_constants_units"), {"ev/angstrom2", "ev/a2"}),
        (handle.attrs, ("mass_units",), {"amu", "u", "da"}),
        (handle.attrs, ("length_units",), {"angstrom", "a"}),
    )
    for attributes, names, accepted in specifications:
        for name in names:
            if name in attributes and canonical(attributes[name]) not in accepted:
                raise ValueError("Saved IFC2 unit declaration contradicts its schema: " + name)


def read_image_archive(path: Path, *, expected_sha256: str | None = None,
                       max_bytes: int = 128 * 1024**2) -> dict:
    """Read only required image arrays; external or virtual storage is rejected."""
    import h5py

    path = Path(path).expanduser().resolve()
    if (isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0):
        raise ValueError("Saved image IFC2 max_bytes must be a positive integer.")
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256) is None:
            raise ValueError("Expected saved IFC2 SHA256 must contain 64 hexadecimal characters.")
        expected_sha256 = expected_sha256.lower()
    if path.stat().st_size > max_bytes:
        raise ValueError("Saved image IFC2 file exceeds the bounded read budget.")
    receipts = pin_inputs({"saved_image_ifc2": path})
    digest = receipts["saved_image_ifc2"][0]
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Saved image IFC2 SHA256 differs from the explicit input hash.")
    names = ("images", "blocks_ev_A2", "cell_rows_angstrom",
             "fractional_positions", "symbols", "masses_amu")
    with h5py.File(path, "r") as handle:
        schema = handle.attrs.get("schema")
        schema = schema.decode() if isinstance(schema, bytes) else schema
        complete = handle.attrs.get("complete", False)
        if schema != SCHEMA or not isinstance(complete, (bool, np.bool_)) or not complete:
            raise ValueError("Saved image IFC2 schema or complete flag is invalid.")
        for name in names:
            if name not in handle or not isinstance(handle.get(name, getlink=True), h5py.HardLink):
                raise ValueError("Saved IFC2 requires internal datasets: " + name)
            dataset = handle[name]
            if not isinstance(dataset, h5py.Dataset) or dataset.is_virtual or dataset.external:
                raise ValueError("External or virtual IFC2 storage is unsupported: " + name)
        images, blocks, masses = handle["images"], handle["blocks_ev_A2"], handle["masses_amu"]
        if images.ndim != 2 or images.shape[1] != 3 or images.dtype.kind not in "iu":
            raise ValueError("Image labels must be an integer (n_images,3) array.")
        if masses.ndim != 1 or len(masses) < 1 or masses.dtype.kind not in "fiu":
            raise ValueError("One numeric mass per primitive atom is required.")
        natom = len(masses)
        if blocks.shape != (len(images), 3*natom, 3*natom) or blocks.dtype.kind not in "fiu":
            raise ValueError("Image force-constant blocks do not match the Cartesian mass basis.")
        if (handle["cell_rows_angstrom"].shape != (3, 3)
                or handle["fractional_positions"].shape != (natom, 3)
                or handle["symbols"].shape != (natom,)
                or handle["cell_rows_angstrom"].dtype.kind not in "fiu"
                or handle["fractional_positions"].dtype.kind not in "fiu"
                or h5py.check_string_dtype(handle["symbols"].dtype) is None):
            raise ValueError("Saved IFC2 crystal arrays have inconsistent dimensions.")
        _declared_units(handle)
        if sum(handle[name].size * handle[name].dtype.itemsize for name in names) > max_bytes:
            raise ValueError("Saved image IFC2 numeric payload exceeds the bounded read budget.")
        metadata = _metadata_json(handle.attrs.get("metadata_json", "{}"))
        if metadata.get("passed") is not True or metadata.get("complete") is not True:
            raise ValueError("Saved image IFC2 must retain its completed derivative qualification.")
        for name in ("ifc_support_cropped", "ASR_or_PSD_repair", "model_fitting"):
            if name in metadata and metadata[name] is not False:
                raise ValueError("Saved IFC2 qualification contradicts the complete unmodified derivative contract: " + name)
        if ("explicit_reciprocal_average" in metadata
                and not isinstance(metadata["explicit_reciprocal_average"], bool)):
            raise ValueError("Original IFC2 reciprocal-averaging metadata must be boolean.")
        data = {name: handle[name][:] for name in names if name != "symbols"}
        data["symbols"] = tuple(str(s) for s in handle["symbols"].asstr()[:])
    verify_inputs({"saved_image_ifc2": path}, receipts)
    for name in names:
        if name not in ("images", "symbols") and not np.isfinite(data[name]).all():
            raise ValueError("Nonfinite saved image IFC2 data: " + name)
    if np.any(data["masses_amu"] <= 0) or abs(np.linalg.det(data["cell_rows_angstrom"])) < 1e-12:
        raise ValueError("Saved IFC2 has invalid masses or lattice rows.")
    if any(re.fullmatch(r"[A-Z][a-z]?", symbol) is None for symbol in data["symbols"]):
        raise ValueError("Saved IFC2 symbols must be nonempty element labels.")
    labels = [tuple(int(v) for v in image) for image in data["images"]]
    if not labels or len(set(labels)) != len(labels) or (0, 0, 0) not in labels:
        raise ValueError("Saved IFC2 image labels must be unique and contain the onsite image.")
    image_map = dict(zip(labels, data["blocks_ev_A2"], strict=True))
    maximum, magnitude = 0.0, 0.0
    for label, block in image_map.items():
        opposite = tuple(-v for v in label)
        if opposite not in image_map:
            raise ValueError("Saved IFC2 is missing a reciprocal image: " + str(label))
        maximum = max(maximum, float(np.max(np.abs(block - image_map[opposite].T))))
        magnitude = max(magnitude, float(np.max(np.abs(block))))
    if maximum > 1e-10 + 1e-9 * magnitude:
        raise ValueError("Saved IFC2 violates the existing image reciprocity guard; no repair is applied.")
    data.update(sha256=digest, metadata=metadata,
                image_reciprocity_maximum=maximum,
                image_reciprocity_scale=magnitude)
    return data


def load_image_model(root: Path, archive: Path, config: dict, *,
                     expected_sha256: str | None = None) -> HarmonicModel:
    """Build a harmonic-only model from archived explicit image derivatives.

    ``config`` uses the existing ``model``, ``omega`` and ``kmesh`` sections.
    Every input image is retained. Principal-layer enlargement follows its
    complete longitudinal range, with no minimum-image folding or range cut.
    """
    from negfpy.modeling import BuildConfig
    from negfpy.modeling.schema import IFCData, IFCTerm
    from negfpy.modeling.units import BOHR_M, EV_J, QE_RY_MASS_UNIT_KG, RYDBERG_J
    from negfpy.modeling.builders import build_material_kspace_params
    from negfpy.modeling.validators import audit_ifc_data
    from negfpy.models import material_kspace_device, material_kspace_lead
    from negfpy.workflows import ifc_bulk as w
    from .config import validate_model_settings

    root, archive = Path(root), Path(archive).expanduser().resolve()
    cfg = json.loads(json.dumps(config))
    validate_model_settings(cfg)
    validate_adapter_controls(cfg)
    data = read_image_archive(archive, expected_sha256=expected_sha256)
    mcfg = cfg.get("model", {})
    if (mcfg.get("onsite_pinning", 0) != 0
            or mcfg.get("mass_mode", "ifc") != "ifc"
            or mcfg.get("drop_nyquist_transverse", False)
            or any(mcfg.get(k, False) for k in
                   ("infer_fc01_from_negative_dx", "enforce_hermitian_fc00", "nyquist_split_half"))):
        raise ValueError("Saved image mode analysis preserves raw masses and operators; numerical model corrections are unsupported.")
    fc_factor = float(EV_J / RYDBERG_J) * (BOHR_M / ANGSTROM_M)**2
    mass_factor = AMU_KG / QE_RY_MASS_UNIT_KG
    terms = tuple(IFCTerm(int(label[0]), int(label[1]), int(label[2]),
                          np.asarray(block, dtype=float) * fc_factor)
                  for label, block in zip(data["images"], data["blocks_ev_A2"], strict=True))
    converted_masses = np.asarray(data["masses_amu"], dtype=float) * mass_factor
    if not np.isfinite(converted_masses).all() or any(not np.isfinite(term.block).all() for term in terms):
        raise ValueError("Saved IFC2 unit conversion produced a nonfinite numerical input.")
    raw = IFCData(
        masses=converted_masses,
        dof_per_atom=3, terms=terms, units="sqrt(Ry/(2*me*bohr^2))",
        metadata={"source_format": "saved_image_ifc2", "complete_explicit_images": True,
                  "lattice_vectors_unit": "angstrom", "force_constant_scale_to_qe": fc_factor,
                  "mass_scale_to_qe": mass_factor,
                  "term_generation": "original_explicit_image_labels_no_folding"},
        lattice_vectors=np.asarray(data["cell_rows_angstrom"], dtype=float),
        atom_positions=np.asarray(data["fractional_positions"], dtype=float),
        atom_symbols=data["symbols"],
    )
    oriented = w._reorient_ifc_for_transport_direction(
        raw, direction=int(mcfg.get("transport_direction", 1)))
    n_layers = mcfg.get("n_layers", 3)
    _complete_grouping(oriented, mcfg, n_layers)
    build = BuildConfig(
        onsite_pinning=0.0, principal_layer_size=mcfg.get("principal_layer_size"),
        auto_principal_layer_enlargement=True, infer_fc01_from_negative_dx=False,
        enforce_hermitian_fc00=False, nyquist_split_half=False, dtype="complex128",
    )
    params = build_material_kspace_params(oriented, config=build)
    # These explicit image terms already use the ordinary row-cell -> column-
    # cell convention. Direct providers avoid the historical text-IFC interface
    # transpose remapping used by the original Phonopy bulk runner.
    left = material_kspace_lead(params)
    right = material_kspace_lead(params)
    device = material_kspace_device(n_layers, params)

    def coupling_left(q):
        return left.blocks(q)[2]

    def coupling_right(q):
        return right.blocks(q)[1]

    raw_audit, mapped_audit = audit_ifc_data(raw), audit_ifc_data(oriented)
    operator = w._audit_material_kspace_operator(oriented, params, device)
    frequencies, grid = w._build_omega_grid(cfg, oriented)
    metadata = data["metadata"]
    qualification = {key: metadata.get(key) for key in (
        "schema", "complete", "passed", "material", "source", "potential_sha256",
        "raw_image_reciprocity", "explicit_reciprocal_average", "acoustic_sum_max_eV_A2",
        "ifc_support_cropped", "ASR_or_PSD_repair", "model_fitting")}
    provenance = {
        "inputs": {"saved_image_ifc2": {"filename": archive.name, "sha256": data["sha256"]}},
        "harmonic_source": source_identity(root), "frequency_grid": grid,
        "model_mapping": {"source_schema": SCHEMA, "all_images_retained": True,
                          "input_image_count": len(terms), "minimum_image_folding": False,
                          "new_symmetrization_or_repair": False,
                          "force_constant_scale_to_qe": fc_factor,
                          "mass_scale_to_qe": mass_factor,
                          "selected_archive_qualification": qualification},
    }
    return HarmonicModel(
        params=params, device=device, left=left, right=right,
        coupling_left=coupling_left, coupling_right=coupling_right,
        frequencies=frequencies, kmesh=w._prepare_kmesh(cfg),
        lattice_angstrom=np.asarray(oriented.lattice_vectors),
        primitive_atoms=len(oriented.masses),
        principal_cells=len(params.masses) // len(oriented.masses),
        provenance=provenance,
        audits={"raw_ifc_passed": bool(raw_audit.passed),
                "raw_ifc_errors": list(raw_audit.errors),
                "mapped_ifc_passed": bool(mapped_audit.passed),
                "mapped_ifc_errors": list(mapped_audit.errors), "operator": operator,
                "archive_image_reciprocity_maximum": data["image_reciprocity_maximum"]},
        original_config=cfg, input_paths={"saved_image_ifc2": archive},
    )
