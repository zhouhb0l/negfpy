"""Utility transforms for IFC datasets."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from .schema import IFCData, IFCTerm


def has_phonopy_images(metadata: Mapping[str, Any] | None) -> bool:
    """Distinguish explicit pair images from a signed FFT grid, even at equal size."""
    return (
        isinstance(metadata, Mapping)
        and metadata.get("term_generation") == "phonopy_shortest_vectors"
    )


def phonopy_hermitian_part(ifc: IFCData) -> tuple[IFCData, dict[str, Any]]:
    """Take the Hermitian part of D(q) before principal-layer grouping.

    A Fourier coefficient at R pairs with the adjoint at -R, including
    across a layer boundary. Pairing before grouping makes the result
    independent of the chosen layer thickness. Keep the input immutable.
    """
    blocks = {(t.dx, t.dy, t.dz): np.asarray(t.block) for t in ifc.terms}
    if len(blocks) != len(ifc.terms):
        raise ValueError("Duplicate shortest-image IFC translations.")
    terms = []
    change_sq = norm_sq = max_change = 0.0
    for (x, y, z), block in blocks.items():
        partner = blocks.get((-x, -y, -z))
        if partner is None:
            raise ValueError(f"Missing reciprocal shortest-image translation for {(x, y, z)}.")
        paired = 0.5 * (block + partner.conj().T)
        delta = paired - block
        change_sq += float(np.vdot(delta, delta).real)
        norm_sq += float(np.vdot(block, block).real)
        max_change = max(max_change, float(np.max(np.abs(delta))))
        terms.append(IFCTerm(x, y, z, paired))
    relative_change = float(np.sqrt(change_sq / norm_sq)) if norm_sq else 0.0
    if max_change:
        warnings.warn(
            "For Phonopy shortest images, enforce_hermitian_fc00=True takes the "
            "Hermitian part of the full dynamical matrix, including interlayer "
            f"couplings (relative IFC change {relative_change:.3g}). Set it to "
            "false to keep raw coefficients.",
            UserWarning,
            stacklevel=2,
        )
    return replace(ifc, terms=tuple(terms)), {
        "method": "phonopy_paired_translations",
        "relative_frobenius_change": relative_change,
        "maximum_absolute_change": max_change,
    }


def enforce_translational_asr_on_self_term(ifc: IFCData) -> tuple[IFCData, float]:
    """Enforce translational ASR by correcting only the R=(0,0,0) IFC block.

    Returns:
        (corrected_ifc, max_residual_before_correction)
    """

    ndof = len(ifc.masses) * ifc.dof_per_atom
    terms = list(ifc.terms)
    phi_sum = np.zeros((ndof, ndof), dtype=np.complex128)
    r0_idx: int | None = None
    for idx, term in enumerate(terms):
        block = np.asarray(term.block, dtype=np.complex128)
        phi_sum += block
        if term.dx == 0 and term.dy == 0 and term.dz == 0:
            r0_idx = idx
    if r0_idx is None:
        raise ValueError("Missing IFC term at translation (0,0,0); cannot enforce ASR.")

    residual = np.zeros((ndof, ifc.dof_per_atom), dtype=np.complex128)
    for beta in range(ifc.dof_per_atom):
        cols = np.arange(beta, ndof, ifc.dof_per_atom)
        residual[:, beta] = np.sum(phi_sum[:, cols], axis=1)
    residual_max = float(np.max(np.abs(residual)))

    corrected = np.asarray(terms[r0_idx].block, dtype=np.complex128).copy()
    for row in range(ndof):
        atom_i = row // ifc.dof_per_atom
        for beta in range(ifc.dof_per_atom):
            col = atom_i * ifc.dof_per_atom + beta
            corrected[row, col] -= residual[row, beta]
    corrected = 0.5 * (corrected + corrected.conj().T)
    terms[r0_idx] = IFCTerm(dx=0, dy=0, dz=0, block=corrected)

    metadata = dict(ifc.metadata)
    metadata["asr_enforced"] = True
    return (
        IFCData(
            masses=np.asarray(ifc.masses, dtype=float),
            dof_per_atom=ifc.dof_per_atom,
            terms=tuple(terms),
            units=ifc.units,
            metadata=metadata,
            lattice_vectors=ifc.lattice_vectors,
            atom_positions=ifc.atom_positions,
            atom_symbols=ifc.atom_symbols,
            index_convention=ifc.index_convention,
        ),
        residual_max,
    )
