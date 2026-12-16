"""Builder configuration for IFC-to-model conversion."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BuildConfig:
    """Config knobs for model assembly from IFC data.

    With Phonopy shortest images, enforce_hermitian_fc00 selects the Hermitian
    part of the complete D(q) before grouping. False keeps raw coefficients.
    Signed-grid inference and splitting are inapplicable to these images.
    """

    onsite_pinning: float = 0.0
    principal_layer_size: int | None = None
    auto_principal_layer_enlargement: bool = True
    infer_fc01_from_negative_dx: bool = True
    enforce_hermitian_fc00: bool = True
    nyquist_split_half: bool = False
    dtype: str = "complex128"
