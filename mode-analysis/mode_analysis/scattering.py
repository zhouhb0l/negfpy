"""Physical lead-mode scattering with independent selected-NEGF comparison.

Physical probabilities are calculated by real-frequency wave-function matching
with complete outgoing lead subspaces.  The selected harmonic implementation
provides an independent fixed-eta Caroli reference; its operator, contacts and
surface Green-function method are not replaced or modified.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.sparse import bmat, csc_matrix, eye
from scipy.sparse.linalg import splu

from negfpy.core import negf as _negf

from .modes import LeadModes, lead_modes


def _matrix_norm(a: np.ndarray) -> float:
    return float(np.linalg.norm(a, ord=2))


def _contact_embedding(coupling: np.ndarray, indices: np.ndarray, dimension: int) -> csc_matrix:
    nlead = coupling.shape[1]
    return csc_matrix(
        (coupling.ravel(), (np.repeat(indices, nlead), np.tile(np.arange(nlead), len(indices)))),
        shape=(dimension, nlead),
    )


def _records(modes: LeadModes, direction: int, orientation: int) -> list[dict[str, Any]]:
    return [m.record(orientation=orientation) for m in modes.propagating if m.direction == direction]


def _check_contact_index_type(indices) -> None:
    """Do not silently truncate a malformed support before the source helper."""
    if indices is not None and not isinstance(indices, slice):
        if np.asarray(indices).dtype.kind not in "iu":
            raise ValueError("Contact indices must contain integers; truncation is unsupported.")


def _caroli_reference(
    *, omega, device, lead_left, lead_right, eta, eta_device, kpar,
    device_to_lead_left, device_to_lead_right, contact_left_indices,
    contact_right_indices, surface_gf_method, omega_scale,
) -> dict[str, Any]:
    """Evaluate the unchanged selected core operator and both contact traces."""
    matrix, sigma_l, sigma_r, idx_l, idx_r = _negf._build_system_matrix_and_contact_sigmas(
        omega=omega, device=device, lead_left=lead_left, lead_right=lead_right,
        eta=eta, eta_device=eta_device, kpar=kpar,
        device_to_lead_left=device_to_lead_left,
        device_to_lead_right=device_to_lead_right,
        contact_left_indices=contact_left_indices,
        contact_right_indices=contact_right_indices,
        surface_gf_method=surface_gf_method, omega_scale=omega_scale,
    )
    gamma_l, gamma_r = _negf._broadening(sigma_l), _negf._broadening(sigma_r)
    rhs = np.zeros((matrix.shape[0], len(idx_l) + len(idx_r)), dtype=complex)
    rhs[idx_l, np.arange(len(idx_l))] = 1.0
    rhs[idx_r, len(idx_l) + np.arange(len(idx_r))] = 1.0
    columns = splu(matrix).solve(rhs)
    grl = columns[idx_r, :len(idx_l)]
    glr = columns[idx_l, len(idx_l):]
    tlr = np.trace(gamma_r @ grl @ gamma_l @ grl.conj().T)
    trl = np.trace(gamma_l @ glr @ gamma_r @ glr.conj().T)
    eig_l, eig_r = np.linalg.eigvalsh(gamma_l), np.linalg.eigvalsh(gamma_r)
    gamma_scale = max(_matrix_norm(gamma_l), _matrix_norm(gamma_r), np.finfo(float).tiny)
    return {
        "eta_lead": float(eta),
        "eta_device": float(0.0 if eta_device is None else eta_device),
        "surface_gf_method": surface_gf_method,
        "omega_scale": omega_scale,
        "total_left_to_right": float(tlr.real),
        "total_right_to_left": float(trl.real),
        "trace_imaginary_left_to_right": float(tlr.imag),
        "trace_imaginary_right_to_left": float(trl.imag),
        "minimum_gamma_left_eigenvalue": float(eig_l[0]),
        "minimum_gamma_right_eigenvalue": float(eig_r[0]),
        "gamma_scale": gamma_scale,
        "passivity_relative_violation": max(0.0, -float(eig_l[0]), -float(eig_r[0])) / gamma_scale,
        "finite_eta_contact_channels_are_not_physical_bloch_modes": True,
    }


def analyze_point(
    omega: float,
    device,
    lead_left,
    lead_right,
    eta: float = 1e-8,
    *,
    eta_device: float | None = None,
    kpar=None,
    device_to_lead_left=None,
    device_to_lead_right=None,
    contact_left_indices=None,
    contact_right_indices=None,
    surface_gf_method: str = "generalized_eigen_svd",
    omega_scale: float | None = None,
    unit_circle_tol: float = 1e-7,
    degeneracy_tol: float = 1e-7,
    flux_rtol: float = 1e-9,
    residual_tol: float = 1e-7,
    flux_balance_tol: float = 5e-6,
) -> dict[str, Any]:
    """Analyze both physical incidence directions at one frequency and q.

    Array convention is ``t_lr[outgoing right, incoming left]`` and the reverse
    for ``t_rl``.  Reflections use physical outgoing/incoming Bloch bases on the
    same side.  Mode vectors retain mass-weighted cell norm one; scattering
    amplitudes use a separate common bond-flux normalization.  Lead eta is used
    only in the independent existing-core Caroli comparison, not to label
    exponentially damped finite-eta solutions as physical propagating channels.

    Device eta follows the selected implementation: None means exactly zero.
    Explicit nonzero device eta is retained and reported as absorption.
    Failure returns ``valid=False`` and None probabilities/totals, never a
    fabricated accepted zero transmission.
    """
    omega, eta = float(omega), float(eta)
    eta_dev = 0.0 if eta_device is None else float(eta_device)
    if not np.isfinite(omega) or omega < 0 or not np.isfinite(eta) or eta <= 0:
        raise ValueError("Finite nonnegative omega and strictly positive lead eta are required.")
    if not np.isfinite(eta_dev) or eta_dev < 0:
        raise ValueError("eta_device must be finite and nonnegative.")
    if omega_scale is not None and (not np.isfinite(omega_scale) or omega_scale <= 0):
        raise ValueError("omega_scale must be positive and finite.")
    if not np.isfinite(flux_balance_tol) or flux_balance_tol <= 0:
        raise ValueError("flux_balance_tol must be finite and positive.")
    dev = _negf._resolve_device(device, kpar)
    if not all(np.all(np.isfinite(block)) for block in
               (*dev.onsite_blocks, *dev.coupling_blocks)):
        raise ValueError("Device dynamical blocks must be finite.")
    omega_squared = omega * omega
    device_frequency = complex(omega, eta_dev) * complex(omega, eta_dev)
    if not np.isfinite(omega_squared) or not np.isfinite(device_frequency):
        raise ValueError("Frequency squared and device frequency must be representable and finite.")
    left = _negf._resolve_lead_blocks(lead_left, kpar)
    right = _negf._resolve_lead_blocks(lead_right, kpar)
    vl = _negf._resolve_device_to_lead_coupling(device_to_lead_left, kpar=kpar)
    vr = _negf._resolve_device_to_lead_coupling(device_to_lead_right, kpar=kpar)
    dl10 = left.d01.conj().T if left.d10 is None else left.d10
    dr10 = right.d01.conj().T if right.d10 is None else right.d10
    vl = np.asarray(dl10 if vl is None else vl, dtype=complex)
    vr = np.asarray(right.d01 if vr is None else vr, dtype=complex)
    dim = dev.n_layers * dev.dof_per_layer
    if vl.ndim != 2 or vr.ndim != 2 or vl.shape[1] != len(left.d00) or vr.shape[1] != len(right.d00):
        raise ValueError("Device-to-lead contacts must have device-support rows and lead-dimension columns.")
    if not np.all(np.isfinite(vl)) or not np.all(np.isfinite(vr)):
        raise ValueError("Contact couplings must be finite.")
    _check_contact_index_type(contact_left_indices)
    _check_contact_index_type(contact_right_indices)
    il = _negf._normalize_contact_indices(contact_left_indices, dim=dim, default=np.arange(vl.shape[0]))
    ir = _negf._normalize_contact_indices(contact_right_indices, dim=dim, default=np.arange(dim-vr.shape[0], dim))
    if len(il) != vl.shape[0] or len(ir) != vr.shape[0]:
        raise ValueError("Contact index counts must equal coupling row counts.")
    diagnostics: dict[str, Any] = {
        "method": "real-frequency-wave-function-matching",
        "physical_lead_frequency": omega,
        "physical_lead_eta": 0.0,
        "device_eta": eta_dev,
        "probabilities_are_flux_normalized": True,
        "fixed_eta_caroli_is_independent_reference": True,
        "flux_balance_tolerance": flux_balance_tol,
        "residual_tolerance": residual_tol,
    }
    result: dict[str, Any] = {
        "valid": False, "omega": omega, "kpar": kpar,
        "left": {"incoming": [], "outgoing": []},
        "right": {"incoming": [], "outgoing": []},
        "diagnostics": diagnostics,
    }
    for name in ("t_lr", "t_rl", "r_ll", "r_rr", "probability_lr", "probability_rl",
                 "probability_ll", "probability_rr", "probabilities_left_to_right",
                 "probabilities_right_to_left", "reflection_left", "reflection_right",
                 "tau_left", "tau_right", "total_lr", "total_rl"):
        result[name] = None

    def fail(code: str, detail: str) -> dict[str, Any]:
        diagnostics.update(failure_code=code, failure_detail=detail)
        return result

    mode_options = dict(unit_circle_tol=unit_circle_tol, degeneracy_tol=degeneracy_tol,
                        flux_rtol=flux_rtol, residual_tol=residual_tol)
    # Local coordinates increase outwards on each side.  Only the left hopping
    # orientation is exchanged, exactly as in the selected contact construction.
    ml = lead_modes(omega, left.d00, dl10, left.d01, **mode_options)
    mr = lead_modes(omega, right.d00, right.d01, dr10, **mode_options)
    result["left"] = {"incoming": _records(ml, -1, -1), "outgoing": _records(ml, 1, -1)}
    result["right"] = {"incoming": _records(mr, -1, 1), "outgoing": _records(mr, 1, 1)}
    for side in ("left", "right"):
        for direction in ("incoming", "outgoing"):
            result[f"{side}_{direction}"] = result[side][direction]
    diagnostics["left_lead_modes"], diagnostics["right_lead_modes"] = ml.diagnostics, mr.diagnostics
    if not ml.valid or not mr.valid:
        bad = ml if not ml.valid else mr
        return fail(bad.diagnostics.get("failure_code", "invalid_lead_modes"), bad.diagnostics.get("failure_detail", ""))

    dynamical = _negf._assemble_device_matrix_sparse(dev)
    # Common scalar conditioning preserves all probabilities and relative flux
    # on both leads, without changing any scientific block or acceptance guard.
    device_operator_scale = max(*(_matrix_norm(b) for b in dev.onsite_blocks),
                                *(_matrix_norm(b) for b in dev.coupling_blocks),
                                np.finfo(float).tiny)
    scale = max(omega_squared, abs(device_frequency), device_operator_scale,
                _matrix_norm(left.d00), _matrix_norm(left.d01),
                _matrix_norm(right.d00), _matrix_norm(right.d01),
                _matrix_norm(vl), _matrix_norm(vr), np.finfo(float).tiny)
    if not np.isfinite(scale):
        return fail("nonfinite_operator_scale", "The transport operator scale is not numerically representable.")
    diagnostics["operator_scale_squared"] = float(scale)
    diagnostics["device_operator_scale"] = float(device_operator_scale)
    hermiticity = dynamical - dynamical.getH()
    device_hermiticity = float(np.max(np.abs(hermiticity.data))) / device_operator_scale if hermiticity.nnz else 0.0
    diagnostics["device_hermiticity_residual"] = device_hermiticity
    if not np.isfinite(device_hermiticity) or device_hermiticity > residual_tol:
        return fail("nonhermitian_device", "Physical scattering requires a Hermitian device dynamical matrix.")
    ul0, ul1, nel = ml.tail_basis(scale)
    ur0, ur1, ner = mr.tail_basis(scale)
    l_in, r_in = ml.incoming, mr.incoming
    nl, nr = len(l_in), len(r_in)

    def incident(modes, dimension):
        if not modes:
            return np.empty((dimension, 0), dtype=complex)
        return np.column_stack([m.vector / np.sqrt(abs(m.flux) / scale) for m in modes])

    pl, pr = incident(l_in, ml.dimension), incident(r_in, mr.dimension)
    vl_e, vr_e = _contact_embedding(vl / scale, il, dim), _contact_embedding(vr / scale, ir, dim)
    lead_l = (omega_squared / scale) * np.eye(ml.dimension) - left.d00 / scale
    lead_r = (omega_squared / scale) * np.eye(mr.dimension) - right.d00 / scale
    boundary_l = lead_l @ ul0 - (dl10 / scale) @ ul1
    boundary_r = lead_r @ ur0 - (right.d01 / scale) @ ur1
    ad = (device_frequency / scale) * eye(dim, format="csc") - dynamical / scale
    augmented = bmat([
        [ad, -vl_e @ ul0, -vr_e @ ur0],
        [-vl_e.getH(), csc_matrix(boundary_l), None],
        [-vr_e.getH(), None, csc_matrix(boundary_r)],
    ], format="csc")
    rhs = np.zeros((dim + ml.dimension + mr.dimension, nl + nr), dtype=complex)
    rhs[:dim, :nl] = vl_e @ pl
    rhs[:dim, nl:] = vr_e @ pr
    rhs[dim:dim+ml.dimension, :nl] = -lead_l @ pl + (dl10 / scale) @ (pl * np.asarray([m.bloch_factor for m in l_in])[None, :])
    rhs[dim+ml.dimension:, nl:] = -lead_r @ pr + (right.d01 / scale) @ (pr * np.asarray([m.bloch_factor for m in r_in])[None, :])
    try:
        fields = splu(augmented).solve(rhs) if nl + nr else np.empty_like(rhs)
    except RuntimeError as exc:
        return fail("wave_matching_factorization", str(exc))
    if not np.all(np.isfinite(fields)):
        return fail("nonfinite_wave_matching", "Wave-function matching produced nonfinite fields.")
    defect = augmented @ fields - rhs
    row_norm = float(np.max(np.asarray(np.abs(augmented).sum(axis=1))))
    denominator = row_norm * float(np.linalg.norm(fields)) + float(np.linalg.norm(rhs))
    relative_residual = float(np.linalg.norm(defect) / max(denominator, np.finfo(float).tiny))
    diagnostics["wave_matching_relative_residual"] = relative_residual
    if not np.isfinite(relative_residual) or relative_residual > residual_tol:
        return fail("wave_matching_residual", f"Relative residual {relative_residual:g} exceeds {residual_tol:g}.")
    outgoing_l = fields[dim+nel:dim+ml.dimension, :]
    outgoing_r = fields[dim+ml.dimension+ner:, :]
    rll, trl = outgoing_l[:, :nl], outgoing_l[:, nl:]
    tlr, rrr = outgoing_r[:, :nl], outgoing_r[:, nl:]
    pll, prl, plr, prr = (np.abs(a) ** 2 for a in (rll, trl, tlr, rrr))
    tau_l, tau_r = plr.sum(axis=0), prl.sum(axis=0)
    flux_l, flux_r = tau_l + pll.sum(axis=0), tau_r + prr.sum(axis=0)
    total_lr, total_rl = float(tau_l.sum()), float(tau_r.sum())
    smatrix = np.block([[rll, trl], [tlr, rrr]])
    unitarity = smatrix.conj().T @ smatrix - np.eye(nl + nr)
    unitary_residual = _matrix_norm(unitarity) if nl + nr else 0.0
    contractivity_violation = max(0.0, float(np.linalg.eigvalsh(unitarity)[-1])) if nl + nr else 0.0
    maximum_flux_excess = max(float(np.max(flux_l - 1, initial=0)), float(np.max(flux_r - 1, initial=0)))
    diagnostics.update(
        open_left_incoming=nl, open_right_incoming=nr,
        physical_total_left_to_right=total_lr, physical_total_right_to_left=total_rl,
        flux_sum_left=flux_l.tolist(), flux_sum_right=flux_r.tolist(),
        absorption_left=(1-flux_l).tolist(), absorption_right=(1-flux_r).tolist(),
        maximum_flux_excess=maximum_flux_excess,
        coherent_unitarity_residual=unitary_residual,
        contractivity_violation=contractivity_violation,
        two_terminal_total_difference=abs(total_lr-total_rl),
        real_axis_device_eta_zero=(eta_dev == 0),
    )
    if contractivity_violation > flux_balance_tol or (eta_dev == 0 and unitary_residual > flux_balance_tol):
        return fail("physical_flux_guard", f"Flux excess {maximum_flux_excess:g}; coherent S†S residual {unitary_residual:g}.")

    result.update(
        t_lr=tlr, t_rl=trl, r_ll=rll, r_rr=rrr,
        probability_lr=plr, probability_rl=prl, probability_ll=pll, probability_rr=prr,
        probabilities_left_to_right=plr, probabilities_right_to_left=prl,
        reflection_left=pll, reflection_right=prr,
        tau_left=tau_l, tau_right=tau_r, total_lr=total_lr, total_rl=total_rl,
    )
    try:
        reference = _caroli_reference(
            omega=omega, device=dev, lead_left=left, lead_right=right, eta=eta,
            eta_device=eta_device, kpar=kpar, device_to_lead_left=vl,
            device_to_lead_right=vr, contact_left_indices=il,
            contact_right_indices=ir, surface_gf_method=surface_gf_method,
            omega_scale=omega_scale,
        )
        reference["modal_total_difference_left_to_right"] = total_lr - reference["total_left_to_right"]
        reference["modal_total_difference_right_to_left"] = total_rl - reference["total_right_to_left"]
        reference["relative_modal_total_difference"] = max(
            abs(reference["modal_total_difference_left_to_right"]),
            abs(reference["modal_total_difference_right_to_left"]),
        ) / max(total_lr, total_rl, abs(reference["total_left_to_right"]), abs(reference["total_right_to_left"]), 1e-12)
        diagnostics["caroli_reference"] = reference
        diagnostics["caroli_reference_available"] = True
    except (RuntimeError, ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        diagnostics["caroli_reference_available"] = False
        diagnostics["caroli_reference_failure"] = f"{type(exc).__name__}: {exc}"
    diagnostics.update(failure_code=None,
                       interpretation="Lossless physical Bloch modes use real-frequency lead boundary conditions; fixed-eta Caroli differences are retained, never rescaled.")
    result["valid"] = True
    return result
