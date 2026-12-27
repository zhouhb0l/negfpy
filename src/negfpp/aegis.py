"""Aegis adaptive SCBA optimizer. All acceptance uses the native full map."""

from __future__ import annotations

from dataclasses import replace
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

from negfpy.anharmonic.transverse_channel_feedback import (
    ChannelSCBAResult,
    ChannelSCBAState,
    ChannelSpectrum,
    _record,
    _spectrum,
    evaluate_channel_born_map,
    mix_channel_spectra,
    plan_channel_scba,
)

from .aegis_dyson import green_residual, scan_first_step
from .aegis_newton import reduced_step
from .aegis_subspace import KEYS, History, Stability, combine, dot, screened
from .reference.map_adapter import plan_tangent_map, tangent_map

_NUMERICAL = (ValueError, ArithmeticError, np.linalg.LinAlgError)


def _plan(grid, vertex, left, right, cfg, restart):
    dims = (
        vertex.mesh.n_qpoints,
        grid.n_points,
        vertex.full_ndof,
        vertex.ndof,
        len(left.device_indices),
        len(right.device_indices),
    )
    plan = plan_channel_scba(*dims, config=cfg, has_initial_sigma=restart)
    base = plan.map_plan
    if (
        base.contraction_work > cfg.max_contraction_work
        or base.dyson_evaluations > cfg.max_dyson_evaluations
    ):
        raise ValueError("Aegis full map exceeds the work or Dyson limit.")
    tile = {k: getattr(cfg, k) for k in ("workers", "external_tile", "bin_tile")}
    deriv = plan_tangent_map(*dims, **tile)
    size = plan.input_sigma_bytes
    # In addition to the native map and anchor: history (X,F,Green feature),
    # next feature, trial, line search, and tiled support/zero-mode workspace.
    fixed = (
        plan.peak_owned_bytes
        + 7 * size
        + 4096 * vertex.ndof**2
        + 128 * dims[0] * dims[2] ** 2
    )
    depth = min(7, (cfg.max_bytes - fixed) // max(3 * size, 1))
    if depth < 2:
        raise ValueError(
            "Aegis requires max_bytes for a full map and two history entries."
        )
    peak = fixed + 3 * depth * size
    tangent_peak = (
        peak + 10 * size + max(0, deriv.peak_owned_bytes - base.peak_owned_bytes)
    )
    budget = min(12, cfg.max_evaluations // 3)
    if (
        tangent_peak > cfg.max_bytes
        or deriv.contraction_work > cfg.max_contraction_work
        or deriv.dyson_evaluations > cfg.max_dyson_evaluations
    ):
        budget = 0
    if budget:
        peak = tangent_peak
    return (
        replace(
            plan,
            peak_owned_bytes=peak,
            maximum_contraction_work=plan.maximum_contraction_work
            + budget * deriv.contraction_work,
            maximum_dyson_evaluations=plan.maximum_dyson_evaluations
            + budget * deriv.dyson_evaluations
            + cfg.max_dyson_evaluations
            + cfg.max_evaluations * base.dyson_evaluations,
        ),
        depth,
        budget,
    )


def _copy_input(sigma, shape):
    if sigma is None:
        return None
    _spectrum(sigma, shape, "sigma_initial")
    arrays = []
    for k in KEYS:
        field = getattr(sigma, k)
        if field.dtype != np.dtype("complex128"):
            raise ValueError("sigma_initial fields must have native complex128 dtype.")
        arrays.append(field.copy(order="C"))
        arrays[-1].setflags(write=False)
    return ChannelSpectrum(*arrays)


@threadpool_limits.wrap(limits=1, user_api="blas")
def run_aegis(
    grid,
    vertex,
    dynamical,
    left,
    right,
    *,
    scale,
    g,
    config,
    sigma_initial,
    started,
    deadline,
    on_start,
    on_evaluation,
):
    cfg = config
    mesh = vertex.mesh
    plan, depth, tangent_limit = _plan(
        grid, vertex, left, right, cfg, sigma_initial is not None
    )
    native = (grid, vertex, dynamical, left, right)
    options = {
        k: getattr(cfg, k)
        for k in (
            "workers",
            "external_tile",
            "bin_tile",
            "max_bytes",
            "max_contraction_work",
            "max_dyson_evaluations",
            "identity_rtol",
            "identity_atol",
        )
    }
    options.update(g=g, scale=scale)
    deadline -= cfg.time_reserve_seconds
    estimate = cfg.initial_map_estimate_seconds
    tangent_estimate = 0.0
    records, decisions, tangents = [], [], []
    counter = {"solves": 0}
    diagnostics = dict(
        optimizer="Aegis",
        depth=depth,
        tangent_limit=tangent_limit,
        tangent_records=tangents,
        decisions=decisions,
        support_dyson=counter,
    )
    anchor = None
    anchor_norm = best_norm = float("inf")
    hist = History(depth)
    coupled = mesh.n_qpoints > 1
    joint = coupled
    beta = 0.8
    stalled = 0
    last_newton = 0
    sigma = _copy_input(
        sigma_initial, (mesh.n_qpoints, grid.n_points, vertex.ndof, vertex.ndof)
    )
    first = 1 if sigma is None else 2
    proposal = dict(kind="zero" if sigma is None else "initial_guess")

    def stop(reason, exc=None):
        error = None if exc is None else f"{type(exc).__name__}: {exc}"
        return ChannelSCBAResult(
            anchor, tuple(records), reason == "fixed_point", reason, error, plan
        ), diagnostics

    def tangent(direction):
        nonlocal tangent_estimate
        cost = cfg.next_map_safety_factor * (
            estimate + max(estimate * 2, tangent_estimate)
        )
        if len(tangents) >= tangent_limit or deadline - monotonic() <= cost:
            return None
        info = dict(anchor_index=anchor.index, completed=False)
        tangents.append(info)
        before = monotonic()
        try:
            mapped, data = tangent_map(
                *native,
                sigma_base=anchor.sigma_input,
                base_green=anchor.evaluation.green,
                direction=direction,
                **options,
            )
            info.update(
                completed=True,
                dyson_solves=data["dyson_solves"],
                contraction_work=data["contraction_work"],
            )
            return mapped
        finally:
            info["seconds"] = monotonic() - before
            tangent_estimate = max(tangent_estimate, info["seconds"])

    if deadline - monotonic() <= cfg.next_map_safety_factor * estimate:
        return stop("max_seconds")
    try:
        guard = Stability(*native)
    except _NUMERICAL as exc:
        return stop("stability_error", exc)

    for ordinal in range(1, cfg.max_evaluations + 1):
        index = first + ordinal - 1
        if deadline - monotonic() <= cfg.next_map_safety_factor * estimate:
            return stop("max_seconds")
        try:
            margin = guard.margin(sigma)
            if not np.isfinite(margin) or margin <= guard.floor:
                raise ValueError("Input violates the Aegis static stiffness margin.")
        except _NUMERICAL as exc:
            return stop("stability_error", exc)
        on_start(index, sigma, proposal)
        before = monotonic()
        try:
            ev = evaluate_channel_born_map(*native, sigma_input=sigma, **options)
            duration = monotonic() - before
            record = _record(index, sigma, ev, duration, monotonic() - started, cfg)
            state = ChannelSCBAState(index, sigma, ev, record)
            r = (
                ev.map_sigma
                if sigma is None
                else combine([(1.0, ev.map_sigma), (-1.0, sigma)])
            )
            norm = float(np.sqrt(dot(r, r)))
            if not np.isfinite(norm):
                raise ValueError("Nonfinite Aegis residual norm.")
            image_margin = guard.margin(ev.map_sigma)
        except _NUMERICAL as exc:
            return stop("evaluation_error", exc)
        estimate = max(estimate, duration)
        records.append(record)
        # Warm-up can transiently grow. Every other trial, including a
        # fallback, must respect the same growth bound against the anchor.
        growth = 2.0 if proposal["kind"] == "warmup" else 1.5
        reject = not record.converged and norm > growth * anchor_norm
        decision = dict(
            index=index,
            accepted_as_anchor=not reject,
            proposal=proposal,
            selected_anchor_index=anchor.index if reject else index,
            residual_norm=norm,
            stiffness=margin,
            image_stiffness=image_margin,
        )
        decisions.append(decision)
        on_evaluation(state, decision)
        if not reject:
            anchor = state
            anchor_norm = norm
            if proposal["kind"] == "warmup":
                # Establish the progress baseline after the prescribed warm-up.
                stalled, best_norm = 0, norm
            else:
                stalled = 0 if norm < 0.85 * best_norm else stalled + 1
                best_norm = min(best_norm, norm)
        if record.converged:
            return stop("fixed_point")
        if ordinal == cfg.max_evaluations:
            break
        until = deadline - cfg.next_map_safety_factor * estimate
        if monotonic() >= until:
            return stop("max_seconds")
        x, image = anchor.sigma_input, anchor.evaluation.map_sigma
        try:
            if reject:
                beta = max(0.15, beta * 0.5)
                hist = History(depth)
                joint = True
                stalled += 1
                step = min(0.1, cfg.mixing, beta, guard.bound(x, image))
                if "mix" in proposal:
                    step = min(step, 0.5 * proposal["mix"])
                if step <= np.finfo(float).eps:
                    return stop("stagnation")
                sigma = mix_channel_spectra(x, image, step)
                proposal = dict(kind="rollback", mix=step, anchor=anchor.index)
                continue
            if ordinal == 1:
                step = min(0.1, cfg.mixing)
                if x is None and (coupled or image_margin < 0.8):
                    # For a single q with mild static softening, keep the two
                    # conservative steps. Otherwise rank stable insertions.
                    ceiling = guard.bound(None, image)
                    candidates = (
                        [i / 20 for i in range(5, 20)]
                        if coupled
                        else [step / 4, step / 2, step]
                    )
                    scan = scan_first_step(
                        grid,
                        vertex,
                        ev.green,
                        image,
                        alphas=[a for a in candidates if a <= ceiling],
                        max_points=cfg.max_dyson_evaluations,
                        deadline=until,
                    )
                    diagnostics["scan"] = scan
                    counter["solves"] += scan["solves"]
                    step = scan["alpha"] or step
                step = min(step, guard.bound(x, image))
                sigma = mix_channel_spectra(x, image, step)
                proposal = dict(kind="warmup", mix=step)
                continue

            joint = joint or stalled >= 3
            feature = None
            if joint:
                # An unstable raw image is never used for a trial Green solve.
                fraction = guard.bound(x, image)
                change = r if fraction == 1 else combine([(fraction, r)])
                try:
                    feature = green_residual(
                        ev.green, change, counter=counter, deadline=until
                    )
                    feature /= fraction
                except (FloatingPointError, np.linalg.LinAlgError):
                    diagnostics.setdefault("green_feature_failures", []).append(index)
                    feature = None
                del change
            hist.add(x, r, feature)
            if ordinal == 2 and not coupled:
                step = min(0.1, cfg.mixing, guard.bound(x, image))
                sigma = mix_channel_spectra(x, image, step)
                proposal = dict(kind="warmup", mix=step)
                continue
            correction = None
            if (
                stalled >= 4
                and ordinal - last_newton >= 3
                and len(tangents) < tangent_limit
            ):
                last_newton = ordinal
                correction = reduced_step(hist.samples, tangent)
            trial, proposal = (
                correction if correction is not None else hist.propose(beta)
            )
            sigma, checks = screened(
                grid, mesh, guard, x, image, trial, cfg, min(0.25, beta)
            )
            proposal.update(checks, anchor=anchor.index)
            del trial, correction
        except TimeoutError:
            return stop("max_seconds")
        except _NUMERICAL as exc:
            return stop("proposal_error", exc)
    return stop("max_evaluations")
