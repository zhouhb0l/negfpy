"""Native tiny SCBA integration, numerical safeguards, and controller accounting."""

from dataclasses import replace
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from negfpp import aegis
from negfpp.aegis_newton import peak_direction, reduced_step
from negfpp.aegis_subspace import (
    History,
    Sample,
    Stability,
    affine_weights,
    combine,
    dot,
    screened,
)
from negfpp.input import load_input
from negfpp.solver import solve_from_self_energy, solve_from_zero
from negfpp.workflow import plain, six_pass
from negfpy.anharmonic.transverse_channel_feedback import ChannelSpectrum
from negfpy.anharmonic.transverse_solver import TransverseCurrents
from negfpy.anharmonic.types import SolverScale
from test_anharmonic_transverse_channel_feedback import _config, _fixture


def solve(nq=1, *, count=12, **kwargs):
    return solve_from_zero(
        *_fixture(nq),
        scale=SolverScale(),
        g=1.0,
        method="aegis",
        config=_config(max_evaluations=count),
        **kwargs,
    )


def test_json_and_reference_exclusion(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples" / "silicon24"
    doc = json.loads((root / "input.json").read_text())
    for name in doc["inputs_sha256"]:
        shutil.copy2(root / name, tmp_path / name)
    doc["scba"].update(method="aegis", g=1.0)
    f = tmp_path / "input.json"
    f.write_text(json.dumps(doc))
    assert load_input(f).document["scba"] == doc["scba"]
    doc["reference"] = {}
    f.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="reference controls"):
        load_input(f)


@pytest.mark.parametrize("nq", [1, 3])
def test_direct_cold_maps_and_native_replay(nq):
    seen = []
    result = solve(nq, on_evaluation=lambda s, d: seen.append((s, d)))
    assert seen[0][0].sigma_input is None
    assert all(s.evaluation.g == 1.0 and d["stiffness"] > 0.02 for s, d in seen)
    assert result.completed == result.attempted == len(seen)
    assert result.selected + result.rejected == result.completed
    assert result.result.converged and six_pass(result.result.state.record)
    kinds = [d["proposal"]["kind"] for _, d in seen]
    assert ("joint_diis" if nq > 1 else "diis") in kinds
    if nq > 1:
        assert result.diagnostics["scan"]["points"] > 0
        assert result.diagnostics["support_dyson"]["solves"] > 0
    json.dumps(plain(result.diagnostics), allow_nan=False)
    state = result.result.state
    fresh = solve_from_self_energy(
        *_fixture(nq),
        sigma_initial=state.sigma_input,
        scale=SolverScale(),
        g=1.0,
        method="linear",
        config=_config(max_evaluations=1),
    )
    assert fresh.result.converged and six_pass(fresh.result.state.record)
    assert (
        fresh.result.state.evaluation.input_currents == state.evaluation.input_currents
    )


def test_budget_and_fresh_restart():
    result = solve(count=2)
    assert (
        not result.result.converged and result.result.stop_reason == "max_evaluations"
    )
    assert result.completed == result.attempted == 2
    sigma = result.result.state.sigma_input
    restart = solve_from_self_energy(
        *_fixture(1),
        sigma_initial=sigma,
        scale=SolverScale(),
        g=1.0,
        method="aegis",
        config=_config(max_evaluations=1),
    )
    assert restart.diagnostics["decisions"][0]["proposal"]["kind"] == "initial_guess"
    assert restart.completed == 1 and not restart.result.converged
    for key in aegis.KEYS:
        a, b = getattr(sigma, key), getattr(restart.result.state.sigma_input, key)
        assert a.tobytes() == b.tobytes() and not np.shares_memory(a, b)
        assert not b.flags.writeable


def test_admission_and_failure_counts(monkeypatch):
    assert solve(deadline_monotonic=0.0).attempted == 0
    with pytest.raises(ValueError, match="max_bytes"):
        solve_from_zero(
            *_fixture(1),
            scale=SolverScale(),
            g=1.0,
            method="aegis",
            config=_config(max_bytes=1),
        )

    def fail(*args, **kwargs):
        raise ValueError("guard rejected input")

    monkeypatch.setattr(aegis, "evaluate_channel_born_map", fail)
    result = solve()
    assert result.result.stop_reason == "evaluation_error"
    assert result.attempted == 1 and result.completed == result.selected == 0
    assert result.result.state is None and not result.result.converged
    with pytest.raises(ValueError, match="guard rejected input"):
        solve(on_start=fail)


def test_unbalanced_current_alone_blocks_convergence(monkeypatch):
    evaluate = aegis.evaluate_channel_born_map

    def imbalance(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        return replace(result, input_currents=TransverseCurrents(1.0, 1.0, 0.0))

    monkeypatch.setattr(aegis, "evaluate_channel_born_map", imbalance)
    result = solve_from_zero(
        *_fixture(1), scale=SolverScale(), g=0.0, method="aegis", config=_config()
    )
    assert all(r.sigma_passed and not r.current_passed for r in result.records)
    assert not result.result.converged and result.completed == 3


def test_rejected_rollback_halves_step_and_preserves_anchor(monkeypatch):
    evaluate = aegis.evaluate_channel_born_map
    calls = []

    def grow(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        calls.append(kwargs["sigma_input"])
        if len(calls) >= 4:
            return replace(result, map_sigma=combine([(1.0e6, result.map_sigma)]))
        return result

    monkeypatch.setattr(aegis, "evaluate_channel_born_map", grow)
    out = solve(count=6)
    assert out.completed == 6 and out.rejected == 3
    assert out.result.state.index == 3 and not out.result.converged
    rows = out.diagnostics["decisions"]
    assert all(d["selected_anchor_index"] == 3 for d in rows[3:])
    assert rows[4]["proposal"]["kind"] == rows[5]["proposal"]["kind"] == "rollback"
    assert rows[5]["proposal"]["mix"] == 0.5 * rows[4]["proposal"]["mix"]


def test_static_guard_on_full_device_before_first_map():
    grid, vertex, dyn, left, right = native = _fixture(3)
    guard = Stability(*native)
    shape = (3, grid.n_points, 2, 2)
    r = np.zeros(shape, complex)
    r[1, grid.zero_index, 1, 1] = -3.0
    field = ChannelSpectrum(r, np.zeros_like(r), np.zeros_like(r))
    assert guard.margin(field) < 0
    t = guard.bound(None, field)
    assert 0 < t < 1 and guard.margin(combine([(t, field)])) > guard.floor
    result = solve_from_self_energy(
        *native,
        scale=SolverScale(),
        g=1.0,
        method="aegis",
        config=_config(),
        sigma_initial=field,
    )
    assert result.attempted == 0 and result.result.stop_reason == "stability_error"


def test_psd_shortening_without_projection():
    grid, vertex, *rest = _fixture(1)
    guard = Stability(grid, vertex, *rest)
    z = np.zeros((1, grid.n_points, 2, 2), complex)
    image = ChannelSpectrum(z, z - 1j * np.eye(2), z)
    trial = combine([(-1.0, image)])
    x, diag = screened(grid, vertex.mesh, guard, None, image, trial, _config(), 0.25)
    assert diag["psd_factor"] < 1
    a = diag["psd_factor"]
    np.testing.assert_allclose(x.statistical, (0.25 * (1 - a) - a) * image.statistical)
    np.testing.assert_array_equal(trial.statistical, -image.statistical)


def test_near_dependent_history_and_limited_depth():
    c, ridge = affine_weights(np.ones((7, 7)))
    assert sum(c) == pytest.approx(1.0) and np.linalg.norm(c, 1) <= 6 and ridge > 0
    h = History(2)
    for a in range(1, 5):
        x = np.full((1, 5, 2, 2), a, complex)
        s = ChannelSpectrum(x, x, x)
        h.add(s, s, None)
    assert len(h.samples) == 2
    np.testing.assert_allclose(
        h.gram, [[dot(a.residual, b.residual) for b in h.samples] for a in h.samples]
    )


def test_reduced_newton_signed_direction_and_trust():
    z = np.zeros((1, 5, 2, 2), complex)
    r = ChannelSpectrum(z.copy(), z.copy(), z.copy())
    r.statistical[:, [1, 3]] = -1j * np.eye(2)
    r.retarded[:, 2] = 0.25 * np.eye(2)
    peak, w = peak_direction(r)
    assert w == 1 and np.count_nonzero(peak.statistical) == 4
    assert not np.any(peak.retarded) and not np.any(peak.spectral)
    zero = ChannelSpectrum(z, z, z)
    sample = Sample(zero, r)
    assert reduced_step([sample], lambda d: None) is None
    trial, diag = reduced_step([sample], lambda d: zero)
    assert diag["exact_columns"] == 2 and diag["predicted_ratio"] < 1.0e-4
    np.testing.assert_allclose(trial.retarded, r.retarded, rtol=1.0e-4)
