"""Strict JSON and preflight checks for the bounded material workflow."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

MAX_NODES = 17
MAX_Q = 4
MAX_FLUX_ERROR = 1e-7
MAX_CAROLI_ERROR = 1e-4


def read_json(path: Path):
    return parse_json(path.read_bytes())


def parse_json(payload: bytes | str):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON field: " + key)
            result[key] = value
        return result

    def finite(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError("Nonfinite JSON number: " + text)
        return value

    return json.loads(payload, object_pairs_hook=unique,
                      parse_float=finite, parse_constant=finite)


def _integer(name, value, minimum, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} must be an integer in the supported range.")
    return value


def _number(name, value, *, zero=False, maximum=None):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or (value == 0 and not zero)
            or (maximum is not None and value > maximum)):
        raise ValueError(f"{name} must be finite and within its permitted range.")


def validate_model_settings(cfg):
    """Bound grid allocations before invoking the selected harmonic builders."""
    if not isinstance(cfg, dict) or any(not isinstance(cfg.get(key), dict)
                                        for key in ("model", "omega", "kmesh")):
        raise ValueError("Model, omega and kmesh must be JSON objects.")
    model, grid, mesh = cfg["model"], cfg["omega"], cfg["kmesh"]
    _integer("transport_direction", model.get("transport_direction", 1), 1, 3)
    _integer("n_layers", model.get("n_layers", 3), 1)
    if model.get("principal_layer_size") is not None:
        _integer("principal_layer_size", model["principal_layer_size"], 1)
    _integer("omega.n_points", grid.get("n_points", grid.get("nw")), 2, MAX_NODES)
    _number("omega.min", grid.get("min", 0.), zero=True)
    limits = [key for key in ("max", "fmax_cm1", "fmax_thz") if grid.get(key) is not None]
    if len(limits) != 1:
        raise ValueError("Supply one explicit frequency maximum for the bounded grid.")
    _number("omega." + limits[0], grid[limits[0]])
    dim = _integer("kmesh.dimension", mesh.get("dimension", 2), 0, 2)
    _number("kmesh.low_cm1", mesh.get("low_cm1", 0.), zero=True)
    for key in ("nk", "nky", "nkz", "nk_low", "nky_low", "nkz_low"):
        if key in mesh:
            _integer("kmesh." + key, mesh[key], 1, MAX_Q)
    # Match the harmonic builder's defaults on both sides of low_cm1.
    y, z = (mesh.get(key, mesh.get("nk", 1)) for key in ("nky", "nkz"))
    low = mesh.get("nk_low", max(y, z))
    if dim == 2 and max(y*z, mesh.get("nky_low", max(y, low)) *
                        mesh.get("nkz_low", max(z, low))) > MAX_Q:
        raise ValueError("Transverse mesh exceeds the bounded q-point count.")
    if "solver" in cfg:
        solver = cfg["solver"]
        if not isinstance(solver, dict):
            raise ValueError("solver must be a JSON object.")
        _number("solver.eta_fixed", solver["eta_fixed"])
        if solver.get("eta_device") not in (None, 0.) or isinstance(solver.get("eta_device"), bool):
            raise ValueError("Material analysis requires zero device absorption.")
        if solver.get("eta_scheme", "fixed") != "fixed" or solver.get("omega_scale_mode", "none") != "none":
            raise ValueError("Only fixed eta without frequency scaling can be replayed.")


def validate_config(cfg):
    if not isinstance(cfg, dict) or cfg.get("schema") != "negf.mode-analysis.input.v1":
        raise ValueError("Unknown mode-analysis input schema.")
    if ("saved_image_ifc2" in cfg) == ("harmonic_input" in cfg):
        raise ValueError("Select exactly one IFC source.")
    if not isinstance(cfg.get("analysis"), dict) or not isinstance(cfg.get("run"), dict):
        raise ValueError("Run and analysis must be JSON objects.")
    if not isinstance(cfg["run"]["name"], str) or not cfg["run"]["name"].strip():
        raise ValueError("A nonempty run name is required.")
    settings = cfg["analysis"]
    if settings.get("frequency_policy") != "all_original_positive_nodes":
        raise ValueError("Use all_original_positive_nodes. Node pruning is unsupported.")
    _number("temperature_k", settings["temperature_k"])
    _number("caroli_eta", settings["caroli_eta"])
    _number("caroli_tolerance", settings["caroli_tolerance"], maximum=MAX_CAROLI_ERROR)
    _number("flux_tolerance", settings["flux_tolerance"], maximum=MAX_FLUX_ERROR)
    _integer("max_frequency_nodes", settings["max_frequency_nodes"], 2, MAX_NODES)
    _integer("max_q_points", settings["max_q_points"], 1, MAX_Q)
    if type(settings.get("two_dimensional", False)) is not bool:
        raise ValueError("two_dimensional must be a boolean.")
    if "saved_image_ifc2" in cfg:
        spec = cfg["saved_image_ifc2"]
        if not isinstance(spec, dict):
            raise ValueError("saved_image_ifc2 must be a JSON object.")
        if not isinstance(spec.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", spec["sha256"]):
            raise ValueError("An explicit lowercase SHA256 is required for the saved image IFC2.")
        validate_model_settings(cfg)
        if not cfg["solver"].get("surface_gf_method"):
            raise ValueError("Specify the harmonic surface Green function method.")
