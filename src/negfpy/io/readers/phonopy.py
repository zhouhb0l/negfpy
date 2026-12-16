"""Phonopy IFC adapters to the unified IFC schema.

Supported sources:
- Normalized dict/json payload with ``masses``, ``dof_per_atom``, ``terms``.
- Phonopy text ``FORCE_CONSTANTS`` file path (with sibling ``SPOSCAR``/``POSCAR``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from negfpy.modeling.atomic_masses import get_atomic_mass_amu
from negfpy.modeling.schema import IFCData, IFCTerm
from negfpy.modeling.units import BOHR_M, EV_J, QE_RY_MASS_UNIT_KG, RYDBERG_J
from negfpy.modeling.validators import validate_ifc_data

AMU_KG = 1.66053906660e-27


def _load_source_payload(source: Any) -> dict[str, Any]:
    if isinstance(source, dict):
        return source
    path = Path(source)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _parse_term(item: dict[str, Any]) -> IFCTerm:
    if "translation" in item:
        dx, dy, dz = item["translation"]
    else:
        dx, dy, dz = item["dx"], item["dy"], item["dz"]
    block = np.asarray(item["block"], dtype=np.complex128)
    return IFCTerm(dx=int(dx), dy=int(dy), dz=int(dz), block=block)


def _signed_fft_index(raw_idx: int, n: int) -> int:
    # Wrap FFT-grid indices into a signed range centered at zero:
    # - odd n:  [-(n//2), ..., 0, ..., +(n//2)]
    # - even n: [-(n//2), ..., -1, 0, ..., +(n//2-1)] (Nyquist on negative side)
    if n > 1 and ((n % 2 == 0 and raw_idx >= n // 2) or (n % 2 == 1 and raw_idx > n // 2)):
        return raw_idx - n
    return raw_idx


def _shortest_lattice_translations(
    cell_delta: np.ndarray,
    basis_delta: np.ndarray,
    primitive_lattice: np.ndarray,
    repeats: np.ndarray,
    *,
    search_radius: int | None = None,
    distance_tolerance: float = 1e-8,
) -> tuple[tuple[int, int, int], ...]:
    """Return phonopy-style shortest image translations for one atom pair.

    Phonopy phases each supercell force-constant pair by the shortest vectors
    between the two atoms, not by the raw supercell index difference. In the
    periodic gauge used by NEGFPy, the fractional basis displacement is removed
    and the remaining integer lattice translations are accumulated as terms.

    The search is finite but has no fixed image radius. An initial integer
    image supplies an incumbent distance. The reciprocal lattice then gives a
    rigorous coordinate bound for every image that can improve, or tie within
    ``distance_tolerance``, that incumbent. This matters for skewed cells: the
    closest image may have a component far outside ``[-2, 2]``.

    ``search_radius`` is retained only as a compatibility margin around the
    initial image. It can enlarge the proven search box, but never limits it.
    """

    cell_delta_raw = np.asarray(cell_delta)
    basis_delta = np.asarray(basis_delta, dtype=np.float64)
    primitive_lattice = np.asarray(primitive_lattice, dtype=np.float64)
    repeats_raw = np.asarray(repeats)

    if cell_delta_raw.shape != (3,) or basis_delta.shape != (3,):
        raise ValueError("cell_delta and basis_delta must each have shape (3,).")
    if repeats_raw.shape != (3,) or primitive_lattice.shape != (3, 3):
        raise ValueError(
            "repeats must have shape (3,) and primitive_lattice shape (3,3)."
        )
    if not np.all(np.isfinite(basis_delta)) or not np.all(
        np.isfinite(primitive_lattice)
    ):
        raise ValueError("Shortest-vector inputs must be finite.")
    if not np.all(np.equal(cell_delta_raw, np.rint(cell_delta_raw))):
        raise ValueError("cell_delta must contain integer lattice indices.")
    if not np.all(np.equal(repeats_raw, np.rint(repeats_raw))):
        raise ValueError("repeats must contain integer supercell repeats.")
    cell_delta = np.asarray(cell_delta_raw, dtype=np.int64)
    repeats = np.asarray(repeats_raw, dtype=np.int64)
    if np.any(repeats <= 0):
        raise ValueError("All supercell repeats must be positive.")
    if not np.isfinite(distance_tolerance) or distance_tolerance < 0.0:
        raise ValueError("distance_tolerance must be finite and nonnegative.")
    if search_radius is not None:
        if (
            isinstance(search_radius, bool)
            or int(search_radius) != search_radius
            or int(search_radius) < 0
        ):
            raise ValueError(
                "search_radius compatibility margin must be a nonnegative integer."
            )

    try:
        inverse_lattice = np.linalg.inv(primitive_lattice)
    except np.linalg.LinAlgError as exc:
        raise ValueError("primitive_lattice must be nonsingular.") from exc
    if not np.all(np.isfinite(inverse_lattice)):
        raise ValueError("primitive_lattice inverse is nonfinite.")

    # With row lattice vectors, v = (a + repeats*n) @ L and therefore
    # a + repeats*n = v @ inv(L). For ||v|| <= rho, Cauchy--Schwarz gives
    # |a_j + repeats_j*n_j| <= rho*||inv(L)[:,j]||. The resulting integer
    # box contains every image capable of matching the incumbent.
    a = cell_delta.astype(np.float64) + basis_delta
    continuous_image = -a / repeats.astype(np.float64)
    initial_image = np.rint(continuous_image).astype(np.int64)
    initial_cart = (a + repeats * initial_image) @ primitive_lattice
    initial_dist2 = float(np.dot(initial_cart, initial_cart))
    eps = np.finfo(np.float64).eps
    scale = max(1.0, initial_dist2, float(distance_tolerance))
    rho = float(
        np.sqrt(
            max(
                0.0,
                initial_dist2 + distance_tolerance + 64.0 * eps * scale,
            )
        )
    )
    reciprocal_norms = np.linalg.norm(inverse_lattice, axis=0)

    lower_real = (-rho * reciprocal_norms - a) / repeats
    upper_real = (rho * reciprocal_norms - a) / repeats
    # ``nextafter`` prevents an exactly integral floating bound from excluding
    # a boundary image through a last-bit rounding error.
    lower = np.ceil(np.nextafter(lower_real, -np.inf)).astype(np.int64)
    upper = np.floor(np.nextafter(upper_real, np.inf)).astype(np.int64)
    lower = np.minimum(lower, initial_image)
    upper = np.maximum(upper, initial_image)
    if search_radius is not None:
        margin = int(search_radius)
        lower = np.minimum(lower, initial_image - margin)
        upper = np.maximum(upper, initial_image + margin)

    best_dist2: float | None = None
    best_images: list[tuple[float, np.ndarray]] = []
    for ix in range(int(lower[0]), int(upper[0]) + 1):
        for iy in range(int(lower[1]), int(upper[1]) + 1):
            for iz in range(int(lower[2]), int(upper[2]) + 1):
                image = np.array([ix, iy, iz], dtype=int)
                rvec = cell_delta + repeats * image
                cart = (rvec.astype(float) + basis_delta) @ primitive_lattice
                dist2 = float(np.dot(cart, cart))
                comparison_guard = 64.0 * eps * max(
                    1.0, dist2, best_dist2 or 0.0
                )
                if best_dist2 is None or dist2 < best_dist2:
                    best_dist2 = dist2
                    best_images = [
                        (old_dist2, old_rvec)
                        for old_dist2, old_rvec in best_images
                        if old_dist2 - best_dist2
                        <= distance_tolerance
                        + 64.0
                        * eps
                        * max(1.0, old_dist2, best_dist2)
                    ]
                    best_images.append((dist2, rvec))
                elif (
                    abs(dist2 - best_dist2)
                    <= distance_tolerance + comparison_guard
                ):
                    best_images.append((dist2, rvec))

    return tuple(
        sorted(
            {
                tuple(int(value) for value in rvec)
                for _, rvec in best_images
            }
        )
    )


def _phonopy_fc_to_qe_factor() -> float:
    """Scale eV/Angstrom^2 -> Ry/bohr^2."""

    ev_to_ry = float(EV_J / RYDBERG_J)
    angstrom_to_bohr = float(1.0e-10 / BOHR_M)
    # 1/Angstrom^2 = 1/(Angstrom_to_bohr^2) * 1/bohr^2
    return ev_to_ry / (angstrom_to_bohr * angstrom_to_bohr)


def _amu_to_qe_mass_factor() -> float:
    """Scale amu -> QE Ry-mass units (2*electron_mass)."""

    return float(AMU_KG / QE_RY_MASS_UNIT_KG)


def _next_nonempty(lines: list[str], start: int) -> tuple[int, str]:
    i = start
    while i < len(lines):
        line = lines[i].strip()
        if line:
            return i, line
        i += 1
    raise ValueError("Unexpected end of file while parsing phonopy FORCE_CONSTANTS.")


def _parse_poscar(path: Path) -> dict[str, Any]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 8:
        raise ValueError(f"POSCAR seems too short: '{path}'")

    scale_tokens = lines[1].split()
    if len(scale_tokens) != 1:
        raise ValueError("POSCAR requires one scalar lattice scale factor.")
    scale = float(scale_tokens[0])
    lattice = np.asarray([[float(x) for x in lines[2 + i].split()[:3]] for i in range(3)], dtype=float)
    if lattice.shape != (3, 3) or not np.all(np.isfinite(lattice)):
        raise ValueError("POSCAR lattice must contain three finite lattice vectors.")
    volume = float(abs(np.linalg.det(lattice)))
    if not np.isfinite(scale) or scale == 0 or volume == 0:
        raise ValueError("POSCAR scale must be finite and nonzero, and lattice nonsingular.")
    # A negative VASP scale specifies the desired cell volume.
    if scale < 0:
        scale = (abs(scale) / volume) ** (1.0 / 3.0)
    lv = lattice * scale

    # VASP5 format has species names line before counts.
    line5 = lines[5].split()
    has_symbols = not all(tok.lstrip("+-").isdigit() for tok in line5)
    if has_symbols:
        symbols = line5
        counts = [int(x) for x in lines[6].split()]
        i = 7
    else:
        counts = [int(x) for x in lines[5].split()]
        symbols = [f"X{j + 1}" for j in range(len(counts))]
        i = 6
    if len(symbols) != len(counts) or any(count < 0 for count in counts) or not sum(counts):
        raise ValueError("POSCAR species names and nonnegative atom counts must agree.")

    if i < len(lines) and lines[i].strip().lower().startswith("s"):
        i += 1
    if i >= len(lines):
        raise ValueError(f"POSCAR missing coordinate mode line: '{path}'")
    coord_mode = lines[i].strip().lower()
    i += 1

    nat = sum(counts)
    if i + nat > len(lines):
        raise ValueError(f"POSCAR atom coordinate section is incomplete: '{path}'")

    coords = []
    for j in range(nat):
        toks = lines[i + j].split()
        if len(toks) < 3:
            raise ValueError(f"Invalid POSCAR coordinate line: '{lines[i + j]}'")
        coords.append([float(toks[0]), float(toks[1]), float(toks[2])])
    coords_arr = np.asarray(coords, dtype=float)
    if not np.all(np.isfinite(coords_arr)):
        raise ValueError("POSCAR atom coordinates must be finite.")

    if coord_mode.startswith("c") or coord_mode.startswith("k"):
        inv_lv = np.linalg.inv(lv)
        coords_arr = (coords_arr * scale) @ inv_lv
    elif not coord_mode.startswith("d"):
        raise ValueError(f"Unsupported POSCAR coordinate mode '{lines[i - 1].strip()}'.")
    coords_arr = np.mod(coords_arr, 1.0)

    atom_symbols: list[str] = []
    for sym, n in zip(symbols, counts):
        atom_symbols.extend([sym] * int(n))

    return {
        "lattice_vectors": lv,
        "atom_positions": coords_arr,
        "atom_symbols": tuple(atom_symbols),
        "species": tuple(symbols),
        "counts": tuple(int(v) for v in counts),
    }


def _parse_force_constants(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="utf-8").splitlines()
    i, first = _next_nonempty(lines, 0)
    head = first.split()
    if len(head) < 1:
        raise ValueError("Invalid FORCE_CONSTANTS header.")
    nat = int(head[0])
    if len(head) >= 2 and int(head[1]) != nat:
        raise ValueError("FORCE_CONSTANTS first line must have matching nat values.")
    i += 1

    fc = np.zeros((nat, nat, 3, 3), dtype=float)
    for _ in range(nat * nat):
        i, pair = _next_nonempty(lines, i)
        toks = pair.split()
        if len(toks) < 2:
            raise ValueError(f"Invalid FORCE_CONSTANTS pair line: '{pair}'")
        ia = int(toks[0]) - 1
        ja = int(toks[1]) - 1
        i += 1
        if not (0 <= ia < nat and 0 <= ja < nat):
            raise ValueError(f"FORCE_CONSTANTS pair indices out of range: '{pair}'")
        for a in range(3):
            i, row = _next_nonempty(lines, i)
            vals = row.split()
            if len(vals) < 3:
                raise ValueError(f"Invalid FORCE_CONSTANTS matrix row: '{row}'")
            fc[ia, ja, a, :] = [float(vals[0]), float(vals[1]), float(vals[2])]
            i += 1
    return fc


def _round_frac(v: np.ndarray, tol: float = 1e-6) -> tuple[int, int, int]:
    return tuple(int(np.round(float(x) / tol)) for x in np.mod(v, 1.0))


def _is_translation_symmetry(
    frac: np.ndarray,
    symbols: tuple[str, ...],
    axis: int,
    n: int,
    tol: float = 1e-6,
) -> bool:
    if n <= 1:
        return True
    delta = np.zeros(3, dtype=float)
    delta[axis] = 1.0 / float(n)
    by_symbol: dict[str, set[tuple[int, int, int]]] = {}
    for p, s in zip(frac, symbols):
        by_symbol.setdefault(s, set()).add(_round_frac(np.asarray(p, dtype=float), tol=tol))
    for s, pts in by_symbol.items():
        shifted = {_round_frac(np.asarray(p, dtype=float) + delta, tol=tol) for p in frac[np.array(symbols) == s]}
        if shifted != pts:
            return False
    return True


def _infer_supercell_repeats(
    frac: np.ndarray,
    symbols: tuple[str, ...],
    nat_super: int,
) -> tuple[int, int, int]:
    max_n = max(1, nat_super)
    out = [1, 1, 1]
    for axis in range(3):
        best = 1
        for n in range(2, max_n + 1):
            if nat_super % n != 0:
                continue
            if _is_translation_symmetry(frac, symbols, axis=axis, n=n):
                best = n
        out[axis] = best
    n1, n2, n3 = int(out[0]), int(out[1]), int(out[2])
    if (nat_super % (n1 * n2 * n3)) != 0:
        raise ValueError("Failed to infer a valid supercell repeat vector from POSCAR.")
    return n1, n2, n3


def _infer_poscar_path(fc_path: Path) -> Path:
    candidates = [
        fc_path.parent / "SPOSCAR",
        fc_path.parent / "POSCAR",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Could not find POSCAR/SPOSCAR next to '{fc_path}'. "
        "Provide a POSCAR in the same folder as FORCE_CONSTANTS."
    )


def _validate_supercell_repeats(value: Any) -> tuple[int, int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError("supercell must contain three positive integer repeats.")
    repeats = []
    for repeat in value:
        if isinstance(repeat, (bool, str)):
            raise ValueError("supercell must contain three positive integer repeats.")
        try:
            valid = np.isfinite(repeat) and int(repeat) == repeat and repeat > 0
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            raise ValueError("supercell must contain three positive integer repeats.")
        repeats.append(int(repeat))
    return tuple(repeats)


def _validate_unitcell_geometry(
    unitcell: dict[str, Any],
    supercell: dict[str, Any],
    repeats: tuple[int, int, int] | None,
) -> tuple[int, int, int]:
    """Check an explicitly supplied diagonal supercell without changing it."""

    unit_lattice = np.asarray(unitcell["lattice_vectors"], dtype=float)
    super_lattice = np.asarray(supercell["lattice_vectors"], dtype=float)
    if not np.all(np.isfinite(unit_lattice)) or not np.all(np.isfinite(super_lattice)):
        raise ValueError("Unit-cell and supercell POSCAR lattices must be finite.")
    try:
        transform = super_lattice @ np.linalg.inv(unit_lattice)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Unit-cell POSCAR lattice must be nonsingular.") from exc
    rounded = np.rint(transform)
    if (
        not np.allclose(transform, rounded, rtol=0.0, atol=1e-6)
        or not np.array_equal(rounded, np.diag(np.diag(rounded)))
        or np.any(np.diag(rounded) <= 0)
    ):
        raise ValueError(
            "Supercell POSCAR must be a positive diagonal integer expansion "
            "of the unit-cell POSCAR in the same lattice basis."
        )
    inferred = tuple(int(v) for v in np.diag(rounded))
    if repeats is not None and repeats != inferred:
        raise ValueError("supercell repeats disagree with the supplied POSCAR lattices.")

    unit_positions = np.asarray(unitcell["atom_positions"], dtype=float)
    super_positions = np.asarray(supercell["atom_positions"], dtype=float)
    unit_symbols = tuple(unitcell["atom_symbols"])
    super_symbols = tuple(supercell["atom_symbols"])
    n_images = int(np.prod(inferred))
    if len(super_symbols) != len(unit_symbols) * n_images:
        raise ValueError("Unit-cell and supercell POSCAR atom counts are inconsistent.")
    if not np.all(np.isfinite(unit_positions)) or not np.all(np.isfinite(super_positions)):
        raise ValueError("Unit-cell and supercell POSCAR coordinates must be finite.")

    counts = np.zeros((len(unit_symbols), n_images), dtype=int)
    nvec = np.asarray(inferred, dtype=int)
    scaled_positions = super_positions * nvec
    for position, symbol in zip(scaled_positions, super_symbols):
        delta = position[None, :] - unit_positions
        offsets = np.rint(delta).astype(int)
        residual = delta - offsets
        matches = [
            i for i, unit_symbol in enumerate(unit_symbols)
            if symbol == unit_symbol and np.max(np.abs(residual[i])) < 5e-5
        ]
        if len(matches) != 1:
            raise ValueError(
                "Supercell POSCAR species/coordinates do not match the unit-cell "
                "POSCAR with a shared origin."
            )
        basis = matches[0]
        image = np.mod(offsets[basis], nvec)
        image_index = int(np.ravel_multi_index(tuple(image), inferred))
        counts[basis, image_index] += 1
    if not np.all(counts == 1):
        raise ValueError("Supercell POSCAR has missing or duplicate unit-cell images.")
    return inferred


def _build_ifc_from_phonopy_force_constants(
    force_constants_path: Path,
    poscar_path: Path | None = None,
    *,
    supercell: tuple[int, int, int] | None = None,
    unitcell_poscar_path: Path | None = None,
) -> IFCData:
    fc_path = force_constants_path.resolve()
    pos_path = (_infer_poscar_path(fc_path) if poscar_path is None else Path(poscar_path).resolve())

    pos = _parse_poscar(pos_path)
    if supercell is not None:
        supercell = _validate_supercell_repeats(supercell)
    unit_path = None if unitcell_poscar_path is None else Path(unitcell_poscar_path).resolve()
    if unit_path is not None:
        supercell = _validate_unitcell_geometry(_parse_poscar(unit_path), pos, supercell)
    frac = np.asarray(pos["atom_positions"], dtype=float)
    symbols_super = tuple(pos["atom_symbols"])
    nat_super = int(len(symbols_super))
    fc = _parse_force_constants(fc_path)
    if fc.shape[0] != nat_super:
        raise ValueError(
            f"Mismatch between POSCAR atoms ({nat_super}) and FORCE_CONSTANTS nat ({fc.shape[0]})."
        )

    if supercell is None:
        n1, n2, n3 = _infer_supercell_repeats(frac=frac, symbols=symbols_super, nat_super=nat_super)
    else:
        n1, n2, n3 = int(supercell[0]), int(supercell[1]), int(supercell[2])
        if n1 <= 0 or n2 <= 0 or n3 <= 0:
            raise ValueError("supercell repeats must be positive integers.")
    nmult = n1 * n2 * n3
    if nat_super % nmult != 0:
        raise ValueError(
            f"nat_super={nat_super} is not divisible by inferred/provided supercell size {n1}x{n2}x{n3}."
        )
    nat_prim = nat_super // nmult

    nvec = np.asarray([n1, n2, n3], dtype=float)
    q = frac * nvec[None, :]
    t = np.floor(q + 1e-8).astype(int)
    r = np.mod(q - t.astype(float), 1.0)
    t[:, 0] %= n1
    t[:, 1] %= n2
    t[:, 2] %= n3

    home_mask = (t[:, 0] == 0) & (t[:, 1] == 0) & (t[:, 2] == 0)
    home_idx = np.flatnonzero(home_mask)
    if int(home_idx.size) != nat_prim:
        raise ValueError(
            "Could not identify primitive home cell atoms from supercell mapping. "
            f"Expected {nat_prim}, found {int(home_idx.size)}."
        )

    # Deterministic basis order: symbol then fractional coordinate.
    home_sorted = sorted(
        [int(v) for v in home_idx.tolist()],
        key=lambda ii: (str(symbols_super[ii]), float(r[ii, 0]), float(r[ii, 1]), float(r[ii, 2])),
    )
    basis_frac = np.asarray([r[ii, :] for ii in home_sorted], dtype=float)
    basis_symbols = [str(symbols_super[ii]) for ii in home_sorted]

    atom_basis = np.full(nat_super, -1, dtype=int)
    for i in range(nat_super):
        sym = str(symbols_super[i])
        ri = r[i, :]
        best_j = None
        best_d = None
        for j in range(nat_prim):
            if basis_symbols[j] != sym:
                continue
            dr = np.mod(ri - basis_frac[j, :] + 0.5, 1.0) - 0.5
            d = float(np.linalg.norm(dr))
            if best_d is None or d < best_d:
                best_d = d
                best_j = j
        if best_j is None or best_d is None or best_d > 5e-5:
            raise ValueError("Failed to map supercell atom to primitive basis with geometric tolerance.")
        atom_basis[i] = int(best_j)

    masses_amu = np.asarray([get_atomic_mass_amu(sym) for sym in basis_symbols], dtype=float)
    mass_scale = _amu_to_qe_mass_factor()
    masses_arr = masses_amu * mass_scale

    ndof = 3 * nat_prim
    block_sum: dict[tuple[int, int, int], np.ndarray] = {}
    multiplicity_count: dict[int, int] = {}
    repeats = np.asarray([n1, n2, n3], dtype=int)
    primitive_lattice = np.asarray(pos["lattice_vectors"], dtype=float) / nvec[:, None]

    for i, s_i in enumerate(home_sorted):
        ti = t[int(s_i)]
        for k in range(nat_super):
            j = int(atom_basis[k])
            cell_delta = t[k] - ti
            basis_delta = basis_frac[j, :] - basis_frac[i, :]
            translations = _shortest_lattice_translations(
                cell_delta=cell_delta,
                basis_delta=basis_delta,
                primitive_lattice=primitive_lattice,
                repeats=repeats,
            )
            if len(translations) == 0:
                raise ValueError("Failed to determine shortest lattice translations for a phonopy atom pair.")
            multiplicity_count[len(translations)] = multiplicity_count.get(len(translations), 0) + 1
            rs = 3 * i
            cs = 3 * j
            fc_block = np.asarray(fc[int(s_i), k], dtype=np.complex128) / float(len(translations))
            for key in translations:
                if key not in block_sum:
                    block_sum[key] = np.zeros((ndof, ndof), dtype=np.complex128)
                block_sum[key][rs : rs + 3, cs : cs + 3] += fc_block

    terms = [
        IFCTerm(dx=int(key[0]), dy=int(key[1]), dz=int(key[2]), block=np.asarray(block_sum[key]))
        for key in sorted(block_sum)
    ]

    fc_scale = _phonopy_fc_to_qe_factor()
    ifc = IFCData(
        masses=masses_arr,
        dof_per_atom=3,
        terms=tuple(
            IFCTerm(dx=int(t.dx), dy=int(t.dy), dz=int(t.dz), block=np.asarray(t.block, dtype=np.complex128) * fc_scale)
            for t in terms
        ),
        units="sqrt(Ry/(2*me*bohr^2))",
        metadata={
            "source_format": "phonopy_force_constants",
            "force_constants_path": str(fc_path),
            "poscar_path": str(pos_path),
            "unitcell_poscar_path": None if unit_path is None else str(unit_path),
            "unitcell_geometry_validated": unit_path is not None,
            "nat_supercell": nat_super,
            "nat_primitive_inferred": nat_prim,
            "nr": (n1, n2, n3),
            "supercell_repeats": (n1, n2, n3),
            "term_generation": "phonopy_shortest_vectors",
            "shortest_vector_multiplicity_counts": dict(sorted(multiplicity_count.items())),
            "shortest_vector_search": "reciprocal_bound_exact_v1",
            "force_constant_unit_source": "eV/Angstrom^2 (phonopy default)",
            "mass_unit_source": "amu",
            "force_constant_unit_converted": "Ry/bohr^2",
            "mass_unit_converted": "2*electron_mass (QE Ry mass unit)",
            "force_constant_scale_to_qe": fc_scale,
            "mass_scale_to_qe": mass_scale,
            "omega_internal_unit": "sqrt(Ry/(2*me*bohr^2))",
        },
        lattice_vectors=primitive_lattice,
        atom_positions=basis_frac,
        atom_symbols=tuple(basis_symbols),
        index_convention="phonopy_shortest_vectors_periodic_gauge",
    )
    validate_ifc_data(ifc)
    return ifc


def _read_force_constants_descriptor(source: dict[str, Any], base_dir: Path) -> IFCData:
    def resolve(value: Any) -> Path | None:
        if value is None:
            return None
        path = Path(value)
        return path if path.is_absolute() else base_dir / path

    force_constants = resolve(source.get("force_constants_path", source.get("path")))
    if force_constants is None:
        raise ValueError("Phonopy source requires force_constants_path/path.")
    poscar = resolve(source.get("supercell_poscar", source.get("poscar_path")))
    unitcell = resolve(source.get("unitcell_poscar"))
    if unitcell is not None and poscar is None:
        raise ValueError("unitcell_poscar requires an explicit supercell_poscar.")
    repeats = source.get("supercell")
    return _build_ifc_from_phonopy_force_constants(
        force_constants_path=force_constants,
        poscar_path=poscar,
        supercell=None if repeats is None else _validate_supercell_repeats(repeats),
        unitcell_poscar_path=unitcell,
    )


def read_phonopy_ifc(source: Any) -> IFCData:
    """Parse phonopy IFC input into IFCData.

    Supported input:
    - ``dict`` with keys ``masses``, ``dof_per_atom``, ``terms``.
    - JSON file path containing the same structure.
    - ``FORCE_CONSTANTS`` text file path with sibling ``SPOSCAR`` or ``POSCAR``.
    - ``dict`` with keys:
      - ``force_constants_path`` (required for raw mode),
      - ``supercell_poscar`` (optional; ``poscar_path`` is an alias),
      - ``unitcell_poscar`` (optional; validates the diagonal supercell),
      - ``supercell`` (optional, 3-int repeats).

    Descriptor JSON paths are relative to that JSON file. Dict paths are
    relative to the working directory. Explicit cell files must share an
    origin and lattice basis; general non-diagonal supercells are unsupported.
    """

    if isinstance(source, (str, Path)):
        p = Path(source)
        if p.is_file() and p.suffix.lower() == ".json":
            payload = _load_source_payload(p)
            if not ("terms" in payload and "masses" in payload):
                if "force_constants_path" in payload or "path" in payload:
                    return _read_force_constants_descriptor(payload, p.resolve().parent)
                raise ValueError(
                    "Unsupported phonopy JSON payload. Expected normalized IFC "
                    "keys ('masses','terms') or force_constants_path/path."
                )
        else:
            return _build_ifc_from_phonopy_force_constants(force_constants_path=p)
    elif isinstance(source, dict):
        if "terms" in source and "masses" in source:
            payload = source
        elif "force_constants_path" in source or "path" in source:
            return _read_force_constants_descriptor(source, Path.cwd())
        else:
            raise ValueError(
                "Unsupported phonopy source dict. Expected normalized IFC payload "
                "or keys 'force_constants_path'/'path'."
            )
    else:
        raise TypeError("Unsupported source type for phonopy reader.")

    terms = tuple(_parse_term(item) for item in payload["terms"])
    ifc = IFCData(
        masses=np.asarray(payload["masses"], dtype=float),
        dof_per_atom=int(payload.get("dof_per_atom", 3)),
        terms=terms,
        units=str(payload.get("units", "unknown")),
        metadata=dict(payload.get("metadata", {})),
        lattice_vectors=(
            np.asarray(payload["lattice_vectors"], dtype=float) if payload.get("lattice_vectors") is not None else None
        ),
        atom_positions=(
            np.asarray(payload["atom_positions"], dtype=float) if payload.get("atom_positions") is not None else None
        ),
        atom_symbols=tuple(payload["atom_symbols"]) if payload.get("atom_symbols") is not None else None,
        index_convention=str(payload.get("index_convention", "layer-major")),
    )
    validate_ifc_data(ifc)
    return ifc
