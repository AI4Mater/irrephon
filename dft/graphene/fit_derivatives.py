"""Recover graphene's six quadratic derivatives from the stored VASP forces.

The displacement is the Cartesian finite difference already in forces.json and
k_forces.json. Its Bloch component at each commensurate wave vector is fit to
irrephon's symmetry-adapted basis, f = −Σ c_a H_a ε. Phonopy is used only
afterwards, as an independent dynamical matrix.

A localized displacement has Bloch amplitude 1/N at every commensurate q.
N is the number of primitive cells. The same 1/N multiplies the displacement and the central-
difference force, and the central difference has already divided by the step,
so the residual is in eV/Å².

At Γ the basis is already restricted to the kernel of uniform translations.
The fitted matrix therefore annihilates a rigid shift. The phonopy matrix is
left as stored. The optical complement of that difference is reported only
at Γ, where a uniform translation is an acoustic mode.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from irrephon.harmonic.dynamical import (
    block_diagonalize,
    dynamical_matrix,
    force_constant_matrix,
    little_group_matrices,
    symmetry_adapted_basis,
)
from irrephon.harmonic.spectra import symmetry_report
from irrephon.symmetry.structure import Crystal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_table_i as reference  # noqa: E402

ROOT = Path(__file__).resolve().parent
STEP = 0.01
K_MATRIX = np.array([[2, -1, 0], [1, 1, 0], [0, 0, 1]], dtype=int)
GAMMA = np.zeros(3)
K_POINT = np.array([1.0 / 3.0, 1.0 / 3.0, 0.0])
K_BAR = np.array([2.0 / 3.0, 2.0 / 3.0, 0.0])


def main() -> None:
    _synthetic_round_trip()
    primitive_cell = reference._load(json.loads((ROOT / "forces.json").read_text())["cells"]["p"])
    k_cell = reference._load(json.loads((ROOT / "k_forces.json").read_text())["cells"]["k"])
    crystal = primitive_cell["crystal"]
    print("Fourier amplitude 1/N for a displacement of one atom")
    gamma = _fit_cell(crystal, primitive_cell, np.eye(3, dtype=int), (GAMMA,))
    k_fit = _fit_cell(crystal, k_cell, K_MATRIX, (GAMMA, K_POINT, K_BAR))
    print("\nphonopy reference, not used in the fit")
    gamma_pairs = reference._force_constants(primitive_cell, crystal, np.eye(3, dtype=int))
    k_pairs = reference._force_constants(k_cell, crystal, K_MATRIX)
    _compare_matrix("primitive Gamma", gamma[0], crystal, gamma_pairs, GAMMA)
    _compare_matrix("K-cell Gamma", k_fit[0], crystal, k_pairs, GAMMA)
    _compare_matrix("K", k_fit[1], crystal, k_pairs, K_POINT)
    _compare_matrix("Kbar", k_fit[2], crystal, k_pairs, K_BAR)


def _fit_cell(crystal: Crystal, cell: dict, supercell: np.ndarray, wavevectors: tuple[np.ndarray, ...]) -> list[dict]:
    sites = _sites(crystal, cell["crystal"].cartesian)
    count = abs(int(round(np.linalg.det(supercell))))
    if len(sites) != count * crystal.n_atoms:
        raise SystemExit(f"{len(sites)} sites for {count} cells")
    responses = {
        "x": _central_difference(cell, "xp", "xm"),
        "z": _central_difference(cell, "zp", "zm"),
    }
    patterns = {"x": _unit_pattern(len(sites), 0), "z": _unit_pattern(len(sites), 2)}
    fitted = []
    label = "primitive" if count == 1 else "K cell"
    print(f"\n{label}, {count} primitive cells, displaced site {sites[0]}")
    for q in wavevectors:
        probes = [_extract(patterns[name], sites, q, count) for name in ("x", "z")]
        forces = [_extract(responses[name], sites, q, count) for name in ("x", "z")]
        result = _fit_one(crystal, q, probes, forces)
        fitted.append(result)
        _print_fit(q, result)
    return fitted


def _fit_one(crystal: Crystal, q: np.ndarray, probes: list[np.ndarray], forces: list[np.ndarray]) -> dict:
    basis = symmetry_report(crystal, q)["derivative_basis"]
    probes = [np.asarray(probe, dtype=complex).reshape(-1) for probe in probes]
    forces = [np.asarray(force, dtype=complex).reshape(-1) for force in forces]
    design = _design(basis, probes)
    target = np.concatenate([_real_imag(force) for force in forces])
    coefficients = np.linalg.lstsq(design, target, rcond=1e-8)[0]
    residual = np.linalg.norm(design @ coefficients - target)
    singular = np.linalg.svd(design, compute_uv=False)
    rank = _rank(basis, probes)
    phi = np.tensordot(coefficients, basis, axes=1)
    norm = float(np.linalg.norm(target))
    return {
        "q": np.asarray(q, dtype=float),
        "phi": phi,
        "coefficients": np.asarray(coefficients, dtype=float),
        "rank": int(rank),
        "expected": len(basis),
        "residual": float(residual),
        "response_norm": norm,
        "relative_residual": None if norm <= 1e-8 else float(residual) / norm,
        "singular_values": np.asarray(singular, dtype=float),
        "condition": singular[0] / singular[-1] if rank == len(basis) else np.inf,
        "derivatives": _derivatives(crystal, q, phi),
        "only_x_rank": _rank(basis, probes[:1]),
        "only_z_rank": _rank(basis, probes[1:]),
    }


def _design(basis: list[np.ndarray], probes: list[np.ndarray]) -> np.ndarray:
    """Real rows of f = −Σ c_a H_a ε, one column per derivative."""
    return np.vstack([np.column_stack([_real_imag(-(h @ probe)) for h in basis]) for probe in probes])


def _rank(basis: list[np.ndarray], probes: list[np.ndarray]) -> int:
    return int(np.linalg.matrix_rank(_design(basis, probes), rtol=1e-8)) if probes else 0


def _print_fit(q: np.ndarray, result: dict) -> None:
    count = result["singular_values"]
    print(
        f"  q {np.array2string(np.asarray(q), precision=4)}  "
        f"rank {result['rank']}/{result['expected']}  "
        f"only-x {result['only_x_rank']}  only-z {result['only_z_rank']}"
    )
    print(f"    singular values {np.array2string(count, precision=6)}")
    condition = result["condition"]
    condition_text = "infinite" if not np.isfinite(condition) else f"{condition:.6g}"
    relative = result["relative_residual"]
    relative_text = "undefined" if relative is None else f"{relative:.6e}"
    print(
        f"    condition {condition_text}  residual {result['residual']:.6e} eV/A^2  "
        f"response {result['response_norm']:.6e}  relative {relative_text}"
    )
    print(f"    coefficients {np.array2string(result['coefficients'], precision=6)}")
    for name, value in result["derivatives"]:
        print(f"    {name:4} {value:.6f} eV/A^2")
    if result["rank"] != result["expected"]:
        print("    rank deficient: these directions do not determine every derivative")


def _compare_matrix(title: str, result: dict, crystal: Crystal, pairs, q: np.ndarray) -> None:
    phi_ref = force_constant_matrix(crystal, pairs, q)
    fitted = _mass_weight(result["phi"], crystal.masses)
    reference_matrix = dynamical_matrix(crystal, pairs, q)
    full = fitted - reference_matrix
    at_gamma = float(np.max(np.abs(np.asarray(result["q"])))) < 1e-8
    print(f"\n{title}")
    if at_gamma:
        print(f"  fit rigid-translation norms {np.array2string(_acoustic_norms(result['phi']), precision=3)} eV/A^2")
        print(f"  phonopy rigid-translation norms {np.array2string(_acoustic_norms(phi_ref), precision=3)} eV/A^2")
        projected = _optical_complement(crystal.n_atoms) @ full @ _optical_complement(crystal.n_atoms)
        optical_text = (
            f"  optical || || {np.linalg.norm(projected):.6e}  max {np.max(np.abs(projected)):.6e}"
        )
    else:
        optical_text = ""
    print(
        f"  dynamical ||fit - phonopy|| {np.linalg.norm(full):.6e}  "
        f"max {np.max(np.abs(full)):.6e}{optical_text}"
    )
    ref_derivatives = dict(_derivatives(crystal, q, phi_ref))
    for name, value in result["derivatives"]:
        reference_value = ref_derivatives[name]
        print(f"  {name:4} fit {value:.6f}  phonopy-path {reference_value:.6f}  difference {value - reference_value:.6e}")


def _synthetic_round_trip() -> None:
    """Forces synthesized from a known Φ must return that Φ.

    The primitive cell checks Γ. The K cell checks a local displacement whose
    Bloch content sits on Γ, K, and K̄ at once, with Φ(K̄) = Φ(K)*.
    """
    crystal = reference._load(json.loads((ROOT / "forces.json").read_text())["cells"]["p"])["crystal"]
    gamma = np.tensordot([4.0, -7.0], symmetry_report(crystal, GAMMA)["derivative_basis"], axes=1)
    k_matrix = np.tensordot([10.0, 20.0, 30.0, 40.0], symmetry_report(crystal, K_POINT)["derivative_basis"], axes=1)
    _recover(crystal, np.eye(3, dtype=int), (GAMMA,), {_key(GAMMA): gamma})
    _recover(
        crystal,
        K_MATRIX,
        (GAMMA, K_POINT, K_BAR),
        {_key(GAMMA): gamma, _key(K_POINT): k_matrix, _key(K_BAR): k_matrix.conj()},
    )


def _recover(crystal: Crystal, supercell: np.ndarray, wavevectors: tuple[np.ndarray, ...], matrices: dict) -> None:
    count = abs(int(round(np.linalg.det(np.asarray(supercell, dtype=float)))))
    sites = _synthetic_sites(crystal, supercell)
    for axis in (0, 2):
        pattern = _unit_pattern(len(sites), axis)
        response = _force_from_bloch(pattern, sites, matrices, count)
        for q in wavevectors:
            probe = _extract(pattern, sites, q, count)
            force = _extract(response, sites, q, count)
            residual = np.linalg.norm(force.reshape(-1) + matrices[_key(q)] @ probe.reshape(-1))
            if residual > 1e-6:
                raise SystemExit(f"Bloch force law failed at {q}, residual {residual}")
    for q in wavevectors:
        local_probes = []
        forces = []
        for axis in (0, 2):
            pattern = _unit_pattern(len(sites), axis)
            response = _force_from_bloch(pattern, sites, matrices, count)
            local_probes.append(_extract(pattern, sites, q, count))
            forces.append(_extract(response, sites, q, count))
        result = _fit_one(crystal, q, local_probes, forces)
        if result["rank"] != result["expected"]:
            raise SystemExit(f"synthetic measurement is rank {result['rank']} of {result['expected']} at {q}")
        found = dict(result["derivatives"])
        for name, value in _derivatives(crystal, q, matrices[_key(q)]):
            if name not in found or abs(found[name] - value) > 1e-6:
                raise SystemExit(f"recovered {found.get(name)} for {name} at {q}, expected {value}")


def _force_from_bloch(pattern: np.ndarray, sites: list[dict], matrices: dict, count: int) -> np.ndarray:
    """Inverse Bloch sum. The forward transform carries the 1/N."""
    response = np.zeros_like(pattern)
    for key, phi in matrices.items():
        q = _q_from_key(key)
        amplitude = _plain_fourier(pattern, sites, q, count)
        force = -(phi @ amplitude.reshape(-1)).reshape(amplitude.shape)
        for row, site in zip(response, sites):
            phase = np.exp(2j * np.pi * np.dot(q, site["cell"]))
            row += np.real(phase * force[site["kappa"]])
    return response


def _derivatives(crystal: Crystal, q: np.ndarray, phi: np.ndarray) -> list[tuple[str, float]]:
    host, matrix = _gauge_to_center(crystal, q, phi) if _is_k(q) else (crystal, phi)
    labeled = []
    for name, _block, value in _labeled_blocks(host, q, matrix):
        if name == "acoustic":
            continue
        labeled.append((name, value))
    return labeled


def _gauge_to_center(crystal: Crystal, q: np.ndarray, phi: np.ndarray) -> tuple[Crystal, np.ndarray]:
    """Move the Bloch phase to the hexagon center.

    Pair cells change by the integer wrap of each atom, so
    Φ'(κ, κ') = exp(2π i q·(s_κ' − s_κ)) Φ(κ, κ'). The Cartesian
    eigenvalues are unchanged. The little-group traces become ordinary
    D3h characters only after this phase is removed.
    """
    origin = np.array([2.0 / 3.0, 1.0 / 3.0, 0.0])
    raw = crystal.frac - origin
    stored = np.mod(raw, 1.0)
    stored = np.where(np.abs(stored - 1.0) < 1e-10, 0.0, stored)
    shifts = np.rint(raw - stored).astype(int)
    gauged = np.array(phi, dtype=complex, copy=True)
    n_atoms = crystal.n_atoms
    for left in range(n_atoms):
        for right in range(n_atoms):
            phase = np.exp(2j * np.pi * np.dot(q, shifts[right] - shifts[left]))
            gauged[3 * left : 3 * left + 3, 3 * right : 3 * right + 3] *= phase
    shifted = Crystal(crystal.lattice, list(crystal.species), stored, crystal.masses.copy())
    return shifted, gauged


def _labeled_blocks(crystal: Crystal, q: np.ndarray, phi: np.ndarray):
    blocks = symmetry_adapted_basis(crystal, q)
    operations, _matrices = little_group_matrices(crystal, q)
    reduced = block_diagonalize(phi, blocks)
    found = []
    for block, (_label, matrix, _partners) in zip(blocks, reduced):
        value = _scalar(matrix)
        if _is_k(q):
            name = _k_name(crystal, operations, block.character)
        else:
            name = _gamma_name(block.basis)
        found.append((name, block, value))
    return found


def _k_name(crystal: Crystal, operations, character: np.ndarray) -> str:
    observed = {}
    for index, operation in enumerate(operations):
        name = reference._class_name(crystal, operation)
        value = complex(character[index])
        if abs(value.imag) > 1e-6:
            raise SystemExit(f"{name} character is complex in the hexagon-center setting")
        previous = observed.get(name)
        if previous is not None and abs(previous - value.real) > 1e-4:
            raise SystemExit(f"{name} character is not constant")
        observed[name] = float(value.real)
    return reference._match_d3h(observed)


def _gamma_name(basis: np.ndarray) -> str:
    if _translation_weight(basis) > 0.5:
        return "acoustic"
    weight = float(np.sum(np.abs(basis[2::3, :]) ** 2))
    total = float(np.sum(np.abs(basis) ** 2))
    if weight / total > 0.9:
        return "B2g"
    if weight / total < 0.1:
        return "E2g"
    raise SystemExit(f"Gamma mode is neither in-plane nor out-of-plane, z weight {weight / total}")


def _translation_weight(basis: np.ndarray) -> float:
    n_atoms = basis.shape[0] // 3
    largest = 0.0
    for axis in range(3):
        vector = np.zeros(basis.shape[0])
        vector[axis::3] = 1.0 / np.sqrt(n_atoms)
        largest = max(largest, float(np.linalg.norm(basis.conj().T @ vector)))
    return largest


def _extract(pattern: np.ndarray, sites: list[dict], q: np.ndarray, count: int) -> np.ndarray:
    """Bloch component of one localized displacement. The amplitude is 1/N."""
    return _plain_sum(pattern, sites, q) / count


def _plain_fourier(pattern: np.ndarray, sites: list[dict], q: np.ndarray, count: int) -> np.ndarray:
    return _extract(pattern, sites, q, count)


def _plain_sum(pattern: np.ndarray, sites: list[dict], q: np.ndarray) -> np.ndarray:
    n_atoms = max(site["kappa"] for site in sites) + 1
    total = np.zeros((n_atoms, 3), dtype=complex)
    for row, site in zip(pattern, sites):
        phase = np.exp(-2j * np.pi * np.dot(q, site["cell"]))
        total[site["kappa"]] += phase * row
    return total


def _sites(crystal: Crystal, cartesian: np.ndarray) -> list[dict]:
    found = []
    for position in np.asarray(cartesian, dtype=float):
        fractional = np.linalg.solve(crystal.lattice, position)
        best = None
        for kappa, base in enumerate(crystal.frac):
            delta = fractional - base
            cell = np.rint(delta)
            error = float(np.max(np.abs(delta - cell)))
            if best is None or error < best[0]:
                best = (error, kappa, cell.astype(int))
        if best is None or best[0] > 1e-5:
            raise SystemExit(f"supercell site {position} is not a primitive image")
        found.append({"kappa": best[1], "cell": best[2]})
    return found


def _synthetic_sites(crystal: Crystal, supercell: np.ndarray) -> list[dict]:
    from irrephon.symmetry.supercell import cells_in_supercell

    sites = []
    for cell in cells_in_supercell(np.asarray(supercell, dtype=float)):
        for kappa in range(crystal.n_atoms):
            sites.append({"kappa": kappa, "cell": np.asarray(cell, dtype=int)})
    return sites


def _central_difference(cell: dict, plus: str, minus: str) -> np.ndarray:
    return (cell["jobs"][plus]["forces"] - cell["jobs"][minus]["forces"]) / (2.0 * STEP)


def _unit_pattern(n_sites: int, axis: int) -> np.ndarray:
    pattern = np.zeros((n_sites, 3), dtype=float)
    pattern[0, axis] = 1.0
    return pattern


def _acoustic_norms(phi: np.ndarray) -> np.ndarray:
    norms = []
    for axis in range(3):
        vector = np.zeros(phi.shape[0])
        vector[axis::3] = 1.0
        norms.append(float(np.linalg.norm(phi @ vector)))
    return np.asarray(norms)


def _optical_complement(n_atoms: int) -> np.ndarray:
    vectors = []
    for axis in range(3):
        vector = np.zeros(3 * n_atoms)
        vector[axis::3] = 1.0 / np.sqrt(n_atoms)
        vectors.append(vector)
    translations = np.column_stack(vectors)
    return np.eye(3 * n_atoms) - translations @ translations.T


def _mass_weight(phi: np.ndarray, masses: np.ndarray) -> np.ndarray:
    weights = 1.0 / np.sqrt(np.repeat(masses, 3))
    return weights[:, None] * phi * weights[None, :]


def _scalar(matrix: np.ndarray) -> float:
    values = np.linalg.eigvalsh(np.asarray(matrix, dtype=complex)).real
    if np.max(values) - np.min(values) > 1e-6:
        raise SystemExit(f"irrep block is not one derivative: {values}")
    return float(values[0])


def _real_imag(force: np.ndarray) -> np.ndarray:
    flat = np.asarray(force, dtype=complex).reshape(-1)
    return np.concatenate([flat.real, flat.imag])


def _is_k(q: np.ndarray) -> bool:
    point = np.mod(np.asarray(q, dtype=float), 1.0)
    return float(np.linalg.norm(point[:2])) > 1e-8


def _key(q: np.ndarray) -> tuple:
    return tuple(np.round(np.mod(np.asarray(q, dtype=float), 1.0), 8))


def _q_from_key(key: tuple) -> np.ndarray:
    return np.asarray(key, dtype=float)


if __name__ == "__main__":
    main()
