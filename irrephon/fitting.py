"""Extract second-order irreducible derivatives from forces.

A displacement ε and the force it produces are related by f = −Φ ε. With
Φ(q) = Σ_a c_a H_a(q) this is a real linear system for the coefficients c_a.
Lone irreducible derivatives use one probe per coefficient. Bundled probes
keep adding displacements until the design matrix has full column rank.
Central differences remove the leading even error in the step Δ.
"""

from __future__ import annotations

import json
import os
import warnings

import numpy as np

from .realspace import check_converged, check_lattice, read_force_table
from .spectra import symmetry_report
from .structure import Crystal
from .symmetry import is_time_reversal_invariant

# A VASP TOTAL-FORCE coordinate printed to five decimals is off by at most
# 5e-6 Å per component, about 1e-5 Å in length. This window accepts that
# printout and still rejects a 0.01 Å step that is wrong by about a percent.
_OUTCAR_TOLERANCE = 2e-5


class ForceFit(tuple):
    """(Φ, rank, residual) with the fit diagnostics on `diagnostics`.

    Unpacking still yields three values. `residual` and `response_norm` are
    the differentiated Bloch response, in eV/Å per unit probe multiplier.
    `raw_force_norm` is the Euclidean norm of the supercell forces that
    entered the differences, in eV/Å. `relative_residual` is residual divided
    by the response norm, or None when that norm is below 1e-8. A small
    residual only says the response lies near the symmetry-allowed space.
    """

    def __new__(cls, phi, rank, residual, diagnostics: dict):
        fit = super().__new__(cls, (phi, int(rank), float(residual)))
        fit.diagnostics = diagnostics
        return fit

    @property
    def relative_residual(self) -> float | None:
        """Residual divided by the response norm, or None for a vanishing response."""
        value = self.diagnostics["relative_residual"]
        return None if value is None else float(value)


def fit_coefficients(
    basis: list[np.ndarray],
    displacements: list[np.ndarray],
    forces: list[np.ndarray],
) -> tuple[np.ndarray, int, float]:
    """Least-squares c in f = −Σ c_a H_a ε. Returns coefficients, rank, and residual.

    Every displacement must have a force of the same shape. An empty basis
    has nothing to pair, so it reports the norm of the measured forces
    instead of a residual of zero.
    """
    if not basis:
        if not forces:
            return np.zeros(0), 0, 0.0
        flat = np.concatenate([np.asarray(force, dtype=complex).reshape(-1) for force in forces])
        return np.zeros(0), 0, float(np.linalg.norm(flat))
    if len(displacements) != len(forces):
        raise ValueError(f"{len(displacements)} displacements and {len(forces)} force arrays")
    _require_matching_samples(basis, displacements, forces)
    rows = []
    targets = []
    for displacement, force in zip(displacements, forces):
        predicted = np.column_stack([-(matrix @ np.asarray(displacement).reshape(-1)) for matrix in basis])
        rows.append(np.vstack([predicted.real, predicted.imag]))
        force_vector = np.asarray(force).reshape(-1)
        targets.append(np.concatenate([np.real(force_vector), np.imag(force_vector)]))
    design = np.vstack(rows)
    target = np.concatenate(targets)
    coefficients, _residual, rank, _singular = np.linalg.lstsq(design, target, rcond=1e-8)
    rebuilt = design @ coefficients
    residual = float(np.linalg.norm(rebuilt - target))
    return coefficients, int(rank), residual


def design_rank(basis: list[np.ndarray], displacements: list[np.ndarray]) -> int:
    """Number of derivatives that forces from these displacements determine."""
    if not basis or not displacements:
        return 0
    rows = []
    for displacement in displacements:
        predicted = np.column_stack([-(matrix @ displacement) for matrix in basis])
        rows.append(np.vstack([predicted.real, predicted.imag]))
    singular = np.linalg.svd(np.vstack(rows), compute_uv=False)
    if singular.size == 0:
        return 0
    return int(np.sum(singular > 1e-8 * max(singular[0], 1.0)))


def bundled_probes(basis: list[np.ndarray]) -> list[np.ndarray]:
    """Real displacements that together determine every coefficient.

    A single pool vector is used when one of them already has full rank, and
    the one with the smallest design condition number is kept. The fixed
    pattern (1, 2, 3, …) is in the pool but is not preferred. Larger sets are
    a few dozen deterministic samples of the minimum size, not a search of
    every pool vector against every other. Cartesian unit vectors are added
    only when those samples do not span.
    """
    if not basis:
        return []
    dimension = basis[0].shape[0]
    pool = _probe_pool(dimension)
    target = len(basis)
    best_probe = None
    best_condition = np.inf
    for probe in pool:
        condition = _design_condition(basis, [probe])
        if condition < best_condition:
            best_condition = condition
            best_probe = probe
    if best_probe is not None and np.isfinite(best_condition):
        return [np.asarray(best_probe, dtype=float)]
    pair = _best_full_rank_pairs(basis, pool, target)
    if pair is not None:
        return pair
    for size in range(3, len(pool) + 1):
        sampled = _best_sampled_subset(basis, pool, size, target, samples=40)
        if sampled is not None:
            return sampled
    return _cartesian_completion(basis, dimension, target)


def forces_from_phi(phi: np.ndarray, displacements: list[np.ndarray]) -> list[np.ndarray]:
    """Harmonic forces -Φu for each displacement."""
    return [-(phi @ displacement) for displacement in displacements]


def reconstruct_phi(basis: list[np.ndarray], coefficients: np.ndarray) -> np.ndarray:
    """Force-constant matrix as the sum of coefficients times basis matrices."""
    values = np.asarray(coefficients, dtype=float).reshape(-1)
    if len(values) != len(basis):
        raise ValueError(f"{len(values)} coefficients for {len(basis)} derivatives")
    if not basis:
        raise ValueError("basis is empty")
    total = np.zeros_like(basis[0])
    for value, matrix in zip(values, basis):
        total += value * matrix
    return total


def central_difference(force_at, displacement: np.ndarray, deltas: tuple[float, ...] = (0.01, 0.02, 0.03)) -> np.ndarray:
    """Derivative of a force from symmetric steps.

    One amplitude returns the ordinary central difference (f(Δu) − f(−Δu)) / (2Δ).
    Two or more distinct positive amplitudes extrapolate that estimate against
    Δ² and return the intercept. A repeated amplitude is not a second point:
    the underdetermined fit is not used. Complex Bloch forces are kept. Real
    and imaginary parts are extrapolated separately.
    """
    amplitudes = _distinct_amplitudes(deltas)
    estimates = []
    for delta in amplitudes:
        plus = np.asarray(force_at(delta * displacement))
        minus = np.asarray(force_at(-delta * displacement))
        estimates.append((plus - minus) / (2.0 * delta))
    if len(amplitudes) == 1:
        return estimates[0]
    stacked = np.stack([estimate.ravel() for estimate in estimates], axis=0)
    design = np.array([[1.0, delta ** 2] for delta in amplitudes])
    complex_values = np.iscomplexobj(stacked)
    intercept = np.zeros(stacked.shape[1], dtype=complex if complex_values else float)
    for column in range(stacked.shape[1]):
        values = stacked[:, column]
        if complex_values:
            real_coefficient, *_rest = np.linalg.lstsq(design, np.real(values), rcond=None)
            imag_coefficient, *_rest = np.linalg.lstsq(design, np.imag(values), rcond=None)
            intercept[column] = real_coefficient[0] + 1j * imag_coefficient[0]
        else:
            coefficient, *_rest = np.linalg.lstsq(design, values, rcond=None)
            intercept[column] = coefficient[0]
    return intercept.reshape(estimates[0].shape)


def derivative_basis(crystal: Crystal, q: np.ndarray, symprec: float = 1e-5) -> list[np.ndarray]:
    """Hermitian matrices that span the symmetry-allowed force constants at q."""
    return symmetry_report(crystal, q, symprec=symprec)["derivative_basis"]


def supercell_force_function(crystal: Crystal, pairs, supercell: np.ndarray):
    """Forces on supercell atoms from real-space pairs.

    `displacement` and the returned forces both have shape (n_cells, n_atoms, 3).
    The hidden pairs are the only place the force constants enter, so a fit can
    call this function without ever seeing Φ(q).
    """
    from .supercell import cells_in_supercell

    supercell = np.asarray(supercell, dtype=float)
    cells = cells_in_supercell(supercell)
    lookup = {tuple(int(value) for value in cell): index for index, cell in enumerate(cells)}
    n_cells = len(cells)
    n_atoms = crystal.n_atoms
    prepared = []
    for pair in pairs:
        cell = np.rint(np.asarray(pair.cell, dtype=float)).astype(int)
        prepared.append((pair.kappa, pair.kappa_prime, cell, np.array(pair.phi, dtype=float)))

    def wrap(cell: np.ndarray) -> int:
        local = np.linalg.solve(supercell, np.asarray(cell, dtype=float))
        local = local - np.floor(local + 1e-8)
        key = tuple(int(value) for value in np.rint(supercell @ local).astype(int))
        if key not in lookup:
            raise RuntimeError(f"supercell image {key} is not in the cell list")
        return lookup[key]

    def evaluate(displacement: np.ndarray) -> np.ndarray:
        disp = np.asarray(displacement, dtype=float).reshape(n_cells, n_atoms, 3)
        forces = np.zeros_like(disp)
        for kappa, kappa_prime, cell, phi in prepared:
            for index, origin in enumerate(cells):
                destination = wrap(origin + cell)
                forces[index, kappa] -= phi @ disp[destination, kappa_prime]
        return forces

    return evaluate


def bloch_force(
    crystal: Crystal,
    supercell: np.ndarray,
    q: np.ndarray,
    probe: np.ndarray,
    force_function,
    deltas: tuple[float, ...] | None = None,
    measurements: list | None = None,
) -> np.ndarray:
    """Bloch force f = −Φ(q) ε from real supercell forces.

    A real probe is displaced along the cosine pattern Re(e^{2π i q·C} ε) only.
    One positive amplitude and its negative partner are two force evaluations,
    which is the count in Fu's Table II. With `deltas` omitted, that amplitude
    is chosen so the largest atom in the pattern moves 0.01 Å. An explicit
    `deltas` is a multiplier on the pattern, not a Cartesian length. Pass more
    amplitudes to extrapolate anharmonic steps. The sine pattern is
    evaluated only for a complex probe. For a real probe away from a
    time-reversal invariant wave vector the cosine response contains both q
    and −q, and the discrete Fourier transform is multiplied by 2. At a
    time-reversal invariant wave vector that factor is 1 and the sine pattern
    is an undisplaced crystal, so it is not evaluated.

    The callback must return forces of shape (n_cells, n_atoms, 3) in
    cell-major order, with finite values. A flat table is not reshaped here.
    """
    from .supercell import cells_in_supercell

    q = np.asarray(q, dtype=float)
    supercell = np.asarray(supercell, dtype=float)
    image = supercell.T @ q
    if np.max(np.abs(image - np.rint(image))) > 1e-6:
        raise ValueError("supercell is not commensurate with q")
    cells = cells_in_supercell(supercell)
    n_atoms = crystal.n_atoms
    expected = (len(cells), n_atoms, 3)
    epsilon = np.asarray(probe, dtype=complex).reshape(n_atoms, 3)
    disp_cos = np.zeros(expected)
    disp_sin = np.zeros(expected)
    for index, cell in enumerate(cells):
        amplitude = np.exp(2j * np.pi * np.dot(q, cell.astype(float))) * epsilon
        disp_cos[index] = np.real(amplitude)
        disp_sin[index] = np.imag(amplitude)
    if deltas is None:
        scales = []
        if float(np.max(np.abs(disp_cos))) >= 1e-10:
            scales.append(amplitude_for_displacement(disp_cos))
        if float(np.max(np.abs(disp_sin))) >= 1e-10:
            scales.append(amplitude_for_displacement(disp_sin))
        if not scales:
            raise ValueError("displacement pattern is zero")
        deltas = (min(scales),)
    checked = _require_force_shape(force_function, expected)
    captured: list[np.ndarray] = []

    def capturing(displacement: np.ndarray) -> np.ndarray:
        force = checked(displacement)
        captured.append(np.asarray(force, dtype=float))
        return force

    cosine_measured = float(np.max(np.abs(disp_cos))) >= 1e-10
    if cosine_measured:
        force_cos = central_difference(capturing, disp_cos, deltas)
    else:
        force_cos = np.zeros(expected)
    real_probe = float(np.max(np.abs(np.imag(epsilon)))) < 1e-10
    sine_vanishes = float(np.max(np.abs(disp_sin))) < 1e-10
    if real_probe or sine_vanishes:
        force_sin = np.zeros(expected)
        scale = 1.0 if is_time_reversal_invariant(q) or sine_vanishes else 2.0
        sine_measured = False
    else:
        force_sin = central_difference(capturing, disp_sin, deltas)
        scale = 1.0
        sine_measured = True
    if measurements is not None:
        raw = np.concatenate([force.reshape(-1) for force in captured]) if captured else np.zeros(0)
        measurements.append(
            {
                "deltas": tuple(float(value) for value in deltas),
                "scale": float(scale),
                "n_atoms": int(n_atoms),
                "cosine": cosine_measured,
                "sine": sine_measured,
                "raw_force_norm": float(np.linalg.norm(raw)) if raw.size else 0.0,
            }
        )
    bloch = np.zeros((n_atoms, 3), dtype=complex)
    for index, cell in enumerate(cells):
        phase = np.exp(-2j * np.pi * np.dot(q, cell.astype(float)))
        bloch += phase * (force_cos[index] + 1j * np.asarray(force_sin[index]))
    bloch *= scale / float(len(cells))
    return bloch.reshape(np.asarray(probe).shape)


def phi_from_force_callback(
    crystal: Crystal,
    q: np.ndarray,
    force_function,
    supercell: np.ndarray,
    symprec: float = 1e-5,
    deltas: tuple[float, ...] | None = None,
    residual_warn: float | None = 0.01,
    residual_raise: float | None = 0.10,
    force_atol: float = 0.0,
) -> ForceFit:
    """Recover Φ(q) from a supercell force callback and the little-group basis.

    The callback is the only source of force constants. The result unpacks as
    Φ, the fitted rank, and the least-squares residual. Diagnostics are on
    the result. Each real probe uses one cosine pattern. `deltas` lists
    multipliers on that pattern. When it is omitted, each probe is scaled so
    its largest atom moves 0.01 Å. A residual above `residual_warn` of the
    differentiated response warns, and one above `residual_raise` raises.
    `force_atol` is an absolute uncertainty on one raw supercell force
    component, in eV/Å. It is propagated through the central difference.
    """
    dimension = 3 * crystal.n_atoms
    basis = derivative_basis(crystal, q, symprec)
    if not basis:
        return _empty_fit(dimension)
    probes = bundled_probes(basis)
    measurements: list[dict] = []
    forces = [
        bloch_force(crystal, supercell, q, probe, force_function, deltas, measurements)
        for probe in probes
    ]
    coefficients, rank, residual = fit_coefficients(basis, probes, forces)
    diagnostics = _require_determined_fit(
        basis,
        probes,
        forces,
        rank,
        residual,
        residual_warn,
        residual_raise,
        force_atol,
        0.01 if deltas is None else _max_displacement(probes, deltas),
        measurements,
    )
    return ForceFit(reconstruct_phi(basis, coefficients), rank, residual, diagnostics)


def reshape_supercell_forces(forces: np.ndarray, n_cells: int, n_atoms: int, permutation: np.ndarray | None = None) -> np.ndarray:
    """(n_sites, 3) forces in cell-major order, as shape (n_cells, n_atoms, 3).

    Cell-major order follows `cells_in_supercell`, and atoms inside a cell
    follow the primitive crystal. `permutation[vasp_index]` is the cell-major
    index when the table was regrouped by species for a POSCAR. An array that
    already has the supercell shape is returned unchanged when no permutation
    is given. A leading block of extra rows is not discarded.
    """
    array = np.asarray(forces, dtype=float)
    expected = n_cells * n_atoms
    if permutation is None and array.shape == (n_cells, n_atoms, 3):
        if not np.all(np.isfinite(array)):
            raise ValueError("force contains a non-finite value")
        return np.array(array, copy=True)
    if array.shape != (expected, 3):
        raise ValueError(f"force shape {array.shape} does not match {(expected, 3)}")
    if not np.all(np.isfinite(array)):
        raise ValueError("force contains a non-finite value")
    if permutation is None:
        ordered = array
    else:
        order = np.asarray(permutation, dtype=int)
        if order.shape != (expected,) or sorted(int(value) for value in order) != list(range(expected)):
            raise ValueError("permutation must reorder every supercell site once")
        ordered = np.zeros_like(array)
        ordered[order] = array
    return ordered.reshape(n_cells, n_atoms, 3)


def vasp_site_permutation(species: list[str]) -> np.ndarray:
    """POSCAR species groups, as indices into the original site list.

    `permutation[vasp_index]` is the index in `species`. Groups follow the
    first occurrence of each name.
    """
    order = []
    for name in species:
        if name not in order:
            order.append(name)
    permutation = [index for name in order for index, item in enumerate(species) if item == name]
    return np.asarray(permutation, dtype=int)


def supercell_crystal(crystal: Crystal, supercell: np.ndarray) -> Crystal:
    """Supercell with sites in cell-major order.

    VASP POSCAR output groups those sites by species. `write_poscar` does that,
    and `vasp_site_permutation` maps the grouped force rows back.
    """
    from .supercell import cells_in_supercell

    cells = cells_in_supercell(supercell)
    species = []
    frac = []
    masses = []
    matrix = np.asarray(supercell, dtype=float)
    for cell in cells:
        for kappa in range(crystal.n_atoms):
            species.append(crystal.species[kappa])
            local = np.linalg.solve(matrix, crystal.frac[kappa] + cell.astype(float))
            frac.append(local)
            masses.append(crystal.masses[kappa])
    lattice = crystal.lattice @ matrix
    return Crystal(lattice, species, np.array(frac), np.array(masses))


def cosine_pattern(crystal: Crystal, supercell: np.ndarray, q: np.ndarray, probe: np.ndarray) -> np.ndarray:
    """Real pattern Re(e^{2π i q·C} ε), in cell-major order.

    `bloch_force` evaluates this pattern at +Δ and −Δ. The sine pattern is not
    part of that list for a real probe.
    """
    from .supercell import cells_in_supercell

    q = np.asarray(q, dtype=float)
    cells = cells_in_supercell(supercell)
    epsilon = np.asarray(probe, dtype=float).reshape(crystal.n_atoms, 3)
    pattern = np.zeros((len(cells), crystal.n_atoms, 3))
    for index, cell in enumerate(cells):
        phase = np.exp(2j * np.pi * np.dot(q, cell.astype(float)))
        pattern[index] = np.real(phase * epsilon)
    return pattern


def amplitude_for_displacement(pattern: np.ndarray, maximum: float = 0.01) -> float:
    """Multiplier that moves the largest atom in `pattern` by `maximum` Å.

    `pattern` is a Cartesian displacement, shaped (n_atoms, 3) or
    (n_cells, n_atoms, 3). The returned number multiplies the whole pattern.
    A zero pattern has no such scale.
    """
    lengths = np.linalg.norm(np.asarray(pattern, dtype=float).reshape(-1, 3), axis=1)
    longest = float(np.max(lengths)) if lengths.size else 0.0
    if not np.isfinite(longest) or longest <= 0.0:
        raise ValueError("displacement pattern is zero")
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise ValueError("maximum displacement must be finite and positive")
    return float(maximum) / longest


def displaced_supercells(crystal: Crystal, supercell: np.ndarray, q: np.ndarray, probe: np.ndarray, delta: float = 0.01) -> list[Crystal]:
    """Supercells for the two force evaluations of one real probe.

    Positions are the ideal supercell plus ±`delta` times the cosine pattern,
    in Cartesian ångströms. `delta` is a multiplier on that pattern.
    `write_poscar` groups species, and `vasp_site_permutation` maps the
    resulting force rows back to this order. The supercell must be
    commensurate with q; otherwise the Bloch sum is not the primitive force.
    """
    q = np.asarray(q, dtype=float)
    supercell = np.asarray(supercell, dtype=float)
    image = supercell.T @ q
    if np.max(np.abs(image - np.rint(image))) > 1e-6:
        raise ValueError("supercell is not commensurate with q")
    host = supercell_crystal(crystal, supercell)
    pattern = cosine_pattern(crystal, supercell, q, probe).reshape(host.n_atoms, 3)
    inverse = np.linalg.inv(host.lattice.T)
    displaced = []
    for sign in (1.0, -1.0):
        cartesian = host.cartesian + sign * delta * pattern
        frac = cartesian @ inverse
        displaced.append(Crystal(host.lattice.copy(), list(host.species), frac, host.masses.copy()))
    return displaced


def callback_from_forces(forces: list[np.ndarray], displacements: list[np.ndarray] | None = None):
    """Callback that returns the force measured on a matching displacement.

    Each force is paired with the displacement that produced it. A later call
    selects that pair by the displacement, so the list order does not matter.
    A bare list of forces is rejected: the step size and the sign are not
    visible in the force arrays, and a residual cannot reveal them. For files
    written by this package, use `callback_from_manifest`.
    """
    if displacements is None:
        raise ValueError("pass the displacement that produced each force, or use callback_from_manifest")
    if len(forces) != len(displacements):
        raise ValueError(f"{len(displacements)} displacements and {len(forces)} force arrays")
    samples = []
    for displacement, force in zip(displacements, forces):
        displacement = np.asarray(displacement, dtype=float)
        force = np.asarray(force, dtype=float)
        if force.shape != displacement.shape:
            raise ValueError(f"force shape {force.shape} does not match displacement shape {displacement.shape}")
        if not np.all(np.isfinite(force)) or not np.all(np.isfinite(displacement)):
            raise ValueError("force contains a non-finite value")
        samples.append((displacement, force))
    used = [False] * len(samples)

    def evaluate(displacement: np.ndarray) -> np.ndarray:
        requested = np.asarray(displacement, dtype=float)
        matches = [
            index
            for index, (stored, _force) in enumerate(samples)
            if stored.shape == requested.shape and np.allclose(stored, requested, atol=1e-6, rtol=0.0)
        ]
        if len(matches) != 1:
            raise ValueError("displacement does not match exactly one prepared force")
        index = matches[0]
        if used[index]:
            raise ValueError("prepared force was used twice")
        used[index] = True
        return samples[index][1]

    return evaluate


def write_displacement_manifest(
    crystal: Crystal,
    q: np.ndarray,
    directory: str,
    supercell: np.ndarray | None = None,
    maximum_displacement: float = 0.01,
    symprec: float = 1e-5,
) -> str:
    """Write every ±Δ supercell and a manifest that names its force file.

    The manifest records the primitive crystal, wave vector, supercell, probe,
    sign, step, cell-major displacement, and the POSCAR path. The step for
    each probe makes the largest atom move `maximum_displacement` ångströms.
    Read the forces back with `callback_from_manifest` or `phi_from_manifest`.
    A directory that already holds a manifest or force files is left unchanged
    unless the new displacements are the same calculation. A phonon fit of DFT
    forces should pass asr="project" to `phonon_spectrum`. That default stays
    "keep", because a harmonic model already satisfies the acoustic sum rule.
    """
    from .supercell import cells_in_supercell, minimum_supercell

    q = np.asarray(q, dtype=float)
    if supercell is None:
        supercell = minimum_supercell(q)
    supercell = np.asarray(supercell, dtype=int)
    image = supercell.astype(float).T @ q
    if np.max(np.abs(image - np.rint(image))) > 1e-6:
        raise ValueError("supercell is not commensurate with q")
    host = supercell_crystal(crystal, supercell)
    permutation = vasp_site_permutation(host.species)
    basis = derivative_basis(crystal, q, symprec)
    probes = bundled_probes(basis)
    records = []
    geometries = []
    inverse = np.linalg.inv(host.lattice.T)
    for probe_index, probe in enumerate(probes):
        pattern = cosine_pattern(crystal, supercell, q, probe)
        delta = amplitude_for_displacement(pattern, maximum_displacement)
        displaced = displaced_supercells(crystal, supercell, q, probe, delta=delta)
        for sign, geometry in ((1.0, displaced[0]), (-1.0, displaced[1])):
            label = f"{probe_index:02d}_{'plus' if sign > 0.0 else 'minus'}"
            poscar_name = f"POSCAR_{label}"
            forces_name = f"FORCES_{label}"
            shift = sign * delta * pattern.reshape(host.n_atoms, 3)
            records.append(
                {
                    "id": label,
                    "probe_index": probe_index,
                    "probe": [float(value) for value in np.asarray(probe, dtype=float).reshape(-1)],
                    "sign": sign,
                    "delta": delta,
                    "displacement": (sign * delta * pattern).tolist(),
                    "reference_frac": host.frac.tolist(),
                    "displaced_frac": ((host.cartesian + shift) @ inverse).tolist(),
                    "poscar": poscar_name,
                    "forces": forces_name,
                }
            )
            geometries.append((poscar_name, geometry))
    singular = _design_singular_values(basis, probes) if probes else np.zeros(0)
    condition = _design_condition(basis, probes) if probes else np.inf
    manifest = {
        "q": [float(value) for value in q],
        "supercell": supercell.astype(int).tolist(),
        "primitive": {
            "lattice": np.asarray(crystal.lattice, dtype=float).tolist(),
            "species": list(crystal.species),
            "frac": np.asarray(crystal.frac, dtype=float).tolist(),
        },
        "species": list(host.species),
        "n_cells": len(cells_in_supercell(supercell)),
        "n_atoms": crystal.n_atoms,
        "n_derivatives": len(basis),
        "condition": None if not np.isfinite(condition) else float(condition),
        "singular_values": [float(value) for value in singular],
        "permutation": [int(value) for value in permutation],
        "records": records,
    }
    os.makedirs(directory, exist_ok=True)
    _refuse_stale_results(directory, manifest)
    for poscar_name, geometry in geometries:
        geometry.write_poscar(os.path.join(directory, poscar_name))
    path = os.path.join(directory, "manifest.json")
    with open(path, "w") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    return path


def callback_from_manifest(directory: str):
    """Forces named by a displacement manifest, matched by the displacement.

    The manifest, not the order of calls, decides which file belongs to which
    step and sign. A requested displacement that is not one of the records
    raises, including a fit that assumes a different step size. An extra force
    file in the directory raises. `assert_complete` raises if a record was
    never used. An OUTCAR block is checked against the geometry reconstructed
    from the probe, sign, and step. A plain three-column table has no
    positions and cannot be checked that way.
    """

    path = os.path.join(directory, "manifest.json")
    with open(path) as handle:
        manifest = json.load(handle)
    _require_manifest_records(manifest, directory)
    records = manifest["records"]
    named = {record["forces"] for record in records}
    for name in os.listdir(directory):
        if name.startswith("FORCES") and name not in named:
            raise ValueError(f"unused force file {name}")
    crystal, _q, supercell = _manifest_frame(manifest)
    host = supercell_crystal(crystal, supercell)
    n_atoms = crystal.n_atoms
    n_cells = host.n_atoms // n_atoms
    permutation = vasp_site_permutation(list(host.species))
    samples = []
    mismatches = []
    amplitudes = []
    for record in records:
        force_path = os.path.join(directory, record["forces"])
        if not os.path.isfile(force_path):
            raise ValueError(f"missing force file {record['forces']}")
        positions, table = read_force_table(force_path, n_cells * n_atoms)
        if positions is not None:
            mismatches.append(_require_force_positions(positions, record, manifest, permutation))
            check_lattice(force_path, host.lattice)
            check_converged(force_path)
        force = reshape_supercell_forces(table, n_cells, n_atoms, permutation)
        displacement = np.asarray(record["displacement"], dtype=float)
        if displacement.shape != force.shape:
            raise ValueError(f"{record['id']} displacement shape {displacement.shape} does not match the supercell")
        amplitudes.append(float(np.max(np.linalg.norm(displacement.reshape(-1, 3), axis=1))))
        samples.append((displacement, force, record["id"]))
    for left in range(len(samples)):
        for right in range(left + 1, len(samples)):
            if np.allclose(samples[left][0], samples[right][0], atol=1e-6, rtol=0.0):
                raise ValueError(f"records {samples[left][2]} and {samples[right][2]} have the same displacement")
    used: set[int] = set()

    def evaluate(displacement: np.ndarray) -> np.ndarray:
        requested = np.asarray(displacement, dtype=float)
        matches = [
            index
            for index, (stored, _force, _name) in enumerate(samples)
            if stored.shape == requested.shape and np.allclose(stored, requested, atol=1e-6, rtol=0.0)
        ]
        if len(matches) != 1:
            raise ValueError("displacement does not match exactly one manifest record")
        index = matches[0]
        if index in used:
            raise ValueError(f"manifest record {samples[index][2]} was used twice")
        used.add(index)
        return samples[index][1]

    def assert_complete() -> None:
        missing = [samples[index][2] for index in range(len(samples)) if index not in used]
        if missing:
            raise ValueError("unused force records: " + ", ".join(missing))

    evaluate.assert_complete = assert_complete
    evaluate.position_mismatch = max(mismatches) if mismatches else None
    smallest = min(amplitudes) if amplitudes else 0.0
    if mismatches and smallest > 0.0:
        evaluate.amplitude_resolution = _OUTCAR_TOLERANCE / smallest
        evaluate.relative_position_mismatch = float(evaluate.position_mismatch) / smallest
        if evaluate.amplitude_resolution > 0.01:
            warnings.warn(
                f"coordinate tolerance {_OUTCAR_TOLERANCE:.3g} Å is {evaluate.amplitude_resolution:.3g} "
                f"of the {smallest:.3g} Å displacement, so the step is not known to 1%",
                UserWarning,
                stacklevel=2,
            )
    else:
        evaluate.amplitude_resolution = None
        evaluate.relative_position_mismatch = None
    return evaluate


def phi_from_manifest(
    crystal: Crystal,
    directory: str,
    symprec: float = 1e-5,
    residual_warn: float | None = 0.01,
    residual_raise: float | None = 0.10,
    force_atol: float = 0.0,
) -> ForceFit:
    """Φ(q) from the probes, steps, and force files named in a manifest.

    The stored probes and per-probe steps are used as written. A new probe
    search or the default step would not be the displacement in the files.
    The crystal, the POSCAR, and an OUTCAR's positions have to match the
    geometry reconstructed from the probe, sign, and step. Every record must
    be used once, and the measurements must determine every derivative.
    A residual above `residual_warn` of the differentiated response warns,
    and one above `residual_raise` raises. `force_atol` is an absolute
    uncertainty on one raw supercell force component, in eV/Å, propagated
    through the central difference. The result unpacks as Φ, rank, and residual.
    """
    path = os.path.join(directory, "manifest.json")
    with open(path) as handle:
        manifest = json.load(handle)
    _require_manifest_crystal(crystal, manifest)
    _require_manifest_records(manifest, directory)
    q = np.asarray(manifest["q"], dtype=float)
    supercell = np.asarray(manifest["supercell"], dtype=int)
    probes = []
    deltas = []
    seen = set()
    for record in manifest["records"]:
        index = int(record["probe_index"])
        if index in seen:
            continue
        seen.add(index)
        probes.append(np.asarray(record["probe"], dtype=float))
        deltas.append(float(record["delta"]))
    callback = callback_from_manifest(directory)
    dimension = 3 * crystal.n_atoms
    basis = derivative_basis(crystal, q, symprec)
    if not basis:
        callback.assert_complete()
        return _empty_fit(dimension)
    if len(probes) == 0:
        raise ValueError("manifest has no displacements for a nonempty derivative basis")
    if len(basis) != int(manifest.get("n_derivatives", len(basis))):
        raise ValueError(
            f"manifest lists {manifest.get('n_derivatives')} derivatives and this crystal has {len(basis)}"
        )
    measurements: list[dict] = []
    forces = [
        bloch_force(crystal, supercell, q, probe, callback, (delta,), measurements)
        for probe, delta in zip(probes, deltas)
    ]
    callback.assert_complete()
    coefficients, rank, residual = fit_coefficients(basis, probes, forces)
    moves = [
        float(np.max(np.linalg.norm(np.asarray(record["displacement"], dtype=float).reshape(-1, 3), axis=1)))
        for record in manifest["records"]
    ]
    diagnostics = _require_determined_fit(
        basis,
        probes,
        forces,
        rank,
        residual,
        residual_warn,
        residual_raise,
        force_atol,
        max(moves) if moves else 0.0,
        measurements,
        callback.position_mismatch,
        callback.amplitude_resolution,
        callback.relative_position_mismatch,
    )
    return ForceFit(reconstruct_phi(basis, coefficients), rank, residual, diagnostics)


def read_geometry(root, host, order, shape, label, shift, seen):
    """Read one static force table in cell-major order for an expected displacement."""
    record = dict(id=label, poscar=f"{label}/POSCAR")
    _require_poscar(root, record, host, shift, order)
    path = root / label / "OUTCAR"
    stat = path.stat()
    key = (stat.st_dev, stat.st_ino)
    if key in seen:
        raise ValueError(f"{label}: reused OUTCAR")
    seen.add(key)
    positions, table = read_force_table(path, host.n_atoms)
    target = (host.cartesian + shift.reshape(-1, 3))[order]
    if positions is None or _cartesian_mismatch(positions, target, host.lattice) > _OUTCAR_TOLERANCE:
        raise ValueError(f"{label}: OUTCAR positions missing or inconsistent")
    check_lattice(path, host.lattice)
    check_converged(path)
    return reshape_supercell_forces(table, shape[0], shape[1], order)


def _empty_fit(dimension: int) -> ForceFit:
    diagnostics = {
        "residual": 0.0,
        "relative_residual": 0.0,
        "below_resolution": False,
        "rank": 0,
        "condition": None,
        "singular_values": [],
        "smallest_singular_value": None,
        "force_norm": 0.0,
        "response_norm": 0.0,
        "raw_force_norm": 0.0,
        "response_allowance": 0.0,
        "coefficient_uncertainty": None,
        "max_displacement": 0.0,
        "position_mismatch": None,
        "relative_position_mismatch": None,
        "amplitude_resolution": None,
    }
    return ForceFit(np.zeros((dimension, dimension), dtype=complex), 0, 0.0, diagnostics)


def _max_displacement(probes: list[np.ndarray], deltas: tuple[float, ...]) -> float:
    amplitude = max(abs(float(value)) for value in deltas)
    largest = 0.0
    for probe in probes:
        epsilon = np.asarray(probe, dtype=complex).reshape(-1, 3)
        lengths = np.linalg.norm(epsilon, axis=1)
        if lengths.size:
            largest = max(largest, amplitude * float(np.max(lengths)))
    return largest


def _difference_gain(deltas: tuple[float, ...]) -> float:
    """Worst-case change in one differentiated component, divided by the raw force tolerance.

    A single central difference is (F(+Δu) − F(−Δu)) / (2Δ). An error of at
    most `force_atol` on each raw force moves that derivative by at most
    `force_atol / Δ`. Several amplitudes use the same bound on the Δ² intercept.
    """
    amplitudes = _distinct_amplitudes(deltas)
    if len(amplitudes) == 1:
        return 1.0 / amplitudes[0]
    design = np.array([[1.0, delta**2] for delta in amplitudes], dtype=float)
    weights = np.linalg.pinv(design)[0]
    return float(sum(abs(float(weight)) / float(delta) for weight, delta in zip(weights, amplitudes)))


def _response_allowance(force_atol: float, measurements: list[dict]) -> float:
    """Bound on the differentiated Bloch residual from a raw force tolerance in eV/Å."""
    if force_atol <= 0.0 or not measurements:
        return 0.0
    squares = 0.0
    for item in measurements:
        patterns = int(bool(item["cosine"])) + int(bool(item["sine"]))
        per_component = abs(float(item["scale"])) * _difference_gain(item["deltas"]) * patterns * force_atol
        squares += (3 * int(item["n_atoms"])) * per_component**2
    return float(np.sqrt(squares))


def _require_determined_fit(
    basis: list[np.ndarray],
    probes: list[np.ndarray],
    forces: list[np.ndarray],
    rank: int,
    residual: float,
    residual_warn: float | None,
    residual_raise: float | None,
    force_atol: float,
    max_displacement: float,
    measurements: list[dict],
    position_mismatch: float | None = None,
    amplitude_resolution: float | None = None,
    relative_position_mismatch: float | None = None,
) -> dict:
    """Reject an underdetermined fit. Warn or raise when the residual is large.

    A short list of measurements can be fit exactly, so a tiny residual does
    not mean the force constants are determined. `fit_coefficients` still
    returns that fit for inspection. Rounding that lies inside the
    symmetry-allowed space also leaves a tiny residual. `force_atol` is a raw
    supercell force tolerance in eV/Å. The least squares itself stays unweighted.
    """
    for name, value in (("residual_warn", residual_warn), ("residual_raise", residual_raise)):
        if value is not None and (not np.isfinite(value) or float(value) < 0.0):
            raise ValueError(f"{name} must be a non-negative finite number or None")
    if not np.isfinite(force_atol) or float(force_atol) < 0.0:
        raise ValueError("force_atol must be finite and non-negative")
    if rank != len(basis):
        raise ValueError(f"Insufficient independent force measurements: rank {rank}, expected {len(basis)}")
    flat = np.concatenate([np.asarray(force, dtype=complex).reshape(-1) for force in forces]) if forces else np.zeros(0)
    response_norm = float(np.linalg.norm(flat)) if flat.size else 0.0
    below_resolution = bool(forces) and response_norm <= 1e-8
    relative = None if below_resolution else float(residual) / response_norm
    allowance = _response_allowance(float(force_atol), measurements)
    raw_force_norm = float(np.sqrt(sum(float(item["raw_force_norm"]) ** 2 for item in measurements))) if measurements else 0.0
    singular = _design_singular_values(basis, probes) if basis and probes else np.zeros(0)
    condition = _design_condition(basis, probes) if basis and probes else np.inf
    smallest = None if singular.size == 0 else float(singular[-1])
    coefficient_uncertainty = None
    if float(force_atol) > 0.0 and smallest is not None and smallest > 0.0:
        coefficient_uncertainty = allowance / smallest
    diagnostics = {
        "residual": float(residual),
        "relative_residual": relative,
        "below_resolution": below_resolution,
        "rank": int(rank),
        "condition": None if not np.isfinite(condition) else float(condition),
        "singular_values": [float(value) for value in singular],
        "smallest_singular_value": smallest,
        "force_norm": response_norm,
        "response_norm": response_norm,
        "raw_force_norm": raw_force_norm,
        "response_allowance": allowance,
        "coefficient_uncertainty": coefficient_uncertainty,
        "max_displacement": float(max_displacement),
        "position_mismatch": None if position_mismatch is None else float(position_mismatch),
        "relative_position_mismatch": None if relative_position_mismatch is None else float(relative_position_mismatch),
        "amplitude_resolution": None if amplitude_resolution is None else float(amplitude_resolution),
    }
    if below_resolution:
        warnings.warn(
            f"differentiated force response norm is {response_norm:.3g}, below 1e-8; relative residual is undefined",
            UserWarning,
            stacklevel=3,
        )
    covered = float(force_atol) > 0.0 and float(residual) <= allowance
    if relative is not None and not covered:
        if residual_raise is not None and relative > float(residual_raise):
            raise ValueError(
                f"force fit residual {residual} is {relative:.4g} of the differentiated response ({response_norm}); "
                f"the limit is {float(residual_raise):.4g}"
            )
        if residual_warn is not None and relative > float(residual_warn):
            warnings.warn(
                f"force fit residual {residual} is {relative:.4g} of the differentiated response ({response_norm})",
                UserWarning,
                stacklevel=3,
            )
    return diagnostics


def _refuse_stale_results(directory: str, manifest: dict) -> None:
    """Leave an existing manifest and its force files in place unless they are this calculation."""
    names = set(os.listdir(directory))
    force_files = sorted(name for name in names if name.startswith("FORCES"))
    manifest_path = os.path.join(directory, "manifest.json")
    has_manifest = os.path.isfile(manifest_path)
    if not has_manifest and not force_files:
        return
    if not has_manifest:
        raise ValueError("directory already contains force files and no displacement manifest")
    with open(manifest_path) as handle:
        existing = json.load(handle)
    if not _same_displacement_manifest(existing, manifest):
        raise ValueError("directory already contains a displacement manifest or force files for a different calculation")


def _same_displacement_manifest(existing: dict, manifest: dict) -> bool:
    primitive = existing.get("primitive")
    other = manifest.get("primitive")
    if primitive is None or other is None:
        return False
    if primitive.get("species") != other.get("species"):
        return False
    if not _arrays_close(primitive.get("lattice"), other.get("lattice")):
        return False
    if not _fractions_close(primitive.get("frac"), other.get("frac")):
        return False
    if not _arrays_close(existing.get("q"), manifest.get("q")):
        return False
    if not _arrays_close(existing.get("supercell"), manifest.get("supercell"), atol=0.0):
        return False
    left = {record["id"]: record for record in existing.get("records", [])}
    right = {record["id"]: record for record in manifest.get("records", [])}
    if set(left) != set(right):
        return False
    for name in left:
        if not _same_record(left[name], right[name]):
            return False
    return True


def _same_record(left: dict, right: dict) -> bool:
    if int(left["probe_index"]) != int(right["probe_index"]):
        return False
    if abs(float(left["sign"]) - float(right["sign"])) > 1e-8:
        return False
    if abs(float(left["delta"]) - float(right["delta"])) > 1e-8:
        return False
    return _arrays_close(left["probe"], right["probe"]) and _arrays_close(left["displacement"], right["displacement"])


def _require_manifest_crystal(crystal: Crystal, manifest: dict) -> None:
    primitive = manifest.get("primitive")
    if not isinstance(primitive, dict):
        raise ValueError("manifest has no primitive crystal")
    lattice = _require_finite_array(primitive.get("lattice"), "manifest lattice")
    frac = _require_finite_array(primitive.get("frac"), "manifest coordinates")
    if list(primitive.get("species", [])) != list(crystal.species):
        raise ValueError("crystal species do not match the displacement manifest")
    if not _arrays_close(lattice, crystal.lattice, atol=1e-5):
        raise ValueError("crystal lattice does not match the displacement manifest")
    if not _fractions_close(frac, crystal.frac, atol=1e-5):
        raise ValueError("crystal coordinates do not match the displacement manifest")


def _require_manifest_records(manifest: dict, directory: str) -> None:
    """Stored geometry, POSCAR, and permutation must match the probe and step.

    The displaced coordinates are rebuilt from the primitive crystal, the
    supercell, the probe, the sign, and the amplitude. A record whose stored
    displacement was edited together with its step, while the coordinates
    still describe the old geometry, fails that comparison.
    """
    crystal, q, supercell = _manifest_frame(manifest)
    host = supercell_crystal(crystal, supercell)
    n_atoms = crystal.n_atoms
    if int(manifest["n_atoms"]) != n_atoms or int(manifest["n_cells"]) != host.n_atoms // n_atoms:
        raise ValueError("manifest supercell size does not match the crystal")
    if list(manifest.get("species", [])) != list(host.species):
        raise ValueError("manifest species do not match the supercell")
    permutation = vasp_site_permutation(list(host.species))
    stored_permutation = _require_finite_array(manifest.get("permutation"), "manifest permutation")
    if (
        stored_permutation.shape != permutation.shape
        or np.max(np.abs(stored_permutation - np.rint(stored_permutation))) > 0.0
        or not np.array_equal(np.rint(stored_permutation).astype(int), permutation)
    ):
        raise ValueError("manifest permutation does not match the species order")
    records = manifest.get("records")
    if not isinstance(records, list):
        raise ValueError("manifest has no displacement records")
    seen_ids: set[str] = set()
    seen_files: set[str] = set()
    for record in records:
        label = str(record["id"])
        if label in seen_ids:
            raise ValueError(f"duplicate displacement record {label}")
        seen_ids.add(label)
        name = record.get("forces")
        if not isinstance(name, str) or not name:
            raise ValueError(f"record {label} has no force file")
        resolved = os.path.realpath(os.path.join(directory, name))
        if resolved in seen_files:
            raise ValueError(f"records share the force file {name}")
        seen_files.add(resolved)
    groups: dict[int, list] = {}
    for record in records:
        groups.setdefault(int(record["probe_index"]), []).append(record)
    for index, group in groups.items():
        signs = [_require_finite_number(record["sign"], f"record {record['id']} sign") for record in group]
        deltas = [_require_finite_number(record["delta"], f"record {record['id']} step") for record in group]
        if len(group) != 2 or not any(abs(sign - 1.0) <= 1e-8 for sign in signs) or not any(abs(sign + 1.0) <= 1e-8 for sign in signs):
            raise ValueError(f"probe {index} needs one positive and one negative displacement")
        if deltas[0] <= 0.0 or deltas[1] <= 0.0:
            raise ValueError(f"probe {index} step must be positive")
        if abs(deltas[0] - deltas[1]) > 1e-8:
            raise ValueError(f"probe {index} has two different steps")
        if not _arrays_close(group[0]["probe"], group[1]["probe"]):
            raise ValueError(f"probe {index} has two different patterns")
        probe = _require_finite_array(group[0]["probe"], f"probe {index}")
        pattern = cosine_pattern(crystal, supercell, q, probe)
        for record, sign, delta in zip(group, signs, deltas):
            label = record["id"]
            expected = sign * delta * pattern
            if not _arrays_close(expected, record["displacement"]):
                raise ValueError(f"record {label} does not match its probe, sign, and step")
            _require_stored_geometry(record, host, expected)
            _require_poscar(directory, record, host, expected, permutation)


def _manifest_frame(manifest: dict) -> tuple[Crystal, np.ndarray, np.ndarray]:
    primitive = manifest.get("primitive")
    if not isinstance(primitive, dict):
        raise ValueError("manifest has no primitive crystal")
    lattice = _require_finite_array(primitive.get("lattice"), "manifest lattice")
    species = list(primitive.get("species", []))
    frac = _require_finite_array(primitive.get("frac"), "manifest coordinates")
    q = _require_finite_array(manifest.get("q"), "manifest wave vector")
    raw = _require_finite_array(manifest.get("supercell"), "manifest supercell")
    if raw.shape != (3, 3) or np.max(np.abs(raw - np.rint(raw))) > 0.0:
        raise ValueError("supercell is not an integer matrix")
    crystal = Crystal(lattice, species, frac, np.ones(len(species)))
    return crystal, q.reshape(3), np.rint(raw).astype(int)


def _require_stored_geometry(record: dict, host: Crystal, displacement: np.ndarray) -> None:
    label = record["id"]
    reference = _require_finite_array(record.get("reference_frac"), f"record {label} reference coordinates")
    displaced = _require_finite_array(record.get("displaced_frac"), f"record {label} displaced coordinates")
    if not _fractions_close(reference, host.frac, atol=1e-8):
        raise ValueError(f"record {label} reference coordinates do not match the supercell")
    expected = host.cartesian + np.asarray(displacement, dtype=float).reshape(-1, 3)
    if displaced.reshape(-1, 3).shape != expected.shape:
        raise ValueError(f"record {label} displaced coordinates do not match its probe, sign, and step")
    stored = displaced.reshape(-1, 3) @ host.lattice.T
    if _cartesian_mismatch(stored, expected, host.lattice) > 1e-6:
        raise ValueError(f"record {label} displaced coordinates do not match its probe, sign, and step")


def _require_poscar(directory: str, record: dict, host: Crystal, displacement: np.ndarray, permutation: np.ndarray) -> None:
    label = record["id"]
    name = record.get("poscar")
    if not isinstance(name, str):
        raise ValueError(f"record {label} has no POSCAR")
    path = os.path.join(directory, name)
    if not os.path.isfile(path):
        raise ValueError(f"record {label} POSCAR is missing")
    try:
        loaded = Crystal.from_poscar(path, masses={species: 1.0 for species in host.species})
    except (OSError, ValueError, IndexError) as exc:
        raise ValueError(f"record {label} POSCAR does not match the displaced structure") from exc
    grouped = [host.species[int(index)] for index in permutation]
    if loaded.species != grouped or not _arrays_close(loaded.lattice, host.lattice, atol=1e-6):
        raise ValueError(f"record {label} POSCAR does not match the displaced structure")
    cell_major = np.empty_like(loaded.frac)
    cell_major[permutation] = loaded.frac
    expected = np.mod((host.cartesian + np.asarray(displacement, dtype=float).reshape(-1, 3)) @ np.linalg.inv(host.lattice.T), 1.0)
    if not _fractions_close(cell_major, expected, atol=1e-8):
        raise ValueError(f"record {label} POSCAR does not match the displaced structure")


def _require_force_positions(positions: np.ndarray, record: dict, manifest: dict, permutation: np.ndarray) -> float:
    """OUTCAR positions must be the geometry implied by the probe, sign, and step.

    The comparison allows a supercell lattice translation. The tolerance is
    `_OUTCAR_TOLERANCE`. When the positive and negative geometries are closer
    than the printout can resolve, the files are rejected instead of being
    treated as checked.
    """
    label = record["id"]
    positions = _require_finite_array(positions, f"{label} positions")
    crystal, q, supercell = _manifest_frame(manifest)
    host = supercell_crystal(crystal, supercell)
    probe = _require_finite_array(record["probe"], f"record {label} probe")
    sign = _require_finite_number(record["sign"], f"record {label} sign")
    delta = _require_finite_number(record["delta"], f"record {label} step")
    displacement = sign * delta * cosine_pattern(crystal, supercell, q, probe)
    span = _pair_separation(displacement)
    if span <= 2.0 * _OUTCAR_TOLERANCE:
        raise ValueError(
            f"{label} positive and negative geometries differ by {span:.3g} Å, "
            f"within the {_OUTCAR_TOLERANCE:.3g} Å coordinate tolerance, "
            "so the force files cannot be told apart"
        )
    ordered = np.zeros_like(positions)
    ordered[np.asarray(permutation, dtype=int)] = positions
    expected = host.cartesian + displacement.reshape(-1, 3)
    if ordered.shape != expected.shape:
        raise ValueError(f"{label} positions do not match the displaced structure")
    mismatch = _cartesian_mismatch(ordered, expected, host.lattice)
    if mismatch > _OUTCAR_TOLERANCE:
        raise ValueError(f"{label} positions do not match the displaced structure")
    return mismatch


def _pair_separation(displacement: np.ndarray) -> float:
    lengths = np.linalg.norm(np.asarray(displacement, dtype=float).reshape(-1, 3), axis=1)
    if lengths.size == 0:
        return 0.0
    return float(2.0 * np.max(lengths))


def _cartesian_mismatch(actual: np.ndarray, expected: np.ndarray, lattice: np.ndarray) -> float:
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(expected)) or not np.all(np.isfinite(lattice)):
        raise ValueError("coordinates are not finite")
    delta = np.asarray(actual, dtype=float) - np.asarray(expected, dtype=float)
    fractional = delta @ np.linalg.inv(np.asarray(lattice, dtype=float).T)
    fractional -= np.rint(fractional)
    mismatch = fractional @ np.asarray(lattice, dtype=float).T
    if len(mismatch) == 0:
        return 0.0
    worst = float(np.max(np.linalg.norm(mismatch, axis=1)))
    if not np.isfinite(worst):
        raise ValueError("coordinates are not finite")
    return worst


def _require_finite_number(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not finite") from exc
    if not np.isfinite(number):
        raise ValueError(f"{label} is not finite")
    return number


def _require_finite_array(value, label: str) -> np.ndarray:
    if value is None:
        raise ValueError(f"{label} is not finite")
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not finite") from exc
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{label} is not finite")
    return array


def _arrays_close(left, right, atol: float = 1e-8) -> bool:
    if left is None or right is None:
        return False
    first = np.asarray(left, dtype=float)
    second = np.asarray(right, dtype=float)
    if first.shape != second.shape:
        return False
    return bool(np.allclose(first, second, atol=atol, rtol=0.0))


def _fractions_close(left, right, atol: float = 1e-8) -> bool:
    if left is None or right is None:
        return False
    first = np.asarray(left, dtype=float)
    second = np.asarray(right, dtype=float)
    if first.shape != second.shape:
        return False
    delta = first - second
    delta -= np.rint(delta)
    return bool(np.max(np.abs(delta)) <= atol)


def _distinct_amplitudes(deltas: tuple[float, ...]) -> list[float]:
    if not deltas:
        raise ValueError("at least one displacement amplitude is required")
    amplitudes = []
    for delta in deltas:
        value = float(delta)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("displacement amplitudes must be finite and positive")
        if all(abs(value - previous) > 1e-12 for previous in amplitudes):
            amplitudes.append(value)
    return amplitudes


def _require_force_shape(force_function, expected: tuple[int, int, int]):
    def checked(displacement: np.ndarray) -> np.ndarray:
        force = np.asarray(force_function(displacement))
        if force.shape != expected:
            raise ValueError(
                f"force shape {force.shape} does not match the supercell shape {expected}. "
                "The order is cells_in_supercell, then primitive-cell atoms. "
                "reshape_supercell_forces converts a flat table in that order."
            )
        if not np.all(np.isfinite(force)):
            raise ValueError("force contains a non-finite value")
        return force

    return checked


def _probe_pool(dimension: int) -> list[np.ndarray]:
    """At most 20 probes: the dense pattern, a few Fu vectors, and LCG probes."""
    dense = np.arange(1, dimension + 1, dtype=float)
    pool = [dense / np.linalg.norm(dense)]
    pool += [_simple_bundled_vector(dimension, measurement) for measurement in range(min(4, dimension))]
    pool += [_deterministic_probe(dimension, seed) for seed in range(15)]
    return pool


def _best_full_rank_pairs(basis: list[np.ndarray], pool: list[np.ndarray], target: int) -> list[np.ndarray] | None:
    best = None
    best_condition = np.inf
    for left in range(len(pool)):
        for right in range(left + 1, len(pool)):
            chosen = [pool[left], pool[right]]
            if design_rank(basis, chosen) < target:
                continue
            condition = _design_condition(basis, chosen)
            if condition < best_condition:
                best_condition = condition
                best = chosen
    if best is None:
        return None
    return [np.asarray(probe, dtype=float) for probe in best]


def _best_sampled_subset(basis, pool, size: int, target: int, samples: int) -> list[np.ndarray] | None:
    best = None
    best_condition = np.inf
    for sample in range(samples):
        chosen = _deterministic_subset(pool, size, sample)
        if design_rank(basis, chosen) < target:
            continue
        condition = _design_condition(basis, chosen)
        if condition < best_condition:
            best_condition = condition
            best = chosen
    if best is None:
        return None
    return [np.asarray(probe, dtype=float) for probe in best]


def _deterministic_subset(pool: list[np.ndarray], size: int, sample: int) -> list[np.ndarray]:
    state = int(sample) + 1
    available = list(range(len(pool)))
    chosen = []
    for _index in range(size):
        state = (1103515245 * state + 12345) % 2**31
        pick = state % len(available)
        chosen.append(pool[available.pop(pick)])
    return chosen


def _cartesian_completion(basis: list[np.ndarray], dimension: int, target: int) -> list[np.ndarray]:
    chosen: list[np.ndarray] = []
    rank = 0
    for index in range(dimension):
        probe = np.zeros(dimension)
        probe[index] = 1.0
        trial_rank = design_rank(basis, chosen + [probe])
        if trial_rank <= rank:
            continue
        chosen.append(probe)
        rank = trial_rank
        if rank >= target:
            return chosen
    raise RuntimeError("bundled probes did not span the irreducible derivatives")


def _deterministic_probe(dimension: int, seed: int) -> np.ndarray:
    state = int(seed) + 1
    values = np.zeros(dimension)
    for index in range(dimension):
        state = (1103515245 * state + 12345) % 2**31
        values[index] = ((state % 1000) - 500) / 500.0
    norm = float(np.linalg.norm(values))
    if norm == 0.0:
        values[0] = 1.0
        norm = 1.0
    return values / norm


def _design_singular_values(basis: list[np.ndarray], displacements: list[np.ndarray]) -> np.ndarray:
    rows = []
    for displacement in displacements:
        predicted = np.column_stack([-(matrix @ np.asarray(displacement).reshape(-1)) for matrix in basis])
        rows.append(np.vstack([predicted.real, predicted.imag]))
    return np.linalg.svd(np.vstack(rows), compute_uv=False)


def _design_condition(basis: list[np.ndarray], displacements: list[np.ndarray]) -> float:
    if not basis or not displacements:
        return np.inf
    singular = _design_singular_values(basis, displacements)
    if singular.size == 0 or singular[0] <= 0.0:
        return np.inf
    if singular[-1] <= 1e-8 * max(float(singular[0]), 1.0):
        return np.inf
    return float(singular[0] / singular[-1])


def _require_matching_samples(basis, displacements, forces) -> None:
    width = basis[0].shape[0] if basis else None
    for displacement, force in zip(displacements, forces):
        left = np.asarray(displacement)
        right = np.asarray(force)
        if left.shape != right.shape:
            raise ValueError(f"displacement shape {left.shape} and force shape {right.shape} differ")
        if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
            raise ValueError("displacement and force must be finite")
        if width is not None and left.size != width:
            raise ValueError(f"displacement has length {left.size}, expected {width}")


def _simple_bundled_vector(dimension: int, measurement: int) -> np.ndarray:
    vector = np.zeros(dimension)
    for index in range(dimension):
        fraction = _bundled_fraction(index + measurement * dimension)
        cartesian = index % 3
        vector[index] = np.cos(2.0 * np.pi * fraction * cartesian)
    norm = np.linalg.norm(vector)
    if norm == 0:
        vector[measurement % dimension] = 1.0
        norm = 1.0
    return vector / norm


def _bundled_fraction(index: int) -> float:
    """Fu's one-dimensional mesh sequence 0, 1/2, 1/3, 2/3, 1/4, 3/4, ..."""
    if index == 0:
        return 0.0
    seen = [0.0]
    denominator = 2
    while len(seen) <= index:
        for numerator in range(1, denominator):
            value = numerator / denominator
            if all(abs(value - previous) > 1e-12 for previous in seen):
                seen.append(value)
        denominator += 1
    return seen[index]
