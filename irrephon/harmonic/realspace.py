"""Real-space force constants: acoustic sum rule, symmetrization, and model forces.

The acoustic sum rule is a condition on the pair force constants,
sum_{R, κ'} Φ(κ, κ'; R) = 0. Correcting one Fourier component at Γ leaves
a jump in the acoustic branches as q moves away from Γ.
"""

from __future__ import annotations

import numpy as np

from ..symmetry.mechanical import atom_map, cartesian_rotation
from ..symmetry.structure import Crystal
from ..symmetry.supercell import cells_in_supercell
from .dynamical import Pair


def pair_acoustic_residual(pairs: list[Pair], n_atoms: int) -> float:
    """Frobenius norm of sum_{R, κ'} Φ(κ, κ'; R). Zero when translations are free."""
    return float(np.linalg.norm(_pair_sum(pairs, n_atoms)))


def reindex_pairs(pairs: list[Pair], shifts: np.ndarray) -> list[Pair]:
    """Move pair cells after atoms are wrapped by integer lattice vectors.

    If atom κ is stored as x_κ - s_κ, the cell index from κ to κ' changes by
    s_κ' - s_κ. That keeps the Cartesian bond attached to the same atoms.
    """
    shifts = np.asarray(shifts, dtype=int)
    reindexed = []
    for pair in pairs:
        cell = np.rint(np.asarray(pair.cell, dtype=float)).astype(int)
        cell = cell + shifts[pair.kappa_prime] - shifts[pair.kappa]
        reindexed.append(Pair(pair.kappa, pair.kappa_prime, cell.astype(float), np.array(pair.phi, dtype=float)))
    return reindexed


def enforce_acoustic_sum_rule(pairs: list[Pair], n_atoms: int) -> list[Pair]:
    """Enforce sum_{κ', R} Φ(κ, κ'; R) = 0 without breaking reciprocity.

    The symmetric part of each row sum is absorbed by the on-site block, which
    is itself symmetric. An antisymmetric remainder is moved onto off-site
    pairs. A pair and its partner Φ(κ', κ; −R) = Φ(κ, κ'; R)^T are corrected
    together, so reciprocity is kept. The projection raises if the pairs that
    exist cannot carry that remainder.
    """
    total = _pair_sum(pairs, n_atoms)
    onsite = np.zeros((n_atoms, 3, 3))
    offsite: list[Pair] = []
    for pair in pairs:
        cell = np.rint(np.asarray(pair.cell, dtype=float)).astype(int)
        if pair.kappa == pair.kappa_prime and np.all(cell == 0):
            onsite[pair.kappa] += np.array(pair.phi, dtype=float)
        else:
            offsite.append(pair)
    for kappa in range(n_atoms):
        symmetric_error = 0.5 * (total[kappa] + total[kappa].T)
        onsite[kappa] = 0.5 * (onsite[kappa] + onsite[kappa].T) - symmetric_error
    corrected = list(offsite)
    for kappa in range(n_atoms):
        corrected.append(Pair(kappa, kappa, np.zeros(3), onsite[kappa]))
    residual = _pair_sum(corrected, n_atoms)
    if np.linalg.norm(residual) < 1e-8:
        return corrected
    corrected = _project_antisymmetric_residual(corrected, residual, n_atoms)
    leftover = float(np.linalg.norm(_pair_sum(corrected, n_atoms)))
    if leftover > 1e-6:
        raise ValueError(f"acoustic sum rule residual is {leftover}")
    return corrected


def symmetrize_force_constants(crystal: Crystal, pairs: list[Pair], symprec: float = 1e-5) -> list[Pair]:
    """Average Φ over the space group. A small symmetry-breaking noise is removed."""
    from ..symmetry.operations import space_group_operations

    operations = space_group_operations(crystal, symprec)
    mapped = []
    for operation in operations:
        images, lattices = atom_map(crystal, operation, tol=symprec)
        mapped.append((operation, images, lattices, cartesian_rotation(crystal, operation)))
    accumulated: dict[tuple, np.ndarray] = {}
    for pair in pairs:
        for operation, images, lattices, rotation in mapped:
            origin = int(images[pair.kappa])
            image = int(images[pair.kappa_prime])
            cell = lattices[pair.kappa_prime] + operation.rotation @ np.asarray(pair.cell, dtype=float) - lattices[pair.kappa]
            cell = np.rint(cell).astype(int)
            phi = rotation @ pair.phi @ rotation.T
            key = (origin, image, int(cell[0]), int(cell[1]), int(cell[2]))
            accumulated[key] = accumulated.get(key, 0.0) + phi
    scale = float(len(operations))
    scaled = {key: value / scale for key, value in accumulated.items()}
    return _enforce_reciprocity(scaled)


def _enforce_reciprocity(accumulated: dict[tuple, np.ndarray]) -> list[Pair]:
    """Replace each pair and its partner by the average of Φ and Φ_partner^T.

    A missing partner is set from Φ^T. Treating it as zero would halve the
    pair. On-site blocks are symmetric because they are their own partners.
    """
    seen: set[tuple] = set()
    symmetrized = []
    for key, phi in accumulated.items():
        if key in seen:
            continue
        origin, image, c0, c1, c2 = key
        partner = (image, origin, -c0, -c1, -c2)
        seen.add(key)
        if partner == key:
            averaged = 0.5 * (phi + phi.T)
            symmetrized.append(Pair(origin, image, np.array([c0, c1, c2], dtype=float), averaged))
            continue
        if partner in accumulated:
            averaged = 0.5 * (phi + accumulated[partner].T)
            seen.add(partner)
        else:
            averaged = np.array(phi, dtype=float)
        symmetrized.append(Pair(origin, image, np.array([c0, c1, c2], dtype=float), averaged))
        symmetrized.append(Pair(image, origin, np.array([-c0, -c1, -c2], dtype=float), averaged.T))
    return symmetrized


def _project_antisymmetric_residual(pairs: list[Pair], residual: np.ndarray, n_atoms: int) -> list[Pair]:
    """Minimum-norm off-site correction that cancels `residual` and keeps reciprocity."""
    accumulated: dict[tuple, np.ndarray] = {}
    for pair in pairs:
        cell = tuple(int(value) for value in np.rint(np.asarray(pair.cell, dtype=float)))
        key = (pair.kappa, pair.kappa_prime, cell)
        accumulated[key] = accumulated.get(key, 0.0) + np.array(pair.phi, dtype=float)
    seen: set[tuple] = set()
    links = []
    for key in list(accumulated):
        if key in seen:
            continue
        kappa, kappa_prime, cell = key
        partner = (kappa_prime, kappa, tuple(-np.asarray(cell, dtype=int)))
        seen.add(key)
        if partner != key:
            seen.add(partner)
        if kappa != kappa_prime:
            links.append(key)
    if not links:
        raise ValueError("acoustic sum rule residual is antisymmetric and no off-site pair can carry it")
    design = np.zeros((n_atoms * 9, len(links) * 9))
    for link_index, (kappa, kappa_prime, _cell) in enumerate(links):
        for row in range(3):
            for col in range(3):
                unknown = link_index * 9 + row * 3 + col
                design[kappa * 9 + row * 3 + col, unknown] += 1.0
                # The partner receives C^T, so column (col, row) of C hits (row, col) there.
                design[kappa_prime * 9 + row * 3 + col, link_index * 9 + col * 3 + row] += 1.0
    target = -np.asarray(residual, dtype=float).reshape(n_atoms * 9)
    correction, *_rest = np.linalg.lstsq(design, target, rcond=1e-10)
    if np.linalg.norm(design @ correction - target) > 1e-6:
        raise ValueError("acoustic sum rule residual is antisymmetric and no off-site pair can carry it")
    for link_index, key in enumerate(links):
        matrix = correction[link_index * 9 : (link_index + 1) * 9].reshape(3, 3)
        kappa, kappa_prime, cell = key
        partner = (kappa_prime, kappa, tuple(-np.asarray(cell, dtype=int)))
        accumulated[key] = accumulated.get(key, 0.0) + matrix
        accumulated[partner] = accumulated.get(partner, 0.0) + matrix.T
    projected = []
    for (kappa, kappa_prime, cell), phi in accumulated.items():
        projected.append(Pair(kappa, kappa_prime, np.array(cell, dtype=float), phi))
    return projected


def _pair_sum(pairs: list[Pair], n_atoms: int) -> np.ndarray:
    total = np.zeros((n_atoms, 3, 3))
    for pair in pairs:
        total[pair.kappa] += pair.phi
    return total


def supercell_force_function(crystal: Crystal, pairs, supercell: np.ndarray):
    """Forces on supercell atoms from real-space pairs.

    `displacement` and the returned forces both have shape (n_cells, n_atoms, 3).
    The hidden pairs are the only place the force constants enter, so a fit can
    call this function without ever seeing Φ(q).
    """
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
