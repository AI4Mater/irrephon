"""Mechanical representation of a little-group operation.

A displacement Bloch vector e_α(κ | q) transforms as a polar vector and is
permuted among the basis atoms. The nonsymmorphic (or any) translation
enters as the phase exp(2π i q · (x_κ' − R x_κ)), which is exp(2π i q · v)
times a reciprocal-lattice phase. This is the representation Birman uses
to induce the phonon representation of the little group.
"""

from __future__ import annotations

import numpy as np

from .operations import Operation
from .structure import Crystal


def atom_map(crystal: Crystal, op: Operation, tol: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Image of each atom, and the integer L with R x + v ≈ x_image + L.

    `tol` is a Cartesian distance in Å, the same quantity as spglib's symprec.
    The image is the nearest periodic copy in the lattice metric, so an atom
    that crosses 0 and 1 still matches. Matching is species-preserving, and
    the images must be a bijection.
    """
    images = []
    lattices = []
    offsets = _image_offsets()
    for kappa, x in enumerate(crystal.frac):
        raw = op.rotation @ x + op.translation
        best_distance = np.inf
        best_hit = -1
        best_lattice = np.zeros(3)
        for other, name in enumerate(crystal.species):
            if name != crystal.species[kappa]:
                continue
            lattice, distance = _nearest_lattice_image(crystal, raw - crystal.frac[other], offsets)
            if distance < best_distance:
                best_distance = distance
                best_hit = other
                best_lattice = lattice
        if best_hit < 0 or best_distance > tol:
            raise RuntimeError("symmetry operation does not map atoms to atoms")
        images.append(best_hit)
        lattices.append(best_lattice)
    if len(set(images)) != crystal.n_atoms:
        raise RuntimeError("symmetry operation is not a bijection on atoms")
    return np.array(images, dtype=int), np.array(lattices, dtype=float)


def _image_offsets() -> np.ndarray:
    return np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=float)


def _nearest_lattice_image(crystal: Crystal, delta_frac: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, float]:
    """Integer L nearest to delta_frac, measured by ||A (delta_frac − L)||."""
    guess = np.rint(delta_frac)
    candidates = guess + offsets
    cartesian = (delta_frac - candidates) @ crystal.lattice.T
    distances = np.linalg.norm(cartesian, axis=1)
    choice = int(np.argmin(distances))
    return candidates[choice], float(distances[choice])


def cartesian_rotation(crystal: Crystal, op: Operation) -> np.ndarray:
    """Active rotation on Cartesian vectors."""
    # Lattice vectors are stored as columns, so x_cart = A @ x_frac.
    A = crystal.lattice
    return A @ op.rotation.astype(float) @ np.linalg.inv(A)


def mechanical_matrix(crystal: Crystal, op: Operation, q: np.ndarray, translation_phase: bool = True, symprec: float = 1e-5) -> np.ndarray:
    """Unitary 3n×3n matrix of {R | v} on Bloch displacements at q.

    Layout is atom-major: index 3κ+α.
    """
    q = np.asarray(q, dtype=float)
    n = crystal.n_atoms
    gamma = np.zeros((3 * n, 3 * n), dtype=complex)
    images, lattices = atom_map(crystal, op, tol=symprec)
    rot = cartesian_rotation(crystal, op)
    for kappa in range(n):
        kappa_to = int(images[kappa])
        # Ideal phase v − L. Using the stored coordinates instead adds the
        # positional mismatch and breaks the ray representation.
        # "cell" keeps only the atom-dependent lattice part −L. The fractional
        # translation v is a global phase and does not affect Γ D Γ†.
        if translation_phase == "cell":
            phase_arg = -lattices[kappa]
        elif not translation_phase:
            phase_arg = np.zeros(3)
        else:
            phase_arg = op.translation - lattices[kappa]
        phase = np.exp(2j * np.pi * np.dot(q, phase_arg))
        sl = slice(3 * kappa_to, 3 * kappa_to + 3)
        sr = slice(3 * kappa, 3 * kappa + 3)
        gamma[sl, sr] = rot * phase
    return gamma
