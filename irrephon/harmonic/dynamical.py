"""Dynamical matrix and its little-group block form.

D(q) is built from Cartesian force constants Φ. In the symmetry-adapted
basis of the mechanical representation it is block diagonal, with one
Hermitian block of order equal to the multiplicity of each little-group
irrep. Those blocks are the second-order space-group irreducible
derivatives of Fu et al.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..symmetry.labels import name_blocks
from ..symmetry.mechanical import mechanical_matrix
from ..symmetry.operations import (
    Operation,
    clean_wavevector,
    little_group,
    space_group_operations,
    warn_rounded_wavevector,
)
from ..symmetry.reduce import IrrepBlock, assign_time_reversal, reduce_representation
from ..symmetry.structure import Crystal
from .modes import EV_OVER_AMU_TO_THZ2


@dataclass
class Pair:
    """Force constant Φ between atom κ in the home cell and atom κ' in `cell`."""

    kappa: int
    kappa_prime: int
    cell: np.ndarray  # three integers, primitive-cell lattice
    phi: np.ndarray  # (3, 3) Cartesian, ∂²V / ∂u(κ) ∂u(κ')


@dataclass
class DerivativeBlock:
    """One unweighted irreducible derivative, in the original displacement space.

    `basis` columns are the symmetry-adapted Cartesian displacements, laid out
    as copy × partner, the same order as `IrrepBlock.basis`. At Γ this basis
    is orthogonal to the three uniform translations. `matrix` is the
    multiplicity × multiplicity Hermitian block of Φ (eV/Å²). `label` and
    `character` are those of the matching irrep of the full mechanical
    representation, not a separately numbered optical reduction. The characters
    contain the phase exp(2πi q·w) of the translation w of each operation.
    Those of `symmetry_report` do not.
    """

    label: str
    character: np.ndarray
    multiplicity: int
    matrix: np.ndarray
    basis: np.ndarray


@dataclass
class QPointResult:
    """Phonons and symmetry analysis at one wavevector.

    Attributes
    ----------
    q
        Reduced wavevector.
    frequencies
        Frequencies in THz, negative for unstable modes.
    eigenvectors
        Mass-weighted eigenvectors in columns.
    irreps
        Irrep label of each mode.
    blocks
        Irreps of the mechanical representation with their bases.
    derivatives
        One `DerivativeBlock` per irrep that is not purely acoustic.
    dynamical
        Mass-weighted dynamical matrix in eV/Å²/amu.
    asr_residual
        Residual of the acoustic sum rule.
    tensor_adjustment
        Changes made to the Born charges and dielectric tensor, or None.
    """

    q: np.ndarray
    frequencies: np.ndarray  # THz if Φ is in eV/Å² and masses in amu; see `frequencies`
    eigenvectors: np.ndarray
    irreps: list[str]
    blocks: list[IrrepBlock]
    derivatives: list  # DerivativeBlock, one per irrep that is not purely acoustic
    dynamical: np.ndarray
    asr_residual: float = 0.0
    tensor_adjustment: dict | None = None


def force_constant_matrix(crystal: Crystal, pairs: list[Pair], q: np.ndarray) -> np.ndarray:
    """Fourier transform of Φ, without mass weighting. Units are those of Φ."""
    q = np.asarray(q, dtype=float)
    n = crystal.n_atoms
    matrix = np.zeros((3 * n, 3 * n), dtype=complex)
    for pair in pairs:
        phase = np.exp(2j * np.pi * np.dot(q, pair.cell))
        r = slice(3 * pair.kappa, 3 * pair.kappa + 3)
        c = slice(3 * pair.kappa_prime, 3 * pair.kappa_prime + 3)
        matrix[r, c] += pair.phi * phase
    return hermitian_part(matrix)


def dynamical_matrix(crystal: Crystal, pairs: list[Pair], q: np.ndarray) -> np.ndarray:
    """Mass-weighted dynamical matrix, M^{-1/2} Φ(q) M^{-1/2}."""
    phi = force_constant_matrix(crystal, pairs, q)
    weights = 1.0 / np.sqrt(np.repeat(crystal.masses, 3))
    return weights[:, None] * phi * weights[None, :]


def hermitian_part(matrix: np.ndarray) -> np.ndarray:
    anti = 0.5 * (matrix - matrix.conj().T)
    herm = 0.5 * (matrix + matrix.conj().T)
    scale = max(1.0, np.linalg.norm(herm))
    if np.linalg.norm(anti) > 1e-6 * scale:
        raise ValueError("force constants do not produce a Hermitian dynamical matrix")
    return herm


def little_group_matrices(crystal: Crystal, q: np.ndarray, symprec: float = 1e-5) -> tuple[list[Operation], list[np.ndarray]]:
    """Operations of the little group of q and their mechanical representation matrices."""
    q = clean_wavevector(q)
    parent = space_group_operations(crystal, symprec)
    ops = little_group(parent, q)
    warn_rounded_wavevector(parent, q, len(ops))
    matrices = [mechanical_matrix(crystal, op, q, symprec=symprec) for op in ops]
    return ops, matrices


def assert_dynamical_symmetry(dynamical: np.ndarray, matrices: list[np.ndarray], tol: float = 1e-5) -> None:
    """Refuse a reduction that would drop matrix elements the little group does not allow."""
    scale = max(1.0, np.linalg.norm(dynamical))
    for matrix in matrices:
        residual = matrix @ dynamical @ matrix.conj().T - dynamical
        if np.linalg.norm(residual) > tol * scale:
            raise ValueError("dynamical matrix is not invariant under its little group")


def symmetry_adapted_basis(crystal: Crystal, q: np.ndarray, symprec: float = 1e-5) -> list[IrrepBlock]:
    """Irreps of the mechanical representation at q, with partner bases and time-reversal degeneracy."""
    operations, matrices = little_group_matrices(crystal, q, symprec)
    blocks = name_blocks(reduce_representation(matrices), crystal, clean_wavevector(q), operations, symprec=symprec)
    return assign_time_reversal(blocks, matrices, q, crystal=crystal, symprec=symprec)


def block_diagonalize(dynamical: np.ndarray, blocks: list[IrrepBlock]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Return (label, multiplicity-sized Hermitian block, partner basis) per irrep.

    Rows of one irrep give identical blocks (Wigner–Eckart). The eigenvalue of
    the block is therefore `dimension`-fold degenerate.
    """
    out = []
    for block in blocks:
        # basis layout: for copy c and partner p, column c*dimension + p
        d = block.dimension
        m = block.multiplicity
        # Use the first partner of every copy. They transform the same way,
        # so the dynamical matrix among them is the irreducible block.
        columns = [block.basis[:, c * d] for c in range(m)]
        basis = np.column_stack(columns)
        reduced = basis.conj().T @ dynamical @ basis
        reduced = 0.5 * (reduced + reduced.conj().T)
        out.append((block.label, reduced, basis))
    return out


def eigenvalues_to_thz(eigenvalues: np.ndarray) -> np.ndarray:
    """Signed square root, in THz, of mass-weighted eigenvalues in eV/Å²/amu."""
    scaled = np.real(eigenvalues) * EV_OVER_AMU_TO_THZ2
    return np.sign(scaled) * np.sqrt(np.abs(scaled))


def central_force_model(crystal: Crystal, bond: float, stiffness: float, cutoff_pad: float = 0.15) -> list[Pair]:
    """Pairwise central springs of `stiffness` (eV/Å²) out to `bond` + pad.

    The on-site block is fixed by the acoustic sum rule.
    """
    n = crystal.n_atoms
    cart = crystal.cartesian
    reach = bond + cutoff_pad + 2.0 * np.max(np.linalg.norm(cart, axis=1))
    # Lattice vectors are columns, so a Cartesian vector r has cell index L^{-1} r.
    span = np.ceil(np.sum(np.abs(np.linalg.inv(crystal.lattice)), axis=1) * reach).astype(int) + 1
    cells = []
    cell_index = []
    for i in range(-int(span[0]), int(span[0]) + 1):
        for j in range(-int(span[1]), int(span[1]) + 1):
            for k in range(-int(span[2]), int(span[2]) + 1):
                cell = np.array([i, j, k], dtype=float)
                cells.append(crystal.lattice @ cell)
                cell_index.append(cell)
    cells = np.array(cells)
    found: list[Pair] = []
    onsite = [np.zeros((3, 3)) for _ in range(n)]
    for kappa in range(n):
        for kappa_prime in range(n):
            for r_cart, cell in zip(cells, cell_index):
                if kappa == kappa_prime and np.allclose(cell, 0):
                    continue
                bond_vec = cart[kappa_prime] + r_cart - cart[kappa]
                length = np.linalg.norm(bond_vec)
                if length < 1e-8 or length > bond + cutoff_pad:
                    continue
                direction = bond_vec / length
                phi = -stiffness * np.outer(direction, direction)
                found.append(Pair(kappa, kappa_prime, cell.astype(int), phi))
                onsite[kappa] -= phi
    for kappa in range(n):
        found.append(Pair(kappa, kappa, np.zeros(3, dtype=int), onsite[kappa]))
    return found
