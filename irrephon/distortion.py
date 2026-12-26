"""Low-symmetry structures reached by freezing in one or several phonon modes.

Displacing the crystal along a mode removes some symmetry operations and keeps
others. For a degenerate mode this depends on the direction chosen within the
degenerate set. The operations that leave a pattern unchanged form its isotropy
subgroup.

The patterns fixed by one operation form a linear space. Intersecting such
spaces gives every space whose generic member has a given symmetry, so the
search needs no tables. Patterns are real displacements of a supercell. This
treats q and -q, several arms of a star and several modes alike.
"""

from dataclasses import dataclass, field

import numpy as np
import spglib

from .harmonic import as_harmonic
from .mechanical import atom_map, cartesian_rotation
from .structure import Crystal
from .supercell import cells_in_supercell, minimum_supercell_waves
from .symmetry import clean_wavevector, space_group_operations


@dataclass(frozen=True)
class Distortion:
    """Displacement patterns that share one isotropy subgroup.

    Attributes
    ----------
    number
        Space-group number of the distorted crystal.
    symbol
        Its international symbol.
    dimension
        Number of free amplitudes.
    variants
        Number of equivalent distorted crystals that the parent operations
        generate, counting shifts by a lattice vector.
    patterns
        Array (dimension, cells, atoms, 3) of orthonormal displacement patterns.
    supercell
        Integer matrix whose columns are the supercell vectors.
    cells
        Primitive cells of the supercell, in the order used by `patterns`.
    crystal
        Undistorted primitive cell.
    """

    number: int
    symbol: str
    dimension: int
    variants: int
    patterns: np.ndarray = field(repr=False)
    supercell: np.ndarray = field(repr=False)
    cells: np.ndarray = field(repr=False)
    crystal: Crystal = field(repr=False)

    def structure(self, amplitude=0.1, weights=None):
        """Distorted supercell as a `Crystal`, atoms running fastest.

        Parameters
        ----------
        amplitude
            Largest displacement of any atom in Å.
        weights
            Relative size of each pattern. The default is a general mixture,
            which has the symmetry `number` and no more.
        """
        weights = np.sqrt(np.arange(self.dimension) + 1.0) if weights is None else np.asarray(weights, float)
        if weights.shape != (self.dimension,) or not np.any(weights):
            raise ValueError(f"weights must be {self.dimension} numbers that are not all zero")
        shift = np.tensordot(weights, self.patterns, axes=1)
        shift *= amplitude / np.linalg.norm(shift, axis=-1).max()
        lattice = self.crystal.lattice @ self.supercell
        sites = (self.cells[:, None] + self.crystal.frac[None]) @ self.crystal.lattice.T + shift
        count = len(self.cells)
        return Crystal(lattice, list(self.crystal.species) * count,
                       np.linalg.solve(lattice, sites.reshape(-1, 3).T).T, np.tile(self.crystal.masses, count))


def mode_patterns(crystal, pairs, q, branch=0, *, atol=1e-3):
    """Displacement patterns of a branch and of all branches degenerate with it.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    pairs
        List of `Pair` in eV/Å² or a `HarmonicModel`.
    q
        Reduced wavevector.
    branch
        Index of the branch, counted from the lowest frequency. Unstable modes
        come first because their frequencies are negative.
    atol
        Largest frequency difference in THz within a degenerate set.

    Returns
    -------
    numpy.ndarray
        Complex array (3 atoms, degeneracy) of displacements in cell 0, for use
        in `distortions`.
    """
    model = as_harmonic(crystal, pairs)
    frequencies = model.frequencies(q)
    # Neighbours closer than atol belong together, as in a chain.
    group = np.concatenate([[0], np.cumsum(np.diff(frequencies) > atol)])
    vectors = np.linalg.eigh(model.dynamical(q))[1][:, group == group[branch]]
    return vectors / np.sqrt(np.repeat(crystal.masses, 3))[:, None]


def distortions(crystal, waves, *, star=True, symprec=1e-5, max_cells=64):
    """Symmetry-distinct ways to freeze in the given modes.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    waves
        List of (q, patterns). Each entry is a reduced wavevector and a complex
        array (3 atoms, degeneracy) of displacements in cell 0. The columns must
        be a complete degenerate set, as returned by `mode_patterns`.
    star
        Combine all wavevectors of each star. False keeps q and -q only.
    symprec
        Symmetry tolerance in Å.
    max_cells
        Largest supercell to accept, in primitive cells.

    Returns
    -------
    list of Distortion
        One entry per isotropy subgroup, up to symmetry operations of the
        parent. Entries with few free amplitudes come first, and the last one is
        the general mixture of all patterns.

    Notes
    -----
    This is a symmetry analysis. It does not say which structure has the lowest
    energy. Relax the candidates to find out. Mirror-image structures count as
    one entry if the parent has an operation that exchanges them, and the listed
    space group is that of either one.
    """
    waves = [(clean_wavevector(q), np.asarray(v, complex).reshape(3 * crystal.n_atoms, -1)) for q, v in waves]
    if not waves:
        raise ValueError("give at least one wave")
    parent = space_group_operations(crystal, symprec)
    images = [[np.linalg.solve(op.rotation.T.astype(float), q) for q, _ in waves] for op in parent]
    if not star:
        keep = [all(min(_distance(p, q), _distance(p, -q)) < 1e-6 for p, (q, _) in zip(row, waves, strict=True))
                for row in images]
        parent = [op for op, good in zip(parent, keep, strict=True) if good]
        images = [row for row, good in zip(images, keep, strict=True) if good]
    supercell = minimum_supercell_waves([q for row in images for q in row])
    size = round(abs(np.linalg.det(supercell)))
    if size > max_cells:
        raise ValueError(f"the modes need {size} cells, more than max_cells={max_cells}")
    cells = cells_in_supercell(supercell)
    actions = [_Action(crystal, op, supercell, cells, symprec) for op in parent]

    basis = np.zeros((0, len(cells) * crystal.n_atoms * 3))
    for q, columns in waves:
        wave = np.einsum("c,ij->jci", np.exp(2j * np.pi * cells @ q), columns).reshape(columns.shape[1], -1)
        real = _orthonormal(np.vstack([wave.real, wave.imag]))
        own = [a for a, row in zip(actions, images, strict=True)
               if min(_distance(np.linalg.solve(a.rotation.T, q), s * q) for s in (1, -1)) < 1e-6]
        if any(np.linalg.norm(m - m @ real.T @ real) > 1e-4 for m in (a(real, 0) for a in own)):
            raise ValueError(f"the patterns at {q} are not a complete degenerate set of this crystal")
        basis = np.vstack([basis, real])
    if star:
        basis = np.vstack([a(_orthonormal(basis), 0) for a in actions])
    basis = _orthonormal(basis)
    uniform = np.tile(np.eye(3), len(cells) * crystal.n_atoms) / np.sqrt(len(cells) * crystal.n_atoms)
    if np.linalg.norm(uniform @ basis.T) > 1e-4:
        raise ValueError("the patterns contain a uniform translation, which does not distort the crystal")

    # Every parent operation, including shifts by one cell, as a matrix on the patterns.
    group = np.array([a(basis, t) @ basis.T for a in actions for t in range(len(cells))])
    listed = [(a, t) for a in actions for t in range(len(cells))]
    _, first = np.unique(np.round(group.reshape(len(group), -1), 4) + 0.0, axis=0, return_index=True)
    distinct = group[first]
    result = []
    for space in _isotropy_spaces(distinct):
        fixed = np.linalg.norm(np.einsum("gij,kj->gki", group, space) - space, axis=(1, 2)) < 1e-4
        kept = [item for item, good in zip(listed, fixed, strict=True) if good]
        kind = _space_group(crystal, supercell, cells, kept, symprec)
        result.append(Distortion(kind.number, kind.international_short, len(space), len(group) // len(kept),
                                 (space @ basis).reshape(len(space), len(cells), crystal.n_atoms, 3),
                                 supercell, cells, crystal))
    return sorted(result, key=lambda d: (d.dimension, d.variants, -d.number))


def _distance(p, q):
    delta = np.asarray(p) - q
    return np.max(abs(delta - np.rint(delta)))


def _orthonormal(rows, tol=1e-6):
    _, values, vectors = np.linalg.svd(rows, full_matrices=False)
    return vectors[values > tol * max(values[0], 1e-300)]


class _Action:
    """One operation acting on real displacements of the supercell."""

    def __init__(self, crystal, operation, supercell, cells, symprec):
        self.rotation = operation.rotation.astype(float)
        self.translation = operation.translation
        self.cartesian = cartesian_rotation(crystal, operation)
        atoms, lattices = atom_map(crystal, operation, tol=symprec)
        self.cells, self.supercell = cells, supercell
        self.keys = {tuple(self._reduce(c)): i for i, c in enumerate(cells)}
        self.targets = np.empty((len(cells), len(cells), crystal.n_atoms), int)
        moved = np.rint(cells @ self.rotation.T).astype(int)
        for t, shift in enumerate(cells):
            for kappa in range(crystal.n_atoms):
                where = moved + shift + lattices[kappa].astype(int)
                self.targets[t, :, kappa] = [self.keys[tuple(self._reduce(c))] * crystal.n_atoms + atoms[kappa] for c in where]

    def _reduce(self, cell):
        local = np.linalg.solve(self.supercell.astype(float), cell)
        return np.rint(cell - self.supercell @ np.floor(local + 1e-8)).astype(int)

    def __call__(self, rows, shift):
        """Rows of displacements after the operation followed by a shift by cell number `shift`."""
        field_ = rows.reshape(len(rows), -1, 3) @ self.cartesian.T
        moved = np.empty_like(field_)
        moved[:, self.targets[shift].ravel()] = field_
        return moved.reshape(len(rows), -1)


def _null_space(matrix, tol=1e-4):
    _, values, vectors = np.linalg.svd(matrix)
    return vectors[np.count_nonzero(values > tol):]


def _isotropy_spaces(group):
    """One space from each class of intersections of fixed spaces."""
    size = group.shape[1]

    def key(projector):
        return (np.round(projector, 3) + 0.0).tobytes()

    fixed = {}
    for matrix in group:
        space = _null_space(matrix - np.eye(size))
        if len(space):
            fixed.setdefault(key(space.T @ space), space)
    outside = [np.eye(size) - space.T @ space for space in fixed.values()]
    seen, found, queue = set(), [], [np.eye(size)]
    while queue:
        space = queue.pop()
        projector = space.T @ space
        if key(projector) in seen:
            continue
        # Mark every equivalent space, so that only one of them is kept.
        seen.update(key(p) for p in group @ projector @ group.transpose(0, 2, 1))
        found.append(space)
        for other in outside:
            smaller = _null_space(np.vstack([np.eye(size) - projector, other]))
            if 0 < len(smaller) < len(space):
                queue.append(smaller)
    return found


def _space_group(crystal, supercell, cells, kept, symprec):
    """Space-group type of the operations (action, cell shift) that survive."""
    # The kept pure translations may form a finer lattice than the supercell.
    pure = [cells[t] for a, t in kept if np.array_equal(a.rotation, np.eye(3)) and not np.any(a.translation)]
    vectors = np.vstack([np.array(pure), supercell.T])
    lattice = _integer_basis(vectors)
    if np.linalg.det(crystal.lattice @ lattice) < 0:
        lattice[:, 0] *= -1  # a left-handed basis would turn a chiral group into its mirror image
    inverse = np.linalg.inv(lattice)
    operations = {}
    for action, t in kept:
        rotation = np.rint(inverse @ action.rotation @ lattice).astype(int)
        shift = inverse @ (action.translation + cells[t])
        operations.setdefault(rotation.tobytes(), (rotation, shift - np.floor(shift + 1e-8)))
    rotations, shifts = zip(*operations.values(), strict=True)
    return spglib.get_spacegroup_type_from_symmetry(
        np.array(rotations, dtype="intc"), np.array(shifts), lattice=(crystal.lattice @ lattice).T, symprec=symprec)


def _integer_basis(rows):
    """Columns that span the same integer lattice as the given rows."""
    work = np.array(rows, dtype=int)
    for column in range(3):
        while np.count_nonzero(work[column:, column]) > 1 or work[column, column] == 0:
            candidates = [i for i in range(column, len(work)) if work[i, column]]
            pivot = min(candidates, key=lambda i: abs(work[i, column]))
            work[[column, pivot]] = work[[pivot, column]]
            for i in range(column + 1, len(work)):
                work[i] -= (work[i, column] // work[column, column]) * work[column]
    return work[:3].T
