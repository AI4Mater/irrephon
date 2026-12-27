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

from ..symmetry.mechanical import atom_map, cartesian_rotation
from ..symmetry.operations import clean_wavevector, space_group_operations
from ..symmetry.structure import Crystal
from ..symmetry.supercell import cells_in_supercell, minimum_supercell_waves
from .model import as_harmonic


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
        generate from the given patterns, counting shifts by a lattice vector.
    patterns
        Array (dimension, cells, atoms, 3) of orthonormal displacement patterns.
    supercell
        Integer matrix whose columns are the supercell vectors.
    cells
        Primitive cells of the supercell, in the order used by `patterns`.
    crystal
        Undistorted primitive cell.
    weights
        Mixture of the patterns that lies far from every direction of higher
        symmetry, the default of `structure`.
    """

    number: int
    symbol: str
    dimension: int
    variants: int
    patterns: np.ndarray = field(repr=False)
    supercell: np.ndarray = field(repr=False)
    cells: np.ndarray = field(repr=False)
    crystal: Crystal = field(repr=False)
    weights: np.ndarray = field(repr=False)

    def structure(self, amplitude=0.1, weights=None):
        """Distorted supercell as a `Crystal`, atoms running fastest.

        Parameters
        ----------
        amplitude
            Largest displacement of any atom in Å.
        weights
            Relative size of each pattern. The default `self.weights` is a
            general mixture, which has the symmetry `number` and no more.
        """
        weights = self.weights if weights is None else np.asarray(weights, float)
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
        Combine all wavevectors of each star. False uses only the given
        wavevectors and their negatives.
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
    if sum(np.array_equal(op.rotation, np.eye(3)) for op in parent) > 1:
        raise ValueError("the cell is not primitive, a fraction of a lattice vector maps the crystal onto itself")
    images = [np.linalg.solve(op.rotation.T.astype(float), np.transpose([q for q, _ in waves])).T for op in parent]
    supercell = minimum_supercell_waves([q for row in images for q in row] if star else [q for q, _ in waves])
    size = round(abs(np.linalg.det(supercell)))
    if size > max_cells:
        raise ValueError(f"the modes need {size} cells, more than max_cells={max_cells}")
    cells = cells_in_supercell(supercell)
    actions = [_Action(crystal, op, symprec) for op in parent]

    # Real patterns of the supercell. Real and imaginary part contain q and -q.
    def real_patterns(q, columns):
        wave = np.einsum("c,ij->jci", np.exp(2j * np.pi * cells @ q), columns).reshape(columns.shape[1], -1)
        return np.vstack([wave.real, wave.imag])

    rows = []
    for i, (q, columns) in enumerate(waves):
        own = [a for a, row in zip(actions, images, strict=True) if min(_distance(row[i], q), _distance(row[i], -q)) < 1e-6]
        real = _orthonormal(real_patterns(q, columns))
        overlap = _overlaps(real, own, [q], cells)
        if np.max(np.abs(overlap @ overlap.transpose(0, 2, 1) - np.eye(len(real)))) > 1e-4:
            raise ValueError(f"the patterns at {q} are not a complete degenerate set of this crystal")
        if star:
            rows += [real_patterns(row[i], a.phases(row[i])[:, None] * (a.matrix @ columns))
                     for a, row in zip(actions, images, strict=True)]
        else:
            rows.append(real)
    basis = _orthonormal(np.vstack(rows))
    # Polar modes displace the atoms on average. Only a rigid shift is excluded.
    uniform = np.tile(np.eye(3), size * crystal.n_atoms) / np.sqrt(size * crystal.n_atoms)
    if np.linalg.svd(uniform @ basis.T, compute_uv=False)[0] > 1 - 1e-6:
        raise ValueError("the patterns contain a uniform translation, which does not distort the crystal")

    # Every parent operation, including shifts by one cell, as a matrix on the patterns.
    points = [q for row in images for q in row] if star else [q for q, _ in waves]
    group = _overlaps(basis, actions, points, cells)
    listed = [(a, t) for a in actions for t in range(size)]
    _, first = np.unique(np.round(group.reshape(len(group), -1), 4) + 0.0, axis=0, return_index=True)
    distinct = group[first]
    result = []
    for space in _isotropy_spaces(distinct):
        inside, moved = _images(space, group)
        fixed = moved < 1e-6
        kept = [item for item, good in zip(listed, fixed, strict=True) if good]
        kind = _space_group(crystal, supercell, cells, kept, symprec)
        result.append(Distortion(kind.number, kind.international_short, len(space), int(np.count_nonzero(inside)) // len(kept),
                                 (space @ basis).reshape(len(space), size, crystal.n_atoms, 3),
                                 supercell, cells, crystal, _general_weights(space, group[~fixed])))
    return sorted(result, key=lambda d: (d.dimension, d.variants, -d.number))


def _distance(p, q):
    delta = np.asarray(p) - q
    return np.max(abs(delta - np.rint(delta)))


def _orthonormal(rows, tol=1e-6):
    _, values, vectors = np.linalg.svd(rows, full_matrices=False)
    return vectors[values > tol * max(values[0], 1e-300)]


class _Action:
    """One operation acting on displacement waves."""

    def __init__(self, crystal, operation, symprec):
        self.rotation = operation.rotation.astype(float)
        self.translation = operation.translation
        atoms, self.lattices = atom_map(crystal, operation, tol=symprec)
        self.atoms = np.asarray(atoms)
        self.cartesian = cartesian_rotation(crystal, operation)
        # The turned arrows at the new atoms. `phases` adds the cells the atoms move to.
        self.matrix = np.zeros((3 * crystal.n_atoms, 3 * crystal.n_atoms))
        for old, new in enumerate(self.atoms):
            self.matrix[3 * new:3 * new + 3, 3 * old:3 * old + 3] = self.cartesian

    def phases(self, q):
        """Factor of each component of a moved wave that arrives at wavevector q."""
        factor = np.empty(len(self.atoms), dtype=complex)
        factor[self.atoms] = np.exp(-2j * np.pi * np.asarray(self.lattices) @ q)
        return np.repeat(factor, 3)


def _overlaps(basis, actions, points, cells):
    """Overlap of every moved pattern with every pattern, for all actions and all shifts by one cell.

    Entry [g, i, j] is the content of pattern j in the image of pattern i. The
    matrix is orthogonal if the operation maps the patterns among themselves. An
    operation can also move a pattern to other wavevectors, which then do not
    contribute. The result has one block of len(cells) shifts per action.
    """
    waves = []
    for q in points:
        for p in (q, -np.asarray(q)):
            if all(_distance(p, other) > 1e-6 for other in waves):
                waves.append(p)
    waves = np.array(waves)
    table = basis.reshape(len(basis), len(cells), -1)
    amplitude = np.einsum("qc,bcx->qbx", np.exp(-2j * np.pi * waves @ cells.T), table) / len(cells)
    shifts = np.exp(-2j * np.pi * cells @ waves.T)
    result = np.zeros((len(actions), len(cells), len(basis), len(basis)))
    for g, action in enumerate(actions):
        moved = np.linalg.solve(action.rotation.T, waves.T).T
        for old, q in enumerate(moved):
            new = next((k for k, p in enumerate(waves) if _distance(p, q) < 1e-6), None)
            if new is None:
                continue
            image = amplitude[old] @ action.matrix.T * action.phases(waves[new])
            part = len(cells) * image @ amplitude[new].conj().T
            result[g] += (shifts[:, new, None, None] * part).real
    return result.reshape(-1, len(basis), len(basis))


def _null_space(matrix, tol=1e-6):
    """Orthonormal rows that a positive semidefinite matrix maps to zero."""
    values, vectors = np.linalg.eigh(matrix)
    return vectors[:, values < tol].T


def _images(space, group):
    """Whether each operation keeps the space among the patterns, and how far it moves the space.

    A moved pattern x G has squared length |x G|² inside the patterns, and
    |x G - x|² = 2 - 2 x G xᵀ in total, because the operation keeps lengths.
    """
    moved = np.einsum("ai,gij->gaj", space, group)
    inside = len(space) - np.sum(moved**2, axis=(1, 2)) < 1e-6
    return inside, 2 * (len(space) - np.einsum("gaj,aj->g", moved, space))


def _isotropy_spaces(group):
    """One space from each class of intersections of fixed spaces."""
    size = group.shape[1]

    def key(projector):
        return (np.round(projector, 3) + 0.0).tobytes()

    fixed = {}
    for matrix in group:
        space = _null_space(2 * np.eye(size) - matrix - matrix.T)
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
        inside, _ = _images(space, group)
        seen.update(key(p) for p in group[inside].transpose(0, 2, 1) @ projector @ group[inside])
        found.append(space)
        for other in outside:
            smaller = _null_space(np.eye(size) - projector + other)
            if 0 < len(smaller) < len(space):
                queue.append(smaller)
    return found


def _general_weights(space, others):
    """Mixture of the rows of `space` that all `others` move as far as possible."""
    if len(space) == 1 or not len(others):
        return np.ones(len(space))
    trial = np.random.default_rng(0).normal(size=(200, len(space)))
    trial /= np.linalg.norm(trial, axis=1)[:, None]
    # Squared distance between x and its image, for every operation and trial.
    restricted = np.einsum("ai,gij,bj->gab", space, others, space)
    distance = 2 - 2 * np.einsum("ta,gab,tb->gt", trial, restricted, trial)
    return trial[np.argmax(distance.min(axis=0))]


def _space_group(crystal, supercell, cells, kept, symprec):
    """Space-group type of the operations (action, cell shift) that survive."""
    # The kept pure translations may form a finer lattice than the supercell.
    pure = [cells[t] for a, t in kept if np.array_equal(a.rotation, np.eye(3))]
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
