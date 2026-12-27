"""Phonon branches along straight lines, connected and labelled by symmetry.

On a line the characters of the little group are the same at every point once
the full translation phase is included. Branches of one irrep do not cross
except by coincidence. Sorting the frequencies inside each irrep therefore
connects the points without comparing eigenvectors.
"""

from dataclasses import dataclass

import numpy as np

from ..symmetry.mechanical import mechanical_matrix
from ..symmetry.operations import little_group, space_group_operations
from ..symmetry.reduce import reduce_representation
from .dynamical import assert_dynamical_symmetry, eigenvalues_to_thz
from .model import as_harmonic

_GENERIC = (np.sqrt(5) - 1) / 2  # position on a segment that no special point shares


@dataclass
class BandSegment:
    """Phonon branches on one straight piece of a path.

    Attributes
    ----------
    q
        Reduced wavevectors, one per row, including both ends.
    distances
        Distance from the start in 1/Å, without the factor 2π.
    frequencies
        Signed frequencies in THz with shape (points, branches). A column is one
        branch. Partners of an irrep occupy neighbouring columns.
    irreps
        Label of each branch. Equal labels on one segment mean equal irreps.
        Labels of different segments are unrelated.
    characters
        For each label, the characters of the little group of the segment.
    start, end
        Compatibility relations at the two ends. `start["Λ1"]["Δ2"]` counts how
        often irrep Δ2 of the segment occurs in irrep Λ1 of the end point. The
        labels of the point are those of `symmetry_report`.
    """

    q: np.ndarray
    distances: np.ndarray
    frequencies: np.ndarray
    irreps: list
    characters: dict
    start: dict
    end: dict


def band_structure(crystal, pairs, path, *, points=51, symprec=1e-5):
    r"""Phonon branches along a path, connected by their irreps.

    Branches of different irreps may cross, and each column of the result
    follows one of them through the crossing. The nonanalytic term of a polar
    `HarmonicModel` is evaluated at Γ in the direction of the segment.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    pairs
        Harmonic force constants, a list of `Pair` in eV/Å² or a `HarmonicModel`.
    path
        Reduced wavevectors of the corners, at least two. Each pair of
        neighbours defines one straight segment.
    points
        Number of points on each segment, including the ends.
    symprec
        Symmetry tolerance in Å.

    Returns
    -------
    list of BandSegment
        One entry per segment.

    Notes
    -----
    The projector onto irrep β at q is

    .. math:: P_\beta(q) = \frac{d_\beta}{|G|} \sum_{g \in G}
        \chi_\beta(g)^*\, \Gamma_q(g),

    where G holds the operations that keep every point of the segment in place.
    Their characters do not depend on q in the phase convention used here.

    Examples
    --------
    The longitudinal and transverse branches of rocksalt from Γ to X:

    >>> import numpy as np
    >>> from irrephon import Crystal, band_structure
    >>> from irrephon.harmonic.dynamical import central_force_model
    >>> nacl = Crystal(2.83 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
    ...                ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]], [22.99, 35.45])
    >>> springs = central_force_model(nacl, 2.83, 0.7) + central_force_model(nacl, 4.01, 0.9)
    >>> segment, = band_structure(nacl, springs, [[0, 0, 0], [0.5, 0.5, 0]])
    >>> segment.irreps
    ['Δ1', 'Δ1', 'Δ2', 'Δ2', 'Δ2', 'Δ2']
    >>> segment.start
    {'Λ1': {'Δ1': 1, 'Δ2': 1}}
    """
    path = np.asarray(path, float)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2 or not np.isfinite(path).all():
        raise ValueError("expected at least two finite reduced wavevectors")
    if not isinstance(points, (int, np.integer)) or points < 2:
        raise ValueError("expected at least two points per segment")
    model = as_harmonic(crystal, pairs)
    parent = space_group_operations(crystal, symprec)
    return [_segment(model, parent, a, b, points, symprec) for a, b in zip(path[:-1], path[1:], strict=True)]


def _segment(model, parent, a, b, points, symprec):
    crystal = model.crystal
    if np.linalg.norm(b - a) < 1e-8:
        raise ValueError("two neighbouring corners of the path coincide")

    def matrices(operations, q):
        return [mechanical_matrix(crystal, op, q, symprec=symprec) for op in operations]

    generic = a + _GENERIC * (b - a)
    group = little_group(parent, generic)
    # The totally symmetric irrep, which holds the longitudinal motion, comes first.
    irreps = sorted(reduce_representation(matrices(group, generic)),
                    key=lambda i: (i.dimension, -round(float(np.sum(i.character).real), 6)))
    names = [f"Δ{n + 1}" for n in range(len(irreps))]
    waves = a + np.linspace(0, 1, points)[:, None] * (b - a)
    frequencies = np.empty((points, 3 * crystal.n_atoms))
    direction = b - a if model.nac is not None else None
    for row, q in zip(frequencies, waves, strict=True):
        gammas = matrices(group, q)
        dynamical = model.dynamical(q, direction)
        assert_dynamical_symmetry(dynamical, gammas)
        column = 0
        for irrep in irreps:
            size = irrep.dimension * irrep.multiplicity
            projector = np.tensordot(irrep.character.conj(), gammas, axes=1) * irrep.dimension / len(group)
            weights, basis = np.linalg.eigh(projector)
            basis = basis[:, weights > 0.5]
            if basis.shape[1] != size or np.max(np.minimum(abs(weights), abs(weights - 1))) > 1e-5:
                raise RuntimeError("the irreps of the segment changed along the way")
            values = np.linalg.eigvalsh(basis.conj().T @ dynamical @ basis)
            row[column : column + size] = eigenvalues_to_thz(values)
            column += size
    ends = [_compatibility(parent, group, irreps, names, matrices, q) for q in (a, b)]
    length = np.linalg.norm(np.linalg.inv(crystal.lattice).T @ (b - a))
    return BandSegment(
        waves,
        np.linspace(0, length, points),
        frequencies,
        [name for name, i in zip(names, irreps, strict=True) for _ in range(i.dimension * i.multiplicity)],
        {name: i.character for name, i in zip(names, irreps, strict=True)},
        *ends,
    )


def _compatibility(parent, group, irreps, names, matrices, q):
    """Count the irreps of the segment inside each irrep of an end point."""
    operations = little_group(parent, q)
    position = {id(op): i for i, op in enumerate(operations)}
    kept = [position[id(op)] for op in group]
    table = {}
    for block in reduce_representation(matrices(operations, q)):
        counts = {}
        for name, irrep in zip(names, irreps, strict=True):
            count = int(round(np.mean(irrep.character.conj() * block.character[kept]).real))
            if count:
                counts[name] = count
        table[block.label] = counts
    return table
