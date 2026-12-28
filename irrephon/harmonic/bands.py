"""Phonon branches along straight lines, connected and labelled by symmetry.

On a line the characters of the little group are the same at every point once
the full translation phase is included. Branches of one irrep do not cross
except by coincidence. Sorting the frequencies inside each irrep therefore
connects the points without comparing eigenvectors.
"""

import warnings
from dataclasses import dataclass

import numpy as np

from ..symmetry.labels import irrep_names, name_blocks, special_point
from ..symmetry.mechanical import mechanical_matrix
from ..symmetry.operations import little_group, space_group_operations
from ..symmetry.path import BandPath, band_path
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
        Name of each branch, such as 'DT5' on the line Δ.
    characters
        For each label, the characters of the little group of the segment.
    start, end
        Compatibility relations at the two ends. `start["GM4-"]["DT5"]` counts how
        often irrep DT5 of the segment occurs in irrep GM4- of the end point. The
        labels of the point are those of `symmetry_report`.
    names
        Names of the two ends, such as ('GM', 'X'), if the path has them.
    """

    q: np.ndarray
    distances: np.ndarray
    frequencies: np.ndarray
    irreps: list
    characters: dict
    start: dict
    end: dict
    names: tuple = ("", "")


def band_structure(crystal, pairs, path=None, *, points=51, symprec=1e-5, labels="CDML"):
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
        `BandPath`, by default the standard path of seekpath from `band_path`.
        Or the reduced wavevectors of at least two corners, where each pair of
        neighbours defines one straight segment.
    points
        Number of points on each segment, including the ends.
    symprec
        Symmetry tolerance in Å.
    labels
        Names of the irreps: 'CDML', 'Mulliken' for CDML names with Mulliken
        names at Γ, 'BC' for the names of Bradley and Cracknell, or 'Kovalev'. With
        'BC' and 'Kovalev' the corners of the standard path also take those names.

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

    An irrep keeps its name between two points of high symmetry. If a segment
    runs through such a point and the names change there, the function warns
    and numbers the irreps '#1', '#2', … Split the segment at that point.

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
    ['DT1', 'DT1', 'DT5', 'DT5', 'DT5', 'DT5']
    >>> segment.start
    {'GM4-': {'DT1': 1, 'DT5': 1}}
    """
    if path is None:
        path = band_path(crystal, symprec)
    if isinstance(path, BandPath):
        names = list(path.segments)
        ends = [(np.asarray(path.points[a], float), np.asarray(path.points[b], float)) for a, b in names]
    else:
        ends = _corners(path)
        names = [("", "")] * len(ends)
    if not isinstance(points, (int, np.integer)) or points < 2:
        raise ValueError("expected at least two points per segment")
    model = as_harmonic(crystal, pairs)
    parent = space_group_operations(crystal, symprec)
    return [
        _segment(model, parent, a, b, points, symprec, labels, pair)
        for (a, b), pair in zip(ends, names, strict=True)
    ]


def _corners(path):
    path = np.asarray(path, float)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2 or not np.isfinite(path).all():
        raise ValueError("expected at least two finite reduced wavevectors")
    return list(zip(path[:-1], path[1:], strict=True))


def _segment(model, parent, a, b, points, symprec, labels, ends):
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
    names = _segment_names(crystal, irreps, group, a, b, labels, symprec)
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
    relations = [_compatibility(crystal, parent, group, irreps, names, matrices, q, labels, symprec) for q in (a, b)]
    length = np.linalg.norm(np.linalg.inv(crystal.lattice).T @ (b - a))
    return BandSegment(
        waves,
        np.linspace(0, length, points),
        frequencies,
        [name for name, i in zip(names, irreps, strict=True) for _ in range(i.dimension * i.multiplicity)],
        {name: i.character for name, i in zip(names, irreps, strict=True)},
        *relations,
        tuple(_corner_name(crystal, parent, name, q, labels, symprec) for name, q in zip(ends, (a, b), strict=True)),
    )


def _corner_name(crystal, parent, name, q, labels, symprec):
    if labels not in ("BC", "Kovalev") or not name:
        return name
    return special_point(crystal, q, len(little_group(parent, q)), labels, symprec) or name


def _segment_names(crystal, irreps, group, a, b, labels, symprec):
    """Names that hold along the whole segment, or serial numbers."""
    shifts = np.array([op.translation for op in group])
    found = []
    for fraction in (_GENERIC, 0.0131, 0.2717, 0.8713, 0.9871):
        q = a + fraction * (b - a)
        characters = np.array([i.character for i in irreps]) * np.exp(-2j * np.pi * shifts @ q)
        found.append(irrep_names(crystal, q, group, characters, labels=labels, symprec=symprec))
    if found[0] is not None and all(names == found[0] for names in found):
        return found[0]
    if None not in found:
        warnings.warn(
            f"The irreps between {a} and {b} change their names on the way and are numbered instead. "
            "Split the segment at the point of high symmetry.",
            stacklevel=4,
        )
    return [f"#{n + 1}" for n in range(len(irreps))]


def _compatibility(crystal, parent, group, irreps, names, matrices, q, labels, symprec):
    """Count the irreps of the segment inside each irrep of an end point."""
    operations = little_group(parent, q)
    position = {id(op): i for i, op in enumerate(operations)}
    kept = [position[id(op)] for op in group]
    table = {}
    blocks = reduce_representation(matrices(operations, q))
    for block in name_blocks(blocks, crystal, q, operations, labels=labels, symprec=symprec):
        counts = {}
        for name, irrep in zip(names, irreps, strict=True):
            count = int(round(np.mean(irrep.character.conj() * block.character[kept]).real))
            if count:
                counts[name] = count
        table[block.label] = counts
    return table
