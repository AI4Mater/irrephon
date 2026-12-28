"""Space-group operations and the little group of a wave vector.

Symmetry operations are stored as crystallographic pairs {R | v}:
x' = R x + v, with x fractional, R an integer matrix, v fractional.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import spglib

from .structure import Crystal


@dataclass(frozen=True)
class Operation:
    """Space-group operation x → W x + w in fractional coordinates.

    Attributes
    ----------
    rotation
        Integer matrix W.
    translation
        Vector w.
    """

    rotation: np.ndarray  # (3, 3) int, acts on fractional coordinates
    translation: np.ndarray  # (3,) fractional

    def __matmul__(self, other: "Operation") -> tuple["Operation", np.ndarray]:
        """Group product, returning the lattice vector that was reduced out.

        {R|v}{S|w} = {E | t} {RS | v_{RS}}, with t an integer lattice vector.
        That lattice vector is the origin of the ray factor system (Birman).
        """
        rotation = self.rotation @ other.rotation
        raw = self.rotation @ other.translation + self.translation
        translation, lattice = _split_translation(raw)
        return Operation(rotation, translation), lattice


def idealize_crystal(crystal: Crystal, symprec: float = 1e-5) -> tuple[Crystal, np.ndarray]:
    """Snap a slightly distorted cell onto the symmetry spglib finds at `symprec`.

    Returns the idealized crystal and an integer shift s_κ for each atom.
    The stored fractional coordinate is the circular mean wrapped into [0, 1),
    and s_κ is the lattice vector that was subtracted to do that wrapping.
    Pair cells have to move with those shifts: a coordinate just below 0 is
    stored near 1, which changes the home cell of that atom.
    """
    from .mechanical import atom_map

    operations = space_group_operations(crystal, symprec)
    metric = crystal.lattice.T @ crystal.lattice
    averaged = np.zeros((3, 3))
    for operation in operations:
        rotation = operation.rotation.astype(float)
        averaged += rotation.T @ metric @ rotation
    averaged /= len(operations)
    averaged = 0.5 * (averaged + averaged.T)
    root = _spd_sqrt(metric)
    root_averaged = _spd_sqrt(averaged)
    lattice = crystal.lattice @ np.linalg.inv(root) @ root_averaged
    samples = [[] for _ in range(crystal.n_atoms)]
    for operation in operations:
        images, lattices = atom_map(crystal, operation, tol=symprec)
        inverse = np.linalg.inv(operation.rotation.astype(float))
        for kappa in range(crystal.n_atoms):
            pulled = inverse @ (crystal.frac[int(images[kappa])] + lattices[kappa] - operation.translation)
            samples[kappa].append(pulled)
    wrapped = []
    shifts = []
    for kappa, rows in enumerate(samples):
        coordinate, shift = _circular_mean_near(rows, crystal.frac[kappa])
        wrapped.append(coordinate)
        shifts.append(shift)
    ideal = Crystal(lattice, list(crystal.species), np.array(wrapped), crystal.masses.copy())
    return ideal, np.array(shifts, dtype=int)


def _spd_sqrt(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    values = np.clip(values, 0.0, None)
    return vectors @ np.diag(np.sqrt(values)) @ vectors.T


def _circular_mean_near(rows: list[np.ndarray], reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Circular mean wrapped into [0, 1), and the integer subtracted to wrap it.

    The unwrapped mean is the one nearest `reference`. A value -1e-5, whose
    wrapped representative is 0.99999, therefore has shift -1.
    """
    angles = np.exp(2j * np.pi * np.vstack(rows))
    mean = np.angle(np.mean(angles, axis=0)) / (2.0 * np.pi)
    reference = np.asarray(reference, dtype=float)
    nearest = mean + np.rint(reference - mean)
    wrapped = np.mod(nearest, 1.0)
    wrapped = np.where(np.abs(wrapped - 1.0) < 1e-10, 0.0, wrapped)
    shift = np.rint(nearest - wrapped).astype(int)
    return wrapped, shift


def space_group_operations(crystal: Crystal, symprec: float = 1e-5) -> list[Operation]:
    """Operations found by spglib that also preserve the atomic masses."""
    numbers = np.array([crystal.species.index(name) for name in crystal.species], dtype=int)
    # spglib takes lattice vectors as rows. This package stores them as columns.
    cell = (np.ascontiguousarray(crystal.lattice.T), crystal.frac, numbers)
    symmetry = spglib.get_symmetry(cell, symprec=symprec)
    if symmetry is None:
        raise RuntimeError("spglib failed to find the space group")
    ops = []
    for rotation, translation in zip(symmetry["rotations"], symmetry["translations"]):
        wrapped, _lattice = _split_translation(translation)
        ops.append(Operation(np.array(rotation, dtype=int), wrapped))
    if np.max(abs(crystal.masses - crystal.masses[numbers])) < 1e-8:
        return ops  # one mass per species, which spglib already keeps apart
    return [op for op in ops if _preserves_masses(crystal, op, symprec)]


def _preserves_masses(crystal: Crystal, op: Operation, tol: float) -> bool:
    """Drop operations that exchange atoms of different mass. Those are symmetries of the positions but not of the mass-weighted dynamical matrix."""
    from .mechanical import atom_map

    images, _lattices = atom_map(crystal, op, tol=tol)
    return all(abs(crystal.masses[i] - crystal.masses[int(images[i])]) < 1e-8 for i in range(crystal.n_atoms))


# Relative to the reduced wavevector, independent of spglib's length tolerance.
WAVEVECTOR_RTOL = 1e-12
GAMMA_ATOL = 1e-12


def clean_wavevector(q: np.ndarray) -> np.ndarray:
    """Snap integer-coordinate roundoff without changing the reciprocal image.

    Allow accumulated band-path roundoff at Γ using the same absolute
    tolerance in every reciprocal cell. Away from Γ only the reduced
    vector sets the relative precision.
    """
    q = np.asarray(q, dtype=float)
    nearest = np.rint(q)
    distance = np.abs(q - nearest)
    scale = np.max(distance)
    if scale <= GAMMA_ATOL:
        return nearest
    return np.where(distance <= WAVEVECTOR_RTOL * scale, nearest, q)


def is_gamma(q: np.ndarray) -> bool:
    """True at a reciprocal vector, allowing for path arithmetic."""
    q = clean_wavevector(q)
    return bool(np.array_equal(q, np.rint(q)))


def unit_direction(direction: np.ndarray) -> np.ndarray:
    """Normalize a direction independently of its magnitude or the q mesh."""
    direction = np.asarray(direction, dtype=float)
    scale = np.max(np.abs(direction))
    if scale == 0:
        raise ValueError("q_direction is zero")
    if not np.isfinite(scale):
        raise ValueError("q_direction must be finite")
    scaled = direction / scale
    return scaled / np.linalg.norm(scaled)


def wavevector_operations(
    ops: list[Operation], q: np.ndarray, *, reverse: bool = False, tol: float = WAVEVECTOR_RTOL
) -> list[Operation]:
    """Select Rᵀq = ±q + G, with relative tolerance in reduced coordinates.

    Integer rotations let us subtract a reciprocal translation before testing.
    Scale the residual by the distance to Γ so a small q retains its direction.
    Allow roundoff from reducing translated inputs and multiplying by Rᵀ.
    The final integer reduction is essential at zone boundaries.
    """
    q = clean_wavevector(q)
    reduced = q - np.rint(q)
    target = -reduced if reverse else reduced
    tolerance = tol * np.max(np.abs(reduced))
    rounding = 8 * np.finfo(float).eps * np.max(np.abs(reduced))
    kept = []
    for op in ops:
        rotation = op.rotation.T
        delta = rotation @ reduced - target
        error = np.abs(delta - np.rint(delta))
        bound = tolerance + rounding * (1 + np.abs(rotation).sum(axis=1))
        if np.all(error <= bound):
            kept.append(op)
    return kept


def little_group(ops: list[Operation], q: np.ndarray, tol: float = WAVEVECTOR_RTOL) -> list[Operation]:
    """Operations preserving q modulo a reciprocal vector. `tol` is relative."""
    return wavevector_operations(ops, q, tol=tol)


def warn_rounded_wavevector(ops: list[Operation], q: np.ndarray, order: int) -> None:
    """Flag likely decimal truncations of repeating fractions without snapping."""
    fractions = [Fraction(float(x)).limit_denominator(12) for x in q]
    # Integer and terminating-decimal targets (e.g. X, L) are frequently
    # approached intentionally. Restrict this warning to repeating decimals.
    if all(1000 % x.denominator == 0 for x in fractions):
        return
    candidate = np.array(fractions, dtype=float)
    distance = np.max(np.abs(candidate - q))
    if 0 < distance <= 1e-5 and len(little_group(ops, candidate)) > order:
        exact = ", ".join(map(str, fractions))
        warnings.warn(
            f"Using the supplied q. The nearby point ({exact}) has a larger little group. "
            "Use the exact fractions if you intended that point.",
            stacklevel=3,
        )


def is_time_reversal_invariant(q: np.ndarray) -> bool:
    """True when the identity sends q to -q modulo a reciprocal vector."""
    identity = Operation(np.eye(3, dtype=int), np.zeros(3))
    return bool(wavevector_operations([identity], q, reverse=True))


def match_operation(operation: Operation, group: list[Operation], tol: float = 1e-5) -> tuple[Operation, np.ndarray]:
    """Listed group element equal to `operation` modulo a lattice translation.

    Returns that element and the integer vector relating the two writings.
    `operation` = {E|nearest} matched, with the fractional difference at most
    `tol`. A translation of 0.99999999 and a listed 0 are the same element.
    Raises KeyError when no element has the same rotation within `tol`.
    """
    best = None
    best_error = None
    rotation = np.asarray(operation.rotation)
    translation = np.asarray(operation.translation, dtype=float)
    for candidate in group:
        if not np.array_equal(np.asarray(candidate.rotation), rotation):
            continue
        delta = translation - np.asarray(candidate.translation, dtype=float)
        nearest = np.rint(delta)
        error = float(np.max(np.abs(delta - nearest)))
        if error <= tol and (best_error is None or error < best_error):
            best = (candidate, nearest.astype(int))
            best_error = error
    if best is None:
        raise KeyError("operation is not in the group")
    return best


def factor_system(ops: list[Operation], q: np.ndarray, tol: float = 1e-5) -> np.ndarray:
    """Ray factors of the mechanical representation on a little-group section.

    {R|v}{S|w} = {E|T}{R_k|v_k}, where k is the listed element whose translation
    agrees with the product modulo a lattice vector. The factor that makes
    U(g) U(h) = α(g, h) U(k) is exp(2π i q · (v + w − v_k − T)). On an exact
    section this is exp(2π i (q − Rᵀ q) · w). The integer in T has to be kept:
    dropping it leaves a phase of order the coordinate noise.
    """
    q = np.asarray(q, dtype=float)
    n = len(ops)
    alpha = np.ones((n, n), dtype=complex)
    for i, gi in enumerate(ops):
        for j, gj in enumerate(ops):
            product, lattice = gi @ gj
            try:
                matched, nearest = match_operation(product, ops, tol)
            except KeyError:
                raise RuntimeError("little group is not closed") from None
            total = np.asarray(lattice, dtype=float) + np.asarray(nearest, dtype=float)
            phase = (
                np.asarray(gi.translation, dtype=float)
                + np.asarray(gj.translation, dtype=float)
                - np.asarray(matched.translation, dtype=float)
                - total
            )
            alpha[i, j] = np.exp(2j * np.pi * np.dot(q, phase))
    return alpha


def _split_translation(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split x = t + lattice with t in [0, 1) and lattice an integer vector.

    Values within 1e-8 of an integer, including floats that `mod` turns into 1,
    are stored as 0 so two writings of the same translation compare equal.
    """
    raw = np.asarray(raw, dtype=float)
    nearest = np.rint(raw)
    on_integer = np.abs(raw - nearest) < 1e-8
    lattice = np.where(on_integer, nearest, np.floor(raw)).astype(int)
    translation = np.where(on_integer, 0.0, raw - np.floor(raw))
    return translation, lattice


def _key(op: Operation) -> tuple:
    wrapped, _lattice = _split_translation(op.translation)
    return (op.rotation.tobytes(), tuple(np.round(wrapped, 8)))


@dataclass(frozen=True)
class GridSymmetry:
    """Orbits of a Γ-centred mesh under the point group and time reversal.

    `star[i]` indexes `representatives`. `operations[i]`, possibly followed by
    time reversal, maps that representative to grid point i. `rotations[i]` is
    the Cartesian map of a velocity, including its sign under time reversal.
    `little[r]` holds the velocity maps that fix representative r.
    """

    representatives: np.ndarray
    star: np.ndarray
    operations: list
    rotations: np.ndarray
    little: list

    @property
    def sizes(self) -> np.ndarray:
        """Number of grid points in each star."""
        return np.bincount(self.star)

    @property
    def velocity_bases(self) -> list:
        """Orthonormal Cartesian vectors allowed by each little group."""
        bases = []
        for maps in self.little:
            values, vectors = np.linalg.eigh(np.mean(maps, axis=0))
            bases.append(vectors[:, values > 0.5])
        return bases


def grid_symmetry(crystal: Crystal, mesh: np.ndarray, symprec: float = 1e-5) -> GridSymmetry:
    """Use every operation that maps the mesh to itself. Points are in C order."""
    mesh = np.asarray(mesh, dtype=int)
    points = np.indices(tuple(mesh)).reshape(3, -1)
    unique = {}
    for op in space_group_operations(crystal, symprec):
        unique.setdefault(op.rotation.tobytes(), op)
    images, kept = [], []
    inverse = np.linalg.inv(crystal.lattice)
    for op in unique.values():
        inverse_transpose = np.rint(np.linalg.inv(op.rotation)).astype(int).T
        # q' = W^-T q. The mesh is closed if this maps integer labels to integers.
        step = mesh[:, None] * inverse_transpose / mesh[None, :]
        if not np.allclose(step, np.rint(step), atol=1e-9, rtol=0):
            continue
        cart = crystal.lattice @ op.rotation @ inverse
        label = np.rint(step).astype(int) @ points
        for reverse, sign in ((False, 1), (True, -1)):
            images.append(np.ravel_multi_index((sign * label) % mesh[:, None], tuple(mesh)))
            kept.append((op, reverse, sign * cart))
    images = np.array(images)
    representatives, star = np.unique(images.min(axis=0), return_inverse=True)
    first = np.empty(points.shape[1], dtype=int)
    # Reverse order keeps the first operation when several reach a point.
    for index in range(len(kept) - 1, -1, -1):
        first[images[index, representatives]] = index
    # Identity comes first for every representative.
    identity = next(i for i, (op, rev, _) in enumerate(kept) if not rev and np.array_equal(op.rotation, np.eye(3)))
    first[representatives] = identity
    maps = np.array([entry[2] for entry in kept])
    return GridSymmetry(
        representatives,
        star.ravel(),
        [kept[i][0] for i in first],
        maps[first],
        [maps[images[:, r] == r] for r in representatives],
    )
