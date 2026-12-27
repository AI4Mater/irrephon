"""Fourier interpolation of second-order force constants.

Φ(q) on a uniform mesh determines the real-space pairs inside that supercell,
and those pairs determine Φ at every other wave vector. This is exact when the
true pairs already lie in the supercell.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from ..symmetry.structure import Crystal
from ..symmetry.supercell import cells_in_supercell
from .dynamical import Pair, force_constant_matrix


def mesh_points(supercell: np.ndarray) -> list[np.ndarray]:
    """Wave vectors q with Sᵀ q integer, reduced into [0, 1)."""
    supercell = np.asarray(supercell, dtype=float)
    cells = cells_in_supercell(supercell.T)
    points = []
    inverse = np.linalg.inv(supercell)
    for cell in cells:
        q = inverse.T @ cell.astype(float)
        q = q - np.floor(q + 1e-10)
        points.append(q)
    return points


def pairs_from_mesh(crystal: Crystal, supercell: np.ndarray, dynamical_blocks: list[np.ndarray], q_points: list[np.ndarray] | None = None) -> list[Pair]:
    """Inverse discrete Fourier transform of Φ(q) over one supercell.

    The transform phase uses the mesh cell. The stored vector is a shortest
    interatomic image of that cell, ||A(R + x_κ' − x_κ)||. When several images
    tie, the coefficient is split equally so that
    Φ(κ, κ'; R) = Φ(κ', κ; −R)^T still holds on the Wigner–Seitz boundary.
    The wave vectors must be the complete supercell mesh: `|det S|` distinct
    points, each with Sᵀ q an integer vector. An irreducible subset has to be
    expanded with `expand_mesh` first.
    """
    supercell = np.asarray(supercell, dtype=int)
    if q_points is None:
        q_points = mesh_points(supercell)
    if len(q_points) != len(dynamical_blocks):
        raise ValueError("one force-constant matrix is required per mesh wave vector")
    _require_complete_mesh(supercell, q_points)
    cells = cells_in_supercell(supercell)
    count = float(len(q_points))
    accumulated: dict[tuple, np.ndarray] = {}
    n_atoms = crystal.n_atoms
    for kappa in range(n_atoms):
        for kappa_prime in range(n_atoms):
            for cell in cells:
                block = np.zeros((3, 3), dtype=complex)
                rows = slice(3 * kappa, 3 * kappa + 3)
                cols = slice(3 * kappa_prime, 3 * kappa_prime + 3)
                for q, phi in zip(q_points, dynamical_blocks):
                    phase = np.exp(-2j * np.pi * np.dot(q, cell.astype(float)))
                    block += phase * phi[rows, cols]
                block /= count
                if np.linalg.norm(block.imag) > 1e-6 * max(1.0, np.linalg.norm(block.real)):
                    raise ValueError("inverse Fourier transform of Φ is not real")
                real = block.real
                if np.linalg.norm(real) < 1e-8:
                    continue
                images = shortest_images(crystal, supercell, cell, kappa, kappa_prime)
                share = real / len(images)
                for image in images:
                    key = (kappa, kappa_prime, int(image[0]), int(image[1]), int(image[2]))
                    accumulated[key] = accumulated.get(key, 0.0) + share
    pairs = []
    for (kappa, kappa_prime, c0, c1, c2), phi in accumulated.items():
        if np.linalg.norm(phi) < 1e-8:
            continue
        pairs.append(Pair(kappa, kappa_prime, np.array([c0, c1, c2], dtype=float), phi))
    return pairs


def expand_mesh(
    crystal: Crystal,
    q_points: list[np.ndarray],
    dynamical_blocks: list[np.ndarray],
    supercell: np.ndarray | None = None,
    symprec: float = 1e-5,
    time_reversal: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Space-group star of each Φ(q), including q → −q when requested.

    For this package's mechanical matrix U(g; q), the covariance is
    Φ(Rᵀ q) = U(g; q)† Φ(q) U(g; q). Real pair constants also give
    Φ(−q) = Φ(q)*. `time_reversal` adds that partner. Pass `supercell` to keep
    only wave vectors on that mesh and to require the mesh to be covered.
    An anisotropic supercell does not inherit the full point group, so images
    off the mesh are dropped. Without a supercell the full star is returned.
    Wave vectors are folded into [0, 1). Two images of one mesh point must agree.
    """
    from ..symmetry.mechanical import mechanical_matrix
    from ..symmetry.operations import space_group_operations

    if len(q_points) != len(dynamical_blocks):
        raise ValueError("one force-constant matrix is required per wave vector")
    found: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    for q, phi in zip(q_points, dynamical_blocks):
        q = np.asarray(q, dtype=float)
        phi = np.asarray(phi, dtype=complex)
        for operation in space_group_operations(crystal, symprec):
            image = operation.rotation.T @ q
            matrix = mechanical_matrix(crystal, operation, q, symprec=symprec)
            transformed = matrix.conj().T @ phi @ matrix
            _remember_star(found, image, transformed, supercell)
            if time_reversal:
                _remember_star(found, -image, transformed.conj(), supercell)
    if supercell is not None:
        expected = _mesh_labels(supercell)
        if set(found) != expected:
            raise ValueError(
                f"{len(found)} distinct mesh points were generated and the supercell has {len(expected)}"
            )
    points = [item[0] for item in found.values()]
    blocks = [item[1] for item in found.values()]
    return points, blocks


def irreducible_mesh(crystal: Crystal, q_points: list[np.ndarray], symprec: float = 1e-5) -> list[np.ndarray]:
    """Mesh representatives inequivalent under the space group and q → −q.

    The first wave vector in each class is kept, in the order of `q_points`.
    This is the same reduction `expand_mesh` inverts when `time_reversal` is set.
    """
    from ..symmetry.operations import space_group_operations

    operations = space_group_operations(crystal, symprec)
    kept: list[np.ndarray] = []
    for q in q_points:
        q = np.mod(np.asarray(q, dtype=float), 1.0)
        if any(_same_star(q, other, operations) for other in kept):
            continue
        kept.append(q)
    return kept


def _same_star(q: np.ndarray, other: np.ndarray, operations) -> bool:
    for operation in operations:
        rotated = operation.rotation.T @ q
        for sign in (1.0, -1.0):
            image = np.mod(sign * rotated, 1.0)
            delta = image - other
            if np.max(np.abs(delta - np.rint(delta))) < 1e-6:
                return True
    return False


def _remember_star(found: dict, image: np.ndarray, transformed: np.ndarray, supercell: np.ndarray | None) -> None:
    if supercell is None:
        key, representative = _fold_wavevector(image)
    else:
        key = _mesh_key(supercell, image)
        if key is None:
            return
        representative = _wavevector_from_label(supercell, key)
    if key in found:
        _previous, stored = found[key]
        scale = max(1.0, float(np.linalg.norm(stored)))
        if np.linalg.norm(stored - transformed) > 1e-6 * scale:
            raise RuntimeError(f"star images of Φ disagree at {representative}")
        return
    found[key] = (representative, np.array(transformed, copy=True))


def _fold_wavevector(image: np.ndarray) -> tuple[tuple, np.ndarray]:
    """Fold into [0, 1). A value that rounds to 1.0 is the same point as 0.0."""
    folded = np.asarray(image, dtype=float)
    folded = folded - np.floor(folded + 1e-10)
    key_values = np.mod(np.round(folded, 8), 1.0)
    representative = np.array(folded, copy=True)
    for index, key_value in enumerate(key_values):
        if key_value == 0.0 and representative[index] > 0.5:
            representative[index] = 0.0
    return tuple(float(value) for value in key_values), representative


def _mesh_labels(supercell: np.ndarray) -> set[tuple]:
    return {tuple(int(value) for value in cell) for cell in cells_in_supercell(np.asarray(supercell, dtype=float).T)}


def _mesh_key(supercell: np.ndarray, q: np.ndarray) -> tuple | None:
    """Integer label of q in the parallelepiped of Sᵀ, or None if q is off the mesh."""
    matrix = np.asarray(supercell, dtype=float)
    image = matrix.T @ np.asarray(q, dtype=float)
    if np.max(np.abs(image - np.rint(image))) > 1e-6:
        return None
    label = np.rint(image)
    local = np.linalg.solve(matrix.T, label)
    local = local - np.floor(local + 1e-8)
    reduced = np.rint(matrix.T @ local).astype(int)
    return tuple(int(value) for value in reduced)


def _wavevector_from_label(supercell: np.ndarray, label: tuple) -> np.ndarray:
    q = np.linalg.solve(np.asarray(supercell, dtype=float).T, np.asarray(label, dtype=float))
    return q - np.floor(q + 1e-10)


def _require_complete_mesh(supercell: np.ndarray, q_points: list[np.ndarray]) -> None:
    """`|det S|` distinct commensurate wave vectors, one for every mesh point.

    A repeated point, or a reciprocal-lattice copy of a point already present,
    is rejected. The inverse transform divides by the number of supplied
    points, so an extra copy changes every real-space pair.
    """
    expected = _mesh_labels(supercell)
    found = []
    for q in q_points:
        label = _mesh_key(supercell, q)
        if label is None:
            raise ValueError(f"wave vector {np.asarray(q)} is not on the supercell mesh")
        found.append(label)
    if len(q_points) != len(expected) or set(found) != expected:
        raise ValueError("Mesh contains missing or duplicate wave vectors")


def shortest_images(crystal: Crystal, supercell: np.ndarray, cell: np.ndarray, kappa: int, kappa_prime: int, tol: float = 1e-6) -> list[np.ndarray]:
    """Every supercell image minimizing the Cartesian distance between the two atoms.

    The supercell basis is LLL-reduced, then a Schnorr–Euchner enumeration
    finds every closest vector. The bound follows the Gram–Schmidt lengths,
    so one long axis does not force a cube of offsets along the short axes.
    """
    from ..symmetry.supercell import lll_unimodular

    origin = np.asarray(cell, dtype=float)
    shift = crystal.frac[kappa_prime] - crystal.frac[kappa]
    cartesian = crystal.lattice @ np.asarray(supercell, dtype=float)
    target = -crystal.lattice @ (origin + shift)
    transform = lll_unimodular(cartesian)
    reduced = cartesian @ transform
    coordinates = _closest_coordinates(reduced, target, tol)
    unique = []
    seen = set()
    integer_supercell = np.asarray(supercell, dtype=int)
    for coordinate in coordinates:
        image = np.rint(origin + integer_supercell @ (transform @ coordinate)).astype(int)
        key = (int(image[0]), int(image[1]), int(image[2]))
        if key in seen:
            continue
        seen.add(key)
        unique.append(np.array(key, dtype=float))
    return unique


def _closest_coordinates(basis: np.ndarray, target: np.ndarray, tol: float) -> list[np.ndarray]:
    """Integer coordinates of every lattice vector within `tol` of the minimum distance to `target`."""
    count = basis.shape[1]
    mu = np.zeros((count, count))
    orthogonal = np.zeros_like(basis)
    norms = np.zeros(count)
    for index in range(count):
        orthogonal[:, index] = basis[:, index]
        for previous in range(index):
            if norms[previous] <= 1e-18:
                raise RuntimeError("shortest-image basis is singular")
            mu[index, previous] = float(np.dot(basis[:, index], orthogonal[:, previous]) / norms[previous])
            orthogonal[:, index] -= mu[index, previous] * orthogonal[:, previous]
        norms[index] = float(np.dot(orthogonal[:, index], orthogonal[:, index]))
        if norms[index] <= 1e-18:
            raise RuntimeError("shortest-image basis is singular")
    tau = np.array([float(np.dot(target, orthogonal[:, index]) / norms[index]) for index in range(count)])
    babai = np.zeros(count)
    for index in range(count - 1, -1, -1):
        center = tau[index] - sum(mu[later, index] * babai[later] for later in range(index + 1, count))
        babai[index] = np.rint(center)
    best = float(np.linalg.norm(basis @ babai - target))
    bound = (best + tol) ** 2
    coordinate = np.zeros(count, dtype=int)
    collected: list[np.ndarray] = []

    def visit(level: int, partial: float) -> None:
        nonlocal best, bound
        if level < 0:
            length = float(np.linalg.norm(basis @ coordinate.astype(float) - target))
            if length < best - tol:
                best = length
                bound = (best + tol) ** 2
                collected.clear()
                collected.append(coordinate.copy())
            elif length <= best + tol:
                collected.append(coordinate.copy())
            return
        center = tau[level] - sum(mu[later, level] * coordinate[later] for later in range(level + 1, count))
        nearest = int(np.rint(center))
        sign = 1 if center >= nearest else -1
        for step in range(10001):
            if step == 0:
                guess = nearest
            elif step % 2 == 1:
                guess = nearest + sign * ((step + 1) // 2)
            else:
                guess = nearest - sign * (step // 2)
            contribution = norms[level] * (guess - center) ** 2
            if partial + contribution > bound + 1e-8 * max(bound, 1.0):
                return
            coordinate[level] = guess
            visit(level - 1, partial + contribution)
        raise RuntimeError("shortest-image enumeration did not prune")

    visit(count - 1, 0.0)
    if not collected:
        collected.append(np.rint(babai).astype(int))
    lengths = [float(np.linalg.norm(basis @ item.astype(float) - target)) for item in collected]
    minimum = min(lengths)
    return [item for item, length in zip(collected, lengths) if length <= minimum + tol]


def interpolate_phi(crystal: Crystal, pairs: list[Pair], q: np.ndarray) -> np.ndarray:
    """Φ(q) from real-space pairs. Same transform as the forward dynamical matrix."""
    return force_constant_matrix(crystal, pairs, q)


def anchor_directions(crystal):
    """Shortest lattice vectors, including ties, of the seven nonzero classes modulo twice the lattice."""
    # A unimodular rebasing permutes the seven nonzero classes of L/2L.
    # Keep every shortest representative including ties. Even highly
    # anisotropic lattices then have directions spanning all three axes.
    doubled = 2*np.eye(3, dtype=int)
    return np.array([
        image for parity in product(range(2), repeat=3) if any(parity)
        for image in shortest_images(crystal, doubled, parity, 0, 0)
    ], dtype=int)


def anchor_weights(q, directions):
    """Periodic leg weights. At all Γ use the anchor mean."""
    sine = np.sin(np.pi * (q @ directions.T))
    scale = np.max(abs(sine))
    if scale == 0:
        return np.full(len(q), 1 / len(q))
    weights = np.sum((sine / scale) ** 2, axis=1)
    return weights / weights.sum()
