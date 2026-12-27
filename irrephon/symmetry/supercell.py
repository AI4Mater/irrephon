"""Smallest supercell commensurate with one phonon wave vector.

Fu et al. show that the minimum supercell for N wave vectors is the integer
kernel obtained from the Smith normal form. For phonons, N = 2 and crystal
momentum fixes one vector, so the matrix Q' is a single integer row
L q. The least `|det S|` is L / gcd(L q, L), and a basis is completed to a
unimodular matrix by the extended Euclidean algorithm.
"""

from __future__ import annotations

import numpy as np

from .operations import WAVEVECTOR_RTOL, clean_wavevector, is_gamma
from .structure import Crystal


def minimum_supercell(q: np.ndarray) -> np.ndarray:
    """Columns are supercell vectors in the primitive-cell basis. S^T q is an integer vector."""
    q = clean_wavevector(q)
    if is_gamma(q):
        return np.eye(3, dtype=int)
    denom = 1
    for value in q:
        denom = _lcm(denom, _denominator(float(value)))
    integer = np.rint(q * denom).astype(int)
    content = _gcd3(int(integer[0]), int(integer[1]), int(integer[2]))
    # q = (content / denom) * primitive. Coprime cancellation fixes the modulus
    # at denom / gcd(content, denom), and the direction must stay primitive.
    reduced = integer // content
    modulus = denom // int(np.gcd(content, denom))
    unimodular = _send_to_e1(reduced)
    supercell = unimodular @ np.diag([modulus, 1, 1])
    return _reduce_supercell(supercell)


def minimum_supercell_waves(q_points: list[np.ndarray]) -> np.ndarray:
    """Smallest supercell commensurate with every listed wave vector.

    Columns are supercell vectors in the primitive basis. The basis is
    LLL-reduced, so a minimum-volume cell is also compact: the Smith basis
    alone can be skewed enough that a later shortest-image search would
    allocate billions of offsets. For a single wave vector this is the same
    lattice as `minimum_supercell`. For an Nth-order process whose wave
    vectors already sum to a reciprocal-lattice vector, drop one vector
    before calling this: the paper's Q' has N−1 rows.
    """
    points = [clean_wavevector(q) for q in q_points]
    if not points:
        return np.eye(3, dtype=int)
    modulus = 1
    for q in points:
        for value in q:
            modulus = _lcm(modulus, _denominator(float(value)))
    rows = [np.rint(q * modulus).astype(int) for q in points]
    matrix = np.vstack(rows)
    _left, diagonal, column = _smith_normal_form(matrix)
    factors = []
    for index in range(3):
        invariant = int(diagonal[index, index]) if index < diagonal.shape[0] else 0
        if invariant == 0:
            factors.append(1)
        else:
            factors.append(modulus // int(np.gcd(invariant, modulus)))
    supercell = column @ np.diag(factors)
    return _reduce_supercell(supercell)


def cells_in_supercell(supercell: np.ndarray) -> np.ndarray:
    """Integer primitive cells inside the parallelepiped spanned by the columns of S."""
    supercell = np.asarray(supercell, dtype=float)
    corners = [supercell @ np.array(bits, dtype=float) for bits in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1))]
    stacked = np.vstack(corners)
    low = np.floor(stacked.min(axis=0)).astype(int) - 1
    high = np.ceil(stacked.max(axis=0)).astype(int) + 1
    found = []
    for i in range(int(low[0]), int(high[0]) + 1):
        for j in range(int(low[1]), int(high[1]) + 1):
            for k in range(int(low[2]), int(high[2]) + 1):
                local = np.linalg.solve(supercell, np.array([i, j, k], dtype=float))
                if np.all(local >= -1e-8) and np.all(local < 1.0 - 1e-8):
                    found.append([i, j, k])
    return np.array(found, dtype=int)


def supercell_crystal(crystal: Crystal, supercell: np.ndarray) -> Crystal:
    """Supercell with sites in cell-major order.

    VASP POSCAR output groups those sites by species. `write_poscar` does that,
    and `vasp_site_permutation` maps the grouped force rows back.
    """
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


def _smith_normal_form(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integer Smith form D = L @ M @ R with L and R unimodular.

    Each pivot is reduced by the Euclidean algorithm. A nonzero remainder
    smaller than the pivot is swapped into the pivot; subtracting a zero
    quotient and retrying the same entry does not terminate.
    """
    left_size, right_size = matrix.shape
    work = np.array(matrix, dtype=int, copy=True)
    left = np.eye(left_size, dtype=int)
    right = np.eye(right_size, dtype=int)
    steps = 0
    pivot = 0
    while pivot < min(left_size, right_size):
        if np.all(work[pivot:, pivot:] == 0):
            break
        _move_pivot(work, left, right, pivot)
        while True:
            steps += 1
            if steps > 10000:
                raise RuntimeError("Smith normal form did not terminate")
            _euclidean_rows(work, left, pivot)
            _euclidean_columns(work, right, pivot)
            if int(work[pivot, pivot]) < 0:
                work[pivot, :] *= -1
                left[pivot, :] *= -1
            if _border_clear(work, pivot) and _pivot_divides_block(work, pivot):
                break
            if not _border_clear(work, pivot):
                continue
            if not _fold_undivided_row(work, left, pivot):
                break
        pivot += 1
    return left, work, right


def _move_pivot(work, left, right, pivot) -> None:
    block = np.abs(work[pivot:, pivot:])
    nonzero = np.argwhere(block != 0)
    if len(nonzero) == 0:
        return
    best = min(nonzero, key=lambda index: block[index[0], index[1]])
    row = pivot + int(best[0])
    col = pivot + int(best[1])
    if row != pivot:
        work[[pivot, row]] = work[[row, pivot]]
        left[[pivot, row]] = left[[row, pivot]]
    if col != pivot:
        work[:, [pivot, col]] = work[:, [col, pivot]]
        right[:, [pivot, col]] = right[:, [col, pivot]]


def _euclidean_rows(work, left, pivot) -> None:
    """Clear entries below the pivot, swapping the smaller remainder upward."""
    row = pivot + 1
    guard = 0
    while row < work.shape[0]:
        entry = int(work[row, pivot])
        if entry == 0:
            row += 1
            continue
        guard += 1
        if guard > 10000:
            raise RuntimeError("Smith normal form did not terminate")
        pivot_value = int(work[pivot, pivot])
        if pivot_value == 0 or abs(entry) < abs(pivot_value):
            work[[pivot, row]] = work[[row, pivot]]
            left[[pivot, row]] = left[[row, pivot]]
            row = pivot + 1
            continue
        quot = entry // pivot_value
        work[row, :] = work[row, :] - quot * work[pivot, :]
        left[row, :] = left[row, :] - quot * left[pivot, :]


def _euclidean_columns(work, right, pivot) -> None:
    """Clear entries to the right of the pivot, swapping the smaller remainder in."""
    col = pivot + 1
    guard = 0
    while col < work.shape[1]:
        entry = int(work[pivot, col])
        if entry == 0:
            col += 1
            continue
        guard += 1
        if guard > 10000:
            raise RuntimeError("Smith normal form did not terminate")
        pivot_value = int(work[pivot, pivot])
        if pivot_value == 0 or abs(entry) < abs(pivot_value):
            work[:, [pivot, col]] = work[:, [col, pivot]]
            right[:, [pivot, col]] = right[:, [col, pivot]]
            col = pivot + 1
            continue
        quot = entry // pivot_value
        work[:, col] = work[:, col] - quot * work[:, pivot]
        right[:, col] = right[:, col] - quot * right[:, pivot]


def _border_clear(work, pivot) -> bool:
    if np.any(work[pivot + 1 :, pivot] != 0):
        return False
    if np.any(work[pivot, pivot + 1 :] != 0):
        return False
    return True


def _pivot_divides_block(work, pivot) -> bool:
    pivot_value = int(work[pivot, pivot])
    if pivot_value == 0:
        return bool(np.all(work[pivot:, pivot:] == 0))
    return bool(np.all(work[pivot + 1 :, pivot + 1 :] % pivot_value == 0))


def _fold_undivided_row(work, left, pivot) -> bool:
    """Add a row the pivot does not divide, so the next Euclidean step can reduce it."""
    pivot_value = int(work[pivot, pivot])
    for row in range(pivot + 1, work.shape[0]):
        for col in range(pivot + 1, work.shape[1]):
            if int(work[row, col]) % pivot_value != 0:
                work[pivot, :] = work[pivot, :] + work[row, :]
                left[pivot, :] = left[pivot, :] + left[row, :]
                return True
    return False


def _denominator(frac: float, limit: int = 4096) -> int:
    """Reject offsets too fine to resolve with a denominator up to `limit`."""
    from fractions import Fraction

    distance = abs(frac - round(frac))
    nearest = Fraction(distance).limit_denominator(limit)
    if abs(distance - float(nearest)) > WAVEVECTOR_RTOL * distance:
        raise ValueError(f"{frac} is not rational with denominator ≤ {limit}")
    return nearest.denominator


def _lcm(a: int, b: int) -> int:
    return abs(a * b) // int(np.gcd(a, b))


def _gcd3(a: int, b: int, c: int) -> int:
    return int(np.gcd(np.gcd(abs(a), abs(b)), abs(c)))


def _send_to_e1(vector: np.ndarray) -> np.ndarray:
    """Unimodular Q with Q^T vector = (1, 0, 0), gcd(vector) = 1.

    Q is built by integer row reduction, so |det Q| = 1. A kernel assembled
    from pairwise cross products is not always a primitive Z-basis and was
    producing supercells twice as large as the minimum.
    """
    transformed = _clear_vector(np.array([int(x) for x in vector], dtype=int))
    image = transformed @ np.array(vector, dtype=int)
    if abs(int(image[0])) != 1 or image[1] != 0 or image[2] != 0:
        raise RuntimeError("unimodular completion failed")
    if int(round(np.linalg.det(transformed))) < 0:
        transformed = transformed.copy()
        transformed[1] *= -1
    return transformed.T


def _gcdex(a: int, b: int) -> tuple[int, int, int]:
    """Return g, x, y with a x + b y = g."""
    if b == 0:
        return abs(a), (1 if a >= 0 else -1), 0
    g, x, y = _gcdex(b, a % b)
    return g, y, x - (a // b) * y


def _clear_vector(vector: np.ndarray) -> np.ndarray:
    """Unimodular U with U @ vector = (±1, 0, 0)."""
    matrix = np.eye(3, dtype=int)
    values = np.array(vector, dtype=int)
    _elim_pair(values, matrix, 0, 1)
    _elim_pair(values, matrix, 0, 2)
    if values[0] < 0:
        values[0] *= -1
        matrix[0] *= -1
    if abs(int(values[0])) != 1 or values[1] != 0 or values[2] != 0:
        raise RuntimeError(f"expected a primitive vector, got {vector}")
    return matrix


def _reduce_supercell(supercell: np.ndarray) -> np.ndarray:
    """Unimodular column reduction. The determinant and commensurability are unchanged."""
    transform = lll_unimodular(np.asarray(supercell, dtype=float))
    reduced = np.asarray(supercell, dtype=int) @ transform
    if int(round(np.linalg.det(reduced))) < 0:
        reduced = reduced.copy()
        reduced[:, 0] *= -1
    return reduced


def lll_unimodular(basis: np.ndarray, delta: float = 0.75) -> np.ndarray:
    """Integer unimodular U with basis @ U LLL-reduced. Columns are the vectors."""
    vectors = np.array(basis, dtype=float, copy=True)
    transform = np.eye(vectors.shape[1], dtype=int)
    k = 1
    steps = 0
    while k < vectors.shape[1]:
        steps += 1
        if steps > 10000:
            raise RuntimeError("LLL reduction did not terminate")
        mu, norms = _gram_schmidt(vectors)
        for j in range(k - 1, -1, -1):
            if abs(mu[k, j]) > 0.5:
                shift = int(np.round(mu[k, j]))
                vectors[:, k] -= shift * vectors[:, j]
                transform[:, k] -= shift * transform[:, j]
                mu, norms = _gram_schmidt(vectors)
        if norms[k] >= (delta - mu[k, k - 1] ** 2) * norms[k - 1]:
            k += 1
        else:
            vectors[:, [k, k - 1]] = vectors[:, [k - 1, k]]
            transform[:, [k, k - 1]] = transform[:, [k - 1, k]]
            k = max(k - 1, 1)
    if abs(int(round(np.linalg.det(transform)))) != 1:
        raise RuntimeError("LLL transform is not unimodular")
    return transform


def _gram_schmidt(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = vectors.shape[1]
    mu = np.zeros((count, count))
    orthogonal = np.zeros_like(vectors)
    norms = np.zeros(count)
    for i in range(count):
        orthogonal[:, i] = vectors[:, i]
        for j in range(i):
            mu[i, j] = float(np.dot(vectors[:, i], orthogonal[:, j]) / norms[j]) if norms[j] > 1e-18 else 0.0
            orthogonal[:, i] -= mu[i, j] * orthogonal[:, j]
        norms[i] = float(np.dot(orthogonal[:, i], orthogonal[:, i]))
    return mu, norms


def _elim_pair(values: np.ndarray, matrix: np.ndarray, i: int, j: int) -> None:
    """Euclidean algorithm on two entries, applied as integer row operations."""
    while values[j] != 0:
        quot = int(values[i] // values[j])
        values[i] -= quot * values[j]
        matrix[i] -= quot * matrix[j]
        values[[i, j]] = values[[j, i]]
        matrix[[i, j]] = matrix[[j, i]]
