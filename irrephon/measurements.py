"""Joint real-space measurements for several commensurate wave vectors.

One localized displacement has Bloch amplitude 1/N at every q commensurate
with the supercell. N is the number of primitive cells. The design matrix
stacks -(H_a(q) ε(q)) for every derivative at every selected q. A measurement
is one such displacement. Its plus and minus partners are two force
evaluations, so the DFT count is twice the number of measurements.

The factor 2 in bloch_force is not used. That factor belongs to a cosine
pattern. Time reversal is already built into the derivative basis, so q and
-q are not given separate columns. Acoustic translations are absent from the
Γ basis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fitting import derivative_basis, fit_coefficients, reconstruct_phi
from .structure import Crystal
from .symmetry import is_time_reversal_invariant
from .supercell import cells_in_supercell, minimum_supercell


@dataclass(frozen=True)
class Measurement:
    """Displacement patterns for one supercell and the derivatives they resolve.

    Attributes
    ----------
    patterns
        Real displacement patterns.
    rank
        Rank of the design.
    expected
        Number of derivatives to determine.
    singular_values
        Singular values of the design matrix.
    condition
        Condition number, infinite if rank deficient.
    """

    patterns: tuple[np.ndarray, ...]
    rank: int
    expected: int
    singular_values: np.ndarray
    condition: float

    @property
    def dft_evaluations(self) -> int:
        """Force calculations needed with one signed pair per pattern."""
        return 2 * len(self.patterns)


def commensurate(supercell: np.ndarray, q: np.ndarray) -> bool:
    """Whether the supercell, with lattice vectors in columns, is periodic for wavevector q."""
    image = np.asarray(supercell, dtype=float).T @ np.asarray(q, dtype=float)
    return bool(np.max(np.abs(image - np.rint(image))) <= 1e-6)


def bloch_amplitude(pattern: np.ndarray, q: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Primitive displacement ε(q) of a localized pattern. The factor is 1/N."""
    total = np.zeros(pattern.shape[1:], dtype=complex)
    for index, cell in enumerate(cells):
        total += np.exp(-2j * np.pi * np.dot(q, cell)) * pattern[index]
    return total / len(cells)


def design_matrix(
    groups: list[tuple[np.ndarray, list[np.ndarray]]],
    cells: np.ndarray,
    patterns: list[np.ndarray],
    metric: str = "reciprocal",
) -> np.ndarray:
    """Real design matrix. Columns run through each q, then that q's basis.

    `metric="reciprocal"` weights each wave vector equally. `metric="parseval"`
    multiplies a non-time-reversal-invariant q by √2, because that one column
    stands for both q and −q in a real-space force.
    """
    if not patterns:
        raise ValueError("a measurement needs a displacement")
    active = [(q, basis) for q, basis in groups if len(basis)]
    if not active:
        return np.zeros((0, 0))
    width = sum(len(basis) for _q, basis in active)
    blocks = []
    for pattern in patterns:
        start = 0
        pieces = []
        for q, basis in active:
            amplitude = bloch_amplitude(pattern, q, cells).reshape(-1)
            predicted = np.column_stack([-(matrix @ amplitude) for matrix in basis])
            real = np.vstack([predicted.real, predicted.imag]) * _row_weight(q, metric)
            padded = np.zeros((real.shape[0], width))
            padded[:, start : start + len(basis)] = real
            start += len(basis)
            pieces.append(padded)
        blocks.append(np.vstack(pieces))
    return np.vstack(blocks)


def _row_weight(q: np.ndarray, metric: str) -> float:
    if metric == "reciprocal":
        return 1.0
    if metric != "parseval":
        raise ValueError(f"unknown design metric {metric}")
    return 1.0 if is_time_reversal_invariant(q) else np.sqrt(2.0)


def singular_report(matrix: np.ndarray) -> tuple[int, np.ndarray, float]:
    """Rank, singular values and condition number of a design matrix."""
    singular = np.linalg.svd(matrix, compute_uv=False) if matrix.size else np.zeros(0)
    if singular.size == 0:
        return 0, singular, np.inf
    tolerance = 1e-8 * max(float(singular[0]), 1.0)
    rank = int(np.sum(singular > tolerance))
    condition = np.inf if singular[-1] <= tolerance else float(singular[0] / singular[-1])
    return rank, singular, condition


def select_patterns(
    groups: list[tuple[np.ndarray, list[np.ndarray]]],
    cells: np.ndarray,
    pool_size: int = 24,
) -> Measurement:
    """Fewest displacements, then the smallest condition number, from a fixed pool.

    One and two displacements are searched exhaustively. Larger sets grow by
    adding the pool vector that most increases the rank, and the condition
    number breaks the remaining ties.
    """
    active = [(q, basis) for q, basis in groups if len(basis)]
    expected = sum(len(basis) for _q, basis in active)
    if expected == 0:
        return Measurement((), 0, 0, np.zeros(0), np.inf)
    n_atoms = active[0][1][0].shape[0] // 3
    shape = (len(cells), n_atoms, 3)
    pool = _pool(int(np.prod(shape)), pool_size)
    cached = [design_matrix(active, cells, [vector.reshape(shape)]) for vector in pool]
    single = _best_subset(cached, expected, 1)
    if single is not None:
        return _measurement(active, cells, pool, shape, single, expected)
    paired = _best_subset(cached, expected, 2)
    if paired is not None:
        return _measurement(active, cells, pool, shape, paired, expected)
    grown = _grow(cached, expected)
    return _measurement(active, cells, pool, shape, grown, expected)


def best_planar_pattern(
    groups: list[tuple[np.ndarray, list[np.ndarray]]],
    cells: np.ndarray,
    samples: int = 64,
) -> Measurement:
    """Best one-atom pattern in the xz plane, found by scanning the angle."""
    active = [(q, basis) for q, basis in groups if len(basis)]
    n_atoms = active[0][1][0].shape[0] // 3
    origin = next(index for index, cell in enumerate(cells) if np.all(np.asarray(cell) == 0))
    expected = sum(len(basis) for _q, basis in active)
    best = None
    for step in range(samples):
        theta = np.pi * step / samples
        pattern = np.zeros((len(cells), n_atoms, 3))
        pattern[origin, 0, 0] = np.cos(theta)
        pattern[origin, 0, 2] = np.sin(theta)
        matrix = design_matrix(active, cells, [pattern])
        rank, singular, condition = singular_report(matrix)
        if rank != expected or not np.isfinite(condition):
            continue
        if best is None or condition < best.condition:
            best = Measurement((pattern,), rank, expected, singular, condition)
    if best is None:
        raise RuntimeError("no xz pattern determines every derivative")
    return best


def reconstruction_error(
    groups: list[tuple[np.ndarray, list[np.ndarray]]],
    cells: np.ndarray,
    patterns: list[np.ndarray],
) -> float:
    """Largest coefficient error of the reciprocal product f = −Φε.

    An empty basis is Φ = 0 and is skipped. Real-space supercell forces are
    checked by `realspace_recovery_error`.
    """
    _require_patterns(groups, patterns)
    worst = 0.0
    for q, basis in groups:
        if len(basis) == 0:
            continue
        coefficients = np.arange(1, len(basis) + 1, dtype=float)
        phi = reconstruct_phi(basis, coefficients)
        probes = [bloch_amplitude(pattern, q, cells).reshape(-1) for pattern in patterns]
        forces = [-(phi @ probe) for probe in probes]
        found, rank, _residual = fit_coefficients(basis, probes, forces)
        if rank != len(basis):
            raise RuntimeError(f"reconstruction is rank {rank} of {len(basis)} at {q}")
        worst = max(worst, float(np.max(np.abs(found - coefficients))))
    return worst


def wavevector_bases(crystal: Crystal, q_points: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray, list[np.ndarray]]]:
    """(q, minimum supercell, derivative basis) for each q."""
    found = []
    for q in q_points:
        q = np.asarray(q, dtype=float)
        found.append((q, minimum_supercell(q), derivative_basis(crystal, q)))
    return found


@dataclass(frozen=True)
class CoveredWave:
    """Measurement of one wavevector and its partners in a shared supercell.

    Attributes
    ----------
    q
        Reduced wavevector.
    supercell
        Its minimum supercell.
    n_derivatives
        Number of irreducible derivatives at q.
    alone
        Design for q alone.
    bundled
        Design in the shared cell.
    partners
        Indices of the wavevectors measured together.
    arms
        Symmetry images used for those wavevectors.
    """

    q: np.ndarray
    supercell: np.ndarray
    n_derivatives: int
    alone: Measurement
    bundled: Measurement
    partners: tuple[int, ...]
    arms: tuple[np.ndarray, ...]


def cover_wavevectors(crystal: Crystal, q_points: list[np.ndarray]) -> tuple[list[CoveredWave], tuple[int, ...]]:
    """Measurement for each q, then the cheapest supercells that cover every q.

    A supercell covers a wave vector when any symmetry image, including q → −q,
    lies on its mesh. The design uses the basis at that image. The cover pays
    the bundled count once and does not repeat a q's own supercell when a
    larger cell already determines it.
    """
    waves = wavevector_bases(crystal, q_points)
    stars = [symmetry_images(crystal, q) for q, _cell, _basis in waves]
    cache = {_wave_key(q): basis for q, _cell, basis in waves}
    covered_waves = []
    for host, (q, supercell, basis) in enumerate(waves):
        cells = cells_in_supercell(np.asarray(supercell, dtype=float))
        alone = select_patterns([(q, basis)], cells)
        partners = [host]
        arms = [np.asarray(q, dtype=float)]
        group = [(np.asarray(q, dtype=float), basis)]
        guests = []
        for index, images in enumerate(stars):
            if index == host:
                continue
            arm = _commensurate_arm(supercell, images)
            if arm is None:
                continue
            guests.append((index, arm, _cached_basis(crystal, cache, arm)))
        guests.sort(key=lambda item: len(item[2]), reverse=True)
        bundled = alone
        for index, arm, arm_basis in guests:
            if not arm_basis:
                partners.append(index)
                arms.append(arm)
                continue
            trial = select_patterns(group + [(arm, arm_basis)], cells)
            if len(trial.patterns) != len(alone.patterns):
                continue
            group.append((arm, arm_basis))
            partners.append(index)
            arms.append(arm)
            bundled = trial
        covered_waves.append(
            CoveredWave(
                q=q,
                supercell=supercell,
                n_derivatives=len(basis),
                alone=alone,
                bundled=bundled,
                partners=tuple(partners),
                arms=tuple(arms),
            )
        )
    chosen = _cheapest_cover(covered_waves)
    return covered_waves, chosen


def symmetry_images(crystal: Crystal, q: np.ndarray) -> list[np.ndarray]:
    """Distinct images Rᵀ q and −Rᵀ q, folded into [0, 1)."""
    from .symmetry import space_group_operations

    found = []
    for operation in space_group_operations(crystal):
        rotated = operation.rotation.T @ np.asarray(q, dtype=float)
        for sign in (1.0, -1.0):
            image = _fold(sign * rotated)
            if all(not _same_point(image, previous) for previous in found):
                found.append(image)
    return found


def realspace_recovery_error(
    crystal: Crystal,
    supercell: np.ndarray,
    groups: list[tuple[np.ndarray, list[np.ndarray]]],
    patterns: list[np.ndarray],
) -> float:
    """Recover coefficients from supercell forces built by the real-space pairs.

    Φ is expanded over the supercell mesh, inverted to pair constants, and
    applied to each displacement. The Bloch component of that force is fit
    again. This is not the reciprocal-space product −Φε.
    """
    from .fitting import supercell_force_function
    from .interpolate import pairs_from_mesh

    _require_patterns(groups, patterns)
    if not patterns:
        return 0.0
    truths = []
    points = []
    blocks = []
    width = 3 * crystal.n_atoms
    for q, basis in groups:
        q = np.asarray(q, dtype=float)
        if len(basis) == 0:
            points.append(q)
            blocks.append(np.zeros((width, width), dtype=complex))
            continue
        coefficients = np.arange(1, len(basis) + 1, dtype=float)
        points.append(q)
        blocks.append(reconstruct_phi(basis, coefficients))
        truths.append((q, basis, coefficients))
    expanded_q, expanded_phi = _mesh_with_zeros(crystal, supercell, points, blocks)
    pairs = pairs_from_mesh(crystal, np.asarray(supercell, dtype=int), expanded_phi, expanded_q)
    evaluate = supercell_force_function(crystal, pairs, np.asarray(supercell, dtype=float))
    cells = cells_in_supercell(np.asarray(supercell, dtype=float))
    worst = 0.0
    for q, basis, coefficients in truths:
        probes = [bloch_amplitude(pattern, q, cells).reshape(-1) for pattern in patterns]
        forces = [bloch_amplitude(evaluate(pattern), q, cells).reshape(-1) for pattern in patterns]
        found, rank, _residual = fit_coefficients(basis, probes, forces)
        if rank != len(basis):
            raise RuntimeError(f"real-space reconstruction is rank {rank} of {len(basis)} at {q}")
        worst = max(worst, float(np.max(np.abs(found - coefficients))))
    return worst


def weighted_condition(
    groups: list[tuple[np.ndarray, list[np.ndarray]]],
    cells: np.ndarray,
    patterns: list[np.ndarray],
    metric: str = "parseval",
) -> float:
    """Condition number of `design_matrix` for these patterns and metric."""
    _rank, _singular, condition = singular_report(design_matrix(groups, cells, patterns, metric=metric))
    return condition


def _cheapest_cover(waves: list[CoveredWave]) -> tuple[int, ...]:
    count = len(waves)
    if count > 16:
        return _greedy_cover(waves)
    universe = set(range(count))
    best = None
    for mask in range(1, 1 << count):
        chosen = tuple(index for index in range(count) if mask & (1 << index))
        covered = set()
        cost = 0
        for index in chosen:
            covered.update(waves[index].partners)
            cost += len(waves[index].bundled.patterns)
        if covered != universe:
            continue
        rank = (cost, len(chosen), chosen)
        if best is None or rank < best[0]:
            best = (rank, chosen)
    if best is None:
        raise RuntimeError("no set of supercells covers every wave vector")
    return best[1]


def _greedy_cover(waves: list[CoveredWave]) -> tuple[int, ...]:
    """Pick the cell that covers the most still-open wave vectors per measurement."""
    uncovered = set(range(len(waves)))
    chosen = []
    while uncovered:
        best = None
        best_key = None
        for index, wave in enumerate(waves):
            if index in chosen:
                continue
            gained = [partner for partner in wave.partners if partner in uncovered]
            if not gained:
                continue
            cost = max(len(wave.bundled.patterns), 1)
            key = (len(gained) / cost, len(gained))
            if best is None or key > best_key:
                best = index
                best_key = key
        if best is None:
            raise RuntimeError("no set of supercells covers every wave vector")
        chosen.append(best)
        uncovered.difference_update(waves[best].partners)
    return tuple(chosen)


def _require_patterns(groups, patterns: list[np.ndarray]) -> None:
    if patterns:
        return
    if any(len(basis) for _q, basis in groups):
        raise ValueError("no displacement for a nonempty derivative space")


def _mesh_with_zeros(crystal: Crystal, supercell: np.ndarray, points: list[np.ndarray], blocks: list[np.ndarray]):
    """Star of the supplied Φ, plus a zero matrix at every missing mesh point."""
    from .interpolate import _mesh_key, _wavevector_from_label, expand_mesh, mesh_points

    if points:
        expanded_q, expanded_phi = expand_mesh(crystal, points, blocks, supercell=None)
    else:
        expanded_q, expanded_phi = [], []
    matrix = np.asarray(supercell, dtype=int)
    present = set()
    kept_q = []
    kept_phi = []
    for q, phi in zip(expanded_q, expanded_phi):
        label = _mesh_key(matrix, q)
        if label is None or label in present:
            continue
        present.add(label)
        kept_q.append(q)
        kept_phi.append(phi)
    width = 3 * crystal.n_atoms
    for q in mesh_points(matrix):
        label = _mesh_key(matrix, q)
        if label in present:
            continue
        present.add(label)
        kept_q.append(_wavevector_from_label(matrix, label))
        kept_phi.append(np.zeros((width, width), dtype=complex))
    return kept_q, kept_phi


def _commensurate_arm(supercell: np.ndarray, images: list[np.ndarray]) -> np.ndarray | None:
    for image in images:
        if commensurate(supercell, image):
            return image
    return None


def _cached_basis(crystal: Crystal, cache: dict, q: np.ndarray) -> list[np.ndarray]:
    key = _wave_key(q)
    if key not in cache:
        cache[key] = derivative_basis(crystal, q)
    return cache[key]


def _wave_key(q: np.ndarray) -> tuple[float, ...]:
    return tuple(float(value) for value in np.round(_fold(q), 8))


def _fold(q: np.ndarray) -> np.ndarray:
    folded = np.asarray(q, dtype=float) - np.floor(np.asarray(q, dtype=float) + 1e-10)
    return np.mod(folded, 1.0)


def _same_point(left: np.ndarray, right: np.ndarray) -> bool:
    delta = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    return bool(np.max(np.abs(delta - np.rint(delta))) <= 1e-6)


def _grow(cached: list[np.ndarray], expected: int) -> tuple[int, ...]:
    """Add pool rows until the stacked design has full column rank."""
    chosen: list[int] = []
    remaining = set(range(len(cached)))
    rank = 0
    while rank < expected:
        best = None
        best_key = None
        best_rank = 0
        for index in remaining:
            stacked = cached[index] if not chosen else np.vstack([cached[item] for item in chosen] + [cached[index]])
            trial, singular, condition = singular_report(stacked)
            margin = float(singular[trial - 1]) if trial else 0.0
            score = -condition if trial == expected and np.isfinite(condition) else margin
            key = (trial, score)
            if best is None or key > best_key:
                best = index
                best_key = key
                best_rank = trial
        if best is None:
            raise RuntimeError(f"the pool does not determine {expected} derivatives")
        chosen.append(best)
        remaining.remove(best)
        rank = best_rank
        if not remaining and rank < expected:
            raise RuntimeError(f"{len(chosen)} displacements do not determine {expected} derivatives")
    return tuple(chosen)


def _best_subset(cached: list[np.ndarray], expected: int, size: int) -> tuple[int, ...] | None:
    best_index = None
    best_condition = np.inf
    count = len(cached)
    if size == 1:
        choices = ((index,) for index in range(count))
    else:
        choices = ((left, right) for left in range(count) for right in range(left + 1, count))
    for choice in choices:
        matrix = np.vstack([cached[index] for index in choice])
        rank, _singular, condition = singular_report(matrix)
        if rank == expected and condition < best_condition:
            best_condition = condition
            best_index = choice
    return best_index


def _measurement(groups, cells, pool, shape, indexes: tuple[int, ...], expected: int) -> Measurement:
    patterns = [pool[index].reshape(shape) for index in indexes]
    matrix = design_matrix(groups, cells, patterns)
    rank, singular, condition = singular_report(matrix)
    return Measurement(tuple(patterns), rank, expected, singular, condition)


def _pool(dimension: int, pool_size: int) -> list[np.ndarray]:
    vectors = []
    state = 1
    for _seed in range(pool_size):
        values = np.zeros(dimension)
        for index in range(dimension):
            state = (1103515245 * state + 12345) % 2**31
            values[index] = ((state % 1000) - 500) / 500.0
        peak = float(np.max(np.linalg.norm(values.reshape(-1, 3), axis=1)))
        if peak == 0.0:
            values[0] = 1.0
            peak = 1.0
        vectors.append(values / peak)
    for index in range(dimension):
        values = np.zeros(dimension)
        values[index] = 1.0
        vectors.append(values)
    return vectors
