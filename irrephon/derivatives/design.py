"""Finite-difference measurements for order N from perturbative derivatives.

The first-principles code supplies the derivative of order eta (0 energy,
1 force, 2 force constants). The other N-eta legs are real displacements.
"""

import warnings
from dataclasses import dataclass
from itertools import combinations_with_replacement, islice, product
from math import ceil, comb, factorial, gcd, prod

import numpy as np

from .differences import GeometryRegistry, TailFit, central_stencil, finite_real, quadratic_tail
from .irrep_patterns import irrep_patterns
from .order import groups, occupations
from .probes import ForceCell, select_lone, snap_waves, standing_waves


class OrderCell(ForceCell):
    """Contract normalized symmetric blocks without forming ordered N-tensors."""

    def repeated(self, patterns, orbits=None):
        """Design matrix when all displaced legs share one pattern. Rows are pattern, cell, atom, Cartesian."""
        u = finite_real(patterns, "patterns")
        if u.shape[1:] != self.shape:
            raise ValueError(f"expected patterns of shape (p, {self.shape})")
        model = self.model
        d = model.dim
        n = self.shape[0]
        amp = self.phase @ u.reshape(len(u), n, d) / n
        orbits = model.orbits if orbits is None else orbits
        width = sum(o.count for o in orbits)
        result = np.zeros((u.size, width))
        features = {}

        def feature(q, m):
            if (q, m) not in features:
                words, norm, _, _ = occupations(d, m)
                features[q, m] = np.prod(amp[:, self.local[q]][:, words], axis=2) * norm
            return features[q, m]

        start = 0
        for orbit in orbits:
            if not orbit.count:
                continue
            out = np.zeros((len(u), n, d, orbit.count), complex)
            for key, action in orbit.arms.items():
                if not all(q in self.local for q in key):
                    continue
                block = action.apply(orbit.basis)
                entries = groups(key)
                # Differentiate the ordered energy sum divided by N!, then
                # multiply by (N-1)! for the repeated directional derivative.
                scale = factorial(model.order - 1) / prod(factorial(m) for _, m in entries)
                for axis, (q, m) in enumerate(entries):
                    # Contract the other q groups before removing one leg.
                    factors = [feature(k, r) for k, r in entries if k != q]
                    moved = np.moveaxis(block, axis, -2)
                    if factors:
                        vec = factors[0]
                        for v in factors[1:]:
                            vec = (vec[:, :, None] * v[:, None, :]).reshape(len(u), -1)
                        part = (vec @ moved.reshape(vec.shape[1], -1)).reshape(
                            len(u), moved.shape[-2], orbit.count
                        )
                    else:
                        part = np.broadcast_to(moved, (len(u), *moved.shape))
                    if m == 1:
                        force = part
                    else:
                        _, _, remove, root = occupations(d, m)
                        # d/dx_j of the normalized monomial is sqrt(m*n_j)
                        # times the normalized monomial with one j removed.
                        lower = feature(q, m - 1)
                        jac = lower[:, remove] * root * np.sqrt(m)
                        force = jac.transpose(0, 2, 1) @ part
                    out[:, self.local[q]] -= scale * force
            real = self.phase.T @ out.reshape(len(u), n, -1)
            if abs(real.imag).max() > 1e-8 * max(1.0, abs(real).max()):
                raise ValueError("nonreal order-N force")
            result[:, start : start + orbit.count] = real.real.reshape(u.size, -1)
            start += orbit.count
        return result

    def design(self, directions, orbits=None):
        """Rows are probe, cell, site, Cartesian. Input is (probes,N-1,*shape)."""
        u = finite_real(directions, "directions")
        r = self.model.order - 1
        if u.shape[1:] != (r, *self.shape) or not len(u):
            raise ValueError("expected a nonempty list of N-1 direction sets")
        if np.all(u == u[:, :1]):
            return self.repeated(u[:, 0], orbits)
        # Polarization of a homogeneous polynomial. Opposite corners agree.
        signs = np.array([(1, *s) for s in product((-1, 1), repeat=r - 1)])
        weights = signs.prod(axis=1) / (len(signs) * factorial(r))
        width = sum(o.count for o in (self.model.orbits if orbits is None else orbits))
        out = np.empty((len(u), prod(self.shape), width))
        batch = max(1, 128 // len(signs))
        for i in range(0, len(u), batch):
            mixed = np.tensordot(signs, u[i : i + batch], axes=(1, 1))
            rows = self.repeated(mixed.reshape(-1, *self.shape), orbits)
            out[i : i + batch] = np.tensordot(
                weights, rows.reshape(len(signs), -1, prod(self.shape), width), axes=(0, 0)
            )
        return out.reshape(len(u) * prod(self.shape), width)

    def observable(self, directions, derivative=1, orbits=None):
        """Rows for the energy, force or higher derivative of each probe.

        Input is `(probes, N-derivative, *shape)`. Forces keep their physical
        sign. Every other derivative is the plain derivative of the energy.
        """
        if derivative == 1:
            return self.design(directions, orbits)
        u = finite_real(directions, "directions")
        r = self.model.order - derivative
        if u.shape[1:] != (r, *self.shape) or not len(u):
            raise ValueError("expected a nonempty list of N-derivative direction sets")
        size = prod(self.shape)
        if derivative == 0:
            rows = self.design(u[:, :-1], orbits).reshape(len(u), size, -1)
            return -np.einsum("pi,pix->px", u[:, -1].reshape(len(u), size), rows)
        # One more differentiated leg along every Cartesian coordinate.
        unit = np.broadcast_to(np.eye(size).reshape(1, size, 1, *self.shape), (len(u), size, 1, *self.shape))
        known = np.broadcast_to(u[:, None], (len(u), size, r, *self.shape))
        legs = np.concatenate([known, unit], axis=2).reshape(-1, r + 1, *self.shape)
        rows = self.observable(legs, derivative - 1, orbits)
        return -rows if derivative == 2 else rows


@dataclass
class Measurement:
    """Displacement directions in one supercell and their design matrix.

    Attributes
    ----------
    cell
        Probe supercell.
    directions
        Shape (probes, displaced legs, cells, atoms, 3).
    matrix
        Map from all model coefficients to the stacked responses.
    target_rank
        Number of coefficients assigned to this cell.
    derivative
        Order supplied by the first-principles code: 0 energy, 1 force, 2 force constants.
    """

    cell: OrderCell
    directions: np.ndarray
    matrix: np.ndarray
    target_rank: int
    derivative: int = 1

    @property
    def response_shape(self):
        """Shape returned by the first-principles callback."""
        return self.cell.shape * self.derivative

    @property
    def pattern_bound(self):
        """Fewest patterns that could resolve target_rank in this cell alone."""
        return ceil(self.target_rank / _independent_rows(self.cell, self.derivative))

    def geometries(self):
        """Distinct displaced structures per amplitude, without the undistorted one."""
        registry = GeometryRegistry()
        for _, u, _ in self.stencil(1.0):
            if np.any(u):
                registry.index(u)
        return len(registry.offsets)

    def stencil(self, step):
        """Coalesce equivalent repeated geometries, including shared zero corners."""
        if not np.isfinite(step) or step <= 0:
            raise ValueError("invalid step")
        for probe, directions in enumerate(self.directions):
            for offset, weight in central_stencil(directions):
                yield probe, step * offset, weight / step ** len(directions)


@dataclass
class OrderFit:
    """Result of an order-N fit.

    Attributes
    ----------
    coefficients
        One real number per irreducible derivative, in eV/Å^N.
    residual
        L2 norm of the fit error.
    relative_residual
        Residual over the response norm, None for a vanishing response.
    pattern_residuals
        Relative residual of each probe.
    response
        Fitted zero-step response.
    tail
        Step extrapolation, set by `OrderPlan.measure`.
    evaluations
        Number of distinct calculations used.
    noise_gain
        Standard deviation of each coefficient per unit of independent raw noise.
    coefficient_noise_ratio
        Expected coefficient noise over the coefficient norm at the given tolerance.
    response_atol
        Tolerance allowed for each response component.
    step_responses
        Finite-difference response at every step.
    """

    coefficients: np.ndarray
    residual: float
    relative_residual: float | None
    pattern_residuals: np.ndarray
    response: np.ndarray
    tail: TailFit | None = None
    evaluations: int = 0
    noise_gain: np.ndarray | None = None
    coefficient_noise_ratio: float | None = None
    response_atol: np.ndarray | None = None
    step_responses: np.ndarray | None = None


@dataclass(frozen=True)
class Selection:
    """A few derivatives in named coordinates, for a plan that measures only them.

    Attributes
    ----------
    indices
        Positions of the derivatives in their `SymmetryCoordinates`.
    functionals
        Rows that give their values from the coefficients of the model.
    columns
        Coefficients of the model for a unit value of each.
    """

    indices: list
    functionals: np.ndarray
    columns: np.ndarray


class OrderPlan:
    """Joint real least squares across all selected cells, in model.orbits order.

    With a `Selection` the unknowns are the selected derivatives instead of
    all coefficients of the model.
    """

    def __init__(self, model, method, measurements, selection=None):
        self.selection = selection
        self.model = model
        self.method = method
        self.measurements = measurements
        self.matrix = (
            np.vstack([m.matrix for m in measurements]) if measurements else np.zeros((0, model.count))
        )
        if selection is not None:
            self.matrix = self.matrix @ selection.columns
        self.singular_values = np.linalg.svd(self.matrix, compute_uv=False)
        sv = self.singular_values
        self.rank = int(np.count_nonzero(sv > sv[0] * 1e-10)) if len(sv) else 0
        if self.rank != self.matrix.shape[1]:
            raise ValueError(f"joint design rank {self.rank} of {self.matrix.shape[1]}")
        self.condition = sv[0] / sv[-1] if len(sv) else 1.0
        self.pattern_count = sum(len(m.directions) for m in measurements)
        self.derivative = measurements[0].derivative if measurements else 1

    @classmethod
    def from_patterns(cls, model, patterns, method="saved"):
        """Plan for given displacement patterns instead of designed ones.

        Parameters
        ----------
        model
            `OrderMesh` with the derivatives to determine.
        patterns
            Pairs of an integer supercell and a real pattern of shape
            (cells, atoms, 3). Patterns in the same supercell are grouped, in
            the order in which the supercells first appear.
        method
            Name stored with the plan.
        """
        grouped = {}
        for supercell, pattern in patterns:
            s = np.asarray(supercell)
            if s.shape != (3, 3) or not np.array_equal(s, np.rint(s)):
                raise ValueError("a pattern needs an integer supercell")
            grouped.setdefault(tuple(int(x) for x in s.ravel()), []).append(finite_real(pattern, "pattern"))
        measurements = []
        for key, group in grouped.items():
            cell = OrderCell(model, np.reshape(key, (3, 3)))
            if any(u.shape != cell.shape for u in group):
                raise ValueError(f"expected patterns of shape {cell.shape}")
            directions = repeat_pattern(group, model.order - 1)
            matrix = cell.observable(directions, 1)
            measurements.append(Measurement(cell, directions, matrix, np.linalg.matrix_rank(matrix), 1))
        return cls(model, method, measurements)

    def replace(self, coefficients, fit):
        """Coefficients of the model with the selected derivatives taken from `fit`.

        Parameters
        ----------
        coefficients
            All coefficients of the model, from a complete fit.
        fit
            `OrderFit` of this plan, which must come from `design_lone`.
        """
        if self.selection is None:
            raise ValueError("this plan measures all derivatives, there is nothing to replace")
        x = finite_real(coefficients, "coefficients")
        if x.shape != (self.model.count,):
            raise ValueError(f"expected {self.model.count} coefficients")
        change = fit.coefficients - self.selection.functionals @ x
        return x + self.selection.columns @ change

    def cost(self, exponent=2):
        """Relative time per amplitude if one run scales as atoms**exponent."""
        return sum(m.geometries() * prod(m.cell.shape[:2]) ** exponent for m in self.measurements)

    def fit(self, response, *, response_atol=0.0, residual_warn=0.01, residual_raise=0.1):
        """Fit a flat zero-step response and check the residual of every probe.

        Parameters
        ----------
        response
            Responses stacked in the row order of `matrix`.
        response_atol
            Absolute tolerance. Residuals below it are never reported.
        residual_warn, residual_raise
            Relative limits per probe. None disables a limit.

        Returns
        -------
        OrderFit
            Coefficients and residuals.
        """
        y = finite_real(response, "response")
        if y.shape != (self.matrix.shape[0],):
            raise ValueError("expected a flat response matching the design")
        allowance = np.broadcast_to(finite_real(response_atol, "response tolerance"), y.shape)
        if np.any(allowance < 0):
            raise ValueError("response tolerance must be nonnegative")
        x = np.linalg.lstsq(self.matrix, y, rcond=1e-10)[0]
        prediction = self.matrix @ x
        error = np.linalg.norm(prediction - y)
        norm = np.linalg.norm(y)
        # A single LID pattern can vanish for a particular potential. Do
        # not divide floating-point noise by the magnitude of a true zero.
        floor = 64 * np.finfo(float).eps * (norm + self.singular_values[:1].sum() * np.linalg.norm(x))
        ratios = []
        exceeds = []
        labels = []
        start = 0
        for i, m in enumerate(self.measurements):
            end = start + len(m.matrix)
            rows = slice(start, end)
            shape = (len(m.directions), -1)
            signal = np.linalg.norm(y[rows].reshape(shape), axis=1)
            diff = np.linalg.norm((prediction[rows] - y[rows]).reshape(shape), axis=1)
            relative = np.divide(diff, signal, out=np.full_like(diff, np.inf), where=signal > 0)
            relative[diff <= floor] = 0.0
            ratios.extend(relative)
            exceeds.extend(diff > np.linalg.norm(allowance[rows].reshape(shape), axis=1) + floor)
            labels.extend(f"cell {i} p{j:03d}" for j in range(len(signal)))
            start = end
        for threshold, fatal in ((residual_raise, True), (residual_warn, False)):
            if threshold is None:
                continue
            if not np.isfinite(threshold) or threshold < 0:
                raise ValueError("expected a nonnegative residual tolerance")
            bad = [
                f"{label} {ratio:.2%}"
                for label, ratio, resolved in zip(labels, ratios, exceeds)
                if resolved and ratio > threshold
            ]
            if bad:
                message = "order-N fit residual exceeds tolerance for " + ", ".join(bad)
                if fatal:
                    raise ValueError(message)
                warnings.warn(message, stacklevel=2)
        return OrderFit(
            x,
            error,
            error / norm if norm else None,
            np.asarray(ratios),
            y,
            response_atol=allowance.copy(),
        )

    def measure(self, forces, steps, *, select=True, weight_by_step=False, force_atol=0.0, **limits):
        """forces(S,u) returns the cell-major response. Cache shared corners across steps.

        It is the energy in eV, the force in eV/Å, or the matrix of second
        energy derivatives in eV/Å², matching the plan's derivative order.
        force_atol has the units of that response.
        """
        if select and weight_by_step:
            raise ValueError("step weighting requires select=False")
        if not np.isscalar(force_atol) or not np.isfinite(force_atol) or force_atol < 0:
            raise ValueError("expected nonnegative raw force tolerance")
        h = finite_real(steps, "steps")
        if h.ndim != 1 or len(h) < (4 if select else 1) or np.any(h <= 0) or len(np.unique(h)) != len(h):
            raise ValueError("invalid amplitude grid for the selected extrapolation")
        if not self.measurements:
            return self.fit(np.empty(0), **limits)
        tail, allowance, influence, evaluations, responses = sample_response(
            self.measurements, forces, h, select, weight_by_step, force_atol
        )
        result = self.fit(tail.intercept, response_atol=allowance, **limits)
        result.step_responses = responses
        result.tail = tail
        result.evaluations = evaluations
        # Independent unit-variance raw response errors. Shared geometries use
        # the same error, so add their influence before taking the norm.
        pinv = np.linalg.pinv(self.matrix, rcond=1e-10)
        variance = np.zeros(self.rank)
        for terms in influence:
            jac = sum(pinv[:, rows] * weight for rows, weight in terms)
            variance += np.sum(jac**2, axis=1)
        result.noise_gain = np.sqrt(variance)
        if force_atol:
            norm = np.linalg.norm(result.coefficients)
            noise = np.linalg.norm(result.noise_gain) * force_atol
            result.coefficient_noise_ratio = noise / norm if norm else np.inf
            if result.coefficient_noise_ratio > 0.1:
                warnings.warn(
                    f"Coefficients are poorly determined at the supplied force tolerance "
                    f"(noise-to-coefficient ratio {result.coefficient_noise_ratio:.1%}). "
                    "A residual consistent with noise does not establish accuracy.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        return result


def sample_response(measurements, forces, h, select, weight_by_step, force_atol):
    """Shared force evaluation and extrapolation for training and validation."""
    tables, stencils = [], []
    evaluations = 0
    for m in measurements:
        cache = []
        registry = GeometryRegistry()
        data = np.zeros((len(h), len(m.directions), prod(m.response_shape)))
        weights = []
        for i, step in enumerate(h):
            for j, u, w in m.stencil(step):
                k = registry.index(u)
                if k == len(cache):
                    value = finite_real(forces(m.cell.cell, u.copy()), "forces")
                    if value.shape != m.response_shape:
                        raise ValueError(f"expected a cell-major response of shape {m.response_shape}")
                    cache.append(value.ravel().copy())
                data[i, j] += w * cache[k]
                weights.append((i, j, k, w))
        evaluations += len(cache)
        tables.append(data.reshape(len(h), -1))
        stencils.append((weights, len(cache), data.shape))
    responses = np.hstack(tables)
    tail = quadratic_tail(
        h,
        responses,
        select=select,
        derivative_order=measurements[0].directions.shape[1] if weight_by_step else 0,
    )
    # Combine signed intercept weights before propagating the raw
    # componentwise error bound. One file may occur at several steps.
    allowance = np.zeros_like(tail.intercept)
    influence = []
    offset = 0
    for weights, nfiles, (_, patterns, d) in stencils:
        by_file = [{} for _ in range(nfiles)]
        for i, j, k, w in weights:
            start = offset + j * d
            by_file[k][start] = by_file[k].get(start, 0.0) + tail.weights[i, start : start + d] * w
        for entries in by_file:
            terms = []
            for start, weight in entries.items():
                rows = slice(start, start + d)
                allowance[rows] += abs(weight) * force_atol
                terms.append((rows, weight))
            influence.append(terms)
        offset += d * patterns
    return tail, allowance, influence, evaluations, responses


def _independent_rows(cell, derivative):
    """Components left in one symmetric response after the acoustic sum rule."""
    return comb(prod(cell.shape) + derivative - 4, derivative)


def _random_basis(rng, shape):
    def draw(count):
        u = rng.normal(size=(count, *shape))
        u -= u.mean(axis=(1, 2), keepdims=True)
        u /= np.linalg.norm(u, axis=-1).max(axis=(1, 2))[:, None, None, None]
        return u

    return draw


def _fractions():
    """0, 1/2, 1/3, 2/3, 1/4, 3/4, ... (PRB Sec. III E)."""
    yield 0.0
    n = 2
    while True:
        yield from (k / n for k in range(1, n) if gcd(k, n) == 1)
        n += 1


def _simple_basis(shape):
    """Fu's simple bundled basis, cos(2 pi j_n n) with n counted from one.

    The components run fastest, then atoms, then cells. The drift is
    removed and the largest atomic displacement is one, as for random
    patterns. Neither changes what a pattern measures.
    """
    amplitudes = (np.cos(2 * np.pi * j * n) for n, j in enumerate(_fractions(), 1))

    def draw(count):
        u = np.fromiter(islice(amplitudes, count * prod(shape)), float).reshape(count, *shape)
        u -= u.mean(axis=(1, 2), keepdims=True)
        u /= np.linalg.norm(u, axis=-1).max(axis=(1, 2))[:, None, None, None]
        return u

    return draw


def repeat_pattern(patterns, count):
    return np.repeat(np.asarray(patterns)[:, None], count, axis=1)


def _bundled(cell, group, draw, extra, derivative):
    width = sum(o.count for o in group)
    count = ceil(width / _independent_rows(cell, derivative))
    legs = cell.model.order - derivative
    patterns, blocks = [], []
    limit = width + (extra if extra is not None else ceil(width / 4))
    while count <= limit:
        u = draw(count - len(patterns))
        patterns.extend(u)
        blocks.append(cell.observable(repeat_pattern(u, legs), derivative, group))
        matrix = np.vstack(blocks)
        sv = np.linalg.svd(matrix, compute_uv=False)
        if sv[-1] > sv[0] * 1e-10:
            if extra is None:
                extra = ceil(count / 4)
            if extra:
                count += extra
                extra = 0
                continue
            return repeat_pattern(patterns, legs), matrix
        count += 1
    raise ValueError("incomplete bundled design")


def _new_rows(span, rows):
    """Orthonormal directions that rows add to an orthonormal row span."""
    rest = rows - (rows @ span.T) @ span
    rest -= (rest @ span.T) @ span
    _, sv, axes = np.linalg.svd(rest, full_matrices=False)
    # Each input block is scaled to unit norm, so an absolute cutoff works.
    return axes[sv > 1e-9]


def _full_rank(blocks, columns):
    if sum(len(b) for b in blocks) < len(columns):
        return False
    sv = np.linalg.svd(np.vstack(blocks)[:, columns], compute_uv=False)
    return sv[-1] > sv[0] * 1e-10


def _overbundled(model, hierarchy, basis, derivative):
    """Fewest HS-BID patterns per cell that keep full joint rank.

    Larger cells also resolve the orbits of smaller ones, so some patterns
    are redundant. No cell gets more patterns than it needs for its own
    orbits. The rank reached by generic repeated patterns depends only on
    how many each cell holds. Patterns are dropped from the smallest cells
    first. Except for harmonic forces, a search over all counts then looks for
    a lower cost, quadratic in the number of atoms as in PRB Fig. 5(b).
    """
    legs = model.order - derivative
    runs = legs + legs % 2
    width = model.count
    slices = model.slices
    options = []
    for s, group in hierarchy:
        cell = OrderCell(model, s)
        inside = np.zeros(width, bool)
        for orbit in model.orbits:
            if any(all(q in cell.local for q in key) for key in orbit.arms):
                inside[slices[orbit.indices]] = True
        own = np.concatenate([np.arange(width)[slices[orbit.indices]] for orbit in group])
        draw = basis(cell.shape)
        patterns, blocks, span = [], [], np.empty((0, width))
        while len(span) < inside.sum():
            if patterns and _full_rank(blocks, own):
                break
            u = draw(1)
            rows = cell.observable(repeat_pattern(u, legs), derivative)
            rows = np.linalg.qr(rows, mode="r") / np.linalg.norm(rows)
            new = _new_rows(span, rows)
            if not len(new) and len(patterns) > 2 * inside.sum():
                raise ValueError("incomplete bundled design")
            span = np.vstack([span, new])
            patterns.append(u[0])
            blocks.append(rows)
        cost = runs * prod(cell.shape[:2]) ** 2
        options.append((cell, inside, patterns, blocks, cost))
    options.sort(key=lambda item: -prod(item[0].shape))
    # Harmonic forces do not couple different orbits, so each has its own rank.
    separate = model.order == 2 and derivative == 1
    orbits = [o for o in model.orbits if o.count]
    parts = [np.arange(width)[slices[o.indices]] for o in orbits] if separate else [np.arange(width)]

    def enough(counts):
        for part in parts:
            chosen = [b for (_, inside, _, blocks, _), n in zip(options, counts) if inside[part].any() for b in blocks[:n]]
            if not _full_rank(chosen, part):
                return False
        return True

    best = [len(patterns) for _, _, patterns, _, _ in options]
    for i in reversed(range(len(options))):
        low, high = 0, best[i]
        while low < high:
            middle = (low + high) // 2
            if enough([*best[:i], middle, *best[i + 1 :]]):
                high = middle
            else:
                low = middle + 1
        best[i] = low
    best_cost = sum(n * price for n, (*_, price) in zip(best, options))
    if separate:
        return [(cell, patterns[:n]) for (cell, _, patterns, _, _), n in zip(options, best) if n]

    def visit(i, span, cost, counts):
        nonlocal best_cost, best
        if len(span) == width:
            if cost < best_cost:
                best_cost, best = cost, counts
            return
        rest = options[i:]
        if not rest:
            return
        reachable = np.any([inside for _, inside, *_ in rest], axis=0)
        fixed = span[:, ~reachable]
        if fixed.shape[1] and np.linalg.matrix_rank(fixed, tol=1e-9) < fixed.shape[1]:
            return
        rate = min(c / _independent_rows(cell, derivative) for cell, _, _, _, c in rest)
        if cost + (width - len(span)) * rate >= best_cost:
            return
        _, _, _, blocks, price = rest[0]
        for n in range(len(blocks) + 1):
            if n:
                new = _new_rows(span, blocks[n - 1])
                span = np.vstack([span, new])
                cost += price
                if cost >= best_cost:
                    return
            visit(i + 1, span, cost, (*counts, n))

    visit(0, np.empty((0, width)), 0, ())
    return [(cell, patterns[:n]) for (cell, _, patterns, _, _), n in zip(options, best) if n]


def _lone(cell, group, derivative):
    """Select independent mixed single-partner probes, retaining sign aliases."""
    width = sum(o.count for o in group)
    waves = {}

    def candidates():
        for orbit in group:
            key = next(a for a in orbit.arms if all(i in cell.local for i in a))
            choices = []
            for q, m in groups(key[derivative:]):
                if q not in waves:
                    v = standing_waves(cell, q, None)
                    opposite = cell.model.negative[q]
                    waves[q] = snap_waves(waves[opposite], v) if opposite in waves else v
                choices.append(combinations_with_replacement(waves[q], m))
            cases = product(*choices)
            while batch := list(islice(cases, 16)):
                probes = np.array([[v for subset in case for v in subset] for case in batch])
                matrices = cell.observable(probes, derivative, group).reshape(len(batch), -1, width)
                yield from zip(probes, matrices)

    return select_lone(candidates, width)


def design_order(
    model,
    method="SS-BID",
    *,
    derivative=1,
    basis=None,
    seed=123,
    extra_patterns=None,
    trials=None,
    overbundle=None,
    condition_warn=1e4,
):
    r"""Choose supercells and displacement patterns that determine all derivatives.

    SS-BID measures everything in the full mesh supercell with few patterns.
    HS-BID uses the smallest supercell of each group of orbits and is usually
    much cheaper with DFT. With overbundle=True, larger supercells of HS-BID
    also measure what fits in smaller ones, which saves calculations. LID and
    HS-LID probe as few derivatives as possible at a time. Consecutive
    random seeds are compared and the best conditioned plan is kept.

    derivative is the order supplied by the first-principles code: 0 for
    energies, 1 for forces, 2 for force constants, always below N.
    basis="SBB" selects Fu's simple bundled
    basis. For harmonic force constants from forces, basis="CNO" gives every
    irrep the same weight, following Bandi and Marianetti, PRB 107, 174302
    (2023). The default there compares it with random patterns. SS-BID and HS-BID at N >= 4 default to 25% extra patterns per
    cell, and random bases to three trials. At N = 2 random bases use up to 50.
    Specify trials=1, extra_patterns=0 for the first full-rank plan.

    Parameters
    ----------
    model
        `OrderMesh` with the derivatives to determine.
    method
        'SS-BID', 'HS-BID', 'LID' or 'HS-LID'.
    derivative
        Order supplied by the first-principles code.
    basis
        'random', 'SBB', 'CNO', or None for the default of the order.
    seed
        First random seed.
    extra_patterns
        Patterns per cell beyond full rank.
    trials
        Number of seeds to compare.
    overbundle
        Drop the redundant patterns of HS-BID. The default is True at N = 2
        and False at higher orders.
    condition_warn
        Condition number that triggers a warning, or None.

    Returns
    -------
    OrderPlan
        Displacement patterns and design matrix.

    Notes
    -----
    Differentiating the force N - 1 times along the patterns gives equations
    that are linear in the irreducible derivatives d,

    .. math:: y = C\,d .

    The design matrix C follows from symmetry alone. Its condition number
    `plan.condition` bounds the amplification of relative errors.

    Examples
    --------
    >>> import numpy as np
    >>> from irrephon import Crystal, OrderMesh, design_order
    >>> nacl = Crystal(2.83 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
    ...                ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]], [22.99, 35.45])
    >>> model = OrderMesh(nacl, 2 * np.eye(3, dtype=int), 3)
    >>> plan = design_order(model, "HS-BID")
    >>> plan.rank == model.count
    True
    >>> [m.cell.shape[0] for m in plan.measurements]  # primitive cells per supercell
    [2, 4]
    """
    if method not in ("SS-BID", "HS-BID", "LID", "HS-LID"):
        raise ValueError("unknown measurement method")
    if not isinstance(derivative, (int, np.integer)) or not 0 <= derivative < model.order:
        raise ValueError("expected a supplied derivative order from 0 to N-1")
    if basis not in (None, "random", "SBB", "CNO"):
        raise ValueError("unknown bundled basis")
    if overbundle and method != "HS-BID":
        raise ValueError("overbundling applies only to HS-BID")
    if overbundle is None:
        overbundle = method == "HS-BID" and model.order == 2
    derivative = int(derivative)
    lone = method in ("LID", "HS-LID")
    harmonic = model.order == 2 and derivative == 1 and not lone
    only_irreps = basis == "CNO"
    if only_irreps and not harmonic:
        raise ValueError("the condition number optimized basis needs forces and a bundled design of order 2")
    irreps = harmonic and basis in (None, "CNO")
    if basis != "SBB":
        basis = "random"
    if extra_patterns is not None and (
        not isinstance(extra_patterns, (int, np.integer)) or extra_patterns < 0
    ):
        raise ValueError("expected a nonnegative number of extra patterns")
    if trials is None:
        # Small harmonic designs cost little, and many seeds improve the condition number.
        many = min(50, max(1, 5000 // max(model.count, 1)))
        trials = 1 if lone or basis != "random" else {2: many, 3: 1}.get(model.order, 3)
    if not isinstance(trials, (int, np.integer)) or trials < 1:
        raise ValueError("expected a positive trial count")
    if lone and (extra_patterns or trials != 1 or basis != "random"):
        raise ValueError("bases, extra patterns and multiple trials apply only to bundled designs")
    if basis == "SBB" and trials != 1:
        raise ValueError("the simple bundled basis has no random trials")
    if extra_patterns is None and (model.order < 4 or overbundle):
        extra_patterns = 0
    active = [o for o in model.orbits if o.count]
    hierarchy = [(model.mesh, active)] if method == "SS-BID" else model.hierarchical_groups()
    best = None
    for trial in range(trials):
        rng = np.random.default_rng(seed + trial)

        def draws(shape):
            return _simple_basis(shape) if basis == "SBB" else _random_basis(rng, shape)

        measurements = []
        if overbundle and active:
            measurements = _overbundled_measurements(model, hierarchy, draws, derivative, extra_patterns)
        for s, group in [] if overbundle else hierarchy:
            if not group:
                continue
            cell = OrderCell(model, s)
            if lone:
                u, local = _lone(cell, group, derivative)
            else:
                u, local = _bundled(cell, group, draws(cell.shape), extra_patterns, derivative)
            matrix = local if len(group) == len(active) else cell.observable(u, derivative)
            measurements.append(Measurement(cell, u, matrix, local.shape[1], derivative))
        plan = OrderPlan(model, method, measurements)
        plan.derivative = derivative
        plan.seed = None if lone or basis == "SBB" else seed + trial
        if best is None or plan.condition < best.condition:
            best = plan
    if irreps and active:
        equal = _equal_weights(best, range(seed, seed + trials))
        if equal is None and only_irreps:
            raise ValueError("no condition number optimized design of full rank, try basis='random'")
        if equal is not None and (only_irreps or equal.condition < best.condition):
            best = equal
    if condition_warn is not None and best.condition > condition_warn:
        warnings.warn(
            f"{method} design condition number {best.condition:.3g} exceeds {condition_warn:g}",
            RuntimeWarning,
            stacklevel=2,
        )
    return best


def _equal_weights(plan, seeds):
    """Best plan with equal irrep weights in the same cells, or None below full rank."""
    model = plan.model
    cells = [m.cell for m in plan.measurements for _ in m.directions]
    best = None
    for patterns in irrep_patterns(model, cells, seeds):
        try:
            equal = OrderPlan.from_patterns(model, [(c.cell, u) for c, u in zip(cells, patterns)], plan.method)
        except ValueError:  # below full rank
            continue
        equal.derivative, equal.seed = plan.derivative, None
        if best is None or equal.condition < best.condition:
            best = equal
    return best


def _overbundled_measurements(model, hierarchy, draws, derivative, extra):
    hierarchy = [(s, group) for s, group in hierarchy if group]
    legs = model.order - derivative
    span = np.empty((0, model.count))
    result = []
    for cell, patterns in _overbundled(model, hierarchy, draws, derivative):
        # Extras continue the simple basis, or are new draws of this trial.
        more = draws(cell.shape)(len(patterns) + extra)[len(patterns) :]
        directions = repeat_pattern([*patterns, *more], legs)
        matrix = cell.observable(directions, derivative)
        new = _new_rows(span, matrix / np.linalg.norm(matrix))
        span = np.vstack([span, new])
        result.append(Measurement(cell, directions, matrix, len(new), derivative))
    return result
