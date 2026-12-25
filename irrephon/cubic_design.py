"""PD1 cubic measurements: the even central force difference along real probes."""
import warnings
from dataclasses import dataclass
from itertools import pairwise
from math import ceil

import numpy as np

from .supercell import cells_in_supercell, minimum_supercell_waves


class ForceCell:
    """Cell-major phases and the subset of mesh points on a probe cell."""

    def __init__(self, model, cell):
        self.model = model
        self.cell = np.asarray(cell)
        if (self.cell.shape != (3, 3) or not np.array_equal(self.cell, np.rint(self.cell))
                or abs(np.linalg.det(self.cell)) < .5):
            raise ValueError("invalid cubic measurement cell")
        transform = np.linalg.solve(self.cell, model.mesh)
        if not np.allclose(transform, np.rint(transform), rtol=0, atol=1e-9):
            raise ValueError("measurement cell includes points outside the target mesh")
        cells = cells_in_supercell(self.cell)
        self.shape = (len(cells), model.crystal.n_atoms, 3)
        inside = np.all(model.keys @ self.cell % len(model.keys) == 0, axis=1)
        self.indices = np.flatnonzero(inside)
        self.local = {k: i for i, k in enumerate(self.indices)}
        self.phase = np.exp(-2j*np.pi * model.points[inside] @ cells.T)


class CubicCell(ForceCell):
    """Cubic force response of displacement patterns in one probe supercell."""

    def design(self, patterns, orbits=None, *, second=None):
        """Map cubic coefficients to (F(+hu)+F(-hu)-2F(0))/h² at h→0.

        The rows are pattern, cell, atom, Cartesian. Selecting only new orbits
        assumes the smaller-cell contributions have already been subtracted.
        """
        u = np.asarray(patterns)
        if (u.shape[1:] != self.shape or not np.isrealobj(u) or not np.isfinite(u).all()):
            raise ValueError(f"expected finite real patterns with trailing shape {self.shape}")
        n, d = self.shape[0], self.model.dim
        amp = self.phase @ u.reshape(len(u), n, d) / n
        if second is None:
            other = amp
        else:
            v = np.asarray(second)
            if v.shape != u.shape or not np.isrealobj(v) or not np.isfinite(v).all():
                raise ValueError("mixed measurements require matching real displacements")
            other = self.phase @ v.reshape(len(v), n, d) / n
        groups = self.model.orbits if orbits is None else orbits
        width = sum(o.count for o in groups)
        result = np.zeros((u.size, width))
        start = 0
        for orbit in groups:
            if not orbit.count:
                continue
            active = [(key, action) for key, action in orbit.arms.items()
                      if all(i in self.local for i in key)]
            if active:
                block = self._contract(orbit, active, amp, other)
                result[:, start:start+orbit.count] = block
            start += orbit.count
        return result

    def _contract(self, orbit, active, amp, other):
        # Pull both displacements back to the representative, contract all
        # probes in one multiply per output leg, then transport the force.
        d = self.model.dim
        out = np.zeros((len(amp), len(self.indices), d, orbit.count), complex)
        for leg in range(3):
            batch = [(key, a) for key, a in active if a.order[2] == leg]
            if not batch:
                continue
            basis = np.moveaxis(orbit.basis, leg, 2).reshape(d*d, -1)
            inputs = []
            for (i, j, _), action in batch:
                x, y = amp[:, self.local[i]], other[:, self.local[j]]
                if action.conjugate:
                    x, y = x.conj(), y.conj()
                left = x @ action.matrices[0]
                right = y @ action.matrices[1]
                if action.order[0] > action.order[1]:
                    left, right = right, left
                inputs.append(left[:, :, None] * right[:, None, :])
            values = (np.stack(inputs).reshape(-1, d*d) @ basis).reshape(len(batch), len(amp), d, -1)
            for ((_, _, k), action), value in zip(batch, values):
                force = action.matrices[2] @ value
                out[:, self.local[k]] -= force.conj() if action.conjugate else force
        real_space = self.phase.T @ out.reshape(len(amp), len(self.indices), -1)
        if np.max(abs(real_space.imag)) > 1e-8 * max(1., np.max(abs(real_space))):
            raise ValueError("cubic force is not real")
        return real_space.real.reshape(-1, orbit.count)


@dataclass(frozen=True)
class StepFit:
    """Extrapolation of second force differences to zero amplitude, as a + b h².

    Attributes
    ----------
    steps
        Amplitudes h.
    responses
        Measured response at each step, in eV/Å³.
    intercept
        Zero-step response a, in eV/Å³.
    slope
        Coefficient b.
    residual
        Unweighted L2 norm of the fit error over all steps.
    weights
        Weight of each step in the intercept.
    """

    steps: np.ndarray
    responses: np.ndarray
    intercept: np.ndarray
    slope: np.ndarray
    residual: float
    weights: np.ndarray


def check_residual(label, measured, prediction, patterns, warn=.01, reject=.10):
    """Apply relative L2 limits globally and per pattern, across any step axis."""
    for limit in (warn, reject):
        if limit is not None and (not np.isfinite(limit) or limit < 0):
            raise ValueError("residual limits must be nonnegative finite numbers or None")
    if not patterns:
        return
    y = np.atleast_2d(measured)
    error = y - prediction
    def norms(a):
        return np.r_[np.linalg.norm(a), np.linalg.norm(
            a.reshape(len(y), patterns, -1), axis=(0, 2))]
    signal, difference = norms(y), norms(error)
    ratios = difference / np.maximum(signal, 1e-12)
    labels = ["global"] + [f"p{i:03d}" for i in range(patterns)]
    for threshold, fatal in ((reject, True), (warn, False)):
        if threshold is None:
            continue
        bad = [f"{key} {r:.2%}" for key, r in zip(labels, ratios) if r > threshold]
        if bad:
            message = f"{label} relative residual exceeds {threshold:.1%}: " + ", ".join(bad)
            if fatal:
                raise ValueError(message)
            warnings.warn(message, stacklevel=2)


def step_grid(steps):
    """Validate a list of at least two distinct positive amplitudes and return it as an array."""
    h = np.asarray(steps, dtype=float)
    if (h.ndim != 1 or len(h) < 2 or not np.isfinite(h).all() or np.any(h <= 0)
            or np.unique(h).size != h.size):
        raise ValueError("provide at least two distinct finite positive steps")
    return h


@dataclass
class CubicDesign:
    """Displacement patterns in one supercell and their cubic design matrix.

    Attributes
    ----------
    cell
        Probe supercell.
    patterns
        Patterns with shape (patterns, cells, atoms, 3), before scaling by the step.
    matrix
        Map from cubic coefficients to stacked force responses.
    singular_values
        Singular values of `matrix`.
    second
        Second directions of mixed probes, or None when each pattern is repeated.
    output
        Mesh index of the only force component kept, or None for all.
    """

    cell: CubicCell
    patterns: np.ndarray
    matrix: np.ndarray
    singular_values: np.ndarray
    second: np.ndarray | None = None
    output: int | None = None

    def select_output(self, data):
        """Keep only the desired ±q force when a standing wave excites other stars."""
        if self.output is None:
            return data
        indices = {self.output, self.cell.model.negative[self.output]}
        phase = self.cell.phase[[self.cell.local[i] for i in sorted(indices)]]
        projector = (phase.T @ phase.conj()).real / self.cell.shape[0]
        shape = data.shape
        grouped = data.reshape(len(self.patterns), self.cell.shape[0], -1)
        return (projector @ grouped).reshape(shape)

    def measure(self, forces, step, equilibrium=None):
        """Central differences of forces in eV/Å. Returns stacked eV/Å³.

        Supply F(0) explicitly or measure it once for the repeated-direction
        stencil. Mixed probes use the four corners of the displacement pair.
        """
        if not np.isfinite(step) or step <= 0:
            raise ValueError("step must be finite and positive")

        def checked(value):
            data = np.asarray(value)
            if data.shape != self.cell.shape or not np.isrealobj(data) or not np.isfinite(data).all():
                raise ValueError(f"expected finite real forces of shape {self.cell.shape}")
            return data.astype(float)

        if not len(self.patterns):
            return np.empty(0)
        if self.second is None:
            base = checked(forces(np.zeros(self.cell.shape)) if equilibrium is None else equilibrium)
        rows = []
        for i, u in enumerate(self.patterns):
            if self.second is None:
                row = checked(forces(step*u)) + checked(forces(-step*u)) - 2*base
            else:
                v = self.second[i]
                row = sum(a*b*checked(forces(step*(a*u+b*v))) for a in (-1, 1) for b in (-1, 1))/4
            rows.append(row.ravel()/step**2)
        return self.select_output(np.concatenate(rows))

    def extrapolate(self, forces, steps, equilibrium=None, *, weight_h4=False):
        """Fit each response to a + b h². Reuse F(0) across all amplitudes."""
        h = step_grid(steps)
        design = np.column_stack((np.ones(len(h)), (h/h.max())**2))
        scale = design[:, 1] if weight_h4 else np.ones_like(h)
        weighted = design * scale[:, None]
        if np.linalg.matrix_rank(weighted) < 2:
            raise ValueError("step grid is numerically singular")
        if equilibrium is None and self.second is None and len(self.patterns):
            equilibrium = np.array(forces(np.zeros(self.cell.shape)), copy=True)
        rows = np.stack([self.measure(forces, step, equilibrium) for step in h])
        inverse = np.linalg.pinv(weighted) * scale
        fit = inverse @ rows
        residual = float(np.linalg.norm(rows - design @ fit))
        return StepFit(h, rows, fit[0], fit[1]/h.max()**2, residual, inverse[0])

    @property
    def noise_amplification(self):
        """RMS coefficient uncertainty per unit iid response noise, before hierarchy."""
        if not len(self.singular_values):
            return 0.
        return float(np.sqrt(np.mean(self.singular_values**-2)))

    def fit(self, response):
        """Least-squares coefficients in eV/Å³ and the L2 residual of a flat response. Requires full rank."""
        y = np.asarray(response)
        if y.shape != (self.matrix.shape[0],) or not np.isrealobj(y) or not np.isfinite(y).all():
            raise ValueError("expected one finite real response per measurement row")
        if not self.matrix.shape[1]:
            return np.empty(0), float(np.linalg.norm(y))
        x, _, rank, _ = np.linalg.lstsq(self.matrix, y, rcond=1e-10)
        if rank != self.matrix.shape[1]:
            raise ValueError("rank deficient cubic measurements")
        return x, float(np.linalg.norm(self.matrix @ x - y))

    @property
    def condition(self):
        """Ratio of the largest to the smallest singular value."""
        if not len(self.singular_values):
            return 1.0
        return self.singular_values[0] / self.singular_values[-1]


def bundled_design(model, cell=None, orbits=None, seed=123, *, extra_patterns=0):
    """Append extra_patterns to the first full-rank prefix of generic displacements."""
    if not isinstance(extra_patterns, (int, np.integer)) or extra_patterns < 0:
        raise ValueError("extra_patterns must be a nonnegative integer")
    target = CubicCell(model, model.mesh if cell is None else cell)
    groups = model.orbits if orbits is None else orbits
    width = sum(o.count for o in groups)
    if not width:
        return CubicDesign(target, np.empty((0, *target.shape)), np.empty((0, 0)), np.empty(0))
    for o in groups:
        if o.count and not any(all(i in target.local for i in key) for key in o.arms):
            raise ValueError("requested orbit absent from measurement cell")
    rng = np.random.default_rng(seed)
    rows = int(np.prod(target.shape))
    count = ceil(width / (rows - 3))
    probes = []
    blocks = []
    limit = width + extra_patterns
    while count <= limit:
        u = rng.standard_normal((count-len(probes), *target.shape))
        u -= u.mean(axis=(1, 2), keepdims=True)
        u /= np.linalg.norm(u, axis=-1).max(axis=(1, 2))[:, None, None, None]
        probes.extend(u)
        blocks.append(target.design(u, groups))
        matrix = np.vstack(blocks)
        sv = np.linalg.svd(matrix, compute_uv=False)
        if sv[-1] > 1e-10 * sv[0]:
            if extra_patterns:
                count += extra_patterns
                extra_patterns = 0
                continue
            return CubicDesign(target, np.array(probes), matrix, sv)
        count += 1
    raise ValueError("no full-rank cubic design")


def conditioned_design(model, cell, group, trials=6, *, extra_patterns=0):
    """Compare candidate designs by count first, then by condition number."""
    if trials < 1:
        raise ValueError("at least one trial is required")
    choices = (bundled_design(model, cell, group, seed=123+i, extra_patterns=extra_patterns)
               for i in range(trials))
    return min(choices, key=lambda a: (len(a.patterns), a.condition))


def hierarchical_designs(model, *, extra_patterns=0):
    """Add a fixed number per cell, or pass a function of (cell, orbit_group)."""
    plans = []
    for cell, group in model.hierarchical_groups():
        extra = extra_patterns(cell, group) if callable(extra_patterns) else extra_patterns
        plans.append((conditioned_design(model, cell, group, extra_patterns=extra), group))
    return plans


def joint_matrix(model, designs):
    """Stack all measurable orbit columns in model order, including smaller cells."""
    blocks = []
    for design, _ in designs:
        if design.cell.model is not model:
            raise ValueError("joint designs must share the coefficient basis of the supplied model")
        if len(design.patterns):
            full = design.cell.design(design.patterns, second=design.second)
            blocks.append(design.select_output(full))
    return np.vstack(blocks) if blocks else np.empty((0, model.count))


def fit_joint(model, designs, responses):
    """Unweighted least squares over every training cell. Return x and cell residual norms."""
    designs = list(designs)
    rows = []
    for i, ((design, _), response) in enumerate(zip(designs, responses, strict=True)):
        y = np.asarray(response)
        if y.shape != (design.patterns.size,) or not np.isrealobj(y) or not np.isfinite(y).all():
            raise ValueError(f"invalid joint response for cell {i}")
        rows.append(y)
    matrix = joint_matrix(model, designs)
    target = np.concatenate(rows) if rows else np.empty(0)
    x, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=1e-10)
    if rank != model.count:
        raise ValueError(f"joint cubic fit rank {rank} of {model.count}")
    error = matrix @ x - target
    offsets = np.cumsum([0] + [len(row) for row in rows])
    return x, [float(np.linalg.norm(error[a:b])) for a, b in pairwise(offsets)]


def fit_hierarchy(model, designs, responses, *, residual_warn=.01, residual_raise=.10):
    """Subtract previously measured stars before fitting a new minimum cell."""
    x = np.zeros(model.count)
    residuals = []
    slices = model.slices
    done = set()
    for (design, group), measured in zip(designs, responses, strict=True):
        y = np.asarray(measured)
        if y.shape != (design.matrix.shape[0],):
            raise ValueError("incomplete hierarchical response")
        cell = design.cell
        previous = [o for o in model.orbits if o.indices in done and
                    any(all(i in cell.local for i in key) for key in o.arms)]
        if previous:
            known = np.concatenate([x[slices[o.indices]] for o in previous])
            prior = cell.design(design.patterns, previous, second=design.second)
            y = y - design.select_output(prior @ known)
        fit, residual = design.fit(y)
        check_residual(f"symmetry fit for cell {len(residuals)}", y, design.matrix @ fit,
                       len(design.patterns), residual_warn, residual_raise)
        residuals.append(residual)
        offset = 0
        for orbit in group:
            if orbit.indices in done:
                raise ValueError("repeated hierarchical orbit")
            x[slices[orbit.indices]] = fit[offset:offset + orbit.count]
            done.add(orbit.indices)
            offset += orbit.count
    if any(o.count and o.indices not in done for o in model.orbits):
        raise ValueError("incomplete cubic hierarchy")
    return x, residuals


def _standing_waves(cell, index, vectors):
    """Independent cosine/sine patterns from single little-group partners."""
    from .spectra import phonon_spectrum

    model = cell.model
    if vectors is None:
        blocks = phonon_spectrum(model.crystal, [], [model.points[index]], symprec=model.symprec)[0].derivatives
        columns = [v for block in blocks for v in block.basis.T]
    else:
        columns = vectors(model, index).T
    phase = cell.phase[cell.local[index]].conj()
    span = []
    patterns = []
    for vector in columns:
        wave = phase[:, None] * vector
        for part in (wave.real, wave.imag):
            v = part.ravel().copy()
            for axis in span:
                v -= axis * (axis @ v)
            if np.linalg.norm(v) > 1e-8:
                span.append(v / np.linalg.norm(v))
                pattern = part.reshape(cell.shape)
                patterns.append(pattern / np.linalg.norm(pattern, axis=-1).max())
    return np.asarray(patterns)


def _select_lone(candidates, width, *, staged=True):
    """Prefer well separated rows. Revisit weaker directions at lower cutoffs.

    A probe can supply multiple singular directions of different strength.
    Count each probe only once, even if more of its rows become useful later.
    """
    span = np.empty((0, width))
    chosen = {}
    thresholds = [0.3, 0.1, 0.03, 0.01, 0.001, 1e-5, 1e-7, 1e-9] if staged else [1e-9]
    for threshold in thresholds:
        for i, (probe, block) in enumerate(candidates()):
            residual = block - (block @ span.T) @ span
            residual -= (residual @ span.T) @ span
            if np.linalg.norm(residual) <= threshold:
                continue
            _, sv, axes = np.linalg.svd(residual, full_matrices=False)
            extra = axes[sv > threshold]
            if not len(extra):
                continue
            extra -= (extra @ span.T) @ span
            span = np.vstack([span, np.linalg.qr(extra.T)[0].T])
            if i not in chosen:
                chosen[i] = (probe.copy(), block.copy())
            if len(span) == width:
                probes, rows = zip(*chosen.values())
                return np.array(probes), np.vstack(rows)
    raise ValueError(f"incomplete lone measurement basis {len(span)} of {width}")


def _snap_waves(reference, waves):
    """Use identical Cartesian arrays for equivalent standing waves."""
    result = waves.copy()
    for a in reference:
        for sign in (1, -1):
            same = np.max(np.abs(waves - sign * a), axis=(1, 2, 3)) <= 1e-12
            result[same] = sign * a
    return result


def lone_design(model, triplet, vectors=None):
    """Mixed PD1 probes on the last two legs, projected onto the first leg."""
    orbit = model.lookup[tuple(triplet)]
    cell = CubicCell(model, minimum_supercell_waves(model.points[list(triplet[:2])]))
    if not orbit.count:
        return bundled_design(model, cell.cell, [orbit])
    _, j, k = triplet
    left = _standing_waves(cell, j, vectors)
    right = _snap_waves(left, _standing_waves(cell, k, vectors))

    def candidates():
        for a in left:
            first = np.broadcast_to(a, right.shape)
            matrix = cell.design(first, [orbit], second=right).reshape(len(right), -1, orbit.count)
            temp = CubicDesign(cell, first, matrix, np.empty(0), right, triplet[0])
            for b, block in zip(right, temp.select_output(matrix)):
                yield np.stack((a, b)), block

    # Preserve well-conditioned published-benchmark designs in basis order.
    for staged in (False, True):
        probes, full = _select_lone(candidates, orbit.count, staged=staged)
        singular = np.linalg.svd(full, compute_uv=False)
        if singular[-1] >= singular[0] * 1e-3 or staged:
            break
    if singular[-1] <= singular[0] * 1e-10:
        raise ValueError("ill-conditioned lone design")
    return CubicDesign(cell, probes[:, 0], full, singular, probes[:, 1], triplet[0])
