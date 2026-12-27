"""Mixed central derivatives (PRB 100, 014303, equation 40) and quadratic tail selection."""

from dataclasses import dataclass
from itertools import combinations, product
from math import comb

import numpy as np


def finite_real(a, name):
    a = np.asarray(a)
    if not np.isrealobj(a) or not np.issubdtype(a.dtype, np.number) or not np.isfinite(a).all():
        raise ValueError(f"expected finite real {name}")
    return a.astype(float, copy=False)


class GeometryRegistry:
    """Index offsets to relative roundoff, checking all coordinates on a match.

    A scalar projection with unit 1-norm narrows the search. Neighbours
    across a bin boundary remain candidates. The first offset is retained.
    """

    def __init__(self):
        self.offsets = []
        self.bins = {}
        self.axis = None

    def index(self, offset):
        flat = offset.ravel()
        if self.axis is None:
            self.axis = np.cos(np.arange(len(flat)) * 2.399963229728653)
            self.axis /= np.abs(self.axis).sum()
        scale = np.max(abs(flat))
        # Compare at the magnitude of this displacement, so tiny steps
        # remain distinct even if the same plan also includes large steps.
        exponent = int(np.frexp(scale)[1])
        projection = self.axis @ flat
        for power in (exponent, exponent - 1, exponent + 1):
            bucket = int(np.floor(np.ldexp(projection, -power) * 1e11))
            for b in (bucket - 1, bucket, bucket + 1):
                for i in self.bins.get((power, b), ()):
                    if np.max(abs(self.offsets[i] - offset)) <= 1e-12 * scale:
                        return i
        i = len(self.offsets)
        self.offsets.append(offset.copy())
        self.bins.setdefault(
            (exponent, int(np.floor(np.ldexp(projection, -exponent) * 1e11))), []
        ).append(i)
        return i


def central_stencil(directions):
    """Yield unique offsets and coefficients before division by h**r.

    Sum exactly repeated directions by the binomial theorem. Distinct
    directions can still give coincident corners (including the origin).
    """
    u = finite_real(directions, "directions")
    if u.ndim < 2 or not len(u):
        raise ValueError("supply at least one displacement direction")
    vectors, counts = np.unique(u.reshape(len(u), -1), axis=0, return_counts=True)
    weights = {}
    registry = GeometryRegistry()
    tol = 1e-12 * np.abs(u).max()
    for powers in product(*(range(m + 1) for m in counts)):
        coeff = (-1) ** sum(powers)
        for m, k in zip(counts, powers):
            coeff *= comb(m, k)
        vector = (counts - 2 * np.array(powers)) @ vectors
        if np.max(abs(vector)) <= tol:
            vector.fill(0.0)
        offset = registry.index(vector)
        weights[offset] = weights.get(offset, 0) + coeff
    for offset, weight in weights.items():
        if weight:
            yield registry.offsets[offset].reshape(u.shape[1:]), weight / 2 ** len(u)


def central_difference(callback, directions, step):
    r"""Central-difference derivative along one or several directions.

    The callback receives displacements around zero. It may return an energy,
    forces or a higher response.

    Parameters
    ----------
    callback
        Function of a displacement that returns an energy, forces or a higher response.
    directions
        Displacement directions. Repeat one for a higher derivative along it.
    step
        Positive amplitude h.

    Returns
    -------
    ndarray
        Mixed derivative with an error of order h².

    Notes
    -----
    For r directions the formula is

    .. math:: \Delta_h f = \frac{1}{(2h)^r} \sum_{s_1\ldots s_r=\pm 1}
        s_1\cdots s_r\, f\Big(h\sum_i s_i u_i\Big)
        = f^{(r)} + b\,h^2 + O(h^4).

    Examples
    --------
    >>> import numpy as np
    >>> from irrephon import central_difference
    >>> x = np.array([1.0])
    >>> float(central_difference(np.exp, [x, x], 0.01)[0].round(5))  # exact: 1
    1.00003
    """
    if not np.isfinite(step) or step <= 0:
        raise ValueError("expected a finite positive step")
    result = None
    for offset, weight in central_stencil(directions):
        value = np.asarray(callback(step * offset))
        if not np.isfinite(value).all():
            raise ValueError("nonfinite stencil response")
        if result is None:
            result = np.zeros_like(value, dtype=np.result_type(value, float))
        if value.shape != result.shape:
            raise ValueError("inconsistent stencil response shapes")
        result += weight * value
    if result is None:
        raise ValueError("zero mixed stencil")
    return result / step ** len(directions)


@dataclass
class TailFit:
    """Result of `quadratic_tail`. All arrays keep the shape of one response.

    Attributes
    ----------
    intercept
        Zero-step value a.
    slope
        Coefficient b of h², NaN for a single step.
    selected
        Whether each step entered the fit of each component, with a leading step axis.
    weights
        Weight of each step in the intercept, with a leading step axis.
    rms
        Unweighted root-mean-square error over the selected steps.
    score
        Fu's subset score, NaN with fewer than three steps.
    """

    intercept: np.ndarray
    slope: np.ndarray
    selected: np.ndarray
    weights: np.ndarray
    rms: np.ndarray
    score: np.ndarray


def quadratic_tail(steps, values, *, select=True, derivative_order=0):
    """Extrapolate finite differences to zero amplitude with a + b h².

    Each real component is fitted independently.

    Fu's subset score uses the residual standard error divided by the
    subset size. If select=False all steps are used, including a single
    finite-step estimate or an exactly determined two-point intercept.
    With select=False, a positive derivative_order r weights steps by
    h**(2*r), assuming constant raw noise. RMS is always unweighted.

    Parameters
    ----------
    steps
        Distinct positive amplitudes.
    values
        Responses with the step as first axis.
    select
        Choose steps by Fu's score.
    derivative_order
        Difference order r for step weighting.

    Returns
    -------
    TailFit
        Intercepts, slopes and selected steps.

    Examples
    --------
    >>> import numpy as np
    >>> from irrephon import quadratic_tail
    >>> h = np.array([0.1, 0.2, 0.3, 0.4])
    >>> tail = quadratic_tail(h, 5 + 2 * h[:, None]**2)
    >>> float(tail.intercept[0].round(6))
    5.0
    """
    if not isinstance(derivative_order, (int, np.integer)) or derivative_order < 0:
        raise ValueError("expected a nonnegative difference order")
    if select and derivative_order:
        raise ValueError("step weighting requires select=False")
    h = finite_real(steps, "steps")
    data = finite_real(values, "responses")
    if (
        h.ndim != 1
        or not len(h)
        or np.any(h <= 0)
        or len(np.unique(h)) != len(h)
        or not data.ndim
        or data.shape[0] != len(h)
    ):
        raise ValueError("one response per distinct positive step required")
    if select and len(h) < 4:
        raise ValueError("Fu subset selection requires at least four amplitudes")
    shape = data.shape[1:]
    y = data.reshape(len(h), -1)
    x = (h / h.max()) ** 2
    score = np.full(y.shape[1], np.inf)
    intercept = np.empty_like(score)
    slope = np.empty_like(score)
    rms = np.empty_like(score)
    weights = np.zeros_like(y)
    chosen = np.zeros(y.shape, bool)
    # Larger subsets win ties at roundoff, including exact polynomials.
    floor = 32 * np.finfo(float).eps * np.max(abs(y), axis=0)
    for n in range(len(h), 3 if select else len(h) - 1, -1):
        for subset in combinations(range(len(h)), n):
            idx = np.array(subset)
            z = x[idx]
            if derivative_order and n > 2:
                root = (h[idx] / h.max()) ** derivative_order
                design = np.column_stack([root, root * z])
                inverse, _, rank, _ = np.linalg.lstsq(design, np.diag(root), rcond=None)
                if rank < 2:
                    raise ValueError("unresolved weighted step spacing")
                v, w = inverse
            else:
                center = z.mean()
                dz = z - center
                if n > 1 and dz @ dz == 0:
                    raise ValueError("unresolved squared step spacing")
                w = dz / (dz @ dz) if n > 1 else np.zeros(1)
                v = 1 / n - center * w
            ys = y[idx]
            a = v @ ys
            b = w @ ys
            err = np.linalg.norm(ys - a - z[:, None] * b, axis=0)
            metric = err / (np.sqrt(max(1, n - 2)) * n)
            better = metric + floor < score
            if not better.any():
                continue
            score[better] = metric[better]
            intercept[better] = a[better]
            slope[better] = b[better] / h.max() ** 2 if n > 1 else np.nan
            rms[better] = err[better] / np.sqrt(n)
            chosen[:, better] = False
            weights[:, better] = 0
            chosen[np.ix_(idx, better)] = True
            weights[np.ix_(idx, better)] = v[:, None]
    if len(h) < 3:
        score.fill(np.nan)
    return TailFit(
        intercept.reshape(shape),
        slope.reshape(shape),
        chosen.reshape(data.shape),
        weights.reshape(data.shape),
        rms.reshape(shape),
        score.reshape(shape),
    )
