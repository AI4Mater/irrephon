"""Three-phonon half widths and leading fixed-cell shifts, in cyclic THz."""

from dataclasses import dataclass
from math import factorial

import numpy as np

from .dynamical import _EV_OVER_AMU_TO_THZ2, eigenvalues_to_thz
from .harmonic import as_harmonic, same_crystal
from .order_interpolate import OrderInterpolator
from .symmetry import is_gamma, unit_direction

H = 4.135667696e-3  # Planck constant in eV/THz
KB = 8.617333262e-5  # eV/K


def vertex(tensor, legs, nq):
    """Energy vertex (eV). Columns of each incoming leg include oscillator lengths."""
    n = len(legs)
    if n < 3 or not isinstance(nq, (int, np.integer)) or nq <= 0:
        raise ValueError("expected at least three legs and positive mesh size")
    out = np.asarray(tensor)
    if out.ndim != n:
        raise ValueError("one mode matrix per Cartesian tensor axis required")
    for leg in legs:
        out = np.tensordot(out, leg, axes=(0, 0))
    return out * (nq ** (1 - n / 2) / factorial(n))


def _occupation(f, t, cutoff):
    if not np.isfinite(t) or t < 0:
        raise ValueError("expected nonnegative finite temperature in K")
    out = np.zeros_like(f)
    mask = f > cutoff
    if t:
        with np.errstate(over="ignore"):
            out[mask] = 1 / np.expm1(H * f[mask] / (KB * t))
    return out


def _multiplets(f):
    i = 0
    while i < len(f):
        j = i + 1
        while j < len(f) and abs(f[j] - f[i]) < 1e-7:
            j += 1
        yield slice(i, j)
        i = j


def _average(values, f):
    out = values.copy()
    for group in _multiplets(f):
        out[group] = values[group].mean(axis=0)
    return out


@dataclass
class Widths:
    """Three-phonon linewidths in THz, as half widths at half maximum.

    Attributes
    ----------
    frequencies
        Mode frequencies in THz.
    decay
        Contribution of decay into two phonons.
    collision
        Contribution of absorbing a thermal phonon.
    """

    frequencies: np.ndarray
    decay: np.ndarray
    collision: np.ndarray

    @property
    def hwhm(self):
        """Total half width at half maximum in THz."""
        return self.decay + self.collision

    @property
    def fwhm(self):
        """Total full width at half maximum in THz."""
        return 2 * self.hwhm

    @property
    def lifetime_ps(self):
        """Population lifetime 1/(4π hwhm) in ps, infinite for zero width."""
        w = self.hwhm
        result = np.divide(1.0, 4 * np.pi * w, out=np.full_like(w, np.inf), where=w > 0)
        result[w < 0] = np.nan
        return result


@dataclass
class Shifts:
    """Frequency shifts in THz at fixed cell.

    Attributes
    ----------
    frequencies
        Harmonic frequencies in THz.
    bubble
        Second-order cubic term.
    tadpole
        Cubic term from thermal internal displacement.
    loop
        First-order quartic term, or None without quartic force constants.
    """

    frequencies: np.ndarray
    bubble: np.ndarray
    tadpole: np.ndarray
    loop: np.ndarray | None

    @property
    def total(self):
        """Sum of all three terms. Requires quartic force constants."""
        if self.loop is None:
            raise ValueError("total shift requires quartic force constants")
        return self.bubble + self.tadpole + self.loop


def integration_grid(mesh, crystal):
    """Phonopy Brillouin-zone grid for the tetrahedron method."""
    from phonopy.phonon.grid import BZGrid

    return BZGrid(mesh, lattice=crystal.lattice.T)


def tetrahedron_weights(grid, mesh, samples, energies, *, function="I"):
    """Linear weights, shape (points, samples, bands), in NumPy grid order.

    "I" gives delta functions and "J" their integral, the step function.
    """
    from phonopy.phonon.tetrahedron_method import get_integration_weights

    # Grid values are stored in NumPy index order, including the
    # mapping for every reciprocal copy on the BZ boundary.
    index = np.ravel_multi_index((grid.addresses % mesh).T, mesh)
    weights = get_integration_weights(samples, energies, grid, bzgp2irgp_map=index, function=function)
    result = np.empty_like(weights)
    result[index[grid.grg2bzg]] = weights
    return result


def bubble_kernel(w, a, b, na, nb, epsilon):
    """Real part of the retarded four-pole bubble, in inverse THz."""
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("expected positive Lorentzian width in THz")

    def pole(x):
        return x / (x * x + epsilon**2)

    return (na + nb + 1) * (pole(w - a - b) - pole(w + a + b)) + (na - nb) * (
        pole(w + a - b) - pole(w - a + b)
    )


@dataclass
class Channels:
    """Temperature-independent vertices and energy weights at one external q."""

    frequencies: np.ndarray
    first: np.ndarray
    second: np.ndarray
    strength: np.ndarray
    decay: np.ndarray
    plus: np.ndarray
    minus: np.ndarray
    cutoff: float

    def evaluate(self, temperature, *, coupled=False):
        """Widths and optional Chaput collision block, in half-width units."""
        f = self.frequencies
        a, b = self.first, self.second
        na, nb = (_occupation(x, temperature, self.cutoff) for x in (a, b))

        def integrate(kernel, occ):
            value = np.einsum("qijk,qijk,qjk->i", self.strength, kernel, occ) * (18 * np.pi / H**2)
            return _average(value, f)

        decay = integrate(self.decay, 1 + na + nb)
        collision = integrate(self.plus - self.minus, na - nb)
        block = None
        if coupled:
            # The second leg p of (-q,p,q-p) couples the row q to -p.
            # 1/sinh(x/2) = 2 sqrt(n(x)(n(x)+1)).
            inv_sinh = 2 * np.sqrt(nb[:, 0, :] * (1 + nb[:, 0, :]))
            block = np.einsum(
                "qijk,qijk,qk->iqj", self.strength, self.decay + self.plus + self.minus, inv_sinh
            )
            block = _average(block, f) * (18 * np.pi / H**2)
            for i, freq in enumerate(a[:, :, 0]):
                block[:, i] = _average(block[:, i].T, freq).T
        return Widths(f.copy(), decay, collision), block


class SelfEnergy:
    r"""Phonon linewidths and frequency shifts from anharmonic forces.

    `linewidth` gives three-phonon widths, `shifts` the real part of the self
    energy. Both are summed over a full Γ-centred mesh with momentum triplets
    (-q, p, q-p).

    `pairs` is a list of force constants or a `HarmonicModel`. A model with a
    nonanalytic correction supplies polar frequencies, eigenvectors and
    velocities. The cubic tensor itself has no nonanalytic term.

    Parameters
    ----------
    cubic
        Cubic force constants as a `CubicInterpolator`.
    pairs
        Harmonic force constants, a list of `Pair` in eV/Å² or a `HarmonicModel`.
    mesh
        Three divisions of the integration mesh.
    cutoff
        Modes below this frequency in THz are ignored.
    average
        Average the cubic tensor over its three anchors.

    Notes
    -----
    The half width in THz of a phonon with frequency f is

    .. math::

        \Gamma = \frac{18\pi}{h^2} \sum_{p,ab} |\Psi_{ab}|^2
        \big\{ & (1+n_a+n_b)\,\delta(f-f_a-f_b) \\
        & + (n_a-n_b)\,[\delta(f+f_a-f_b) - \delta(f-f_a+f_b)] \big\},

    where a has wavevector p and b has q - p, n is the Bose occupation and Ψ
    the cubic interaction energy, including the factor 1/3!. The full width is
    2Γ and the lifetime 1/(4πΓ) in ps.
    """

    def __init__(self, cubic, pairs, mesh, *, cutoff=1e-4, average=True):
        self.crystal = cubic.crystal
        self.cubic = cubic
        self.harmonic = as_harmonic(self.crystal, pairs)
        self.pairs = self.harmonic.pairs
        self.average = average
        mesh = np.asarray(mesh)
        if mesh.shape != (3,) or not np.issubdtype(mesh.dtype, np.integer) or np.any(mesh <= 0):
            raise ValueError("expected three positive integer mesh divisions")
        if (
            not np.isfinite(cutoff)
            or cutoff < 0
            or not np.all(np.isfinite(self.crystal.masses) & (self.crystal.masses > 0))
        ):
            raise ValueError("invalid cutoff or masses")
        self.cutoff = cutoff
        self.mesh = mesh.copy()
        self.points = np.indices(tuple(mesh)).reshape(3, -1).T / mesh
        self.nq = len(self.points)
        self._grid = None
        self._cache = {}

    def _modes(self, q, q_direction=None):
        q = np.asarray(q, float)
        if q.shape != (3,) or not np.isfinite(q).all():
            raise ValueError("expected one finite reduced wavevector")
        q = q - np.rint(q)
        # Use the same cache entry at opposite faces and for grid differences.
        index = np.rint(q * self.mesh)
        if np.max(abs(q - index / self.mesh)) < 8 * np.finfo(float).eps:
            q = (index % self.mesh) / self.mesh
            q -= np.rint(q)
        if q_direction is not None:
            if self.harmonic.nac is None:
                raise ValueError("q_direction requires a nonanalytic correction")
            q_direction = unit_direction(q_direction)
            if not is_gamma(q):
                q_direction = None
        key = tuple(q) if q_direction is None else (*q, *q_direction)
        if key in self._cache:
            return self._cache[key]
        d = self.harmonic.dynamical(q, q_direction)
        values, u = np.linalg.eigh(d)
        f = eigenvalues_to_thz(values)
        if np.min(f) < -max(self.cutoff, 1e-6):
            raise ValueError(f"unstable frequency {min(f):g} THz at {q}")
        if is_gamma(q):
            # Exclude the three uniform translations even if small ASR drift
            # would lift them above the frequency cutoff.
            t = np.repeat(np.sqrt(self.crystal.masses / self.crystal.masses.sum()), 3)[
                :, None
            ] * np.tile(np.eye(3), (self.crystal.n_atoms, 1))
            if np.linalg.norm(d @ t) > 1e-8 * max(1.0, np.linalg.norm(d)):
                raise ValueError("harmonic acoustic sum rule violated at Gamma")
            optical = np.linalg.qr(t, mode="complete")[0][:, 3:]
            vals, rot = np.linalg.eigh(optical.T @ d @ optical)
            f = np.r_[np.zeros(3), eigenvalues_to_thz(vals)]
            u = np.column_stack((t, optical @ rot))
        f = np.maximum(f, 0.0)
        scale = np.divide(H * _EV_OVER_AMU_TO_THZ2 / 2, f, out=np.zeros_like(f), where=f > self.cutoff)
        legs = u * np.sqrt(scale[None, :] / np.repeat(self.crystal.masses, 3)[:, None])
        if len(self._cache) < self.nq * 2:
            self._cache[key] = (f, legs)
        return f, legs

    def _triplets(self, q, q_direction=None):
        _, u = self._modes(q, q_direction)
        q = np.asarray(q, float)
        # For an external limit q -> 0, internal legs that land on Γ share its
        # direction. This isolated grid point carries no weight at convergence.
        inner = q_direction if is_gamma(q) else None
        for p in self.points:
            a, v = self._modes(p, inner)
            b, w = self._modes(q - p, inner)
            tensor = self.cubic.tensor([-q, p, q - p], average=self.average)
            yield a, b, abs(vertex(tensor, [u.conj(), v, w], self.nq)) ** 2

    def _tetra(self, f, energies):
        if self._grid is None:
            self._grid = integration_grid(self.mesh, self.crystal)
        weights = tetrahedron_weights(self._grid, self.mesh, f, energies.reshape(self.nq, -1))
        return weights.reshape(self.nq, len(f), len(f), len(f))

    def linewidth(self, q, temperature, *, sigma=None, q_direction=None):
        """Three-phonon linewidths of all branches at :math:`q` (Fu thesis, equation 5.4).

        By default the delta functions use linear tetrahedra. A positive `sigma`
        selects Gaussians with that standard deviation in THz.

        `temperature` is one value, or a sequence returning a list that shares
        the vertices. `q_direction` is the reduced approach to an external Γ
        point in a polar crystal. It is ignored elsewhere.

        Parameters
        ----------
        q
            Reduced wavevector, three numbers in units of the reciprocal primitive vectors.
        temperature
            Temperature in K, or a sequence of them.
        sigma
            Gaussian width in THz.
        q_direction
            Reduced approach direction to Γ. Polar crystals only, ignored at other points.

        Returns
        -------
        Widths
            Half widths in THz, or a list for several temperatures.
        """
        channels = self.channels(q, sigma=sigma, q_direction=q_direction)
        if np.ndim(temperature):
            return [channels.evaluate(t)[0] for t in temperature]
        return channels.evaluate(temperature)[0]

    def channels(self, q, *, sigma=None, q_direction=None):
        """Squared vertices and energy weights, reusable at any temperature."""
        if sigma is not None and (not np.isfinite(sigma) or sigma <= 0):
            raise ValueError("expected positive Gaussian width")
        f, _ = self._modes(q, q_direction)
        a, b, prob = map(np.stack, zip(*self._triplets(q, q_direction)))
        # At a degeneracy, tetrahedron weights can differ even when
        # vertex frequencies coincide. Average over internal eigenspaces.
        if sigma is None:
            for i, (x, y) in enumerate(zip(a, b)):
                tmp = _average(prob[i].swapaxes(0, 1), x).swapaxes(0, 1)
                prob[i] = _average(tmp.swapaxes(0, 2), y).swapaxes(0, 2)
        a, b = a[:, :, None], b[:, None, :]

        def weight(energy):
            if sigma is None:
                return self._tetra(f, energy)
            x = (f[None, :, None, None] - energy[:, None]) / sigma
            return np.exp(-0.5 * x * x) / (np.sqrt(2 * np.pi) * sigma)

        return Channels(f, a, b, prob, weight(a + b), weight(b - a), weight(a - b), self.cutoff)

    def _loop(self, q, temperature, quartic, q_direction=None):
        interpolated = isinstance(quartic, OrderInterpolator)
        model = quartic if interpolated else quartic[0]
        if model.order != 4 or not same_crystal(self.crystal, model.crystal):
            raise ValueError("expected fourth-order model for the same crystal and masses")

        if interpolated:
            packing = "weighted" if self.average else "first"
            points = ((p, model.tensor([-q, q, -p, p], packing=packing)) for p in self.points)
        else:
            # Keep the exact mesh path streaming for large quartic datasets.
            points = self._mesh_quartets(q, model, quartic[1])
        f, u = self._modes(q, q_direction)
        loop = np.zeros_like(f)
        for p, t in points:
            a, v = self._modes(p)
            occupation = _occupation(a, temperature, self.cutoff)
            val = vertex(t, [u.conj(), u, v.conj(), v], self.nq)
            loop += np.einsum("iijj,j->i", val, 2 * occupation + 1).real
        return _average(loop * (12 / H), f)

    def _mesh_quartets(self, q, model, coeff):
        def index(p):
            scaled = np.asarray(p) * len(model.points)
            key = tuple(np.rint(scaled).astype(int) % len(model.points))
            if key not in model.index or np.max(abs(scaled - np.rint(scaled))) > 1e-9:
                raise ValueError("external q and integration points must lie on the quartic mesh")
            return model.index[key]

        i = index(q)
        keys = {}
        for p in self.points:
            j = index(p)
            keys[(model.negative[i], i, model.negative[j], j)] = p
        for key, tensor in model.tensors(coeff, keys=keys):
            yield keys[key], tensor

    def shifts(self, q, temperature, *, epsilon, quartic=None, q_direction=None):
        """Frequency shifts of all branches at q for a fixed cell, in THz.

        `epsilon` is the width in THz that regularizes the poles of the bubble.

        q_direction acts on the external Γ modes and the bubble. The thermal
        pairs of the tadpole and loop do not depend on q, so they use
        zero-field Γ modes, as does the tadpole's static Γ propagator.

        Parameters
        ----------
        q
            Reduced wavevector, three numbers in units of the reciprocal primitive vectors.
        temperature
            Temperature in K.
        epsilon
            Broadening of the bubble poles in THz.
        quartic
            Fourth-order `OrderInterpolator` for the loop term.
        q_direction
            Reduced approach direction to Γ. Polar crystals only, ignored at other points.

        Returns
        -------
        Shifts
            Bubble, tadpole and loop terms in THz.
        """
        q = np.asarray(q, float)
        f, u = self._modes(q, q_direction)
        optical, z = self._modes(np.zeros(3))

        def pair(k, legs):
            t = self.cubic.tensor([-k, k, np.zeros(3)], average=self.average)
            return np.einsum("iij->ij", vertex(t, [legs.conj(), legs, z], self.nq))

        drive = np.zeros(len(f), complex)
        bubble = np.zeros_like(f)
        for p, (a, b, prob) in zip(self.points, self._triplets(q, q_direction), strict=True):
            na, nb = (_occupation(x, temperature, self.cutoff) for x in (a, b))
            real = bubble_kernel(
                f[:, None, None], a[:, None], b[None, :], na[:, None], nb[None, :], epsilon
            )
            bubble += np.einsum("ijk,ijk->i", prob, real)
            thermal, legs = self._modes(p)
            drive += (2 * _occupation(thermal, temperature, self.cutoff) + 1) @ pair(p, legs)
        inv = np.divide(1.0, optical, out=np.zeros_like(f), where=optical > self.cutoff)
        tadpole = (pair(q, u) @ (drive.conj() * inv)).real
        loop = None if quartic is None else self._loop(q, temperature, quartic, q_direction)
        return Shifts(f.copy(), _average(bubble * 18 / H**2, f), _average(-36 * tadpole / H**2, f), loop)
