"""Full-mesh phonon population transport in the RTA and direct LBTE."""

import warnings
from dataclasses import dataclass

import numpy as np

from .dynamical import _EV_OVER_AMU_TO_THZ2
from .self_energy import KB, H, _multiplets
from .symmetry import grid_symmetry

# (eV/K) (m/s)^2 ps / Å³ to W/(m K)
_CONVERSION = 1.602176634e-19 * 1e-12 / 1e-30


def heat_capacity(frequencies, temperature, *, cutoff=1e-4):
    """Mode heat capacities in eV/K, excluding unresolved modes."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("transport requires a positive temperature in K")
    f = np.asarray(frequencies, float)
    if not np.isfinite(f).all() or not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError("invalid frequencies or cutoff")
    cv = np.zeros_like(f)
    use = f > cutoff
    with np.errstate(over="ignore"):
        x = H * f[use] / (KB * temperature)
    # Avoid overflow for frozen modes, and cancellation at high T.
    x = np.minimum(x, 750.0)
    cv[use] = KB * (x * np.exp(-x / 2) / (-np.expm1(-x))) ** 2
    return cv


def _velocity_blocks(engine, q):
    c = engine.crystal
    f, legs = engine._modes(q)
    # Undo the vertex normalization to recover mass-weighted eigenvectors
    # in precisely the same branch order, including the Gamma projection.
    u = legs * np.sqrt(np.repeat(c.masses, 3)[:, None] * 2 * f[None, :] / (H * _EV_OVER_AMU_TO_THZ2))
    gradient = engine.harmonic.gradient(q)
    for group in _multiplets(f):
        basis = u[:, group]
        freq = f[group].mean()
        scale = np.pi * 100 * _EV_OVER_AMU_TO_THZ2 / freq if freq > engine.cutoff else 0.0
        block = scale * (basis.conj().T @ gradient @ basis)
        block = (block + block.conj().swapaxes(1, 2)) / 2
        if np.linalg.norm(block) < 1e-8:
            block.fill(0)
        yield group, block


def group_velocities(engine, q, *, direction=None):
    """Branch velocities in m/s in the basis split along a Cartesian direction.

    At cones only the slope along the specified ray is unique. Transport uses
    the full velocity blocks independently of this diagnostic choice.
    """
    axis = np.sqrt([1.0, 2.0, 3.0]) if direction is None else np.asarray(direction, float)
    if axis.shape != (3,) or not np.isfinite(axis).all() or not axis.any():
        raise ValueError("expected a finite nonzero Cartesian direction")
    axis = axis / np.max(abs(axis))
    velocities = []
    for _, block in _velocity_blocks(engine, q):
        _, rot = np.linalg.eigh(np.einsum("a,aij->ij", axis, block))
        velocities.append(np.diagonal(rot.conj().T @ block @ rot, axis1=1, axis2=2).real.T)
    return np.concatenate(velocities)


def _moments(engine, q):
    d = 3 * engine.crystal.n_atoms
    mean = np.empty((d, 3))
    covariance = np.empty((d, 3, 3))
    for group, block in _velocity_blocks(engine, q):
        size = block.shape[-1]
        v = np.trace(block, axis1=1, axis2=2).real / size
        v[abs(v) < 1e-8] = 0.0
        mean[group] = v
        # The traceless current sees only the diagonal population rate.
        residual = block - v[:, None, None] * np.eye(size)
        covariance[group] = np.einsum("aij,bji->ab", residual, residual).real / size
    return mean, covariance


@dataclass
class CollisionSolution:
    """Spectral solution of the linearized Boltzmann equation.

    Attributes
    ----------
    solution
        Response to each heat-current component.
    eigenvalues
        Eigenvalues of the collision matrix in 1/ps.
    discarded
        Number of eigenvalues below the threshold.
    null_fraction
        Fraction of the heat current in the discarded space.
    """

    solution: np.ndarray
    eigenvalues: np.ndarray
    discarded: int
    null_fraction: float


def solve_collision(matrix, drive, *, rtol=1e-10):
    """Symmetric spectral inverse in ps. Reject unresolved heat currents."""
    if not np.isrealobj(matrix) or not np.isrealobj(drive):
        raise ValueError("real collision matrix and drive required")
    a = np.asarray(matrix, float)
    b = np.asarray(drive, float)
    if (
        a.ndim != 2
        or a.shape[0] != a.shape[1]
        or b.ndim != 2
        or b.shape[0] != len(a)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or not np.allclose(a, a.T, rtol=1e-10, atol=1e-12)
        or not 0 <= rtol < 1
    ):
        raise ValueError("expected a finite symmetric collision matrix and matching drive")
    values, v = np.linalg.eigh(a)
    tol = rtol * np.max(abs(values), initial=0.0)

    keep = values > tol
    rhs = v.T @ b
    lost = np.linalg.norm(rhs[~keep]) / max(np.linalg.norm(b), np.finfo(float).tiny)
    negative = values < -tol
    if negative.any():
        overlap = np.linalg.norm(rhs[negative]) / max(np.linalg.norm(b), np.finfo(float).tiny)
        message = f"negative collision eigenvalue {values[0]:.4g} /ps, relative drive overlap {overlap:.3g}, check mesh and broadening"
        if overlap > 1e-7:
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    if lost > 1e-7:
        raise ValueError(
            f"heat current overlaps collision null space ({lost:.3g}), no resolved finite conductivity"
        )
    y = v[:, keep] @ (rhs[keep] / values[keep, None])
    return CollisionSolution(y, values, int((~keep).sum()), lost)


@dataclass
class Conductivity:
    """Lattice thermal conductivity at one temperature. Tensors are in W/(m K).

    Attributes
    ----------
    temperature
        Temperature in K.
    kappa
        Conductivity from the requested solver, shape (3, 3).
    rta
        Relaxation-time approximation, shape (3, 3).
    mode_kappa
        Contribution of each mode to `kappa`, shape (points, bands, 3, 3).
    mode_rta
        Contribution of each mode to `rta`.
    capacities
        Mode heat capacities in eV/K.
    hwhm
        Three-phonon half widths in THz.
    rates
        Total scattering rates in 1/ps, including four-phonon processes and boundaries.
    collision
        Symmetrized collision matrix in 1/ps, None for RTA.
    spectral
        Details of the collision solver, None for RTA.
    collision_asymmetry
        Relative asymmetry removed from the collision matrix, None for RTA.
    four_phonon
        Four-phonon half widths in THz, None without fourth-order force constants.
    """

    temperature: float
    kappa: np.ndarray
    rta: np.ndarray
    mode_kappa: np.ndarray
    mode_rta: np.ndarray
    capacities: np.ndarray
    hwhm: np.ndarray
    rates: np.ndarray
    collision: np.ndarray | None
    spectral: CollisionSolution | None
    collision_asymmetry: float | None
    four_phonon: np.ndarray | None = None


class Transport:
    r"""Lattice thermal conductivity from the phonon Boltzmann equation.

    `solve` returns the relaxation-time approximation and, with `lbte=True`,
    the full solution of the linearized equation on the mesh of a `SelfEnergy`.

    `symmetry=True` evaluates vertices only at symmetry-distinct external
    points and solves the LBTE for the vector response allowed by the crystal.
    Gaussian results equal the full grid. Linear tetrahedra break the point
    group slightly, so their two results differ until the mesh converges.
    `symmetry_rtol` limits the symmetry error of the harmonic and fourth-order
    force constants, see `HarmonicModel.check_symmetry`.

    Parameters
    ----------
    engine
        `SelfEnergy` with the force constants and mesh.
    volume
        Volume in Å³ that normalizes the conductivity.
    symmetry
        Reduce the external points by symmetry.
    symmetry_rtol
        Largest accepted symmetry error.
    four_phonon
        `FourPhonon` built on the same engine. Its rates are added to the
        three-phonon rates. The full solution keeps them on the diagonal of
        the collision matrix, so it returns phonons scattered by three-phonon
        processes only.

    Notes
    -----
    In the relaxation-time approximation

    .. math:: \kappa = \frac{1}{N_q\Omega} \sum_{qj}
        C_{qj}\, v_{qj} \otimes v_{qj}\, \tau_{qj}, \qquad
        \tau = \frac{1}{4\pi\Gamma} .

    The full solution replaces the lifetimes by the inverse of the collision
    matrix, which returns scattered phonons to the modes they enter.
    """

    def __init__(self, engine, *, volume=None, symmetry=False, symmetry_rtol=1e-4,
                 four_phonon=None):
        if four_phonon is not None and four_phonon.engine is not engine:
            raise ValueError("four_phonon must use the same SelfEnergy")
        self.engine = engine
        self.four_phonon = four_phonon
        self.volume = abs(np.linalg.det(engine.crystal.lattice)) if volume is None else float(volume)
        if not np.isfinite(self.volume) or self.volume <= 0:
            raise ValueError("positive primitive-cell volume required")
        self.frequencies = np.stack([engine._modes(q)[0] for q in engine.points])
        moments = [_moments(engine, q) for q in engine.points]
        self.velocities, self.velocity_covariance = map(np.stack, zip(*moments))
        self.speeds = np.sqrt(
            np.sum(self.velocities**2, axis=-1) + np.trace(self.velocity_covariance, axis1=-2, axis2=-1)
        )
        self.symmetry = grid_symmetry(engine.crystal, engine.mesh) if symmetry else None
        if symmetry:
            # Reject models that lack the symmetry of the atomic positions.
            operations = {op.rotation.tobytes(): op for op in self.symmetry.operations}.values()
            engine.harmonic.check_symmetry(operations, rtol=symmetry_rtol)
            engine.cubic.check_symmetry(operations)
            if four_phonon is not None:
                four_phonon.check_symmetry(operations, rtol=symmetry_rtol)

    def solve(self, temperature, *, sigma=None, lbte=False, boundary_mfp_um=None, rtol=1e-10):
        """Conductivity tensor in W/(m K), optionally with diffuse boundary scattering.

        Parameters
        ----------
        temperature
            Temperature in K.
        sigma
            Gaussian width in THz. None selects linear tetrahedra, which
            four-phonon rates do not support.
        lbte
            Solve the linearized Boltzmann equation, otherwise the relaxation-time approximation only.
        boundary_mfp_um
            Boundary mean free path in µm.
        rtol
            Relative threshold for discarded rates and eigenvalues.

        Returns
        -------
        Conductivity
            Tensors, mode contributions and rates.
        """
        return self.sweep([temperature], sigma=sigma, lbte=lbte, boundary_mfp_um=boundary_mfp_um, rtol=rtol)[0]

    def sweep(self, temperatures, *, sigma=None, lbte=False, boundary_mfp_um=None, rtol=1e-10):
        """One `Conductivity` per temperature, computing the vertices once.

        LBTE keeps one collision matrix per temperature in memory.
        """
        m = self.engine
        temperatures = [float(t) for t in temperatures]
        if not temperatures:
            raise ValueError("at least one temperature required")
        capacities = [heat_capacity(self.frequencies, t, cutoff=m.cutoff) for t in temperatures]
        if boundary_mfp_um is not None and (
            not np.isfinite(boundary_mfp_um) or boundary_mfp_um <= 0
        ):
            raise ValueError("positive boundary mean free path in micrometres required")
        if not 0 <= rtol < 1:
            raise ValueError("expected relative rate tolerance in [0,1)")
        if self.four_phonon is not None and sigma is None:
            raise ValueError("four-phonon rates need a positive Gaussian width sigma in THz")
        n, d = self.frequencies.shape
        g = self.symmetry
        rows = np.arange(n) if g is None else g.representatives
        gamma = np.empty((len(temperatures), len(rows), d))
        four = None if self.four_phonon is None else np.empty_like(gamma)
        sector = _Sector(g, d) if lbte and g is not None else None
        matrices = None
        if lbte:
            size = n * d if g is None else sector.size
            matrices = np.empty((len(temperatures), size, size))
            opposite = np.ravel_multi_index((-np.rint(m.points * m.mesh).astype(int) % m.mesh).T, m.mesh)
        for i, row in enumerate(rows):
            channels = m.channels(m.points[row], sigma=sigma)
            if four is not None:
                widths = self.four_phonon.linewidth(m.points[row], temperatures, sigma=sigma)
                four[:, i] = [w.hwhm for w in widths]
            for j, t in enumerate(temperatures):
                widths, block = channels.evaluate(t, coupled=lbte)
                gamma[j, i] = widths.hwhm
                if lbte:
                    block = block[:, opposite] * (4 * np.pi)
                    if g is None:
                        matrices[j, i * d : (i + 1) * d] = block.reshape(d, n * d)
                    else:
                        matrices[j, sector.rows(i)] = sector.contract(i, block)
        if g is not None:
            gamma = gamma[:, g.star]
            four = None if four is None else four[:, g.star]
        return [
            self._finish(
                t, capacities[j], gamma[j], None if matrices is None else matrices[j], sector,
                sigma, boundary_mfp_um, rtol, None if four is None else four[j],
            )
            for j, t in enumerate(temperatures)
        ]

    def _finish(self, temperature, capacities, gamma, matrix, sector, sigma, boundary_mfp_um, rtol, four):
        m = self.engine
        n, d = self.frequencies.shape
        rates = 4 * np.pi * (gamma if four is None else gamma + four)
        if boundary_mfp_um is not None:
            rates += self.speeds * 1e-6 / boundary_mfp_um
        drive = np.sqrt(capacities)[:, :, None] * self.velocities
        tol = rtol * np.max(abs(rates))
        unresolved = (rates <= tol) & (self.speeds > 0) & (capacities > 0)
        if unresolved.any():
            i, j = np.argwhere(unresolved)[0]
            raise ValueError(
                f"unresolved scattering rate for {unresolved.sum()} heat-carrying modes, "
                f"including q={m.points[i]}, band {j}, rate={rates[i, j]:.3g} /ps"
            )
        factor = _CONVERSION / (n * self.volume)

        lifetime_cv = np.divide(capacities, rates, out=np.zeros_like(rates), where=rates > 0)
        extra = factor * lifetime_cv[:, :, None, None] * self.velocity_covariance

        def contributions(response):
            tensor = factor * drive[:, :, :, None] * response.reshape(n, d, 3)[:, :, None, :]
            return (tensor + tensor.swapaxes(-1, -2)) / 2 + extra

        rta_response = np.divide(
            drive, rates[:, :, None], out=np.zeros_like(drive), where=rates[:, :, None] > 0
        )
        mode_rta = contributions(rta_response)
        mode = mode_rta
        spectral = None
        asymmetry = None
        if matrix is not None:
            # Symmetry can forbid every component, which leaves an empty sector.
            scale = max(np.max(abs(matrix), initial=0.0), np.finfo(float).tiny)
            asymmetry = float(np.max(abs(matrix - matrix.T), initial=0.0) / scale)
            if sigma is not None and asymmetry > 1e-3:
                warnings.warn(
                    f"Gaussian collision coupling asymmetry {asymmetry:.3%} before symmetrization, "
                    "check cubic mesh aliasing and permutation symmetry",
                    RuntimeWarning,
                    stacklevel=4,
                )
            matrix = (matrix + matrix.T) / 2
            if sector is None:
                matrix.flat[:: n * d + 1] += rates.ravel()
                spectral = solve_collision(matrix, drive.reshape(-1, 3), rtol=rtol)
            else:
                matrix.flat[:: len(matrix) + 1] += sector.diagonal(rates)
                spectral = solve_collision(matrix, sector.reduce(drive), rtol=rtol)
                spectral.solution = sector.expand(spectral.solution).reshape(-1, 3)
            mode = contributions(spectral.solution)
        return Conductivity(
            temperature,
            mode.sum((0, 1)),
            mode_rta.sum((0, 1)),
            mode,
            mode_rta,
            capacities,
            gamma,
            rates,
            matrix,
            spectral,
            asymmetry,
            four,
        )


class _Sector:
    """Orthonormal basis of mode vector fields that transform like a heat current.

    A field obeys Y(gq) = R_g Y(q), with a sign under time reversal. It is
    fixed by the components allowed at each representative. The three drive
    directions become one vector in this space.
    """

    def __init__(self, grid, bands):
        self.grid = grid
        self.bands = bands
        self.bases = grid.velocity_bases
        self.members = [np.flatnonzero(grid.star == r) for r in range(len(self.bases))]
        # R_p U_r / sqrt(N_r) for every member p of star r.
        self.fields = [
            grid.rotations[p] @ u / np.sqrt(len(p)) for p, u in zip(self.members, self.bases, strict=True)
        ]
        widths = [bands * u.shape[1] for u in self.bases]
        self.offsets = np.r_[0, np.cumsum(widths)]
        self.size = int(self.offsets[-1])

    def rows(self, r):
        return slice(self.offsets[r], self.offsets[r + 1])

    def contract(self, r, block):
        """Project coupling (band, point, band) of representative r onto the sector."""
        left = self.bases[r] * np.sqrt(len(self.members[r]))
        out = [
            np.einsum("ipj,pab->iajb", block[:, p], np.einsum("xa,pxb->pab", left, field)).reshape(
                self.bands * left.shape[1], self.bands * field.shape[2]
            )
            for p, field in zip(self.members, self.fields, strict=True)
        ]
        return np.concatenate(out, axis=1)

    def diagonal(self, rates):
        return np.concatenate(
            [
                np.repeat(rates[i], u.shape[1])
                for i, u in zip(self.grid.representatives, self.bases, strict=True)
            ]
        )

    def reduce(self, drive):
        parts = [
            np.einsum("pix,pxa->ia", drive[p], field).ravel()
            for p, field in zip(self.members, self.fields, strict=True)
        ]
        return np.concatenate(parts)[:, None]

    def expand(self, vector):
        out = np.empty((len(self.grid.star), self.bands, 3))
        for r, (p, field) in enumerate(zip(self.members, self.fields, strict=True)):
            x = vector[self.rows(r)].reshape(self.bands, field.shape[2])
            out[p] = np.einsum("ia,pxa->pix", x, field)
        return out
