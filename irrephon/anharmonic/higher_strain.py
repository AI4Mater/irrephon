"""Higher-order strain derivatives through third order at fixed reduced momentum (PRB 100, 014303, equation 50)."""

import warnings
from dataclasses import dataclass, replace
from math import factorial

import numpy as np

from ..harmonic.dynamical import eigenvalues_to_thz
from ..harmonic.model import as_harmonic
from ..harmonic.nac import NacStrainDerivative, NonanalyticCorrection, contracted_dipole
from .gruneisen import (
    StrainResponse,
    displaced_crystal,
    optical_relaxation,
    relaxed_crystal,
    strain_tensor,
    strained_crystal,
    strained_cubic,
    taylor,
)

# Strain nodes for differentiating the dipole matrix. The matrix is analytic
# apart from reciprocal vectors crossing the cutoff sphere, a relative 1e-10.
_NODES = 0.015 * np.arange(-4, 5)


def _moment(cubic, source, *motions):
    """Stream ordered blocks, transforming only the two surviving phonon legs."""
    model, x = source
    c = cubic.crystal
    other = model.crystal
    if (
        model.order != 2 + len(motions)
        or not np.array_equal(model.mesh, cubic.mesh)
        or list(c.species) != list(other.species)
        or not np.allclose(c.masses, other.masses, rtol=0, atol=1e-10)
        or not np.allclose(c.lattice, other.lattice, rtol=0, atol=1e-10)
        or not np.allclose(c.frac, other.frac, rtol=0, atol=1e-10)
    ):
        raise ValueError("tensor order, cell, sites, masses and mesh must match the strain calculation")
    n, d = len(model.points), model.dim
    # Each strain leg carries its own 1/n inverse transform. Motions
    # are relative to the first site, with ties already averaged.
    inverse = np.exp(-2j * np.pi * model.points @ cubic.cells.T) / n
    vectors = [np.einsum("qt,atbk->qabk", inverse, u).reshape(n, c.n_atoms, d) for u in motions]
    out = np.zeros((n, c.n_atoms, 3, d), complex)
    for key, tensor in model.tensors(x):
        block = tensor.reshape(c.n_atoms, 3, d, *([d] * len(motions)))
        # Contract from the last Cartesian axis, keeping its q label paired.
        for v, i in zip(reversed(vectors), key[:1:-1], strict=True):
            block = np.einsum("a...i,ai->a...", block, v[i])
        out[key[1]] += block
    real = np.einsum("qt,qaij->atij", inverse, out)
    if np.max(abs(real.imag)) > 1e-8 * max(1.0, np.max(abs(real))):
        raise ValueError("strain contraction violates time reversal")
    return real.real.reshape(c.n_atoms, n, 3, c.n_atoms, 3).swapaxes(2, 3)


def _shift(harmonic, terms, dipole):
    # The first-order solver already checked ASR and optical stability.
    c = harmonic.crystal
    n = c.n_atoms
    optical = np.linalg.qr(np.tile(np.eye(3), (n, 1)), mode="complete")[0][:, 3:]
    phi = harmonic.force_constants(np.zeros(3)).real
    forces = sum(np.einsum("atbij,atbj->atbi", h, u) * k for k, h, u in terms)
    drive = forces.sum(axis=(1, 2)) + dipole
    removed = np.linalg.norm(drive.mean(axis=0)) * np.sqrt(n)
    imbalance = removed / max(np.linalg.norm(drive), 1e-14)
    if removed > max(1e-10, 1e-8 * np.linalg.norm(forces)) and imbalance > 1e-8:
        msg = f"unbalanced higher-order internal drive ({imbalance:.2%} uniform), check mesh convergence"
        if imbalance > 0.1:
            raise ValueError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
    shift = -optical @ np.linalg.solve(optical.T @ phi @ optical, optical.T @ drive.ravel())
    return shift.reshape(n, 3), imbalance


def _relative(z):
    return z[None, None, :, :] - z[:, None, None, :]


def _weights(nodes, order):
    """Weights of the derivative at zero of the polynomial through all nodes."""
    scale = np.max(abs(nodes))
    powers = np.vander(nodes / scale, increasing=True)
    return np.linalg.inv(powers)[order] * factorial(order) / scale**order


def _projector_scale(strain):
    """The number k with E² = kE, or None. Such a path has one shape in both variables."""
    square = strain @ strain
    k = np.trace(square) / np.trace(strain) if abs(np.trace(strain)) > 1e-12 else 0.0
    return k if np.allclose(square, k * strain, atol=1e-10 * np.max(abs(square)), rtol=0) else None


def _affine(strain, variable):
    """First three derivatives of the deformation, F = I + tE or exp(sE)."""
    if variable == "log":
        return [strain, strain @ strain, strain @ strain @ strain]
    return [strain, np.zeros((3, 3)), np.zeros((3, 3))]


def _deformation(strain, variable, x):
    """F(x) and dF/dx."""
    if variable == "trace":
        return np.eye(3) + x * strain, strain
    values, axes = np.linalg.eigh(strain)
    f = (axes * np.exp(x * values)) @ axes.T
    return f, strain @ f


def _bond_drive(harmonic, gradient):
    """Short-range force on each atom from a uniform displacement gradient."""
    c = harmonic.crystal
    drive = np.zeros((c.n_atoms, 3))
    for pair in harmonic.pairs:
        bond = c.lattice @ (pair.cell + c.frac[pair.kappa_prime] - c.frac[pair.kappa])
        drive[pair.kappa] += pair.phi @ (gradient @ bond)
    return drive


class _DipolePath:
    """Exact dipole matrix along F = I + tE or exp(tE), with its derivatives in t at zero.

    The measured Born charges and dielectric tensors are interpolated in t.
    The positions follow the internal shifts given to `place`, so geometry and
    Ewald sums carry no error from the spacing of the measured strains.
    """

    def __init__(self, crystal, base, path, strain, variable, scale):
        self.crystal, self.base, self.path = crystal, base, path
        self.strain, self.variable, self.scale = strain, variable, scale
        for s, nac in zip(path.strains, path.corrections, strict=True):
            cell, target = nac.crystal, strained_crystal(crystal, s, strain)
            if list(cell.species) != list(crystal.species) or not np.allclose(
                cell.lattice, target.lattice, atol=1e-8, rtol=0
            ):
                raise ValueError(f"the dipole tensors at strain {s:g} belong to another cell")
            if nac._options["nac_factor"] != base._options["nac_factor"]:
                raise ValueError("the dipole tensors use different unit factors")
        self.nodes = np.append(0.0, self._coordinate(path.strains))
        self.tensors = [
            np.array([getattr(nac, name) for nac in (base, *path.corrections)]) for name in ("_born", "_dielectric")
        ]

    def _coordinate(self, s):
        """Path variable of the cell exp(sE)A."""
        return s if self.variable == "log" else np.expm1(self.scale * s) / self.scale

    def _correction(self, cell, t):
        # Lagrange interpolation, exact at every measured strain.
        others = [np.delete(self.nodes, i) for i in range(len(self.nodes))]
        w = [np.prod((t - o) / (x - o)) for x, o in zip(self.nodes, others, strict=True)]
        return NonanalyticCorrection(cell, *(np.tensordot(w, x, axes=1) for x in self.tensors), **self.base._options)

    def first(self, internal, step=1e-3):
        """Central difference in log strain, for the first-order response."""
        cells = [relaxed_crystal(self.crystal, s, self.strain, internal) for s in (-step, step)]
        return NacStrainDerivative(
            *(self._correction(cell, self._coordinate(s)) for s, cell in zip((-step, step), cells)), step
        )

    def place(self, internal):
        """Rebuild the path with these derivatives of the internal shift in t."""
        self.internal = internal
        self.samples = []
        for t in _NODES:
            lattice = _deformation(self.strain, self.variable, t)[0] @ self.crystal.lattice
            cell = displaced_crystal(replace(self.crystal, lattice=lattice), taylor(t, internal))
            self.samples.append(self._correction(cell, t))

    def matrix(self, q, order, q_direction=None):
        values = np.array([nac.matrix(q, q_direction) for nac in self.samples])
        return np.tensordot(_weights(_NODES, order), values, axes=1)

    def contained(self, cubic, motions, order):
        """Dipole part of the contraction of full-force tensors at this order."""
        values = [
            contracted_dipole(nac, self.crystal, cubic.mesh, cubic.cells, taylor(t, motions))
            for t, nac in zip(_NODES, self.samples, strict=True)
        ]
        return np.tensordot(_weights(_NODES, order), np.array(values), axes=1)

    def drive(self, order):
        """Derivative of the zero-field dipole force rate, without the next internal shift.

        The rate is the dipole matrix acting on the velocity dF/dt r + dz/dt. Its
        lattice part is the slope of the matrix at Γ, as in the first order.
        """
        n = self.crystal.n_atoms
        rates = []
        for t, nac in zip(_NODES, self.samples, strict=True):
            slope = nac.gradient(np.zeros(3)).imag.reshape(3, n, 3, n, 3) / (2 * np.pi)
            deformation, rate = _deformation(self.strain, self.variable, t)
            gradient = rate @ np.linalg.inv(deformation)
            velocity = self.internal[0] + self.crystal.cartesian @ rate.T
            if len(self.internal) > 1:
                velocity = velocity + taylor(t, self.internal[1:])
            uniform = nac.matrix(np.zeros(3)).real.reshape(n, 3, n, 3)
            rates.append(np.einsum("ciajb,bc->ia", slope, gradient) + np.einsum("iajb,jb->ia", uniform, velocity))
        return np.tensordot(_weights(_NODES, order), np.array(rates), axes=1)

    def check(self, internal, relax):
        """Compare the measured cells with the internal shifts of this response.

        Positions enter the dipole matrix from the response itself. Tensors
        measured elsewhere miss part of their dependence on the shifts.
        """
        shifts = [np.zeros_like(self.crystal.frac)]
        for s, nac in zip(self.path.strains, self.path.corrections, strict=True):
            u = nac.crystal.frac - self.crystal.frac
            u -= np.rint(u - u[0])
            shifts.append((u - u.mean(axis=0)) @ nac.crystal.lattice.T)
        nodes = np.append(0.0, self.path.strains)
        for order, z in enumerate(internal, 1):
            found = np.tensordot(_weights(nodes, order), np.array(shifts), axes=1)
            error, size = np.max(abs(found - z)), np.max(abs(z))
            if error <= max(1e-3 * factorial(order), 0.02 * size):
                continue
            text = f"order {order} internal shifts of the dipole cells differ by {error:.3g} Å from this response"
            if order == 1:
                raise ValueError(text + (", build them with relaxed_crystal" if relax else ", use clamped cells"))
            warnings.warn(
                text + ". Recompute their tensors at relaxed_crystal(crystal, s, strain, "
                "response.internal_derivatives(variable='log'))",
                RuntimeWarning,
                stacklevel=4,
            )


def _convert(derivatives, scale, variable):
    if variable == "trace":
        return np.stack(derivatives)
    if variable != "log":
        raise ValueError("strain variable must be 'trace' or 'log'")
    # t = expm1(ks)/k, where k = 1/d for a length, area or volume.
    first, second, *third = derivatives
    out = [first, second + scale * first]
    if third:
        out.append(third[0] + 3 * scale * second + scale**2 * first)
    return np.stack(out)


class _Path:
    """Contracted derivatives along one deformation path."""

    def __init__(self, cubic, sources, harmonic, first, variable, *, relax, dipole, full_tensors, shared):
        quartic, quintic = sources
        powers = _affine(first.strain, variable)
        mean = cubic.mean_bonds()
        self.dipole = dipole
        self.internal = [first.internal]
        self.imbalances = [first.affine_imbalance]
        self.blocks = [first.blocks]
        self.contained = []
        v = mean @ powers[0].T + _relative(first.internal)
        motions = [v]

        def contain():
            order = len(self.contained) + 1
            if dipole is None or not full_tensors:
                self.contained.append(np.zeros_like(first.blocks))
            else:
                self.contained.append(dipole.contained(cubic, motions, order))

        def move(terms):
            """Next motion of the bonds, from the deformation and the force balance."""
            order = len(motions)
            z, err = np.zeros_like(first.internal), None
            if relax:
                extra = _bond_drive(harmonic, powers[order])
                if dipole is not None:
                    extra = extra + dipole.drive(order)
                z, err = _shift(harmonic, terms, extra)
            self.internal.append(z)
            self.imbalances.append(err)
            if dipole is not None:
                dipole.place(list(self.internal))
            motions.append(mean @ powers[order].T + _relative(z))

        # The first motion is common to all paths, and with it these moments.
        if "second" not in shared:
            shared["second"] = _moment(cubic, quartic, v, v)
            if quintic is not None:
                shared["third"] = _moment(cubic, quintic, v, v, v)
        moving = relax or variable == "log"
        contain()
        short = self.blocks[0] - self.contained[0]
        move([(1, short, v)])
        w = motions[1]
        self.blocks.append(shared["second"] + strained_cubic(cubic, w) if moving else shared["second"])
        contain()
        if quintic is not None:
            # d²/dt² of the force rate H·(v + tw), whose cubic part sums to 3Φ₃[v, w].
            move([(1, self.blocks[1] - self.contained[1], v), (2, short, w)])
            h = shared["third"]
            if moving:
                h = h + 3 * _moment(cubic, quartic, v, w) + strained_cubic(cubic, motions[2])
            self.blocks.append(h)
            contain()


class HigherStrainResponse:
    r"""Second and third strain derivatives of phonons from quartic and quintic forces.

    Give each higher tensor as a pair (`OrderMesh`, coefficients) on the mesh
    of the cubic one.

    Default deformation F=I+epsilon_A*P/d. P projects onto the first d
    lattice columns. variable='log' uses log length, area or volume.

    `strain`, a symmetric Cartesian tensor E, overrides `dimensions` and replaces that isotropic choice.
    variable='trace' then means F = I + tE and variable='log' F = exp(sE).
    Unless E² is a multiple of E, these are different paths and not two
    coordinates of one path.

    A polar `HarmonicModel` needs nac_path, a `NacStrainPath` with the dipole
    tensors of cells exp(sE)A. If the two paths differ, only variable='log' is
    available. The cubic and higher tensors must be fits to full forces, whose
    own dipole part is then replaced by the exact term. Set full_tensors=False
    if the dipole was removed before fitting.

    Parameters
    ----------
    cubic
        Third-order `OrderInterpolator`.
    pairs
        Harmonic force constants, a list of `Pair` in eV/Å² or a `HarmonicModel`.
    quartic
        Pair (fourth-order `OrderMesh`, coefficients).
    quintic
        Pair (fifth-order `OrderMesh`, coefficients). Omit it to stop at second derivatives.
    dimensions
        1, 2 or 3 for length, area or volume strain.
    strain
        Symmetric 3×3 tensor, overrides `dimensions`.
    relax
        Include internal relaxation.
    nac_path
        `NacStrainPath`, required for polar crystals.
    full_tensors
        False if the dipole was removed from the forces before the anharmonic fits.

    Notes
    -----
    For clamped atoms and a deformation linear in s,

    .. math:: \Phi' = \Phi_3[v], \qquad \Phi'' = \Phi_4[v,v], \qquad
        \Phi^{\prime\prime\prime} = \Phi_5[v,v,v],

    with the displacement field v of `StrainResponse`. Internal relaxation and
    other paths add terms with lower-order tensors.
    """

    def __init__(self, cubic, pairs, quartic, quintic=None, *, dimensions=3, strain=None, relax=False,
                 nac_path=None, full_tensors=True):
        harmonic = as_harmonic(cubic.crystal, pairs)
        if (harmonic.nac is None) != (nac_path is None):
            raise ValueError("a nonanalytic correction and the nac_path of its strain dependence go together")
        self.strain = strain_tensor(cubic.crystal, dimensions if strain is None else strain)
        self._scale = _projector_scale(self.strain)
        self.cubic = cubic
        self.orders = 2 if quintic is None else 3
        main = "log" if self._scale is None and nac_path is not None else "trace"
        self.variable = main  # the path every order is available for
        dipole, first_nac = None, None
        if nac_path is not None:
            if len(nac_path.strains) < self.orders:
                raise ValueError(
                    f"derivative {self.orders} needs dipole tensors at {self.orders} or more nonzero strains"
                )
            dipole = _DipolePath(cubic.crystal, harmonic.nac, nac_path, self.strain, main, self._scale)
            start = np.zeros_like(cubic.crystal.frac)
            if relax:
                start = optical_relaxation(cubic.crystal, harmonic, self.strain)[0]
            dipole.check([start], relax)
            dipole.place([start])
            first_nac = dipole.first(start)
        self._dipole = dipole
        self.first = StrainResponse(cubic, harmonic, strain=self.strain, relax=relax, nac_strain=first_nac,
                                    full_tensors=full_tensors)
        shared = {}

        def build(variable):
            return _Path(cubic, (quartic, quintic), harmonic, self.first, variable, relax=relax,
                         dipole=dipole, full_tensors=full_tensors, shared=shared)

        self._build = build
        self._paths = {main: build(main)}
        self.imbalances = self._paths[main].imbalances
        if dipole is not None:
            dipole.check(self.internal_derivatives(variable="log")[: self.orders], relax)
        c = cubic.crystal
        t = np.tile(np.eye(3), (c.n_atoms, 1)) / np.sqrt(c.n_atoms)
        self.acoustic_residuals = []
        for r in range(1, self.orders + 1):
            h = self.force_derivative(np.zeros(3), r, variable=main)
            err = np.linalg.norm(h @ t)
            self.acoustic_residuals.append(err)
            if r > 1 and err > max(1e-12, 1e-3 * np.linalg.norm(h)):
                warnings.warn(
                    f"order {r} acoustic residual {err:.3g} eV/Å², check mesh convergence",
                    RuntimeWarning,
                    stacklevel=2,
                )

    def _path(self, variable):
        """The path of this variable, and the factor k that converts it from 'trace'."""
        if variable not in ("trace", "log"):
            raise ValueError("strain variable must be 'trace' or 'log'")
        if self._scale is not None:
            return self._paths["trace"], self._scale
        if variable not in self._paths:
            if self._dipole is not None:
                raise ValueError("dipole tensors of the cells exp(sE)A give only variable='log' for this strain")
            self._paths[variable] = self._build(variable)
        return self._paths[variable], None

    def internal_derivatives(self, *, variable="trace"):
        """Successive derivatives of the internal shifts, shape (orders, atoms, 3).

        Cartesian, in Å per power of the strain variable, with zero mean over atoms.
        They vanish for clamped atoms.
        """
        path, scale = self._path(variable)
        return np.stack(path.internal) if scale is None else _convert(path.internal, scale, variable)

    def force_derivative(self, q, order=2, *, variable="trace", raw=False, q_direction=None):
        """Unweighted derivative in eV/Å². raw=True keeps the first-anchor tensor contraction alone.

        q_direction is a reduced approach direction, used at Γ in polar crystals.
        """
        if not isinstance(order, (int, np.integer)) or order not in range(1, self.orders + 1):
            raise ValueError("requested derivative requires the corresponding higher-order tensor")
        q = np.asarray(q, float)
        if q.shape != (3,) or not np.isfinite(q).all():
            raise ValueError("expected one finite reduced wavevector")
        if q_direction is not None and self._dipole is None:
            raise ValueError("q_direction requires a nonanalytic correction")
        phase = self.cubic.phases(q - np.rint(q)).reshape(self.first.blocks.shape[:3])
        d = len(self.first.weights)
        path, scale = self._path(variable)

        def select(terms):
            return terms[order - 1] if scale is None else _convert(terms, scale, variable)[order - 1]

        blocks = path.blocks
        if not raw:
            blocks = [h - f for h, f in zip(blocks, path.contained, strict=True)]
        h = np.einsum("atbij,atb->aibj", select(blocks), phase).reshape(d, d)
        if raw:
            return h
        h = (h + h.conj().T) / 2
        if path.dipole is not None:
            h = h + select([path.dipole.matrix(q, r, q_direction) for r in range(1, self.orders + 1)])
        return h

    def derivative(self, q, order=2, *, variable="trace", q_direction=None):
        """Mass-weighted derivative of the dynamical matrix in eV/Å²/amu at fixed reduced q.

        Parameters
        ----------
        q
            Reduced wavevector, three numbers in units of the reciprocal primitive vectors.
        order
            1, 2 or 3.
        variable
            'trace' or 'log', see the class description.
        q_direction
            Reduced approach direction to Γ. Polar crystals only, ignored at other points.
        """
        w = self.first.weights
        h = self.force_derivative(q, order, variable=variable, q_direction=q_direction)
        return w[:, None] * h * w[None, :]

    def modes(self, q, *, variable="trace", q_direction=None, **tolerances):
        """Strain derivatives of every mode at q, including mode coupling.

        Parameters
        ----------
        q
            Reduced wavevector, three numbers in units of the reciprocal primitive vectors.
        variable
            'trace' or 'log', see the class description.
        q_direction
            Reduced approach direction to Γ. Polar crystals only, ignored at other points.
        **tolerances
            Passed to `mode_strain`.

        Returns
        -------
        ModeStrain
            Eigenvalue and frequency derivatives through the available order.
        """
        c = self.cubic.crystal
        d = self.first.harmonic.dynamical(q, q_direction)
        matrices = [
            self.derivative(q, r, variable=variable, q_direction=q_direction)
            for r in range(1, self.orders + 1)
        ]
        mass = c.masses[0] if np.all(c.masses == c.masses[0]) else None
        return mode_strain(d, *matrices, variable=variable, mass=mass, **tolerances)


@dataclass
class ModeStrain:
    """Strain derivatives of the modes at one wavevector. Row r-1 holds order r, columns are modes.

    Attributes
    ----------
    variable
        Strain variable, 'trace' or 'log'.
    eigenvalues
        Eigenvalues ω² in eV/Å²/amu.
    frequencies
        Frequencies in THz.
    eigenvalue_derivatives
        Derivatives of ω² in eV/Å²/amu.
    frequency_derivatives
        Derivatives in THz, NaN for nonpositive eigenvalues.
    stiffness_derivatives
        Derivatives of mω² in eV/Å², or None for unequal masses.
    eigenvectors
        Eigenvectors in columns, resolved within degenerate spaces.
    """

    variable: str
    eigenvalues: np.ndarray
    frequencies: np.ndarray
    eigenvalue_derivatives: np.ndarray
    frequency_derivatives: np.ndarray
    stiffness_derivatives: np.ndarray | None
    eigenvectors: np.ndarray


def _clusters(values, atol, rtol):
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[stop] - values[start] <= atol + rtol * abs(values[start]):
            stop += 1
        yield slice(start, stop)
        start = stop


def mode_strain(
    dynamical,
    first,
    second,
    third=None,
    *,
    mass=None,
    variable="trace",
    atol=1e-12,
    degeneracy_rtol=1e-9,
):
    r"""Strain derivatives of eigenvalues and frequencies from matrix derivatives.

    The perturbation theory includes degenerate levels and the coupling between
    branches, to second or third order.

    Inputs are actual derivatives in one common variable. Results are
    ordered by eigenvalue, then by successive derivatives within ties.

    Parameters
    ----------
    dynamical
        Dynamical matrix in eV/Å²/amu.
    first, second, third
        Its strain derivatives. The third is optional.
    mass
        Common atomic mass in amu for `stiffness_derivatives`.
    variable
        Label of the strain variable, 'trace' or 'log'.
    atol
        Absolute tolerance for ties, in eV/Å²/amu.
    degeneracy_rtol
        Relative tolerance for ties.

    Returns
    -------
    ModeStrain
        Derivatives of eigenvalues and frequencies.

    Notes
    -----
    For a nondegenerate eigenvalue λ of the matrix D,

    .. math:: \lambda_j' = D'_{jj}, \qquad
        \lambda_j'' = D''_{jj} + 2\sum_{k\ne j}
        \frac{|D'_{jk}|^2}{\lambda_j - \lambda_k} .
    """
    if variable not in ("trace", "log") or not (0 <= atol < np.inf and 0 <= degeneracy_rtol < 1):
        raise ValueError("invalid strain convention or tolerances")
    if mass is not None and (not np.isfinite(mass) or mass <= 0):
        raise ValueError("expected positive common mass")
    d, a, b, c = [
        np.asarray(m, complex)
        for m in (dynamical, first, second, third if third is not None else second)
    ]
    if (
        d.ndim != 2
        or d.shape[0] != d.shape[1]
        or any(
            m.shape != d.shape
            or not np.isfinite(m).all()
            or not np.allclose(m, m.conj().T, atol=1e-10, rtol=1e-9)
            for m in (d, a, b, c)
        )
    ):
        raise ValueError("expected matching finite Hermitian matrices")
    b = b / 2
    values, u = np.linalg.eigh(d)
    vectors = u.copy()
    rows = np.zeros((3, len(values)))
    for block in _clusters(values, atol, degeneracy_rtol):
        p = u[:, block]
        outside = np.ones(len(d), bool)
        outside[block] = False
        r = (u[:, outside] / (values[block].mean() - values[outside])) @ u[:, outside].conj().T
        slopes, rotation = np.linalg.eigh(p.conj().T @ a @ p)
        p = p @ rotation
        rows[0, block] = slopes
        rap = r @ a @ p
        effective = p.conj().T @ (b @ p + a @ rap)
        # Schur complement through order three. The energy dependence
        # of the external resolvent contributes -slope * (R A P)†(R A P).
        if third is not None:
            cross = p.conj().T @ b @ rap
            base = p.conj().T @ c @ p / 6 + cross + cross.conj().T + rap.conj().T @ a @ rap
        for group in _clusters(slopes, atol, degeneracy_rtol):
            idx = np.arange(block.start, block.stop)[group]
            curv, rot = np.linalg.eigh(effective[group, group])
            rows[1, idx] = 2 * curv
            vec = p[:, group] @ rot
            if third is not None:
                alpha = slopes[group].mean()
                ext = np.ones(len(slopes), bool)
                ext[group] = False
                coupled = effective[group][:, ext]
                h = base[group, group] - alpha * rap[:, group].conj().T @ rap[:, group]
                h += (coupled / (alpha - slopes[ext])) @ coupled.conj().T
                h = rot.conj().T @ h @ rot
                for sub in _clusters(2 * curv, atol, degeneracy_rtol):
                    coeff, change = np.linalg.eigh(h[sub, sub])
                    rows[2, idx[sub]] = 6 * coeff
                    vec[:, sub] = vec[:, sub] @ change
            vectors[:, idx] = vec
    freq = eigenvalues_to_thz(values)
    valid = values > atol
    out = np.full_like(rows, np.nan)
    x, y, z = rows[:, valid] / values[valid]
    out[:, valid] = freq[valid] * np.array(
        [x / 2, y / 2 - x * x / 4, z / 2 - 3 * x * y / 4 + 3 * x**3 / 8]
    )
    count = 2 if third is None else 3
    return ModeStrain(
        variable,
        values,
        freq,
        rows[:count],
        out[:count],
        None if mass is None else mass * rows[:count],
        vectors,
    )
