"""Mode Grüneisen parameters from ordered third derivatives (PRB 100, 014303, equations 50–51)."""
import warnings
from dataclasses import dataclass, replace
from math import factorial

import numpy as np

from ..harmonic.dynamical import Pair, eigenvalues_to_thz, force_constant_matrix
from ..harmonic.interpolate import shortest_images
from ..harmonic.model import as_harmonic, same_crystal
from ..harmonic.nac import contracted_dipole


@dataclass
class ModeDerivatives:
    """First strain derivatives of the modes at one wavevector.

    Attributes
    ----------
    eigenvalues
        Eigenvalues ω² in eV/Å²/amu.
    frequencies
        Frequencies in THz.
    slopes
        dω²/ds in eV/Å²/amu.
    gamma
        Grüneisen parameters -d ln ω/ds, NaN for nonpositive eigenvalues.
    eigenvectors
        Eigenvectors in columns, resolved within degenerate spaces by the slope.
    """

    eigenvalues: np.ndarray
    frequencies: np.ndarray
    slopes: np.ndarray
    gamma: np.ndarray
    eigenvectors: np.ndarray


def mode_derivatives(dynamical, derivative, *, degeneracy_rtol=1e-9, atol=1e-12):
    """Diagonalize D' within each degenerate space of D.

    Slopes are dλ/ds for λ = ω² in eV/Å²/amu. Nonpositive and unresolved
    zero modes have undefined log-frequency derivatives, reported as NaN.
    atol is an absolute eigenvalue tolerance in eV/Å²/amu.
    """
    D, H = np.asarray(dynamical), np.asarray(derivative)
    if D.ndim != 2 or D.shape[0] != D.shape[1] or H.shape != D.shape:
        raise ValueError("expected two matching square matrices")
    for matrix in (D, H):
        if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.conj().T, atol=1e-10, rtol=1e-9):
            raise ValueError("expected finite Hermitian matrices")
    if not (0 <= degeneracy_rtol < 1 and 0 <= atol < np.inf):
        raise ValueError("invalid mode tolerances")
    values, U = np.linalg.eigh(D.astype(complex))
    slopes = np.empty_like(values)
    start = 0
    while start < len(values):
        end = start + 1
        tol = atol + degeneracy_rtol*abs(values[start])
        while end < len(values) and values[end]-values[start] <= tol:
            end += 1
        basis = U[:, start:end]
        slopes[start:end], rotation = np.linalg.eigh(basis.conj().T @ H @ basis)
        U[:, start:end] = basis @ rotation
        start = end
    gamma = np.full_like(values, np.nan)
    valid = values > atol
    gamma[valid] = -slopes[valid]/(2*values[valid])
    return ModeDerivatives(values, eigenvalues_to_thz(values), slopes, gamma, U)


def strain_tensor(crystal, strain=3):
    """Cartesian strain per unit s.

    1, 2 or 3 selects P/d for the span of the first d lattice columns, so s is
    a log length, area or volume. Otherwise pass a symmetric 3×3 tensor, such
    as an axial strain n nᵀ.
    """
    if np.ndim(strain) == 0:
        if strain not in (1, 2, 3):
            raise ValueError("dimensions must be 1, 2 or 3")
        axes = np.linalg.qr(crystal.lattice[:, :strain])[0]
        return axes @ axes.T / strain
    tensor = np.array(strain, float)
    if (tensor.shape != (3, 3) or not np.isfinite(tensor).all() or not tensor.any()
            or not np.allclose(tensor, tensor.T, atol=1e-12, rtol=0)):
        raise ValueError("expected a nonzero symmetric 3×3 strain tensor")
    return tensor


def strained_crystal(crystal, s, strain=3):
    """Lattice exp(s E) A at fixed reduced coordinates, with E from `strain_tensor`."""
    values, axes = np.linalg.eigh(strain_tensor(crystal, strain))
    return replace(crystal, lattice=(axes * np.exp(s*values)) @ axes.T @ crystal.lattice)


def relaxed_crystal(crystal, s, strain=3, internal=None):
    """Strained cell with shifted atoms.

    This is `strained_crystal` with every atom moved by s times `internal`, in
    Å per unit s.

    An array of shape (orders, atoms, 3) holds successive derivatives of the
    Cartesian shift with respect to s and is summed as a Taylor series.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    s
        Strain amplitude.
    strain
        1, 2 or 3 for length, area or volume, or a symmetric 3×3 tensor.
    internal
        Cartesian shifts, one array or a stack of derivatives.

    Returns
    -------
    Crystal
        The strained cell.
    """
    cell = strained_crystal(crystal, s, strain)
    if internal is None:
        return cell
    orders = [internal] if np.ndim(internal) == 2 else internal
    return displaced_crystal(cell, taylor(s, [centred_shifts(crystal, z) for z in orders]))


def taylor(s, derivatives):
    """Sum of s^n/n! times each derivative, starting with n = 1."""
    return sum(s**n/factorial(n)*np.asarray(z) for n, z in enumerate(derivatives, 1))


def displaced_crystal(cell, shift):
    """Move atoms by Cartesian `shift` without wrapping any of them.

    `Crystal` wraps coordinates into [0, 1). An atom crossing a cell face would
    change the cell phases along a strain path, so the origin moves instead.
    """
    frac = cell.frac + np.linalg.solve(cell.lattice, shift.T).T
    low, high = frac.min(axis=0), frac.max(axis=0)
    if np.any(high - low >= 1):
        raise ValueError("internal shifts cross a cell face, move the origin of the reference crystal")
    return replace(cell, frac=frac - np.where((low < 0) | (high >= 1), low, 0.))


def internal_response(crystal, pairs, strain=3):
    """Atomic shifts per unit strain that keep the forces zero, to first order.

    Shifts are Cartesian, in Å per unit strain, with zero mean.

    The unstrained forces must vanish. For a polar `HarmonicModel` this is the
    response at zero macroscopic field, the condition of a periodic DFT cell.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    pairs
        Harmonic force constants, a list of `Pair` in eV/Å² or a `HarmonicModel`.
    strain
        1, 2 or 3 for length, area or volume, or a symmetric 3×3 tensor.

    Returns
    -------
    ndarray
        Shifts, one row per atom.
    """
    return optical_relaxation(crystal, as_harmonic(crystal, pairs), strain_tensor(crystal, strain))[0]


def centred_shifts(crystal, internal):
    shifts = np.array(internal, float)
    if shifts.shape != (crystal.n_atoms, 3) or not np.isfinite(shifts).all():
        raise ValueError("expected one finite Cartesian shift per atom")
    return shifts - shifts.mean(axis=0)


def optical_relaxation(crystal, harmonic, strain):
    """Solve the static, unweighted optical force balance at fixed strain."""
    n = crystal.n_atoms
    pairs = harmonic.pairs
    phi = force_constant_matrix(crystal, pairs, np.zeros(3)).real
    if harmonic.nac is not None:
        phi = phi + harmonic.nac.matrix(np.zeros(3)).real
    translations = np.tile(np.eye(3), (n, 1))
    if np.linalg.norm(phi @ translations) > 1e-8*max(1., np.linalg.norm(phi)):
        raise ValueError("internal relaxation requires harmonic acoustic sum rule")
    drive = np.zeros((n, 3))
    bond_scale_sq = 0.
    for pair in pairs:
        a, b = pair.kappa, pair.kappa_prime
        bond = crystal.lattice @ (pair.cell + crystal.frac[b] - crystal.frac[a])
        term = pair.phi @ (strain @ bond)
        drive[a] += term
        bond_scale_sq += term @ term
    if harmonic.nac is not None:
        # A lattice sum over dipole bonds converges conditionally. The slope of
        # the dipole matrix at Γ without its singular shell is the zero-field
        # limit. Its cell phase leaves out the basis part of each bond.
        nac = harmonic.nac
        slope = nac.gradient(np.zeros(3)).imag.reshape(3, n, 3, n, 3)/(2*np.pi)
        basis = nac.matrix(np.zeros(3)).real.reshape(n, 3, n, 3)
        terms = np.einsum("ciajb,bc->iaj", slope, strain)
        terms += np.einsum("iajb,bc,jc->iaj", basis, strain, crystal.cartesian - crystal.cartesian[0])
        drive += terms.sum(axis=2)
        bond_scale_sq += np.sum(terms**2)
    # A residual uniform drive cannot be balanced by internal coordinates.
    uniform = drive.mean(axis=0)
    removed = np.sqrt(n)*np.linalg.norm(uniform)
    imbalance = removed/max(np.linalg.norm(drive), 1e-14)
    # Symmetry may cancel the entire drive. Compare noise with the bond
    # contributions before cancellation, retaining the original diagnostic.
    noise_floor = max(1e-10, 1e-8*np.sqrt(bond_scale_sq))
    if removed > noise_floor and imbalance > 1e-8:
        message = f"unbalanced affine forces ({imbalance:.2%} uniform component), check mesh convergence"
        if imbalance > .1:
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    drive -= uniform
    optical = np.linalg.qr(translations, mode="complete")[0][:, 3:]
    stiffness = optical.T @ phi @ optical
    if stiffness.size:
        eigen = np.linalg.eigvalsh(stiffness)
        if eigen[0] <= 1e-12*max(1., eigen[-1]):
            raise ValueError("singular or unstable optical stiffness for internal relaxation")
    shifts = -(optical @ np.linalg.solve(stiffness, optical.T @ drive.ravel())).reshape(n,3)
    return shifts, imbalance


def _check_strained_cells(crystal, nac_strain, strain, internal):
    """Require the cells of a dipole derivative to follow this strain and these shifts."""
    h = nac_strain.step
    moved = []
    for cell, sign in ((nac_strain.minus.crystal, -1), (nac_strain.plus.crystal, 1)):
        target = strained_crystal(crystal, sign*h, strain)
        if not same_crystal(replace(cell, frac=target.frac), target, masses=False):
            raise ValueError("nac_strain cells do not match this strain and step")
        shift = cell.frac - crystal.frac
        moved.append((shift - shift.mean(axis=0)) @ target.lattice.T)
    minus, plus = moved
    # The even part is second order in the step unless the reference is unrelaxed.
    if np.max(abs(plus + minus))/2 > max(1e-6, 10*h*h):
        raise ValueError("nac_strain cells are not centered on the reference structure")
    if np.max(abs((plus - minus)/(2*h) - internal)) > 1e-5:
        raise ValueError("nac_strain cells do not match these internal shifts, build them with relaxed_crystal")


def strained_cubic(cubic, motion):
    """Third-order tensor contracted with bond displacements, shape (anchor, cell, atom, 3, 3)."""
    a = cubic.crystal.n_atoms
    return cubic.contract_field(motion).reshape(a, 3, -1, a, 3).transpose(0, 2, 3, 1, 4)


def _contained_dipole(cubic, nac_strain, strain, bonds, relative):
    """Dipole part of the strain contraction of a full-force cubic tensor."""
    values, axes = np.linalg.eigh(strain)
    h = nac_strain.step
    minus, plus = (
        contracted_dipole(nac, cubic.crystal, cubic.mesh, cubic.cells,
                          bonds @ ((axes * np.expm1(s*values)) @ axes.T) + s*relative)
        for s, nac in ((-h, nac_strain.minus), (h, nac_strain.plus))
    )
    return (plus - minus)/(2*h)


class StrainResponse:
    r"""Strain derivatives of phonons and Grüneisen parameters from cubic forces.

    The strain variable s is the log length, area or volume for
    dimensions=1,2,3 respectively.
    `strain`, a symmetric Cartesian tensor, replaces that isotropic choice.
    The first d lattice vectors span the strained subspace. relax=True
    includes the first-order static displacement of the basis atoms, solved
    from the harmonic model. An (atoms, 3) array of shifts in Å per unit s,
    such as a measured one, is used as given.
    repair_asr=True adds a separate shortest-bond model correction.

    pairs may be a HarmonicModel with a nonanalytic correction. Its polar
    frequencies and eigenvectors then enter modes. nac_strain, a
    NacStrainDerivative, adds the strain dependence of the dipole term
    between mesh points and the directional limit at Γ. With relaxation its
    cells must carry the same internal shifts, as `relaxed_crystal` builds.
    The cubic tensor must then be a fit to full forces. Its own dipole part is
    replaced by the exact term. Pass full_tensors=False if the dipole was
    already removed before the fit.

    Parameters
    ----------
    cubic
        Third-order `OrderInterpolator`.
    pairs
        Harmonic force constants, a list of `Pair` in eV/Å² or a `HarmonicModel`.
    dimensions
        1, 2 or 3 for length, area or volume strain.
    relax
        True, False, or given shifts in Å per unit strain.
    repair_asr
        Restore the acoustic sum rule with a shortest-bond correction.
    nac_strain
        `NacStrainDerivative` of a polar crystal.
    strain
        Symmetric 3×3 tensor, overrides `dimensions`.
    full_tensors
        False if the dipole was removed from the forces before the cubic fit.

    Notes
    -----
    A strain sE displaces the atom at r by s(Er + z), with the internal shift
    z. The cubic force constants contracted with this field give

    .. math:: \frac{d\Phi}{ds} = \Phi_3[v], \qquad
        v_{R\kappa} = E\,(r_{R\kappa} - r_1) + z_\kappa - z_1, \qquad
        \gamma_j = -\frac{1}{2\omega_j^2}\,
        e_j^\dagger \frac{d\mathcal{D}}{ds} e_j .

    For dimensions=3, `modes(q).gamma` is the usual Grüneisen parameter. The
    derivative is taken at fixed reduced q.
    """

    def __init__(self, cubic, pairs, *, dimensions=3, relax=False, repair_asr=False, nac_strain=None,
                 strain=None, full_tensors=True):
        if cubic.order != 3:
            raise ValueError("expected third-order force constants")
        self.cubic = cubic
        crystal = cubic.crystal
        self.harmonic = as_harmonic(crystal, pairs)
        self.pairs = self.harmonic.pairs
        self.nac_strain = nac_strain
        if self.harmonic.nac is None and nac_strain is not None:
            raise ValueError("nac_strain requires a harmonic model with a nonanalytic correction")
        if self.harmonic.nac is not None:
            if nac_strain is None:
                warnings.warn("strain dependence of the dipole term omitted, longitudinal slopes are incomplete",
                              RuntimeWarning, stacklevel=2)
        if np.any(crystal.masses <= 0) or not np.isfinite(crystal.masses).all():
            raise ValueError("positive finite masses required")
        self.weights = 1/np.sqrt(np.repeat(crystal.masses, 3))
        self.strain = strain_tensor(crystal, dimensions if strain is None else strain)
        self.internal = np.zeros_like(crystal.frac)
        self.affine_imbalance = None
        if np.ndim(relax):
            self.internal = centred_shifts(crystal, relax)
        elif relax:
            self.internal, self.affine_imbalance = optical_relaxation(crystal, self.harmonic, self.strain)
        bonds = cubic.mean_bonds()
        relative = self.internal[None,None,:,:] - self.internal[:,None,None,:]
        self._contained = None
        if nac_strain is not None:
            _check_strained_cells(crystal, nac_strain, self.strain, self.internal)
            if full_tensors:
                self._contained = _contained_dipole(cubic, nac_strain, self.strain, bonds, relative)
        # The acoustic sum rule permits subtracting the anchor displacement.
        motion = bonds @ self.strain.T + relative
        self.blocks = strained_cubic(cubic, motion)

        # Project Cartesian displacements along translations onto the
        # mass-orthogonal optical space. P T = 0 and P v_opt = v_opt.
        n = crystal.n_atoms
        self._repair = []
        H = self.force_derivative(np.zeros(3)).real
        T = np.tile(np.eye(3), (n, 1))
        masses = np.repeat(crystal.masses, 3)
        P = np.eye(3*n) - T @ (T.T * masses) / crystal.masses.sum()
        correction = P.T @ H @ P - H
        self.acoustic_correction_norm = np.linalg.norm(correction)
        self.acoustic_correction_relative = self.acoustic_correction_norm/max(np.linalg.norm(H), 1e-12)
        if self.acoustic_correction_norm > 1e-12 and self.acoustic_correction_relative > 1e-3:
            action = "applying shortest-bond repair" if repair_asr else "leaving derivative unchanged"
            warnings.warn(f"Γ acoustic correction {self.acoustic_correction_relative:.2%} of strain "
                          f"derivative, {action}. Check mesh convergence.", RuntimeWarning, stacklevel=2)
        if repair_asr and self.acoustic_correction_norm > 1e-12:
            for a in range(n):
                for b in range(n):
                    block = correction[3*a:3*a+3, 3*b:3*b+3]
                    images = shortest_images(crystal, np.eye(3, dtype=int), np.zeros(3), a, b)
                    self._repair.extend(Pair(a, b, image, block/len(images)) for image in images)

    def force_derivative(self, q, *, raw=False, q_direction=None):
        """Derivative dΦ/ds of the force constants in eV/Å², before mass weighting.

        raw=True keeps the first-atom anchor of PRB Eq. (50).

        raw excludes the dipole and acoustic corrections. q_direction is a
        reduced approach direction, used at Γ when nac_strain is present.
        """
        q = np.asarray(q, float)
        if q.shape != (3,) or not np.isfinite(q).all():
            raise ValueError("expected one finite reduced wavevector")
        phases = self.cubic.phases(q-np.rint(q)).reshape(self.blocks.shape[:3])
        d = len(self.weights)
        blocks = self.blocks if raw or self._contained is None else self.blocks - self._contained
        matrix = np.einsum("atbij,atb->aibj", blocks, phases).reshape(d,d)
        if raw:
            return matrix
        # Average the two choices of phonon anchor, keeping strain on leg 3.
        matrix = (matrix+matrix.conj().T)/2
        if self._repair:
            matrix += force_constant_matrix(self.cubic.crystal, self._repair, q)
        if self.nac_strain is not None:
            matrix += self.nac_strain.matrix(q, q_direction)
        return matrix

    def derivative(self, q, *, q_direction=None):
        """Mass-weighted dynamical-matrix derivative at fixed reduced q."""
        return self.weights[:,None]*self.force_derivative(q, q_direction=q_direction)*self.weights[None,:]

    def modes(self, q, *, q_direction=None, **tolerances):
        """Mode slopes and Grüneisen parameters at q.

        Parameters
        ----------
        q
            Reduced wavevector, three numbers in units of the reciprocal primitive vectors.
        q_direction
            Reduced approach direction to Γ. Polar crystals only, ignored at other points.
        **tolerances
            Passed to `mode_derivatives`.

        Returns
        -------
        ModeDerivatives
            Frequencies, slopes and Grüneisen parameters.
        """
        D = self.harmonic.dynamical(q, q_direction)
        return mode_derivatives(D, self.derivative(q, q_direction=q_direction), **tolerances)
