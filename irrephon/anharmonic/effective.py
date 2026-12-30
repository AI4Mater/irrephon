"""Second-order irreducible derivatives from displaced supercells, one star of wavevectors at a time."""

from dataclasses import dataclass

import numpy as np

from ..derivatives.order import OrderMesh, groups, occupations
from ..harmonic.model import HarmonicModel
from .thermal_average import _lattice_waves, _supercell


@dataclass
class ForceConstantFit:
    """Harmonic force constants fitted to the forces in displaced supercells.

    Attributes
    ----------
    harmonic
        `HarmonicModel` with the fitted force constants. Use it like any other.
    coefficients
        Second-order irreducible derivatives in eV/Å², in the order of `mesh`.
    errors
        Standard error of each coefficient, from the scatter between the supercells.
    forces
        Fitted forces in eV/Å at zero displacement, shape (atoms, 3). Only
        forces that the symmetry of the crystal allows are fitted.
    residual
        Part of the forces that the fit leaves over, as a ratio of root mean squares.
    condition
        Largest condition number of the least-squares problems.
    mesh
        `OrderMesh` that defines the irreducible derivatives.
    """

    harmonic: HarmonicModel
    coefficients: np.ndarray
    errors: np.ndarray
    forces: np.ndarray
    residual: float
    condition: float
    mesh: OrderMesh


def _representative(orbit, d):
    """Invariant matrices Θ of the representative wavevector, shape (3n, 3n, derivatives)."""
    if len(groups(orbit.indices)) == 2:
        return orbit.basis
    words, norm, _, _ = occupations(d, 2)
    out = np.empty((d, d, orbit.count), complex)
    out[words[:, 0], words[:, 1]] = out[words[:, 1], words[:, 0]] = orbit.basis / norm[:, None]
    return out


def _fold(orbit, u, f):
    """Carry the waves at all wavevectors of a star to its representative.

    There they obey f = -Φ u with one matrix Φ. Returns arrays of shape (wavevectors, samples, 3n).
    """
    waves, forces = [], []
    for key, action in orbit.arms.items():
        a, b = u[:, key[-1]], f[:, key[-1]]
        left, right = (action.model.transforms[action.op][1][q] for q in (action.sources[0], action.sources[-1]))
        if action.reverse:
            a, b = a.conj(), b.conj()
        a, b = a @ right, b @ left.conj()
        # Exchange of q and -q transposes Φ, which is the same as its complex conjugate.
        if action.order == (1, 0):
            a, b = a.conj(), b.conj()
        waves.append(a)
        forces.append(b)
    return np.array(waves), np.array(forces)


def _allowed_forces(model):
    """Orthonormal forces on the atoms of a cell that symmetry allows, one per row."""
    gamma = model.index[0, 0, 0]
    mean = sum(matrices[gamma] for _, matrices in model.transforms).real / len(model.transforms)
    values, vectors = np.linalg.eigh((mean + mean.T) / 2)
    return vectors[:, values > 0.5].T


def _fit_star(orbit, theta, constant, u, f):
    """Least squares for one star.

    `theta` holds the invariant matrices, `constant` the forces allowed at
    zero displacement. Returns the solution, its standard errors, the squared
    residual and the condition number.
    """
    arms, samples, d = u.shape
    count = theta.shape[2]
    unknowns = count + len(constant)
    a, b = u.reshape(-1, d), f.reshape(-1, d)
    if not unknowns:
        return np.empty(0), np.empty(0), np.sum(abs(b) ** 2), 1.0
    # The first factorization replaces all samples by at most 3n + 1 rows. The normal equations would square the condition number.
    q, r = np.linalg.qr(np.column_stack([a, np.ones(len(a))]) if len(constant) else a)
    target = q.conj().T @ b
    rows = -np.tensordot(r[:, :d], theta, axes=(1, 1))
    if len(constant):
        rows = np.concatenate([rows, r[:, d, None, None] * constant.T], axis=2)
    rows = rows.reshape(-1, unknowns)
    rows = np.concatenate([rows.real, rows.imag])
    triangle = np.linalg.qr(np.column_stack([rows, np.concatenate([target.real.ravel(), target.imag.ravel()])]), mode="r")
    triangle, right = triangle[:unknowns, :unknowns], triangle[:unknowns, unknowns]
    singular = np.linalg.svd(triangle, compute_uv=False)
    rank = np.count_nonzero(singular > 1e-10 * singular[0])
    if rank < unknowns:
        point = ", ".join(f"{x:.4g}" for x in orbit.points[0])
        raise ValueError(f"{samples} displaced supercells determine only {rank} of {unknowns} irreducible derivatives at q = ({point})")
    x = np.linalg.solve(triangle, right)
    rest = b + a @ (theta @ x[:count]).T - x[count:] @ constant
    # Gradient of the squared residual for each supercell. Its scatter gives
    # the errors, also if the residuals of one supercell are correlated.
    pull = np.einsum("asi,ask->sik", rest.reshape(u.shape), u.conj(), optimize=True)
    scores = -(pull.reshape(samples, -1) @ theta.conj().reshape(-1, count)).real
    scores = np.column_stack([scores, rest.reshape(u.shape).sum(axis=0).real @ constant.T])
    equations = arms * samples * d * (1 if len(groups(orbit.indices)) == 1 else 2)
    spread = np.linalg.solve(triangle, np.linalg.solve(triangle.T, scores.T))
    if samples > 1 and equations > unknowns:
        errors = np.linalg.norm(spread, axis=1) * np.sqrt(samples / (samples - 1) * equations / (equations - unknowns))
    else:
        errors = np.full(unknowns, np.inf)
    return x, errors, np.sum(abs(rest) ** 2), singular[0] / singular[-1]


def fit_force_constants(crystal, supercell, displacements, forces, *, born=None, dielectric=None, symprec=1e-5):
    r"""Harmonic force constants that describe the forces in displaced supercells best.

    The unknowns are the second-order irreducible derivatives of the
    supercell, without a cutoff radius. With the displacements of a crystal at
    a temperature the result is the effective force constants of that
    temperature, as in the temperature-dependent effective potential (TDEP).

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`, with the average positions of the atoms.
    supercell
        Integer 3×3 matrix or three divisions.
    displacements
        Displacements in Å from the positions of `crystal`, with shape
        (samples, cells, atoms, 3). The cells follow `cells_in_supercell`.
    forces
        Forces in eV/Å in the same layout.
    born, dielectric
        Born charges in e, shape (atoms, 3, 3), and dielectric tensor of a
        polar crystal. They improve the values between the wavevectors of the
        supercell and do not change the fit.
    symprec
        Symmetry tolerance in Å.

    Returns
    -------
    ForceConstantFit
        Harmonic model, irreducible derivatives with standard errors, and residual.

    Notes
    -----
    The fit is ordinary least squares,

    .. math:: \min_{d,\,f_0}\ \sum \left| f - f_0 + \Phi\,u \right|^2, \qquad \Phi = \sum_i d_i\,\Theta_i ,

    with the irreducible derivatives d, their invariant matrices Θ and the
    forces :math:`f_0` at zero displacement. In terms of the waves
    :math:`u(\mathbf q)` and :math:`f(\mathbf q)` of a supercell the forces at one
    wavevector depend only on the displacements at the same wavevector,

    .. math:: f(\mathbf q) = -\Phi(\mathbf q)\,u(\mathbf q) .

    Symmetry relates the wavevectors of a star, so each star is a separate
    problem with its own irreducible derivatives. All problems together have
    the same solution as one problem with all force components.

    Examples
    --------
    >>> import numpy as np
    >>> from irrephon import Crystal, fit_force_constants
    >>> chain = Crystal(np.diag([3.0, 9.0, 9.0]), ["C"], [[0, 0, 0]], [12.0])
    >>> u = np.random.default_rng(0).normal(scale=0.05, size=(5, 4, 1, 3))
    >>> f = 2 * (np.roll(u, 1, axis=1) + np.roll(u, -1, axis=1) - 2 * u)  # springs of 2 eV/Å²
    >>> fit = fit_force_constants(chain, [4, 1, 1], u, f)
    >>> fit.harmonic.force_constants([0.5, 0, 0])[0, 0].real.round(6)
    np.float64(8.0)
    """
    supercell = _supercell(supercell)
    if (born is None) != (dielectric is None):
        raise ValueError("give both Born charges and the dielectric tensor, or neither")
    shape = (abs(round(np.linalg.det(supercell))), crystal.n_atoms, 3)
    u, f = np.asarray(displacements, float), np.asarray(forces, float)
    if u.shape[1:] != shape or f.shape != u.shape or not len(u) or not (np.isfinite(u).all() and np.isfinite(f).all()):
        raise ValueError(f"finite displacements and forces must have the shape (samples, {shape[0]}, {shape[1]}, 3)")
    # A numerical total force has no counterpart in the model.
    f = f - f.mean(axis=(1, 2), keepdims=True)
    norm = np.sum(f**2)
    if not norm:
        raise ValueError("all forces are zero")
    mesh = OrderMesh(crystal, supercell, 2, symprec)
    points, phases = _lattice_waves(supercell)
    assert np.array_equal(points, mesh.points)
    waves, pulls = (np.einsum("rq,srj->sqj", phases.conj(), x.reshape(len(u), shape[0], -1), optimize=True) for x in (u, f))
    gamma = mesh.index[0, 0, 0]
    allowed = _allowed_forces(mesh)
    coefficients, errors = np.empty(mesh.count), np.empty(mesh.count)
    first, left, condition = np.zeros((crystal.n_atoms, 3)), 0.0, 1.0
    for orbit in mesh.orbits:
        theta = _representative(orbit, mesh.dim)
        constant = allowed if orbit.indices == (gamma, gamma) else allowed[:0]
        x, error, rest, number = _fit_star(orbit, theta, constant, *_fold(orbit, waves, pulls))
        part = mesh.slices[orbit.indices]
        coefficients[part], errors[part] = x[: orbit.count], error[: orbit.count]
        if len(constant):
            first = (x[orbit.count :] @ constant).reshape(-1, 3) / np.sqrt(shape[0])
        # The star holds one of q and -q, both have the same residual.
        left += rest * len(set(orbit.indices))
        condition = max(condition, number)
    pairs = mesh.pairs(coefficients)
    model = HarmonicModel(crystal, pairs) if born is None else HarmonicModel.from_full(crystal, pairs, supercell, born, dielectric)
    return ForceConstantFit(model, coefficients, errors, first, float(np.sqrt(left / norm)), float(condition), mesh)
