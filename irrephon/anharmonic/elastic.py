"""Elastic energy as a symmetry-invariant polynomial of the strain (PRB 106, 014314, section II)."""

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np

from ..symmetry.mechanical import cartesian_rotation
from ..symmetry.operations import space_group_operations
from ..symmetry.structure import Crystal

GPA = 160.2176634  # GPa in one eV/Å³

# Orthonormal symmetric matrices in Voigt order xx, yy, zz, yz, xz, xy.
_PLANES = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
STRAINS = np.zeros((6, 3, 3))
for _i, (_a, _b) in enumerate(_PLANES):
    STRAINS[_i, _a, _b] = STRAINS[_i, _b, _a] = 1.0 if _a == _b else np.sqrt(0.5)
_VOIGT = np.array([1, 1, 1, np.sqrt(0.5), np.sqrt(0.5), np.sqrt(0.5)])


def components(tensors):
    """Six components of symmetric 3×3 tensors on the orthonormal `STRAINS`."""
    return np.einsum("iab,...ab->...i", STRAINS, tensors)


def tensor(values):
    """Symmetric 3×3 tensors from six components."""
    return np.einsum("...i,iab->...ab", values, STRAINS)


def biot_strain(reference, crystal, tolerance=1e-6):
    """Symmetric ε with lattice (1 + ε)A, for a strained cell without rotation."""
    if list(reference.species) != list(crystal.species):
        raise ValueError("the strained cell has other atoms than the reference")
    strain = crystal.lattice @ np.linalg.inv(reference.lattice) - np.eye(3)
    if np.max(abs(strain - strain.T)) > tolerance:
        raise ValueError("the strained lattice is rotated against the reference")
    return (strain + strain.T) / 2


def deformed_crystal(crystal, strain):
    """Cell with lattice (1 + ε)A and unchanged reduced coordinates."""
    strain = _strain(strain)
    return Crystal((np.eye(3) + strain) @ crystal.lattice, crystal.species, crystal.frac, crystal.masses)


def _strain(strain):
    strain = np.asarray(strain, float)
    if strain.shape != (3, 3) or not np.isfinite(strain).all() or not np.allclose(strain, strain.T, atol=1e-10, rtol=0):
        raise ValueError("expected a finite symmetric 3×3 strain")
    if np.linalg.eigvalsh(strain)[0] <= -1:
        raise ValueError("the strain collapses the cell")
    return strain


def _powers(dimension, degree):
    """Exponents of all monomials of one degree."""
    rows = [p for p in product(range(degree + 1), repeat=dimension) if sum(p) == degree]
    return np.array(rows[::-1], int).reshape(-1, dimension)


def _monomials(y, powers):
    return np.prod(y[:, None, :] ** powers, axis=2)


def _gradients(y, powers):
    """Derivatives of each monomial, shape (points, monomials, dimension)."""
    out = np.empty((len(y), *powers.shape))
    for i in range(powers.shape[1]):
        lower = powers.copy()
        lower[:, i] = np.maximum(lower[:, i] - 1, 0)
        out[:, :, i] = powers[:, i] * _monomials(y, lower)
    return out


def _curvatures(y, powers):
    out = np.empty((len(y), *powers.shape, powers.shape[1]))
    for i in range(powers.shape[1]):
        lower = powers.copy()
        lower[:, i] = np.maximum(lower[:, i] - 1, 0)
        out[:, :, i] = powers[:, i, None] * _gradients(y, lower)
    return out


class StrainInvariants:
    """Polynomials of the strain that every point-group operation leaves unchanged.

    The number of invariants of degree N is the number of irreducible strain
    derivatives of the energy at order N. A cubic crystal has 1, 3, 6 and 11 at orders 1 to 4.

    Parameters
    ----------
    crystal
        Unstrained primitive cell.
    order
        Highest degree.
    symmetric
        Keep only strains that preserve all symmetry, enough for thermal expansion.

    Attributes
    ----------
    counts
        Number of invariants of each degree, starting with the constant.
    directions
        Orthonormal basis of the allowed strains, shape (6, dimension).
    """

    def __init__(self, crystal, order, symmetric=False):
        if not isinstance(order, (int, np.integer)) or order < 1:
            raise ValueError("expected a positive polynomial order")
        rotations = {
            op.rotation.tobytes(): cartesian_rotation(crystal, op) for op in space_group_operations(crystal)
        }
        # Matrices on the six components of R ε Rᵀ.
        actions = np.array([components(np.einsum("ab,ibc,dc->iad", r, STRAINS, r)).T for r in rotations.values()])
        self.crystal, self.order, self.symmetric = crystal, int(order), bool(symmetric)
        self.actions = actions
        self.directions = np.eye(6)
        if symmetric:
            values, vectors = np.linalg.eigh(actions.mean(axis=0))
            self.directions = vectors[:, values > 0.5]
            actions = self.actions = np.eye(self.directions.shape[1])[None]
        dimension = self.directions.shape[1]
        rng = np.random.default_rng(0)
        self.powers, self.vectors, self.counts = [], [], []
        for degree in range(self.order + 1):
            powers = _powers(dimension, degree)
            points = rng.normal(size=(2 * len(powers) + 5, dimension))
            pseudoinverse = np.linalg.pinv(_monomials(points, powers))
            projector = np.mean([pseudoinverse @ _monomials(points @ a.T, powers) for a in actions], axis=0)
            u, sv, _ = np.linalg.svd(projector)
            self.powers.append(powers)
            self.vectors.append(u[:, sv > 0.5])
            self.counts.append(self.vectors[-1].shape[1])

    def coordinates(self, strain):
        """Coordinates of 3×3 strains, or an error if they leave the allowed space."""
        full = np.atleast_2d(components(np.asarray(strain, float)))
        y = full @ self.directions
        if np.max(abs(y @ self.directions.T - full), initial=0) > 1e-6:
            raise ValueError("this strain lowers the symmetry, which symmetric=True excludes")
        return y

    def rows(self, y, derivative=0, degrees=None):
        """Values, gradients or curvatures of all invariants at the coordinates y."""
        table = (_monomials, _gradients, _curvatures)[derivative]
        degrees = range(self.order + 1) if degrees is None else degrees
        return np.concatenate(
            [np.moveaxis(np.tensordot(table(y, self.powers[n]), self.vectors[n], (1, 0)), -1, 1) for n in degrees], axis=1
        )


def design_strains(crystal, order=4, amplitudes=(0.02, 0.04), *, source="stress", symmetric=False):
    """Fewest strain directions whose energies or stresses fix all irreducible strain derivatives.

    Each direction is used at every amplitude with both signs. A stress gives
    six numbers and an energy one, so stresses need fewer cells. High-symmetry
    directions are preferred. With source="phonons" the strains determine all
    strain derivatives of the harmonic force constants, for `StrainExpansion`.

    Parameters
    ----------
    crystal
        Relaxed primitive cell.
    order
        Highest order of the elastic energy.
    amplitudes
        Positive norms of the strain tensors.
    source
        "stress", "energy" or "phonons".
    symmetric
        Only strains that preserve all symmetry.

    Returns
    -------
    list of ndarray
        Symmetric 3×3 strains ε of the cells (1 + ε)A, the unstrained cell first.
    """
    h = np.unique(np.asarray(amplitudes, float))
    if not len(h) or not np.isfinite(h).all() or h[0] <= 0:
        raise ValueError("expected positive strain amplitudes")
    if source not in ("stress", "energy", "phonons"):
        raise ValueError("source must be 'stress', 'energy' or 'phonons'")
    # Odd and even orders separate by sign, and each needs as many amplitudes as terms.
    needed = (order + 1) // 2
    if len(h) < needed:
        raise ValueError(f"order {order} needs {needed} amplitudes")
    space = StrainInvariants(crystal, order, symmetric)
    dimension = space.directions.shape[1]
    axes = np.eye(dimension)
    candidates = [*axes]
    if not symmetric:
        candidates.append(np.array([1.0, 1, 1, 0, 0, 0]))
        candidates.append(np.array([0, 0, 0, 1.0, 1, 1]))
    candidates += [axes[i] + s * axes[j] for i, j in combinations(range(dimension), 2) for s in (1, -1)]
    candidates += list(np.random.default_rng(0).normal(size=(8 * max(space.counts), dimension)))
    candidates = np.array([c / np.linalg.norm(c) for c in candidates])
    if source == "phonons":
        # A matrix can change under a rotation, so the rotated strains count as
        # new samples and must determine every polynomial.
        images = np.einsum("gij,cj->cgi", space.actions, candidates)
        tables = [np.array([_monomials(y, space.powers[n]) for y in images]) for n in range(1, order + 1)]
        targets = [len(p) for p in space.powers[1:]]
    else:
        tables = [space.rows(candidates, int(source == "stress"), [n]) for n in range(1, order + 1)]
        tables = [np.moveaxis(t.reshape(len(t), t.shape[1], -1), 1, 2) for t in tables]
        targets = space.counts[1:]
    sizes = [len(space_group_operations(deformed_crystal(crystal, tensor(space.directions @ c * h[-1])))) for c in candidates]
    chosen, ranks = [], [0] * order
    while ranks != targets:
        best = None
        for i in range(len(candidates)):
            if i in chosen:
                continue
            new = [np.linalg.matrix_rank(np.vstack(t[[*chosen, i]]), tol=1e-3) for t in tables]
            score = (sum(new), sizes[i])
            if best is None or score > best[0]:
                best = (score, i, new)
        if best is None or best[2] == ranks:
            raise RuntimeError("no strain directions determine all invariants")
        chosen.append(best[1])
        ranks = best[2]
    out = [np.zeros((3, 3))]
    out += [tensor(space.directions @ candidates[i] * s * x) for i in chosen for x in h for s in (1, -1)]
    return out


def _balance(u, matrix):
    """Solve UX + XU = M for symmetric positive U."""
    values, axes = np.linalg.eigh(u)
    inner = axes.T @ matrix @ axes / (values[:, None] + values)
    return axes @ inner @ axes.T


def cauchy_stress(gradient, strain, volume):
    """True stress in eV/Å³ from dF/dε (six components) at strain ε of a cell with this volume at rest."""
    u = np.eye(3) + strain
    values, axes = np.linalg.eigh(u)
    inverse = 1 / values
    inner = axes.T @ tensor(gradient) @ axes * 2 / (inverse[:, None] + inverse)
    return axes @ inner @ axes.T / (volume * np.linalg.det(u))


def _work(stress, strain, volume):
    """dF/dε that balances this true stress."""
    u = np.eye(3) + strain
    product_ = stress @ np.linalg.inv(u)
    return components((product_ + product_.T) / 2) * volume * np.linalg.det(u)


def _work_slope(stress, strain, volume):
    """Derivative of `_work` with respect to the six strain components, at fixed stress."""
    inverse = np.linalg.inv(np.eye(3) + strain)
    base = _work(stress, strain, volume)
    cell = volume * np.linalg.det(np.eye(3) + strain)
    out = np.empty((6, 6))
    for j, direction in enumerate(STRAINS):
        change = -stress @ inverse @ direction @ inverse
        out[:, j] = np.trace(inverse @ direction) * base + cell * components((change + change.T) / 2)
    return out


def lagrangian_maps(strain):
    """First and second derivatives of ε with respect to a Lagrangian strain from the current cell."""
    u = np.eye(3) + strain
    first = np.array([_balance(u, 2 * u @ x @ u) for x in STRAINS])
    second = np.array([[_balance(u, -(a @ b + b @ a)) for b in first] for a in first])
    return components(first), components(second)


def elastic_tensor(gradient, curvature, strain, volume):
    """Second derivative of the energy by the Lagrangian strain, per volume, in Voigt notation and eV/Å³."""
    first, second = lagrangian_maps(strain)
    c = first @ curvature @ first.T + second @ gradient
    return c * np.outer(_VOIGT, _VOIGT) / (volume * np.linalg.det(np.eye(3) + strain))


def cartesian_elastic(c):
    """Fourth-rank tensor from a Voigt matrix."""
    index = np.empty((3, 3), int)
    for i, (a, b) in enumerate(_PLANES):
        index[a, b] = index[b, a] = i
    return c[index[:, :, None, None], index[None, None]]


def stress_strain_tensor(c, stress):
    """Change of the true stress with strain (PRB 106, 014314, equation 40). Equals `c` at zero stress."""
    eye, full = np.eye(3), cartesian_elastic(c)
    terms = [np.einsum(k, stress, eye) for k in ("ac,bd->abcd", "ad,bc->abcd", "bc,ad->abcd", "bd,ac->abcd")]
    full = full + sum(terms) / 2 - np.einsum("ab,cd->abcd", stress, eye)
    return np.array([[full[i][j] for j in _PLANES] for i in _PLANES])


def sound_velocities(c, stress, density, direction):
    """Speeds and polarizations of elastic waves (PRB 106, 014314, equations 41 to 43).

    Parameters
    ----------
    c
        Elastic constants in GPa, a 6×6 Voigt matrix.
    stress
        True stress in GPa, positive under tension.
    density
        Mass density in g/cm³.
    direction
        Cartesian direction of propagation.

    Returns
    -------
    tuple
        Three speeds in m/s, ascending, and polarizations as columns.
    """
    n = np.asarray(direction, float)
    if n.shape != (3,) or not np.isfinite(n).all() or not n.any():
        raise ValueError("expected a Cartesian direction")
    n = n / np.linalg.norm(n)
    matrix = np.einsum("agbd,g,d->ab", cartesian_elastic(c), n, n) + (n @ stress @ n) * np.eye(3)
    values, vectors = np.linalg.eigh(matrix)
    if values[0] < 0:
        raise ValueError("an elastic wave in this direction is unstable")
    return np.sqrt(values * 1e6 / density), vectors


@dataclass
class StrainEnergy:
    """Static energy of a crystal as a polynomial of the strain ε in the cell (1 + ε)A.

    Attributes
    ----------
    invariants
        `StrainInvariants` of the polynomial.
    coefficients
        One coefficient in eV for each invariant.
    residual
        Relative misfit of the energies or stresses.
    condition
        Condition number of the scaled fit.
    extent
        Largest norm of the fitted strains.
    """

    invariants: StrainInvariants
    coefficients: np.ndarray
    residual: float
    condition: float
    extent: float

    def expand(self, strain):
        """Energy in eV with its first and second derivatives by the six strain components."""
        y, b = self.invariants.coordinates(strain), self.invariants.directions
        value, slope, curve = (np.tensordot(self.invariants.rows(y, k)[0], self.coefficients, (0, 0)) for k in range(3))
        return float(value), b @ slope, b @ curve @ b.T

    def derivative(self, *strains):
        """Derivative of the energy at zero strain along up to four symmetric tensors, in eV.

        With symmetry-adapted strains these are the irreducible strain
        derivatives of PRB 106, 014314. Its diagonal strains have norm 1 and
        its shear strains have 1/2 off the diagonal.
        """
        order = len(strains)
        if not 1 <= order <= self.invariants.order:
            raise ValueError(f"expected 1 to {self.invariants.order} strain tensors")
        total = 0.0
        start = sum(self.invariants.counts[:order])
        x = self.coefficients[start : start + self.invariants.counts[order]]
        y = np.concatenate([self.invariants.coordinates(s) for s in strains])
        # Polarization of a homogeneous polynomial.
        for signs in product((0, 1), repeat=order):
            total += (-1) ** (order - sum(signs)) * (self.invariants.rows(np.array([signs @ y]), 0, [order])[0] @ x)
        return float(total)

    def stress(self, strain=None):
        """True stress in GPa, positive under tension."""
        strain = np.zeros((3, 3)) if strain is None else _strain(strain)
        return GPA * cauchy_stress(self.expand(strain)[1], strain, abs(np.linalg.det(self.invariants.crystal.lattice)))

    def elastic_constants(self, strain=None):
        """Static elastic constants of the strained cell in GPa, a 6×6 Voigt matrix."""
        if self.invariants.symmetric:
            raise ValueError("elastic constants need strains that lower the symmetry")
        strain = np.zeros((3, 3)) if strain is None else _strain(strain)
        _, slope, curve = self.expand(strain)
        return GPA * elastic_tensor(slope, curve, strain, abs(np.linalg.det(self.invariants.crystal.lattice)))


def fit_invariants(invariants, strains, values, derivative=0, weights=None):
    """Least-squares coefficients for one or several right-hand sides, with residual and condition number.

    Energies can have one weight for each strain, the inverse of its error.
    """
    y = invariants.coordinates(np.asarray(strains, float))
    scale = max(np.max(np.linalg.norm(y, axis=1), initial=0), 1e-12)
    rows = np.moveaxis(invariants.rows(y / scale, derivative), 1, -1).reshape(-1, sum(invariants.counts))
    degree = np.repeat(np.arange(invariants.order + 1), invariants.counts)
    used = np.ones(rows.shape[1], bool) if not derivative else degree > 0
    values = np.asarray(values, float).reshape(len(rows), -1)
    sv = np.linalg.svd(rows[:, used], compute_uv=False)
    if len(sv) < used.sum() or sv[-1] < 1e-8 * sv[0]:
        raise ValueError(f"these strains do not determine all {used.sum()} invariants, see design_strains")
    x = np.zeros((rows.shape[1], values.shape[1]))
    weights = np.ones(len(rows)) if weights is None else np.asarray(weights) / np.max(weights)
    x[used], _, rank, _ = np.linalg.lstsq(weights[:, None] * rows[:, used], weights[:, None] * values, rcond=1e-10)
    if rank < used.sum():
        raise ValueError("the errors differ too much between the strains to determine all invariants")
    spread = values - np.average(values, axis=0, weights=weights**2) if not derivative else values
    residual = np.linalg.norm(weights[:, None] * (values - rows @ x)) / max(np.linalg.norm(weights[:, None] * spread), 1e-300)
    return x * (scale ** (derivative - degree))[:, None], residual, sv[0] / sv[-1]


def fit_strain_energy(crystal, strains, *, energies=None, stresses=None, order=4, symmetric=False):
    """Fit the elastic energy to energies or stresses of strained cells.

    Relax the atoms in every strained cell for the elastic constants of a real
    crystal. With clamped atoms the result is the clamped-ion energy.

    Parameters
    ----------
    crystal
        Unstrained primitive cell.
    strains
        Symmetric 3×3 strains ε of the cells (1 + ε)A, for example from `design_strains`.
    energies
        Energies per primitive cell in eV.
    stresses
        True (Cauchy) stresses in GPa, positive under tension. Give either
        energies or stresses.
    order
        Highest order in the strain.
    symmetric
        Restrict the fit to strains that preserve all symmetry.

    Returns
    -------
    StrainEnergy
        The fitted polynomial. From stresses its constant is zero.
    """
    if (energies is None) == (stresses is None):
        raise ValueError("give either energies or stresses")
    strains = np.array([_strain(s) for s in strains])
    invariants = StrainInvariants(crystal, order, symmetric)
    if energies is not None:
        data, derivative = np.asarray(energies, float), 0
        if data.shape != (len(strains),) or not np.isfinite(data).all():
            raise ValueError("expected one finite energy for each strain")
    else:
        stresses, derivative = np.asarray(stresses, float), 1
        if stresses.shape != strains.shape or not np.isfinite(stresses).all():
            raise ValueError("expected one finite 3×3 stress for each strain")
        volume = abs(np.linalg.det(crystal.lattice))
        data = np.array([_work(s / GPA, e, volume) for s, e in zip(stresses, strains, strict=True)]) @ invariants.directions
    x, residual, condition = fit_invariants(invariants, strains, data, derivative)
    extent = float(np.max(np.linalg.norm(strains, axis=(1, 2)), initial=0))
    return StrainEnergy(invariants, x[:, 0], float(residual), float(condition), extent)
