"""Gonze nonanalytic correction, and the LO–TO split it produces at Γ.

The sum is the reciprocal Ewald term of Gonze and Lee, as in Fu's thesis
§3.3.2 and in phonopy before version 4.16. The real-space Ewald sum, which
phonopy includes since 4.16, is left out. It is short ranged, so it stays in
the interpolated remainder, and it vanishes as `n_g` grows. Shells are the reciprocal
lattice vectors with `|q + G|` inside a fixed sphere, so the sum is periodic
and C(-q) = C(q)*. The phase is exp(2π i K · (r_κ − r_κ')), K = q + G, in
this package's cell-phase convention.

`born[κ, α', α]` is phonopy's layout: (Z q)_α = Σ_α' q_α' born[κ, α', α].
"""

from __future__ import annotations

import warnings

import numpy as np

from ..symmetry.operations import clean_wavevector, is_gamma, unit_direction
from ..symmetry.structure import Crystal
from .dynamical import Pair
from .interpolate import mesh_points, pairs_from_mesh

# Phonopy's VASP default: Hartree [eV] times the Bohr radius [Å].
NAC_FACTOR_VASP = 0.529177207423948 * 27.211398230887998
_SHELL_TOLERANCE = 1e-5
_NEUTRAL_TOLERANCE = 1e-4
_TENSOR_TOLERANCE = 1e-4
# Ordinary DFT noise is a few hundredths of an electron. A larger change
# means the charges were not those of this atom order.
_CHARGE_WARN = 0.05
_CHARGE_RAISE = 0.3


def prepare_tensors(crystal, born, dielectric, *, symprec=1e-5, symmetrize_tensors=False):
    """Return validated Born charges, dielectric and edits relative to the raw inputs."""
    born = np.asarray(born, dtype=float)
    dielectric = np.asarray(dielectric, dtype=float)
    if born.shape != (crystal.n_atoms, 3, 3):
        raise ValueError("born charges must have shape (n_atoms, 3, 3)")
    if dielectric.shape != (3, 3):
        raise ValueError("dielectric must have shape (3, 3)")
    if not np.isfinite(born).all() or not np.isfinite(dielectric).all():
        raise ValueError("nonfinite Born charges or dielectric tensor")
    input_born, input_dielectric = born, dielectric
    if symmetrize_tensors:
        born, dielectric, adjustment = _symmetrize_tensors(crystal, born, dielectric, symprec)
    else:
        antisym = 0.5 * (dielectric - dielectric.T)
        if np.linalg.norm(antisym) > 1e-8:
            raise ValueError("dielectric tensor is not symmetric")
        dielectric = 0.5 * (dielectric + dielectric.T)
        total = born.sum(axis=0)
        if np.linalg.norm(total) > _NEUTRAL_TOLERANCE:
            raise ValueError(f"Born charges are not neutral: sum is {np.array2string(total, precision=4)}")
        born = born - total / crystal.n_atoms
        _require_tensor_symmetry(crystal, born, dielectric, symprec)
        adjustment = _tensor_adjustment(input_born, input_dielectric, born, dielectric)
    if symmetrize_tensors:
        change = adjustment["born"]
        if change > _CHARGE_RAISE:
            raise ValueError(
                f"symmetrize_tensors changed a Born charge by {change:.3f} e; "
                "the charges do not match this atom order"
            )
        if change > _CHARGE_WARN:
            warnings.warn(
                f"symmetrize_tensors changed a Born charge by {change:.3f} e",
                stacklevel=2,
            )
        mean_diagonal = float(np.trace(input_dielectric)) / 3
        if mean_diagonal <= 0:
            raise ValueError("dielectric tensor must have a positive mean diagonal")
        relative = adjustment["dielectric"] / mean_diagonal
        message = f"symmetrize_tensors changed a dielectric component by {relative:.2%} of the mean diagonal"
        if relative > 0.10:
            raise ValueError(message)
        if relative > 0.02:
            warnings.warn(message, stacklevel=2)
    return born, dielectric, adjustment


class NonanalyticCorrection:
    """Un-mass-weighted Gonze dipole C̃^DD(q), in eV/Å².

    At an exact reciprocal-lattice vector the singular shell is `q_direction`.
    Without a direction that shell is omitted. A smaller nonzero shell keeps
    the longitudinal term by using its own direction. Eq. (3.10) removes the
    Γ atom sum from each on-site block. Born charges must be neutral and
    invariant under the space group, and so must the dielectric tensor.

    `n_g` is the approximate number of reciprocal vectors in the sum. A larger
    value narrows the omitted real-space part. The part that reaches beyond the
    supercell is an interpolation error. At the default it is negligible for
    4×4×4 supercells of rocksalt or fluorite. For supercells only a few Å wide
    use 3000 or more.
    """

    def __init__(
        self,
        crystal: Crystal,
        born: np.ndarray,
        dielectric: np.ndarray,
        nac_factor: float = NAC_FACTOR_VASP,
        n_g: int = 300,
        symprec: float = 1e-5,
        symmetrize_tensors: bool = False,
    ) -> None:
        if n_g < 1:
            raise ValueError("n_g must be positive")
        born, dielectric, self.adjustment = prepare_tensors(
            crystal, born, dielectric, symprec=symprec, symmetrize_tensors=symmetrize_tensors)
        self.crystal = crystal
        self._born = born
        self._dielectric = dielectric
        volume = abs(float(np.linalg.det(crystal.lattice)))
        # nac_factor is the unit conversion. The Ewald prefactor multiplies by 4π/Ω.
        self._nac_factor = float(nac_factor) * 4.0 * np.pi / volume
        self._reciprocal = np.linalg.inv(crystal.lattice.T)
        self._positions = crystal.cartesian
        self._cutoff = (3.0 * n_g / (4.0 * np.pi) / volume) ** (1.0 / 3.0)
        width = self._cutoff**2 * float(np.trace(dielectric)) / 3.0
        self._lambda = float(np.sqrt(-width / 4.0 / np.log(1e-10)))
        self._gaussian = 4.0 * self._lambda**2
        self._dd = self._gamma_subtraction()
        self._symprec = symprec
        self._options = dict(nac_factor=float(nac_factor), n_g=n_g, symprec=symprec)
        self._shift_pairs = _covariant_shift_pairs(crystal, self._assemble(np.zeros(3), None), symprec)

    def matrix(self, q: np.ndarray, q_direction: np.ndarray | None = None) -> np.ndarray:
        """C̃^DD(q), shape (3 n, 3 n)."""
        q = clean_wavevector(q)
        direction = None
        if q_direction is not None and is_gamma(q):
            direction = self._reciprocal @ unit_direction(q_direction)
        assembled = self._assemble(q, direction)
        if self._shift_pairs:
            from .dynamical import force_constant_matrix

            assembled = assembled + force_constant_matrix(self.crystal, self._shift_pairs, q)
        return 0.5 * (assembled + assembled.conj().T)

    def _assemble(self, q: np.ndarray, direction: np.ndarray | None) -> np.ndarray:
        bare = self._bare(q, direction)
        for atom in range(self.crystal.n_atoms):
            bare[atom, :, atom, :] -= self._dd[atom]
        flat = (self._nac_factor * bare).reshape(3 * self.crystal.n_atoms, 3 * self.crystal.n_atoms)
        return 0.5 * (flat + flat.conj().T)

    def check_symmetry(self, operations, *, symprec: float = 1e-5) -> None:
        """Raise unless the tensors are invariant under these operations.

        The constructor checks the operations found with its own `symprec`. A
        looser tolerance elsewhere can add operations that the tensors lack.
        Atoms must map onto atoms within the larger of the two tolerances, in Å.
        """
        symprec = max(symprec, self._symprec)
        _require_tensor_symmetry(self.crystal, self._born, self._dielectric, symprec, operations)

    def translation_residual(self, q_direction: np.ndarray | None = None) -> float:
        """Norm of Σ_κ' C̃(Γ) on uniform translations, with and without a direction."""
        residual = _row_sum_norm(self.matrix(np.zeros(3)))
        if q_direction is not None:
            residual = max(residual, _row_sum_norm(self.matrix(np.zeros(3), q_direction)))
        return residual

    def remove_from_pairs(self, pairs: list[Pair], supercell: np.ndarray) -> list[Pair]:
        """Subtract the mesh interpolation of C̃ from full force constants.

        `supercell` columns are primitive-cell vectors. The dipole is evaluated
        at each commensurate q with the Γ shell omitted. Adding `matrix` back
        at a mesh point restores Φ, except at Γ when a direction is supplied.
        """
        supercell = np.asarray(supercell, dtype=int)
        points = mesh_points(supercell.astype(float))
        blocks = [self.matrix(q) for q in points]
        dipole_pairs = pairs_from_mesh(self.crystal, supercell, blocks, points)
        return _subtract_pairs(pairs, dipole_pairs)

    def _bare(self, q: np.ndarray, direction: np.ndarray | None) -> np.ndarray:
        wavevectors = _wavevectors(q, self._reciprocal, self.crystal.lattice, self._cutoff)
        kernels = _kernels(wavevectors, self._dielectric, self._gaussian, direction)
        projection = wavevectors @ self._positions.T
        phase = np.exp(2j * np.pi * projection)
        pair = phase[:, :, None] * np.conj(phase[:, None, :])
        raw = np.einsum("gab,gij->iajb", kernels, pair)
        return np.einsum("imk,imjn,jnl->ikjl", self._born, raw, self._born)

    def gradient(self, q: np.ndarray) -> np.ndarray:
        """dC̃^DD/dK for Cartesian K in cycles/Å, shape (3, 3n, 3n).

        The on-site subtraction is constant. The Gaussian is about 1e-10 at the
        cutoff sphere, whose motion is neglected. At Γ the singular shell is
        omitted, as in `matrix` without a direction.
        """
        q = clean_wavevector(q)
        waves = _wavevectors(q, self._reciprocal, self.crystal.lattice, self._cutoff)
        waves = waves[np.linalg.norm(waves, axis=1) > 0]
        metric = waves @ self._dielectric
        form = np.sum(metric * waves, axis=1)
        if np.any(np.abs(form) < 1e-18):
            raise ValueError("dielectric quadratic form vanishes on a reciprocal shell")
        radial = np.exp(-form / self._gaussian) / form
        slope = -2 * metric * (radial * (1 / form + 1 / self._gaussian))[:, None]
        phase = np.exp(2j * np.pi * (waves @ self._positions.T))
        # Z_i^T K carries the atom phase. Differentiate each factor of the rank-one kernel.
        left = np.einsum("ga,iam,gi->gim", waves, self._born, phase)
        dleft = np.einsum("icm,gi->gcim", self._born, phase) + 2j * np.pi * np.einsum(
            "ic,gim->gcim", self._positions, left
        )
        half = np.einsum("g,gcim,gjn->cimjn", radial, dleft, left.conj(), optimize=True)
        n = 3 * self.crystal.n_atoms
        half = half.reshape(3, n, n)
        flat = np.einsum("gc,gim,gjn->cimjn", slope, left, left.conj(), optimize=True).reshape(3, n, n)
        flat = self._nac_factor * (flat + half + half.conj().swapaxes(1, 2))
        for pair in self._shift_pairs:
            block = 2j * np.pi * np.exp(2j * np.pi * (q @ pair.cell)) * np.asarray(pair.phi)
            r = self.crystal.lattice @ pair.cell
            i, j = 3 * pair.kappa, 3 * pair.kappa_prime
            flat[:, i : i + 3, j : j + 3] += r[:, None, None] * block
        return (flat + flat.conj().swapaxes(1, 2)) / 2

    def _gamma_subtraction(self) -> np.ndarray:
        """Exact Σ_κ'' Ĉ(Γ), before 4π/Ω. Not symmetrized: that breaks the row sum."""
        return self._bare(np.zeros(3), None).sum(axis=2)


class NacStrainDerivative:
    """Central strain difference of C̃^DD at fixed reduced q, in eV/Å².

    `minus` and `plus` are corrections for cells strained by ∓step, with the
    Born charges and dielectric tensor of each cell. The coordinate is the
    log length, area or volume of `StrainResponse`. Reduced atomic positions
    differ between the cells when the atoms relax with the strain.
    """

    def __init__(self, minus: NonanalyticCorrection, plus: NonanalyticCorrection, step: float) -> None:
        if not np.isfinite(step) or step <= 0:
            raise ValueError("expected a positive strain step")
        a, b = minus.crystal, plus.crystal
        if list(a.species) != list(b.species) or a.frac.shape != b.frac.shape:
            raise ValueError("strained corrections need the same atoms")
        # The phase of C̃ follows the stored coordinates. An atom wrapped in one
        # cell only would add a jump divided by the step.
        moved = b.frac - a.frac
        if np.any(np.abs(moved - moved[0]) > 0.5):
            raise ValueError("an atom is wrapped across a cell face, build both cells with relaxed_crystal")
        self.minus, self.plus, self.step = minus, plus, float(step)

    def matrix(self, q: np.ndarray, q_direction: np.ndarray | None = None) -> np.ndarray:
        """Strain derivative of the unweighted dipole matrix at q, in eV/Å²."""
        return (self.plus.matrix(q, q_direction) - self.minus.matrix(q, q_direction)) / (2 * self.step)


def contracted_dipole(nac, crystal, mesh, cells, motion):
    """Dipole force constants of a mesh whose bonds are displaced by `motion`.

    A force constant fitted on a mesh sums every periodic image of a bond, and
    a strain contraction moves all images like the shortest one. This applies
    the same rule to the dipole of `nac` at the unstrained `crystal`. Its
    strain derivative is the dipole part of a contracted full tensor. It
    differs from the derivative of `nac.matrix` even on a fine mesh, because a
    dipole sum weighted by bond lengths depends on the summation shape.
    `motion` and the result have shapes (atom, cell, atom, 3) and (..., 3, 3).
    """
    supercell = crystal.lattice @ np.asarray(mesh, float)
    reciprocal = np.linalg.inv(supercell.T)
    # exp(-26) is far below the cutoff of `matrix` itself.
    stiffness = np.linalg.eigvalsh(nac._dielectric)[0]
    radius = np.sqrt(26 * nac._gaussian / stiffness)
    reach = np.ceil(radius * np.linalg.norm(supercell, axis=0)).astype(int)
    grid = np.stack(np.meshgrid(*(np.arange(-m, m + 1) for m in reach), indexing="ij"), axis=-1).reshape(-1, 3)
    # Opposite vectors contribute equal real parts.
    grid = grid[len(grid) // 2 + 1 :]
    waves = grid @ reciprocal.T
    form = np.einsum("gi,ij,gj->g", waves, nac._dielectric, waves)
    keep = form < 26 * nac._gaussian
    waves, form = waves[keep], form[keep]
    volume = abs(np.linalg.det(supercell))
    factor = nac._options["nac_factor"] * 4 * np.pi / volume
    weight = 2 * factor * np.exp(-form / nac._gaussian) / form
    charge = np.einsum("gm,amk->agk", waves, nac._born)
    n = crystal.n_atoms
    xyz = crystal.cartesian
    out = np.empty((n, len(cells), n, 3, 3))
    for a in range(n):
        for b in range(n):
            bonds = cells @ crystal.lattice.T + xyz[b] - xyz[a] + motion[a, :, b]
            left = (weight[:, None] * charge[a])[:, :, None] * charge[b][:, None, :]
            left = left.reshape(len(waves), 9)
            for t in range(0, len(cells), 32):
                wave = np.cos(2 * np.pi * bonds[t : t + 32] @ waves.T)
                out[a, t : t + 32, b] = (wave @ left).reshape(-1, 3, 3)
    if nac._shift_pairs:
        labels = {tuple(np.rint(c).astype(int)): t for t, c in enumerate(cells)}
        inverse = np.linalg.inv(np.asarray(mesh, float))
        fractions = np.array(list(labels)) @ inverse.T
        for pair in nac._shift_pairs:
            gap = fractions - inverse @ np.asarray(pair.cell, float)
            t = int(np.argmin(np.max(abs(gap - np.rint(gap)), axis=1)))
            out[pair.kappa, t, pair.kappa_prime] += pair.phi
    origin = int(np.argmin(np.max(abs(np.asarray(cells)), axis=1)))
    for a in range(n):
        out[a, origin, a] -= out[a].sum(axis=(0, 1))
    return out


class NacStrainPath:
    """Born charges and dielectric tensors at several strains, for `HigherStrainResponse`.

    `corrections[i]` belongs to the cell exp(strains[i] E) A, where E is
    the strain tensor of the response, P/d for a length, area or volume. The unstrained tensors come from the
    harmonic model. Two nonzero strains allow second derivatives and three
    allow third derivatives, best placed symmetrically about zero.

    Parameters
    ----------
    corrections
        One `NonanalyticCorrection` per strained cell.
    strains
        Distinct nonzero strains, in the same order.
    """

    def __init__(self, corrections, strains):
        strains = np.array(strains, float).ravel()
        if len(corrections) != len(strains) or len(strains) < 2 or not np.isfinite(strains).all():
            raise ValueError("expected one finite strain for each of at least two corrections")
        if np.min(np.diff(np.sort(np.append(strains, 0.0)))) < 1e-9:
            raise ValueError("strains must be distinct and nonzero")
        order = np.argsort(strains)
        self.strains = strains[order]
        self.corrections = [corrections[i] for i in order]


def _kernels(wavevectors: np.ndarray, dielectric: np.ndarray, gaussian: float, direction: np.ndarray | None) -> np.ndarray:
    norms = np.linalg.norm(wavevectors, axis=1)
    form = np.einsum("gi,ij,gj->g", wavevectors, dielectric, wavevectors)
    kernels = np.zeros((len(wavevectors), 3, 3), dtype=float)
    small = norms < _SHELL_TOLERANCE
    regular = ~small
    if np.any(regular):
        if np.any(np.abs(form[regular]) < 1e-18):
            raise ValueError("dielectric quadratic form vanishes on a reciprocal shell")
        coef = np.exp(-form[regular] / gaussian) / form[regular]
        outer = wavevectors[regular, :, None] * wavevectors[regular, None, :]
        kernels[regular] = coef[:, None, None] * outer
    if not np.any(small):
        return kernels
    if direction is not None:
        kernels[small] = _direction_kernel(direction, dielectric)
        return kernels
    usable = small & (norms > 0.0)
    if not np.any(usable):
        return kernels
    directions = wavevectors[usable] / norms[usable, None]
    forms = np.einsum("gi,ij,gj->g", directions, dielectric, directions)
    if np.any(np.abs(forms) < 1e-18):
        raise ValueError("dielectric quadratic form vanishes along a small wave vector")
    kernels[usable] = directions[:, :, None] * directions[:, None, :] / forms[:, None, None]
    return kernels


def _direction_kernel(direction: np.ndarray, dielectric: np.ndarray) -> np.ndarray:
    direction = unit_direction(direction)
    form = float(direction @ dielectric @ direction)
    if abs(form) < 1e-18:
        raise ValueError("dielectric quadratic form vanishes along q_direction")
    return np.outer(direction, direction) / form


def _wavevectors(q: np.ndarray, reciprocal: np.ndarray, lattice: np.ndarray, cutoff: float) -> np.ndarray:
    """K = q + G with |K| < cutoff. The sphere is centered on K = 0, not on G = 0."""
    q = _shortest_q(np.asarray(q, dtype=float), reciprocal, lattice)
    length = np.linalg.norm(lattice, axis=0)
    q_size = np.ceil(np.abs(q)).astype(int) + 1
    limit = np.ceil(length * cutoff).astype(int) + q_size + 1
    axes = [np.arange(-int(limit[i]), int(limit[i]) + 1, dtype=float) for i in range(3)]
    n1, n2, n3 = np.meshgrid(*axes, indexing="ij")
    integers = np.stack((n1.ravel(), n2.ravel(), n3.ravel()), axis=1)
    wave = (integers + q) @ reciprocal.T
    keep = np.sum(wave * wave, axis=1) < cutoff * cutoff
    return np.ascontiguousarray(wave[keep])


def _shortest_q(q: np.ndarray, reciprocal: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """Integer image of q with the smallest Cartesian length. Makes C periodic."""
    center = np.rint(q)
    trial = q - center
    reach = float(np.linalg.norm(reciprocal @ trial))
    extra = np.ceil(np.linalg.norm(lattice, axis=0) * reach).astype(int) + 1
    best = trial
    best_norm = reach
    axes = [range(-int(extra[i]), int(extra[i]) + 1) for i in range(3)]
    for shift in _product(axes):
        candidate = trial - np.asarray(shift, dtype=float)
        norm = float(np.linalg.norm(reciprocal @ candidate))
        if norm < best_norm - 1e-12:
            best = candidate
            best_norm = norm
    return best


def _product(axes: list[range]):
    from itertools import product

    return product(*axes)


def _translation_shift(flat: np.ndarray) -> np.ndarray:
    """Hermitian constant that cancels Σ_κ' C(Γ) without breaking Hermiticity.

    The symmetric part sits on the on-site blocks. What remains is anti-Hermitian
    and is carried by the minimum-norm off-site blocks. The same constant is added
    at every q, so the repair does not open a jump at Γ.
    """
    original = np.array(flat, copy=True)
    flat = 0.5 * (flat + flat.conj().T)
    n = flat.shape[0] // 3
    row = _row_blocks(flat)
    for atom in range(n):
        sym = 0.5 * (row[atom] + row[atom].conj().T)
        flat[3 * atom : 3 * atom + 3, 3 * atom : 3 * atom + 3] -= sym
    flat = 0.5 * (flat + flat.conj().T)
    row = _row_blocks(flat)
    skew = 0.5 * (row - np.swapaxes(row, -1, -2).conj())
    if np.linalg.norm(skew) < 1e-12:
        return flat - original
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if not pairs:
        return flat - original
    design = np.zeros((n * 18, len(pairs) * 18))
    target = np.zeros(n * 18)
    for atom in range(n):
        block = skew[atom]
        target[atom * 18 : atom * 18 + 9] = np.real(block).ravel()
        target[atom * 18 + 9 : atom * 18 + 18] = np.imag(block).ravel()
    target *= -1.0
    for index, (left, right) in enumerate(pairs):
        for row_index in range(3):
            for col_index in range(3):
                slot = row_index * 3 + col_index
                design[left * 18 + slot, index * 18 + slot] += 1.0
                design[left * 18 + 9 + slot, index * 18 + 9 + slot] += 1.0
                swapped = col_index * 3 + row_index
                design[right * 18 + slot, index * 18 + swapped] += 1.0
                design[right * 18 + 9 + slot, index * 18 + 9 + swapped] += -1.0
    coef, *_rest = np.linalg.lstsq(design, target, rcond=1e-10)
    if np.linalg.norm(design @ coef - target) > 1e-6:
        raise ValueError("Born-charge dipole could not be made translationally invariant")
    for index, (left, right) in enumerate(pairs):
        block = coef[index * 18 : index * 18 + 9].reshape(3, 3) + 1j * coef[index * 18 + 9 : index * 18 + 18].reshape(3, 3)
        flat[3 * left : 3 * left + 3, 3 * right : 3 * right + 3] += block
        flat[3 * right : 3 * right + 3, 3 * left : 3 * left + 3] += block.conj().T
    flat = 0.5 * (flat + flat.conj().T)
    return flat - original


def _row_blocks(flat: np.ndarray) -> np.ndarray:
    n = flat.shape[0] // 3
    row = np.zeros((n, 3, 3), dtype=complex)
    for atom in range(n):
        for other in range(n):
            row[atom] += flat[3 * atom : 3 * atom + 3, 3 * other : 3 * other + 3]
    return row


def _row_sum_norm(flat: np.ndarray) -> float:
    n = flat.shape[0] // 3
    row = np.zeros((n, 3, 3), dtype=complex)
    for atom in range(n):
        for other in range(n):
            row[atom] += flat[3 * atom : 3 * atom + 3, 3 * other : 3 * other + 3]
    return float(np.linalg.norm(row))


def _covariant_shift_pairs(crystal: Crystal, flat: np.ndarray, symprec: float) -> list[Pair]:
    """Real-space pairs that cancel the Γ translation residual and follow the space group.

    A constant off-site block would be added with the same phase at every q.
    Symmetry operations that move a bond into another cell need that cell's
    phase, so the repair is stored as pairs and symmetrized before use.
    """
    from .dynamical import force_constant_matrix
    from .realspace import symmetrize_force_constants

    accumulated: list[Pair] = []
    current = np.array(flat, copy=True)
    for _ in range(4):
        if _row_sum_norm(current) < 1e-10:
            break
        delta = _translation_shift(current)
        if np.linalg.norm(delta) < 1e-12:
            break
        pairs = _pairs_from_matrix(crystal, np.real(delta))
        if not pairs:
            break
        pairs = symmetrize_force_constants(crystal, pairs, symprec)
        accumulated.extend(pairs)
        current = current + force_constant_matrix(crystal, pairs, np.zeros(3))
    return _merge_pairs(accumulated)


def _pairs_from_matrix(crystal: Crystal, flat: np.ndarray) -> list[Pair]:
    """Put each block on every shortest bond, split equally, with the reciprocal partner."""
    from .interpolate import shortest_images

    n = flat.shape[0] // 3
    pairs = []
    for left in range(n):
        block = np.array(flat[3 * left : 3 * left + 3, 3 * left : 3 * left + 3], dtype=float)
        block = 0.5 * (block + block.T)
        if np.linalg.norm(block) >= 1e-12:
            pairs.append(Pair(left, left, np.zeros(3), block))
        for right in range(left + 1, n):
            block = np.array(flat[3 * left : 3 * left + 3, 3 * right : 3 * right + 3], dtype=float)
            if np.linalg.norm(block) < 1e-12:
                continue
            images = shortest_images(crystal, np.eye(3), np.zeros(3), left, right)
            share = block / len(images)
            for image in images:
                pairs.append(Pair(left, right, image, share))
                pairs.append(Pair(right, left, -image, share.T))
    return pairs


def _merge_pairs(pairs: list[Pair]) -> list[Pair]:
    combined: dict[tuple, np.ndarray] = {}
    for pair in pairs:
        key = _pair_key(pair)
        combined[key] = combined.get(key, 0.0) + np.asarray(pair.phi, dtype=float)
    merged = []
    for (kappa, kappa_prime, c0, c1, c2), phi in combined.items():
        if np.linalg.norm(phi) < 1e-12:
            continue
        merged.append(Pair(kappa, kappa_prime, np.array([c0, c1, c2], dtype=float), phi))
    return merged


def _tensor_adjustment(input_born, input_dielectric, born, dielectric) -> dict:
    """Maximum component edits and the net charge before any projection."""
    return {
        "born": float(np.max(np.abs(born - input_born))),
        "dielectric": float(np.max(np.abs(dielectric - input_dielectric))),
        "charge": input_born.sum(axis=0),
    }


def _symmetrize_tensors(
    crystal: Crystal, born: np.ndarray, dielectric: np.ndarray, symprec: float
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Project Born charges and the dielectric tensor onto the space group, then remove net charge."""
    from ..symmetry.mechanical import atom_map, cartesian_rotation
    from ..symmetry.operations import space_group_operations

    operations = space_group_operations(crystal, symprec)
    input_dielectric = dielectric
    dielectric = 0.5 * (dielectric + dielectric.T)
    born_average = np.zeros_like(born)
    dielectric_average = np.zeros_like(dielectric)
    for operation in operations:
        rotation = cartesian_rotation(crystal, operation)
        dielectric_average += rotation @ dielectric @ rotation.T
        images, _lattices = atom_map(crystal, operation, tol=symprec)
        for atom, image in enumerate(images):
            born_average[atom] += rotation.T @ born[int(image)] @ rotation
    born_average /= len(operations)
    dielectric_average /= len(operations)
    dielectric_average = 0.5 * (dielectric_average + dielectric_average.T)
    charge = born_average.sum(axis=0)
    born_average = born_average - charge / crystal.n_atoms
    adjustment = _tensor_adjustment(born, input_dielectric, born_average, dielectric_average)
    return born_average, dielectric_average, adjustment


def _require_tensor_symmetry(crystal: Crystal, born: np.ndarray, dielectric: np.ndarray, symprec: float,
                             operations=None) -> None:
    from ..symmetry.mechanical import atom_map, cartesian_rotation
    from ..symmetry.operations import space_group_operations

    for operation in space_group_operations(crystal, symprec) if operations is None else operations:
        rotation = cartesian_rotation(crystal, operation)
        turned = rotation @ dielectric @ rotation.T
        if np.max(np.abs(turned - dielectric)) > _TENSOR_TOLERANCE:
            raise ValueError("dielectric tensor is not invariant under the crystal symmetry")
        images, _lattices = atom_map(crystal, operation, tol=symprec)
        for atom, image in enumerate(images):
            turned_born = rotation @ born[atom] @ rotation.T
            if np.max(np.abs(turned_born - born[int(image)])) > _TENSOR_TOLERANCE:
                raise ValueError("Born charges are not invariant under the crystal symmetry")


def _pair_key(pair: Pair) -> tuple:
    cell = np.rint(np.asarray(pair.cell, dtype=float)).astype(int)
    return (int(pair.kappa), int(pair.kappa_prime), int(cell[0]), int(cell[1]), int(cell[2]))


def _subtract_pairs(pairs: list[Pair], dipole_pairs: list[Pair]) -> list[Pair]:
    combined: dict[tuple, np.ndarray] = {}
    for pair in pairs:
        key = _pair_key(pair)
        combined[key] = combined.get(key, 0.0) + np.asarray(pair.phi, dtype=float)
    for pair in dipole_pairs:
        key = _pair_key(pair)
        combined[key] = combined.get(key, 0.0) - np.asarray(pair.phi, dtype=float)
    removed = []
    for (kappa, kappa_prime, c0, c1, c2), phi in combined.items():
        if np.linalg.norm(phi) < 1e-12:
            continue
        removed.append(Pair(kappa, kappa_prime, np.array([c0, c1, c2], dtype=float), phi))
    return removed
