"""Harmonic model shared by spectra-derived properties, with optional polar terms.

A nonanalytic correction belongs to the short-range force constants from which
its mesh interpolation was removed. Keeping both in one object prevents
counting the dipole twice. The phase convention is that of `dynamical`.
"""

import numpy as np

from ..symmetry.mechanical import atom_map, cartesian_rotation
from ..symmetry.operations import is_gamma
from .dynamical import eigenvalues_to_thz, hermitian_part


def same_crystal(a, b, *, masses=True):
    """Same lattice, atom order and, by default, masses."""
    fields = [(a.lattice, b.lattice), (a.frac, b.frac)]
    if masses:
        fields.append((a.masses, b.masses))
    return list(a.species) == list(b.species) and all(
        np.allclose(x, y, atol=1e-10, rtol=0) for x, y in fields
    )


class HarmonicModel:
    r"""Harmonic phonons at any wavevector, with or without dipole forces.

    With `nac`, `pairs` must already be short ranged. Use `from_full` to
    remove the dipole from ordinary supercell force constants.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    pairs
        List of `Pair` in eV/Å².
    nac
        `NonanalyticCorrection` of a polar crystal.

    Notes
    -----
    The phase belongs to the cell R, not to the atomic position,

    .. math:: \Phi(q) = \sum_R \Phi_{0,R}\, e^{2\pi i q\cdot R}, \qquad
        \mathcal{D}_{\kappa\kappa'}(q)
        = \frac{\Phi_{\kappa\kappa'}(q)}{\sqrt{m_\kappa m_{\kappa'}}}, \qquad
        \mathcal{D} e = \omega^2 e .

    `frequencies` returns ω/2π in THz. A negative value marks an unstable mode.

    Examples
    --------
    Rocksalt with springs between nearest neighbours only:

    >>> import numpy as np
    >>> from irrephon import Crystal, HarmonicModel
    >>> nacl = Crystal(2.83 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
    ...                ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]], [22.99, 35.45])
    >>> from irrephon.harmonic.dynamical import central_force_model
    >>> model = HarmonicModel(nacl, central_force_model(nacl, bond=2.83, stiffness=1.0))
    >>> model.frequencies([0, 0, 0])[3:].round(2)
    array([5.92, 5.92, 5.92])
    """

    def __init__(self, crystal, pairs, nac=None):
        if nac is not None and not same_crystal(crystal, nac.crystal, masses=False):
            raise ValueError("the nonanalytic correction belongs to a different crystal")
        self.crystal = crystal
        self.pairs = list(pairs)
        self.nac = nac
        self._weights = 1 / np.sqrt(np.repeat(crystal.masses, 3))
        n = crystal.n_atoms
        # Fold equal translations so each phase is evaluated once.
        cells = np.array([p.cell for p in self.pairs], float).reshape(-1, 3)
        self._cells, inverse = np.unique(cells, axis=0, return_inverse=True)
        self._phi = np.zeros((len(self._cells), n, 3, n, 3))
        for i, pair in zip(inverse.ravel(), self.pairs, strict=True):
            self._phi[i, pair.kappa, :, pair.kappa_prime] += pair.phi
        self._phi = self._phi.reshape(-1, 3 * n, 3 * n)

    @classmethod
    def from_full(cls, crystal, pairs, supercell, born, dielectric, **options):
        """Remove the dipole of `supercell` from full force constants.

        `options` are those of `NonanalyticCorrection`, including
        `symmetrize_tensors` and `nac_factor`.
        """
        from .nac import NonanalyticCorrection

        nac = NonanalyticCorrection(crystal, born, dielectric, **options)
        return cls(crystal, nac.remove_from_pairs(list(pairs), supercell), nac)

    def _wave(self, q):
        q = np.asarray(q, float)
        if q.shape != (3,) or not np.isfinite(q).all():
            raise ValueError("expected one finite reduced wavevector")
        return q

    def force_constants(self, q, q_direction=None):
        """Unweighted Φ(q). `q_direction` is a reduced direction used only at Γ."""
        q = self._wave(q)
        if q_direction is not None and self.nac is None:
            raise ValueError("q_direction requires a nonanalytic correction")
        phase = np.exp(2j * np.pi * (self._cells @ q))
        phi = hermitian_part(np.tensordot(phase, self._phi, axes=1))
        if self.nac is not None:
            phi = phi + self.nac.matrix(q, q_direction if is_gamma(q) else None)
        return phi

    def dynamical(self, q, q_direction=None):
        """Mass-weighted matrix in eV/Å²/amu."""
        w = self._weights
        return w[:, None] * self.force_constants(q, q_direction) * w[None, :]

    def frequencies(self, q, q_direction=None):
        """Signed frequencies in THz."""
        return eigenvalues_to_thz(np.linalg.eigvalsh(self.dynamical(q, q_direction)))

    def check_symmetry(self, operations, *, rtol=1e-4, symprec=1e-5):
        """Raise unless the model has every operation, which holds at all q.

        Each real-space block must map onto its image. The summed block errors
        bound the error of the short-range matrix at any q. The Born charges
        and the dielectric tensor must be invariant under the same operations.

        The error is the sum of Frobenius norms of the mass-weighted block
        differences, divided by the same sum over the blocks. Stiff bonds
        dominate that scale, so an accepted model can still shift soft or
        long-wavelength acoustic modes by a large relative amount.

        `symprec` in Å is the tolerance with which the operations were found.
        """
        operations = list(operations)
        if self.nac is not None:
            self.nac.check_symmetry(operations, symprec=symprec)
        n = self.crystal.n_atoms
        phi = self._weights[:, None] * self._phi * self._weights
        blocks = {}
        # The Hermitian part, as in force_constants.
        for cell, block in zip(np.rint(self._cells).astype(int), phi, strict=True):
            for key, part in ((tuple(cell), block), (tuple(-cell), block.T)):
                blocks[key] = blocks.get(key, 0) + part / 2
        scale = sum(np.linalg.norm(x) for x in blocks.values())
        for op in operations:
            images, shifts = atom_map(self.crystal, op, symprec)
            shifts = np.rint(shifts).astype(int)
            rotation = cartesian_rotation(self.crystal, op)
            moved = {}
            for cell, block in blocks.items():
                parts = np.einsum(
                    "ij,ajbk,lk->aibl", rotation, block.reshape(n, 3, n, 3), rotation, optimize=True
                )
                base = op.rotation @ np.array(cell)
                for i in range(n):
                    for j in range(n):
                        key = tuple(np.rint(base + shifts[j] - shifts[i]).astype(int))
                        target = moved.setdefault(key, np.zeros((n, 3, n, 3)))
                        target[images[i], :, images[j]] += parts[i, :, j]
            error = sum(
                np.linalg.norm(moved.get(key, np.zeros((n, 3, n, 3))).reshape(3 * n, 3 * n) - blocks.get(key, 0))
                for key in moved.keys() | blocks.keys()
            )
            if error > rtol * scale:
                raise ValueError(
                    f"force constants break the crystal symmetry, relative error {error / scale:.2g}, "
                    "symmetrize them or use symmetry=False"
                )

    def gradient(self, q):
        """Derivative of the dynamical matrix with respect to the Cartesian wavevector.

        The angular wavevector is in 1/Å. The result has the shape (3, 3n, 3n).

        At Γ the singular dipole shell is omitted, as in `dynamical` without a
        direction.
        """
        q = self._wave(q)
        phase = 1j * np.exp(2j * np.pi * (self._cells @ q))
        r = self._cells @ self.crystal.lattice.T
        out = np.einsum("t,ta,tij->aij", phase, r, self._phi, optimize=True)
        if self.nac is not None:
            out = out + self.nac.gradient(q) / (2 * np.pi)
        if not np.allclose(out, out.conj().swapaxes(1, 2), rtol=1e-8, atol=1e-7):
            raise ValueError("non-Hermitian velocity derivative, check pair reciprocity")
        out = (out + out.conj().swapaxes(1, 2)) / 2
        return self._weights[:, None] * out * self._weights[None, :]


def as_harmonic(crystal, pairs):
    """Accept a list of pairs or a `HarmonicModel` of the same crystal."""
    if not isinstance(pairs, HarmonicModel):
        return HarmonicModel(crystal, pairs)
    if not same_crystal(crystal, pairs.crystal):
        raise ValueError("harmonic model belongs to a different crystal or isotope")
    return pairs
