"""Rotational invariance and equilibrium as conditions on the force constants.

Turning a crystal as a whole costs no energy. The space group does not contain
small rotations, so symmetrized force constants can still violate this. The
conditions are those of M. Born and K. Huang, Dynamical Theory of Crystal
Lattices (1954).
"""

from dataclasses import dataclass

import numpy as np

from .dynamical import Pair


@dataclass
class InvarianceResidual:
    """Violations of the sum rules. All entries vanish for exact force constants without stress.

    Attributes
    ----------
    translation
        Net force on each atom under a uniform shift, eV/Å², shape (atoms, 3, 3).
    rotation
        Force component α on each atom under a small rotation that mixes β and
        γ, eV/Å, shape (atoms, 3, 3, 3).
    huang
        Asymmetry [αβ, γδ] − [γδ, αβ] of the second moments, eV, shape (3, 3, 3, 3).
    """

    translation: np.ndarray
    rotation: np.ndarray
    huang: np.ndarray

    @property
    def largest(self):
        """Largest absolute entry of the three sets, in eV/Å², eV/Å and eV."""
        return tuple(float(abs(x).max()) for x in (self.translation, self.rotation, self.huang))


def invariance_residual(crystal, pairs):
    r"""Test force constants against translations, rotations and equilibrium.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    pairs
        List of `Pair` in eV/Å². The forces must be short ranged. For a polar
        crystal the sums converge conditionally and the result has no meaning.

    Returns
    -------
    InvarianceResidual
        Residuals of the three sets of conditions.

    Notes
    -----
    With the vector r from atom κ to atom κ' in cell R, the conditions are

    .. math:: \sum_{\kappa' R} \Phi_{\alpha\beta} = 0, \qquad
        \sum_{\kappa' R} (\Phi_{\alpha\beta} r_\gamma - \Phi_{\alpha\gamma} r_\beta) = 0, \qquad
        \sum_{\kappa \kappa' R} (\Phi_{\alpha\beta} r_\gamma r_\delta - \Phi_{\gamma\delta} r_\alpha r_\beta) = 0 .

    The second needs vanishing forces on the atoms. The third (the Huang
    conditions) also needs vanishing stress. An isotropic stress cancels in it
    and goes unnoticed. For a sheet in vacuum, every in-plane tension shows.
    """
    first, _, vectors, phi = _table(crystal, pairs)
    return InvarianceResidual(*_residual(first, vectors, phi, crystal.n_atoms))


def enforce_invariance(crystal, pairs, *, stress_free=True):
    """Smallest change of the force constants that satisfies the sum rules.

    The correction minimizes the sum of the squared changes. It keeps the
    exchange symmetry of the pairs, and the space-group symmetry if the input
    has it. No pair is added. Compare the frequencies before and after. A large
    change points to a supercell that is too small.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    pairs
        List of `Pair` in eV/Å², short ranged as in `invariance_residual`.
    stress_free
        Impose the third set of conditions. Use False if the reference geometry
        is under a stress that depends on the direction, such as a stretched sheet.

    Returns
    -------
    list of Pair
        Corrected force constants.
    """
    n = crystal.n_atoms
    first, second, vectors, phi = _table(crystal, pairs)
    keys = {key: i for i, key in enumerate(_keys(first, second, crystal, vectors))}
    try:
        partner = np.array([keys[(b, a, *(-x for x in cell))] for a, b, *cell in keys])
    except KeyError:
        raise ValueError("a pair is present without its exchange partner") from None
    if np.max(abs(phi - phi[partner].transpose(0, 2, 1))) > 1e-6 * max(1.0, abs(phi).max()):
        raise ValueError("force constants lack exchange symmetry")
    rows = _conditions(first, vectors, n, stress_free)
    # Rows for the exchanged pairs make the set of conditions, and thus the
    # smallest correction, symmetric under exchange.
    swapped = rows[:, partner].transpose(0, 1, 3, 2)
    rows = np.concatenate([rows, swapped]).reshape(2 * len(rows), -1)
    size = np.linalg.norm(rows, axis=1)
    rows = rows[size > 1e-10] / size[size > 1e-10][:, None]
    # The rows are few and dependent. Work in the space they span.
    values, basis = np.linalg.eigh(rows @ rows.T)
    keep = values > 1e-10 * values[-1]
    basis = basis[:, keep] / np.sqrt(values[keep])
    correction = rows.T @ (basis @ (basis.T @ (rows @ phi.ravel())))
    phi = phi - correction.reshape(phi.shape)
    residual = InvarianceResidual(*_residual(first, vectors, phi, n)).largest
    if max(residual if stress_free else residual[:2]) > 1e-7 * max(1.0, abs(phi).max()):
        raise RuntimeError(f"the sum rules could not be satisfied, residuals {residual}")
    return [Pair(int(a), int(b), np.array(cell, float), block)
            for (a, b, *cell), block in zip(keys, phi, strict=True)]


def _table(crystal, pairs):
    """Merged pairs as arrays: first atom, second atom, Cartesian vector, matrix."""
    merged = {}
    for p in pairs:
        key = (int(p.kappa), int(p.kappa_prime), *(int(x) for x in np.rint(p.cell)))
        merged[key] = merged.get(key, 0) + np.asarray(p.phi, float)
    # The sum rule for translations acts on the on-site block.
    for a in range(crystal.n_atoms):
        merged.setdefault((a, a, 0, 0, 0), np.zeros((3, 3)))
    keys = np.array(list(merged))
    x = crystal.cartesian
    vectors = keys[:, 2:] @ crystal.lattice.T + x[keys[:, 1]] - x[keys[:, 0]]
    return keys[:, 0], keys[:, 1], vectors, np.array(list(merged.values()))


def _keys(first, second, crystal, vectors):
    x = crystal.cartesian
    cells = np.rint((vectors - x[second] + x[first]) @ np.linalg.inv(crystal.lattice).T).astype(int)
    return [(int(a), int(b), *map(int, cell)) for a, b, cell in zip(first, second, cells, strict=True)]


def _residual(first, r, phi, n):
    translation, moment = np.zeros((n, 3, 3)), np.zeros((n, 3, 3, 3))
    np.add.at(translation, first, phi)
    np.add.at(moment, first, np.einsum("pab,pc->pabc", phi, r))
    second = np.einsum("pab,pc,pd->abcd", phi, r, r)
    return translation, moment - moment.transpose(0, 1, 3, 2), second - second.transpose(2, 3, 0, 1)


def _conditions(first, r, n, stress_free):
    """Coefficients of Φ in each condition, shape (conditions, pairs, 3, 3)."""
    count, unit = len(r), np.eye(3)
    member = (first == np.arange(n)[:, None]).astype(float)
    translation = np.einsum("kp,ax,by->kabpxy", member, unit, unit)
    moment = np.einsum("kp,ax,by,pc->kabcpxy", member, unit, unit, r)
    rows = [translation, moment - moment.swapaxes(2, 3)]
    if stress_free:
        second = np.einsum("ax,by,pc,pd->abcdpxy", unit, unit, r, r)
        rows.append(second - second.transpose(2, 3, 0, 1, 4, 5, 6))
    return np.concatenate([x.reshape(-1, count, 3, 3) for x in rows])
