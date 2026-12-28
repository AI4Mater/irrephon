"""Curvature of the free energy with respect to the average atomic positions."""

import numpy as np

from ..harmonic.model import HarmonicModel
from ..harmonic.modes import EV_OVER_AMU_TO_THZ2, KB, H, bose
from ..symmetry.operations import grid_symmetry
from .renormalized import _MeanField, _pairs, _unfold


def free_energy_curvature(phonons, cubic, mesh, temperature, *, quartic=None, cutoff=1e-2, symmetry=True, symmetry_rtol=1e-4):
    r"""Second derivative of the free energy with respect to the average positions of the atoms.

    A structure is stable if this matrix has no negative eigenvalue. The result
    is a harmonic model, so an unstable mode has a negative frequency.

    Parameters
    ----------
    phonons
        `HarmonicModel` of `scph_from_force_constants` at the same temperature.
    cubic
        Third-order `OrderInterpolator`.
    mesh
        Three divisions of the wavevector mesh, the same as for `phonons`.
    temperature
        Temperature in K.
    quartic
        Fourth-order `OrderInterpolator`, the same as for `phonons`. Without
        it only the static bubble is added.
    cutoff
        Smallest accepted frequency of `phonons` in THz besides the three
        acoustic modes at Γ.
    symmetry
        Calculate symmetry-distinct wavevectors only.
    symmetry_rtol
        Largest accepted symmetry error, see `HarmonicModel.check_symmetry`.

    Returns
    -------
    HarmonicModel
        Curvature as force constants. It is calculated at the mesh points and
        interpolated between them.

    Notes
    -----
    .. math:: \frac{\partial^2 F}{\partial\mathcal R\,\partial\mathcal R} = \Phi^{\mathrm{eff}}
        + \tfrac12\,\Phi_3\left[1-\tfrac12\,\mathcal L\,\Phi_4\right]^{-1}\mathcal L\,\Phi_3 ,

    where :math:`\mathcal L` is the change of the correlations :math:`\langle uu\rangle`
    with the force constants. The bracket contains the response of the
    self-consistent phonons to their own change.
    """
    crystal = phonons.crystal
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("expected a nonnegative temperature in K")
    terms = [cubic] if quartic is None else [cubic, quartic]
    fields = [_MeanField(crystal, term, mesh, order) for order, term in enumerate(terms, 3)]
    points = fields[0].points
    grid = grid_symmetry(crystal, mesh) if symmetry else None
    if grid is not None:
        operations = {op.rotation.tobytes(): op for op in grid.operations}.values()
        for part in (phonons, *terms):
            part.check_symmetry(operations, rtol=symmetry_rtol)
    f, vectors, acoustic = fields[0].modes(phonons)
    skip = np.zeros_like(f, bool)
    skip[0, acoustic] = True
    if f[~skip].min() <= cutoff:
        raise ValueError(f"the phonons must be stable, lowest frequency {f[~skip].min():.3g} THz")
    f = np.where(skip, 1.0, f)
    square, slope = _amplitudes(f, temperature)
    legs = vectors / fields[0].roots[:, None]
    # Phase from an atom to its partner in every pair, one column per pair of coordinates.
    phases = np.concatenate([x.phases.reshape(len(points), crystal.n_atoms, -1) for x in fields], axis=2)
    split = 9 * crystal.n_atoms**2 * len(cubic.cells)

    divisions = np.asarray(mesh)
    rows = np.arange(len(points)) if grid is None else grid.representatives
    added = []
    for row in rows:
        moved = np.ravel_multi_index(np.rint((points + points[row]) * divisions).astype(int).T % divisions[:, None], divisions)
        ratio = _divided(f[moved], f, square[moved], square, slope[moved], slope)
        ratio[skip[moved]] = 0
        ratio.swapaxes(1, 2)[skip] = 0
        chi = _response(legs[moved], legs, ratio, phases)
        vertex = _cubic_vertex(cubic, points[row])
        drive = chi[:, :split] @ vertex
        if quartic is not None:
            kernel = _quartic_kernel(fields[1], points[row]) / 2
            inner = chi[split:, split:]
            answer = np.linalg.solve(np.eye(len(kernel)) - inner @ kernel, drive[split:])
            drive = drive + chi[:, split:] @ (kernel @ answer)
        block = vertex.conj().T @ drive[:split] / 2
        added.append((block + block.conj().T) / 2)
    blocks = np.array(added)
    if grid is not None:
        blocks = _unfold(crystal, grid, points, blocks)
    return HarmonicModel(crystal, phonons.pairs + _pairs(crystal, mesh, points, blocks), phonons.nac)


def _amplitudes(f, temperature):
    """Mean square normal coordinate S in amu Å² and its derivative with respect to f²."""
    n = bose(H * f / (KB * temperature)) if temperature > 0 else np.zeros_like(f)
    square = H * EV_OVER_AMU_TO_THZ2 * (2 * n + 1) / (2 * f)
    change = -square / f
    if temperature > 0:
        change = change - H * EV_OVER_AMU_TO_THZ2 / f * n * (n + 1) * H / (KB * temperature)
    return square, change / (2 * f)


def _divided(f, g, s, t, ds, dt):
    """Change of ⟨QQ⟩ per change of the dynamical matrix between modes f and g."""
    f, g, s, t, ds, dt = f[:, :, None], g[:, None], s[:, :, None], t[:, None], ds[:, :, None], dt[:, None]
    gap = f**2 - g**2
    near = abs(gap) < 1e-5 * (f**2 + g**2)
    ratio = np.where(near, (ds + dt) / 2, (s - t) / np.where(near, 1.0, gap))
    return ratio * EV_OVER_AMU_TO_THZ2


def _response(left, right, ratio, phases):
    """Change of the pair correlations per change of the pair force constants, summed over the mesh.

    A pair is (atom, component, partner site, component). The perturbation has
    the phase of the first atom, so it takes a mode at p to one at p + q.
    """
    n, a = len(left), phases.shape[1]
    sites = phases.shape[2]
    size = 9 * a * sites
    out = np.zeros((size, size), complex)
    batch = max(1, 20_000_000 // (size * right.shape[2] ** 2))
    partner = np.arange(sites) % a
    for start in range(0, n, batch):
        part = slice(start, start + batch)
        bra = left[part].conj().reshape(-1, a, 3, left.shape[2])
        ket = right[part].reshape(-1, a, 3, right.shape[2])[:, partner]
        rows = np.einsum("paxm,pas,psyn->pmnaxsy", bra, phases[part], ket, optimize=True)
        count = len(bra)
        rows = np.moveaxis(rows, 5, 3).reshape(count * ratio.shape[1] * ratio.shape[2], sites, a, 3, 3)
        rows = rows.reshape(len(rows), -1)
        out += rows.conj().T @ (ratio[part].ravel()[:, None] * rows)
    return out / n


def _cubic_vertex(cubic, q):
    """Change of the pair force constants per displacement of wavevector q, in the pair order of `_response`."""
    a, n = cubic.crystal.n_atoms, len(cubic.cells)
    phases = cubic.phases(q)
    out = np.zeros((n * a, a, 3, 3, a, 3), complex)
    for i in range(a):
        for offset, block in cubic._chunks(i):
            part = block * phases[i][:, None]
            part = part.reshape(3, -1, 3, n, a, 3).sum(axis=3)
            out[offset : offset + part.shape[1], i] = part.transpose(1, 0, 2, 3, 4)
    return out.reshape(-1, 3 * a)


def _quartic_kernel(field, q):
    """Change of the pair force constants per change of the pair correlations, times two."""
    quartic, a, n = field.quartic, field.crystal.n_atoms, len(field.quartic.cells)
    phases = quartic.phases(q).reshape(a, n, a)
    size = 9 * a * a * n
    out = np.zeros((n * a, a, 3, 3, n * a, a, 3, 3), complex)
    for i in range(a):
        for offset, block in quartic._chunks(i):
            width = block.shape[1]
            part = block.reshape(3, width, 3, n, a, 3, n, a, 3)
            for c in range(n):
                # Second pair: first atom in cell c, partner at the difference of cells.
                piece = part[:, :, :, c] * phases[i, c][:, None, None, None, None]
                target = np.zeros((3, width, 3, a, 3, n, a, 3), complex)
                target[:, :, :, :, :, field.difference[c]] = piece
                out[offset : offset + width, i] += target.transpose(1, 0, 2, 5, 6, 3, 4, 7).reshape(width, 3, 3, n * a, a, 3, 3)
    return out.reshape(size, size)
