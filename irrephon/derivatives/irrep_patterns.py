"""Harmonic displacement patterns with equal weights on irreducible representations.

Bandi and Marianetti, Phys. Rev. B 107, 174302 (2023), Sec. II. Different
irreps do not couple, so one pattern can displace all of them. Copies of one
irrep couple, and each copy goes to its own slot. A slot is a pattern, an arm
of the star of q, a partner and, when a symmetry operation maps q to -q, a
cosine or sine phase.
"""

import numpy as np

from ..symmetry.mechanical import mechanical_matrix
from ..symmetry.operations import space_group_operations


def _real_basis(form):
    """W with form = W W^T, for a symmetric unitary matrix."""
    _, v = np.linalg.eigh(form.real + 0.6180339 * form.imag)
    return v * np.exp(0.5j * np.angle(np.einsum("ij,ij->j", v, form @ v)))


def _real_copies(basis, reversal):
    """Rotate copies and partners so that reversal keeps every column, or None.

    `reversal` is the unitary part of the antiunitary symmetry at q. Its
    matrix on (copy, partner) must be a product of two symmetric factors.
    """
    _, a, d = basis.shape
    m = np.einsum("ick,ij,jel->cekl", basis.conj(), reversal, basis.conj()).reshape(a * a, d * d)
    u, s, vh = np.linalg.svd(m)
    copies = u[:, 0].reshape(a, a) * np.sqrt(a)
    partners = vh[0].reshape(d, d) * np.sqrt(d)
    if (
        s[1:].max(initial=0) > 1e-6 * s[0]
        or np.linalg.norm(copies - copies.T) > 1e-6
        or np.linalg.norm(partners - partners.T) > 1e-6
    ):
        return None
    return np.einsum("ick,ce,kl->iel", basis, _real_basis(copies), _real_basis(partners))


class _Star:
    """Irrep bases, shape (coordinate, copy, partner), on every arm of one star."""

    def __init__(self, model, index, operations):
        from ..harmonic.spectra import phonon_spectrum

        crystal, size = model.crystal, len(model.points)
        self.lookup = {tuple(k % size): i for i, k in enumerate(model.keys)}
        q = model.points[index]
        minus = self.lookup[tuple(-model.keys[index] % size)]
        image = [np.linalg.inv(op.rotation).T @ q for op in operations]
        target = [self.lookup[tuple(np.rint(k * size).astype(int) % size)] for k in image]
        moves = [mechanical_matrix(crystal, op, k, symprec=model.symprec) for op, k in zip(operations, image)]
        self.phases = (1, 1j) if minus != index and minus in target else (1,)
        reversal = moves[target.index(minus)].conj() if minus in target else None
        blocks = phonon_spectrum(crystal, [], [q], symprec=model.symprec)[0].derivatives
        self.bases, self.slotted = [], []
        for block in blocks:
            basis = block.basis.reshape(len(block.basis), block.multiplicity, -1)
            real = basis if reversal is None else _real_copies(basis, reversal)
            self.slotted.append(real is not None)
            self.bases.append(basis if real is None else real)
        self.arms = {}
        for i, move in zip(target, moves):
            opposite = self.lookup[tuple(-model.keys[i] % size)]
            if i not in self.arms and opposite not in self.arms:
                self.arms[i] = move


def irrep_patterns(model, cells, seeds):
    """Yield lists with one real pattern of shape (cells, atoms, 3) per entry of `cells`.

    Irreps whose waves cannot be made real get random combinations of their
    own copies and partners, one list per seed. Without such irreps there is
    a single list. The patterns need not have full rank.
    """
    operations = space_group_operations(model.crystal, model.symprec)
    stars = [_Star(model, orbit.indices[1], operations) for orbit in model.orbits if orbit.count]
    for seed in seeds:
        patterns = _place(stars, cells, np.random.default_rng(seed))
        if patterns is not None:
            yield patterns
        if all(all(star.slotted) for star in stars):
            return


def _place(stars, cells, rng):
    patterns = [np.zeros(cell.shape) for cell in cells]
    load = np.zeros(len(cells))

    def add(i, arm, vector):
        wave = cells[i].phase[cells[i].local[arm]].conj()[:, None] * vector
        # At q = -q a wave can be purely imaginary.
        wave = wave.real if np.linalg.norm(wave.real) > 1e-6 else wave.imag
        patterns[i] += (wave / np.linalg.norm(wave)).reshape(cells[i].shape)
        load[i] += 1

    places = [[(i, arm) for i, cell in enumerate(cells) for arm in star.arms if arm in cell.local] for star in stars]
    # Stars that fit in few patterns choose first.
    for n in np.argsort([len({i for i, _ in place}) for place in places], kind="stable"):
        star, place = stars[n], places[n]
        for basis, slotted in zip(star.bases, star.slotted):
            _, copies, partners = basis.shape
            if not slotted:
                for i, arm in place:
                    z = rng.normal(size=(2, copies, partners))
                    add(i, arm, star.arms[arm] @ np.einsum("ick,ck->i", basis, z[0] + 1j * z[1]))
                continue
            slots = [(i, arm, k, s) for i, arm in place for k in range(partners) for s in range(len(star.phases))]
            for c in range(copies):
                if not slots:
                    return None
                best = min(slots, key=lambda slot: (load[slot[0]], slot[2], slot[3]))
                slots.remove(best)
                i, arm, k, s = best
                add(i, arm, star.arms[arm] @ basis[:, c, k] * star.phases[s])
    if any(not np.any(u) for u in patterns):
        return None
    return [u / np.linalg.norm(u, axis=-1).max() for u in patterns]
