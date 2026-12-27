"""Four-phonon half widths from fourth-order force constants, in cyclic THz."""

from dataclasses import dataclass

import numpy as np

from ..harmonic.model import same_crystal
from ..harmonic.modes import H, average_multiplets, occupation
from ..symmetry.operations import space_group_operations

# Largest complex work array while the last sum over wavevectors is formed.
_CHUNK = 8_000_000


@dataclass
class FourPhononWidths:
    """Four-phonon linewidths in THz, as half widths at half maximum.

    Attributes
    ----------
    frequencies
        Mode frequencies in THz.
    splitting
        Decay into three phonons.
    redistribution
        Scattering with one thermal phonon into two others.
    recombination
        Merging with two thermal phonons into one.
    """

    frequencies: np.ndarray
    splitting: np.ndarray
    redistribution: np.ndarray
    recombination: np.ndarray

    @property
    def hwhm(self):
        """Total half width at half maximum in THz."""
        return self.splitting + self.redistribution + self.recombination


def quartic_rates(strength, na, nb, nc, weights):
    """Half widths in THz of the three processes for one wavevector of the first partner.

    Parameters
    ----------
    strength
        Squared interaction energies in eV², shape (points, modes, a, b, c).
    na, nb, nc
        Bose occupations of the partners. `nb` and `nc` have one row per point.
    weights
        Delta functions in 1/THz of the three processes, shaped like `strength`.
    """
    na = na[None, None, :, None, None]
    nb, nc = nb[:, None, None, :, None], nc[:, None, None, None, :]
    # Rate out minus rate in, written without the cancelling triple products.
    occupations = (
        1 + na + nb + nc + na * nb + na * nc + nb * nc,
        na * (1 + nb + nc) - nb * nc,
        na * nb - nc * (1 + na + nb),
    )
    # Three identical partners are counted 6 times, a pair of them twice.
    factors = (96, 288, 288)
    return [
        k * np.pi / H**2 * np.einsum("psabc,psabc,psabc->s", strength, w, np.broadcast_to(n, w.shape))
        for k, w, n in zip(factors, weights, occupations, strict=True)
    ]


class FourPhonon:
    r"""Phonon linewidths from the direct interaction of four phonons.

    Pass an instance to `Transport` to add these rates to the three-phonon
    rates in the thermal conductivity.

    Parameters
    ----------
    engine
        `SelfEnergy` with the harmonic force constants and the integration mesh.
    quartic
        Fourth-order `OrderInterpolator` in eV/Å⁴.
    symmetry
        Sum only over wavevectors of the first partner that the little group
        of q keeps distinct. The widths do not change.
    symmetry_rtol
        Largest accepted symmetry error of both sets of force constants.

    Notes
    -----
    The half width in THz of a phonon with frequency f is

    .. math::

        \Gamma = \frac{96\pi}{h^2} \sum_{p_1p_2,abc} |\Psi_{abc}|^2
        \big\{ & (1+n_a+n_b+n_c+n_an_b+n_an_c+n_bn_c)\,\delta(f-f_a-f_b-f_c) \\
        & + 3\,[n_a(1+n_b+n_c)-n_bn_c]\,\delta(f+f_a-f_b-f_c) \\
        & + 3\,[n_an_b-n_c(1+n_a+n_b)]\,\delta(f+f_a+f_b-f_c) \big\},

    where a, b and c have wavevectors :math:`p_1`, :math:`p_2` and
    :math:`q-p_1-p_2`, and Ψ is the quartic interaction energy, including the
    factors 1/4! and 1/N for N mesh points. This is second order in the
    fourth-order force constants. Two successive three-phonon processes are
    not included.

    The effort grows with the square of the number of mesh points for every q.
    """

    def __init__(self, engine, quartic, *, symmetry=False, symmetry_rtol=1e-4):
        if quartic.order != 4 or not same_crystal(engine.crystal, quartic.crystal):
            raise ValueError("expected fourth-order force constants of the same crystal and masses")
        self.engine = engine
        self.quartic = quartic
        a, n = engine.crystal.n_atoms, len(quartic.cells)
        # Derivative [anchor atom, xyz, leg, leg, leg] with 3 n a components per free leg.
        width = 3 * a * n
        self._blocks = np.empty((a, 3, width, width, width))
        for i in range(a):
            for offset, block in quartic._chunks(i):
                part = block.reshape(3, -1, width, width)
                self._blocks[i, :, 3 * offset : 3 * offset + part.shape[1]] = part
        # All anchors agree if every interaction has one shortest image.
        self._anchors = "free" if not quartic._needs_projection else ("all" if engine.average else "first")
        self._grid = np.rint(engine.points * engine.mesh).astype(int)
        self._mesh = self._table(engine.points)
        self._operations = None
        if symmetry:
            unique = {op.rotation.tobytes(): op for op in space_group_operations(engine.crystal)}
            engine.harmonic.check_symmetry(unique.values(), rtol=symmetry_rtol)
            self.check_symmetry(unique.values(), rtol=symmetry_rtol)
            self._operations = list(unique.values())

    def check_symmetry(self, operations, *, rtol=1e-4):
        """Raise unless the operations map every fourth-order force constant onto its image."""
        sites = self._blocks.shape[2] // 3
        blocks = [block.reshape(3, *(sites, 3) * 3) for block in self._blocks]
        self.quartic._check_blocks(blocks, operations, rtol)

    @property
    def _packing(self):
        return self.engine._packing

    def _table(self, points):
        """Phases [point, anchor atom, cell, atom] of the free legs, frequencies and mode matrices."""
        a = self.engine.crystal.n_atoms
        # Phases are averaged over the shortest images of every pair of atoms.
        phases = np.stack([self.quartic.phases(q).reshape(a, -1, a) for q in points])
        modes = [self.engine._modes(q) for q in points]
        return phases, np.stack([m[0] for m in modes]), np.stack([m[1] for m in modes])

    def _leg(self, phases, vectors):
        """Mode matrix [anchor atom, 3 n a, mode] of a contracted free leg."""
        a = self.engine.crystal.n_atoms
        out = np.einsum("icj,jxs->icjxs", phases, vectors.reshape(a, 3, -1))
        return out.reshape(a, -1, vectors.shape[1])

    def _prepare(self, q):
        """Contract the external leg once, and tabulate the third partner."""
        _, u = self.engine._modes(q)
        a = self.engine.crystal.n_atoms
        u = u.conj()
        anchored = free = None
        if self._anchors != "free":
            anchored = [np.tensordot(u.reshape(a, 3, -1)[i], self._blocks[i], axes=(0, 0)) for i in range(a)]
        if self._anchors != "first":
            leg = self._leg(self.quartic.phases(-q).reshape(a, -1, a), u)
            free = [np.tensordot(leg[i], self._blocks[i], axes=(0, 1)) for i in range(a)]
        return anchored, free, self._table(q - self.engine.points)

    def _sum_index(self, index):
        """Mesh index of the sum of one mesh point with every other."""
        return np.ravel_multi_index(((self._grid + self._grid[index]) % self.engine.mesh).T, self.engine.mesh)

    def _vertices(self, q, index, prepared):
        """Interaction energies [p2, mode, a, b, c] in eV for the first partner at mesh point `index`."""
        m = self.engine
        a, d, nq = m.crystal.n_atoms, 3 * m.crystal.n_atoms, m.nq
        anchored, free, (phases, _, modes) = prepared
        both = self._sum_index(index)
        p1, last = m.points[index], q - m.points[both]
        ph2, ph3, v = self._mesh[0], phases[both], self._mesh[2][index]
        share = np.ones((4, nq))
        if self._anchors == "all":
            legs = np.stack(np.broadcast_arrays(-q, p1, m.points, last))
            sine = np.sin(np.pi * (legs @ self.quartic._directions.T)) ** 2
            weight = sine.sum(axis=2)
            total = weight.sum(axis=0)
            share = np.where(total > 1e-24, weight / np.where(total > 1e-24, total, 1), 0.25)
        out = np.zeros((nq, d * d, d, d), complex)

        def both_free(g, i, factor):
            # g[mode pair, leg p2, leg p3] with atom i in cell 0.
            n = len(self.quartic.cells)
            g = g.reshape(d * d, n, a, 3, n, a, 3).transpose(1, 4, 2, 5, 0, 3, 6)
            size = max(1, _CHUNK // (d * d * 9 * n))
            for start in range(0, nq, size):
                part = slice(start, min(start + size, nq))
                for j, k in np.ndindex(a, a):
                    first = np.tensordot(factor[part, None] * ph2[part, i, :, j], g[:, :, j, k], axes=1)
                    value = ph3[part, i, None, :, k] @ first.reshape(len(first), n, -1)
                    out[part, :, 3 * j : 3 * j + 3, 3 * k : 3 * k + 3] += value.reshape(-1, d * d, 3, 3)

        leg = self._leg(ph2[index], v)
        for i in range(a):
            if anchored is not None:
                g = np.tensordot(anchored[i], leg[i], axes=(1, 0))
                both_free(np.moveaxis(g, 3, 1), i, share[0])
            if free is None:
                continue
            if self._anchors == "all":
                g = np.tensordot(free[i], v.reshape(a, 3, -1)[i], axes=(1, 0))
                both_free(np.moveaxis(g, 3, 1), i, share[1])
            # One free leg remains when p2 or p3 supplies the anchor.
            g = np.tensordot(free[i], leg[i], axes=(2, 0)).transpose(0, 3, 1, 2)
            g = g.reshape(d * d, 3, -1, a, 3)
            weight2 = share[2] if self._anchors == "all" else np.ones(nq)
            rows = slice(3 * i, 3 * i + 3)
            for k in range(a):
                cols = slice(3 * k, 3 * k + 3)
                out[:, :, rows, cols] += np.tensordot(weight2[:, None] * ph3[:, i, :, k], g[:, :, :, k], axes=(1, 2))
                if self._anchors == "all":
                    value = np.tensordot(share[3][:, None] * ph2[:, i, :, k], g[:, :, :, k], axes=(1, 2))
                    out[:, :, cols, rows] += value.swapaxes(2, 3)
        out = self._mesh[2].swapaxes(1, 2)[:, None] @ out @ modes[both][:, None]
        return out.reshape(nq, d, d, d, d) / (24 * nq)

    def _first_partners(self, q):
        """Mesh indices of the first partner and the number of points each one stands for."""
        m = self.engine
        labels = np.arange(m.nq)
        if self._operations is None:
            return labels, np.ones(m.nq, int)
        grid = np.rint(m.points * m.mesh).astype(int)
        smallest = labels.copy()
        for op in self._operations:
            inverse = np.rint(np.linalg.inv(op.rotation)).astype(int)
            step = inverse * m.mesh[None, :] / m.mesh[:, None]
            if not np.allclose(step, np.rint(step), atol=1e-9, rtol=0):
                continue
            for sign in (1, -1):
                change = sign * (q @ inverse) - q
                if np.max(abs(change - np.rint(change))) > 1e-9:
                    continue
                image = (sign * grid @ np.rint(step).astype(int)) % m.mesh
                smallest = np.minimum(smallest, np.ravel_multi_index(image.T, tuple(m.mesh)))
        return np.unique(smallest, return_counts=True)

    def linewidth(self, q, temperature, *, sigma):
        """Four-phonon linewidths of all branches at q.

        Parameters
        ----------
        q
            Reduced wavevector.
        temperature
            Temperature in K, or a sequence that returns a list and shares the vertices.
        sigma
            Gaussian width in THz. Linear tetrahedra are not available. Symmetry
            lets a pair of phonons scatter into an equivalent pair at exactly
            the same energy, and a tetrahedron with that energy at all four
            corners has an infinite weight.

        Returns
        -------
        FourPhononWidths
            Half widths in THz, or a list for several temperatures.
        """
        if sigma is None or not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("four-phonon rates need a positive Gaussian width sigma in THz")
        m = self.engine
        temperatures = np.atleast_1d(np.asarray(temperature, float))
        q = np.asarray(q, float)
        f, _ = m._modes(q)
        d = len(f)
        prepared = self._prepare(q)
        total = np.zeros((len(temperatures), 3, d))
        fb = self._mesh[1]
        for index, copies in zip(*self._first_partners(q), strict=True):
            fa, fc = fb[index], prepared[2][1][self._sum_index(index)]
            strength = abs(self._vertices(q, index, prepared)) ** 2
            weights = self._weights(f, fa, fb, fc, sigma)
            for t, value in enumerate(temperatures):
                na, nb, nc = (occupation(x, value, m.cutoff) for x in (fa, fb, fc))
                total[t] += copies * np.array(quartic_rates(strength, na, nb, nc, weights))
        result = [FourPhononWidths(f.copy(), *(average_multiplets(x, f) for x in row)) for row in total]
        return result if np.ndim(temperature) else result[0]

    def _weights(self, f, fa, fb, fc, sigma):
        """Delta functions of splitting, redistribution and recombination, [p2, mode, a, b, c]."""
        d = len(f)
        both = fb[:, :, None] + fc[:, None, :]
        gap = fc[:, None, :] - fb[:, :, None]
        down = (f[:, None] - fa).ravel()
        up = (f[:, None] + fa).ravel()

        def line(sample, energy):
            x = (sample.reshape(1, d, d, 1, 1) - energy[:, None, None]) / sigma
            return np.exp(-0.5 * x * x) / (np.sqrt(2 * np.pi) * sigma)

        return [line(down, both), line(up, both), line(up, gap)]
