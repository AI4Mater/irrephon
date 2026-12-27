"""Four-phonon rates checked against number states, a doubled cell and direct sums."""

import unittest
from itertools import product

import numpy as np

from benchmarks.check_self_energy import silicon
from benchmarks.reproduce_order import bond_model
from irrephon.anharmonic.four_phonon import FourPhonon, quartic_rates
from irrephon.anharmonic.self_energy import SelfEnergy, vertex
from irrephon.anharmonic.transport import Transport
from irrephon.derivatives.interpolate import OrderInterpolator
from irrephon.derivatives.order import OrderMesh
from irrephon.harmonic.dynamical import Pair
from irrephon.harmonic.modes import KB, H
from irrephon.symmetry.structure import Crystal

from .test_gruneisen import bond_interpolator, spring_pairs


def gauss(x, sigma):
    return np.exp(-0.5 * (x / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)


def number_state_width(f, temperature, sigma, psi, powers):
    """Golden rule for mode 0 from matrix elements of psi times a product of (a + a†)."""
    levels = 60
    n = np.arange(levels)
    x = np.diag(np.sqrt(n[1:]), 1)
    x = x + x.T
    means = 1 / np.expm1(H * f / (KB * temperature))

    def drift(mean):
        jumps = []
        for mode, power in enumerate(powers):
            average = mean if mode == 0 else means[mode]
            p = (average / (1 + average)) ** n / (1 + average)
            m = np.linalg.matrix_power(x, power) ** 2
            # Probability-weighted strength of each change of the number of phonons.
            jumps.append({
                k: sum(p[i] * m[i, i + k] for i in range(max(0, -k), levels - power - 1))
                for k in range(-power, power + 1, 2)
            })
        total = 0.0
        for change in product(*jumps):
            strength = np.prod([j[k] for j, k in zip(jumps, change, strict=True)])
            total += change[0] * strength * gauss(np.dot(change, f), sigma) / H
        return 4 * np.pi**2 / H * psi**2 * total

    # The population obeys dn/dt = -4 pi width (n - n0), which is linear in n.
    return -(drift(means[0] + 0.1) - drift(means[0])) / 0.1 / (4 * np.pi)


def quartic_silicon(scale=200.0):
    c, cells, _, _ = silicon()
    model = OrderMesh(c, 2 * np.eye(3, dtype=int), 4)
    _, tensor = bond_model(c, cells, 4)
    return OrderInterpolator(model, scale * model.project({o.indices: tensor(o.points) for o in model.orbits}))


def engine(mesh, average=True):
    c, cells, k, g = silicon()
    cubic = bond_interpolator(c, 2 * np.eye(3), cells, g)
    return SelfEnergy(cubic, spring_pairs(cells, k), np.array(mesh), average=average)


class RateTests(unittest.TestCase):
    def test_prefactors_from_number_states(self):
        t, sigma, psi = 60.0, 0.15, 2e-4
        cases = [  # splitting, redistribution, recombination, then with a repeated partner
            ([5.0, 0.9, 3.2, 0.95], (1, 1, 1, 1)), ([2.0, 3.0, 1.4, 3.55], (1, 1, 1, 1)),
            ([1.0, 1.2, 1.1, 3.35], (1, 1, 1, 1)), ([5.0, 0.9, 3.25], (1, 2, 1)),
            ([2.0, 2.55, 3.0], (1, 2, 1)), ([1.0, 1.2, 3.35], (1, 2, 1)),
        ]
        for f, powers in cases:
            with self.subTest(frequencies=f, powers=powers):
                f = np.array(f)
                partners = [m for m, k in enumerate(powers) for _ in range(k)][1:]
                orders = set(product(partners, repeat=3))
                orders = [o for o in orders if sorted(o) == partners]
                # Every order of the four legs carries the same share of the coupling.
                share = psi / (4 * len(orders))
                strength = np.zeros((1, 1, len(f), len(f), len(f)))
                for o in orders:
                    strength[(0, 0, *o)] = share**2
                n = 1 / np.expm1(H * f / (KB * t))
                a, b, c = f[:, None, None], f[None, :, None], f[None, None, :]
                weights = [gauss(e, sigma)[None, None] for e in (f[0] - a - b - c, f[0] + a - b - c, f[0] + a + b - c)]
                width = sum(quartic_rates(strength, n, n[None], n[None], weights))[0]
                expected = number_state_width(f, t, sigma, psi, powers)
                self.assertGreater(expected, 0)
                np.testing.assert_allclose(width, expected, rtol=1e-7)

    def test_vertices_equal_the_direct_sum(self):
        # A random tensor on a small mesh has ambiguous images, a bond model has none.
        c, *_ = silicon()
        model = OrderMesh(c, 2 * np.eye(3, dtype=int), 4)
        random = OrderInterpolator(model, np.random.default_rng(1).normal(size=model.count))
        q, first = np.array([0.13, 0.21, -0.3]), np.array([0.5, 0, 0])  # second mesh point
        for quartic, needed in ((random, True), (quartic_silicon(), False)):
            self.assertEqual(quartic._needs_projection, needed)
            for average in (True, False):
                e = engine([2, 1, 1], average)
                four = FourPhonon(e, quartic)
                values = four._vertices(q, 1, four._prepare(q))
                for p, value in zip(e.points, values, strict=True):
                    points = [-q, first, p, q - first - p]
                    legs = [e._modes(q)[1].conj(), *(e._modes(x)[1] for x in points[1:])]
                    expected = vertex(quartic.tensor(points, packing=four._packing), legs, e.nq)
                    np.testing.assert_allclose(value, expected, atol=1e-12 * abs(expected).max())

    def test_doubled_cell_gives_the_same_widths(self):
        # Two wavevectors of the primitive cell become the zone centre of a doubled cell.
        quartic, small = quartic_silicon(), engine([2, 1, 1])
        c = small.crystal
        double = np.diag([2, 1, 1])
        shifts = np.array([[0, 0, 0], [1, 0, 0]])
        crystal = Crystal(
            c.lattice @ double, c.species * 2,
            np.vstack([(c.frac + r) / [2, 1, 1] for r in shifts]), np.tile(c.masses, 2),
        )
        pairs = []
        for r, p in product(range(2), small.pairs):
            target = np.rint(shifts[r] + p.cell).astype(int)
            pairs.append(Pair(p.kappa + 2 * r, p.kappa_prime + 2 * (target[0] % 2),
                              np.array([target[0] // 2, target[1], target[2]]), p.phi))
        waves = shifts / 2
        dense = np.zeros((12,) * 4, complex)
        for i in product(range(2), repeat=3):
            last = -sum(i) % 2
            block = quartic.tensor(waves[[*i, last]], packing="weighted")
            for r in product(range(2), repeat=4):
                sign = (-1) ** np.dot([*i, last], r)
                dense[tuple(slice(6 * x, 6 * x + 6) for x in r)] += sign * block / 8
        model = OrderMesh(crystal, np.eye(3, dtype=int), 4)
        folded = OrderInterpolator.from_tensors(model, {(0,) * 4: dense})
        cubic = OrderMesh(crystal, np.eye(3, dtype=int), 3)
        large = SelfEnergy(OrderInterpolator(cubic, np.zeros(cubic.count)), pairs, np.ones(3, int))
        four = FourPhonon(small, quartic)
        parts = [four.linewidth(q, 300.0, sigma=0.8) for q in waves]
        whole = FourPhonon(large, folded).linewidth(np.zeros(3), 300.0, sigma=0.8)
        order = np.argsort(np.concatenate([x.frequencies for x in parts]), kind="stable")
        self.assertGreater(whole.hwhm.max(), 1e-4)
        np.testing.assert_allclose(
            np.concatenate([x.frequencies for x in parts])[order], whole.frequencies, atol=1e-7)
        for name in ("splitting", "redistribution", "recombination"):
            np.testing.assert_allclose(np.concatenate([getattr(x, name) for x in parts])[order],
                                       getattr(whole, name), atol=1e-9 * whole.hwhm.max())


class TransportTests(unittest.TestCase):
    def test_symmetry_and_conductivity(self):
        e, quartic = engine([3, 3, 3]), quartic_silicon()
        full, reduced = FourPhonon(e, quartic), FourPhonon(e, quartic, symmetry=True)
        q = e.points[4]
        self.assertLess(len(reduced._first_partners(q)[0]), e.nq)
        a, b = (x.linewidth(q, [300.0, 900.0], sigma=0.7) for x in (full, reduced))
        for x, y in zip(a, b, strict=True):
            np.testing.assert_allclose(x.hwhm, y.hwhm, rtol=1e-9)
        self.assertGreater(a[1].hwhm.max(), a[0].hwhm.max())
        # Some modes of this small mesh scatter from the boundary only.
        options = dict(sigma=0.7, lbte=True, boundary_mfp_um=0.1)
        four = Transport(e, symmetry=True, four_phonon=reduced).solve(900.0, **options)
        three = Transport(e, symmetry=True).solve(900.0, **options)
        np.testing.assert_allclose(four.rates, three.rates + 4 * np.pi * four.four_phonon, rtol=1e-12)
        np.testing.assert_allclose(four.hwhm, three.hwhm)
        self.assertLess(four.rta[0, 0], three.rta[0, 0])
        self.assertLess(four.kappa[0, 0], three.kappa[0, 0])

    def test_broken_symmetry_is_rejected(self):
        # This coupling keeps translations and permutations but singles out the x direction.
        e = engine([2, 2, 2])
        model = OrderMesh(e.crystal, 2 * np.eye(3, dtype=int), 4)
        x = np.array([1.0, 0, 0, -1, 0, 0])
        block = 200 * np.einsum("i,j,k,l->ijkl", x, x, x, x)
        quartic = OrderInterpolator.from_tensors(model, {key: block for key in model.ordered_keys()})
        with self.assertRaisesRegex(ValueError, "order-4 tensor breaks the crystal symmetry"):
            FourPhonon(e, quartic, symmetry=True)
        four = FourPhonon(e, quartic)
        with self.assertRaisesRegex(ValueError, "order-4 tensor breaks the crystal symmetry"):
            Transport(e, symmetry=True, four_phonon=four)
        # Without the reduction the anisotropic model is valid.
        kappa = Transport(e, four_phonon=four).solve(300.0, sigma=1.0, boundary_mfp_um=1.0).rta
        self.assertGreater(kappa[1, 1], 2 * kappa[0, 0])

    def test_rejected_input(self):
        e, quartic = engine([2, 2, 2]), quartic_silicon()
        four = FourPhonon(e, quartic)
        with self.assertRaisesRegex(ValueError, "same SelfEnergy"):
            Transport(engine([2, 2, 2]), four_phonon=four)
        # Exact resonances between symmetry-equivalent pairs have no finite tetrahedron weight.
        for sigma in (0.0, None):
            with self.assertRaisesRegex(ValueError, "Gaussian"):
                four.linewidth(np.zeros(3), 300.0, sigma=sigma)
        with self.assertRaisesRegex(ValueError, "Gaussian"):
            Transport(e, four_phonon=four).solve(300.0)
        c, *_ = silicon()
        cubic = OrderMesh(c, np.eye(3, dtype=int), 3)
        with self.assertRaisesRegex(ValueError, "fourth-order"):
            FourPhonon(e, OrderInterpolator(cubic, np.zeros(cubic.count)))


if __name__ == "__main__":
    unittest.main()
