"""Anharmonic free energy against an exact oscillator and against bond correlations in real space."""

import unittest

import numpy as np
from scipy.optimize import minimize

from irrephon import (
    HarmonicModel,
    OrderInterpolator,
    OrderMesh,
    Quasiharmonic,
    SelfEnergy,
    anharmonic_properties,
    design_strains,
    fit_strain_energy,
    thermal_properties,
)
from irrephon.anharmonic.elastic import deformed_crystal
from irrephon.anharmonic.free_energy import bubble_occupations
from irrephon.anharmonic.self_energy import bubble_kernel
from irrephon.harmonic.modes import EV_OVER_AMU_TO_THZ2, KB, H, occupation
from irrephon.symmetry.structure import Crystal, diamond

from .test_gruneisen import spring_pairs
from .test_higher_strain import pack
from .test_quasiharmonic import fcc
from .test_self_energy import oscillator

CUBIC, QUARTIC = -35.0, 90.0


def exact_free_energy(k2, k3, k4, mass, temperatures, size=90):
    """Free energy of k2 x²/2 + k3 x³/6 + k4 x⁴/24 from the levels in a basis of number states."""
    freq = np.sqrt(k2 / mass * EV_OVER_AMU_TO_THZ2)
    length = np.sqrt(H * freq / (2 * k2))
    a = np.diag(np.sqrt(np.arange(1, size + 8)), 1)
    x = (a + a.T) * length
    v = k3 / 6 * x @ x @ x + k4 / 24 * x @ x @ x @ x
    levels = np.linalg.eigvalsh((np.diag(H * freq * (np.arange(size + 8) + 0.5)) + v)[:size, :size])
    return np.array([levels[0] - KB * t * np.log(np.exp(-(levels - levels[0]) / (KB * t)).sum()) for t in temperatures])


def tensor_power(v, order):
    out = v
    for _ in range(order - 1):
        out = np.multiply.outer(out, v)
    return out


def bonded_crystal(shift=0.0):
    """Zincblende crystal, its four bonds per cell, their directions and springs.

    A shift of the second atom along the threefold axis leaves this atom one free coordinate.
    """
    c = diamond(5.43)
    c = Crystal(c.lattice, ["Si", "Ge"], c.frac + [[0, 0, 0], [shift] * 3], [28.0, 72.6])
    cells = np.vstack([np.zeros(3, int), -np.eye(3, dtype=int)])
    axes = (cells + c.frac[1] - c.frac[0]) @ c.lattice.T
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    return c, cells, axes, 1.2 * np.eye(3) + 7.5 * axes[:, :, None] * axes[:, None, :]


def bond_tensor(cells, axes, order, strength):
    """Mixed derivatives of Σ strength s^order / order! with the stretch s of each bond along its axis."""

    def tensor(points):
        legs = [np.hstack([-axes, np.exp(2j * np.pi * cells @ q)[:, None] * axes]) for q in points]
        letters = "ijkl"[:order]
        return strength * np.einsum(",".join("b" + x for x in letters) + "->" + letters, *legs)

    return tensor


def real_space(mesh, temperature, shift):
    """Loop, tadpole and bubble per cell from the stretch correlations C(τ) of all bonds in a supercell.

    The cubic part of the free energy is -½ ∫ dτ ⟨V(τ) V(0)⟩ over imaginary time, with the averages of
    Gaussian variables ⟨x³ y³⟩ = 6 C³ + 9 ⟨x²⟩ C ⟨y²⟩.
    """
    c, cells, axes, springs = bonded_crystal(shift)
    copies = np.indices(mesh).reshape(3, -1).T
    n = len(copies)
    hessian = np.zeros((6 * n, 6 * n))
    stretch = []
    for i, origin in enumerate(copies):
        for cell, axis, spring in zip(cells, axes, springs, strict=True):
            j = np.ravel_multi_index((origin + cell) % mesh, mesh)
            move = np.zeros((3, 6 * n))
            move[:, 6 * i : 6 * i + 3] -= np.eye(3)
            move[:, 6 * j + 3 : 6 * j + 6] += np.eye(3)
            hessian += move.T @ spring @ move
            stretch.append(axis @ move)
    root = np.sqrt(np.tile(np.repeat(c.masses, 3), n))
    values, vectors = np.linalg.eigh(hessian / np.outer(root, root) * EV_OVER_AMU_TO_THZ2)
    keep = values > 1e-6
    f = np.sqrt(values[keep])
    modes = np.array(stretch) @ (vectors[:, keep] / root[:, None]) * np.sqrt(H * EV_OVER_AMU_TO_THZ2 / (2 * f))
    beta = 1 / (KB * temperature)

    def correlation(tau):
        x = H * f
        weight = (np.exp(-x * tau) + np.exp(-x * (beta - tau))) / -np.expm1(-x * beta)
        return modes * weight @ modes.T

    variance = np.diag(correlation(0.0))
    nodes, weights = np.polynomial.legendre.leggauss(60)
    ring = drop = 0.0
    for x, w in zip(nodes, weights):
        now = correlation(beta * (x + 1) / 2)
        ring -= beta / 4 * w * (CUBIC / 6) ** 2 * 6 * (now**3).sum()
        drop -= beta / 4 * w * (CUBIC / 6) ** 2 * 9 * variance @ now @ variance
    return QUARTIC / 24 * 3 * (variance**2).sum() / n, drop / n, ring / n


def engine(mesh, fit, shift=0.0):
    c, cells, axes, springs = bonded_crystal(shift)
    cubic = OrderInterpolator(*pack(c, np.diag(fit), 3, bond_tensor(cells, axes, 3, CUBIC)))
    return SelfEnergy(cubic, spring_pairs(cells, springs), mesh)


class FreeEnergyTests(unittest.TestCase):
    def test_exact_oscillator(self):
        cubic, pairs, fit = oscillator()
        quartic = OrderInterpolator(*fit)
        temperatures = [40.0, 300.0, 900.0]
        result = anharmonic_properties(SelfEnergy(cubic, pairs, [1, 1, 1]), temperatures, quartic=quartic)
        # The perturbation is even in k3 and linear in k4, so the exact levels give it as a limit.
        mass = 12 * 16 / 28
        base = exact_free_energy(2, 0, 0, mass, temperatures)
        s = 0.02

        def second_order(k3, k4):
            plus, half = (exact_free_energy(2, x * k3, x * x * k4, mass, temperatures) - base for x in (s, s / 2))
            return (16 * half - plus) / (3 * s * s)

        np.testing.assert_allclose(result.loop, second_order(0, 9), rtol=1e-5)
        np.testing.assert_allclose(result.bubble + result.tadpole, second_order(7, 0), rtol=1e-5)
        np.testing.assert_allclose(result.free_energy, second_order(7, 9), rtol=1e-5)

    def test_bonds_in_real_space(self):
        mesh, shift = (2, 2, 2), 0.02
        c, cells, axes, _ = bonded_crystal(shift)
        quartic = OrderInterpolator(*pack(c, np.diag(mesh), 4, bond_tensor(cells, axes, 4, QUARTIC)))
        calc = engine(mesh, mesh, shift)
        temperatures = [50.0, 300.0, 1000.0]
        full = anharmonic_properties(calc, temperatures, quartic=quartic, symmetry=False)
        short = anharmonic_properties(calc, temperatures, quartic=quartic)
        expected = np.array([real_space(mesh, t, shift) for t in temperatures]).T
        for result in (full, short):
            np.testing.assert_allclose([result.loop, result.tadpole, result.bubble], expected, rtol=1e-9)
        self.assertGreater(abs(full.tadpole).min(), 1e-3 * abs(full.bubble).min())

    def test_thermal_expansion_of_exact_oscillators(self):
        """A tetragonal crystal of uncoupled oscillators along c, whose constants depend on the strain.

        With cubic and quartic constants of size x and x², the quasiharmonic strain is wrong by x² and the
        corrected one by x⁴.
        """
        c = Crystal(np.diag([4.0, 4.0, 5.0]), ["C", "O"], [[0, 0, 0], [0, 0, 0.3]], [12.0, 16.0])
        v = np.array([0, 0, -1.0, 0, 0, 1])
        mass, mesh = 12 * 16 / 28, np.eye(3, dtype=int)

        temperatures = [0.0, 300.0]

        def constants(e, size):
            a, z = e[0, 0], e[2, 2]
            return 2 - 9 * z - 4 * a + 20 * z * z, size * (4 + 30 * z), size**2 * (14 - 100 * a)

        def energy(e):
            a, z = e[0, 0], e[2, 2]
            return 60 * a * a + 40 * z * z + 25 * a * z - 90 * z**3

        def phonons(e):
            pairs = spring_pairs(np.zeros((1, 3), int), [np.diag([3.0, 3.0, constants(e, 1)[0]])])
            return HarmonicModel(deformed_crystal(c, e), pairs)

        def anharmonic(e, size):
            cubic, quartic = (
                OrderInterpolator(*pack(deformed_crystal(c, e), mesh, n, lambda _, n=n, k=k: k * tensor_power(v, n)))
                for n, k in zip((3, 4), constants(e, size)[1:], strict=True)
            )
            return anharmonic_properties(SelfEnergy(cubic, phonons(e), [1, 1, 1]), temperatures, quartic=quartic)

        def exact(t, size):
            def free(x):
                e = np.diag([x[0], x[0], x[1]])
                return energy(e) + exact_free_energy(*constants(e, size), mass, [max(t, 1.0)], size=60)[0]

            return minimize(free, [0.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-16}).x

        static = design_strains(c, 4, (0.01, 0.02), source="energy", symmetric=True)
        fit = fit_strain_energy(c, static, energies=[energy(e) for e in static], symmetric=True)
        cells = design_strains(c, 4, (0.005, 0.01), source="energy", symmetric=True)
        arguments = c, fit, [phonons(e) for e in cells], (1, 1, 1)
        few = design_strains(c, 2, (0.004,), source="energy", symmetric=True)

        def strain(t, size):
            results = [anharmonic(e, size) for e in few] if size else None
            state = Quasiharmonic(*arguments, order=4, symmetric=True, anharmonic=results).state(t)
            return np.diag(state.strain)[[0, 2]]

        for t in temperatures:
            harmonic = strain(t, 0)
            base = exact(t, 0) - harmonic  # rounding and fit
            before, after = (
                [np.linalg.norm(exact(t, x) - base - y(x)) for x in (1.0, 0.5)] for y in (lambda x: harmonic, lambda x: strain(t, x))
            )
            self.assertAlmostEqual(before[0] / before[1], 4, delta=0.8)
            self.assertAlmostEqual(after[0] / after[1], 16, delta=4)
        corrected = Quasiharmonic(*arguments, order=4, symmetric=True, anharmonic=[anharmonic(e, 1) for e in few])
        with self.assertRaisesRegex(ValueError, "no anharmonic result at 200 K"):
            corrected.state(200)
        with self.assertRaisesRegex(ValueError, "do not determine"):
            Quasiharmonic(*arguments, order=4, symmetric=True, anharmonic=[anharmonic(e, 1) for e in few[:2]])

    def test_expansion_and_elastic_constants_are_derivatives(self):
        """The coefficients of a state against differences between states and between strained cells."""
        model, temperatures = fcc(), np.array([299.0, 300.0, 301.0])
        k3, k4 = -12.0, 40.0
        axes = model.cells @ model.crystal.lattice.T
        axes /= np.linalg.norm(axes, axis=1)[:, None]

        def anharmonic(e):
            cell = deformed_crystal(model.crystal, e)
            scale = 1 + 4 * np.einsum("ia,ab,ib->i", axes, e, axes)

            def stretch(order, k):
                def tensor(points):
                    # Half the bonds, since the cells contain both directions.
                    legs = [(np.exp(2j * np.pi * model.cells @ q) - 1)[:, None] * axes for q in points]
                    letters = "ijkl"[:order]
                    return k / 2 * np.einsum("b," + ",".join("b" + x for x in letters) + "->" + letters, scale, *legs)

                return OrderInterpolator(*pack(cell, 2 * np.eye(3, dtype=int), order, tensor))

            engine = SelfEnergy(stretch(3, k3), model.phonons(e), [2, 2, 2])
            return anharmonic_properties(engine, temperatures, quartic=stretch(4, k4))

        static = design_strains(model.crystal, 4, (0.01, 0.02))
        fit = fit_strain_energy(model.crystal, static, stresses=[model.stress(e) for e in static])
        cells = design_strains(model.crystal, 2, (0.01,), source="energy")
        phonons, results = [model.phonons(e) for e in cells], [anharmonic(e) for e in cells]
        qha = Quasiharmonic(model.crystal, fit, phonons, (2, 2, 2), anharmonic=results)
        plain = Quasiharmonic(model.crystal, fit, phonons, (2, 2, 2))
        low, middle, high = (qha.state(t) for t in temperatures)
        rate = (high.strain - low.strain) / 2 @ np.linalg.inv(np.eye(3) + middle.strain)
        np.testing.assert_allclose(middle.expansion, rate, atol=1e-5 * abs(rate).max())
        self.assertGreater(abs(plain.state(300).expansion[0, 0] / middle.expansion[0, 0] - 1), 0.01)
        enthalpy = [s.free_energy + s.temperature * s.entropy for s in (low, high)]
        self.assertAlmostEqual((enthalpy[1] - enthalpy[0]) / 2 / middle.heat_capacity_stress, 1, 4)
        # Isothermal compression by a small pressure.
        squeezed = [qha.state(300, pressure=p) for p in (-0.01, 0.01)]
        bulk = -0.02 * middle.volume / (squeezed[1].volume - squeezed[0].volume)
        self.assertAlmostEqual(bulk / middle.bulk_modulus(), 1, 4)

    def test_occupation_gives_the_shift(self):
        # A change of the occupation of one mode changes the free energy by h times the frequency shift. The
        # external mode is far from the poles of the bubble, so the small broadening does not matter.
        rng = np.random.default_rng(3)
        f = np.array([3.0, 7.9, 12.3])
        n = np.array([0.31, 0.12, 0.05])
        psi = rng.normal(size=(3, 3, 3))
        psi = sum(psi.transpose(p) for p in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)))

        def energy(n):
            a, b, c = n[:, None, None], n[None, :, None], n[None, None, :]
            x, y, z = f[:, None, None], f[None, :, None], f[None, None, :]
            return -6 * (psi**2 * (((1 + a) * (1 + b + c) + b * c) / (x + y + z)
                                   + 3 * (a * (1 + b + c) - b * c) / (y + z - x))).sum()

        for i in range(3):
            step = 1e-5 * np.eye(3)[i]
            kernel = bubble_kernel(f[i], f[:, None], f[None, :], n[:, None], n[None, :], 1e-7)
            self.assertAlmostEqual((energy(n + step) - energy(n - step)) / 2e-5 / (18 * (psi[i] ** 2 * kernel).sum()), 1, 6)

    def test_thermal_factor(self):
        first, second, third = np.array([5.0, 9.0, 2.0]), np.array([2.0, 3.0, 4.0]), np.array([2.5, 6.0, 7.0])
        n1, n2, n3 = (occupation(x, 400.0, 1e-4) for x in (first, second, third))
        value = bubble_occupations(first, second, third, 400.0, 1e-4)
        direct = ((1 + n1) * (1 + n2 + n3) + n2 * n3) / (first + second + third)
        pole = second + third - first
        safe = pole != 0
        direct[safe] += 3 * (n1 * (1 + n2 + n3) - n2 * n3)[safe] / pole[safe]
        np.testing.assert_allclose(value[safe], direct[safe], rtol=1e-12)
        # The middle entry has f1 = f2 + f3 and is the limit of its neighbours.
        near = [bubble_occupations(first + d, second, third, 400.0, 1e-4)[1] for d in (-1e-4, 1e-4)]
        self.assertAlmostEqual(value[1], np.mean(near), 9)
        # No overflow at low temperature.
        cold = bubble_occupations(first, second, third, 0.01, 1e-4)
        np.testing.assert_allclose(cold, 1 / (first + second + third))

    def test_entropy_and_heat_capacity(self):
        cubic, pairs, fit = oscillator()
        quartic = OrderInterpolator(*fit)
        calc = SelfEnergy(cubic, pairs, [1, 1, 1])
        t = np.array([0.0, 200.0, 600.0])
        result = anharmonic_properties(calc, t, quartic=quartic)
        self.assertEqual((result.entropy[0], result.heat_capacity[0]), (0, 0))
        fine = [anharmonic_properties(calc, t[1:] + d, quartic=quartic) for d in (-0.5, 0.5)]
        slope = fine[1].free_energy - fine[0].free_energy
        np.testing.assert_allclose(result.entropy[1:], -slope, rtol=1e-5)
        np.testing.assert_allclose(result.heat_capacity[1:], t[1:] * (fine[1].entropy - fine[0].entropy), rtol=1e-5)
        np.testing.assert_allclose(result.energy, result.free_energy + t * result.entropy)
        # The entropy is the harmonic one at the shifted frequencies, -Σ h Δ dn/dT.
        for i in (1, 2):
            shifts = calc.shifts(np.zeros(3), t[i], epsilon=1e-6, quartic=quartic)
            n = [occupation(shifts.frequencies, t[i] + d, 1e-4) for d in (-0.01, 0.01)]
            self.assertAlmostEqual(result.entropy[i] / (-H * shifts.total @ (n[1] - n[0]) / 0.02), 1, 5)

    def test_loop_between_the_mesh_points_of_the_fit(self):
        # The shifts build the complete tensor of every pair of wavevectors. F = ¼ Σ (2n + 1) h Δ per cell.
        # Interactions between next neighbours lie on the boundary of the supercell, so the anchors differ.
        c, cells, axes, springs = bonded_crystal(0.02)
        model = OrderMesh(c, 2 * np.eye(3, dtype=int), 4)
        quartic = OrderInterpolator(model, np.random.default_rng(5).normal(size=model.count))
        self.assertTrue(quartic._needs_projection)
        cubic = engine([2, 1, 3], [2, 2, 2], 0.02).cubic
        loops = []
        for average in (True, False):
            calc = SelfEnergy(cubic, spring_pairs(cells, springs), [2, 1, 3], average=average)
            result = anharmonic_properties(calc, 300.0, quartic=quartic, symmetry=False)
            total = 0.0
            for q in calc.points:
                n = occupation(calc._modes(q)[0], 300.0, 1e-4)
                total += (2 * n + 1) @ calc._loop(q, 300.0, quartic) * H / 4 / calc.nq
            self.assertAlmostEqual(result.loop[0] / total, 1, 9)
            loops.append(total)
        self.assertGreater(abs(loops[0] / loops[1] - 1), 1e-3)

    def test_symmetry_on_a_finer_mesh(self):
        calc = engine([3, 3, 3], [2, 2, 2])
        short, full = (anharmonic_properties(calc, 300.0, symmetry=s) for s in (True, False))
        self.assertAlmostEqual(short.bubble[0] / full.bubble[0], 1, 9)
        # Symmetry fixes both atoms, so nothing pushes on the optical modes.
        self.assertLess(abs(full.tadpole[0]), 1e-12 * abs(full.bubble[0]))
        self.assertIsNone(short.entropy)
        with self.assertRaisesRegex(ValueError, "requires quartic"):
            short.free_energy
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            anharmonic_properties(calc, [-1.0])
        # A correction, small against the harmonic free energy of the same crystal.
        c, *_ = bonded_crystal()
        harmonic = thermal_properties(c, calc.pairs, [3, 3, 3], 300.0).energy[0]
        self.assertLess(abs(full.bubble[0]), 0.1 * harmonic)


if __name__ == "__main__":
    unittest.main()
