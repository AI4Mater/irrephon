"""Elastic energy and quasiharmonic equilibrium against closed forms and brute force."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from irrephon import (
    HarmonicModel,
    Quasiharmonic,
    design_strains,
    fit_strain_energy,
    read_elastic,
    thermal_properties,
    write_elastic_inputs,
)
from irrephon.anharmonic.elastic import (
    GPA,
    STRAINS,
    StrainInvariants,
    cauchy_stress,
    components,
    deformed_crystal,
    sound_velocities,
)
from irrephon.harmonic.dynamical import Pair
from irrephon.io.vasp import outcar_header
from irrephon.symmetry.structure import Crystal, perovskite


class Morse:
    """One atom per cell with Morse bonds, each at rest in the reference cell."""

    def __init__(self, lattice, cells, depths, mass=20.0, width=1.6):
        self.crystal = Crystal(np.asarray(lattice, float), ["X"], [[0, 0, 0]], [mass])
        self.cells = np.array([s * np.array(c) for c in cells for s in (1, -1)])
        self.depths = np.repeat(depths, 2)
        self.width = width
        self.rest = np.linalg.norm(self.cells @ self.crystal.lattice.T, axis=1)

    def _bonds(self, strain):
        r = self.cells @ self.crystal.lattice.T @ (np.eye(3) + strain)
        d = np.linalg.norm(r, axis=1)
        e = np.exp(-self.width * (d - self.rest))
        return r, d, e

    def energy(self, strain):
        e = self._bonds(strain)[2]
        return 0.5 * np.sum(self.depths * (1 - e) ** 2)

    def _slopes(self, strain):
        r, d, e = self._bonds(strain)
        return r, d, 2 * self.width * self.depths * (1 - e) * e, 2 * self.width**2 * self.depths * e * (2 * e - 1)

    def stress(self, strain):
        """Virial stress in GPa."""
        r, d, first, _ = self._slopes(strain)
        volume = np.linalg.det((np.eye(3) + strain) @ self.crystal.lattice)
        return GPA * 0.5 * np.einsum("i,ia,ib->ab", first / d, r, r) / volume

    def phonons(self, strain):
        r, d, first, second = self._slopes(strain)
        n = r / d[:, None]
        outer = np.einsum("ia,ib->iab", n, n)
        phi = -(second[:, None, None] * outer + (first / d)[:, None, None] * (np.eye(3) - outer))
        pairs = [Pair(0, 0, c, p) for c, p in zip(self.cells, phi)]
        pairs.append(Pair(0, 0, np.zeros(3, int), -phi.sum(axis=0)))
        return HarmonicModel(deformed_crystal(self.crystal, strain), pairs)


def tetragonal():
    return Morse(np.diag([3.0, 3.0, 3.6]), [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1)],
                 [0.8, 0.8, 0.5, 0.5, 0.5, 0.35, 0.35, 0.35, 0.35])


def fcc():
    lattice = 1.8 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    return Morse(lattice, [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, -1, 0), (1, 0, -1), (0, 1, -1)], [0.6] * 6)


class ElasticTests(unittest.TestCase):
    def test_number_of_strain_derivatives(self):
        """Mathis et al. count 3, 6 and 11 for a cubic crystal."""
        self.assertEqual(StrainInvariants(perovskite(), 4).counts, [1, 1, 3, 6, 11])
        self.assertEqual(StrainInvariants(tetragonal().crystal, 2).counts, [1, 2, 6])
        self.assertEqual(StrainInvariants(tetragonal().crystal, 3, symmetric=True).counts, [1, 2, 3, 4])
        triclinic = Crystal([[3, 0.4, 0.2], [0.1, 3.3, 0.5], [0.3, 0.2, 3.9]], ["X"], [[0, 0, 0]], [1.0])
        self.assertEqual(StrainInvariants(triclinic, 2).counts, [1, 6, 21])

    def test_energies_and_stresses_agree(self):
        for model in (fcc(), tetragonal()):
            fits = {}
            for source, key, f in (("energy", "energies", model.energy), ("stress", "stresses", model.stress)):
                strains = design_strains(model.crystal, 4, (0.002, 0.004), source=source)
                fits[source] = fit_strain_energy(model.crystal, strains, **{key: [f(e) for e in strains]})
                self.assertLess(fits[source].residual, 1e-4)
            self.assertLess(len(design_strains(model.crystal)), len(design_strains(model.crystal, source="energy")))
            a, b = (fits[k].elastic_constants() for k in ("energy", "stress"))
            np.testing.assert_allclose(a, b, atol=1e-3 * abs(b).max())
            rng = np.random.default_rng(1)
            x = rng.normal(size=(3, 3))
            strain = 0.002 * (x + x.T) / np.linalg.norm(x + x.T)
            np.testing.assert_allclose(fits["stress"].stress(strain), model.stress(strain), atol=2e-3)

    def test_derivatives_are_directional_derivatives(self):
        model, h = tetragonal(), 1e-2
        strains = design_strains(model.crystal, 4, (0.01, 0.02))
        fit = fit_strain_energy(model.crystal, strains, stresses=[model.stress(e) for e in strains])
        a, b = STRAINS[2], STRAINS[4]
        value = [fit.expand(h * (i * a + j * b))[0] for i, j in ((0, 1), (0, 0), (0, -1))]
        second = fit.derivative(b, b)
        fourth = fit.derivative(b, b, b, b)
        self.assertAlmostEqual((value[0] - 2 * value[1] + value[2]) / h**2, second + h**2 / 12 * fourth, places=6)
        self.assertAlmostEqual(fit.derivative(a, b), 0, places=9)
        self.assertAlmostEqual(fit.derivative(a, b, b), fit.derivative(b, a, b), places=9)

    def test_sound_velocities_under_stress_match_phonons(self):
        """The slope of the acoustic branches in a stressed static crystal."""
        model = tetragonal()
        strains = design_strains(model.crystal, 4, (0.02, 0.04))
        fit = fit_strain_energy(model.crystal, strains, stresses=[model.stress(e) for e in strains])
        strain = np.array([[0.006, 0.002, 0.0], [0.002, -0.004, 0.003], [0.0, 0.003, 0.008]])
        phonons = model.phonons(strain)
        cell = phonons.crystal.lattice
        density = 20.0 * 1.66053906660 / np.linalg.det(cell)
        for direction in ([1, 0, 0], [1, 2, 3]):
            k = 1e-4 * np.array(direction) / np.linalg.norm(direction)
            expected = phonons.frequencies(cell.T @ k) / 1e-4 * 100  # THz Å to m/s
            speeds, _ = sound_velocities(fit.elastic_constants(strain), fit.stress(strain), density, direction)
            np.testing.assert_allclose(speeds, expected, rtol=2e-3)

    def test_rejected_input(self):
        model = fcc()
        with self.assertRaisesRegex(ValueError, "do not determine"):
            fit_strain_energy(model.crystal, [np.zeros((3, 3))], energies=[0.0], order=2)
        with self.assertRaisesRegex(ValueError, "either energies or stresses"):
            fit_strain_energy(model.crystal, [np.zeros((3, 3))])
        with self.assertRaisesRegex(ValueError, "amplitudes"):
            design_strains(model.crystal, 4, (0.01,))


class ElasticFileTests(unittest.TestCase):
    def test_vasp_round_trip(self):
        model = tetragonal()
        with tempfile.TemporaryDirectory() as tmp:
            for source in ("stress", "energy"):
                root = Path(tmp) / source
                strains = write_elastic_inputs(model.crystal, root, 2, (0.004,), source=source)
                for i, e in enumerate(strains):
                    folder = root / f"e{i:03d}"
                    s = -10 * model.stress(e)
                    kbar = [s[0, 0], s[1, 1], s[2, 2], s[0, 1], s[1, 2], s[0, 2]]
                    text = outcar_header(Crystal.from_poscar(folder / "POSCAR", masses={"X": 20.0}).lattice)
                    text += "  in kB  " + " ".join(f"{x:.5f}" for x in kbar) + "\n"
                    text += f"  free  energy   TOTEN  =   {model.energy(e):.8f} eV\n TOTAL-FORCE\n Elapsed time (sec): 1\n"
                    (folder / "OUTCAR").write_text(text)
                values = [model.stress(e) if source == "stress" else model.energy(e) for e in strains]
                key = "stresses" if source == "stress" else "energies"
                expected = fit_strain_energy(model.crystal, strains, order=2, **{key: values}).elastic_constants()
                np.testing.assert_allclose(read_elastic(root).elastic_constants(), expected, atol=0.02)
            good = (root / "e001/OUTCAR").read_text()
            (root / "e001/OUTCAR").write_text("   NSW    =     50\n   IBRION =      2\n" + good)
            with self.assertRaisesRegex(ValueError, "no finished relaxation"):
                read_elastic(root)
            (root / "e001/OUTCAR").write_text((root / "e000/OUTCAR").read_text())
            with self.assertRaisesRegex(ValueError, "another cell"):
                read_elastic(root)


class QuasiharmonicTests(unittest.TestCase):
    MESH = (4, 4, 4)

    def build(self, model, symmetric=False, order=3):
        strains = design_strains(model.crystal, 4, (0.0075, 0.015), symmetric=symmetric)
        energy = fit_strain_energy(model.crystal, strains, stresses=[model.stress(e) for e in strains], symmetric=symmetric)
        cells = design_strains(model.crystal, order, (0.005, 0.01), source="energy", symmetric=symmetric)
        phonons = [model.phonons(e) for e in cells]
        return Quasiharmonic(model.crystal, energy, phonons, self.MESH, order=order, symmetric=symmetric)

    def free_energy(self, model, strain, t):
        phonons = model.phonons(strain)
        return model.energy(strain) + thermal_properties(phonons.crystal, phonons, self.MESH, t).free_energy[0]

    def test_expansion_of_a_tetragonal_crystal(self):
        """Minimize the free energy directly over both lattice parameters."""
        from scipy.optimize import minimize

        model = tetragonal()
        qha, small = self.build(model), self.build(model, symmetric=True)

        def lengths(t):
            f = lambda x: self.free_energy(model, 0.01 * np.diag([x[0], x[0], x[1]]), t)
            return 0.01 * minimize(f, [0.1, 0.1], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-14)).x

        t, h = 300.0, 30.0
        state = qha.state(t)
        low, x, high = (lengths(u) for u in (t - h, t, t + h))
        np.testing.assert_allclose(np.diag(state.strain)[[0, 2]], x, atol=5e-7)
        np.testing.assert_allclose(np.diag(state.expansion)[[0, 2]], (high - low) / (2 * h) / (1 + x), rtol=5e-3)
        self.assertGreater(abs(state.expansion[2, 2] / state.expansion[0, 0] - 1), 0.05)
        np.testing.assert_allclose(small.state(t).strain, state.strain, atol=5e-7)
        self.assertIsNone(small.state(t).isothermal)

    def test_thermodynamic_identities(self):
        """Derivatives of the equilibrium state along temperature, pressure and strain."""
        qha = self.build(tetragonal())
        t, h = 250.0, 0.5
        state = qha.state(t, pressure=1.0)
        np.testing.assert_allclose(state.stress, -np.eye(3), atol=1e-9)
        low, high = (qha.state(t + s * h, pressure=1.0) for s in (-1, 1))
        self.assertAlmostEqual(np.trace(state.expansion) * 1e5, (high.volume - low.volume) / (2 * h * state.volume) * 1e5, places=4)
        self.assertAlmostEqual(t * (high.entropy - low.entropy) / (2 * h) / state.heat_capacity_stress, 1, places=5)
        self.assertGreater(state.heat_capacity_stress, state.heat_capacity)
        # Stress response of a strain added to the equilibrium cell.
        x = np.random.default_rng(2).normal(size=(3, 3))
        x = 1e-5 * (x + x.T)
        rest = np.linalg.det(qha.crystal.lattice)
        at = qha._expand(t)
        stresses = []
        for sign in (1, -1):
            # Right stretch of (1 + x) applied to the equilibrium cell, turned back to a symmetric strain.
            f = (np.eye(3) + sign * x) @ (np.eye(3) + state.strain)
            u, s, v = np.linalg.svd(f)
            strain, turn = v.T * s @ v - np.eye(3), u @ v
            stresses.append(turn @ cauchy_stress(at(strain)[0][1], strain, rest) @ turn.T * GPA)
        change = components((stresses[0] - stresses[1]) / 2)
        voigt = np.array([1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])
        np.testing.assert_allclose(change, voigt * (state.stiffness() @ (voigt * components(x))), rtol=1e-4)

    def test_adiabatic_constants(self):
        """At fixed entropy a compressed crystal heats up, which raises the bulk modulus by cp/cv."""
        state = self.build(fcc()).state(400.0)
        alpha = np.trace(state.expansion)
        ratio = state.bulk_modulus(adiabatic=True) / state.bulk_modulus()
        self.assertAlmostEqual(ratio, state.heat_capacity_stress / state.heat_capacity, places=9)
        excess = 400.0 * alpha**2 * state.bulk_modulus() / GPA * state.volume
        self.assertAlmostEqual(excess / (state.heat_capacity_stress - state.heat_capacity), 1, places=9)
        self.assertAlmostEqual(state.adiabatic[3, 3], state.isothermal[3, 3], places=9)
        speeds, _ = state.sound_velocities([1, 0, 0])
        self.assertAlmostEqual(speeds[2] ** 2 * state.density / 1e6, state.adiabatic[0, 0], places=8)

    def test_phonons_from_force_constants(self):
        """Cubic to quintic tensors give the phonons of the strained cell to the order they cover."""
        from irrephon import StrainedPhonons
        from irrephon.harmonic.dynamical import dynamical_matrix, eigenvalues_to_thz

        from .test_higher_strain import graphene_model

        response, hessian = graphene_model(np.diag([2, 2, 1]))
        crystal, q = response.cubic.crystal, [0.2, 0.1, 0]
        errors = []
        for source in (response.first, response):
            row = []
            for t in (0.02, 0.01):
                strained = StrainedPhonons(source, t)
                exact = eigenvalues_to_thz(np.linalg.eigvalsh(dynamical_matrix(crystal, hessian(t), q)))
                row.append(np.max(abs(strained.frequencies(q) - exact)))
            errors.append(row)
            np.testing.assert_allclose(strained.crystal.lattice, (np.eye(3) + t * response.strain) @ crystal.lattice)
        self.assertGreater(errors[0][0] / errors[0][1], 3.5)  # second order in t
        self.assertLess(errors[1][0], 1e-8)  # this model ends at third order

    def test_errors(self):
        model = fcc()
        strains = design_strains(model.crystal, 2, (0.01,), symmetric=True)
        energy = fit_strain_energy(model.crystal, strains, energies=[model.energy(e) for e in strains], order=2, symmetric=True)
        phonons = [model.phonons(e) for e in strains]
        with self.assertRaisesRegex(ValueError, "symmetric=True"):
            Quasiharmonic(model.crystal, energy, phonons, self.MESH)
        with self.assertRaisesRegex(ValueError, "do not determine"):
            Quasiharmonic(model.crystal, energy, phonons[:1], self.MESH, symmetric=True)
        qha = Quasiharmonic(model.crystal, energy, phonons, self.MESH, symmetric=True)
        with self.assertRaisesRegex(ValueError, "lowers the symmetry"):
            qha.state(100.0, stress=np.diag([1.0, 0, 0]))
        with self.assertWarnsRegex(RuntimeWarning, "outside the sampled range"):
            qha.state(3000.0)
        with self.assertRaisesRegex(ValueError, "lower the symmetry"):
            qha.state(100.0).bulk_modulus()


if __name__ == "__main__":
    unittest.main()
