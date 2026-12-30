"""A crystal of coupled cells with an unstable mode, under stress and with thermal expansion, against transfer matrices."""

import unittest

import numpy as np

from irrephon import (
    HarmonicModel,
    Quasiharmonic,
    VibrationalFreeEnergy,
    design_strains,
    fit_strain_energy,
    sampled_free_energy,
    thermal_properties,
)
from irrephon.anharmonic.elastic import GPA, deformed_crystal
from irrephon.harmonic.dynamical import Pair, dynamical_matrix
from irrephon.harmonic.modes import KB

from .test_vibrational_tables import CRYSTAL, VOLUME, well
from .test_vibrational_tables import static as elastic_energy

N = 4
ONSITE = 1.0  # spring constant of the phonon model in place of the wells
CELLS = (1, 1, N)
M1, M2 = CRYSTAL.masses
INNER, CENTRE = np.array([-1.0, 1.0]), np.array([M1, M2]) / (M1 + M2)  # distance of the two atoms and centre of mass of a cell
AXES = np.array([np.diag([1.0, 1.0, 0.0]) / np.sqrt(2), np.diag([0.0, 0.0, 1.0])])


def static(e):
    """Elastic energy that is bounded at large expansion, so that a sampled cell stays finite."""
    return elastic_energy(e) + 10 * VOLUME * np.trace(e) ** 4


def couplings(e):
    """Springs between neighbouring cells along c, for the distances and for the centres of mass."""
    v = np.trace(e)
    return 0.4 * np.exp(-6 * v), 3.0 * np.exp(-4 * v)


def crystal_energy(u, e):
    """Energy of the supercell. The displacements have the shape (cells, atoms, 3)."""
    c, k = couplings(e)
    r, centre = (np.einsum("a,iaj->ij", x, u) for x in (INNER, CENTRE))
    wells = sum(well(r[:, axis], e, axis).sum() for axis in range(3))
    return wells + c / 2 * np.sum((r - np.roll(r, 1, axis=0)) ** 2) + k / 2 * np.sum((centre - np.roll(centre, 1, axis=0)) ** 2)


def springs(e, onsite=ONSITE):
    """Phonon model with the same couplings and one spring constant in place of the wells."""
    c, k = couplings(e)
    link = c * np.outer(INNER, INNER) + k * np.outer(CENTRE, CENTRE)
    home = onsite * np.outer(INNER, INNER) + 2 * link
    return HarmonicModel(deformed_crystal(CRYSTAL, e), [Pair(a, b, np.array(cell), x[a, b] * np.eye(3)) for a in range(2) for b in range(2)
                                                        for cell, x in (((0, 0, 0), home), ((0, 0, 1), -link), ((0, 0, -1), -link))])


def ring(v, c, t):
    """Logarithm of the classical integral over N coupled distances, from the eigenvalues of the transfer matrix."""
    r = np.linspace(-1.4, 1.4, 281)
    half = np.exp(-v(r) / (2 * KB * t))
    values = np.linalg.eigvalsh(half[:, None] * np.exp(-c * (r[:, None] - r) ** 2 / (2 * KB * t)) * half * (r[1] - r[0]))
    return np.log(np.sum(values**N))


def classical(e, t, reference=None):
    """Free energy per cell of the crystal at the strain e minus that of the springs, which may belong to another strain."""
    c, k = couplings(e)
    c0, k0 = couplings(e if reference is None else reference)
    change = 3 * (N - 1) / 2 * np.log(k / k0) - sum(ring(lambda r, a=a: well(r, e, a), c, t) for a in range(3))
    return KB * t / N * (change + 3 * ring(lambda r: ONSITE * r**2 / 2, c0, t))


def vibrational(e, t):
    model = springs(e)
    return thermal_properties(model.crystal, model, CELLS, t).free_energy[0] + classical(e, t)


def equilibrium(t):
    """Diagonal strain with the lowest exact free energy."""
    h, y = 2e-3, np.zeros(2)

    def total(y):
        e = np.tensordot(y, AXES, 1)
        return static(e) + vibrational(e, t)

    for _ in range(6):
        steps = h * np.eye(2)
        slope = np.array([total(y + d) - total(y - d) for d in steps]) / (2 * h)
        curve = np.array([[total(y + a + b) - total(y + a - b) - total(y - a + b) + total(y - a - b) for a in steps] for b in steps]) / (4 * h**2)
        y = y - np.linalg.solve(curve, slope)
    return np.diag(np.tensordot(y, AXES, 1))


class CoupledCrystalTests(unittest.TestCase):
    TEMPERATURES = np.array([200.0, 300.0, 400.0, 500.0, 600.0])

    def quasiharmonic(self, tables, order):
        strains = design_strains(CRYSTAL, 4, (0.015, 0.03), source="energy", symmetric=True)
        return Quasiharmonic(CRYSTAL, fit_strain_energy(CRYSTAL, strains, energies=[static(e) for e in strains], symmetric=True), tables, order=order,
                             symmetric=True)

    def test_unstable_mode(self):
        """The curvature of the energy at rest has a negative eigenvalue at every strain used here."""
        for e in design_strains(CRYSTAL, 3, (0.01, 0.02), source="energy", symmetric=True):
            bare = 2 * well(1e-4, e, 0) / 1e-8
            model = springs(e, bare)
            self.assertLess(np.linalg.eigvalsh(dynamical_matrix(model.crystal, model.pairs, np.zeros(3)))[0], -0.01)

    def test_fixed_cell(self):
        for t in (200.0, 500.0):
            e = np.diag([0.01, 0.01, -0.01])
            found = sampled_free_energy(springs(e), lambda S, u: crystal_energy(u, e), CELLS, CELLS, t, sweeps=2500)
            self.assertLess(abs(found.free_energy - vibrational(e, t)), 4 * found.error)
            self.assertLess(found.error, 1.5e-3)

    def test_fixed_stress(self):
        """Pressure and a tension along c, against an integral over both strains."""
        t, pressure, tension = 300.0, 1.0, 2.0
        zero = np.zeros((3, 3))

        def energy(_, u, e):
            return crystal_energy(u, e) + N * (static(e) - tension / GPA * VOLUME * e[2, 2])

        grid = [np.linspace(-0.09, 0.11, 41), np.linspace(-0.07, 0.10, 41)]
        points = np.stack(np.meshgrid(*grid, indexing="ij"), axis=-1).reshape(-1, 2)
        total = np.array([static(e) + classical(e, t, zero) - tension / GPA * VOLUME * e[2, 2]
                          + pressure / GPA * VOLUME * (np.linalg.det(np.eye(3) + e) - 1) for e in np.tensordot(points, AXES, 1)])
        weight = np.exp(-N * (total - total.min()) / (KB * t))
        self.assertLess(weight.reshape(41, 41)[[0, -1]].max() + weight.reshape(41, 41)[:, [0, -1]].max(), 1e-3)
        area = weight.sum() * np.prod([g[1] - g[0] for g in grid])
        weight /= weight.sum()
        mean = weight @ points
        covariance = (weight[:, None] * (points - mean)).T @ (points - mean)
        wanted = total.min() - KB * t / N * (np.log(area) - np.linalg.slogdet(2 * np.pi * covariance)[1] / 2)
        elastic = np.diag([120.0, 120.0, 168.0, 80.0, 80.0, 110.0])
        elastic[0, 1] = elastic[1, 0] = 48.0
        elastic[:2, 2] = elastic[2, :2] = 36.0
        found = sampled_free_energy(springs(zero), energy, CELLS, CELLS, t, sweeps=3000, softening=1, strain="symmetric", elastic=elastic,
                                    pressure=pressure)
        self.assertLess(abs(found.free_energy - found.harmonic - wanted), 4 * found.error)
        self.assertLess(found.error, 1.5e-3)
        samples = np.einsum("nij,kij->nk", found.strains, AXES)
        size = np.sqrt(np.diag(covariance))
        np.testing.assert_allclose((samples.mean(axis=0) - mean) / size, 0, atol=0.2)
        np.testing.assert_allclose(np.cov(samples.T) / np.outer(size, size), covariance / np.outer(size, size), atol=0.25)

    def test_expansion(self):
        """Tables of exact free energies give the lattice and its expansion."""
        ts = self.TEMPERATURES
        tables = [VibrationalFreeEnergy(deformed_crystal(CRYSTAL, e), ts, [vibrational(e, t) for t in ts], springs(e), CELLS, degree=3)
                  for e in design_strains(CRYSTAL, 3, (0.01, 0.02), source="energy", symmetric=True)]
        q = self.quasiharmonic(tables, 3)
        for t in (300.0, 500.0):
            state, strain = q.state(t), equilibrium(t)
            np.testing.assert_allclose(np.diag(state.strain), strain, atol=5e-5)
            rate = (equilibrium(t + 20) - equilibrium(t - 20)) / 40 / (1 + strain)
            np.testing.assert_allclose(np.diag(state.expansion), rate, atol=0.05 * abs(rate).max())

    def test_expansion_from_sampling(self):
        """The whole calculation, from the energies of supercells to the lattice."""
        ts, tables = np.array([300.0, 600.0]), []
        for number, e in enumerate(design_strains(CRYSTAL, 2, (0.03,), source="energy", symmetric=True)):
            found = [sampled_free_energy(springs(e), lambda S, u, e=e: crystal_energy(u, e), CELLS, CELLS, t, sweeps=1500, softening=1,
                                         seed=10 * number + i) for i, t in enumerate(ts)]
            tables.append(VibrationalFreeEnergy(deformed_crystal(CRYSTAL, e), ts, [x.free_energy for x in found], springs(e), CELLS,
                                                errors=[x.error for x in found], degree=1))
        q = self.quasiharmonic(tables, 2)
        error = np.std([np.diag(q.resampled(s).state(450.0).strain) for s in range(30)], axis=0)
        self.assertLess(error.max(), 2.5e-3)
        off = np.diag(q.state(450.0).strain) - equilibrium(450.0)
        self.assertTrue(np.all(abs(off) < 4 * error + 5e-4), (off, error))


if __name__ == "__main__":
    unittest.main()
