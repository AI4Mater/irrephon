"""The star-by-star fit of second-order irreducible derivatives against one large least-squares problem."""

import unittest

import numpy as np

from irrephon import Crystal, HarmonicModel, OrderMesh, fit_force_constants
from irrephon.derivatives.design import OrderCell
from irrephon.derivatives.order import TensorAction, _lift, occupations
from irrephon.symmetry.supercell import cells_in_supercell


def rutile():
    """Nonsymmorphic, with one position that symmetry leaves free."""
    x = 0.305
    frac = [[0, 0, 0], [0.5, 0.5, 0.5], [x, x, 0], [-x, -x, 0], [0.5 + x, 0.5 - x, 0.5], [0.5 - x, 0.5 + x, 0.5]]
    return Crystal(np.diag([4.6, 4.6, 2.95]), ["Ti"] * 2 + ["O"] * 4, frac, [47.87] * 2 + [16.0] * 4)


def zincblende():
    """Wavevectors q and -q are not related by a rotation."""
    return Crystal(2.7 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0.0]]), ["Zn", "S"], [[0, 0, 0], [0.25] * 3], [65.4, 32.1])


def hexagonal():
    """Three-fold axis and a free position along it."""
    lattice = np.array([[3.2, -1.6, 0], [0, 3.2 * np.sqrt(0.75), 0], [0, 0, 5.2]])
    frac = [[1 / 3, 2 / 3, 0], [2 / 3, 1 / 3, 0.5], [1 / 3, 2 / 3, 0.38], [2 / 3, 1 / 3, 0.88]]
    return Crystal(lattice, ["Ga", "Ga", "N", "N"], frac, [69.7, 69.7, 14.0, 14.0])


CASES = {
    "rutile": (rutile(), np.diag([2, 2, 2]), 1),
    "zincblende": (zincblende(), np.diag([3, 3, 3]), 0),
    "zincblende, conventional cell": (zincblende(), np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]), 0),
    "wurtzite": (hexagonal(), np.diag([3, 3, 1]), 1),
}


def data(crystal, supercell, count, noise, seed=0):
    """Forces of a random harmonic crystal with the full symmetry, and random errors."""
    rng = np.random.default_rng(seed)
    model = OrderMesh(crystal, supercell, 2)
    u = rng.normal(scale=0.1, size=(count, len(cells_in_supercell(supercell)), crystal.n_atoms, 3))
    x = rng.normal(size=model.count)
    f = (OrderCell(model, supercell).design(u[:, None]) @ x).reshape(u.shape)
    return model, x, u, f + noise * rng.normal(size=u.shape)


def allowed_forces(crystal, model):
    """Orthonormal forces on the atoms of a cell that symmetry allows, by averaging over all operations."""
    gamma = model.index[0, 0, 0]
    mean = sum(matrices[gamma] for _, matrices in model.transforms).real / len(model.transforms)
    w, v = np.linalg.eigh((mean + mean.T) / 2)
    return v[:, w > 0.5].T.reshape(-1, crystal.n_atoms, 3)


def one_matrix(crystal, supercell, model, u, f):
    """All force components in one least-squares problem."""
    constant = [np.broadcast_to(e, u.shape).ravel() for e in allowed_forces(crystal, model)]
    rows = np.column_stack([OrderCell(model, supercell).design(u[:, None]), *constant])
    f = f - f.mean(axis=(1, 2), keepdims=True)
    x = np.linalg.lstsq(rows, f.ravel(), rcond=None)[0]
    first = np.tensordot(x[model.count:], allowed_forces(crystal, model), axes=1)
    return x[: model.count], first, np.linalg.norm(rows @ x - f.ravel()) / np.linalg.norm(f)


class EffectiveTests(unittest.TestCase):
    def test_solution_is_that_of_one_large_problem(self):
        for name, (crystal, supercell, free) in CASES.items():
            with self.subTest(name):
                model, _, u, f = data(crystal, supercell, 12, 0.3)
                first = 0.2 * allowed_forces(crystal, model)
                self.assertEqual(len(first), free)
                f = f + first.sum(axis=0)
                x, mean, residual = one_matrix(crystal, supercell, model, u, f)
                fit = fit_force_constants(crystal, supercell, u, f)
                np.testing.assert_allclose(fit.coefficients, x, rtol=0, atol=1e-10 * abs(x).max())
                np.testing.assert_allclose(fit.forces, mean, rtol=0, atol=1e-10)
                self.assertAlmostEqual(fit.residual, residual, places=11)

    def test_exact_forces_give_the_exact_phonons(self):
        crystal, supercell, _ = CASES["rutile"]
        model, x, u, f = data(crystal, supercell, 4, 0.0)
        fit = fit_force_constants(crystal, supercell, u, f)
        np.testing.assert_allclose(fit.coefficients, x, atol=1e-10)
        self.assertLess(fit.residual, 1e-11)
        exact = HarmonicModel(crystal, model.pairs(x))
        for q in ([0.5, 0, 0], [0.13, 0.27, 0.4]):
            np.testing.assert_allclose(fit.harmonic.dynamical(q), exact.dynamical(q), atol=1e-10)

    def test_errors_are_those_of_repeated_fits(self):
        crystal, supercell, _ = CASES["zincblende, conventional cell"]
        fits = []
        for seed in range(200):
            _, x, u, f = data(crystal, supercell, 40, 0.0, seed)
            # Errors that grow with the displacements and are common to a supercell.
            size = np.random.default_rng(1000 + seed).normal(size=(40, 1, 1, 1))
            fit = fit_force_constants(crystal, supercell, u, f + 5 * size * u * np.linalg.norm(u, axis=-1, keepdims=True))
            fits.append((fit.coefficients - x, fit.errors))
        found, errors = np.array(fits).transpose(1, 0, 2)
        ratio = np.sqrt(np.mean(errors**2)) / np.sqrt(np.mean(found**2))
        self.assertAlmostEqual(ratio, 1, delta=0.1)

    def test_too_few_supercells_raise(self):
        crystal, supercell, _ = CASES["rutile"]
        _, _, u, f = data(crystal, supercell, 1, 0.0)
        with self.assertRaisesRegex(ValueError, "determine only"):
            fit_force_constants(crystal, supercell, u, f)
        with self.assertRaisesRegex(ValueError, "shape"):
            fit_force_constants(crystal, supercell, u[:, :3], f[:, :3])

    def test_polar_crystal_keeps_its_dipole_forces(self):
        crystal, supercell, _ = CASES["zincblende"]
        _, _, u, f = data(crystal, supercell, 6, 0.0)
        born, dielectric = [2.0 * np.eye(3), -2.0 * np.eye(3)], 5.0 * np.eye(3)
        plain = fit_force_constants(crystal, supercell, u, f)
        polar = fit_force_constants(crystal, supercell, u, f, born=born, dielectric=dielectric)
        np.testing.assert_allclose(polar.coefficients, plain.coefficients, atol=1e-12)
        # Same force constants on the mesh, other values between its points.
        q = [1 / 3, 0, 0]
        np.testing.assert_allclose(polar.harmonic.dynamical(q), plain.harmonic.dynamical(q), atol=1e-9)
        self.assertGreater(abs(polar.harmonic.dynamical([0.1, 0, 0]) - plain.harmonic.dynamical([0.1, 0, 0])).max(), 1e-4)


class SymmetricSquareTests(unittest.TestCase):
    def test_action_without_the_large_matrix(self):
        rng = np.random.default_rng(3)
        d = 23  # more than 256 products of two coordinates
        size = len(occupations(d, 2)[0])
        matrix = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))[0]
        stack = rng.normal(size=(size, 5)) + 1j * rng.normal(size=(size, 5))

        class Model:
            dim = d
            transforms = [(None, {7: matrix})]

        action = TensorAction(Model(), 0, (0,), (7,), (2,), False)
        np.testing.assert_allclose(action.apply(stack), _lift(matrix, 2) @ stack, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
