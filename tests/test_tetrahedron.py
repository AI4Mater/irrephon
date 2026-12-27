"""Tetrahedron weights: closed forms, sum rules and an optional comparison with phonopy."""

import importlib.util
import unittest
from unittest import mock

import numpy as np
import spglib

from irrephon.harmonic.tetrahedron import tetrahedra, tetrahedron_weights


def cell(centring, a, b, c, alpha=90, beta=90, gamma=90):
    """Primitive vectors in columns."""
    alpha, beta, gamma = np.radians([alpha, beta, gamma])
    x = (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / np.sin(gamma)
    conventional = np.array([
        [a, b * np.cos(gamma), c * np.cos(beta)],
        [0, b * np.sin(gamma), c * x],
        [0, 0, c * np.sqrt(1 - np.cos(beta) ** 2 - x**2)],
    ])
    return conventional @ {
        "P": np.eye(3),
        "I": np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]) / 2,
        "F": np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) / 2,
        "C": np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 2]]) / 2,
    }[centring]


# All 14 Bravais types. The shape decides which diagonal of a mesh cell is shortest.
BRAVAIS = {
    "cP": [("P", 4, 4, 4)],
    "cF": [("F", 4, 4, 4)],
    "cI": [("I", 4, 4, 4)],
    "tP": [("P", 4, 4, c) for c in (2.5, 6.5)],
    "tI": [("I", 4, 4, c) for c in (2.5, 5, 9)],
    "oP": [("P", 3, 4, 5.5)],
    "oC": [("C", 3, 5, 4), ("C", 5, 3, 4)],
    "oI": [("I", 3, 4, 5.5), ("I", 3, 4, 9)],
    "oF": [("F", 4, 5, 6), ("F", 3, 5, 9)],
    "hP": [("P", 3, 3, c, 90, 90, gamma) for c in (2, 5) for gamma in (120, 60)],
    "hR": [("P", 4, 4, 4, angle, angle, angle) for angle in (35, 60.5, 75, 100, 115)],
    "mP": [("P", 3, 4, 5, 90, beta, 90) for beta in (75, 105)],
    "mC": [("C", 6, 4, 5, 90, beta, 90) for beta in (70, 110)],
    "aP": [("P", 3, 4, 5, 75, 80, 85), ("P", 3, 4, 5, 100, 95, 110), ("P", 3, 4, 5, 80, 105, 100)],
}
SYSTEMS = {"c": "m-3m", "t": "4/mmm", "o": "mmm", "h": ("6/mmm", "-3m"), "m": "2/m", "a": "-1"}
LATTICES = {f"{name} {shape[1:]}": cell(*shape) for name, shapes in BRAVAIS.items() for shape in shapes}
DIAGONALS = np.array([[1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]])
MESHES = ([4, 4, 4], [5, 3, 4], [2, 6, 3], [1, 2, 2])


def shortest(mesh, lattice):
    """Indices of the shortest diagonals of a mesh cell, more than one for a tie."""
    length = np.linalg.norm(DIAGONALS @ (np.linalg.inv(lattice).T / mesh).T, axis=1)
    return np.flatnonzero(length < length.min() * (1 + 1e-10))


def levels(mesh):
    """Random bands with equal energies at some corners and one flat band."""
    energies = np.random.default_rng(3).random((int(np.prod(mesh)), 4))
    energies[:, 1] = energies[:, 1].round(1)
    energies[:, 2] = 0.4
    return energies


class TetrahedronTests(unittest.TestCase):
    def test_single_tetrahedron(self):
        # Volume below x of a simplex with corner energies 0, 1, 2, 4, from divided differences.
        e = np.array([0.0, 1.0, 2.0, 4.0])
        corners = np.arange(4)[:, None]
        x = np.array([0.0, 0.3, 1.0, 1.7, 2.0, 3.1, 4.0, 5.0])
        product = np.array([np.prod(a - np.delete(e, i)) for i, a in enumerate(e)])
        below = np.array([np.sum(np.where(e < y, (y - e) ** 3, 0) / -product) for y in x])
        slope = np.array([np.sum(np.where(e < y, 3 * (y - e) ** 2, 0) / -product) for y in x])
        volume = 6 * tetrahedron_weights(corners, x, e[:, None], step=True)[:, :, 0]
        area = 6 * tetrahedron_weights(corners, x, e[:, None])[:, :, 0]
        np.testing.assert_allclose(volume.sum(axis=0), below, atol=1e-12)
        np.testing.assert_allclose(area.sum(axis=0), slope, atol=1e-12)
        # On the surface e = x the interpolated energy is x.
        np.testing.assert_allclose(e @ area, x * slope, atol=1e-12)

    def test_corner_weights_are_a_derivative(self):
        for mesh in MESHES:
            corners, energies = tetrahedra(mesh, cell(*BRAVAIS["aP"][0])), levels(mesh)[:, :1]
            x, h = np.linspace(0.05, 0.95, 7), 1e-5
            up, down = (tetrahedron_weights(corners, x + s, energies, step=True) for s in (h, -h))
            np.testing.assert_allclose(
                tetrahedron_weights(corners, x, energies), (up - down) / (2 * h), atol=1e-3
            )

    def test_every_state_is_counted_once(self):
        for lattice in LATTICES.values():
            for mesh in MESHES:
                corners = tetrahedra(mesh, lattice)
                self.assertEqual(set(np.bincount(corners.ravel())), {24})
                weights = tetrahedron_weights(corners, [-1.0, 2.0], levels(mesh), step=True)
                np.testing.assert_allclose(weights[:, 0], 0)
                np.testing.assert_allclose(weights[:, 1], 1)

    def test_small_batches_give_the_same_weights(self):
        mesh = [4, 3, 5]
        corners, energies = tetrahedra(mesh, cell(*BRAVAIS["aP"][0])), levels(mesh)
        x = [0.4, 0.1, 0.8]
        for step in (False, True):
            expected = tetrahedron_weights(corners, x, energies, step=step)
            for size in (1, 100, corners.size - 1, corners.size, 3 * corners.size):
                with mock.patch("irrephon.harmonic.tetrahedron._CHUNK", max(size, 16)):
                    np.testing.assert_allclose(tetrahedron_weights(corners, x, energies, step=step), expected, atol=1e-13)

    def test_lattices_cover_every_case(self):
        for name, shapes in BRAVAIS.items():
            for shape in shapes:
                symbol = spglib.get_symmetry_dataset((cell(*shape).T, [[0, 0, 0]], [1])).international
                self.assertTrue(symbol.startswith(name[1]) and symbol.endswith(SYSTEMS[name[0]]), f"{name}: {symbol}")
        found = [tuple(shortest(mesh, lattice)) for lattice in LATTICES.values() for mesh in MESHES]
        # Each diagonal is the only shortest one somewhere, and ties occur.
        self.assertLessEqual({(0,), (1,), (2,), (3,)}, set(found))
        self.assertTrue(any(len(f) > 1 for f in found))

    def test_cells_are_cut_along_the_shortest_diagonal(self):
        mesh = np.array([5, 5, 5])
        for name, lattice in LATTICES.items():
            corners = tetrahedra(mesh, lattice)
            ends = np.array(np.unravel_index(corners[[0, 3]], mesh))
            step = (ends[:, 1] - ends[:, 0] + 1) % 5 - 1
            chosen = DIAGONALS[shortest(mesh, lattice)[0]]
            self.assertTrue(np.all(step == chosen[:, None]) or np.all(step == -chosen[:, None]), name)

    def test_rounding_does_not_change_the_cut(self):
        noise = np.random.default_rng(5)
        for lattice in LATTICES.values():
            for mesh in MESHES:
                expected = tetrahedra(mesh, lattice)
                for _ in range(3):
                    moved = lattice * (1 + 1e-14 * noise.normal(size=(3, 3)))
                    np.testing.assert_array_equal(tetrahedra(mesh, moved), expected)

    @unittest.skipUnless(importlib.util.find_spec("phonopy"), "phonopy is not installed")
    def test_against_phonopy(self):
        from phonopy.phonon.grid import BZGrid
        from phonopy.phonon.tetrahedron_method import get_integration_weights

        x = np.array([0.1, 0.3, 0.4, 0.55, 0.8])
        for name, lattice in LATTICES.items():
            for mesh in MESHES:
                # Between equally short diagonals phonopy decides by rounding. Shrink
                # space slightly along our choice, so that both codes take the same.
                reference = lattice
                tied = shortest(mesh, lattice)
                if len(tied) > 1:
                    reciprocal = np.linalg.inv(lattice).T
                    along = reciprocal / mesh @ DIAGONALS[tied[0]]
                    along /= np.linalg.norm(along)
                    reference = np.linalg.inv((reciprocal - 1e-6 * np.outer(along, along) @ reciprocal).T)
                grid = BZGrid(mesh, lattice=reference.T)
                index = np.ravel_multi_index((grid.addresses % mesh).T, mesh)
                energies = levels(mesh)
                for kind in "IJ":
                    values = get_integration_weights(x, energies, grid, bzgp2irgp_map=index, function=kind)
                    expected = np.empty_like(values)
                    expected[index[grid.grg2bzg]] = values
                    ours = tetrahedron_weights(tetrahedra(mesh, lattice), x, energies, step=kind == "J")
                    np.testing.assert_allclose(ours, expected, atol=1e-12, err_msg=f"{name} {mesh}")


if __name__ == "__main__":
    unittest.main()
