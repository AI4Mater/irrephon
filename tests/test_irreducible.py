"""Named symmetry coordinates, checked against dense tensors and Fu's Tables II and III."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dft.graphene.fu_modes import TABLE_III, coordinates, mesh_index

from irrephon.cubic import CubicMesh
from irrephon.irreducible import SymmetryCoordinates, check_partners, little_group_partners, write_table
from irrephon.order import OrderMesh
from benchmarks.reproduce_prb import graphene
from irrephon.structure import diamond
from .test_phonons import _wurtzite

K_CELL = np.array([[2, -1, 0], [1, 1, 0], [0, 0, 1]])


def project(tensor, partners, key, irreps):
    for q, label in zip(key, irreps, strict=True):
        tensor = np.tensordot(tensor, partners[q][label].conj(), axes=(0, 1))
    return tensor


class SymmetryCoordinateTests(unittest.TestCase):
    def check(self, model, coordinates):
        """Every projected component must equal its expansion in the derivatives."""
        x = np.random.default_rng(3).normal(size=model.count)
        d = coordinates.values(x)
        self.assertEqual(coordinates.count, model.count)
        np.testing.assert_allclose(coordinates.coefficients(d), x, atol=1e-10)
        dense, expected = dict(model.tensors(x)), {}
        for item, coupling, value in zip(coordinates.derivatives, coordinates.couplings, d, strict=True):
            for irreps, theta in coupling.items():
                term = theta * value * (1j if item.imaginary else 1)
                expected[item.points, irreps] = expected.get((item.points, irreps), 0) + term
        for (key, irreps), value in expected.items():
            got = project(dense[key], coordinates.partners, key, irreps)
            np.testing.assert_allclose(got, value, atol=1e-9 * max(1, abs(value).max()))

    def test_published_table_is_a_complete_basis(self):
        # Fu's five meshes. The rank also tests every transcribed label.
        doubled = np.diag([2, 2, 1])
        cells = [np.eye(3, dtype=int), K_CELL, doubled, np.diag([3, 3, 1]), K_CELL @ doubled]
        for cell, count in zip(cells, (1, 12, 21, 121, 215), strict=True):
            model = CubicMesh(graphene(), cell)
            table, rows, order = coordinates(model)
            self.assertEqual((len(rows), len(set(order))), (count, count))
            self.check(model, table)
        self.assertEqual(len(TABLE_III), 324)

    def test_published_normalization(self):
        model = CubicMesh(graphene(), np.diag([3, 3, 1]))
        table = coordinates(model)[0]
        theta = {(d.points, d.irreps, d.copy): c[d.irreps] for d, c in zip(table.derivatives, table.couplings)}
        names = lambda *q: tuple(mesh_index(model, p) for p in q)  # noqa: E731
        # Table I and Eq. 24 use unit couplings, E2g on a Δ pair needs (√3, -1).
        for irreps in (("A1'", "E'", "E'"), ("E'", "E'", "E'")):
            block = abs(theta[names("K", "K", "K"), irreps, 0])
            np.testing.assert_allclose(block[block > 1e-9], 1)
        pair = theta[names("Γ", "Δ1", "Δ4"), ("E2g", "A1", "A1"), 0]
        np.testing.assert_allclose(pair.ravel(), [np.sqrt(3), -1], atol=1e-9)
        # Two independent E' derivatives, one per partner.
        for copy in (0, 1):
            block = theta[names("Δ5", "Δ0", "K"), ("A1", "1B2", "E'"), copy]
            np.testing.assert_allclose(block.ravel(), 2 * np.eye(2)[copy], atol=1e-9)

    def test_generated_partners(self):
        # Wurtzite and diamond are nonsymmorphic, with several copies per irrep.
        for crystal, cell, order in (
            (_wurtzite(), [1, 1, 2], 3),
            (_wurtzite(), [2, 2, 1], 3),
            (diamond(), [2, 2, 2], 3),
            (diamond(), [1, 1, 1], 4),
            (graphene(), [2, 2, 1], 4),
        ):
            model = OrderMesh(crystal, np.diag(cell), order)
            self.check(model, SymmetryCoordinates(model, little_group_partners(model)))

    def test_both_mesh_classes_agree(self):
        crystal, cell = diamond(), np.diag([2, 2, 2])
        a, b = CubicMesh(crystal, cell), OrderMesh(crystal, cell, 3)
        x = np.random.default_rng(5).normal(size=a.count)
        y = b.project({k: t for k, t in a.tensors(x) if tuple(sorted(k)) == k})
        partners = little_group_partners(a)
        first, second = (SymmetryCoordinates(m, partners) for m in (a, b))
        left = {(d.points, d.irreps, d.copy): v for d, v in zip(first.derivatives, first.values(x))}
        right = {(d.points, d.irreps, d.copy): v for d, v in zip(second.derivatives, second.values(y))}
        shared = left.keys() & right.keys()
        self.assertGreater(len(shared), 40)
        for key in shared:
            self.assertAlmostEqual(left[key], right[key], places=9)

    def test_rejected_input(self):
        model = CubicMesh(graphene(), K_CELL)
        partners = coordinates(model)[0].partners
        k = mesh_index(model, "K")

        def changed(**rows):
            return {**partners, k: {**partners[k], **{a.replace("_", "'"): v for a, v in rows.items()}}}

        with self.assertRaisesRegex(ValueError, "orthonormal"):
            check_partners(model, changed(A1_=2 * partners[k]["A1'"]))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            check_partners(model, {**partners, k: {"A1'": partners[k]["A1'"]}})
        a, b = partners[k]["A1'"], partners[k]["A2'"]
        with self.assertRaisesRegex(ValueError, "mix under"):
            check_partners(model, changed(A1_=(a + b) / np.sqrt(2), A2_=(a - b) / np.sqrt(2)))
        with self.assertRaisesRegex(ValueError, "forbids"):
            SymmetryCoordinates(model, partners, [((k, k, k), ("A1'", "A1'", "A2'"))])
        with self.assertRaisesRegex(ValueError, "repeats"):
            SymmetryCoordinates(
                model, partners, [((k, k, k), ("A1'", "E'", "E'")), ((k, k, k), ("E'", "A1'", "E'"))]
            )
        with self.assertRaisesRegex(ValueError, "no partners"):
            SymmetryCoordinates(model, {k: partners[k]})
        with self.assertRaisesRegex(ValueError, "finite real"):
            coordinates(model)[0].values(np.zeros(3))

    def test_table_file(self):
        model = CubicMesh(graphene(), K_CELL)
        table = coordinates(model)[0]
        values = np.arange(1.0, 13.0)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "table.csv"
            write_table(path, table, values)
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
        np.testing.assert_array_equal([float(r["value_eV_per_A^N"]) for r in rows], values)


if __name__ == "__main__":
    unittest.main()
