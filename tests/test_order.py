"""Regression and independent real-space checks for the order-N solver."""

import unittest

import numpy as np

from irrephon.cubic import CubicMesh
from irrephon.order import OrderMesh, invariant_counts
from benchmarks.reproduce_prb import graphene
from irrephon.structure import diamond

K = np.array([[2, -1, 0], [1, 1, 0], [0, 0, 1]])
I2 = np.diag([2, 2, 1])


class SymmetryTests(unittest.TestCase):
    def test_graphene_counts(self):
        for mesh, expected in [
            (np.eye(3), [2, 1, 3, 2]),
            (K, [6, 12, 61, 175]),
            (I2, [8, 21, 152, 570]),
            (np.diag([3, 3, 1]), [15, 121, 1617, 16355]),
            (K @ I2, [20, 215, 3845, 52727]),
        ]:
            self.assertEqual(invariant_counts(graphene(), mesh, 5), expected)
            for degree, count in enumerate(expected, 2):
                model = OrderMesh(graphene(), mesh, degree)
                self.assertEqual(model.count, count)
                self.assertEqual(
                    sum(o.multiplicity for o in model.orbits), len(model.points) ** (degree - 1)
                )

    def test_harmonic_and_cubic_spaces(self):
        from irrephon.spectra import symmetry_report
        from irrephon.structure import Crystal
        from .test_phonons import _wurtzite

        p1 = Crystal(
            np.array([[2.0, 0.3, 0.12], [0.0, 3.0, 0.23], [0.0, 0.0, 3.9]]),
            ["C", "Si"],
            [[0, 0, 0], [0.2, 0.33, 0.41]],
            [12.0, 28.0],
        )
        for c, s in [
            (graphene(), K),
            (diamond(), 2 * np.eye(3)),
            (_wurtzite(), np.diag([1, 1, 2])),
            (p1, np.diag([3, 1, 1])),
        ]:
            rng = np.random.default_rng(54)
            second = OrderMesh(c, s, 2)
            matrices = dict(second.tensors(rng.normal(size=second.count)))
            total = 0
            for orbit in second.orbits:
                i, j = orbit.indices
                basis = symmetry_report(c, second.points[j])["derivative_basis"]
                total += len(basis)
                h = matrices[i, j]
                self.assertEqual(len(basis), orbit.count)
                # Harmonic partners carry irrep multiplicity in their norms.
                columns = np.array(basis).reshape(len(basis), h.size).T
                coeff = np.linalg.lstsq(
                    np.vstack([columns.real, columns.imag]),
                    np.r_[h.real.ravel(), h.imag.ravel()],
                    rcond=None,
                )[0]
                approx = (columns @ coeff).reshape(h.shape)
                np.testing.assert_allclose(approx, h, atol=1e-9)
            self.assertEqual(total, second.count)
            old = CubicMesh(c, s)
            new = OrderMesh(c, s, 3)
            self.assertEqual(old.count, new.count)
            reference = dict(old.tensors(rng.normal(size=old.count)))
            recovered = dict(new.tensors(new.project(reference)))
            self.assertEqual(reference.keys(), recovered.keys())
            for key, t in reference.items():
                np.testing.assert_allclose(recovered[key], t, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
