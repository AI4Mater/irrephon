"""Second and third strain derivatives of polar crystals against finite strain.

A tetragonal CsCl-like crystal with a free polar coordinate. The relaxed
reference moves atoms to zero force in finitely strained cells with the
independent Ewald forces of `test_polar_relax`.
"""

import unittest
import warnings
from dataclasses import replace
from itertools import combinations, product
from unittest.mock import patch

import numpy as np

from irrephon.anharmonic.gruneisen import relaxed_crystal, strained_crystal
from irrephon.anharmonic.higher_strain import HigherStrainResponse, mode_strain
from irrephon.derivatives.interpolate import OrderInterpolator
from irrephon.harmonic.interpolate import mesh_points
from irrephon.harmonic.model import HarmonicModel
from irrephon.harmonic.nac import NAC_FACTOR_VASP, NacStrainPath, NonanalyticCorrection, contracted_dipole
from irrephon.io.strain import DirectStrain
from irrephon.symmetry.structure import Crystal
from irrephon.symmetry.supercell import cells_in_supercell

from .test_phonons import _wurtzite
from .test_polar_relax import DIELECTRIC, Ions

MESH = 2 * np.eye(3, dtype=int)
STRAINS = np.array([-0.02, -0.01, 0.01, 0.02])
Q = np.array([0.13, 0.21, -0.07])
SHEAR = np.array([[0.4, 0, 0.35], [0, -0.2, 0], [0.35, 0, 0.6]])
DIRECTIONS = ((Q, None), (np.zeros(3), [0, 0, 1]), (np.zeros(3), [1, 0, 1]))


def difference(function, h=0.012):
    """First three derivatives at zero from nine points.

    Smaller steps amplify the rounding of the relaxed reference energies.
    """
    x = np.arange(-4, 5)
    weights = np.linalg.inv(np.vander(x / 4, increasing=True))
    values = np.array([function(h * i) for i in x])
    return [np.tensordot(weights[r], values, axes=1) * [0, 1, 2, 6][r] / (4 * h) ** r for r in (1, 2, 3)]


def pair_tensor(r, psi):
    """Derivative of order len(psi) of V(r²) in Cartesian components of r.

    psi[k] is the derivative of V of order k + 1 in r².
    """
    order = len(psi)
    out = np.zeros((3,) * order)
    letters = "abcdefg"[:order]
    for count in range(order // 2 + 1):
        for pairs in combinations(list(combinations(range(order), 2)), count):
            used = [i for p in pairs for i in p]
            if len(set(used)) != len(used):
                continue
            free = [i for i in range(order) if i not in used]
            terms = [np.eye(3)] * count + [r] * len(free)
            labels = [letters[i] + letters[j] for i, j in pairs] + [letters[i] for i in free]
            size = order - count
            out += 2 ** (order - 2 * count) * 2**count * psi[size - 1] * np.einsum(
                ",".join(labels) + "->" + letters, *terms
            )
    return out


class BondTensor:
    """Exact mesh tensor of nearest-bond potentials, with the streaming interface of `OrderMesh`."""

    def __init__(self, ions, order):
        c = self.crystal = ions.crystal
        self.mesh, self.order, self.dim = MESH, order, 6
        self.points = np.array(mesh_points(MESH.astype(float)))
        self.keys = np.rint(self.points * 8).astype(int)
        self.index = {tuple(k): i for i, k in enumerate(self.keys)}
        self.bonds = []
        for a, b, cell, *_ in ions.bonds:
            if a == b:
                continue
            r = c.lattice @ (cell + c.frac[1] - c.frac[0])
            self.bonds.append((cell, pair_tensor(r, ions.psi(r @ r, cell)[:order])))

    def tensors(self, _=None):
        n = len(self.points)
        legs = [
            np.concatenate([np.broadcast_to(-np.eye(3), (n, 3, 3)),
                            np.exp(2j * np.pi * self.points @ cell)[:, None, None] * np.eye(3)], axis=2)
            for cell, _ in self.bonds
        ]
        for tail in product(range(n), repeat=self.order - 1):
            first = self.index[tuple(-self.keys[list(tail)].sum(axis=0) % 8)]
            key = (first, *tail)
            total = 0
            for leg, (_, tensor) in zip(legs, self.bonds, strict=True):
                block = tensor
                for i in key:
                    block = np.tensordot(block, leg[i], axes=(0, 0))
                total = total + block
            yield key, total


class IonTensor(BondTensor):
    """Bond tensor plus the reciprocal Ewald sum of the same derivative at zero field."""

    def __init__(self, ions, order):
        super().__init__(ions, order)
        c, alpha = self.crystal, ions.alpha(self.crystal)
        grid = np.array(list(product(range(-9, 10), repeat=3)))
        factor = 4 * np.pi * NAC_FACTOR_VASP / (DIELECTRIC * np.linalg.det(c.lattice))
        bond = c.cartesian[None] - c.cartesian[:, None]
        letters = "ijklm"[:order]
        self.sums = []
        for q in self.points:
            k = 2 * np.pi * (grid - q) @ np.linalg.inv(c.lattice)
            square = np.sum(k * k, axis=1)
            keep = (square > 1e-12) & (square < 96 * alpha**2)
            k, square = k[keep], square[keep]
            wave = np.exp(1j * np.einsum("abi,gi->abg", bond, k)) * np.outer(ions.charges, ions.charges)[:, :, None]
            wave = wave * factor * np.exp(-square / (4 * alpha**2)) / square
            legs = ",".join("g" + x for x in letters)
            self.sums.append(np.einsum(f"abg,{legs}->ab{letters}", wave, *[1j * k] * order, optimize=True))

    def tensors(self, _=None):
        # Leg p moves site b with its Bloch phase or site a with a minus sign.
        parts = (slice(0, 3), slice(3, 6))
        choices = list(product((0, 1), repeat=self.order))
        for key, total in super().tensors():
            total = total.copy()
            for on_b in choices:
                moved = self.keys[[k for k, x in zip(key, on_b, strict=True) if x]].sum(axis=0) % 8
                values = 0.5 * (-1) ** (self.order - sum(on_b)) * self.sums[self.index[tuple(moved)]]
                for a, b in product((0, 1), repeat=2):
                    total[tuple(parts[b if x else a] for x in on_b)] += values[a, b]
            yield key, total


class Quintic(Ions):
    """Ions with springs V(r²) whose derivatives are known through fifth order."""

    # Different springs above and below the cation make the crystal polar.
    curvature = np.array([[-0.05, 0.4, -0.08, 0.03, -0.02], [0.02, 0.25, -0.03, -0.02, 0.03]])

    def psi(self, square, cell):
        below = int(cell[2] < 0)
        x = square - self.square[below]
        a, b, c, d, e = self.curvature[below]
        return np.array([
            a + b * x + c * x**2 / 2 + d * x**3 / 6 + e * x**4 / 24,
            b + c * x + d * x**2 / 2 + e * x**3 / 6,
            c + d * x + e * x**2 / 2,
            d + e * x,
            e,
        ])

    def __init__(self, crystal, charges):
        r = [crystal.lattice @ (crystal.frac[1] - crystal.frac[0] - [0, 0, k]) for k in (0, 1)]
        self.square = [v @ v for v in r]
        super().__init__(crystal, charges, anion=0.0)

    def radial(self, bond, r, alpha):
        if self.charges[bond[0]] * self.charges[bond[1]] > 0:
            return np.zeros(3)
        spring = super().radial((*bond[:4], 0.0, 0.0), r, alpha)
        p = self.psi(r * r, bond[2])
        return spring + [2 * r * p[0], 2 * p[0] + 4 * r**2 * p[1], 12 * r * p[1] + 8 * r**3 * p[2]]

    def dipole(self, cell, s=None):
        if s is None:
            return self.nac(cell)
        # Tensors that vary with strain and respect the fourfold axis.
        z = np.diag([1.3 + 0.5 * s - 2 * s**2, 1.3 + 0.5 * s - 2 * s**2, 1.4 - 0.7 * s + 3 * s**2])
        e = np.diag([2.4 - 0.9 * s, 2.4 - 0.9 * s, 2.6 + 1.5 * s**2])
        return NonanalyticCorrection(cell, np.array([z, -z]), e, n_g=3000)


class PolarHigherStrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c = Crystal(np.diag([3.4, 3.4, 3.7]), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.53]], [22.99, 35.45])
        cls.ions = ions = Quintic(c, [1.3, -1.3])
        cls.cubic = OrderInterpolator.from_tensors(BondTensor(ions, 3), dict(BondTensor(ions, 3).tensors()))
        cls.quartic, cls.quintic = ((BondTensor(ions, n), None) for n in (4, 5))

    def response(self, base, path, **options):
        return HigherStrainResponse(
            self.cubic, base, self.quartic, self.quintic, nac_path=path, full_tensors=False, **options
        )

    def compare(self, response, exact, dimensions):
        for q, axis in DIRECTIONS:
            for variable in ("log", "trace"):
                def matrix(x, q=q, axis=axis, variable=variable):
                    s = x if variable == "log" else dimensions * np.log1p(x / dimensions)
                    return exact(s).dynamical(q, axis)

                for order, expected in enumerate(difference(matrix), 1):
                    got = response.derivative(q, order, variable=variable, q_direction=axis)
                    error = np.max(abs(got - expected)) / np.max(abs(expected))
                    self.assertLess(error, [1e-6, 1e-6, 3e-5][order - 1], (axis, variable, order))

    def test_bond_tensors(self):
        r, h = np.array([1.1, -0.7, 1.9]), 1e-4
        for order in range(1, 5):
            def x(square):
                return self.ions.psi(square, np.zeros(3))

            for i, e in enumerate(np.eye(3) * h):
                low, high = (pair_tensor(v, x(v @ v)[:order]) for v in (r - e, r + e))
                np.testing.assert_allclose(
                    (high - low) / (2 * h), pair_tensor(r, x(r @ r)[: order + 1])[..., i], atol=2e-5
                )

    def test_clamped_with_varying_tensors(self):
        ions, c = self.ions, self.ions.crystal

        def exact(s):
            cell = strained_crystal(c, s, 3)
            return HarmonicModel(cell, ions.pairs(cell), ions.dipole(cell, s))

        path = NacStrainPath([exact(s).nac for s in STRAINS], STRAINS)
        response = self.response(exact(0.0), path)
        self.compare(response, exact, 3)
        self.assertEqual(np.max(abs(response.internal_derivatives())), 0)
        with self.assertRaisesRegex(ValueError, "clamped cells"):
            moved = [ions.dipole(relaxed_crystal(c, s, 3, [[0, 0, 0], [0, 0, 1.0]]), s) for s in STRAINS]
            self.response(exact(0.0), NacStrainPath(moved, STRAINS))

    def test_relaxed(self):
        ions, c = self.ions, self.ions.crystal
        base = ions.model(c)
        for dimensions in (2, 3):
            cells = {}

            def exact(s, d=dimensions, cells=cells):
                key = round(s, 14)
                if key not in cells:
                    cells[key] = ions.model(ions.relax(strained_crystal(c, s, d)))
                return cells[key]

            path = NacStrainPath([exact(s).nac for s in STRAINS], STRAINS)
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                response = self.response(base, path, dimensions=dimensions, relax=True)

            def moved(s, exact=exact, d=dimensions):
                u = exact(s).crystal.cartesian - strained_crystal(c, s, d).cartesian
                return u[1, 2] - u[0, 2]

            shift = difference(moved)
            found = response.internal_derivatives(variable="log")
            self.assertGreater(min(abs(np.array(shift))), 0.05)
            np.testing.assert_allclose((found[:, 1] - found[:, 0])[:, 2], shift, rtol=2e-5)
            self.compare(response, exact, dimensions)
            modes = response.modes(Q, variable="log")
            matrices = difference(lambda s: exact(s).dynamical(Q))
            values = mode_strain(base.dynamical(Q), *matrices, variable="log").eigenvalue_derivatives
            np.testing.assert_allclose(modes.eigenvalue_derivatives, values, rtol=1e-4, atol=1e-5)

    def test_general_strain(self):
        # Shear and axial strain with a trace. It frees all three relative coordinates.
        ions, c = self.ions, self.ions.crystal
        for relax in (False, True):

            def cell(f, relax=relax):
                strained = replace(c, lattice=f @ c.lattice)
                return ions.relax(strained) if relax else strained

            def linear(t):
                return np.eye(3) + t * SHEAR

            def logarithmic(s):
                values, axes = np.linalg.eigh(SHEAR)
                return (axes * np.exp(s * values)) @ axes.T

            # Without charges both paths are available and differ from second order on.
            plain = HigherStrainResponse(
                self.cubic, ions.pairs(c), self.quartic, self.quintic, strain=SHEAR, relax=relax
            ) if not relax else None
            path = NacStrainPath([ions.nac(cell(logarithmic(s))) for s in STRAINS], STRAINS)
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                polar = self.response(ions.model(c), path, strain=SHEAR, relax=relax)
            if plain is not None:
                found = []
                for variable, f in (("trace", linear), ("log", logarithmic)):

                    def springs(x, f=f):
                        return HarmonicModel(cell(f(x)), ions.pairs(cell(f(x)))).dynamical(Q)

                    for order, want in enumerate(difference(springs), 1):
                        got = plain.derivative(Q, order, variable=variable)
                        np.testing.assert_allclose(got, want, atol=[1e-7, 1e-6, 3e-5][order - 1] * abs(want).max())
                        found.append(got)
                self.assertGreater(np.max(abs(found[1] - found[4])), 1e-2 * np.max(abs(found[1])))
            for q, axis in DIRECTIONS:
                exact = difference(lambda s, q=q, axis=axis: ions.model(cell(logarithmic(s))).dynamical(q, axis))
                for order, want in enumerate(exact, 1):
                    got = polar.derivative(q, order, variable="log", q_direction=axis)
                    np.testing.assert_allclose(got, want, atol=[1e-7, 1e-6, 3e-5][order - 1] * abs(want).max())
            if relax:

                def moved(s):
                    u = cell(logarithmic(s)).cartesian - c.cartesian @ logarithmic(s)
                    return u[1] - u[0]

                z = polar.internal_derivatives(variable="log")
                self.assertGreater(np.min(np.max(abs(z), axis=(0, 1))[[0, 2]]), 0.05)
                np.testing.assert_allclose(z[:, 1] - z[:, 0], difference(moved), rtol=2e-5, atol=2e-6)
            with self.assertRaisesRegex(ValueError, "variable='log'"):
                polar.derivative(Q, 2)

    def test_tensor_equals_isotropic_choice(self):
        ions, c = self.ions, self.ions.crystal
        path = NacStrainPath([ions.nac(ions.relax(strained_crystal(c, s, 2))) for s in STRAINS], STRAINS)
        plane = np.diag([0.5, 0.5, 0])
        a = self.response(ions.model(c), path, dimensions=2, relax=True)
        b = self.response(ions.model(c), path, strain=plane, relax=True)
        for variable in ("trace", "log"):
            np.testing.assert_allclose(a.derivative(Q, 3, variable=variable), b.derivative(Q, 3, variable=variable))
        # The direct logarithmic path must agree with the converted one.
        with patch("irrephon.anharmonic.higher_strain._projector_scale", return_value=None):
            native = self.response(ions.model(c), path, strain=plane, relax=True)
        for order in (1, 2, 3):
            want = a.derivative(Q, order, variable="log")
            np.testing.assert_allclose(native.derivative(Q, order, variable="log"), want, atol=1e-6 * abs(want).max())

    def test_shift_warning_and_cell_series(self):
        # Cells that follow only the first-order shift suffice for the next order of the shift.
        ions, c = self.ions, self.ions.crystal
        base = ions.model(c)
        measured = NacStrainPath([ions.nac(ions.relax(strained_crystal(c, s, 3))) for s in STRAINS], STRAINS)
        full = self.response(base, measured, relax=True).internal_derivatives(variable="log")
        linear = NacStrainPath([ions.nac(relaxed_crystal(c, s, 3, full[0])) for s in STRAINS], STRAINS)
        with self.assertWarnsRegex(RuntimeWarning, "order 2 internal shifts"):
            again = self.response(base, linear, relax=True).internal_derivatives(variable="log")
        np.testing.assert_allclose(again, full, atol=1e-6)
        series = NacStrainPath([ions.nac(relaxed_crystal(c, s, 3, full)) for s in STRAINS], STRAINS)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            self.response(base, series, relax=True)
        with self.assertRaisesRegex(ValueError, "relaxed_crystal"):
            clamped = NacStrainPath([ions.nac(strained_crystal(c, s, 3)) for s in STRAINS], STRAINS)
            self.response(base, clamped, relax=True)

    def test_full_tensors(self):
        # Exact dipole tensors on the mesh. Pairing periodic images with the shortest
        # bond leaves an error at Γ that no mesh removes unless it is accounted for.
        ions, c = self.ions, self.ions.crystal
        third, fourth = (IonTensor(ions, n) for n in (3, 4))
        cubic = OrderInterpolator.from_tensors(third, dict(third.tensors()))
        for strain, relax in ((3, False), (2, True), (SHEAR, True)):
            def exact(s, d=strain, relax=relax):
                cell = strained_crystal(c, s, d)
                return ions.model(ions.relax(cell) if relax else cell)

            path = NacStrainPath([exact(s).nac for s in STRAINS], STRAINS)
            response = HigherStrainResponse(
                cubic, ions.model(c), (fourth, None), nac_path=path, strain=strain, relax=relax
            )
            for q, axis in (*DIRECTIONS, (np.array([0.5, 0, 0]), None), (np.zeros(3), None)):
                expected = difference(lambda s, q=q, axis=axis: exact(s).dynamical(q, axis))
                first = response.first.derivative(q, q_direction=axis)
                np.testing.assert_allclose(first, expected[0], atol=1e-6 * np.max(abs(expected[0])))
                for order in (1, 2):
                    got = response.derivative(q, order, variable="log", q_direction=axis)
                    want = expected[order - 1]
                    np.testing.assert_allclose(got, want, atol=1e-6 * np.max(abs(want)))

    def test_contraction_at_rest(self):
        # Undisplaced bonds must give back the dipole matrix at every mesh point.
        crystal, mesh = _wurtzite(), np.diag([2, 2, 1])
        charge = np.array([1, 1, -1, -1])[:, None, None] * np.diag([2.1, 2.1, 2.3])
        nac = NonanalyticCorrection(crystal, charge, np.diag([5.0, 5.0, 7.6]))
        cells = np.array(cells_in_supercell(mesh))
        blocks = contracted_dipole(nac, crystal, mesh, cells, np.zeros((4, 4, 4, 3)))
        for q in mesh_points(mesh.astype(float)):
            phase = np.exp(2j * np.pi * cells @ q)
            got = np.einsum("atbij,t->aibj", blocks, phase).reshape(12, 12)
            np.testing.assert_allclose((got + got.conj().T) / 2, nac.matrix(q), atol=1e-7)

    def test_direct_strain_and_input_checks(self):
        ions, c = self.ions, self.ions.crystal
        base = ions.model(c)
        models = [tuple(ions.model(strained_crystal(c, s, 3)) for s in (-h, h)) for h in (0.01, 0.02)]
        path = DirectStrain(c, 3, [0.01, 0.02], models).nac_path()
        np.testing.assert_allclose(path.strains, STRAINS)
        np.testing.assert_allclose(path.corrections[0].crystal.lattice, models[1][0].crystal.lattice)
        pair = NacStrainPath(path.corrections[1:3], path.strains[1:3])
        HigherStrainResponse(self.cubic, base, self.quartic, nac_path=pair, full_tensors=False)
        with self.assertRaisesRegex(ValueError, "derivative 3 needs"):
            self.response(base, pair)
        with self.assertRaisesRegex(ValueError, "go together"):
            HigherStrainResponse(self.cubic, base, self.quartic)
        with self.assertRaisesRegex(ValueError, "go together"):
            HigherStrainResponse(self.cubic, ions.pairs(c), self.quartic, nac_path=path)
        with self.assertRaisesRegex(ValueError, "another cell"):
            self.response(base, NacStrainPath(path.corrections, path.strains * 1.1))
        with self.assertRaisesRegex(ValueError, "distinct"):
            NacStrainPath(path.corrections[:2], [0.01, 0.01])
        self.assertEqual(DIELECTRIC, path.corrections[0]._dielectric[0, 0])


if __name__ == "__main__":
    unittest.main()
