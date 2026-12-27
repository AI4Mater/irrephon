"""Internal relaxation under strain in polar crystals, against a point-charge energy.

Rigid charges in a uniform dielectric plus cation-anion and anion-anion springs. The Ewald
splitting is that of `NonanalyticCorrection`, whose matrix is then exactly the
reciprocal part of the force constants. The reference relaxes atoms in finitely
strained cells with forces from its own reciprocal sum, so it shares no code
with the first-order force balance.
"""

import unittest
import warnings
from dataclasses import replace
from itertools import product
from math import erfc
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.reproduce_prb import fluorite
from irrephon.anharmonic.gruneisen import (
    StrainResponse,
    internal_response,
    relaxed_crystal,
    strain_tensor,
    strained_crystal,
)
from irrephon.derivatives.interpolate import OrderInterpolator
from irrephon.derivatives.order import OrderMesh
from irrephon.harmonic.dynamical import Pair
from irrephon.harmonic.interpolate import mesh_points, pairs_from_mesh
from irrephon.harmonic.model import HarmonicModel
from irrephon.harmonic.nac import NAC_FACTOR_VASP, NacStrainDerivative, NonanalyticCorrection
from irrephon.io.strain import read_strain, write_strain_inputs
from irrephon.symmetry.structure import Crystal

from .test_order_io import fake_forces
from .test_phonons import _wurtzite
from .test_polar import fake_dielectric

DIELECTRIC = 2.4
# A dense reciprocal sum leaves only the bonded pairs in the real-space part.
SHELLS = 3000
TRACELESS = np.array([[0.5, 0, 0.3], [0, 0.5, 0], [0.3, 0, -1.0]])


class Ions:
    """One ionic crystal, with its nearest bonds listed once and kept under strain."""

    def __init__(self, crystal, charges, stiffness=14.0, tension=0.0, anion=5.0):
        self.charges = np.array(charges, float)
        # Keep atoms away from cell faces, since `Crystal` wraps coordinates.
        crystal = replace(crystal, frac=crystal.frac + 0.05)
        cells = np.array(list(product(range(-2, 3), repeat=3)))
        self.bonds = []
        for a, b in product(range(crystal.n_atoms), repeat=2):
            unlike = self.charges[a] > 0 > self.charges[b]
            if not unlike and not (self.charges[a] < 0 and self.charges[b] < 0 and a <= b):
                continue
            r = np.linalg.norm((cells + crystal.frac[b] - crystal.frac[a]) @ crystal.lattice.T, axis=1)
            for i in np.flatnonzero((r > 0.1) & (r < 1.15 * r[r > 0.1].min())):
                if a == b and tuple(cells[i]) < (0, 0, 0):
                    continue
                spring = (stiffness, tension) if unlike else (anion, 0.0)
                self.bonds.append((a, b, cells[i], r[i], *spring))
        self.crystal = self.relax(crystal)

    def nac(self, crystal):
        born = self.charges[:, None, None] * np.eye(3)
        return NonanalyticCorrection(crystal, born, DIELECTRIC * np.eye(3), n_g=SHELLS)

    def radial(self, bond, r, alpha):
        """V', V'' and V''' of the spring and the screened charge pair."""
        a, b, _, length, stiffness, tension = bond
        x, c = r - length, -3 * stiffness
        spring = np.array([tension + stiffness * x + c * x * x / 2, stiffness + c * x, c])
        e, g = erfc(alpha * r), 2 * alpha / np.sqrt(np.pi) * np.exp(-((alpha * r) ** 2))
        k = 2 * alpha**2
        coulomb = np.array(
            [
                -e / r**2 - g / r,
                2 * e / r**3 + 2 * g / r**2 + k * g,
                -6 * e / r**4 - 6 * g / r**3 - 2 * k * g / r - k * k * r * g,
            ]
        )
        return spring + NAC_FACTOR_VASP / DIELECTRIC * self.charges[a] * self.charges[b] * coulomb

    def alpha(self, crystal):
        volume = abs(np.linalg.det(crystal.lattice))
        cutoff = (3 * SHELLS / (4 * np.pi * volume)) ** (1 / 3)
        return np.pi * cutoff / np.sqrt(np.log(1e10))

    def vectors(self, crystal):
        for bond in self.bonds:
            a, b, cell = bond[:3]
            v = crystal.lattice @ (cell + crystal.frac[b] - crystal.frac[a])
            r = np.linalg.norm(v)
            yield bond, v / r, r

    def forces(self, crystal):
        f = np.zeros((crystal.n_atoms, 3))
        alpha = self.alpha(crystal)
        for bond, n, r in self.vectors(crystal):
            pull = self.radial(bond, r, alpha)[0] * n
            f[bond[0]] += pull
            f[bond[1]] -= pull
        m = 14
        grid = np.array(list(product(range(-m, m + 1), repeat=3)))
        g = 2 * np.pi * grid[np.any(grid, axis=1)] @ np.linalg.inv(crystal.lattice)
        square = np.sum(g * g, axis=1)
        keep = square < 4 * alpha**2 * 26
        g, square = g[keep], square[keep]
        wave = np.exp(1j * crystal.cartesian @ g.T)
        weight = np.exp(-square / (4 * alpha**2)) / square
        total = self.charges @ wave
        field = (wave.conj() * total * weight).imag @ g
        volume = abs(np.linalg.det(crystal.lattice))
        return f - 4 * np.pi * NAC_FACTOR_VASP / (DIELECTRIC * volume) * self.charges[:, None] * field

    def pairs(self, crystal):
        pairs, onsite = [], np.zeros((crystal.n_atoms, 3, 3))
        alpha = self.alpha(crystal)
        for bond, n, r in self.vectors(crystal):
            a, b, cell = bond[:3]
            first, second, _ = self.radial(bond, r, alpha)
            block = second * np.outer(n, n) + first / r * (np.eye(3) - np.outer(n, n))
            pairs += [Pair(a, b, cell, -block), Pair(b, a, -cell, -block)]
            onsite[a] += block
            onsite[b] += block
        return pairs + [Pair(a, a, np.zeros(3, int), block) for a, block in enumerate(onsite)]

    def model(self, crystal):
        return HarmonicModel(crystal, self.pairs(crystal), self.nac(crystal))

    def relax(self, crystal):
        """Newton iteration on the forces of this energy at a fixed lattice."""
        n = crystal.n_atoms
        for _ in range(30):
            f = self.forces(crystal)
            if np.max(abs(f)) < 1e-10:
                return crystal
            phi = self.model(crystal).force_constants(np.zeros(3)).real
            step = (np.linalg.pinv(phi, rcond=1e-6) @ f.ravel()).reshape(n, 3)
            crystal = replace(crystal, frac=crystal.frac + np.linalg.solve(crystal.lattice, step.T).T)
        raise AssertionError("no equilibrium")

    def cubic(self, mesh):
        """Short-range third derivatives, without the reciprocal part."""
        c = self.crystal
        model = OrderMesh(c, mesh, 3)
        d = 3 * c.n_atoms
        blocks = {key: np.zeros((d, d, d), complex) for key in model.ordered_keys()}
        alpha = self.alpha(c)
        for bond, n, r in self.vectors(c):
            first, second, third = self.radial(bond, r, alpha)
            axial = np.outer(n, n)
            cross = (second - first / r) / r * np.einsum("ij,k->ijk", np.eye(3) - axial, n)
            tensor = third * np.einsum("ij,k->ijk", axial, n)
            tensor = tensor + cross + cross.transpose(0, 2, 1) + cross.transpose(2, 0, 1)
            legs = np.zeros((len(model.points), 3, d), complex)
            legs[:, :, 3 * bond[0] : 3 * bond[0] + 3] -= np.eye(3)
            phase = np.exp(2j * np.pi * model.points @ bond[2])
            legs[:, :, 3 * bond[1] : 3 * bond[1] + 3] += phase[:, None, None] * np.eye(3)
            for key, block in blocks.items():
                block += np.einsum("ijk,ia,jb,kc->abc", tensor, *(legs[i] for i in key), optimize=True)
        return OrderInterpolator.from_tensors(model, blocks)

    def measured(self, strain, h):
        """Internal shift per unit strain from cells relaxed at ∓h."""
        moved = []
        for s in (-h, h):
            cell = self.relax(strained_crystal(self.crystal, s, strain))
            u = (cell.frac - self.crystal.frac) @ cell.lattice.T
            moved.append(u - u.mean(axis=0))
        return (moved[1] - moved[0]) / (2 * h)


class PolarRelaxationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c = replace(_wurtzite(), species=["Na", "Na", "Cl", "Cl"], masses=np.array([22.99, 22.99, 35.45, 35.45]))
        cls.wurtzite = Ions(c, 1.3 * np.array([1, 1, -1, -1]))
        c = fluorite()
        c = replace(c, lattice=5.08 * c.lattice)
        cation = [list(c.species).count(s) == 1 for s in c.species]
        cls.fluorite = Ions(c, np.where(cation, 2.0, -1.0))

    def test_reference_energy(self):
        # The Hessian used below is the derivative of the independent forces.
        ions = self.wurtzite
        c, h = ions.crystal, 1e-4
        phi = ions.model(c).force_constants(np.zeros(3)).real
        for i in (0, 5, 8):
            u = np.zeros(12)
            u[i] = h
            move = np.linalg.solve(c.lattice, u.reshape(4, 3).T).T
            f = [ions.forces(replace(c, frac=c.frac + s * move)).ravel() for s in (1, -1)]
            np.testing.assert_allclose((f[1] - f[0]) / (2 * h), phi[i], atol=1e-5)

    def test_internal_shift(self):
        shear = np.array([[0, 0, 1.0], [0, 0, 0], [1.0, 0, 0]])
        diagonal = np.ones((3, 3)) / 3
        for ions, strain in (
            (self.wurtzite, np.diag([0, 0, 1.0])),
            (self.wurtzite, shear),
            (self.fluorite, diagonal),
        ):
            got = internal_response(ions.crystal, ions.model(ions.crystal), strain)
            exact = ions.measured(strain, 1e-3)
            self.assertGreater(np.max(abs(exact)), 0.05)
            np.testing.assert_allclose(got, exact, atol=2e-5)
            # Dropping the dipole gives a visibly different answer.
            short = internal_response(ions.crystal, ions.pairs(ions.crystal), strain)
            self.assertGreater(np.max(abs(short - exact)), 0.01)

    def test_shift_from_supercell_constants(self):
        # Full force constants on a finite mesh, as a supercell fit provides them.
        ions = self.wurtzite
        c = ions.crystal
        exact = internal_response(c, ions.model(c), np.diag([0, 0, 1.0]))
        mesh = np.diag([2, 2, 2])
        points = mesh_points(mesh.astype(float))
        blocks = [ions.model(c).force_constants(q) for q in points]
        full = pairs_from_mesh(c, mesh, blocks, points)
        born, eps = ions.charges[:, None, None] * np.eye(3), DIELECTRIC * np.eye(3)
        model = HarmonicModel.from_full(c, full, mesh, born, eps)
        got = internal_response(c, model, np.diag([0, 0, 1.0]))
        np.testing.assert_allclose(got, exact, atol=0.02 * np.max(abs(exact)))

    def test_phonon_derivative(self):
        # A traceless strain keeps the volume and with it the Ewald splitting.
        ions = self.wurtzite
        c = ions.crystal
        mesh = np.diag([3, 3, 2])
        cubic = ions.cubic(mesh)
        base = ions.model(c)
        z = internal_response(c, base, TRACELESS)
        h = 5e-4
        cells = [relaxed_crystal(c, s, TRACELESS, z) for s in (-h, h)]
        nac = NacStrainDerivative(*(ions.nac(x) for x in cells), h)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Γ acoustic")
            response = StrainResponse(cubic, base, strain=TRACELESS, relax=True, nac_strain=nac, full_tensors=False)
            given = StrainResponse(cubic, base, strain=TRACELESS, relax=z, nac_strain=nac, full_tensors=False)
        np.testing.assert_allclose(response.internal, z, atol=1e-12)
        exact = [ions.model(ions.relax(strained_crystal(c, s, TRACELESS))) for s in (-h, h)]
        for q, axis in (([0.13, 0.21, -0.07], None), ([0, 0, 0], [0, 0, 1]), ([0, 0, 0], [1, 0, 0])):
            q = np.array(q, float)
            got = response.derivative(q, q_direction=axis)
            np.testing.assert_allclose(given.derivative(q, q_direction=axis), got, atol=1e-10)
            reference = (exact[1].dynamical(q, axis) - exact[0].dynamical(q, axis)) / (2 * h)
            np.testing.assert_allclose(got, reference, atol=1e-5 * np.max(abs(reference)))
        clamped = NacStrainDerivative(*(ions.nac(strained_crystal(c, s, TRACELESS)) for s in (-h, h)), h)
        with self.assertRaisesRegex(ValueError, "internal shifts"):
            StrainResponse(cubic, base, strain=TRACELESS, relax=True, nac_strain=clamped)
        with self.assertRaisesRegex(ValueError, "internal shifts"):
            StrainResponse(cubic, base, strain=TRACELESS, nac_strain=nac)
        offset = [replace(x, frac=x.frac + [[0, 0, 1e-3], [0, 0, 1e-3], [0, 0, 0], [0, 0, 0]]) for x in cells]
        with self.assertRaisesRegex(ValueError, "centered"):
            StrainResponse(
                cubic, base, strain=TRACELESS, relax=True, nac_strain=NacStrainDerivative(*map(ions.nac, offset), h)
            )
        with self.assertRaisesRegex(ValueError, "one finite Cartesian shift"):
            StrainResponse(cubic, base, strain=TRACELESS, relax=z[:2], nac_strain=nac)

    def test_relaxed_files(self):
        ions = self.wurtzite
        c = ions.crystal
        mesh = np.diag([1, 1, 2])
        points = mesh_points(mesh.astype(float))
        strain = np.diag([0, 0, 1.0])
        z = internal_response(c, ions.model(c), strain)
        steps = (0.005, 0.01)
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                write_strain_inputs(c, mesh, root, steps, strain=strain, polar=True, internal=z)
            for i, h in enumerate(steps):
                for name, s in (("minus", -h), ("plus", h)):
                    cell = relaxed_crystal(c, s, strain, z)
                    exact = ions.model(cell)
                    full = pairs_from_mesh(cell, mesh, [exact.force_constants(q) for q in points], points)
                    folder = root / f"s{i:02d}_{name}"
                    fake_forces(folder / "harmonic", cell, full)
                    born = ions.charges[:, None, None] * np.eye(3)
                    fake_dielectric(folder / "dielectric", cell, born, DIELECTRIC * np.eye(3))
            direct = read_strain(root)
        np.testing.assert_allclose(direct.internal, z, atol=1e-12)
        h = 1e-3
        exact = [ions.model(ions.relax(strained_crystal(c, s, strain))) for s in (-h, h)]
        # At a mesh point the interpolation is exact.
        q = np.array([0, 0, 0.5])
        reference = (exact[1].dynamical(q) - exact[0].dynamical(q)) / (2 * h)
        np.testing.assert_allclose(direct.derivative(q), reference, atol=1e-3 * np.max(abs(reference)))
        self.assertEqual(direct.nac_strain().step, 0.005)
        lopsided = z + [[0.1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "symmetry"):
            write_strain_inputs(c, mesh, Path(tmp) / "bad", steps, strain=strain, internal=lopsided)

    def test_atoms_on_a_cell_face(self):
        ions = self.wurtzite
        shifted = ions.crystal
        face = replace(shifted, frac=shifted.frac - [0, 0, shifted.frac[0, 2]])
        strain = np.diag([0, 0, 1.0])
        z = internal_response(shifted, ions.model(shifted), strain)
        for s in (-0.01, 0.01):
            a, b = (relaxed_crystal(c, s, strain, z) for c in (face, shifted))
            np.testing.assert_allclose(a.frac - a.frac[0], b.frac - b.frac[0], atol=1e-12)
        crowded = replace(face, frac=face.frac + [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0.9999 - face.frac[3, 2]]])
        with self.assertRaisesRegex(ValueError, "cell face"):
            for s in (-0.01, 0.01):
                relaxed_crystal(crowded, s, strain, z)

    def test_strain_tensor_scale(self):
        ions = self.wurtzite
        model = ions.model(ions.crystal)
        z = internal_response(ions.crystal, model, 3)
        tensor = internal_response(ions.crystal, model, 2 * strain_tensor(ions.crystal, 3))
        np.testing.assert_allclose(tensor, 2 * z, atol=1e-10)

    def test_wrapped_cells_are_rejected(self):
        c = _wurtzite()
        born = np.array([2, 2, -2, -2])[:, None, None] * np.eye(3)
        frac = c.frac - c.frac[0]
        cells = []
        for sign in (-1, 1):
            shift = np.zeros((4, 3))
            shift[0, 2] = sign * 8e-5
            cells.append(Crystal(c.lattice, c.species, frac + shift, c.masses))
        with self.assertRaisesRegex(ValueError, "wrapped"):
            NacStrainDerivative(*(NonanalyticCorrection(x, born, 5 * np.eye(3)) for x in cells), 5e-4)


if __name__ == "__main__":
    unittest.main()
