"""Polar corrections in velocities, widths, strain response and the strained-cell workflow."""

import re
import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.check_polar import engine
from irrephon.order import OrderMesh
from irrephon.order_interpolate import OrderInterpolator
from irrephon.dynamical import central_force_model, force_constant_matrix
from irrephon.fitting import supercell_crystal, supercell_force_function, vasp_site_permutation
from irrephon.gruneisen import StrainResponse, strained_crystal
from irrephon.harmonic import HarmonicModel
from irrephon.interpolate import mesh_points, pairs_from_mesh
from irrephon.nac import NacStrainDerivative, NonanalyticCorrection
from irrephon.realspace import outcar_header
from irrephon.self_energy import SelfEnergy
from irrephon.strain_io import DirectStrain, read_dielectric, read_strain, write_strain_inputs
from irrephon.structure import Crystal
from .test_gruneisen import bond_interpolator, spring_pairs
from .test_phonons import _nacl, _wurtzite
from irrephon.transport import Transport

CONVENTIONAL = np.ones((3, 3), int) - 2 * np.eye(3, dtype=int)
CELLS = np.array([[0, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1], [-1, -1, 0], [-1, 0, -1], [0, -1, -1], [-1, -1, -1]])


def bonds(crystal):
    v = (CELLS + crystal.frac[1] - crystal.frac[0]) @ crystal.lattice.T
    # The six cation-anion neighbours, a set that small strains do not change.
    keep = np.argsort(np.linalg.norm(v, axis=1), kind="stable")[:6]
    return CELLS[keep], v[keep]


def springs(crystal, r0=2.82):
    """Pairs and cubic bond tensors of V'(r) = t + k x + c x²/2 with x = r - r0."""
    t, k, c = 0.6, 2.8, -11.0
    cells, v = bonds(crystal)
    r = np.linalg.norm(v, axis=1)[:, None, None]
    x = r - r0
    axis = v / r[:, :, 0]
    axial = axis[:, :, None] * axis[:, None, :]
    transverse = np.eye(3) - axial
    first, second = t + k * x + c * x**2 / 2, k + c * x
    pairs = spring_pairs(cells, second * axial + first / r * transverse)
    cross = ((second - first / r) / r)[..., None] * transverse[:, :, :, None] * axis[:, None, None, :]
    cubic = c * axial[:, :, :, None] * axis[:, None, None, :]
    return cells, pairs, cubic + cross + cross.transpose(0, 2, 3, 1) + cross.transpose(0, 3, 1, 2)


def tensors(s):
    """Born charges and dielectric constant with a linear strain dependence."""
    return (1.1 + 0.4 * s) * np.array([1, -1])[:, None, None] * np.eye(3), (2.3 - 0.9 * s) * np.eye(3)


def model(crystal, s, strain=3):
    """Exact strained model, short-range springs plus the dipole."""
    cell = strained_crystal(crystal, s, strain)
    return HarmonicModel(cell, springs(cell)[1], NonanalyticCorrection(cell, *tensors(s)))


class PolarTests(unittest.TestCase):
    def test_gradient(self):
        c, born, dielectric = _nacl()
        w = _wurtzite()
        charge = np.array([1, 1, -1, -1])[:, None, None] * np.diag([2.1, 2.1, 2.3])
        for crystal, z, eps in ((c, born, dielectric), (w, charge, np.diag([5.0, 5.0, 5.6]))):
            pairs = [] if crystal is w else springs(crystal)[1]
            m = HarmonicModel(crystal, pairs, NonanalyticCorrection(crystal, z, eps))
            for q in ([0.13, 0.21, -0.07], [0.5, 0.5, 0.0], [2.1, -0.4, 0.3]):
                h = 1e-5
                numeric = [
                    (m.dynamical(q + crystal.lattice.T @ e * h) - m.dynamical(q - crystal.lattice.T @ e * h))
                    / (4 * np.pi * h)
                    for e in np.eye(3)
                ]
                np.testing.assert_allclose(m.gradient(q), numeric, atol=1e-7, rtol=0)

    def test_dipole_is_counted_once(self):
        c, born, dielectric = _nacl()
        nac = NonanalyticCorrection(c, born, dielectric)
        points = mesh_points(CONVENTIONAL.astype(float))
        full = springs(c)[1] + pairs_from_mesh(c, CONVENTIONAL, [nac.matrix(q) for q in points], points)
        short = HarmonicModel.from_full(c, full, CONVENTIONAL, born, dielectric)
        exact = HarmonicModel(c, springs(c)[1], nac)
        for q in ([0.13, 0.21, -0.07], [0.0, 0.0, 0.0]):
            np.testing.assert_allclose(short.dynamical(q), exact.dynamical(q), atol=1e-10)
        for q in points[1:]:
            np.testing.assert_allclose(short.force_constants(q), force_constant_matrix(c, full, q), atol=1e-10)
        other = Crystal(c.lattice * 1.01, c.species, c.frac, c.masses)
        with self.assertRaisesRegex(ValueError, "different crystal"):
            HarmonicModel(other, full, nac)
        with self.assertRaisesRegex(ValueError, "q_direction"):
            HarmonicModel(c, full).dynamical(np.zeros(3), [1, 0, 0])

    def test_widths_at_gamma(self):
        # Reference values from phono3py 4.15.0, see check_polar.
        m = engine([4, 4, 4])
        axis = [1, 1, 0]
        r = m.linewidth(np.zeros(3), 300.0, q_direction=axis)
        np.testing.assert_allclose(r.frequencies[3:], [10.7546, 10.7546, 12.3635], atol=1e-4)
        np.testing.assert_allclose(r.hwhm[3:], [0.0071718, 0.0071718, 0.0463830], atol=1e-6)
        plain = m.linewidth(np.zeros(3), 300.0)
        np.testing.assert_allclose(plain.frequencies[3:], 10.7546, atol=1e-4)
        # Direction applies to Γ only, and neither sign nor length matters.
        for scale in (-1, 0.01):
            again = m.linewidth(np.zeros(3), 300.0, q_direction=scale * np.array(axis))
            np.testing.assert_allclose(again.hwhm, r.hwhm, atol=1e-10)
        q = np.array([0.25, 0.25, 0.0])
        np.testing.assert_array_equal(
            m.linewidth(q, 300.0, q_direction=axis).hwhm, m.linewidth(q, 300.0).hwhm
        )

    def test_conductivity(self):
        # xx components from phono3py 4.15.0, see check_polar.
        full = Transport(engine([4, 4, 4]))
        reduced = Transport(engine([4, 4, 4]), symmetry=True)
        for sigma, rta, extra in ((0.35, 57.31983, 12.15105), (None, 40.85501, 7.23728)):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="negative collision eigenvalue")
                a, b = (t.solve(300.0, sigma=sigma, lbte=True) for t in (full, reduced))
            np.testing.assert_allclose(a.rta, rta * np.eye(3), atol=1e-4)
            np.testing.assert_allclose(a.kappa - a.rta, extra * np.eye(3), atol=1e-4)
            np.testing.assert_allclose(b.kappa, a.kappa, atol=1e-9)

    def test_strain_response(self):
        c = _nacl()[0]
        cells, pairs, cubic = springs(c)
        h = 1e-4
        # On the conventional cell, opposite bonds fold together and their cubic terms cancel.
        mesh = 2 * np.eye(3, dtype=int)
        minus, plus = (model(c, s) for s in (-h, h))
        fc = bond_interpolator(c, mesh, cells, cubic)
        base = model(c, 0.0)
        # This cubic tensor has springs only.
        dipole = NacStrainDerivative(minus.nac, plus.nac, h)
        response = StrainResponse(fc, base, nac_strain=dipole, full_tensors=False)
        with self.assertWarnsRegex(RuntimeWarning, "dipole"):
            bare = StrainResponse(fc, base)
        q = np.array([0.5, 0.0, 0.0])
        np.testing.assert_allclose(
            response.force_derivative(q) - dipole.matrix(q), bare.force_derivative(q), atol=1e-9
        )
        for q, axis in (([0.13, 0.21, -0.07], None), ([0, 0, 0], [1, 1, 0]), ([0, 0, 0], None)):
            got = response.derivative(q, q_direction=axis)
            exact = (plus.dynamical(q, axis) - minus.dynamical(q, axis)) / (2 * h)
            np.testing.assert_allclose(got, exact, atol=1e-8)
        modes = response.modes(np.zeros(3), q_direction=[1, 1, 0])
        self.assertGreater(modes.frequencies[-1] - modes.frequencies[-2], 1.0)
        with self.assertRaisesRegex(ValueError, "do not match"):
            StrainResponse(fc, base, nac_strain=NacStrainDerivative(minus.nac, plus.nac, 2 * h))
        # Symmetry fixes both rocksalt sites, so relaxation changes nothing.
        relaxed = StrainResponse(fc, base, relax=True, nac_strain=dipole, full_tensors=False)
        np.testing.assert_allclose(relaxed.internal, 0, atol=1e-10)
        q = np.array([0.13, 0.21, -0.07])
        np.testing.assert_allclose(relaxed.derivative(q), response.derivative(q), atol=1e-9)

    def test_axial_and_shear_strain(self):
        c = _nacl()[0]
        cells, pairs, cubic = springs(c)
        fc = bond_interpolator(c, 2 * np.eye(3, dtype=int), cells, cubic)
        h = 1e-4
        q = np.array([0.13, 0.21, -0.07])
        diagonal = np.ones((3, 3)) / 3
        for strain in (np.diag([0, 0, 1.0]), diagonal):
            minus, plus = (model(c, s, strain) for s in (-h, h))
            np.testing.assert_allclose(np.linalg.det(plus.crystal.lattice), np.linalg.det(c.lattice) * np.exp(h))
            response = StrainResponse(
                fc,
                model(c, 0),
                strain=strain,
                nac_strain=NacStrainDerivative(minus.nac, plus.nac, h),
                full_tensors=False,
            )
            got = response.derivative(q)
            np.testing.assert_allclose(got, (plus.dynamical(q) - minus.dynamical(q)) / (2 * h), atol=1e-7)
        for bad in (np.triu(np.ones((3, 3))), np.zeros((3, 3)), 4, np.ones(3)):
            with self.assertRaises(ValueError):
                strained_crystal(c, 0.01, bad)
        # A [111] strain of fluorite frees the anion sublattice shift.
        from .test_joint import fluorite

        with TemporaryDirectory() as tmp:
            mesh = np.eye(3, dtype=int)
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                write_strain_inputs(fluorite(), mesh, Path(tmp) / "volume", (0.01,))
                write_strain_inputs(fluorite(), mesh, Path(tmp) / "axis", (0.01,), strain=np.diag([0, 0, 1.0]))
            with self.assertWarnsRegex(UserWarning, "internal"):
                write_strain_inputs(fluorite(), mesh, Path(tmp) / "diagonal", (0.01,), strain=diagonal)

    def test_step_extrapolation(self):
        c = _nacl()[0]
        steps = np.array([0.01, 0.02, 0.04])
        direct = DirectStrain(c, 3, steps, [(model(c, -s), model(c, s)) for s in steps])
        h = 1e-4
        q = np.array([0.13, 0.21, -0.07])
        exact = (model(c, h).dynamical(q) - model(c, -h).dynamical(q)) / (2 * h)
        errors = [np.linalg.norm(d - exact) for d in direct.step_derivatives(q)]
        self.assertAlmostEqual(errors[2] / errors[1], 4, delta=0.1)
        self.assertLess(np.linalg.norm(direct.derivative(q) - exact), errors[0] / 20)
        self.assertLess(np.linalg.norm(direct.dynamical(q) - model(c, 0).dynamical(q)), 1e-5)
        with self.assertRaisesRegex(ValueError, "reference"):
            DirectStrain(c, 3, steps[:1], direct.models[:1])
        with self.assertRaisesRegex(ValueError, "strained cell"):
            DirectStrain(c, 3, steps, [pair[::-1] for pair in direct.models])

    def test_strained_files(self):
        c, _, _ = _nacl()
        steps = (0.01, 0.02)
        points = mesh_points(CONVENTIONAL.astype(float))
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            write_strain_inputs(c, CONVENTIONAL, root, steps, polar=True)
            with self.assertRaises(FileExistsError):
                write_strain_inputs(c, CONVENTIONAL, root, steps)
            expected = []
            for i, h in enumerate(steps):
                for name, s in (("minus", -h), ("plus", h)):
                    exact = model(c, s)
                    expected.append(exact)
                    blocks = [exact.nac.matrix(q) for q in points]
                    full = exact.pairs + pairs_from_mesh(exact.crystal, CONVENTIONAL, blocks, points)
                    fake_forces(root / f"s{i:02d}_{name}", exact.crystal, full)
                    fake_dielectric(root / f"s{i:02d}_{name}/dielectric", exact.crystal, *tensors(s))
            result = read_strain(root)
            self.assertIsInstance(result, DirectStrain)
            got = [m for pair in result.models for m in pair]
            for q, axis in (([0.13, 0.21, -0.07], None), ([0, 0, 0], [1, 0, 0])):
                for a, b in zip(got, expected, strict=True):
                    np.testing.assert_allclose(a.dynamical(q, axis), b.dynamical(q, axis), atol=1e-7)
            self.assertEqual(result.nac_strain(1).step, 0.02)
            # Tensors from the neighbouring strain must be rejected.
            path = root / "s00_plus/dielectric/OUTCAR"
            path.write_bytes((root / "s01_plus/dielectric/OUTCAR").read_bytes())
            with self.assertRaisesRegex(ValueError, "positions|volume"):
                read_strain(root)

    def test_dielectric_order(self):
        # Interleaved species are regrouped by VASP.
        w = _wurtzite()
        order = [0, 2, 1, 3]
        c = Crystal(w.lattice, [w.species[i] for i in order], w.frac[order], w.masses[order])
        born = np.arange(36, dtype=float).reshape(4, 3, 3) / 7
        with TemporaryDirectory() as tmp:
            fake_dielectric(Path(tmp), c, born, np.diag([5.0, 5.0, 5.6]))
            z, eps = read_dielectric(Path(tmp) / "OUTCAR", c)
        np.testing.assert_allclose(z, born, atol=1e-5)
        np.testing.assert_allclose(eps, np.diag([5.0, 5.0, 5.6]))

    def test_finite_field_dielectric(self):
        # LCALCEPS, the only response VASP offers for SCAN, omits "in DFT" from the header.
        c = _nacl()[0]
        born, eps = tensors(0.0)
        with TemporaryDirectory() as tmp:
            fake_dielectric(Path(tmp), c, born, eps)
            path = Path(tmp) / "OUTCAR"
            text = path.read_text()
            self.assertIn("local field effects in DFT)", text)
            path.write_text(text.replace("local field effects in DFT)", "local field effects)"))
            z, e = read_dielectric(path, c)
            np.testing.assert_allclose(z, born, atol=1e-5)
            np.testing.assert_allclose(e, eps, atol=1e-5)
            path.write_text(text.replace("local field effects in DFT)", "local field effects in RPA (Hartree))"))
            with self.assertRaisesRegex(ValueError, "lacks a dielectric tensor"):
                read_dielectric(path, c)

    def test_strain_with_fixed_positions_and_volume(self):
        # A traceless strain that annihilates the bond keeps both sites and the volume.
        c = _nacl()[0]
        x = c.lattice @ (c.frac[1] - c.frac[0])
        a = np.array([1, -1, 0]) / np.sqrt(2)
        b = np.cross(x / np.linalg.norm(x), a)
        minus, plus = (strained_crystal(c, s, np.outer(a, a) - np.outer(b, b)) for s in (-0.01, 0.01))
        np.testing.assert_allclose(minus.cartesian, plus.cartesian, atol=1e-12)
        with TemporaryDirectory() as tmp:
            fake_dielectric(Path(tmp), minus, *tensors(0.0))
            read_dielectric(Path(tmp) / "OUTCAR", minus)
            with self.assertRaisesRegex(ValueError, "lattice"):
                read_dielectric(Path(tmp) / "OUTCAR", plus)

    def test_unconverged_dielectric(self):
        c = _nacl()[0]
        with TemporaryDirectory() as tmp:
            fake_dielectric(Path(tmp), c, *tensors(0.0))
            path = Path(tmp) / "OUTCAR"
            text = path.read_text()
            last = text.rindex("EDIFF is reached")
            path.write_text(text[:last] + "EDIFF was not reached" + text[last + 16 :])
            with self.assertRaisesRegex(ValueError, "1 of 2 electronic loops"):
                read_dielectric(path, c)
            # Shorter columns are readable, the lattice must still agree.
            path.write_text(re.sub(r"(\.\d{6})\d{3}\b", r"\1", text))
            read_dielectric(path, c)

    def test_archived_dielectric(self):
        root = Path(__file__).parents[1] / "dft/zirconia/hkp_results/dielectric"
        born, dielectric = read_dielectric(root / "OUTCAR_excerpt", Crystal.from_poscar(root / "POSCAR"))
        saved = np.load(root / "tensors.npz")
        np.testing.assert_allclose(born, saved["born"])
        np.testing.assert_allclose(dielectric, saved["dielectric"])

    def test_tadpole_gauge(self):
        c = _wurtzite()
        grid = OrderMesh(c, np.diag([1, 1, 2]), 3)
        cubic = OrderInterpolator(grid, np.random.default_rng(15).normal(size=grid.count))
        pairs = central_force_model(c, 2.0, 8.0)
        for pair in pairs:
            pair.phi[:] += np.trace(pair.phi) * 0.1 * np.eye(3)
        born = np.array([1, 1, -1, -1])[:, None, None] * np.diag([1.0, 1.0, 1.1])
        nac = NonanalyticCorrection(c, born, np.diag([5.0, 5.0, 5.6]))
        m = SelfEnergy(cubic, HarmonicModel(c, pairs, nac), [2, 2, 2])
        gamma = np.zeros(3)
        before = m.shifts(gamma, 1000.0, epsilon=0.2, q_direction=[1, 0, 0]).tadpole
        f, u = m._modes(gamma)
        doublets = [i for i in range(3, 11) if f[i + 1] - f[i] < 1e-7]
        self.assertTrue(doublets)
        for i in doublets:
            u[:, [i, i + 1]] = u[:, [i, i + 1]] @ np.array([[0.6, -0.8], [0.8, 0.6]])
        after = m.shifts(gamma, 1000.0, epsilon=0.2, q_direction=[1, 0, 0]).tadpole
        self.assertGreater(abs(before).max(), 1e-5)
        np.testing.assert_allclose(after, before, atol=1e-15)

    def test_direction_inputs(self):
        m = engine([1, 1, 1])
        with self.assertRaisesRegex(ValueError, "zero"):
            m.linewidth([0.25, 0, 0], 300.0, q_direction=[0, 0, 0])
        plain = SelfEnergy(m.cubic, m.pairs, m.mesh)
        with self.assertRaisesRegex(ValueError, "nonanalytic"):
            plain.linewidth([0.25, 0, 0], 300.0, q_direction=[1, 0, 0])

    def test_empty_heat_current_sector(self):
        # Every point of a 2×2×2 grid is its own inverse, so all velocities vanish.
        options = dict(sigma=0.35, lbte=True, boundary_mfp_um=0.1)
        full = Transport(engine([2, 2, 2])).solve(300.0, **options)
        reduced = Transport(engine([2, 2, 2]), symmetry=True).solve(300.0, **options)
        self.assertEqual(reduced.collision.shape, (0, 0))
        np.testing.assert_allclose(reduced.kappa, full.kappa, atol=1e-12)
        np.testing.assert_allclose(reduced.mode_kappa, full.mode_kappa, atol=1e-12)

    def test_internal_coordinate_warning(self):
        with TemporaryDirectory() as tmp, self.assertWarnsRegex(UserWarning, "1 internal"):
            write_strain_inputs(_wurtzite(), np.eye(3, dtype=int), Path(tmp) / "w", (0.01,))


def fake_forces(root, crystal, pairs):
    """OUTCAR force tables for every POSCAR of one joint measurement."""
    import json

    for i, probe in enumerate(json.loads((root / "manifest.json").read_text())["probes"]):
        cell = np.array(probe["supercell"])
        host = supercell_crystal(crystal, cell)
        order = vasp_site_permutation(host.species)
        evaluate = supercell_force_function(crystal, pairs, cell)
        for sign in ("plus", "minus"):
            folder = root / f"p{i:03d}_{sign}"
            moved = Crystal.from_poscar(folder / "POSCAR")
            shift = moved.frac - host.frac[order]
            shift -= np.rint(shift)
            u = np.empty((host.n_atoms, 3))
            u[order] = shift @ host.lattice.T
            f = evaluate(u.reshape(-1, crystal.n_atoms, 3)).reshape(-1, 3)[order]
            table(folder / "OUTCAR", moved.lattice, moved.cartesian, f)


def table(path, lattice, positions, forces, extra=""):
    with path.open("w") as out:
        out.write(outcar_header(lattice))
        print(" POSITION TOTAL-FORCE (eV/Angst)\n -------------------", file=out)
        np.savetxt(out, np.c_[positions, forces], fmt="%.12f")
        out.write(extra + "\n Elapsed time (sec): 1.0\n")


def fake_dielectric(folder, crystal, born, dielectric):
    order = vasp_site_permutation(crystal.species)

    def rows(matrix, first=""):
        return "".join(
            (f"    {i + 1}" if first else "    ") + "".join(f"{x:14.6f}" for x in row) + "\n"
            for i, row in enumerate(matrix)
        )

    text = "".join(f"\n Iteration   {i}(   1)\n aborting loop because EDIFF is reached\n" for i in (1, 2)) + (
        "\n MACROSCOPIC STATIC DIELECTRIC TENSOR (including local field effects in DFT)\n ----\n"
        + rows(dielectric)
        + " ----\n BORN EFFECTIVE CHARGES (including local field effects) (in |e|, cummulative output)\n ----\n"
        + "".join(f" ion    {i + 1}\n" + rows(born[a], "n") for i, a in enumerate(order))
    )
    table(folder / "OUTCAR", crystal.lattice, crystal.cartesian[order], np.zeros((crystal.n_atoms, 3)), text)


if __name__ == "__main__":
    unittest.main()
