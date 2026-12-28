"""Run the examples of the manual and compare them with the printed output."""

import contextlib
import doctest
import functools
import importlib.util
import io
import json
import pkgutil
import re
import shutil
import subprocess
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

import irrephon
from irrephon import Crystal, OrderMesh, design_order
from irrephon.symmetry.supercell import supercell_crystal

from .test_order_io import write_forces
from .test_polar import fake_dielectric

DOCS = Path(__file__).resolve().parents[1] / "docs"
NUMBER = re.compile(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?")


def blocks(text):
    """Python blocks, each with the text block that follows it or None."""
    found = re.finditer(r"^```python\n(.*?)^```\n(?:\n```text\n(.*?)^```$)?", text, re.DOTALL | re.MULTILINE)
    return [(m[1], m[2]) for m in found]


def same(printed, expected):
    """Equal words, equal integers, and decimals equal to one unit of the last printed digit."""
    # A minus sign can take the place of the space that NumPy puts after a bracket.
    words = [re.sub(r"\[\s+", "[", NUMBER.sub("#", s)).split() for s in (printed, expected)]
    if words[0] != words[1]:
        return False
    for a, b in zip(NUMBER.findall(printed), NUMBER.findall(expected), strict=True):
        mantissa, _, exponent = b.lower().partition("e")
        unit = 10.0 ** (int(exponent or 0) - len(mantissa.partition(".")[2])) if "." in b else 0
        if abs(float(a) - float(b)) > 1.01 * unit:
            return False
    return True


def run(text, name="manual", space=None, before=lambda code: None):
    """Yield the output and expected text of every example in one namespace."""
    space = {"__name__": "manual"} if space is None else space
    for code, expected in blocks(text):
        out = io.StringIO()
        before(code)
        with contextlib.redirect_stdout(out), np.printoptions(linewidth=100):
            exec(compile(code, name, "exec"), space)  # noqa: S102 - run repository examples as tests
        yield code, out.getvalue(), expected


def spring_forces(crystal, record):
    """Anharmonic springs with the harmonic part of the CaF2 model in the recipes, in place of VASP."""
    host = supercell_crystal(crystal, np.array(record["cell"]))
    positions = host.cartesian + np.reshape(record["shift"], (-1, 3))
    images = np.array(list(np.ndindex(5, 5, 5))) - 2
    shifts = images @ host.lattice.T
    result = np.zeros_like(positions)
    for i, here in enumerate(host.cartesian):
        rest = host.cartesian[:, None] + shifts - here
        now = positions[:, None] + shifts - positions[i]
        length, stretched = np.linalg.norm(rest, axis=2), np.linalg.norm(now, axis=2)
        for bond, stiffness in ((2.364, 4.9), (2.73, 0.9), (3.861, 0.1)):
            j = np.abs(length - bond) < 0.01
            decay = np.exp(-1.5 * (stretched[j] - length[j]))
            pull = stiffness / 1.5 * (1 - decay) * decay
            result[i] += (pull / stretched[j]) @ now[j]
    return result


def imitate_programs(code, crystal, born, dielectric):
    """Write the files that a recipe reads after a run of VASP or phonopy."""
    if "from_poscar" in code:
        crystal.write_poscar("POSCAR")
    if "read_dielectric(" in code:
        Path("dielectric").mkdir()
        fake_dielectric(Path("dielectric"), crystal, born, dielectric)
    if "fit_order_manifest(" in code:
        noise = np.random.default_rng(0)
        for manifest in Path().glob("*/manifest.json"):
            for record in json.loads(manifest.read_text())["records"]:
                forces = spring_forces(crystal, record)
                if manifest.parent.name == "steps":
                    forces += noise.normal(scale=1e-4, size=forces.shape)
                write_forces(manifest.parent / record["id"], crystal, record, forces)
    if "phonopy.load(" in code:
        from phonopy import Phonopy
        from phonopy.structure.atoms import PhonopyAtoms

        cell = PhonopyAtoms(symbols=crystal.species, cell=crystal.lattice.T, scaled_positions=crystal.frac)
        phonon = Phonopy(cell, supercell_matrix=np.diag([3, 3, 3]), primitive_matrix=np.eye(3))
        phonon.generate_displacements(distance=0.01)
        forces = []
        for moved in phonon.supercells_with_displacements:
            # Harmonic springs between all atoms closer than 0.6 a, with minimum images of the large cell.
            rest, cell = phonon.supercell.positions, phonon.supercell.cell
            bonds = rest[None] - rest[:, None]
            bonds -= np.rint(bonds @ np.linalg.inv(cell)) @ cell
            length = np.linalg.norm(bonds, axis=2)
            i, j = np.nonzero((length > 0.1) & (length < 3))
            n, u = bonds[i, j] / length[i, j][:, None], moved.positions - rest
            force = np.zeros_like(rest)
            np.add.at(force, i, 4 * np.sum((u[j] - u[i]) * n, axis=1)[:, None] * n)
            forces.append(force)
        phonon.forces = forces
        phonon.save("phonopy_params.yaml")


class ManualTests(unittest.TestCase):
    def test_recipes(self):
        """Every recipe runs on its own after the example data at the top of the page."""
        text = (DOCS / "recipes.md").read_text()
        fences = re.findall(r"^```(.*)$", text, re.MULTILINE)
        self.assertEqual(set(fences[1::2]), {""})
        found = blocks(text)
        self.assertEqual(len(found), fences.count("python"))
        self.assertEqual(sum(expected is not None for _, expected in found), fences.count("text"))
        first, *recipes = re.split(r"^(?=###? )", text, flags=re.MULTILINE)
        data = {"__name__": "manual"}
        self.assertEqual([printed for _, printed, _ in run(first, space=data)], [""])
        for recipe in recipes:
            title = recipe.partition("\n")[0]
            needed = set(re.findall(r"^(?:import|from) (ase|matplotlib|phonopy)\b", recipe, re.MULTILINE))
            if not all(importlib.util.find_spec(module) for module in needed):
                continue
            with (self.subTest(title), tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder),
                  warnings.catch_warnings()):
                warnings.simplefilter("ignore")
                files = functools.partial(imitate_programs, crystal=data["crystal"], born=data["born"],
                                          dielectric=data["dielectric"])
                for code, printed, expected in run(recipe, title, dict(data), files):
                    self.assertEqual(expected is None, not printed, code)
                    if expected is not None:
                        self.assertTrue(same(printed, expected), f"{code}\nprinted:\n{printed}\nexpected:\n{expected}")

    def check(self, name):
        text = (DOCS / name).read_text()
        fences = re.findall(r"^```(.*)$", text, re.MULTILINE)
        self.assertEqual(set(fences[1::2]), {""})
        self.assertLessEqual(set(fences[::2]), {"python", "text", "bash", "{toctree}"})
        found = blocks(text)
        # Every example runs, and every printed output belongs to one.
        self.assertEqual(len(found), fences.count("python"))
        self.assertEqual(sum(expected is not None for _, expected in found), fences.count("text"))
        count = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for code, printed, expected in run(text, name):
                self.assertEqual(expected is None, not printed, code)
                if expected is not None:
                    self.assertTrue(same(printed, expected), f"{code}\nprinted:\n{printed}\nexpected:\n{expected}")
                    count += 1
        self.assertGreater(count, 0)

    def test_comparison(self):
        self.assertTrue(same("a 0.12 3 1.0E-05", "a 0.13 3 1.0e-5"))
        for printed, expected in (("0.0", "0.2"), ("1.9e-5", "1.0e-5"), ("3.473", "3.53"), ("3", "4"), ("a", "b")):
            self.assertFalse(same(printed, expected), printed)

    def test_docstrings(self):
        attempted = 0
        for module in pkgutil.walk_packages(irrephon.__path__, "irrephon."):
            result = doctest.testmod(importlib.import_module(module.name))
            self.assertEqual(result.failed, 0, module.name)
            attempted += result.attempted
        self.assertGreater(attempted, 0)

    def test_every_interactive_figure_exists(self):
        script = (DOCS / "_static/labs.js").read_text()
        drawn = set(re.findall(r"^  labs\.(\w+) = ", script, re.MULTILINE))
        asked = {name for p in DOCS.rglob("*.md") for name in re.findall(r'data-lab="(\w+)"', p.read_text())}
        self.assertEqual(drawn, asked)

    @unittest.skipUnless(shutil.which("node"), "needs Node.js")
    def test_wave_symmetry_and_response(self):
        script = """
            const p = require(process.argv[1]);
            console.log(JSON.stringify({
              edge: p.decays(0, {heavy: 69}).length,
              sums: [0,1,2,3,4,5].map(k => p.phases([1,2,k], 6)),
              stars: [[2,1],[3,3],[6,0],[6,6],[0,0]].map(([h,k]) => {
                const s = p.star(h,k); return [s.arms.length, s.same.filter(Boolean).length];
              }),
              cells: Object.keys(p.cells).map(name => [false,true].map(pair => p.repeating(name,pair))),
              strain: [-1e-5,0,1e-5].map(s => p.strained(s,-30)),
              heat: [0.25,-0.25,0.5].map(q => p.heat(q,0,300,2)),
              warm: [[0,-15],[300,-15],[600,-15],[600,0]].map(([t,g]) => {
                const s = p.quasiharmonic(t,g); return [s.strain, s.stiffness];
              }),
            }));"""
        path = str(DOCS / "_static/labs.js")
        data = json.loads(subprocess.check_output(["node", "-e", script, path], text=True, timeout=30))
        self.assertEqual(data["edge"], 1)
        np.testing.assert_allclose(np.sum(data["sums"], axis=1), [[0, 0]] * 3 + [[6, 0]] + [[0, 0]] * 2, atol=1e-12)
        self.assertEqual(data["stars"], [[8, 1], [4, 2], [2, 4], [1, 8], [1, 8]])
        expected = [(False, False), (True, False), (True, True)]
        for cases, count, fits in zip(data["cells"], [1, 2, 4], expected, strict=True):
            self.assertEqual(tuple(all(c["allowed"]) for c in cases), fits)
            self.assertTrue(all(c["count"] == count for c in cases))
        minus, ref, plus = data["strain"]
        self.assertAlmostEqual(ref["gamma"], 6)
        self.assertAlmostEqual((minus["frequency"] - plus["frequency"]) / (2e-5 * ref["frequency"]), 6)
        # Lengths and stiffnesses printed in chapter 5.
        np.testing.assert_allclose([4 * (1 + s) for s, _ in data["warm"]], [4.0106, 4.0190, 4.0351, 4], atol=1e-4)
        np.testing.assert_allclose([c for _, c in data["warm"]], [39.0, 37.9, 35.8, 40], atol=0.06)
        forward, backward, edge = data["heat"]
        # Differentiate the analytic acoustic eigenvalue at q = 1/4.
        a, b = 5 / 23, 5 / 35.5
        gap = np.hypot(a, b)
        velocity = 0.4 * 15.633302 * np.pi * a * b / (gap * np.sqrt(a + b - gap))
        self.assertAlmostEqual(forward["speed"], velocity)
        self.assertAlmostEqual(backward["speed"], -velocity)
        self.assertAlmostEqual(forward["weight"], backward["weight"])
        self.assertAlmostEqual(edge["weight"], 0)
        x = 4.135667696e-3 * forward["frequency"] / (8.617333262e-5 * 300)
        self.assertAlmostEqual(forward["capacity"], x**2 * np.exp(x) / np.expm1(x)**2)
        self.assertAlmostEqual(forward["weight"], 2 * velocity**2 * forward["capacity"], places=6)

    @unittest.skipUnless(shutil.which("node"), "needs Node.js")
    def test_interactive_figures_use_correct_physics(self):
        code = """
            const p = require(process.argv[1]), f = (q, o) => p.chain(q, o).map((m) => m.frequency);
            const long = [5, -0.9, 0.55, 0.25];
            console.log(JSON.stringify({
              chain: [0, 0.13, 0.25, 0.5].map((q) => f(q)),
              folded: p.fold(long, 7).slice(0, 4), mesh: [f(1 / 3, {springs: long}), f(1 / 3, {springs: p.fold(long, 3)})],
              amplitudes: p.amplitudes([1, 0.3, -0.2, -0.6]), longitudinal: p.longitudinal(1.1, 2.5),
              gamma: p.decays(0).map((d) => [d.q, d.strength]), away: p.decays(0.2).map((d) => d.strength),
              heavy: p.decays(0, {heavy: 23 * 3.05}).length, stiffness: [p.stiffness(1e-4), p.morseStiffness],
              turn: p.expand(p.operate({turn: 120}, p.PATTERNS["partner 1"])),
            }));"""
        path = str(DOCS / "_static/labs.js")
        output = subprocess.run(["node", "-e", code, path], capture_output=True, text=True, check=True, timeout=60).stdout
        found = json.loads(output)
        masses = np.array([23, 35.5])
        for q, frequencies in zip((0, 0.13, 0.25, 0.5), found["chain"], strict=True):
            off = -5 * (1 + np.exp(-2j * np.pi * q))
            matrix = np.array([[10, off], [np.conj(off), 10]]) / np.sqrt(np.outer(masses, masses))
            expected = 15.633302 * np.sqrt(abs(np.linalg.eigvalsh(matrix)))
            np.testing.assert_allclose(frequencies, expected, atol=1e-5)
        # A large supercell returns the springs, a small one is still exact on its mesh.
        np.testing.assert_allclose(found["folded"], [5, -0.9, 0.55, 0.25])
        np.testing.assert_allclose(*found["mesh"])
        np.testing.assert_allclose(found["amplitudes"], [1.1 / 8**0.5, 0.6, 0.45])
        self.assertAlmostEqual(found["longitudinal"], 6.777, places=3)
        # At the zone centre energy allows the decay and symmetry forbids it.
        np.testing.assert_allclose(found["gamma"], [[-0.34687, 0], [0.34687, 0]], atol=1e-6)
        self.assertGreater(min(found["away"]), 0.01)
        self.assertEqual(found["heavy"], 0)
        self.assertAlmostEqual(*found["stiffness"], places=5)
        np.testing.assert_allclose(list(found["turn"].values()), [0, 0, -0.5, 0.75**0.5, 0, 0], atol=1e-12)

    @unittest.skipUnless(shutil.which("node"), "needs Node.js")
    def test_anchor_translation_and_lifetime(self):
        code = """
            const p = require(process.argv[1]);
            console.log(JSON.stringify({
              gamma: p.anchorWeights([0.3, -0.3, 0]),
              equal: p.anchorWeights([0, 0, 0]),
              still: p.acoustic(0.2, 0),
              apart: p.acoustic(0, 0.1),
              life: p.widths(0.05),
            }));"""
        data = json.loads(subprocess.check_output(
            ["node", "-e", code, str(DOCS / "_static/labs.js")], text=True, timeout=30
        ))
        np.testing.assert_allclose(data["gamma"], [0.5, 0.5, 0], atol=1e-12)
        np.testing.assert_allclose(data["equal"], [1 / 3, 1 / 3, 1 / 3], atol=1e-12)
        self.assertEqual(data["still"], {"left": 0, "right": 0, "net": 0, "common": 0.2, "relative": 0})
        self.assertEqual(data["apart"]["left"], -data["apart"]["right"])
        self.assertEqual(data["apart"]["net"], 0)
        life = data["life"]
        self.assertAlmostEqual(life["fwhm"], 0.1)
        self.assertAlmostEqual(life["angular"], 2 * np.pi * 0.05)
        self.assertAlmostEqual(life["rate"], 4 * np.pi * 0.05)
        self.assertAlmostEqual(life["lifetime"], 1 / life["rate"])

    @unittest.skipUnless(shutil.which("node"), "needs Node.js")
    def test_new_interactive_labs_physics(self):
        from irrephon import Crystal, symmetry_report

        code = """
            const p = require(process.argv[1]);
            console.log(JSON.stringify({
              schur: ["Gamma", "L", "X"].map((k) => {
                const r = p.schur(k);
                return { idCount: r.idCount, sym: r.sym, cart: r.cart, shares: r.modes.map((m) => m.naShare) };
              }),
              schurXZero: p.schur("X", { a11: 5.5, a22: 4.5, a12: 0 }).modes.slice(0, 2).map((m) => m.naShare),
              glideExact: p.nonsymmorphic(0.5, { deltaK: 0 }),
              glideBroken: p.nonsymmorphic(0.5, { deltaK: 1.5 }),
              glideGamma: p.nonsymmorphic(0.0, { deltaK: 1.5 }),
              glided: [0, 0.3, 0.5].map((q) => p.nonsymmorphic(q).branches.map((b) => ({
                q, factor: b.glide, values: [0, 1, 2].map((n) => [4, 5].map((i) => p.glided(b, q, i, n))) }))),
              hierOver: p.hierarchy("zro2", 2.5, true),
              hierAlone: p.hierarchy("zro2", 2.5, false),
              wsSqEdge: p.wignerseitz("square", 2, 0),
              wsSqCorner: p.wignerseitz("square", 2, 2),
              wsHexCorner: p.wignerseitz("hexagonal", 1, 1),
              relaxZero: p.relaxation(2.0, 4.0, 0.0),
              relaxEq: p.relaxation(2.0, 4.0, p.relaxation(2.0, 4.0, 0.0).zEq),
              seLow: p.selfenergy(300, 0, false),
              seHigh: p.selfenergy(300, 100, false),
              seTad: p.selfenergy(300, 0, true),
              lbteZero: p.lbte(0, 1.0, 0.5),
              lbteHydro: p.lbte(10.0, 0.5, 0.5),
              lbteEqualV: p.lbte(10.0, 0.5, 1.0),
            }));"""
        path = str(DOCS / "_static/labs.js")
        data = json.loads(subprocess.check_output(["node", "-e", code, path], text=True, timeout=30))

        # 1. Schur counts match irrephon.symmetry_report on rocksalt, and L locks Na/Cl shares to {0, 1}.
        nacl = Crystal(2.83 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
                       ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]], [22.99, 35.45])
        for entry, q in zip(data["schur"], ([0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0]), strict=True):
            self.assertEqual(entry["idCount"], symmetry_report(nacl, q)["n_irreducible_derivatives"])
            np.testing.assert_allclose(np.linalg.eigvalsh(entry["cart"]), np.linalg.eigvalsh(entry["sym"]), atol=1e-11)
        self.assertEqual(data["schur"][1]["shares"], [1, 0, 1, 0])
        self.assertEqual(sorted(round(x) for x in data["schurXZero"]), [0, 1])

        # 2. Nonsymmorphic glide forces sticking at q = 1/2 and g^2 = -1; breaking glide opens a gap but keeps ASR at q = 0.
        g_ex = data["glideExact"]
        np.testing.assert_allclose(g_ex["g2"], [-1, 0], atol=1e-12)
        self.assertAlmostEqual(g_ex["branches"][0]["freq"], g_ex["branches"][1]["freq"], places=10)
        self.assertGreater(data["glideBroken"]["branches"][1]["freq"] - data["glideBroken"]["branches"][0]["freq"], 3.0)
        self.assertAlmostEqual(data["glideGamma"]["branches"][0]["freq"], 0.0, places=10)

        # Moving the atoms by hand gives the glide eigenvalue once and exp(-2 pi i q) twice.
        for entry in (branch for pair in data["glided"] for branch in pair):
            before, once, twice = np.array(entry["values"]) @ [1, 1j]
            np.testing.assert_allclose(once, before * complex(*entry["factor"]), atol=1e-12)
            np.testing.assert_allclose(twice, before * np.exp(-2j * np.pi * entry["q"]), atol=1e-12)

        # 3. Fu Table II ZrO2 hierarchy: 12 overbundled runs vs 16 alone, speedup matches exact N^p formula.
        self.assertEqual(data["hierOver"]["hsRuns"], 12)
        self.assertEqual(data["hierAlone"]["hsRuns"], 16)
        expected_speedup = (2 * 96**2.5) / (4 * 6**2.5 + 8 * 12**2.5)
        self.assertAlmostEqual(data["hierOver"]["speedup"], expected_speedup, places=10)

        # 4. Wigner-Seitz ties: 2 on square edge, 4 on square corner, 3 on hexagonal 3x3 corner; shared edge/corner phase is real.
        self.assertEqual(len(data["wsSqEdge"]["shortest"]), 2)
        self.assertEqual(len(data["wsSqCorner"]["shortest"]), 4)
        self.assertEqual(len(data["wsHexCorner"]["shortest"]), 3)
        self.assertAlmostEqual(data["wsSqEdge"]["shared"][1], 0.0, places=12)
        self.assertAlmostEqual(data["wsSqCorner"]["shared"][1], 0.0, places=12)

        # 5. Internal relaxation: force vanishes at zEq, energy drops, and gamma_relaxed / gamma_clamped = 4r/(1+r)^2.
        self.assertGreater(abs(data["relaxZero"]["force"]), 0.1)
        self.assertAlmostEqual(data["relaxEq"]["force"], 0.0, places=10)
        self.assertLess(data["relaxEq"]["V"], data["relaxZero"]["V"])
        self.assertAlmostEqual(data["relaxEq"]["gammaRelaxed"], 6.0 * 16 / 25, places=10)

        # 6. Self-energy: negative bubble, negative tadpole when active, positive quartic loop flips total sign.
        self.assertLess(data["seLow"]["bubble"], 0)
        self.assertEqual(data["seLow"]["tadpole"], 0)
        self.assertLess(data["seTad"]["tadpole"], 0)
        self.assertGreater(data["seHigh"]["total"], 0)

        # 7. LBTE: matches RTA when gamma_N = 0, exceeds RTA when gamma_N > 0, and equals 2/gamma_U when v_1 = v_2.
        self.assertAlmostEqual(data["lbteZero"]["kappa"], data["lbteZero"]["rta"], places=12)
        self.assertGreater(data["lbteHydro"]["ratio"], 5.0)
        self.assertAlmostEqual(data["lbteEqualV"]["kappa"], 2.0 / 0.5, places=12)

    @unittest.skipUnless(shutil.which("node"), "needs Node.js")
    def test_eckold_projection_and_crossing_labs(self):
        code = """
            const p = require(process.argv[1]);
            console.log(JSON.stringify({
              z1_A1: p.projectP4mm("A1", 0, 2),
              z1_A2: p.projectP4mm("A2", 0, 2),
              z1_E1: p.projectP4mm("E1", 0, 2),
              x1_E1: p.projectP4mm("E1", 0, 0),
              x1_A1: p.projectP4mm("A1", 0, 0),
              x3_A1: p.projectP4mm("A1", 2, 0),
              x3_A2: p.projectP4mm("A2", 2, 0),
              cross_zero_lo: p.crossing(0.10, 0),
              cross_zero_hi: p.crossing(0.40, 0),
              anti_lo: p.crossing(0.05, 8.0),
              anti_star: p.crossing(0.25, 8.0),
              anti_hi: p.crossing(0.45, 8.0),
            }));"""
        path = str(DOCS / "_static/labs.js")
        data = json.loads(subprocess.check_output(["node", "-e", code, path], text=True, timeout=30))
        # Axial atom 1: z1 belongs purely to A1, x1 purely to E1; both vanish in forbidden irreps.
        self.assertFalse(data["z1_A1"]["vanishes"])
        self.assertAlmostEqual(data["z1_A1"]["vectors"][0][2], 1.0, places=12)
        self.assertTrue(data["z1_A2"]["vanishes"])
        self.assertTrue(data["z1_E1"]["vanishes"])
        self.assertFalse(data["x1_E1"]["vanishes"])
        self.assertAlmostEqual(data["x1_E1"]["vectors"][0][0], 1.0, places=12)
        self.assertTrue(data["x1_A1"]["vanishes"])
        # Exact Eckold Sec. 2.1.3.4.1 symmetry coordinate for P^(A1) x_3:
        # 1/8 [x3 - x4 - y5 - y6 + x7 - x8 + y9 + y10]
        v_a1 = np.array(data["x3_A1"]["vectors"])
        expected_a1 = np.zeros((10, 3))
        for k, ax, sgn in ((2, 0, 1), (3, 0, -1), (4, 1, -1), (5, 1, -1),
                           (6, 0, 1), (7, 0, -1), (8, 1, 1), (9, 1, 1)):
            expected_a1[k, ax] = sgn / 8.0
        np.testing.assert_allclose(v_a1, expected_a1, atol=1e-12)
        # P^(A2) x_3 leaves atoms 1 and 2 at rest.
        v_a2 = np.array(data["x3_A2"]["vectors"])
        np.testing.assert_allclose(v_a2[:2], 0.0, atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(v_a2), np.sqrt(8) / 8.0, places=12)
        # Crossing (C=0): pure branches swap ordering at q* without mixing.
        self.assertAlmostEqual(data["cross_zero_lo"]["hiLongShare"], 0.0, places=12)
        self.assertAlmostEqual(data["cross_zero_hi"]["hiLongShare"], 1.0, places=12)
        # Anticrossing (C=8): 50/50 hybrid at q*, positive gap, eigenvector exchange across q*.
        self.assertAlmostEqual(data["anti_star"]["hiLongShare"], 0.5, places=12)
        self.assertGreater(data["anti_star"]["gapAtStar"], 0.8)
        self.assertLess(data["anti_lo"]["hiLongShare"], 0.2)
        self.assertGreater(data["anti_hi"]["hiLongShare"], 0.8)

    @unittest.skipUnless(shutil.which("node"), "needs Node.js")
    def test_block_figure_matches_the_linear_algebra_page(self):
        code = """
            const p = require(process.argv[1]);
            const all = [1, 2, 3, 4, 5].map((s) => [{ mirror: 210 }, { turn: 120 }].map((g) => p.triangleBlocks(s, g, 1)));
            console.log(JSON.stringify({ all, free: p.triangleBlocks(4, { turn: 120 }, 0).phi }));"""
        path = str(DOCS / "_static/labs.js")
        data = json.loads(subprocess.check_output(["node", "-e", code, path], text=True, timeout=30))
        with contextlib.redirect_stdout(io.StringIO()):
            space = {}
            for source, _ in blocks((DOCS / "theory/linear-algebra.md").read_text())[:3]:
                exec(source, space)  # noqa: S102 - the example of the page
        for table, expected in ((data["all"][0][0]["phi"], space["phi"]), (data["all"][3][0]["phi"], space["blocks"])):
            np.testing.assert_allclose(table, expected, atol=1e-12)
        values = np.linalg.eigvalsh(space["phi"])
        inside = np.zeros((6, 6), dtype=bool)
        for start, stop in ((0, 1), (1, 2), (2, 4), (4, 6)):
            inside[start:stop, start:stop] = True
        for step, results in enumerate(data["all"], start=1):
            for result in results:
                gamma, phi = np.array(result["gamma"]), np.array(result["phi"])
                np.testing.assert_allclose(gamma @ gamma.T, np.eye(6), atol=1e-12)
                np.testing.assert_allclose(gamma @ phi, phi @ gamma, atol=1e-12)
                np.testing.assert_allclose(np.linalg.eigvalsh(phi), values, atol=1e-12)
                if step in (2, 3):
                    np.testing.assert_allclose(gamma[~inside], 0, atol=1e-12)
                if step == 3:
                    np.testing.assert_allclose(gamma[2:4, 2:4], gamma[4:, 4:], atol=1e-12)
                if step == 5:
                    np.testing.assert_allclose(phi, np.diag(np.diag(phi)), atol=1e-12)
        np.testing.assert_allclose(data["free"][2][3], 0, atol=1e-12)

    @unittest.skipUnless(shutil.which("node"), "needs Node.js")
    def test_figures_agree_with_the_package(self):
        script = """
            const p = require(process.argv[1]), h = p.hierarchy("nacl", 2.5, false).data;
            console.log(JSON.stringify({
              modes: p.schur("L").modes.map((m) => [m.label.slice(0, 6), m.naShare]),
              pull: p.acoustic(0, 0.1), paper: p.hierarchy("zro2", 2, true).speedup,
              runs: h.points.map((x) => [x.det, x.runs]), ids: h.points.map((x) => x.ids), lone: h.lidCells.map((x) => [x.det, x.runs]),
              ties: [[2, 0], [2, 2], [2, 1]].map(([a, b]) => p.wignerseitz("square", a, b).shared[1]),
            }));"""
        path = str(DOCS / "_static/labs.js")
        data = json.loads(subprocess.check_output(["node", "-e", script, path], text=True, timeout=30))
        # Inversion through Na reverses Na (ungerade) and keeps Cl (gerade) at L.
        for label, share in data["modes"]:
            self.assertEqual("u" in label, share == 1)
        # A stretched spring pulls the left atom to the right.
        self.assertGreater(data["pull"]["left"], 0)
        self.assertAlmostEqual(data["paper"], 2048 / 144)
        np.testing.assert_allclose(data["ties"][:2], 0, atol=1e-12)
        self.assertGreater(abs(data["ties"][2]), 0.1)
        lattice = 2.83 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
        nacl = Crystal(lattice=lattice, species=["Na", "Cl"], frac=[[0, 0, 0], [0.5, 0.5, 0.5]], masses=[22.99, 35.45])
        cubic = OrderMesh(nacl, 2 * np.eye(3, dtype=int), 3)

        def count(plan):
            # Equal directions need two displaced structures, different ones four.
            return [[m.cell.shape[0], sum(2 if np.allclose(*d) else 4 for d in m.directions)] for m in plan.measurements]

        hierarchical = design_order(cubic, "HS-BID")
        self.assertEqual(count(hierarchical), data["runs"])
        self.assertEqual([m.target_rank for m in hierarchical.measurements], data["ids"])
        self.assertEqual(count(design_order(cubic, "LID")), data["lone"])


for page in ["../README.md", "index.md", "installation.md", "tutorial.md", "conventions.md", "QUASIHARMONIC.md", "THERMAL_PHONONS.md", "reading-fu.md", "theory/linear-algebra.md", "theory/nonsymmorphic.md", "theory/diagrams.md", *sorted(f"theory/{p.name}" for p in (DOCS / "theory").glob("[0-9]*.md"))]:
    name = re.sub(r"\W+", "_", page.removesuffix(".md")).strip("_")
    setattr(ManualTests, f"test_{name}", lambda self, page=page: self.check(page))


if __name__ == "__main__":
    unittest.main()
