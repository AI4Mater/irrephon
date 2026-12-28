"""Standard names of irreps: the table, the setting and the choice of the arm."""

import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from irrephon import (
    Crystal,
    OrderMesh,
    band_path,
    band_structure,
    latex_symbol,
    little_group_partners,
    phonon_spectrum,
    standard_cells,
    standard_setting,
    symmetry_report,
)
from irrephon.harmonic.dynamical import central_force_model
from irrephon.symmetry import labels
from irrephon.symmetry.operations import little_group, space_group_operations
from irrephon.symmetry.reduce import reduce_representation
from irrephon.symmetry.structure import diamond

FCC = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])


def rocksalt(first="Na"):
    masses = {"Na": 22.99, "Cl": 35.45}
    names = [first, "Cl" if first == "Na" else "Na"]
    return Crystal(2.83 * FCC, names, [[0, 0, 0], [0.5, 0.5, 0.5]], [masses[n] for n in names])


def graphene():
    return Crystal(np.array([[2.46, -1.23, 0], [0, 2.46 * np.sqrt(3) / 2, 0], [0, 0, 20]]),
                   ["C", "C"], [[1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]], [12.011, 12.011])


def general_crystal(number):
    """Crystal of one space group with atoms on two general positions, in the setting of the table."""
    _, symbol, rotations, translations, families = labels._group(number)
    primitive = labels._PRIMITIVE[labels._centring(number, symbol)]
    slanted = np.array([[4.1, 0.3, 0.5], [0, 4.9, 0.7], [0, 0, 5.8]]).T
    monoclinic = np.array([[5.1, 0, 0], [0, 6.3, 0], [-1.1, 0, 7.2]]).T
    hexagonal = np.array([[5.1, 0, 0], [-2.55, 5.1 * np.sqrt(0.75), 0], [0, 0, 7.3]]).T
    lattices = [(2, slanted), (15, monoclinic), (74, np.diag([5.1, 5.9, 6.8])), (142, np.diag([5.1, 5.1, 6.8])),
                (194, hexagonal), (230, 5.6 * np.eye(3))]
    lattice = next(a for last, a in lattices if number <= last)
    sites = [[0.141, 0.303, 0.427], [0.202, 0.351, 0.469]]
    frac = [np.linalg.solve(primitive, w @ x + t) for x in sites for w, t in zip(rotations, translations)]
    n = len(rotations)
    return Crystal(lattice @ primitive, ["A"] * n + ["B"] * n, frac, [10.0] * n + [20.0] * n), primitive, families


def small_characters(group, q):
    """Characters of all small irreps, from the projective regular representation."""
    rotations = [op.rotation.tobytes() for op in group]
    matrices = np.zeros((len(group),) * 3, complex)
    for a, first in enumerate(group):
        for b, second in enumerate(group):
            product, cell = first @ second
            c = rotations.index(product.rotation.tobytes())
            cell = cell + np.rint(product.translation - group[c].translation)
            matrices[a, c, b] = np.exp(-2j * np.pi * q @ cell)
    return np.array([block.character for block in reduce_representation(list(matrices))])


def carried(rotation, shift, group, target, q, characters):
    """The same irreps after the affine map (rotation, shift), as characters of the group `target` at q."""
    index = {op.rotation.tobytes(): i for i, op in enumerate(target)}
    result = np.empty_like(characters)
    for column, op in enumerate(group):
        w = np.rint(rotation @ op.rotation @ np.linalg.inv(rotation)).astype(target[0].rotation.dtype)
        i = index[w.tobytes()]
        cell = rotation @ op.translation + shift - w @ shift - target[i].translation
        result[:, i] = characters[:, column] * np.exp(2j * np.pi * q @ np.rint(cell))
    return result


class TableTests(unittest.TestCase):
    def test_characters_are_complete_and_orthogonal(self):
        irreps = 0
        for number in range(1, 231):
            _, _, rotations, _, families = labels._group(number)
            identity = [i for i, w in enumerate(rotations) if np.array_equal(w, np.eye(3))][0]
            for family in families:
                order = len(family.little)
                overlap = family.characters @ family.characters.conj().T / order
                np.testing.assert_allclose(overlap, np.eye(len(overlap)), atol=1e-9)
                size = family.characters[:, family.little.index(identity)]
                self.assertAlmostEqual(np.sum(abs(size) ** 2), order)
                irreps += len(overlap)
        self.assertEqual(irreps, 11202)

    def test_names_do_not_depend_on_arm_or_cell(self):
        # Every wavevector of a sample of groups. Screws, glides, centrings and all crystal systems occur.
        rng = np.random.default_rng(0)
        skew = np.array([[1, 1, 0], [0, 1, 0], [0, 1, 1]])
        back = np.rint(np.linalg.inv(skew))
        for number in (2, 4, 9, 14, 19, 24, 41, 70, 76, 88, 109, 122, 136, 145, 148, 155, 169, 180, 194, 198, 206, 220):
            crystal, primitive, families = general_crystal(number)
            other = Crystal(crystal.lattice @ skew, crystal.species, crystal.frac @ back.T, crystal.masses)
            operations, others = space_group_operations(crystal), space_group_operations(other)
            here, there = standard_setting(crystal), standard_setting(other)
            self.assertEqual(here.number, number)
            same = np.allclose(there.transformation @ back, here.transformation, atol=1e-4)
            same = same and np.allclose(there.origin, here.origin, atol=1e-4)
            for family in families:
                with self.subTest(group=number, family=family.letter):
                    k = family.constant + np.array([0.137, 0.211, 0.071])[: len(family.free)] @ family.free
                    q = primitive.T @ k
                    group = little_group(operations, q, tol=1e-7)
                    characters = small_characters(group, q)
                    names = labels.irrep_names(crystal, q, group, characters)
                    self.assertEqual(len(set(names)), len(family.names))
                    if np.allclose(here.transformation, primitive) and np.allclose(here.origin, 0, atol=1e-6):
                        self.assertEqual(set(names), set(family.names))
                    op = operations[rng.integers(len(operations))]
                    arm = np.linalg.inv(op.rotation).T @ q + rng.integers(-2, 3, 3)
                    target = little_group(operations, arm, tol=1e-7)
                    moved = carried(op.rotation, op.translation, group, target, arm, characters)
                    self.assertEqual(labels.irrep_names(crystal, arm, target, moved), names)
                    if same:
                        target = little_group(others, skew.T @ q, tol=1e-7)
                        moved = carried(back, np.zeros(3), group, target, skew.T @ q, characters)
                        self.assertEqual(labels.irrep_names(other, skew.T @ q, target, moved), names)

    def test_bradley_cracknell_names_are_complete(self):
        for number in range(1, 231):
            table = labels._bradley_cracknell()[number]
            families = labels._group(number)[4]
            self.assertEqual(set(table), {family.letter for family in families})
            for family in families:
                for point, serial, _, _ in table[family.letter]:
                    signed = serial[0][-1] in "+-"
                    count = len(serial) // 2 if signed else len(serial)
                    expected = {f"{i + 1}{s}" for i in range(count) for s in ("+-" if signed else [""])}
                    self.assertEqual((len(serial), set(serial)), (len(family.names), expected), (number, point))

    def test_bradley_cracknell_lines_lie_in_the_zone(self):
        # The name of a line is that of its part inside the Brillouin zone, for lattices of different shape.
        rng = np.random.default_rng(2)
        for number in range(16, 231):
            _, symbol, _, _, families = labels._group(number)
            centring = labels._centring(number, symbol)
            primitive, shifts = labels._PRIMITIVE[centring], labels._reciprocal_translations(centring)
            for a, b, c in ((4, 5, 6), (6, 5, 4), (5, 6, 4)):
                cell = np.diag([a, b if number < 75 else a, a if number > 194 else c]).astype(float)
                if 142 < number < 195:
                    cell[:2, 1] = -a / 2, a * np.sqrt(0.75)
                crystal = Crystal(cell @ primitive, ["A"], [[0, 0, 0]], [1.0])
                setting = labels.Setting(number, symbol, 0, primitive, np.zeros(3), primitive)
                for family in families:
                    rows = labels._bradley_cracknell()[number][family.letter]
                    if len(family.free) != 1 or len({row[0] for row in rows}) < 2:
                        continue
                    k = family.constant + rng.uniform(-1.5, 1.5) * family.free[0]
                    found, parameters, _ = labels._locate(k, number, len(family.little))
                    self.assertIs(found, family)
                    name, serial = labels._bradley_cracknell_row(crystal, setting, family, parameters)
                    k = family.constant + abs(parameters) @ family.free
                    size = {tuple(row[2]): np.linalg.norm((k - row[2]) @ np.linalg.inv(cell))
                            for row in rows if row[:2] == (name, serial)}
                    shortest = np.linalg.norm((k - shifts) @ np.linalg.inv(cell), axis=1).min()
                    self.assertAlmostEqual(min(size.values()), shortest, msg=f"{number} {name}")

    def test_kovalev_numbers_mean_the_same_in_every_group(self):
        # Threefold rotation about the c axis, for functions with the phase exp(-2πi k·t). Without screws and
        # glides the second irrep has the same character at every point with the symmetry 3.
        found = set()
        missing = set()
        for number in range(1, 231):
            _, _, rotations, translations, families = labels._group(number)
            table = labels._kovalev()[number]
            for family in families:
                if family.letter not in table:
                    missing.add((number, family.letter))
                    continue
                serial = table[family.letter][1]
                self.assertEqual(set(serial), {str(i + 1) for i in range(len(serial))})
                self.assertEqual(len(serial), len(family.names))
                if len(serial) == 3 == len(family.little) and 143 <= number < 195 and not np.any(translations):
                    turn = next(n for n, i in enumerate(family.little) if rotations[i][1, 0] == 1)
                    value = np.conj(family.characters[serial.index("2"), turn])
                    found.add(round(np.degrees(np.angle(value))))
        self.assertEqual(found, {120})
        self.assertEqual(missing, {(number, "ZA") for number in (195, 198, 200, 201, 205)})

    def test_mulliken_names_follow_their_rules(self):
        # Twofold: A and B are even and odd under the main axis. E1 has the character 1 for the sixfold rotation.
        for number in range(1, 231):
            _, _, rotations, _, families = labels._group(number)
            gamma = families[0]
            for name, row in zip(gamma.mulliken, gamma.characters):
                size = round(row[[np.array_equal(w, np.eye(3)) for w in rotations].index(True)].real)
                letter = name.strip("¹²")[0]
                self.assertEqual(size, 1 if name[0] in "¹²" else {"A": 1, "B": 1, "E": 2, "T": 3}[letter])
                for w, value in zip(rotations, row):
                    proper = round(np.linalg.det(w)) == 1
                    if np.array_equal(w, -np.eye(3)):
                        self.assertEqual(np.sign(value.real), 1 if "g" in name else -1)
                    if proper and np.trace(w) == 2 and name.strip("¹²")[:2] in ("E1", "E2"):
                        self.assertEqual(value.real > 0, "E1" in name, (number, name))
                    if proper and np.trace(w) == 2 and letter in "AB":
                        self.assertAlmostEqual(value, 1 if letter == "A" else -1)


class CrystalTests(unittest.TestCase):
    def names(self, crystal, q, **options):
        return sorted(symmetry_report(crystal, q, **options)["irreps"])

    def test_diamond_by_hand(self):
        # The half turn {2|0} about [1 0 -1] exchanges the two atoms. Its character in X4 is -2, so the atoms
        # move as (a, 0, b) and (b, 0, a). This does not stretch their bond along [1 1 1]: X4 is the acoustic pair.
        c = diamond(3.57)
        springs = central_force_model(c, 2.53, 5.0)
        self.assertEqual(self.names(c, [0, 0, 0]), [("GM4-", 3, 1), ("GM5+", 3, 1)])
        self.assertEqual(self.names(c, [0, 0, 0], labels="Mulliken"), [("T1u", 3, 1), ("T2g", 3, 1)])
        result = phonon_spectrum(c, springs, [[0.5, 0.5, 0]])[0]
        self.assertEqual(result.irreps, ["X4", "X4", "X3", "X3", "X1", "X1"])
        self.assertEqual({n for n, *_ in self.names(c, [0.5, 0.5, 0.5])}, {"L1+", "L2-", "L3+", "L3-"})

    def test_bradley_cracknell_names_of_diamond(self):
        # X2 and X3 change places against CDML. The line from X to U lies on the surface of the zone. There the
        # book has its own letter S, while CDML continues the line SM from Γ through K.
        c = diamond(3.57)
        springs = central_force_model(c, 2.53, 5.0)
        result = phonon_spectrum(c, springs, [[0.5, 0.5, 0], [0.55, 0.55, 0.1], [0.3, 0.3, 0.6]], labels="BC")
        self.assertEqual(result[0].irreps, ["X4", "X4", "X2", "X2", "X1", "X1"])
        self.assertEqual({name[0] for name in result[1].irreps}, {"S"})
        self.assertEqual({name[:-1] for name in result[2].irreps}, {"SM"})
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            segments = band_structure(c, springs, points=2, labels="BC")
        self.assertEqual([s.names for s in segments], band_path(c).segments)
        self.assertEqual({name[:-1] for name in segments[1].irreps}, {"S"})
        self.assertEqual(set(segments[1].start), {"X1", "X2", "X4"})

    def test_kovalev_names(self):
        c = diamond(3.57)
        springs = central_force_model(c, 2.53, 5.0)
        self.assertEqual(self.names(c, [0, 0, 0], labels="Kovalev"), [("k11t10", 3, 1), ("k11t7", 3, 1)])
        segments = band_structure(c, springs, points=2, labels="Kovalev")
        self.assertEqual(segments[0].names, ("k11", "k10"))
        self.assertEqual({name.split("t")[0] for name in segments[0].irreps}, {"k6"})
        # The tables lack one line of the zone boundary in five groups.
        crystal, primitive, _ = general_crystal(198)
        self.assertEqual({n[0] for n, *_ in self.names(crystal, primitive.T @ [0.5, 0.137, 0], labels="Kovalev")}, {"#"})

    def test_bradley_cracknell_letters_of_the_path(self):
        # The point Z of the book is M in the CDML table of a body-centred tetragonal crystal.
        c = Crystal(np.array([[-1.9, 1.9, 1.9], [1.9, -1.9, 1.9], [4.8, 4.8, -4.8]]), ["Ti"], [[0, 0, 0]], [47.9])
        springs = central_force_model(c, 3.8, 1.0) + central_force_model(c, 5.5, 1.0)
        corners = {kind: {n for s in band_structure(c, springs, points=2, labels=kind) for n in s.names}
                   for kind in ("CDML", "BC")}
        self.assertIn("M", corners["CDML"])
        self.assertIn("Z", corners["BC"])
        self.assertNotIn("M", corners["BC"])

    def test_origin_exchanges_parity(self):
        q, chlorine = [0.5, 0.5, 0.5], {}
        for first in ("Na", "Cl"):
            c = rocksalt(first)
            np.testing.assert_allclose(standard_setting(c).origin, 0, atol=1e-9)
            blocks = phonon_spectrum(c, [], [q])[0].blocks
            site = c.species.index("Cl")
            chlorine[first] = {b.label for b in blocks if np.linalg.norm(b.basis[3 * site : 3 * site + 3]) > 0.5}
        self.assertEqual(chlorine, {"Na": {"L1+", "L3+"}, "Cl": {"L2-", "L3-"}})

    def test_second_origin_of_the_international_tables(self):
        c = diamond(3.57)
        self.assertEqual(standard_setting(c).hall, 526)
        moved = Crystal(c.lattice, c.species, c.frac + [0.31, 0.12, 0.47], c.masses)
        for q in ([0.5, 0.5, 0], [0.5, 0.75, 0.25], [0.2, 0.2, 0]):
            self.assertEqual(self.names(moved, q), self.names(c, q))

    def test_graphene_out_of_plane_mode(self):
        self.assertIn(("B2g", 1, 1), self.names(graphene(), [0, 0, 0], labels="Mulliken"))

    def test_masses_lower_the_symmetry(self):
        c = diamond(3.57)
        isotopes = Crystal(c.lattice, c.species, c.frac, [12.0, 13.0])
        self.assertEqual(standard_setting(isotopes).number, 216)
        self.assertEqual(self.names(isotopes, [0, 0, 0]), [("GM4", 3, 2)])

    def test_serial_numbers_where_no_name_applies(self):
        doubled = Crystal(np.diag([4.0, 4.0, 10.0]), ["Po"] * 2, [[0, 0, 0], [0, 0, 0.5]], [209.0] * 2)
        self.assertTrue(all(name.startswith("#") for name, *_ in self.names(doubled, [0, 0, 0])))
        with self.assertRaisesRegex(ValueError, "labels must be"):
            symmetry_report(rocksalt(), [0, 0, 0], labels="Koster")

    def test_opposite_wavevector_has_its_own_names(self):
        # A threefold screw without an operation from q to -q.
        a, c, x, y = 4.45, 5.93, 0.27, 0.05
        lattice = np.array([[a, -a / 2, 0], [0, a * np.sqrt(0.75), 0], [0, 0, c]])
        sites = [[x, y, 0], [-y, x - y, 1 / 3], [y - x, -x, 2 / 3], [0.6, 0.3, 0.1], [-0.3, 0.3, 0.1 + 1 / 3], [-0.3, -0.6, 0.1 + 2 / 3]]
        crystal = Crystal(lattice, ["Te"] * 3 + ["Se"] * 3, sites, [127.6] * 3 + [79.0] * 3)
        self.assertEqual(standard_setting(crystal).number, 144)
        model = OrderMesh(crystal, np.diag([1, 1, 3]), 2)
        partners = little_group_partners(model)
        for i, q in enumerate(model.points):
            for block in phonon_spectrum(crystal, [], [q])[0].derivatives:
                rows = [v for k, v in partners[i].items() if k.lstrip("0123456789") == block.label]
                np.testing.assert_allclose(np.linalg.norm(np.vstack(rows) @ block.basis), np.sqrt(len(rows)), atol=1e-8)

    def test_names_change_inside_a_segment(self):
        a, c, x, y = 4.45, 5.93, 0.27, 0.05
        lattice = np.array([[a, -a / 2, 0], [0, a * np.sqrt(0.75), 0], [0, 0, c]])
        crystal = Crystal(lattice, ["Te"] * 3, [[x, y, 0], [-y, x - y, 1 / 3], [y - x, -x, 2 / 3]], [127.6] * 3)
        springs = central_force_model(crystal, 3.6, 2.0)
        with self.assertWarnsRegex(UserWarning, "Split the segment"):
            whole, = band_structure(crystal, springs, [[0, 0, 0], [0, 0, 1]], points=3)
        self.assertEqual(set(whole.irreps), {"#1", "#2", "#3"})
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            half, = band_structure(crystal, springs, [[0, 0, 0], [0, 0, 0.5]], points=3)
        self.assertEqual(set(half.irreps), {"DT1", "DT2", "DT3"})

    def test_path_of_every_space_group(self):
        # Letters agree with the names of the irreps, and names hold along whole segments. A subscript as in
        # V_2 counts equivalent points.
        rng = np.random.default_rng(1)
        skew = np.array([[1, 1, 0], [0, 1, 0], [0, 1, 1]])
        for number in range(1, 231):
            with self.subTest(group=number):
                crystal, _, _ = general_crystal(number)
                if number > 2 and rng.random() < 0.5:
                    back = np.rint(np.linalg.inv(skew))
                    crystal = Crystal(crystal.lattice @ skew, crystal.species, crystal.frac @ back.T, crystal.masses)
                path, setting = band_path(crystal), standard_setting(crystal)
                operations = space_group_operations(crystal)

                def family(q):
                    order = len(little_group(operations, q))
                    return labels._locate(setting.wavevector(q), number, order)[0]

                for name, q in path.points.items():
                    if not len(family(q).free):
                        self.assertEqual(name.split("_")[0], family(q).letter)
                for a, b in path.segments:
                    a, b = path.points[a], path.points[b]
                    found = set()
                    for t in (0.013, 0.27, 0.5, 0.618, 0.98):
                        q = a + t * (b - a)
                        place = labels._place(setting, q, len(little_group(operations, q)))
                        point, serial = labels._bradley_cracknell_row(crystal, setting, *place[:2])
                        found.add((place[0].letter, point, tuple(serial)))
                    self.assertEqual(len(found), 1)

    def test_default_path(self):
        c = rocksalt()
        springs = central_force_model(c, 2.83, 0.7) + central_force_model(c, 4.01, 0.9)
        path = band_path(c)
        segments = band_structure(c, springs, points=3)
        self.assertEqual([s.names for s in segments], path.segments)
        gamma = segments[0]
        np.testing.assert_allclose(gamma.q[-1], path.points["X"])
        self.assertEqual({name[:-1] for name in gamma.irreps}, {"DT"})
        # Cartesian length of the corners does not depend on the primitive cell.
        skew = np.array([[1, 1, 0], [0, 1, 0], [0, 1, 1]])
        other = band_path(Crystal(c.lattice @ skew, c.species, c.frac @ np.linalg.inv(skew).T, c.masses))
        for name, q in path.points.items():
            lengths = [np.linalg.norm(np.linalg.solve(a.T, p)) for a, p in
                       ((c.lattice, q), (c.lattice @ skew, other.points[name]))]
            self.assertAlmostEqual(*lengths)
        conventional, _ = standard_cells(c)
        with self.assertRaisesRegex(ValueError, "primitive cell"):
            band_path(conventional)

    def test_standard_cells(self):
        for crystal, count in ((rocksalt(), 8), (diamond(3.57), 8), (graphene(), 2)):
            conventional, primitive = standard_cells(crystal)
            self.assertEqual((conventional.n_atoms, primitive.n_atoms), (count, crystal.n_atoms))
            self.assertEqual(sorted(primitive.masses), sorted(crystal.masses))
            again, _ = standard_cells(conventional)
            np.testing.assert_allclose(again.lattice, conventional.lattice, atol=1e-9)
        # The primitive vectors of seekpath for a face-centred cubic lattice.
        np.testing.assert_allclose(standard_cells(rocksalt())[1].lattice, 2.83 * FCC, atol=1e-9)

    def test_files_give_the_standard_primitive_cell(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "POSCAR"
            conventional, _ = standard_cells(rocksalt())
            turn = np.array([[0.36, 0.48, -0.8], [-0.8, 0.6, 0], [0.48, 0.64, 0.6]])
            Crystal(turn @ conventional.lattice, conventional.species, conventional.frac + [0.1, 0.2, 0.3],
                    conventional.masses).write_poscar(path)
            crystal = Crystal.from_poscar(path, standardize=True)
            np.testing.assert_allclose(crystal.lattice, 2.83 * FCC, atol=1e-9)
            self.assertEqual(sorted(crystal.species), ["Cl", "Na"])
            np.testing.assert_allclose(crystal.masses, [{"Na": 22.990, "Cl": 35.45}[s] for s in crystal.species])
            self.assertEqual(Crystal.from_poscar(path).n_atoms, 8)
            # Few digits: the tolerance decides, and the result has the exact symmetry.
            path.write_text("C\n1.0\n2.46 0 0\n-1.23 2.1304 0\n0 0 20\nC\n2\nDirect\n0.3333 0.6667 0.5\n0.6667 0.3333 0.5\n")
            sheet = Crystal.from_poscar(path, standardize=True, symprec=1e-2)
            self.assertEqual(len(space_group_operations(sheet)), 24)

    def test_standard_form_is_stable(self):
        for number in range(1, 231):
            with self.subTest(group=number):
                crystal = general_crystal(number)[0]
                standard = crystal.standardized()
                self.assertIs(standard.standardized(), standard)
                self.assertEqual(standard.n_atoms, crystal.n_atoms)
                self.assertAlmostEqual(abs(np.linalg.det(standard.lattice / 5)), abs(np.linalg.det(crystal.lattice / 5)))

    def test_symbols(self):
        for name, symbol in (("GM4-", r"$\Gamma_{4}^{-}$"), ("DT5", r"$\Delta_{5}$"), ("X1", "$X_{1}$"),
                             ("T1u", "$T_{1u}$"), ("A2''", "$A_{2}''$"), ("¹E1g", "${}^{1}E_{1g}$"), ("GM", r"$\Gamma$"), ("SM_0", r"$\Sigma_{0}$"), ("X", "$X$"), ("T'1", "$T'_{1}$"), ("k11t4", r"$k_{11}\tau_{4}$"), ("k11", "$k_{11}$"), ("#2", "#2")):
            self.assertEqual(latex_symbol(name), symbol)


if __name__ == "__main__":
    unittest.main()
