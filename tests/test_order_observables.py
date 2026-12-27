"""Order-N designs from energies, forces and force constants on analytic bonds."""

import json
import re
import tempfile
import unittest
from itertools import islice, product
from math import factorial
from pathlib import Path

import numpy as np

from irrephon.dynamical import eigenvalues_to_thz
from irrephon.fitting import supercell_crystal, vasp_site_permutation
from irrephon.order import OrderMesh
from irrephon.order_design import OrderCell, _fractions, _simple_basis, design_order
from irrephon.order_io import fit_order_manifest, write_order_inputs
from irrephon.realspace import outcar_header
from benchmarks.reproduce_order import bond_model
from irrephon.structure import Crystal
from irrephon.supercell import cells_in_supercell
from .test_order import K, graphene

I = np.eye(3, dtype=int)
T = np.diag([2, 2, 1])
SHIFTS = np.array([[0, 0, 0], [0, -1, 0], [-1, -1, 0]])
STEPS = (0.02, 0.03, 0.04, 0.05)


def boron_nitride():
    c = graphene()
    return Crystal(c.lattice, ["N", "B"], c.frac, [14.0067, 10.81])


def diamond():
    lattice = 5.43 / 2 * (np.ones((3, 3)) - np.eye(3))
    return Crystal(lattice, ["Si", "Si"], [[0, 0, 0], [0.25] * 3], [28.0855] * 2)


def bonds(crystal, shifts, s):
    """Linear map from displacements to bond stretches, built from positions."""
    cells = cells_in_supercell(s)
    inverse = np.linalg.inv(s)
    axes = (shifts + crystal.frac[1] - crystal.frac[0]) @ crystal.lattice.T
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    rows = []
    for i, r in enumerate(cells):
        for t, axis in zip(shifts, axes):
            offset = (cells - r - t) @ inverse.T
            j = np.flatnonzero(abs(offset - np.rint(offset)).max(axis=1) < 1e-9)[0]
            row = np.zeros((len(cells), 2, 3))
            row[i, 0] -= axis
            row[j, 1] += axis
            rows.append(row.ravel())
    return np.array(rows)


def response(crystal, shifts, order, derivative):
    """Derivative of sum(s^N/N!) plus terms of order N-1, N+1 and N+2."""
    terms = [(order, 1.0), (order - 1, 0.03), (order + 1, 0.5), (order + 2, 2.0)]

    def call(s, u):
        b = bonds(crystal, shifts, s)
        x = b @ u.ravel()

        def power(k):
            return sum(
                a * x ** (n - k) / factorial(n - k) for n, a in terms if n >= k
            )

        if derivative == 0:
            return power(0).sum()
        if derivative == 1:
            return -(b.T @ power(1)).reshape(u.shape)
        if derivative == 2:
            return (b.T @ (power(2)[:, None] * b)).reshape(u.shape * 2)
        return np.einsum("b,bi,bj,bk->ijk", power(3), b, b, b).reshape(u.shape * 3)

    return call


def target(model, shifts):
    _, tensor = bond_model(model.crystal, shifts, model.order)
    return model.project({o.indices: tensor(o.points) for o in model.orbits})


class ObservableTests(unittest.TestCase):
    def recover(self, crystal, shifts, mesh, order, derivative, method, **options):
        model = OrderMesh(crystal, mesh, order)
        plan = design_order(model, method, derivative=derivative, condition_warn=None, **options)
        fit = plan.measure(response(crystal, shifts, order, derivative), STEPS, select=False,
                           residual_warn=None, residual_raise=None)
        label = f"N={order} PD{derivative} {method}"
        # Contamination of order N+2 leaves only an h^4 tail in this fit.
        np.testing.assert_allclose(fit.coefficients, target(model, shifts), atol=2e-4, err_msg=label)
        return plan

    def test_recovery(self):
        for order, mesh in [(2, T), (3, K), (4, I), (5, I)]:
            for derivative in range(min(order, 4)):
                for method in ("SS-BID", "HS-BID", "MIN-BID", "LID"):
                    self.recover(graphene(), SHIFTS, mesh, order, derivative, method)

    def test_nonsymmorphic(self):
        shifts = np.vstack([np.zeros(3, int), -I])
        mesh = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
        for order, derivative in [(2, 0), (3, 0), (3, 2)]:
            for method in ("HS-BID", "LID"):
                plan = self.recover(diamond(), shifts, mesh, order, derivative, method)
                self.assertEqual(plan.model.space_group, "Fd-3m (227)")

    def test_more_derivatives_need_fewer_structures(self):
        model = OrderMesh(graphene(), K, 4)
        counts = [
            design_order(model, derivative=k, extra_patterns=0, trials=1, condition_warn=None).pattern_count
            for k in range(3)
        ]
        self.assertEqual(counts[0], model.count)
        self.assertTrue(counts[0] > counts[1] > counts[2])

    def test_symmetric_force_constants(self):
        """Differentiating the forces and the energies gives the same rows."""
        model = OrderMesh(boron_nitride(), K, 3)
        cell = OrderCell(model, K)
        rng = np.random.default_rng(2)
        u, v, w = rng.normal(size=(3, *cell.shape))
        second = cell.observable(u[None, None], 2).reshape(u.size, u.size, -1)
        np.testing.assert_allclose(second, second.transpose(1, 0, 2), atol=1e-10)
        energy = cell.observable(np.array([[u, v, w]]), 0)[0]
        np.testing.assert_allclose(
            np.einsum("i,ijx,j->x", v.ravel(), second, w.ravel()), energy, atol=1e-9
        )

    def test_rejects(self):
        model = OrderMesh(graphene(), I, 3)
        for options in (
            {"derivative": 3},
            {"derivative": -1},
            {"basis": "CNO"},
            {"basis": "SBB", "trials": 2},
            {"cost_exponent": -1},
            {"method": "LID", "basis": "SBB"},
        ):
            with self.subTest(options), self.assertRaises(ValueError):
                design_order(model, **options)
        plan = design_order(model, derivative=0)
        with self.assertRaisesRegex(ValueError, "cell-major response"):
            plan.measure(lambda s, u: u, STEPS)


class BasisTests(unittest.TestCase):
    def test_published_sequence(self):
        self.assertEqual(
            list(islice(_fractions(), 10)), [0, 1 / 2, 1 / 3, 2 / 3, 1 / 4, 3 / 4, 1 / 5, 2 / 5, 3 / 5, 4 / 5]
        )
        first, second = _simple_basis((1, 2, 3))(2)
        j = np.array(list(islice(_fractions(), 12)))
        raw = np.cos(2 * np.pi * j * np.arange(1, 13)).reshape(2, 2, 3)
        for made, printed in zip((first[0], second[0]), raw):
            printed = printed - printed.mean(axis=0)
            np.testing.assert_allclose(made * np.linalg.norm(printed, axis=1).max(), printed, atol=1e-12)

    def test_full_rank(self):
        for order, mesh in [(2, T), (3, np.diag([3, 3, 1])), (4, T)]:
            model = OrderMesh(graphene(), mesh, order)
            plan = design_order(model, basis="SBB", extra_patterns=0, condition_warn=None)
            again = design_order(model, basis="SBB", extra_patterns=0, seed=9, condition_warn=None)
            more = design_order(model, "MIN-BID", basis="SBB", extra_patterns=2, condition_warn=None)
            for m in more.measurements:
                expected = _simple_basis(m.cell.shape)(len(m.directions))
                np.testing.assert_allclose(m.directions[:, 0], expected, atol=1e-14)
            extras = [
                design_order(model, "MIN-BID", seed=s, trials=1, extra_patterns=1, condition_warn=None)
                .measurements[0].directions[-1]
                for s in (1, 2)
            ]
            self.assertGreater(np.max(abs(extras[0] - extras[1])), 0.01)
            self.assertEqual(plan.rank, model.count)
            np.testing.assert_array_equal(plan.matrix, again.matrix)


class CostTests(unittest.TestCase):
    def test_exhaustive(self):
        """Compare with every combination of counts, using different patterns."""
        for order, mesh, derivative in [(2, T, 1), (3, T, 1), (3, T, 2), (4, K, 1), (3, K, 0)]:
            model = OrderMesh(graphene(), mesh, order)
            hierarchy = model.hierarchical_groups()
            single = design_order(model, derivative=derivative, extra_patterns=0, trials=1,
                                  condition_warn=None)
            layered = design_order(model, "HS-BID", derivative=derivative, extra_patterns=0, trials=1,
                                   condition_warn=None)
            for exponent in (0, 2):
                plan = design_order(model, "MIN-BID", derivative=derivative, cost_exponent=exponent,
                                    trials=1, condition_warn=None)
                self.assertLessEqual(plan.cost(exponent), single.cost(exponent))
                self.assertLessEqual(plan.cost(exponent), layered.cost(exponent))
                cells = [OrderCell(model, s) for s, _ in hierarchy]
                if len(cells[-1].indices) < len(model.points):
                    cells.append(OrderCell(model, model.mesh))
                r = order - derivative
                prices = [(r + r % 2) * np.prod(c.shape[:2]) ** exponent for c in cells]
                limit = int(plan.cost(exponent))
                rng = np.random.default_rng(77)
                pools = []
                for cell, price in zip(cells, prices):
                    n = min(limit // price, 12 if derivative else model.count)
                    u = rng.normal(size=(n + 1, *cell.shape))
                    rows = cell.observable(np.repeat(u[:, None], r, axis=1), derivative)
                    pools.append(rows.reshape(n + 1, -1, model.count))
                cheapest = np.inf
                for counts in product(*(range(len(p)) for p in pools)):
                    cost = np.dot(counts, prices)
                    if cost > limit:
                        continue
                    stack = np.vstack([p[:n].reshape(-1, model.count) for p, n in zip(pools, counts)])
                    if len(stack) >= model.count and np.linalg.matrix_rank(stack, tol=1e-8) == model.count:
                        cheapest = min(cheapest, cost)
                self.assertEqual(cheapest, plan.cost(exponent), f"N={order} PD{derivative} p={exponent}")


def write_outputs(root, crystal, shifts, order, derivative, sign=1.0, units=""):
    data = json.loads((root / "manifest.json").read_text())
    call = [response(crystal, shifts, order, k) for k in range(3)]
    for rec in data["records"]:
        s, u = np.array(rec["cell"]), np.array(rec["shift"])
        host = supercell_crystal(crystal, s)
        order_ = vasp_site_permutation(host.species)
        species = [host.species[i] for i in order_]
        masses = host.masses[order_]
        folder = root / rec["id"]
        table = np.column_stack((host.cartesian + u.reshape(-1, 3), call[1](s, u).reshape(-1, 3)))[order_]
        with (folder / "OUTCAR").open("w") as out:
            out.write("--- Iteration      1(   1)  ---\naborting loop because EDIFF is reached\n")
            out.write(outcar_header(host.lattice))
            out.write(f"  free  energy   TOTEN  = {call[0](s, u) - 27.0:22.12f} eV\n")
            out.write("POSITION TOTAL-FORCE (eV/Angst)\n----\n")
            np.savetxt(out, table, fmt=["%.5f"] * 3 + ["%.10f"] * 3)
            if derivative == 2:
                for loop in range(1, 4):
                    out.write(f"--- Iteration    {loop}(   1)  ---\naborting loop because EDIFF is reached\n")
            out.write("Elapsed time (sec): 1\n")
        if derivative != 2:
            continue
        n = host.n_atoms
        fc = call[2](s, u).reshape(n, 3, n, 3)[order_][:, :, order_]
        scale = np.sqrt(np.multiply.outer(np.repeat(masses, 3), np.repeat(masses, 3)))
        rows = -sign * fc.reshape(3 * n, 3 * n) / scale
        kinds = list(dict.fromkeys(species))
        types = "".join(
            f"<rc><c>{species.count(k)}</c><c>{k}</c><c>{masses[species.index(k)]:.8f}</c>"
            "<c>4.0</c><c>PAW</c></rc>"
            for k in kinds
        )
        atoms = "".join(f"<rc><c>{k:2s}</c><c>1</c></rc>" for k in species)
        frac = np.linalg.solve(host.lattice, table[:, :3].T).T

        def rows_of(a):
            return "".join("<v>" + " ".join(f"{x:.8f}" for x in row) + "</v>" for row in a)

        def structure(name, basis, positions):
            return (f'<structure name="{name}"><crystal><varray name="basis">{rows_of(basis)}</varray></crystal>'
                    f'<varray name="positions">{rows_of(positions)}</varray></structure>')

        if units == "THz^2":
            rows = rows * eigenvalues_to_thz(np.ones(1))[0] ** 2
        body = "".join("<v>" + " ".join(f"{x:.14f}" for x in row) + "</v>" for row in rows)
        (folder / "vasprun.xml").write_text(
            '<modeling><generator><i name="version" type="string">6.3.2</i></generator>'
            + structure("primitive_cell", crystal.lattice.T, crystal.frac)
            + f'<atominfo><array name="atoms"><set>{atoms}</set></array>'
            f'<array name="atomtypes"><set>{types}</set></array></atominfo>'
            + structure("initialpos", host.lattice.T, frac)
            + f'<calculation><dynmat><varray name="hessian">{body}</varray><i name="unit">{units}</i></dynmat>'
            + "</calculation></modeling>"
        )


class FileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.crystal = boron_nitride()

    def prepare(self, order, derivative, **options):
        plan = design_order(OrderMesh(self.crystal, K, order), "HS-BID", derivative=derivative)
        root = self.root / f"{order}_{derivative}"
        write_order_inputs(plan, root, STEPS)
        write_outputs(root, self.crystal, SHIFTS, order, derivative, **options)
        return plan, root

    def test_round_trip(self):
        for order, derivative, atol in [(2, 0, 1e-11), (3, 0, 1e-11), (3, 2, 1e-8), (4, 2, 1e-8)]:
            plan, root = self.prepare(order, derivative)
            result = fit_order_manifest(plan, root, STEPS, select=False, force_atol=atol)
            np.testing.assert_allclose(result.fit.coefficients, target(plan.model, SHIFTS), atol=2e-3)
            self.assertLess(result.holdout_relative, 1e-3)
            # The electronic code is asked for one derivative order only.
            other = design_order(plan.model, "HS-BID")
            with self.assertRaisesRegex(ValueError, "manifest"):
                fit_order_manifest(other, root, STEPS)

    def test_hessian_units(self):
        # VASP 5 writes eV/(Å² amu), VASP 6 writes THz².
        plan, root = self.prepare(3, 2, units="THz^2")
        result = fit_order_manifest(plan, root, STEPS, select=False, force_atol=1e-8)
        np.testing.assert_allclose(result.fit.coefficients, target(plan.model, SHIFTS), atol=2e-3)

        # An unknown unit would scale training and holdout alike and pass unnoticed.
        for path in root.glob("*/vasprun.xml"):
            path.write_text(path.read_text().replace("THz^2", "THz²"))
        with self.assertRaisesRegex(ValueError, "unknown unit"):
            fit_order_manifest(plan, root, STEPS, select=False, force_atol=1e-8)

    def test_bad_files(self):
        plan, root = self.prepare(3, 0)
        path = next(root.glob("train*/OUTCAR"))
        text = path.read_text()
        path.write_text(text.replace("TOTEN", "OTHER"))
        with self.assertRaisesRegex(ValueError, "TOTEN"):
            fit_order_manifest(plan, root, STEPS)
        plan, root = self.prepare(3, 2)
        path = next(root.glob("train*/vasprun.xml"))
        text = path.read_text()
        start = text.index("<v>", text.index("hessian")) + 3
        path.write_text(text[:start] + "9.0 " + text[start:].split(" ", 1)[1])
        with self.assertRaisesRegex(ValueError, "sum rule"):
            fit_order_manifest(plan, root, STEPS)

    def test_hessian_of_another_geometry(self):
        # Exchanging the signed files reverses every coefficient and fits perfectly.
        plan, root = self.prepare(3, 2)
        fit_order_manifest(plan, root, STEPS, force_atol=1e-8)
        path = next(root.glob("train*/vasprun.xml"))
        text = path.read_text()
        records = json.loads((root / "manifest.json").read_text())["records"]
        mine = next(r for r in records if r["id"] == path.parent.name)
        other = next(r for r in records if np.allclose(r["shift"], -np.array(mine["shift"])))
        path.write_text((root / other["id"] / "vasprun.xml").read_text())
        with self.assertRaisesRegex(ValueError, "positions inconsistent"):
            fit_order_manifest(plan, root, STEPS, force_atol=1e-8)
        start = text.index('name="initialpos"')
        for old, new, message in (
            (r"<v>[-\d.]+", "<v>9.0", "another cell"),
            (r'name="initialpos"', 'name="other"', "no input structure"),
        ):
            path.write_text(text[:start] + re.sub(old, new, text[start:], count=1))
            with self.assertRaisesRegex(ValueError, message):
                fit_order_manifest(plan, root, STEPS, force_atol=1e-8)
        # The run starts at the right displacement and computes the Hessian after a move.
        moved = (root / other["id"] / "vasprun.xml").read_text()
        wrong = moved[moved.index('<structure name="initialpos">') : moved.index("<calculation>")]
        hessian = moved[moved.index("<dynmat>") : moved.index("</calculation>")]
        begin, end = text.index("<calculation>"), text.index("</modeling>")
        unnamed = wrong.replace(' name="initialpos"', "")
        for tail, message in (
            (f"<calculation>{unnamed}{hessian}</calculation>", "calculation 1 positions"),
            (text[begin:end] + wrong.replace("initialpos", "finalpos"), "finalpos positions"),
            (2 * text[begin:end], "found 2"),
        ):
            path.write_text(text[:begin] + tail + "</modeling>")
            with self.assertRaisesRegex(ValueError, message):
                fit_order_manifest(plan, root, STEPS, force_atol=1e-8)
        first = re.search(r"<c>(\w+) *</c><c>1</c>", text)
        path.write_text(text[: first.start(1)] + "Xx" + text[first.end(1) :])
        with self.assertRaisesRegex(ValueError, "site order"):
            fit_order_manifest(plan, root, STEPS, force_atol=1e-8)
        first = text.index("<rc><c>", text.index("atomtypes")) + 7
        path.write_text(text[:first] + "9" + text[text.index("<", first) :])
        with self.assertRaisesRegex(ValueError, "atom counts"):
            fit_order_manifest(plan, root, STEPS, force_atol=1e-8)

    def test_unconverged_response(self):
        plan, root = self.prepare(3, 2)
        path = next(root.glob("train*/OUTCAR"))
        text = path.read_text()
        reached = "aborting loop because EDIFF is reached"
        last = text.rindex(reached)
        path.write_text(text[:last] + "aborting loop EDIFF was not reached (unconverged)" + text[last + len(reached) :])
        with self.assertRaisesRegex(ValueError, "1 of 4 electronic loops"):
            fit_order_manifest(plan, root, STEPS, force_atol=1e-8)
        path.write_text(re.sub(r"--- Iteration    \d.*\n.*\n", "", text))
        with self.assertRaisesRegex(ValueError, "no linear-response loops"):
            fit_order_manifest(plan, root, STEPS, force_atol=1e-8)

    def test_no_third_derivatives_from_vasp(self):
        plan = design_order(OrderMesh(self.crystal, I, 4), derivative=3)
        with self.assertRaisesRegex(ValueError, "VASP"):
            write_order_inputs(plan, self.root / "x", STEPS)


if __name__ == "__main__":
    unittest.main()
