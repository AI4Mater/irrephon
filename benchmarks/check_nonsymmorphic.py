"""Check harmonic and cubic derivatives of nonsymmorphic crystals in real space.

Two checks avoid every phase that irrephon attaches to a wave.

1. The number of irreducible derivatives of all 157 nonsymmorphic space groups
   is counted from permutations of the atoms in the supercell. Spglib finds the
   operations of the supercell itself.
2. Crystals with screw axes and glide planes get springs with cubic and angular
   terms. irrephon measures the derivatives from forces. The frequencies must
   equal those of the full supercell matrix, and the second differences of
   forces for random displacements must follow from the cubic derivatives.

Run `python -m benchmarks.check_nonsymmorphic`; `--part 0/6` to `--part 5/6`
divide the work.
"""

import argparse
import time

import numpy as np
import spglib

from benchmarks.check_spgrep import general_crystal
from irrephon.derivatives.differences import central_difference
from irrephon.derivatives.order import OrderMesh, invariant_counts
from irrephon.derivatives.design import OrderCell, design_order
from irrephon.symmetry.structure import Crystal, diamond
from irrephon.symmetry.supercell import cells_in_supercell


def symmorphic_numbers():
    """Space groups in which some setting has no fractional translation in the primitive cell."""
    found = set()
    for hall in range(1, 531):
        symmetry = spglib.get_symmetry_from_database(hall)
        by_rotation = {}
        for r, t in zip(symmetry["rotations"], symmetry["translations"], strict=True):
            by_rotation.setdefault(r.tobytes(), []).append(t)
        if all(any(np.allclose(t, np.rint(t)) for t in ts) for ts in by_rotation.values()):
            found.add(spglib.get_spacegroup_type(hall).number)
    return found


def supercell(crystal, mesh):
    """Positions in fractions of the supercell, atoms in the order (cell, atom)."""
    cells = cells_in_supercell(mesh)
    frac = (cells[:, None] + crystal.frac).reshape(-1, 3) @ np.linalg.inv(mesh).T
    return crystal.lattice @ mesh, frac, np.tile(np.arange(crystal.n_atoms), len(cells))


def count_by_permutation(crystal, mesh, max_order):
    """Average the characters of symmetric powers over the space group of the supercell."""
    lattice, frac, sites = supercell(crystal, mesh)
    names = {s: i for i, s in enumerate(dict.fromkeys(crystal.species))}
    kinds = [names[crystal.species[s]] for s in sites]
    found = spglib.get_symmetry((lattice.T, frac, kinds), symprec=1e-5)
    totals = np.zeros(max_order + 1)
    for rotation, translation in zip(found["rotations"], found["translations"], strict=True):
        moved = frac @ rotation.T + translation
        image = np.empty(len(frac), int)
        for start in range(0, len(frac), 128):
            delta = moved[start:start + 128, None] - frac
            delta -= np.rint(delta)
            image[start:start + 128] = np.abs(delta).max(axis=2).argmin(axis=1)
        if len(set(image)) != len(image):
            raise RuntimeError("an operation of the supercell does not permute the atoms")
        powers, spatial, now = [], np.eye(3, dtype=int), np.arange(len(frac))
        for _ in range(max_order):
            spatial, now = spatial @ rotation, image[now]
            # Uniform translations do not count, so one vector is taken out.
            powers.append(np.trace(spatial) * (np.count_nonzero(now == np.arange(len(frac))) - 1))
        h = [1.0]
        for n in range(1, max_order + 1):
            h.append(sum(h[n - i] * powers[i - 1] for i in range(1, n + 1)) / n)
        totals += h
    counts = totals / len(found["rotations"])
    if np.abs(counts - np.rint(counts)).max() > 1e-6:
        raise RuntimeError("the number of invariants is not an integer")
    return [round(c) for c in counts[2:]]


class Springs:
    """Bonds with quadratic and cubic terms and coupled pairs of bonds, all at rest."""

    def __init__(self, crystal, bond_cutoff, angle_cutoff):
        self.crystal = crystal
        shifts = np.array(list(np.ndindex(7, 7, 7))) - 3
        self.bonds, near = [], []
        for i in range(crystal.n_atoms):
            local = []
            for j in range(crystal.n_atoms):
                d = (shifts + crystal.frac[j] - crystal.frac[i]) @ crystal.lattice.T
                r = np.linalg.norm(d, axis=1)
                for s in np.flatnonzero((r > 1e-6) & (r < bond_cutoff)):
                    scale = np.exp(-r[s]) * np.sqrt(crystal.masses[i] * crystal.masses[j])
                    self.bonds.append((i, j, shifts[s], d[s], 4 * scale, -11 * scale))
                    if r[s] < angle_cutoff:
                        local.append((j, shifts[s], d[s]))
            near += [(i, *a, *b) for n, a in enumerate(local) for b in local[:n]]
        self.angles = near

    def __call__(self, mesh, u):
        """Exact forces in the supercell for displacements u[cell, atom, xyz]."""
        mesh = np.asarray(mesh)
        cells = cells_in_supercell(mesh)
        size = len(cells)
        adj = np.rint(size * np.linalg.inv(mesh)).astype(int)
        lookup = {tuple(adj @ v % size): n for n, v in enumerate(cells)}

        def at(shift):
            return np.array([lookup[tuple(adj @ (v + shift) % size)] for v in cells])

        force = np.zeros_like(u)
        for i, j, shift, d, k2, k3 in self.bonds:
            to = at(shift)
            r = d + u[to, j] - u[:, i]
            length = np.linalg.norm(r, axis=1, keepdims=True)
            x = length - np.linalg.norm(d)
            pull = (k2 * x + k3 * x * x / 2) * r / length / 2
            force[:, i] += pull
            np.add.at(force, (to, j), -pull)
        for i, j, sj, dj, k, sk, dk in self.angles:
            toj, tok = at(sj), at(sk)
            a, b = dj + u[toj, j] - u[:, i], dk + u[tok, k] - u[:, i]
            x = np.sum(a * b, axis=1, keepdims=True) - dj @ dk
            slope = 0.03 * x + 0.02 * x * x
            force[:, i] += slope * (a + b)
            np.add.at(force, (toj, j), -slope * b)
            np.add.at(force, (tok, k), -slope * a)
        return force


def check_crystal(crystal, mesh, cutoffs, orders=(2, 3)):
    """Counts, relative frequency error and relative error of predicted third-order forces."""
    mesh = np.diag(mesh)
    force = Springs(crystal, *cutoffs)
    expected = count_by_permutation(crystal, mesh, max(orders))
    shape = (round(np.linalg.det(mesh)), crystal.n_atoms, 3)
    size = np.prod(shape)
    counts, errors = [], []
    rng = np.random.default_rng(11)
    for order in orders:
        model = OrderMesh(crystal, mesh, order)
        if model.count != expected[order - 2]:
            raise RuntimeError(f"order {order}: {model.count} derivatives, {expected[order - 2]} in real space")
        fit = design_order(model, "SS-BID").measure(force, [0.004, 0.006, 0.008, 0.010], select=False)
        counts.append(model.count)
        if order == 2:
            step = 1e-4
            hessian = np.empty((size, size))
            for n, e in enumerate(np.eye(size)):
                p = e.reshape(shape)
                forces = [force(mesh, x * p).ravel() for x in (step, -step, 2 * step, -2 * step)]
                hessian[n] = -(8 * (forces[0] - forces[1]) - (forces[2] - forces[3])) / (12 * step)
            weight = np.tile(np.repeat(crystal.masses, 3), shape[0]) ** -0.5
            exact = np.linalg.eigvalsh((hessian + hessian.T) / 2 * np.outer(weight, weight))
            cell_weight = np.repeat(crystal.masses, 3) ** -0.5
            ours = []
            for (_, q), block in model.tensors(fit.coefficients):
                value = np.linalg.eigvalsh((block + block.conj().T) / 2 * np.outer(cell_weight, cell_weight))
                ours += list(value)
            exact, ours = (15.633302 * np.sign(x) * np.sqrt(np.abs(x)) for x in (exact, np.sort(ours)))
            keep = np.abs(exact) > 1e-2
            if keep.sum() != size - 3 or np.count_nonzero(np.abs(ours) > 1e-2) != size - 3:
                raise RuntimeError("the spring model has unwanted zero frequencies")
            errors.append(np.abs(exact - ours)[keep].max() / exact.max())
        else:
            u = rng.normal(size=(3, order - 1, *shape))
            predicted = OrderCell(model, mesh).design(u) @ fit.coefficients
            direct = []
            for directions in u:
                a, b = (central_difference(lambda v: force(mesh, v), directions, h) for h in (0.002, 0.001))
                direct.append((4 * b - a) / 3)
            direct = np.ravel(direct)
            errors.append(np.linalg.norm(predicted - direct) / np.linalg.norm(direct))
    return counts, errors


def crystals():
    """(name, space group, crystal, mesh, (bond cutoff, angle cutoff), orders)."""
    hexagonal = np.array([[1, -0.5, 0], [0, np.sqrt(3) / 2, 0], [0, 0, 1]])
    body = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]) / 2
    side = np.array([[0.5, 0.5, 0], [-0.5, 0.5, 0], [0, 0, 1]])  # C-centred cell

    def primitive(basis, species, conventional, masses):
        x = np.array(conventional, float)
        return lambda box: Crystal(np.asarray(box) @ basis, species, x @ np.linalg.inv(basis).T, masses)

    hcp = Crystal(hexagonal @ np.diag([3.21, 3.21, 5.21]), ["Mg"] * 2, [[1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]], [24.3] * 2)
    x = 0.269
    te = [Crystal(hexagonal @ np.diag([4.45, 4.45, 5.93]), ["Te"] * 3,
                  [[x, 0, s / 3], [0, x, 2 * s / 3], [-x, -x, 0]], [127.6] * 3) for s in (1, -1)]
    u = 0.305
    rutile = Crystal(np.diag([4.594, 4.594, 2.959]), ["Ti"] * 2 + ["O"] * 4,
                     [[0, 0, 0], [0.5, 0.5, 0.5], [u, u, 0], [-u, -u, 0], [0.5 - u, 0.5 + u, 0.5], [0.5 + u, 0.5 - u, 0.5]],
                     [47.87] * 2 + [16.0] * 4)
    uranium = primitive(side, ["U"] * 2, [[0, 0.1025, 0.25], [0, -0.1025, 0.75]], [238.0] * 2)(np.diag([2.84, 5.87, 4.94]))
    tin = primitive(body, ["Sn"] * 2, [[0, 0, 0], [0, 0.5, 0.25]], [118.7] * 2)(np.diag([5.83, 5.83, 3.18]))
    corners = np.array([[1, 1, 1], [3, 7, 5], [7, 5, 3], [5, 3, 7]]) / 8
    k4 = primitive(body, ["C"] * 4, corners, [12.0] * 4)(4.1 * np.eye(3))
    y, z = 0.1017, 0.0806
    phosphorus = [[0, y, z], [0, -y, -z], [0, 0.5 - y, z + 0.5], [0, y + 0.5, 0.5 - z]]
    # Cmce: a is the short zigzag direction, b the stacking direction.
    black = primitive(side, ["P"] * 4, phosphorus, [30.97] * 4)(np.diag([3.31, 10.47, 4.37]))
    s = 0.385
    pyrite = Crystal(5.42 * np.eye(3), ["Fe"] * 4 + ["S"] * 8,
                     [[0, 0, 0], [.5, 0, .5], [0, .5, .5], [.5, .5, 0]]
                     + [[g * a for a in p] for g in (1, -1) for p in
                        ([s, s, s], [s + .5, .5 - s, -s], [-s, s + .5, .5 - s], [.5 - s, -s, s + .5])],
                     [55.85] * 4 + [32.06] * 8)
    a15 = Crystal(5.29 * np.eye(3), ["Sn"] * 2 + ["Nb"] * 6,
                  [[0, 0, 0], [.5, .5, .5], [.25, 0, .5], [.75, 0, .5], [.5, .25, 0], [.5, .75, 0], [0, .5, .25], [0, .5, .75]],
                  [118.7] * 2 + [92.9] * 6)
    return [
        ("diamond", 227, diamond(), (2, 2, 2), (2.7, 1.7), (2, 3)),
        ("hcp Mg", 194, hcp, (2, 2, 2), (4.7, 3.3), (2, 3)),
        ("hcp Mg", 194, hcp, (3, 3, 2), (4.7, 3.3), (2, 3)),
        ("tellurium", 152, te[0], (2, 2, 2), (4.6, 3.0), (2, 3)),
        ("tellurium, mirror image", 154, te[1], (2, 2, 2), (4.6, 3.0), (2, 3)),
        ("alpha-uranium", 63, uranium, (2, 2, 2), (4.0, 2.9), (2, 3)),
        ("beta-tin", 141, tin, (2, 2, 2), (4.5, 3.3), (2, 3)),
        ("K4 carbon", 214, k4, (2, 2, 2), (3.7, 1.6), (2, 3)),
        ("black phosphorus", 64, black, (2, 2, 2), (4.3, 2.4), (2, 3)),
        ("rutile", 136, rutile, (1, 1, 2), (3.6, 2.1), (2, 3)),
        ("rutile", 136, rutile, (2, 2, 2), (3.6, 2.1), (2,)),
        ("pyrite", 205, pyrite, (2, 2, 2), (3.9, 2.4), (2,)),
        ("A15 Nb3Sn", 223, a15, (2, 2, 2), (3.6, 2.7), (2,)),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", default="0/1", help="k/n: every n-th case, starting from k")
    part, parts = map(int, parser.parse_args().part.split("/"))
    for name, number, crystal, mesh, cutoffs, orders in crystals()[part::parts]:
        start = time.time()
        cell = (crystal.lattice.T, crystal.frac, [crystal.species.index(s) for s in crystal.species])
        found = spglib.get_symmetry_dataset(cell, symprec=1e-5).number
        primitive = len(spglib.find_primitive(cell, symprec=1e-5)[2]) == crystal.n_atoms
        if found != number or not primitive:
            raise RuntimeError(f"{name}: space group {found}, primitive {primitive}")
        counts, errors = check_crystal(crystal, mesh, cutoffs, orders)
        print(f"{name:24s} {number:3d} {mesh} derivatives {counts} errors "
              f"{' '.join(f'{e:.0e}' for e in errors)}  {time.time() - start:.0f} s", flush=True)
    numbers = sorted(set(range(1, 231)) - symmorphic_numbers())
    if len(numbers) != 157:
        raise RuntimeError(f"{len(numbers)} nonsymmorphic space groups instead of 157")
    mesh = 2 * np.eye(3, dtype=int)
    for number in numbers[part::parts]:
        crystal = general_crystal(number, np.random.default_rng(number))
        expected = count_by_permutation(crystal, mesh, 4)
        ours = invariant_counts(crystal, mesh, 4)
        waves = [OrderMesh(crystal, mesh, n).count for n in (2, 3)]
        if ours != expected or waves != expected[:2]:
            raise RuntimeError(f"space group {number}: {expected} in real space, {ours} and {waves} from irrephon")
    print(f"{len(numbers[part::parts])} nonsymmorphic space groups: counts agree", flush=True)


if __name__ == "__main__":
    main()
