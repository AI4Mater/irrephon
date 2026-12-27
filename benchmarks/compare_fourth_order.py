"""Fourth-order force constants from bundled waves and from single displaced atoms.

Codes that work in real space displace three atoms at a time and read the
forces. irrephon displaces all atoms along a few patterns. Both sets of
structures are used here for the same supercell of Stillinger–Weber silicon,
with the same largest displacement of an atom and the same random errors of the
forces. The linear fit is the same as well, so only the displacements differ.
Both are tested without and with a limited range of the interaction, which
removes unknowns. The range of this potential ends at the second neighbours.

Run `python -m benchmarks.compare_fourth_order`. It takes about a minute.
"""

from itertools import combinations_with_replacement

import numpy as np

from irrephon import OrderMesh, design_order
from irrephon.derivatives.differences import central_stencil
from irrephon.derivatives.design import OrderCell
from irrephon.symmetry.structure import Crystal, diamond
from irrephon.symmetry.supercell import cells_in_supercell



def silicon():
    c = diamond(5.431)
    return Crystal(c.lattice, ["Si"] * 2, c.frac, [28.0855] * 2)


class StillingerWeber:
    """Silicon of Stillinger and Weber, Phys. Rev. B 31, 5262 (1985). Forces in eV/Å."""

    epsilon, sigma, a, lam, gamma = 2.1683, 2.0951, 1.80, 21.0, 1.20
    A, B = 7.049556277, 0.6022245584

    def __init__(self, crystal, mesh):
        cells = cells_in_supercell(mesh)
        size = len(cells)
        adj = np.rint(size * np.linalg.inv(mesh)).astype(int)
        lookup = {tuple(adj @ r % size): n for n, r in enumerate(cells)}
        shifts = np.array(list(np.ndindex(5, 5, 5))) - 2
        self.shape = (size, crystal.n_atoms, 3)
        # Four neighbours of every atom. The next shell lies beyond the cutoff.
        self.neighbours = np.empty((size * crystal.n_atoms, 4), int)
        self.bonds = np.empty((size * crystal.n_atoms, 4, 3))
        for i in range(crystal.n_atoms):
            found = []
            for j in range(crystal.n_atoms):
                d = (shifts + crystal.frac[j] - crystal.frac[i]) @ crystal.lattice.T
                r = np.linalg.norm(d, axis=1)
                if np.any((r > 3.0) & (r < self.a * self.sigma)):
                    raise ValueError("the second shell is inside the cutoff")
                found += [(j, shifts[k], d[k]) for k in np.flatnonzero((r > 1e-6) & (r < 3.0))]
            for n, cell in enumerate(cells):
                row = n * crystal.n_atoms + i
                for m, (j, shift, d) in enumerate(found):
                    self.neighbours[row, m] = lookup[tuple(adj @ (cell + shift) % size)] * crystal.n_atoms + j
                    self.bonds[row, m] = d

    def __call__(self, u):
        """Forces for a stack of displacements u[..., cell, atom, xyz]."""
        u = np.asarray(u).reshape(-1, len(self.neighbours), 3)
        d = self.bonds + u[:, self.neighbours] - u[:, :, None]
        r = np.linalg.norm(d, axis=-1)
        x = r / self.sigma
        cut = 1 / (x - self.a)
        tail = np.exp(cut)
        # Every bond appears from both ends, so each end carries half the energy.
        pair = self.A * self.epsilon / 2 * tail
        slope = pair * (-4 * self.B * x**-5 - (self.B * x**-4 - 1) * cut**2) / self.sigma
        g = np.exp(self.gamma * cut)
        dg = -self.gamma * cut**2 * g / self.sigma
        unit = d / r[..., None]
        cosine = np.einsum("...ax,...bx->...ab", unit, unit)
        off = 1 - np.eye(4)
        bend = (cosine + 1 / 3) * off
        k = self.lam * self.epsilon
        # Energy k/2 sum over ordered pairs of (cos + 1/3)^2 g_a g_b.
        radial = slope + k * np.einsum("...ab,...b->...a", bend**2, g) * dg
        turn = 2 * k * bend * g[..., :, None] * g[..., None, :]
        toward = np.einsum("...ab,...bx->...ax", turn, unit)
        toward -= np.einsum("...ab,...ab->...a", turn, cosine)[..., None] * unit
        pull = radial[..., None] * unit + toward / r[..., None]
        force = pull.sum(axis=2)
        for m in range(4):
            for s in range(len(u)):
                np.add.at(force[s], self.neighbours[:, m], -pull[s, :, m])
        return force.reshape(-1, *self.shape)


class Plan:
    """Direction triples, scaled so that no atom moves further than one unit."""

    def __init__(self, cell, directions, space):
        reach = [max(np.linalg.norm(u, axis=-1).max() for u, _ in central_stencil(d)) for d in directions]
        self.directions = [d / r for d, r in zip(directions, reach, strict=True)]
        self.stencils = [list(central_stencil(d)) for d in self.directions]
        matrix = cell.design(np.array(self.directions)) @ space
        if np.linalg.matrix_rank(matrix, tol=1e-8 * np.linalg.norm(matrix, 2)) < space.shape[1]:
            raise RuntimeError("the displacements do not determine all derivatives")
        self.inverse = space @ np.linalg.pinv(matrix, rcond=1e-10)
        self.runs = sum(np.any(u) for s in self.stencils for u, _ in s)

    def fit(self, forces, reach, noise=0.0, rng=None):
        """Coefficients from third differences of the forces at one amplitude."""
        rows = []
        for stencil in self.stencils:
            f = forces(np.array([reach * u for u, _ in stencil]))
            if noise:
                f = f + rng.normal(scale=noise, size=f.shape)
            rows.append(np.tensordot([w for _, w in stencil], f, axes=1).ravel() / reach**3)
        return self.inverse @ np.concatenate(rows)


class SingleAtoms:
    """Every triple of single-atom displacements and its third-order forces."""

    def __init__(self, cell):
        crystal, self.cell = cell.model.crystal, cell
        size = int(np.prod(cell.shape))
        self.unit = np.eye(size).reshape(size, *cell.shape)
        atoms = 3 * cell.shape[1]
        triples = [t for t in combinations_with_replacement(range(size), 3) if t[0] < atoms]
        self.triples = np.array(triples)
        rows = []
        for start in range(0, len(triples), 400):
            block = cell.design(np.array([self.unit[list(t)] for t in triples[start : start + 400]]))
            rows.append(block.reshape(-1, size, block.shape[-1]))
        self.rows = np.concatenate(rows)
        # Distances between the closest images of all pairs of atoms.
        mesh = cell.cell
        x = (cells_in_supercell(mesh)[:, None] + crystal.frac).reshape(-1, 3)
        images = (np.array(list(np.ndindex(5, 5, 5))) - 2) @ mesh.T
        d = (x[:, None] - x)[:, :, None] + images
        self.distance = np.linalg.norm(d @ crystal.lattice.T, axis=-1).min(axis=-1)

    def within(self, cutoff):
        """Coefficients without interactions between atoms further apart, and the triples inside."""
        count = self.rows.shape[-1]
        if cutoff is None:
            return np.eye(count), np.ones(len(self.triples), bool)
        a = self.triples // 3
        d = self.distance
        reach = np.max([d[a[:, 0], a[:, 1]], d[a[:, 0], a[:, 2]], d[a[:, 1], a[:, 2]]], axis=0)
        last = np.max([d[a[:, i]] for i in range(3)], axis=0)
        far = np.repeat(np.maximum(last, reach[:, None]) > cutoff, 3, axis=1)
        zero = self.rows[far]
        values, vectors = np.linalg.eigh(zero.T @ zero)
        return vectors[:, values < 1e-9 * values[-1]], reach <= cutoff

    def choose(self, space, inside):
        """Few triples that determine the space, starting with those that see most of it."""
        numbers = np.flatnonzero(inside)
        rows = self.rows[numbers] @ space
        scores = np.sum(np.linalg.svd(rows, compute_uv=False) > 1e-8, axis=1)
        basis, chosen = np.zeros((0, space.shape[1])), []
        for n in np.argsort(-scores, kind="stable"):
            rest = rows[n] - (rows[n] @ basis.T) @ basis
            _, s, v = np.linalg.svd(rest, full_matrices=False)
            new = v[s > 1e-6]
            if len(new):
                basis = np.linalg.qr(np.vstack([basis, new]).T)[0].T
                chosen.append(self.unit[list(self.triples[numbers[n]])])
            if len(basis) == space.shape[1]:
                return chosen
        raise RuntimeError("single displacements do not determine all derivatives")


def setup(cutoffs=(None, 3.9)):
    """Forces, reference coefficients and {(cutoff, method): plan} for a cell of 16 atoms."""
    crystal, mesh = silicon(), 2 * np.eye(3, dtype=int)
    model = OrderMesh(crystal, mesh, 4)
    forces = StillingerWeber(crystal, mesh)
    cell = OrderCell(model, mesh)
    waves = design_order(model, "SS-BID").measurements[0].directions
    singles = SingleAtoms(cell)
    plans = {}
    for cutoff in cutoffs:
        space, inside = singles.within(cutoff)
        # One pattern gives 3 N - 3 equations. A quarter more patterns are used, as by default.
        needed = int(np.ceil(1.25 * np.ceil(space.shape[1] / (np.prod(cell.shape) - 3))))
        plans[cutoff, "waves"] = Plan(cell, waves[:needed], space)
        plans[cutoff, "single atoms"] = Plan(cell, singles.choose(space, inside), space)
    exact = {}
    for key, plan in plans.items():
        # Three amplitudes remove the errors of second and fourth order.
        a, b, c = (plan.fit(forces, h) for h in (0.01, 0.02, 0.04))
        ab, bc = (4 * a - b) / 3, (4 * b - c) / 3
        exact[key] = (16 * ab - bc) / 15
    first = next(iter(exact.values()))
    gap = max(np.linalg.norm(x - first) for x in exact.values()) / np.linalg.norm(first)
    return model, forces, first, plans, gap


def main():
    model, forces, exact, plans, gap = setup()
    size = np.linalg.norm(exact)
    print(f"{model.count} derivatives, the references from all plans differ by {gap:.0e}")
    rng = np.random.default_rng(8)
    for (cutoff, name), plan in plans.items():
        unknowns = np.linalg.matrix_rank(plan.inverse)
        print(f"{name}, range {cutoff or 'unlimited'}, {unknowns} unknowns: {len(plan.directions)} triples, {plan.runs} force calculations per amplitude")
        for reach in (0.02, 0.03, 0.04, 0.06, 0.08, 0.1):
            bias = np.linalg.norm(plan.fit(forces, reach) - exact) / size
            text = []
            for noise in (1e-5, 1e-4):
                trials = [plan.fit(forces, reach, noise, rng) - exact for _ in range(5)]
                text.append(f"{np.sqrt(np.mean([t @ t for t in trials])) / size:8.2%}")
            print(f"  largest displacement {reach:.2f} Å  error without noise {bias:7.2%}"
                  f"  with 1e-5 and 1e-4 eV/Å {' '.join(text)}", flush=True)


if __name__ == "__main__":
    main()
