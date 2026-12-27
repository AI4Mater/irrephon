"""Cross-check the cubic zirconia counts in Supplementary Tables IV–VI."""
from dataclasses import dataclass

import numpy as np

from irrephon.derivatives.order import OrderMesh
from irrephon.derivatives.design import OrderCell, design_order
from irrephon.derivatives.probes import select_lone, snap_waves, standing_waves
from irrephon.symmetry.supercell import minimum_supercell_waves

from .reproduce_prb import fluorite

# Table V, in quarters of primitive reciprocal vectors. Minus denotes an overbar.
LABELS = dict(G="000", L="200", L1="020", L2="002", L3="222", X="220", X1="202", X2="022",
              D="110", D1="101", D2="011", A="130", A1="301", A2="211", A3="121", A4="031",
              A5="112", W="132", W1="213", W2="123")

# Table IV benchmark data, independent of the design and rank calculation.
LID = [
    ("G G G", 2, 8), ("L L1 X", 36, 144), ("G L L", 23, 80), ("X X1 X2", 13, 52),
    ("G X X", 17, 68), ("D1 D2 -A5", 73, 292), ("A2 A4 X1", 63, 252), ("D D X", 26, 104),
    ("G D -D", 42, 168), ("A2 A3 A5", 42, 168), ("A1 A2 -A5", 36, 144),
    ("D2 -W1 X1", 81, 324), ("D -A L1", 81, 324), ("G -A A", 81, 324),
    ("-A -A X", 41, 164), ("G -W W", 40, 160), ("A3 -W2 L2", 48, 192),
    ("D2 -W2 A5", 81, 324), ("-W2 -W2 X1", 29, 116), ("A2 -W2 -W", 45, 180),
]


def zirconia():
    return OrderMesh(fluorite(), 2*np.ones((3, 3), int)-4*np.eye(3, dtype=int), 3)


def indices(model, labels):
    def index(label):
        key = np.array(list(LABELS[label.lstrip("-")]), dtype=int)
        sign = -1 if label.startswith("-") else 1
        return model.index[tuple(sign * key * (len(model.points)//4) % len(model.points))]
    return tuple(index(label) for label in labels.split())


def orbit_of(model, triplet):
    return model.lookup[tuple(sorted(triplet))]


def fluorite_vectors(model, index):
    """Transport the harmonic Fu-convention partner columns to a Table V arm."""
    from .fluorite_modes import partners
    from .reproduce_prb import _zirconia_points

    for name, q in _zirconia_points().items():
        source = model.index[tuple(np.rint(q*len(model.points)).astype(int))]
        for image, matrices in model.transforms:
            if image[source] == index:
                columns = [v for copies in partners(name, q).values() for v in copies]
                return matrices[source].conj() @ np.hstack(columns)
    raise ValueError("not a Table V point")


# Generators of the minimum cell in Table V coordinates and Table IV budgets.
BID = [("G", 1), ("L", 2), ("X", 2), ("D", 3), ("A", 6), ("W", 3),
       ("L1 X", 4), ("X1 X2", 1), ("-A L1", 7), ("-W2 L2", 7),
       ("A4 X1", 4), ("-W1 X1", 4), ("-W2 -W", 7), ("A3 A5", 3)]


def real_space_count(crystal, mesh):
    """Independent symmetric-cube character sum over the finite space group."""
    from irrephon.symmetry.mechanical import atom_map
    from irrephon.symmetry.supercell import cells_in_supercell
    from irrephon.symmetry.operations import space_group_operations

    cells = cells_in_supercell(mesh)
    size = len(cells)
    adj = np.rint(size*np.linalg.inv(mesh)).astype(int)
    lookup = {tuple(adj @ v % size): i for i, v in enumerate(cells)}
    ops = space_group_operations(crystal)
    total = 0
    for op in ops:
        images, shifts = atom_map(crystal, op)
        sites = (cells @ op.rotation.T)[:, None, :] + shifts
        traces = [int(np.trace(np.linalg.matrix_power(op.rotation, p))) for p in (1, 2, 3)]
        for t in cells:
            keys = ((sites+t) @ adj.T % size).reshape(-1, 3)
            indices = np.array([lookup[tuple(k)] for k in keys])
            perm = indices * crystal.n_atoms + np.tile(images, size)
            original = np.arange(len(perm))
            current = original
            chars = []
            for trace in traces:
                current = perm[current]
                # Remove the three rigid displacement coordinates.
                chars.append((np.count_nonzero(current == original)-1)*trace)
            a, b, c = chars
            total += a**3 + 3*a*b + 2*c
    count, remainder = divmod(total, 6*size*len(ops))
    if remainder:
        raise ValueError("nonintegral finite-group count")
    return count


@dataclass
class LoneProbes:
    """Pairs of standing waves whose force is read at one wavevector only."""

    cell: OrderCell
    directions: np.ndarray
    matrix: np.ndarray
    output: int

    def select(self, forces):
        """Keep the force at plus and minus the output wavevector, the last axis being arbitrary."""
        phase = self.cell.phase[[self.cell.local[i] for i in {self.output, self.cell.model.negative[self.output]}]]
        projector = (phase.T @ phase.conj()).real / self.cell.shape[0]
        grouped = forces.reshape(len(forces), self.cell.shape[0], -1)
        return (projector @ grouped).reshape(forces.shape)

    @property
    def condition(self):
        sv = np.linalg.svd(self.matrix, compute_uv=False)
        return sv[0] / sv[-1] if len(sv) else 1.


def lone_design(model, triplet, vectors=None):
    """Fu's choice of leg in Table IV: displace the last two wavevectors and read the first."""
    orbit = orbit_of(model, triplet)
    cell = OrderCell(model, minimum_supercell_waves(model.points[list(triplet[:2])]))
    if not orbit.count:
        return LoneProbes(cell, np.empty((0, 2, *cell.shape)), np.empty((0, 0)), triplet[0])
    left = standing_waves(cell, triplet[1], vectors)
    right = snap_waves(left, standing_waves(cell, triplet[2], vectors))

    def candidates():
        for wave in left:
            pairs = np.stack([np.broadcast_to(wave, right.shape), right], axis=1)
            blocks = cell.design(pairs, [orbit]).reshape(len(pairs), -1, orbit.count)
            yield from zip(pairs, LoneProbes(cell, pairs, blocks, triplet[0]).select(blocks))

    # The first complete set in basis order has the published size. Fall back
    # to well separated probes when it is badly conditioned.
    for staged in (False, True):
        directions, matrix = select_lone(candidates, orbit.count, staged=staged)
        plan = LoneProbes(cell, directions, matrix, triplet[0])
        if plan.condition <= 1e3:
            break
    return plan


def rank_check(model, seed=123):
    """Table VI row vectors are transposed to package column convention."""
    cell = OrderCell(model, np.array([[2,2,0], [0,4,0], [0,0,1]]).T)
    orbit = orbit_of(model, indices(model, "D -A L1"))
    u, v = np.random.default_rng(seed).normal(size=(2, 8, *cell.shape))
    repeated = cell.repeated(u, [orbit])
    mixed = cell.design(np.stack([u[:7], v[:7]], axis=1), [orbit])
    return tuple(int(np.linalg.matrix_rank(a, tol=1e-9))
                 for a in (repeated[:7*int(np.prod(cell.shape))], repeated, mixed))


def main():
    model = zirconia()
    independent = real_space_count(model.crystal, model.mesh)
    if independent != model.count or len(model.orbits) != 20:
        raise AssertionError("cubic count mismatch")
    ordered = sum(o.multiplicity for o in model.orbits)
    print(f"ZrO2: {len(model.points)} q points, {ordered} ordered triplets, "
          f"{len(model.orbits)} classes, {model.count} real coefficients, real-space count {independent}")
    single = design_order(model, "SS-BID")
    print(f"SS-BID: {single.pattern_count} patterns, rank {single.rank}, condition {single.condition:.2f}")
    plan = design_order(model, "HS-BID", trials=3)
    print("HS-BID cell     det   new IDs   computed  printed")
    remaining = list(plan.measurements)
    for name, printed in BID:
        key = indices(model, name)
        # One wavevector stands for the triplet (Γ, q, -q).
        key += (model.negative[key[0]] if len(key) == 1 else model.index[tuple(
            -(model.keys[key[0]] + model.keys[key[1]]) % len(model.points))],)
        key = key if len(key) == 3 else (model.index[0, 0, 0], *key)
        orbit = orbit_of(model, key)
        size = abs(round(np.linalg.det(orbit.cell)))
        found = next(m for m in remaining if m.cell.shape[0] == size
                     and any(all(i in m.cell.local for i in arm) for arm in orbit.arms))
        remaining.remove(found)
        print(f"{name:15} {size:3} {found.target_rank:8} {len(found.directions):10} {printed:8}")
    if remaining:
        raise AssertionError("incomplete hierarchy")
    print(f"HS-BID total {plan.pattern_count} ({2*plan.pattern_count} signs), "
          f"printed {sum(n for _, n in BID)}, joint condition {plan.condition:.0f}")
    print("D -A L1 ranks, repeated 7 / repeated 8 / mixed 7:", rank_check(model))
    print("HS-LID triplet   det   IDs   computed  printed  condition")
    total = 0
    found = set()
    for label, printed, _ in LID:
        key = indices(model, label)
        orbit = orbit_of(model, key)
        found.add(orbit.indices)
        plan = lone_design(model, key, fluorite_vectors)
        total += len(plan.directions)
        print(f"{label:15} {plan.cell.shape[0]:3} {orbit.count:5} {len(plan.directions):10} "
              f"{printed:8} {plan.condition:10.1f}")
    if len(found) != len(model.orbits):
        raise AssertionError("Table V does not cover all triplets")
    print(f"HS-LID total {total} ({4*total} stencil corners before reuse), "
          f"printed {sum(n for _, n, _ in LID)} ({sum(n for _, _, n in LID)} calculations)")
    print("G = Γ, D = Δ, minus = reciprocal negative. Counts assume one step and known F(0).")


if __name__ == "__main__":
    main()
