"""Cross-check the cubic zirconia counts in Supplementary Tables IV–VI."""
import numpy as np
from irrephon.cubic import CubicMesh
from irrephon.cubic_design import bundled_design, conditioned_design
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
    return CubicMesh(fluorite(), 2*np.ones((3, 3), int)-4*np.eye(3, dtype=int))


def indices(model, labels):
    def index(label):
        key = np.array(list(LABELS[label.lstrip("-")]), dtype=int)
        sign = -1 if label.startswith("-") else 1
        return model.index[tuple(sign * key * (len(model.points)//4) % len(model.points))]
    return tuple(index(label) for label in labels.split())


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
    from irrephon.mechanical import atom_map
    from irrephon.supercell import cells_in_supercell
    from irrephon.symmetry import space_group_operations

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


def rank_check(model, seed=123):
    """Table VI row vectors are transposed to package column convention."""
    from irrephon.cubic_design import CubicCell

    cell = CubicCell(model, np.array([[2,2,0], [0,4,0], [0,0,1]]).T)
    orbit = model.lookup[indices(model, "D -A L1")]
    u, v = np.random.default_rng(seed).normal(size=(2, 8, *cell.shape))
    repeated = cell.design(u, [orbit])
    mixed = cell.design(u[:7], [orbit], second=v[:7])
    return tuple(int(np.linalg.matrix_rank(a, tol=1e-9))
                 for a in (repeated[:7*int(np.prod(cell.shape))], repeated, mixed))


def main():
    from irrephon.cubic_design import CubicCell, lone_design
    from irrephon.supercell import minimum_supercell_waves

    model = zirconia()
    independent = real_space_count(model.crystal, model.mesh)
    if independent != model.count or len(model.orbits) != 20:
        raise AssertionError("cubic count mismatch")
    print(f"ZrO2: {len(model.points)} q points, {len(model.lookup)} ordered triplets, "
          f"{len(model.orbits)} classes, {model.count} real coefficients, real-space count {independent}")
    single = bundled_design(model)
    print(f"SS-BID: {len(single.patterns)} patterns, rank {len(single.singular_values)}, "
          f"condition {single.condition:.2f}")
    print("HS-BID cell     det   new IDs   computed  printed  condition")
    found = set()
    total = 0
    for name, printed in BID:
        cell = minimum_supercell_waves(model.points[list(indices(model, name))])
        target = CubicCell(model, cell)
        size = len(target.indices)
        group = [o for o in model.orbits if abs(round(np.linalg.det(o.cell))) == size
                 and any(all(i in target.local for i in key) for key in o.arms)]
        plan = conditioned_design(model, cell, group)
        found.update(o.indices for o in group)
        total += len(plan.patterns)
        print(f"{name:15} {size:3} {plan.matrix.shape[1]:8} {len(plan.patterns):10} "
              f"{printed:8} {plan.condition:10.1f}")
    if len(found) != len(model.orbits):
        raise AssertionError("incomplete hierarchy")
    print(f"HS-BID total {total} ({2*total} signs), printed {sum(n for _, n in BID)}")
    print("D -A L1 ranks, repeated 7 / repeated 8 / mixed 7:", rank_check(model))
    print("HS-LID triplet   det   IDs   computed  printed  condition")
    total = 0
    found.clear()
    for label, printed, _ in LID:
        key = indices(model, label)
        orbit = model.lookup[key]
        found.add(orbit.indices)
        plan = lone_design(model, key, fluorite_vectors)
        total += len(plan.patterns)
        print(f"{label:15} {plan.cell.shape[0]:3} {orbit.count:5} {len(plan.patterns):10} "
              f"{printed:8} {plan.condition:10.1f}")
    if len(found) != len(model.orbits):
        raise AssertionError("Table V does not cover all triplets")
    print(f"HS-LID total {total} ({4*total} stencil corners before reuse), "
          f"printed {sum(n for _, n, _ in LID)} ({sum(n for _, _, n in LID)} calculations)")
    print("G = Γ, D = Δ, minus = reciprocal negative. Counts assume one step and known F(0).")


if __name__ == "__main__":
    main()
