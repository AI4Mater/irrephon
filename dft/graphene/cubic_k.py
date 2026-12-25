"""HS-BID graphene Γ/K cubic measurement and Fu Table I comparison."""
import numpy as np

from irrephon.cubic import CubicMesh
from irrephon.cubic_design import CubicCell, CubicDesign, conditioned_design, fit_hierarchy
from .cubic_gamma import ROOT, STEPS, primitive_design
from .prepare_k_cell import SUPERCELL

LABELS = ("GGG E2g³", "KKK A1'³", "KKK A1'A2'²", "KKK A1'E'²", "KKK A1'E″²",
          "KKK E'³", "KKK E″²E'", "G-K B2g E'E″", "G-K E2g A1'E'", "G-K E2g A2'E'",
          "G-K E2g E'²", "G-K E2g E″²")
TABLE = np.array([425.751, 440.064, 11.138, 289.379, -53.543, -239.640, 24.732,
                  -41.699, -455.829, -50.356, 204.211, -32.416])


def partners():
    # Supplement Table II maps Cartesian amplitudes to mode coordinates.
    # Fu's axes in the archived cell are +y, -x, +z.
    rot = np.kron(np.eye(2), [[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    g = np.array([[0, 0, 1, 0, 0, -1], [0, 1, 0, 0, -1, 0],
                  [-1, 0, 0, 1, 0, 0]]) / np.sqrt(2)
    s = np.sqrt(2)
    k = np.array([[1, -1j, 0, -1, -1j, 0], [-1j, -1, 0, -1j, 1, 0],
                  [-1j, 1, 0, -1j, -1, 0], [1, 1j, 0, -1, 1j, 0],
                  [0, 0, 1j*s, 0, 0, 1j*s], [0, 0, s, 0, 0, -s]]) / 2
    return g @ rot, k @ rot


def projected(model, x):
    g, k = partners()
    tensors = dict(model.tensors(x))
    # Fu's direct lattice rows are b and a+b. K=(2/3,1/3) maps to (2/3,2/3).
    i = np.argmin(np.linalg.norm(model.points - [2/3, 2/3, 0], axis=1))
    j = model.negative[i]
    def block(key, a, b, c):
        return np.einsum("ijk,ai,bj,ck->abc", tensors[key], a.conj(), b.conj(), c.conj())
    return block((0,0,0), g,g,g), block((i,i,i), k,k,k), block((0,j,i), g,k.conj(),k)


def derivatives(model, x):
    g, k, m = projected(model, x)
    # Representatives of Eq. (24) and the four out-of-plane invariants.
    values = np.array([g[1,1,2], k[0,0,0], k[0,1,1], k[0,2,2], k[0,4,4],
                       k[2,2,3], k[2,4,5], m[0,2,4], m[1,0,2], m[1,1,3],
                       m[1,2,3], m[1,4,5]])
    if np.max(abs(values.imag)) > 1e-8:
        raise ValueError("complex Table I derivatives")
    return values.real


def designs():
    pilot = primitive_design()
    model = CubicMesh(pilot.cell.model.crystal, SUPERCELL)
    gamma = [model.lookup[(0,0,0)]]
    rest = [o for o in model.orbits if o.indices != (0,0,0)]
    if [o.count for o in model.orbits] != [1, 5, 6]:
        raise ValueError("unexpected graphene triplets")
    cell = CubicCell(model, np.eye(3, dtype=int))
    matrix = cell.design(pilot.patterns, gamma)
    first = CubicDesign(cell, pilot.patterns, matrix, np.linalg.svd(matrix, compute_uv=False))
    train = conditioned_design(model, SUPERCELL, rest, trials=256)
    if len(train.patterns) != 1:
        raise ValueError("expected one bundled K pattern")
    # Independent direction for validation. Both signs share the same equilibrium.
    rng = np.random.default_rng(8482)
    v = rng.normal(size=train.patterns.shape)
    v -= v.mean(axis=(1, 2), keepdims=True)
    v /= np.linalg.norm(v, axis=-1).max()
    patterns = np.concatenate([train.patterns, v])
    full = train.cell.design(patterns)
    stencil = CubicDesign(train.cell, patterns, full, np.linalg.svd(full, compute_uv=False))
    return model, [(first, gamma), (train, rest)], stencil


def prepare():
    from .prepare_k_cell import KPOINTS, INCAR
    from irrephon.cubic_io import write_cubic_inputs

    _, _, stencil = designs()
    root = ROOT/"k_cubic"
    write_cubic_inputs(stencil, root, STEPS)
    for path in root.glob("*/POSCAR"):
        path.with_name("INCAR").write_text(INCAR.replace("phonon FD K", "cubic K"))
        path.with_name("KPOINTS").write_text(KPOINTS)


def archived_checks(cell, coefficients):
    """Predict the earlier single-atom x and z even forces in their own site order."""
    import json
    from irrephon.fitting import supercell_crystal
    host = supercell_crystal(cell.model.crystal, cell.cell)
    jobs = json.loads((ROOT/"k_forces.json").read_text())["cells"]["k"]["jobs"]
    for axis, key in [(0, "x"), (2, "z")]:
        u = np.zeros(cell.shape)
        u[0, 0, axis] = 1.
        h = .01
        y = np.zeros((6, 3))
        for suffix, sign in (("p", 1), ("m", -1)):
            rows = np.array(jobs[key+suffix]["position_force"])
            target = host.cartesian + sign*h*u.reshape(6,3)
            delta = (target[:, None] - rows[None, :, :3]) @ np.linalg.inv(host.lattice.T)
            matches = np.linalg.norm((delta-np.rint(delta)) @ host.lattice.T, axis=-1) < 2e-5
            if not (np.all(matches.sum(0) == 1) and np.all(matches.sum(1) == 1)):
                raise ValueError("archived position mismatch")
            y += rows[matches.argmax(1), 3:]
        prediction = cell.design(u[None]) @ coefficients
        yield key, np.linalg.norm(y.ravel() - h*h*prediction)/np.linalg.norm(y)


def energy_checks(root, stencil, x):
    """Check odd total energies against the force-derived cubic contractions."""
    from irrephon.realspace import read_force_table
    _, f0 = read_force_table(root/"equilibrium"/"OUTCAR", 6)
    for i, u in enumerate(stencil.patterns):
        linear = -f0.ravel() @ u.ravel()
        odd = []
        for j, h in enumerate(STEPS):
            energies = []
            for sign in ("plus", "minus"):
                path = root/f"h{j:02d}_p{i:03d}_{sign}"/"OUTCAR"
                lines = path.read_text().splitlines()
                values = [float(line.split("=")[1].split()[0]) for line in lines
                          if "TOTEN" in line and "free" in line and "=" in line]
                if not values or not np.isfinite(values[-1]):
                    raise ValueError(f"missing or invalid TOTEN in {path}")
                energies.append(values[-1])
            odd.append(3*(energies[0]-energies[1]-2*h*linear)/h**3)
        intercept = np.polynomial.polynomial.polyfit(np.square(STEPS), odd, 1)[0]
        expected = -u.ravel() @ (stencil.matrix @ x).reshape(2, -1)[i]
        print(f"p{i:03d} cubic contraction, energies {intercept:.4f}, forces {expected:.4f} eV/Å³")


def analyze(root, weighted=False):
    from irrephon.cubic_io import read_cubic_responses, read_cubic_stencil
    from irrephon.cubic_design import check_residual
    model, plans, stencil = designs()
    gamma = read_cubic_responses(primitive_design(), ROOT/"gamma_cubic", weight_h4=weighted)
    data = read_cubic_stencil(stencil, root, weight_h4=weighted)
    if any(not np.array_equal(f.steps, STEPS) for f in (gamma, data)):
        raise ValueError("expected matching pilot amplitudes")
    size = int(np.prod(stencil.cell.shape))
    def solve(g, y):
        x, residuals = fit_hierarchy(model, plans, [g, y[:size]])
        return x, residuals[1]/np.linalg.norm(y[:size])

    x, train_error = solve(gamma.intercept, data.intercept)
    holdout = data.intercept[size:]
    prediction = stencil.matrix[size:] @ x
    error = np.linalg.norm(prediction-holdout)/np.linalg.norm(holdout)
    print(f"K step residual {data.residual/np.linalg.norm(data.responses):.4%}")
    print(f"K training error {train_error:.4%}, held-out error {error:.4%}")
    check_residual("held-out K response", holdout, prediction, 1)
    energy_checks(root, stencil, x)
    for key, delta in archived_checks(stencil.cell, x):
        print(f"Archived {key} at 0.01 Å, even-force error {delta:.4%}")
    steps = [derivatives(model, solve(g, y)[0])
             for g, y in zip(gamma.responses, data.responses, strict=True)]
    values = derivatives(model, x)
    print("eV/Å³                 0.02       0.04       0.06       limit        Fu       Δ")
    for name, row, value, ref in zip(LABELS, np.array(steps).T, values, TABLE, strict=True):
        print(f"{name:17s}" + "".join(f"{a:11.3f}" for a in (*row, value, ref, value-ref)))
    return values


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--weight-h4", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        analyze(ROOT/"k_cubic", args.weight_h4)
