"""Independent energy polynomial and force check of the Γ/K measurement."""
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from irrephon.cubic_io import read_cubic_stencil, write_cubic_inputs
from irrephon.fitting import supercell_crystal
from irrephon.realspace import outcar_header
from irrephon.structure import Crystal
from .cubic_k import designs, derivatives, TABLE, STEPS, fit_hierarchy, ROOT


def energy(u, cell, d):
    # Per primitive cell. Eq. (24) plus the four explicit z-containing terms.
    from irrephon.supercell import cells_in_supercell
    cells = cells_in_supercell(cell.cell)
    # Map archive translations i*a+j*b back to Fu coordinates (j-i, i).
    phase = np.exp(-2j*np.pi*(2*cells[:, 1]-cells[:, 0])/3)
    g1, g2 = u.mean(axis=0)
    b, x, y = (g1-g2)[[2, 0, 1]] * np.array([1, -1, -1])/np.sqrt(2)
    X, Y, Z, U, V, W = phase @ u.reshape(3, 6)/3
    a = (Y-V+1j*(X+U))/2
    c = (X-U-1j*(Y+V))/2
    p = (U-X-1j*(Y+V))/2
    q = (Y-V-1j*(X+U))/2
    r, s = 1j*(Z+W)/np.sqrt(2), (Z-W)/np.sqrt(2)
    terms = [(3*x*x*y-y**3)/6, a**3/3, a*c*c, a*(p*p+q*q), a*(r*r+s*s),
             (3*p*p*q-q**3)/3, 2*p*r*s+q*(r*r-s*s),
             2*b*(p.conj()*r+q.conj()*s), 2*a*(x*p.conj()+y*q.conj()),
             2*c*(x*q.conj()-y*p.conj()), 2*x*p.conj()*q+y*(abs(p)**2-abs(q)**2),
             2*x*r.conj()*s+y*(abs(r)**2-abs(s)**2)]
    return np.dot(d, np.real(terms))


def polynomial_matrix(u, cell):
    """Differentiate the supercell energy by exact cubic polarization."""
    def v(t):
        return energy(t, cell, np.eye(12))

    axes = np.eye(18).reshape(18, 3, 2, 3)
    return -3*np.array([v(u+e)-v(u-e)-2*v(e) for e in axes])


def audit_sign(model, stencil, values):
    """Fit each pattern separately with the energy expression, including Γ."""
    from .cubic_k import archived_checks
    data = read_cubic_stencil(stencil, ROOT/"k_cubic")
    conversion = np.column_stack([derivatives(model, axis) for axis in np.eye(12)])
    flipped = values.copy()
    flipped[9] *= -1
    table_flip = TABLE.copy()
    table_flip[9] *= -1
    for label, coeff in (("fit", values), ("opposite sign", flipped), ("Table I", TABLE),
                         ("Table I opposite sign", table_flip)):
        x = np.linalg.solve(conversion, coeff)
        print(label, "archived even-force errors", ", ".join(
            f"{key}: {err:.3%}" for key, err in archived_checks(stencil.cell, x)))
    for i, (u, y) in enumerate(zip(stencil.patterns, data.intercept.reshape(2, 18))):
        matrix = polynomial_matrix(u, stencil.cell)
        fit, _, rank, _ = np.linalg.lstsq(matrix, y, rcond=None)
        if rank != 12:
            raise ValueError("incomplete polynomial fit")
        print(f"p{i:03d} independent Eq. (24) A2' coefficient {fit[9]:.3f} eV/Å³")
        # Residualize against all other polynomials to isolate the A2' term.
        other = np.delete(matrix, 9, axis=1)
        col = matrix[:, 9]
        w = col - other @ np.linalg.lstsq(other, col, rcond=None)[0]
        w /= w @ col
        np.testing.assert_allclose(w @ matrix, np.eye(12)[9], atol=1e-10)
        print("Isolated A2' by amplitude", (data.responses[:, i*18:(i+1)*18] @ w).round(3),
              "intercept", round(w @ y, 3))
        for sign in (1, -1):
            adjusted = y - sign*abs(values[9])*col
            nuisance = np.linalg.lstsq(other, adjusted, rcond=None)[0]
            print(f"sign {sign:+d}, refit other 11: "
                  f"{np.linalg.norm(adjusted-other @ nuisance)/np.linalg.norm(y):.4%}")
        for label, coeff in (("as fitted", values), ("A2' sign reversed", flipped)):
            print(label, f"{np.linalg.norm(matrix @ coeff-y)/np.linalg.norm(y):.4%}")


def main():
    model, plans, stencil = designs()
    assert np.allclose(model.points[2], [2/3, 2/3, 0])
    d = TABLE.copy()
    def response(u):
        return polynomial_matrix(u, stencil.cell) @ d

    # Uniform translation of each primitive-cell pattern reproduces the Γ measurement.
    gamma = response(np.tile(plans[0][0].patterns[0], (3,1,1)))[:6]
    train, test = map(response, stencil.patterns)
    x, _ = fit_hierarchy(model, plans, [gamma, train])
    np.testing.assert_allclose(derivatives(model, x), d, atol=1e-7, rtol=0)
    np.testing.assert_allclose(stencil.matrix[18:] @ x, test, atol=1e-7, rtol=0)
    print("Table I polynomial recovery", max(abs(derivatives(model, x)-d)))
    print("K pattern condition", plans[1][0].condition)
    # Reconstruct actual displacements from POSCARs. Add a harmonic term,
    # a constant force and an h⁴ bias before rounding to OUTCAR precision.
    host = supercell_crystal(model.crystal, model.mesh)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)/"stencil"
        write_cubic_inputs(stencil, root, STEPS)
        for path in root.glob("*/POSCAR"):
            crystal = Crystal.from_poscar(path)
            delta = crystal.frac-host.frac
            u = ((delta-np.rint(delta)) @ host.lattice.T).reshape(stencil.cell.shape)
            force = .5*response(u) - 20*u.ravel() + 100*u.ravel()**4 + .0002
            rows = np.c_[crystal.cartesian, force.reshape(-1, 3)]
            np.savetxt(path.with_name("OUTCAR"), rows, fmt=["%.5f"]*3+["%.6f"]*3,
                       header=outcar_header(crystal.lattice) + "POSITION TOTAL-FORCE\n --------", footer="Elapsed time (sec): 1", comments="")
        intercept = read_cubic_stencil(stencil, root).intercept
        recovered, _ = fit_hierarchy(model, plans, [gamma, intercept[:18]])
        error = max(abs(derivatives(model, recovered)-d))
        print("Rounded synthetic OUTCAR maximum derivative error", error)
        assert error < .05
        assert np.linalg.norm(stencil.matrix[18:] @ recovered-intercept[18:])/np.linalg.norm(test) < .001


if __name__ == "__main__":
    main()
    if (ROOT/"k_cubic/h02_p001_plus/OUTCAR").exists():
        from .cubic_k import analyze
        model, _, stencil = designs()
        audit_sign(model, stencil, analyze(ROOT/"k_cubic"))
