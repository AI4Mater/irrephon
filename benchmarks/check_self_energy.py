"""Optional independent phono3py benchmark on a synthetic silicon bond model."""

import numpy as np

from irrephon.anharmonic.self_energy import SelfEnergy
from irrephon.symmetry.structure import Crystal, diamond
from tests.test_gruneisen import bond_interpolator, spring_pairs


def silicon():
    si = diamond(5.43)
    c = Crystal(si.lattice, ["Si", "Si"], si.frac, [28.0855] * 2)
    cells = np.vstack([np.zeros(3, int), -np.eye(3, dtype=int)])
    v = (cells + c.frac[1]) @ c.lattice.T
    v /= np.linalg.norm(v, axis=1)[:, None]
    phi2 = 1.2 * np.eye(3) + 7.5 * v[:, :, None] * v[:, None, :]
    phi3 = -35 * np.einsum("bi,bj,bk->bijk", v, v, v)
    return c, cells, phi2, phi3


def engine(mesh, *, model=silicon):
    c, cells, k, g = model()
    return SelfEnergy(bond_interpolator(c, 2 * np.eye(3), cells, g), spring_pairs(cells, k), mesh)


def reference(mesh, *, model=silicon):
    from phono3py import Phono3py
    from phonopy.structure.atoms import PhonopyAtoms

    c, cells, k, g = model()
    atoms = PhonopyAtoms(symbols=c.species, cell=c.lattice.T, scaled_positions=c.frac, masses=c.masses)
    ph = Phono3py(
        atoms,
        [2] * 3,
        primitive_matrix=np.eye(3),
        is_mesh_symmetry=False,
        make_r0_average=False,
        cutoff_frequency=1e-4,
        frequency_factor_to_THz=15.633302,
    )
    # Measured from the first atom, so that its copies have integer coordinates.
    frac = ph.supercell.scaled_positions * 2 - c.frac[0]
    n = len(frac)
    fc2 = np.zeros((n, n, 3, 3))
    fc3 = np.zeros((n, n, n, 3, 3, 3))
    for i, r in enumerate(frac):
        if not np.allclose(r, np.rint(r)):
            continue
        for t, h, v in zip(cells, k, g):
            diff = frac - (r + t + c.frac[1] - c.frac[0])
            (j,) = np.flatnonzero(np.linalg.norm(diff - 2 * np.rint(diff / 2), axis=1) < 1e-7)
            for a, s in ((i, -1), (j, 1)):
                for b, u in ((i, -1), (j, 1)):
                    fc2[a, b] += s * u * h
                    fc3[a, b, j] += s * u * v
                    fc3[a, b, i] -= s * u * v
    if np.count_nonzero(fc2.any(axis=(1, 2, 3))) != n:
        raise RuntimeError("an atom of the reference model has no bond")
    ph.fc2 = fc2
    ph.fc3 = fc3
    ph.mesh_numbers = mesh
    ph.init_phph_interaction(average_degenerate_weights=True)
    return ph


def main():
    mesh = np.array([5, 5, 5])
    ph = reference(mesh)
    model = engine(mesh)
    grid = [0, 1, 7]
    temps = [0.0, 300.0]
    ph.sigmas = [0.35, None]
    result = ph.run_imag_self_energy(grid, temps, frequency_points_at_bands=True)
    shifts = ph.run_real_self_energy(grid, temps, frequency_points_at_bands=True, epsilons=[0.2])[1]
    errors = np.zeros(3)
    for i, gp in enumerate(grid):
        q = ph.grid.addresses[gp] / mesh
        for j, temp in enumerate(temps):
            for k, sigma in enumerate(ph.sigmas):
                r = model.linewidth(q, temp, sigma=sigma)
                ref = result.gammas[k, j, i]
                errors[k] = max(errors[k], np.max(abs(r.hwhm - ref)))
                np.testing.assert_allclose(r.hwhm, ref, rtol=2e-6, atol=1e-9)
            calculated = model.shifts(q, temp, epsilon=0.2)
            errors[2] = max(errors[2], np.max(abs(calculated.bubble - shifts[0, j, i])))
            np.testing.assert_allclose(calculated.bubble, shifts[0, j, i], rtol=2e-6, atol=1e-9)
    print("Synthetic silicon, 5x5x5, 3 points, 6 branches, 0 and 300 K")
    for name, error in zip(["Gaussian HWHM", "Tetrahedron HWHM", "Bubble shift"], errors):
        print(f"{name} max absolute difference {error:.3e} THz")


if __name__ == "__main__":
    main()
