"""Optional phono3py benchmark of LO–TO effects on widths, shifts and conductivity.

Synthetic rocksalt with nearest-neighbour springs, a radial cubic term, Born
charges and a dielectric constant. Requires the environment of
`check_self_energy`.
"""

import numpy as np

from .check_self_energy import reference
from .check_transport import components
from irrephon.harmonic.model import HarmonicModel
from irrephon.harmonic.nac import NAC_FACTOR_VASP
from irrephon.anharmonic.self_energy import SelfEnergy
from irrephon.symmetry.structure import Crystal
from tests.test_gruneisen import bond_interpolator, spring_pairs
from irrephon.anharmonic.transport import Transport

CHARGE = 1.1
DIELECTRIC = 2.3


def rocksalt():
    lattice = 2.82 * (np.ones((3, 3)) - np.eye(3))
    c = Crystal(lattice, ["Na", "Cl"], [[0, 0, 0], [0.5] * 3], [22.989769, 35.453])
    axis = np.vstack([np.eye(3), -np.eye(3)])
    cells = np.rint(np.linalg.solve(lattice, 2.82 * axis.T).T - 0.5).astype(int)
    transverse = np.eye(3) - axis[:, :, None] * axis[:, None, :]
    k = 2.6 * axis[:, :, None] * axis[:, None, :] + 0.35 * transverse
    cross = (0.8 * transverse)[:, :, :, None] * axis[:, None, None, :]
    g = -12 * np.einsum("bi,bj,bk->bijk", axis, axis, axis)
    return c, cells, k, g + cross + cross.transpose(0, 2, 3, 1) + cross.transpose(0, 3, 1, 2)


def engine(mesh):
    c, cells, k, g = rocksalt()
    s = 2 * np.eye(3, dtype=int)
    born = np.array([CHARGE, -CHARGE])[:, None, None] * np.eye(3)
    model = HarmonicModel.from_full(c, spring_pairs(cells, k), s, born, DIELECTRIC * np.eye(3))
    return SelfEnergy(bond_interpolator(c, s, cells, g), model, mesh)


def polar_reference(mesh):
    ph = reference(mesh, model=rocksalt)
    ph.nac_params = {
        "born": np.array([CHARGE, -CHARGE])[:, None, None] * np.eye(3),
        "dielectric": DIELECTRIC * np.eye(3),
        "factor": NAC_FACTOR_VASP,
        "method": "gonze",
    }
    ph.init_phph_interaction(average_degenerate_weights=True)
    return ph


def main():
    mesh = np.array([4, 4, 4])
    model = engine(mesh)
    ph = polar_reference(mesh)
    ph.sigmas = [0.35, None]
    grid = [0, 1, 6]
    result = ph.run_imag_self_energy(grid, [300.0], frequency_points_at_bands=True)
    shifts = ph.run_real_self_energy(grid, [300.0], frequency_points_at_bands=True, epsilons=[0.2])[1]
    for i, gp in enumerate(grid):
        q = ph.grid.addresses[gp] / mesh
        for k, sigma in enumerate(ph.sigmas):
            r = model.linewidth(q, 300.0, sigma=sigma)
            print(q, sigma, r.frequencies.round(4), "HWHM gap", np.max(abs(r.hwhm - result.gammas[k, 0, i])))
            np.testing.assert_allclose(r.hwhm, result.gammas[k, 0, i], rtol=2e-6, atol=1e-8)

        bubble = model.shifts(q, 300.0, epsilon=0.2).bubble
        print(q, "bubble gap", np.max(abs(bubble - shifts[0, 0, i])))
        np.testing.assert_allclose(bubble, shifts[0, 0, i], rtol=2e-6, atol=1e-8)

    axis = [1, 1, 0]
    ph.init_phph_interaction(nac_q_direction=axis, average_degenerate_weights=True)
    result = ph.run_imag_self_energy([0], [300.0], frequency_points_at_bands=True)
    for k, sigma in enumerate(ph.sigmas):
        r = model.linewidth(np.zeros(3), 300.0, sigma=sigma, q_direction=axis)
        gap = np.max(abs(r.hwhm - result.gammas[k, 0, 0]))
        print("directional Gamma", sigma, r.frequencies.round(4), "HWHM gap", gap)
        np.testing.assert_allclose(r.hwhm, result.gammas[k, 0, 0], rtol=2e-6, atol=1e-8)

    ph.init_phph_interaction(average_degenerate_weights=True)
    calc = Transport(model)
    temperatures = [300.0, 600.0]
    expected = []
    for options in (
        {"transport_type": "NJC23", "degenerate_intraband": "intra-set"},
        {},
        {"is_LBTE": True},
    ):
        ph.run_thermal_conductivity(
            **options, temperatures=temperatures, is_reducible_collision_matrix=True, is_kappa_star=False
        )
        ref = ph.thermal_conductivity
        expected.append((ref.kappa_intra if "transport_type" in options else ref.kappa).copy())
    for i, sigma in enumerate(ph.sigmas):
        for j, r in enumerate(calc.sweep(temperatures, sigma=sigma, lbte=True)):
            intra, population, coupled = [x[i, j] for x in expected]
            for name, x, target in (("RTA", r.rta, intra), ("LBTE minus RTA", r.kappa - r.rta, coupled - population)):
                gap = np.max(abs(components(x) - target))
                print(r.temperature, sigma, name, f"xx {x[0, 0]:.7f} reference {target[0]:.7f} gap {gap:.2e}")
                np.testing.assert_allclose(components(x), target, rtol=2e-5, atol=2e-5)


if __name__ == "__main__":
    main()
