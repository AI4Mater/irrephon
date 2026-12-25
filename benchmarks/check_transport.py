"""Full-mesh silicon bond benchmarks against phono3py."""

from copy import copy

import numpy as np

from .check_self_energy import engine, reference, silicon
from irrephon.transport import Transport


def radial():
    """Add the transverse cubic derivatives of a central potential."""
    c, cells, k, g = silicon()
    v = (cells + c.frac[1] - c.frac[0]) @ c.lattice.T
    length = np.linalg.norm(v, axis=1)
    axis = v / length[:, None]
    transverse = np.eye(3) - axis[:, :, None] * axis[:, None, :]
    cross = (7.5 / length)[:, None, None, None] * transverse[:, :, :, None] * axis[:, None, None, :]
    return c, cells, k, g + cross + cross.transpose(0, 2, 3, 1) + cross.transpose(0, 3, 1, 2)


def components(a):
    return a[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]


def compare(model, boundary, temperatures, size=5):
    mesh = np.array([size] * 3)
    ph = reference(mesh, model=model)
    ph.sigmas = [0.35, None]
    expected = []
    calc = Transport(engine(mesh, model=model))
    speeds = []
    for options in (
        {"transport_type": "NJC23", "degenerate_intraband": "intra-set"},
        {},
        {"is_LBTE": True},
    ):
        ph.run_thermal_conductivity(
            **options,
            temperatures=temperatures,
            is_reducible_collision_matrix=True,
            is_kappa_star=False,
            boundary_mfp=boundary,
        )
        ref = ph.thermal_conductivity
        expected.append((ref.kappa_intra if "transport_type" in options else ref.kappa).copy())
        if boundary is not None:
            # Reproduce phono3py's directional boundary rates separately.
            indices = np.ravel_multi_index((np.rint(ref.qpoints * mesh).astype(int) % mesh).T, mesh)
            speed = np.empty_like(calc.speeds)
            speed[indices] = np.linalg.norm(ref.group_velocities, axis=-1) * 100
            speeds.append(speed)
    if boundary is not None:
        np.testing.assert_allclose(speeds[1], speeds[2], atol=1e-6)
        print("Boundary comparison using phono3py speeds for each solver", flush=True)
        directional = copy(calc)
        directional.speeds = speeds[0]
        population_calc = copy(calc)
        population_calc.speeds = speeds[1]
    for i, sigma in enumerate(ph.sigmas):
        for j, t in enumerate(temperatures):
            result = calc.solve(t, sigma=sigma, boundary_mfp_um=boundary, lbte=True)
            rta = result.rta
            if boundary is not None:
                print(f"Native RMS speeds RTA {rta[0, 0]:.7f} LBTE {result.kappa[0, 0]:.7f}", flush=True)
                result = population_calc.solve(t, sigma=sigma, boundary_mfp_um=boundary, lbte=True)
                rta = directional.solve(t, sigma=sigma, boundary_mfp_um=boundary).rta
            print(model.__name__, size, boundary, t, sigma, flush=True)
            intra, population, coupled = [x[i, j] for x in expected]
            # The degenerate current omitted in the population solver cancels
            # in LBTE minus RTA because collision rows are multiplet averaged.
            delta = coupled - population
            for name, x, target in (
                ("intraband RTA", rta, intra),
                ("LBTE minus RTA", result.kappa - result.rta, delta),
            ):
                error = np.max(abs(components(x) - target))
                print(
                    f"{name} xx {x[0, 0]:.7f} reference {target[0]:.7f} max tensor gap {error:.3e}",
                    flush=True,
                )
                np.testing.assert_allclose(components(x), target, atol=4e-6, rtol=5e-6)


if __name__ == "__main__":
    compare(radial, None, [300.0], size=4)
    compare(radial, None, [300.0, 600.0])
    compare(silicon, 0.1, [300.0])
