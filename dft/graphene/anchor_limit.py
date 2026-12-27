"""Compare the acoustic-leg limit against the archived dilation benchmark."""

import csv

import numpy as np

from irrephon import OrderInterpolator, OrderMesh
from irrephon.harmonic.dynamical import dynamical_matrix
from irrephon.anharmonic.gruneisen import mode_derivatives

from .benchmark_3x3 import BASE, fit
from .gruneisen import response
from .packing_comparison import OUT


def area_vertex(interp, q, h, packing):
    """Two optical legs share the compensating momentum. Cartesian h is in cycles/Å."""
    crystal = interp.crystal

    def acoustic(k):
        dq = crystal.lattice.T @ k
        return interp.tensor([-q - dq / 2, q - dq / 2, dq], packing=packing).reshape(6, 6, 2, 3)

    total = np.zeros((6, 6), complex)
    for j, axis in enumerate(np.eye(3)[:2]):
        k = h * axis

        def vertex(v, component=j):
            phase = np.exp(2j * np.pi * (crystal.cartesian @ v))
            return acoustic(v)[:, :, :, component] @ phase

        total += (vertex(k) - vertex(-k)) / (8j * np.pi * h)
    return (total + total.conj().T) / 2


def main():
    rows = []
    for name, calc in [("SK", response()), ("3x3", fit(BASE))]:
        fc = calc.cubic
        c = fc.crystal
        grid = OrderMesh(c, fc.mesh, 3)
        data = {}
        for i, j in np.ndindex((len(grid.points),) * 2):
            last = grid.index[tuple((-grid.keys[i] - grid.keys[j]) % len(grid.points))]
            key = (i, j, last)
            data[key] = fc.tensor(grid.points[list(key)])
        obj = OrderInterpolator.from_tensors(grid, data)
        for point, q in [("Gamma", np.zeros(3)), ("K", np.array([1 / 3, 1 / 3, 0]))]:
            D = dynamical_matrix(c, calc.pairs, q)
            for packing in ("first", "mean", "weighted", "symmetric"):
                a = area_vertex(obj, q, 1e-5, packing)
                b = area_vertex(obj, q, 5e-6, packing)
                derivative = b * calc.weights[:, None] * calc.weights[None, :]
                gamma = mode_derivatives(D, derivative).gamma
                if point == "Gamma":
                    gamma = gamma[3:]
                delta = np.linalg.norm(a - b)
                diff = np.linalg.norm(b - calc.force_derivative(q))
                if packing == "weighted":
                    np.testing.assert_allclose(b, calc.force_derivative(q), atol=1e-6, rtol=0)
                print(name, point, packing, gamma.round(5))
                for j, value in enumerate(gamma):
                    rows.append(
                        {
                            "mesh": name,
                            "point": point,
                            "packing": packing,
                            "mode": j + 1,
                            "gamma": value,
                            "step_change": delta,
                            "moment_error": diff,
                        }
                    )
    with (OUT / "area_limit.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
