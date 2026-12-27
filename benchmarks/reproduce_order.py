"""Dual graphene counts and synthetic force recovery with higher-order contamination."""

from math import factorial

import numpy as np

from irrephon.derivatives.order import OrderMesh, invariant_counts
from irrephon.derivatives.design import design_order
from .reproduce_prb import graphene


def bond_model(c, shifts, degree):
    """Energy per bond is stretch**N/N!, using the fixed reference direction."""
    from irrephon.symmetry.supercell import cells_in_supercell

    axes = (shifts + c.frac[1] - c.frac[0]) @ c.lattice.T
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    cache = {}

    def force(s, u):
        key = tuple(s.ravel())
        if key not in cache:
            cells = cells_in_supercell(s)
            size = len(cells)
            adj = np.rint(size * np.linalg.inv(s)).astype(int)
            lookup = {tuple(adj @ r % size): i for i, r in enumerate(cells)}
            cache[key] = np.array([[lookup[tuple(adj @ (r + t) % size)] for t in shifts] for r in cells])
        indices = cache[key]
        stretch = np.sum((u[indices, 1] - u[:, 0, None]) * axes, axis=2)
        pull = axes * stretch[:, :, None] ** (degree - 1) / factorial(degree - 1)
        f = np.zeros_like(u)
        f[:, 0] = pull.sum(axis=1)
        np.add.at(f[:, 1], indices, -pull)
        return f

    def tensor(points):
        legs = [np.hstack([-axes, np.exp(2j * np.pi * shifts @ q)[:, None] * axes]) for q in points]
        t = legs[0]
        for v in legs[1:]:
            t = t[..., None] * v.reshape(len(v), *([1] * (t.ndim - 1)), 6)
        return t.sum(axis=0)

    return force, tensor


def recover(degree, mesh, method):
    c = graphene()
    shifts = np.array([[0, 0, 0], [0, -1, 0], [-1, -1, 0]])
    model = OrderMesh(c, mesh, degree)
    plan = design_order(model, method)
    target, tensor = bond_model(c, shifts, degree)
    higher, _ = bond_model(c, shifts, degree + 2)
    lower, _ = bond_model(c, shifts, degree - 2)
    expected = model.project({o.indices: tensor(o.points) for o in model.orbits})

    def forces(s, u):
        return target(s, u) + 4 * higher(s, u) + 0.01 * lower(s, u)

    fit = plan.measure(forces, [0.015, 0.02, 0.025, 0.03, 0.035])
    error = np.max(abs(fit.coefficients - expected))
    print(
        f"N={degree} {method} rank {plan.rank}/{model.count} patterns {plan.pattern_count} "
        f"force calls {fit.evaluations} condition {plan.condition:.2f} "
        f"max coefficient error {error:.2e} RMS noise gain {np.sqrt(np.mean(fit.noise_gain**2)):.3e}"
    )
    np.testing.assert_allclose(fit.coefficients, expected, atol=1e-8, rtol=0)
    return fit


def main():
    k = np.array([[2, -1, 0], [1, 1, 0], [0, 0, 1]])
    two = np.diag([2, 2, 1])
    print("graphene    N=2, 3, 4, 5")
    for label, s in [
        ("primitive", np.eye(3)),
        ("K", k),
        ("2x2", two),
        ("3x3", np.diag([3, 3, 1])),
        ("2K", k @ two),
    ]:
        counts = invariant_counts(graphene(), s, 5)
        np.testing.assert_array_equal(counts, [OrderMesh(graphene(), s, n).count for n in range(2, 6)])
        print(f"{label:10}", counts)
    for degree in (4, 5):
        for method in ("SS-BID", "HS-BID", "LID"):
            recover(degree, two, method)


if __name__ == "__main__":
    main()
