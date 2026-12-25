"""Cubic force-constant checks."""
import numpy as np

from irrephon.cubic import CubicMesh
from benchmarks.reproduce_prb import fluorite, rocksalt


def test_cubic_rocksalt():
    model = CubicMesh(rocksalt(), 2 * np.eye(3, dtype=int))
    from irrephon.cubic_design import bundled_design
    assert model.count == 33
    assert len(bundled_design(model).patterns) == 1


def test_cubic_fluorite():
    model = CubicMesh(fluorite(), 2*np.ones((3, 3), int)-4*np.eye(3, dtype=int))
    from benchmarks.reproduce_cubic import real_space_count, rank_check
    assert model.count == real_space_count(model.crystal, model.mesh) == 2589
    for seed in (1, 7, 123):
        assert rank_check(model, seed) == (364, 378, 378)
    assert len(model.orbits) == 20
    assert sum(len(o.arms) for o in model.orbits) == 32**2


def _direct_forces(model, tensors, target):
    """Independent contraction of expanded ordered tensors, without design matrices."""
    from irrephon.supercell import cells_in_supercell

    cells = cells_in_supercell(target.cell)
    local = target.local
    n = len(cells)
    phase = np.exp(-2j*np.pi * model.points[target.indices] @ cells.T)
    t = np.zeros((n, n, model.dim, model.dim, model.dim), complex)
    output = np.zeros((n, n), int)
    for (i, j, k), value in tensors.items():
        if i in local and j in local:
            t[local[i], local[j]] = value
            output[local[i], local[j]] = local[k]

    def force(u):
        amplitude = phase @ u.reshape(n, -1) / n
        w = np.einsum("ijabc,ia,jb->ijc", t, amplitude, amplitude, optimize=True)
        result = np.zeros_like(amplitude)
        np.add.at(result, output.ravel(), w.reshape(-1, model.dim))
        forces = -.5 * phase.T @ result
        if np.max(abs(forces.imag)) > 1e-10:
            raise AssertionError("nonreal force")
        return forces.real.reshape(target.shape)

    return force


def test_cubic_recovery():
    from irrephon.cubic_design import bundled_design, hierarchical_designs, fit_hierarchy, lone_design
    from benchmarks.reproduce_cubic import zirconia, LID, indices, fluorite_vectors

    model = zirconia()
    assert model.count == 2589
    x = np.random.default_rng(7).normal(size=model.count)
    tensors = dict(model.tensors(x))
    single = bundled_design(model)
    assert len(single.patterns) == 10
    response = single.measure(_direct_forces(model, tensors, single.cell), .01)
    np.testing.assert_allclose(single.fit(response)[0], x, atol=1e-8, rtol=0)
    designs = hierarchical_designs(model)
    assert len(designs) == 14
    assert sum(len(a.patterns) for a, _ in designs) == 55
    measurements = [a.measure(_direct_forces(model, tensors, a.cell), .01) for a, _ in designs]
    recovered, residuals = fit_hierarchy(model, designs, measurements)
    np.testing.assert_allclose(recovered, x, atol=1e-8, rtol=0)
    assert max(residuals) < 1e-8
    lone_count = 0
    for name, _, _ in LID:
        key = indices(model, name)
        plan = lone_design(model, key, fluorite_vectors)
        lone_count += len(plan.patterns)
        measured = plan.measure(_direct_forces(model, tensors, plan.cell), .01)
        recovered, residual = plan.fit(measured)
        expected = x[model.slices[model.lookup[key].indices]]
        np.testing.assert_allclose(recovered, expected, atol=1e-8, rtol=0, err_msg=name)
        assert residual < 1e-8
    assert lone_count == 850


def test_cubic_diamond_bonds():
    """Analytic forces from a cubic NN stretch on the two diamond sublattices."""
    from irrephon.structure import diamond
    from irrephon.cubic_design import bundled_design
    from irrephon.supercell import cells_in_supercell

    crystal = diamond()
    model = CubicMesh(crystal, 2*np.eye(3, dtype=int))
    design = bundled_design(model)
    cells = cells_in_supercell(model.mesh)
    lookup = {tuple(v): i for i, v in enumerate(cells)}
    bonds = np.vstack([np.zeros(3, int), -np.eye(3, dtype=int)])
    axes = (bonds + crystal.frac[1]) @ crystal.lattice.T
    axes /= np.linalg.norm(axes, axis=1)[:, None]

    def forces(u):
        f = np.zeros_like(u)
        for i, r in enumerate(cells):
            for offset, axis in zip(bonds, axes):
                j = lookup[tuple((r+offset) % 2)]
                stretch = (u[j, 1]-u[i, 0]) @ axis
                pull = axis * (2*stretch + .5*stretch**2)
                f[i, 0] += pull
                f[j, 1] -= pull
        return f + .007

    x, residual = design.fit(design.measure(forces, .01))
    assert residual < 1e-8 and np.linalg.norm(x) > .1
    test = bundled_design(model, seed=88)
    np.testing.assert_allclose(test.matrix @ x, test.measure(forces, .02), atol=1e-8)
    # The bond vectors give the Fourier tensor itself, including sign and factorial.
    for key, tensor in model.tensors(x):
        legs = []
        for i in key:
            phase = np.exp(2j*np.pi*bonds @ model.points[i])
            legs.append(np.hstack([-axes, phase[:, None]*axes]))
        expected = np.einsum("ia,ib,ic->abc", *legs)
        np.testing.assert_allclose(tensor, expected, atol=1e-8)


def test_cubic_boundaries():
    from irrephon.structure import Crystal
    from irrephon.cubic_design import bundled_design, CubicCell
    from benchmarks.reproduce_prb import graphene

    p1 = Crystal(np.array([[3, .1, .2], [0, 4, .3], [0, 0, 5]]),
                 ["Na", "Cl"], np.array([[0, 0, 0], [.21, .34, .43]]), np.ones(2))
    from benchmarks.reproduce_cubic import real_space_count
    nonpolar = CubicMesh(p1, np.diag([3, 1, 1]))
    assert nonpolar.count == real_space_count(p1, nonpolar.mesh)
    coefs = np.random.default_rng(8).normal(size=nonpolar.count)
    tensors = dict(nonpolar.tensors(coefs))
    for key, t in tensors.items():
        negative = tuple(nonpolar.negative[i] for i in key)
        np.testing.assert_allclose(t.conj(), tensors[negative], atol=1e-10)
    model = CubicMesh(p1, np.eye(3))
    assert model.count == 10  # symmetric cube of three optical coordinates
    plan = bundled_design(model)
    with np.testing.assert_raises(ValueError):
        plan.measure(lambda u: np.full_like(u, np.nan), .01)
    with np.testing.assert_raises(ValueError):
        CubicCell(model, np.eye(3)*2)
    with np.testing.assert_raises(ValueError):
        CubicMesh(rocksalt(), np.diag([1, 2, 3]))
    assert CubicMesh(graphene(), np.diag([3, 3, 1])).count == 121
    assert CubicMesh(graphene(), np.array([[2,-1,0],[1,1,0],[0,0,1]])).count == 12


if __name__ == "__main__":
    tests = [fn for name, fn in globals().items() if name.startswith("test_")]
    for test in tests:
        test()
    print("ok", len(tests))
