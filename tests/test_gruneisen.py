"""Third-order interpolation and analytic strain benchmarks, no DFT required."""
import unittest
from itertools import permutations

import numpy as np

from benchmarks.reproduce_prb import graphene
from irrephon.derivatives.interpolate import OrderInterpolator
from irrephon.derivatives.order import OrderMesh
from irrephon.symmetry.structure import diamond

K_CELL = np.array([[2,-1,0], [1,1,0], [0,0,1]])
Q = np.array([[.137,-.221,.04], [.311,.08,.12], [-.448,.141,-.16]])


class FourierTests(unittest.TestCase):
    def test_primitive_shear(self):
        from irrephon.symmetry.structure import Crystal
        c = graphene()
        # No site wrapping, hence no additional cell-phase transformation.
        U = np.array([[1,0,0], [2,1,0], [0,0,1]])
        inv = np.linalg.inv(U)
        other = Crystal(c.lattice @ U, c.species, c.frac @ inv.T, c.masses)
        np.testing.assert_allclose(other.cartesian, c.cartesian, atol=1e-12)
        model = OrderMesh(c, K_CELL, 3)
        changed = OrderMesh(other, inv @ K_CELL, 3)
        x = np.random.default_rng(8).normal(size=model.count)
        original = OrderInterpolator(model, x)
        indices = [changed.index[tuple(row % 3)] for row in model.keys @ U]
        blocks = {tuple(indices[i] for i in key): t for key, t in model.tensors(x)}
        transformed = OrderInterpolator.from_tensors(changed, blocks)
        for packing in ("first", "weighted"):
            np.testing.assert_allclose(original.tensor(Q, packing=packing),
                                       transformed.tensor(Q @ U, packing=packing), atol=1e-11)

    def test_mesh_and_permutations(self):
        for crystal, mesh in [(graphene(), K_CELL), (diamond(), 2*np.eye(3))]:
            model = OrderMesh(crystal, mesh, 3)
            x = np.random.default_rng(21).normal(size=model.count)
            interp = OrderInterpolator(model, x)
            for key, tensor in model.tensors(x):
                q = model.points[list(key)]
                np.testing.assert_allclose(interp.tensor(q, packing="first"), tensor, atol=1e-10)
                np.testing.assert_allclose(interp.tensor(q, packing="weighted"), tensor, atol=1e-10)
            ref = interp.tensor(Q, packing="weighted")
            for order in permutations(range(3)):
                np.testing.assert_allclose(interp.tensor(Q[list(order)], packing="weighted"), ref.transpose(order), atol=1e-10)
            np.testing.assert_allclose(interp.tensor(-Q, packing="weighted"), ref.conj(), atol=1e-10)
            np.testing.assert_allclose(interp.tensor(Q+np.eye(3), packing="weighted"), ref, atol=1e-10)
            with self.assertRaisesRegex(ValueError, "momentum"):
                interp.tensor(Q+.01)

    def test_off_mesh_acoustic_limit(self):
        model = OrderMesh(graphene(), K_CELL, 3)
        interp = OrderInterpolator(model, np.random.default_rng(42).normal(size=12))
        triplet = np.array([Q[0], -Q[0], np.zeros(3)])
        for i in range(3):
            tensor = interp.tensor(np.roll(triplet, i, axis=0), packing="weighted")
            axis = (2+i) % 3
            summed = np.moveaxis(tensor, axis, -1).reshape(6,6,2,3).sum(axis=2)
            np.testing.assert_allclose(summed, 0., atol=1e-11)
        # Example (28) has three tied same-site images and one unlike image.
        np.testing.assert_array_equal(interp.counts.reshape(2,3,2)[0], [[1,1],[3,1],[3,1]])

    def test_diamond_bond_phases(self):
        crystal = diamond()
        model = OrderMesh(crystal, 2*np.eye(3), 3)
        bonds = np.vstack([np.zeros(3), -np.eye(3)])
        axes = (bonds + crystal.frac[1]) @ crystal.lattice.T
        axes /= np.linalg.norm(axes, axis=1)[:, None]

        def exact(q):
            legs = [np.hstack([-axes, np.exp(2j*np.pi*bonds@p)[:,None]*axes]) for p in q]
            return np.einsum("ia,ib,ic->abc", *legs)

        blocks = {key: exact(model.points[list(key)]) for key in model.ordered_keys()}
        interp = OrderInterpolator.from_tensors(model, blocks)
        np.testing.assert_allclose(interp.tensor(Q, packing="weighted"), exact(Q), atol=1e-11)
        blocks[(0,0,0)][0,0,0] += 1
        with self.assertRaisesRegex(ValueError, "acoustic"):
            OrderInterpolator.from_tensors(model, blocks)
        blocks.pop(next(iter(blocks)))
        with self.assertRaises(ValueError):
            OrderInterpolator.from_tensors(model, blocks)


class StrainTests(unittest.TestCase):
    def test_degenerate_and_zero(self):
        from irrephon.anharmonic.gruneisen import mode_derivatives
        D = np.diag([0., 2., 2.])
        slope = np.array([[0,0,0], [0,0,1j], [0,-1j,0]])
        result = mode_derivatives(D, slope)
        self.assertTrue(np.isnan(result.gamma[0]))
        np.testing.assert_allclose(result.gamma[1:], [.25, -.25])
        U = result.eigenvectors
        np.testing.assert_allclose(U.conj().T @ slope @ U, np.diag(result.slopes), atol=1e-12)

    def test_bulk_normalization(self):
        from irrephon.anharmonic.gruneisen import StrainResponse
        from irrephon.harmonic.dynamical import dynamical_matrix
        from irrephon.symmetry.structure import Crystal
        # Diamond geometry, unequal masses. d(log r)/d(log V) = 1/3.
        c = diamond()
        c = Crystal(c.lattice, ["Zn", "S"], c.frac, [65.38, 32.06])
        bonds = np.vstack([np.zeros(3, int), -np.eye(3, dtype=int)])
        vectors = (bonds+c.frac[1]-c.frac[0]) @ c.lattice.T
        length = np.linalg.norm(vectors[0])
        directions = vectors/length
        third = np.einsum("ai,aj,ak->aijk", directions, directions, directions)
        interp = bond_interpolator(c, 2*np.eye(3), bonds, third)

        def pairs(s):
            change = length*np.expm1(s/3)
            return spring_pairs(bonds, 4*np.eye(3)+change*directions[:,:,None]*directions[:,None,:])

        h = 1e-5
        response = StrainResponse(interp, pairs(0))
        plus, minus = [dynamical_matrix(c, pairs(s), Q[0]) for s in (h,-h)]
        np.testing.assert_allclose(response.derivative(Q[0]), (plus-minus)/(2*h), atol=1e-9)

    def test_graphene_from_nonlinear_forces(self):
        from irrephon.anharmonic.gruneisen import StrainResponse
        from irrephon.derivatives.design import design_order
        from irrephon.harmonic.dynamical import dynamical_matrix
        from irrephon.symmetry.supercell import cells_in_supercell
        c, pairs, exact = graphene_springs()
        model = OrderMesh(c, exact.mesh, 3)
        plan = design_order(model, "SS-BID", extra_patterns=2)
        cells = cells_in_supercell(model.mesh)
        indices = {tuple(cell): i for i, cell in enumerate(cells)}
        edges = []
        for shift in np.array([[0,0,0], [0,-1,0], [-1,-1,0]]):
            bond = c.lattice @ (shift+c.frac[1]-c.frac[0])
            for i, cell in enumerate(cells):
                edges.append((i, indices[tuple((cell+shift) % [3,3,1])], bond))

        def nonlinear(u):
            forces = np.zeros_like(u)
            for i, j, bond in edges:
                v = bond+u[j,1]-u[i,0]
                r = np.linalg.norm(v)
                delta = r-np.linalg.norm(bond)
                pull = (2+15*delta-23*delta**2)*v/r
                forces[i,0] += pull
                forces[j,1] -= pull
            return forces

        fit = plan.measure(lambda _, u: nonlinear(u), [.0005, .001, .0015], select=False)
        self.assertEqual(len(fit.coefficients), 121)
        self.assertLess(fit.residual, 1e-6)
        cubic = OrderInterpolator(model, fit.coefficients)
        for packing in ("first", "weighted"):
            np.testing.assert_allclose(cubic.tensor(Q, packing=packing), exact.tensor(Q, packing=packing), atol=1e-6, rtol=0)
        result = StrainResponse(cubic, pairs(0), dimensions=2)
        h = 1e-5
        errors = []
        for q in ([.09,.17,0], [.25,.05,0], [.18,.33,0]):
            plus, minus = [np.linalg.eigvalsh(dynamical_matrix(c, pairs(s), q)) for s in (h,-h)]
            direct = -np.log(plus/minus)/(4*h)
            errors.extend(abs(result.modes(q).gamma-direct))
        self.assertLess(max(errors), 1e-6)

    def test_graphene_strain(self):
        from irrephon.anharmonic.gruneisen import StrainResponse
        from irrephon.harmonic.dynamical import dynamical_matrix
        crystal, pairs, interp = graphene_springs()
        response = StrainResponse(interp, pairs(0), dimensions=2, relax=True)
        np.testing.assert_allclose(response.internal, 0., atol=1e-12)
        h = 1e-5
        for q in (Q[0], [0,0,0], [1/3,1/3,0]):
            # s = log(A/A0), so each in-plane axis scales by exp(s/2).
            plus, minus = [dynamical_matrix(crystal, pairs(s), q) for s in (h,-h)]
            direct = (plus-minus)/(2*h)
            np.testing.assert_allclose(response.derivative(q), direct, atol=1e-8)
            if np.array_equal(q, Q[0]):
                numerical = -(np.log(np.linalg.eigvalsh(plus))-np.log(np.linalg.eigvalsh(minus)))/(4*h)
                np.testing.assert_allclose(response.modes(q).gamma, numerical, atol=1e-8)


def spring_pairs(bonds, hessians):
    from irrephon.harmonic.dynamical import Pair
    pairs = []
    for cell, H in zip(bonds, hessians, strict=True):
        pairs.extend([Pair(0, 1, cell, -H), Pair(1, 0, -cell, -H),
                      Pair(0, 0, np.zeros(3), H), Pair(1, 1, np.zeros(3), H)])
    return pairs


def bond_interpolator(crystal, mesh, bonds, cubic):
    """Transform independent relative-displacement derivatives onto the mesh."""
    model = OrderMesh(crystal, mesh, 3)
    legs = [np.concatenate([-np.broadcast_to(np.eye(3), (len(bonds),3,3)),
                            np.exp(2j*np.pi*bonds@p)[:,None,None]*np.eye(3)], axis=2)
            for p in model.points]
    blocks = {key: np.einsum("bijk,bia,bjd,bke->ade", cubic, *(legs[i] for i in key),
                             optimize=True) for key in model.ordered_keys()}
    return OrderInterpolator.from_tensors(model, blocks)


def graphene_springs():
    """Nearest-neighbor radial potential with balanced nonzero tension."""
    c = graphene()
    bonds = np.array([[0,0,0], [0,-1,0], [-1,-1,0]])
    vectors = (bonds+c.frac[1]-c.frac[0]) @ c.lattice.T
    length = np.linalg.norm(vectors[0])
    n = vectors/length
    axial = n[:,:,None]*n[:,None,:]
    transverse = np.eye(3)-axial
    tension, k2, k3 = 2., 15., -46.

    def pairs(s):
        r = length*np.exp(s/2)
        dr = r-length
        radial = k2+k3*dr
        tangential = (tension+k2*dr+.5*k3*dr**2)/r
        return spring_pairs(bonds, radial*axial+tangential*transverse)

    third = k3*axial[:,:,:,None]*n[:,None,None,:]
    cross = (k2-tension/length)/length*transverse[:,:,:,None]*n[:,None,None,:]
    third += cross + cross.swapaxes(1,3) + cross.swapaxes(2,3)
    return c, pairs, bond_interpolator(c, np.diag([3,3,1]), bonds, third)


class AdditionalChecks(unittest.TestCase):
    def test_nonsymmorphic_covariance(self):
        from irrephon.symmetry.mechanical import mechanical_matrix
        from irrephon.symmetry.operations import space_group_operations

        from .test_phonons import _wurtzite
        c = _wurtzite()
        model = OrderMesh(c, np.diag([1,1,2]), 3)
        interp = OrderInterpolator(model, np.random.default_rng(15).normal(size=model.count))
        ref = interp.tensor(Q, packing="weighted")
        for op in space_group_operations(c):
            image = Q @ np.linalg.inv(op.rotation)
            mats = [mechanical_matrix(c, op, q, translation_phase="cell").conj() for q in image]
            expected = np.einsum("ai,bj,ck,ijk->abc", *mats, ref, optimize=True)
            np.testing.assert_allclose(interp.tensor(image, packing="weighted"), expected, atol=1e-10)

    def test_strain_translation_repair(self):
        from irrephon.anharmonic.gruneisen import StrainResponse
        from irrephon.symmetry.mechanical import mechanical_matrix
        from irrephon.symmetry.operations import space_group_operations

        from .test_phonons import _wurtzite
        c = _wurtzite()
        model = OrderMesh(c, np.diag([1,1,2]), 3)
        cubic = OrderInterpolator(model, np.random.default_rng(1).normal(size=model.count))
        with self.assertWarnsRegex(RuntimeWarning, "acoustic"):
            default = StrainResponse(cubic, [])
        for point in (Q[0], np.zeros(3)):
            raw = default.force_derivative(point, raw=True)
            np.testing.assert_allclose(default.force_derivative(point),
                                       (raw+raw.conj().T)/2, atol=1e-12)
        with self.assertWarnsRegex(RuntimeWarning, "acoustic"):
            result = StrainResponse(cubic, [], repair_asr=True)
        T = np.tile(np.eye(3), (4,1))
        optical = np.linalg.qr(T/result.weights[:,None], mode="complete")[0][:,3:]
        delta = result.derivative(np.zeros(3)) - default.derivative(np.zeros(3))
        self.assertGreater(np.linalg.norm(delta), 1e-5)
        np.testing.assert_allclose(optical.T @ delta @ optical, 0., atol=1e-12)
        H = result.force_derivative(np.zeros(3))
        np.testing.assert_allclose(H @ T, 0., atol=1e-11)
        q = Q[0]
        for op in space_group_operations(c):
            U = mechanical_matrix(c, op, q)
            np.testing.assert_allclose(result.derivative(op.rotation.T@q),
                                       U.conj().T @ result.derivative(q) @ U, atol=1e-10)

    def test_symmetry_cancelled_affine_drive(self):
        import warnings

        from irrephon.anharmonic.gruneisen import StrainResponse
        from irrephon.harmonic.dynamical import Pair
        _, pairs, cubic = graphene_springs()
        skew = np.array([[0.,-1,0],[1,0,0],[0,0,0]])
        noise = [Pair(0, 0, np.array([s,0,0]), s*1e-9*skew) for s in (-1,1)]
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = StrainResponse(cubic, pairs(0)+noise, dimensions=2, relax=True)
        # The ratio remains large even though the absolute motion is negligible.
        self.assertGreater(result.affine_imbalance, .6)
        np.testing.assert_allclose(result.internal, 0., atol=1e-9)

    def test_affine_force_projection(self):
        from irrephon.anharmonic.gruneisen import StrainResponse
        from irrephon.harmonic.dynamical import Pair
        from irrephon.symmetry.structure import Crystal
        c = Crystal(np.diag([2.,5.,6.]), ["A","B"], [[0,0,0],[.4,0,0]], [2.,5.])
        bonds = np.array([[0,0,0]])
        interp = bond_interpolator(c, np.eye(3), bonds, np.zeros((1,3,3,3)))
        pairs = spring_pairs(bonds, [np.eye(3)])
        # Reciprocal antisymmetric pair, zero stiffness at Γ but finite first moment.
        skew = np.array([[0,-1,0],[1,0,0],[0,0,0]])
        def response(scale):
            extra = [Pair(0, 0, np.array([s,0,0]), s*scale*skew) for s in (-1,1)]
            return StrainResponse(interp, pairs+extra, relax=True)
        with self.assertWarnsRegex(RuntimeWarning, "unbalanced affine"):
            result = response(.01)
        self.assertAlmostEqual(result.affine_imbalance, .04/np.sqrt(2*(2*.8**2+.04**2)))
        np.testing.assert_allclose(result.internal[1]-result.internal[0], [-.8/3,.02/3,0], atol=1e-12)
        with self.assertRaisesRegex(ValueError, "unbalanced affine"):
            response(.2)

    def test_three_body_relaxed_strain(self):
        from irrephon.anharmonic.gruneisen import StrainResponse
        from irrephon.harmonic.dynamical import Pair, dynamical_matrix
        from irrephon.symmetry.structure import Crystal
        c = Crystal([[2.,.3,.2],[0,5.,.1],[0,0,6.]], ["A","B"],
                    [[0,0,0],[.4,.08,.03]], [2.,5.])
        # Two bonds from A to distinct B sites. The angular energy is
        # (r1.r2 - r10.r20)^2 / 2 in addition to quadratic vector springs.
        cells = np.array([[0,0,0],[0,0,0],[-1,0,0]])
        sites = [0,1,1]
        r = (cells[1:]+c.frac[1]) @ c.lattice.T
        B = np.kron([[-1,1,0],[-1,0,1]], np.eye(3))
        J = np.kron([[0,1],[1,0]], np.eye(3))
        K = np.diag(np.repeat([3.,7.],3))
        g = J @ r.ravel()
        third = np.einsum("i,jk->ijk", B.T@g, B.T@J@B)
        third = third + third.transpose(1,2,0) + third.transpose(2,0,1)
        model = OrderMesh(c, np.diag([3,1,1]), 3)
        def leg(q):
            phase = np.exp(2j*np.pi*cells@q)
            return np.kron(phase[:,None]*np.eye(2)[sites], np.eye(3))
        blocks = {key: np.einsum("ijk,ia,jb,kc->abc", third,
                                 *(leg(model.points[i]) for i in key), optimize=True)
                  for key in model.ordered_keys()}
        cubic = OrderInterpolator.from_tensors(model, blocks)

        def strained(s, relax):
            z = np.zeros(3)
            for _ in range(6):
                v = r*np.exp(s/3) + z
                delta = v[0]@v[1] - r[0]@r[1]
                grad = J@v.ravel()
                H = K + np.outer(grad,grad) + delta*J
                if relax:
                    force = K@(v-r).ravel() + delta*grad
                    z -= np.linalg.solve(H.reshape(2,3,2,3).sum((0,2)), force.reshape(2,3).sum(0))
            hessian = (B.T@H@B).reshape(3,3,3,3)
            pairs = [Pair(a,b,cells[j]-cells[i],hessian[i,:,j,:])
                     for i,a in enumerate(sites) for j,b in enumerate(sites)]
            return pairs, z

        h = 1e-5
        for relax in (False, True):
            response = StrainResponse(cubic, strained(0, False)[0], relax=relax)
            plus, zp = strained(h, relax)
            minus, zm = strained(-h, relax)
            direct = (dynamical_matrix(c,plus,Q[0])-dynamical_matrix(c,minus,Q[0]))/(2*h)
            np.testing.assert_allclose(response.derivative(Q[0]), direct, atol=1e-9)
            np.testing.assert_allclose(response.internal[1]-response.internal[0],
                                       (zp-zm)/(2*h), atol=1e-9)
        self.assertGreater(np.linalg.norm(response.internal), .01)

    def test_chain_internal_shift(self):
        from irrephon.anharmonic.gruneisen import StrainResponse
        from irrephon.harmonic.dynamical import dynamical_matrix
        from irrephon.symmetry.structure import Crystal
        c = Crystal(np.diag([2.,5.,6.]), ["A","B"], [[0,0,0],[.4,0,0]], [2.,5.])
        bonds = np.array([[0,0,0],[-1,0,0]])
        k, g = np.array([3.,7.]), np.array([4.,-2.])
        third = np.zeros((2,3,3,3))
        third[:,0,0,0] = g
        interp = bond_interpolator(c, np.diag([3,1,1]), bonds, third)

        def pairs(s):
            # Relax the relative displacement using the nonlinear bond forces.
            extension = 2*np.expm1(s)
            z = 0.
            for _ in range(6):
                dr = np.array([z, z-extension])
                z -= (k@dr+.5*g@(dr**2))/(k+g*dr).sum()
            hess = k[:,None,None]*np.eye(3)
            hess[:,0,0] += g*np.array([z,z-extension])
            return spring_pairs(bonds, hess)

        relaxed = StrainResponse(interp, pairs(0), dimensions=1, relax=True)
        np.testing.assert_allclose(relaxed.internal[:,0], [-.3,.3], atol=1e-12)
        h = 1e-5
        direct = (dynamical_matrix(c, pairs(h), Q[0])-dynamical_matrix(c, pairs(-h), Q[0]))/(2*h)
        np.testing.assert_allclose(relaxed.derivative(Q[0]), direct, atol=1e-8)
        frozen = StrainResponse(interp, pairs(0), dimensions=1)
        self.assertGreater(np.linalg.norm(frozen.derivative(Q[0])-direct), .1)


if __name__ == "__main__":
    unittest.main()
