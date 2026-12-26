"""Cubic Fourier interpolation (Fu et al., PRB 100, 014303, Eqs. 25–30).

Energy tensor legs use u(R) = sum_q exp(+2πi q.R) u(q). All three
wavevectors are incoming. No masses, factorials or basis phases are included.
"""
from itertools import product

import numpy as np

from .interpolate import _shortest_images
from .mechanical import atom_map, cartesian_rotation
from .supercell import cells_in_supercell


def anchor_directions(crystal):
    """Shortest lattice vectors, including ties, of the seven nonzero classes modulo twice the lattice."""
    # A unimodular rebasing permutes the seven nonzero classes of L/2L.
    # Keep every shortest representative including ties. Even highly
    # anisotropic lattices then have directions spanning all three axes.
    doubled = 2*np.eye(3, dtype=int)
    return np.array([
        image for parity in product(range(2), repeat=3) if any(parity)
        for image in _shortest_images(crystal, doubled, parity, 0, 0)
    ], dtype=int)


def anchor_weights(q, directions):
    """Periodic leg weights. At all Γ use the anchor mean."""
    sine = np.sin(np.pi * (q @ directions.T))
    scale = np.max(abs(sine))
    if scale == 0:
        return np.full(len(q), 1 / len(q))
    weights = np.sum((sine / scale) ** 2, axis=1)
    return weights / weights.sum()


class CubicInterpolator:
    r"""Cubic force constants at any momentum-conserving triplet of wavevectors.

    Fitted coefficients on a mesh are transformed to real space. Each atom is
    then assigned to its shortest periodic images, which gives a smooth
    interpolation between mesh points.

    blocks[a,t,b,u,c] is the 3×3×3 derivative at (0a,tb,uc), in eV/Å³,
    before sharing the block across the two sets of shortest images.

    Parameters
    ----------
    model
        `CubicMesh` or third-order `OrderMesh` that defines the coefficients.
    coefficients
        Fitted irreducible derivatives in eV/Å³.

    Notes
    -----
    .. math:: D_{q_1q_2q_3} = \sum_{R_2R_3} \Phi_{0,R_2,R_3}\,
        e^{2\pi i(q_2\cdot R_2 + q_3\cdot R_3)}, \qquad
        q_1+q_2+q_3 \in \mathbb{Z}^3 .

    Mesh points reproduce the fit. Between them, interactions beyond the
    supercell boundary cause errors that only a larger mesh reveals.
    """

    def __init__(self, model, coefficients):
        x = np.asarray(coefficients)
        if x.shape != (model.count,) or not np.isrealobj(x) or not np.isfinite(x).all():
            raise ValueError("expected one finite real coefficient per cubic derivative")
        self._build(model, model.tensors(x))

    @classmethod
    def from_tensors(cls, model, tensors):
        """Import a complete mapping from ordered mesh-index triples to Cartesian FC3."""
        result = cls.__new__(cls)
        result._build(model, tensors.items())
        return result

    def _build(self, model, tensors):
        self.crystal = model.crystal
        self.mesh = model.mesh.copy()
        self._directions = anchor_directions(self.crystal)
        self.cells = np.asarray(cells_in_supercell(self.mesh))
        n, d = len(self.cells), model.dim
        na = self.crystal.n_atoms
        grid = np.empty((n, n, d, d, d), complex)
        seen = set()
        for key, block in tensors:
            # OrderMesh stores sorted tuples, CubicMesh all permutations.
            if (len(key) != 3 or any(i < 0 or i >= n for i in key)
                    or np.any(model.keys[list(key)].sum(axis=0) % n)
                    or key in seen or np.shape(block) != (d, d, d)):
                raise ValueError(f"invalid cubic mesh entry {key}")
            seen.add(key)
            grid[key[1], key[2]] = block
        if len(seen) != n*n or not np.isfinite(grid).all():
            raise ValueError("expected the complete finite cubic mesh")
        if not np.allclose(grid, grid.swapaxes(0, 1).swapaxes(3, 4), rtol=1e-8, atol=1e-8):
            raise ValueError("cubic tensor violates leg permutation symmetry")
        for i, j, k in seen:
            if not np.allclose(grid[j,k], grid[i,k].swapaxes(0, 1), rtol=1e-8, atol=1e-8):
                raise ValueError("cubic tensor violates anchor permutation symmetry")
        zero = model.index[(0,0,0)]
        acoustic = grid[:,zero].reshape(n,d,d,na,3).sum(axis=3)
        if np.max(abs(acoustic)) > 1e-8*max(1., np.max(abs(grid))):
            raise ValueError("cubic tensor violates the acoustic sum rule")
        # Momentum conservation fixes leg 1. Invert the two free legs separately.
        inverse = np.exp(-2j*np.pi*self.cells @ model.points.T)/n
        real = np.einsum("tj,uk,jkabc->tuabc", inverse, inverse, grid, optimize=True)
        if np.max(abs(real.imag)) > 1e-9 * max(1., np.max(abs(real))):
            raise ValueError("cubic tensor violates time reversal")
        blocks = real.real.copy().reshape(n,n,na,3,na,3,na,3)
        self.blocks = blocks.transpose(2,0,4,1,6,3,5,7)
        # Flat list plus offsets avoids padding every bond to the largest tie.
        images, offsets = [], []
        for a in range(na):
            for t in self.cells:
                for b in range(na):
                    offsets.append(len(images))
                    images.extend(_shortest_images(self.crystal, self.mesh, t, a, b))
        self.images = np.asarray(images, dtype=int)
        self._offsets = np.asarray(offsets)
        self._counts = np.diff(offsets + [len(images)])

    def check_symmetry(self, operations, *, rtol=1e-6, symprec=1e-5):
        """Raise unless every real-space block maps onto its image.

        The blocks and the point-symmetric image weights fix the tensor at all
        wavevectors, so this holds away from the mesh as well. `symprec` in Å
        is the tolerance with which the operations were found.
        """
        n = len(self.cells)
        inverse = np.linalg.inv(self.mesh)

        def index(cells):
            # A translation is unique modulo the finite translation group.
            labels = np.rint(cells @ inverse.T * n).astype(int) % n
            return np.array([lookup[tuple(x)] for x in labels.reshape(-1, 3)]).reshape(cells.shape[:-1])

        lookup = {tuple(x): i for i, x in enumerate(np.rint(self.cells @ inverse.T * n).astype(int) % n)}
        scale = np.max(abs(self.blocks))
        for op in operations:
            mapped = inverse @ op.rotation @ self.mesh
            if np.max(abs(mapped - np.rint(mapped))) > 1e-9:
                raise ValueError("cubic mesh breaks the crystal symmetry, use symmetry=False")
            images, shifts = atom_map(self.crystal, op, symprec)
            r = cartesian_rotation(self.crystal, op)
            turned = np.einsum("atbucijk,xi,yj,zk->atbucxyz", self.blocks, r, r, r, optimize=True)
            base = self.cells @ op.rotation.T
            for a, image in enumerate(images):
                # Image cell of atom b in cell t, relative to the image of the anchor.
                t = index(base[:, None] + shifts - shifts[a])
                target = self.blocks[image][
                    t[:, :, None, None], images[None, :, None, None], t[None, None], images[None, None, None]
                ]
                error = np.max(abs(turned[a] - target))
                if error > rtol * scale:
                    raise ValueError(
                        f"cubic tensor breaks the crystal symmetry, relative error {error / scale:.2g}, "
                        "use symmetry=False"
                    )

    def _average(self, values):
        sums = np.add.reduceat(values, self._offsets, axis=0)
        means = sums / self._counts.reshape((-1,) + (1,)*(values.ndim-1))
        return means.reshape(self.blocks.shape[:3] + values.shape[1:])

    def phases(self, q):
        """Mean phase over tied images for each (anchor, translation, atom)."""
        return self._average(np.exp(2j*np.pi*(self.images @ q)))

    def mean_bonds(self):
        """Mean Cartesian vector from 0a to each Wigner–Seitz image of tb."""
        xyz = self.crystal.cartesian
        return self._average(self.images @ self.crystal.lattice.T) + (
            xyz[None,None,:,:] - xyz[:,None,None,:])

    def tensor(self, triplet, *, average=False):
        """Interpolate a momentum-conserving (3,3) array of reduced wavevectors.

        The default uses Fu's first-site anchor. average=True averages over
        three anchors with periodic weights to preserve both permutation
        symmetry and the acoustic sum rule away from the mesh.
        """
        q = np.asarray(triplet, float)
        if q.shape != (3,3) or not np.isfinite(q).all():
            raise ValueError("expected three finite wavevectors")
        total = q.sum(axis=0)
        if np.max(abs(total - np.rint(total))) > 1e-10:
            raise ValueError("triplet violates crystal momentum conservation")
        q = q - np.rint(q)
        p = [self.phases(v) for v in q]
        d = 3*self.crystal.n_atoms

        def anchored(j, k):
            # Cartesian product of tied images, each with its own 1/m weight.
            out = np.einsum("atbucijk,atb,auc->aibjck", self.blocks, p[j], p[k],
                            optimize=True)
            return out.reshape(d,d,d)

        result = anchored(1,2)
        if not average or not np.any(q):
            return result
        # Summing a non-anchor leg at Γ annihilates a rigid translation,
        # whereas summing the anchor need not. Suppress that anchor to
        # second order in its momentum. For (−q,q,0) the weights are ½,½,0.
        weights = anchor_weights(q, self._directions)
        return (weights[0]*result + weights[1]*anchored(2,0).transpose(2,0,1) +
                weights[2]*anchored(0,1).transpose(1,2,0))
