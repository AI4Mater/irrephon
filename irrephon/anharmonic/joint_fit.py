"""Force constants of second to fourth order from many displaced supercells, without a design matrix."""

import itertools
import warnings
from dataclasses import dataclass, field
from functools import cached_property, reduce
from math import factorial, prod

import numpy as np

from ..derivatives.interpolate import OrderInterpolator, anchor_directions, anchor_weights
from ..derivatives.order import OrderMesh, groups
from ..harmonic.interpolate import shortest_images
from ..harmonic.model import HarmonicModel
from ..symmetry.operations import space_group_operations
from ..symmetry.supercell import cells_in_supercell
from .effective import _allowed_forces
from .thermal_average import _lattice_waves, _supercell


def _outer(a, b):
    """Products of all components of two vectors, one row per sample."""
    return (a[:, :, None] * b[:, None, :]).reshape(len(a), -1)


def _product_table(mesh):
    """Products of all space-group operations up to lattice translations, and the number of the identity.

    Operations with the same rotation differ by a fraction of a lattice vector if the cell is centered.
    """
    operations = space_group_operations(mesh.crystal, mesh.symprec)
    rotations = np.array([op.rotation for op in operations])
    shifts = np.array([op.translation for op in operations])
    same = {}
    for i, x in enumerate(rotations.reshape(-1, 9).tolist()):
        same.setdefault(tuple(x), []).append(i)

    def find(rotation, shift):
        choices = same[tuple(rotation)]
        if len(choices) == 1:
            return choices[0]
        apart = shifts[choices] - shift
        return choices[np.linalg.norm((apart - np.rint(apart)) @ mesh.crystal.lattice.T, axis=1).argmin()]

    table = []
    for rotation, shift in zip(rotations, shifts, strict=True):
        products = (rotation @ rotations).reshape(-1, 9).tolist()
        table.append([find(x, t) for x, t in zip(products, shifts @ rotation.T + shift, strict=True)])
    return table, find((1, 0, 0, 0, 1, 0, 0, 0, 1), np.zeros(3))


def _coset_chain(mesh, table, stabilizer):
    """Transports whose averages, one set after the other, equal the average over the stabilizer.

    Each set holds one element per coset of a subgroup in the next larger one,
    without the identity. A group of 96 operations needs about a dozen steps.
    """
    table, unit = table

    def multiply(a, b):
        return table[a[0]][b[0]], a[1] != b[1]

    elements = {(op, reverse): (order, op, reverse) for order, op, reverse in stabilizer}
    group, chain = {(unit, False)}, []
    while len(group) < len(elements):
        best = None
        for g in sorted(elements.keys() - group):
            larger = group | {g}
            while new := {multiply(a, b) for a in larger for b in (g, *group)} - larger:
                larger |= new
            if best is None or len(larger) < len(best):
                best = larger
            if len(best) == 2 * len(group):
                break
        left, steps = best - group, []
        while left:
            g = min(left)
            steps.append(elements[g])
            left -= {multiply(g, h) for h in group}
        chain.append(steps)
        group = best
    return chain


class _Star:
    """Wavevector tuples related by symmetry, which share one Cartesian tensor.

    The displacement waves of all tuples are carried to the representative.
    Of a tuple and its negative only one is kept, the other gives the complex conjugate.
    """

    def __init__(self, mesh, orbit, table):
        self.mesh, self.key, self.count, self.dim = mesh, orbit.indices, orbit.count, mesh.dim
        self.order = n = len(self.key)
        negative, seen = mesh.negative, set()
        legs, matrices, reverse, weight = [], [], [], []
        for key, action in orbit.arms.items():
            mirror = tuple(sorted(negative[q] for q in key))
            if mirror in seen:
                continue
            seen.add(key)
            image, rotation = mesh.transforms[action.op]
            legs.append([negative[image[q]] if action.reverse else image[q] for q in self.key])
            matrices.append([rotation[q] for q in self.key])
            reverse.append(action.reverse)
            weight.append(0.5 if mirror == key else 1.0)
        powers = [m for _, m in groups(self.key)]
        self.legs, self.matrices, self.reverse = np.array(legs), np.array(matrices), np.array(reverse)
        self.weight = np.array(weight) / prod(factorial(m) for m in powers)
        self.multiplicity = orbit.multiplicity
        ends = np.cumsum([0, *powers])
        equal = [tuple(range(a, b)) for a, b in itertools.pairwise(ends)]
        self.swaps = [sum(p, ()) for p in itertools.product(*(itertools.permutations(b) for b in equal))]
        stabilizer = [(sum((equal[i] for i in a.order), ()), a.op, a.reverse) for a in orbit.stabilizer]
        self.chain = _coset_chain(mesh, table, stabilizer)
        pairs = itertools.combinations(range(n), 2) if n > 2 else ()
        # Legs whose product has a thermal average, and the legs that remain.
        self.pairs = [(i, j, [k for k in range(n) if k not in (i, j)]) for i, j in pairs if negative[self.key[i]] == self.key[j]]

    def project(self, tensor):
        """Part of a tensor that has the symmetry of the crystal and no uniform translation."""
        gamma, n_atoms = self.mesh.index[0, 0, 0], self.dim // 3
        for leg, q in enumerate(self.key):
            if q == gamma:
                x = np.moveaxis(tensor, leg, 0).reshape(n_atoms, 3, -1)
                tensor = np.moveaxis((x - x.mean(axis=0)).reshape([self.dim] * self.order), 0, leg)
        if len(self.swaps) > 1:
            tensor = sum(tensor.transpose(p) for p in self.swaps) / len(self.swaps)
        for steps in self.chain:
            total = tensor.copy()
            for order, op, reverse in steps:
                x = tensor.transpose(order)
                for leg in order:
                    x = self._first_to_last(x, self.mesh.transforms[op][1][self.key[leg]])
                total += x.conj() if reverse else x
            tensor = total / (len(steps) + 1)
        return tensor

    def _first_to_last(self, x, matrix):
        """Transform the first leg and make it the last. After all legs the order is as before."""
        return (x.reshape(self.dim, -1).T @ matrix.T.astype(x.dtype)).reshape([self.dim] * self.order)

    def carry(self, tensor, arm, back=False):
        """Tensor of another tuple of the star from that of the representative, or its transpose."""
        if back and self.reverse[arm]:
            tensor = tensor.conj()
        for matrix in self.matrices[arm]:
            tensor = self._first_to_last(tensor, matrix.conj().T if back else matrix)
        return tensor.conj() if self.reverse[arm] and not back else tensor

    def prepare(self, covariance):
        """Scale factors from the covariance matrices ⟨u u†⟩ of the displacement waves.

        For Gaussian displacements the scaled columns of the least-squares
        problem are orthonormal on average.
        """
        self.covariance = [covariance[q] for q in self.key]
        gamma, n_atoms = self.mesh.index[0, 0, 0], self.dim // 3
        values, self.vectors, allowed = [], [], []
        for q, c in zip(self.key, self.covariance, strict=True):
            size = np.trace(c).real
            if q == gamma:
                # Give uniform translations the largest eigenvalues. They have no force constants.
                c = c + 2 * size * np.kron(np.ones((n_atoms, n_atoms)) / n_atoms, np.eye(3))
            value, vector = np.linalg.eigh(c)
            free = np.arange(self.dim) < self.dim - 3 * (q == gamma)
            if value[free].min(initial=size) <= 1e-14 * size:
                point = self.mesh.points[q].round(4).tolist()
                raise ValueError(f"the supercells do not displace the atoms in all directions at wavevector {point}")
            values.append(np.where(free, value, 0))
            self.vectors.append(vector)
            allowed.append(free)
        weight = np.zeros([self.dim] * self.order)
        for free in range(self.order):
            term = np.ones(())
            for leg, value in enumerate(values):
                term = np.multiply.outer(term, np.ones(self.dim) if leg == free else value)
            weight += term / self.order
        weight *= self.multiplicity / factorial(self.order - 1)
        keep = reduce(np.logical_and.outer, allowed)
        self.scale = np.zeros(keep.shape)
        self.scale[keep] = 1 / np.sqrt(weight[keep])

    def tensor(self, unknown):
        """Invariant tensor from scaled unknowns."""
        return self.project(self._scaled(unknown))

    def unknown(self, tensor):
        """Transpose of `tensor`."""
        return self._scaled(self.project(tensor))

    def _scaled(self, x):
        for v in self.vectors:
            x = np.tensordot(x, v.astype(x.dtype), axes=(0, 0))
        x = x * self.scale.astype(x.real.dtype)
        for v in self.vectors:
            x = np.tensordot(x, v.conj().astype(x.dtype), axes=(0, 1))
        return x

    def _to_representative(self, x, arms, leg, conjugate=False):
        matrices = self.matrices[arms, leg]
        x = x[:, self.legs[arms, leg]].transpose(1, 0, 2)
        x = np.where(self.reverse[arms, None, None], x.conj(), x)
        return (x @ (matrices.conj() if conjugate else matrices).astype(x.dtype))

    def add_forces(self, tensor, waves, forces, arms):
        """Add the force waves of some tuples, less the parts that act as lower orders on average."""
        d, n = self.dim, self.order
        w = [self._to_representative(waves, arms, leg).reshape(-1, d) for leg in range(n)]
        if n == 2:
            out = [w[1] @ tensor.T, w[0] @ tensor]
        elif n == 3:
            half = (w[2] @ tensor.reshape(-1, d).T).reshape(-1, d, d)
            out = [(half @ w[1][:, :, None])[:, :, 0], (w[0][:, None] @ half)[:, 0], _outer(w[0], w[1]) @ tensor.reshape(-1, d)]
        else:
            matrix = tensor.reshape(d * d, d * d)
            right = (_outer(w[0], w[1]) @ matrix).reshape(-1, d, d)
            left = (_outer(w[2], w[3]) @ matrix.T).reshape(-1, d, d)
            out = [(left @ w[1][:, :, None])[:, :, 0], (w[0][:, None] @ left)[:, 0],
                   (right @ w[3][:, :, None])[:, :, 0], (w[2][:, None] @ right)[:, 0]]
        for i, j, rest in self.pairs:
            mean = self.averaged(tensor, i, j)
            if n == 3:
                out[rest[0]] = out[rest[0]] - mean
            else:
                k, m = rest
                out[m] = out[m] - w[k] @ mean
                out[k] = out[k] - w[m] @ mean.T
        for leg in range(n):
            x = out[leg].reshape(len(arms), len(waves), d) @ self.matrices[arms, leg].transpose(0, 2, 1).astype(tensor.dtype)
            x = np.where(self.reverse[arms, None, None], x.conj(), x) * self.weight[arms, None, None].astype(x.real.dtype)
            for part, q in zip(x, self.legs[arms, leg], strict=True):
                forces[:, q] -= part

    def gradient(self, waves, rest, arms):
        """Transpose of `add_forces`."""
        d, n = self.dim, self.order
        w = [self._to_representative(waves, arms, leg).reshape(-1, d) for leg in range(n)]
        weight = -self.weight[arms, None, None].astype(rest.real.dtype)
        r = [(self._to_representative(rest, arms, leg, True) * weight).reshape(-1, d) for leg in range(n)]
        c = [x.conj() for x in w]
        if n == 2:
            out = r[0].T @ c[1] + c[0].T @ r[1]
        elif n == 3:
            out = _outer(c[0], c[1]).T @ r[2] + (_outer(r[0], c[1]) + _outer(c[0], r[1])).T @ c[2]
        else:
            out = _outer(c[0], c[1]).T @ (_outer(r[2], c[3]) + _outer(c[2], r[3]))
            out += (_outer(r[0], c[1]) + _outer(c[0], r[1])).T @ _outer(c[2], c[3])
        out = out.reshape([d] * n)
        for i, j, left in self.pairs:
            mean = r[left[0]].sum(axis=0) if n == 3 else c[left[0]].T @ r[left[1]] + r[left[0]].T @ c[left[1]]
            pair = self.covariance[i].conj().astype(out.dtype)
            out -= np.multiply.outer(pair, mean).transpose(np.argsort([i, j, *left]))
        return out

    def averaged(self, tensor, i, j):
        """Tensor contracted with the thermal average of two legs."""
        return np.tensordot(self.covariance[i].astype(tensor.dtype), tensor, axes=((0, 1), (i, j)))


def _stars(mesh):
    table = _product_table(mesh)
    return [_Star(mesh, o, table) for o in mesh.orbits if o.count]


class _Fine:
    """Tensors of one order on the mesh of the displaced supercells."""

    def __init__(self, stars):
        self.stars = self.unknown_stars = stars
        self.count = sum(s.count for s in stars)

    def prepare(self, covariance):
        pass

    def spread(self, tensors):
        return tensors

    def collect(self, gradients):
        return gradients


class _Coarse:
    """Tensors of one order on a mesh of their own, interpolated to the mesh of the displaced supercells.

    The interpolation is that of `OrderInterpolator`: shortest images from an
    anchor atom and the "weighted" average over the choice of the anchor.
    """

    def __init__(self, crystal, supercell, order, points, stars, symprec):
        self.mesh = mesh = OrderMesh(crystal, supercell, order, symprec)
        self.order, self.dim = order, mesh.dim
        self.unknown_stars = _stars(mesh)
        self.stars = stars if self.unknown_stars else []
        self.count = mesh.count
        n, atoms = len(mesh.points), crystal.n_atoms
        cells = np.asarray(cells_in_supercell(mesh.mesh), int)
        inverse = np.exp(-2j * np.pi * cells @ mesh.points.T) / n
        # Contribution of each coarse wavevector to each fine one, for every anchor atom and atom.
        kernel = np.zeros((len(points), atoms, atoms, n), complex)
        for i, (r, cell), b in itertools.product(range(atoms), enumerate(cells), range(atoms)):
            images = np.asarray(shortest_images(crystal, mesh.mesh, cell, i, b), int)
            kernel[:, i, b] += np.exp(2j * np.pi * points @ images.T).mean(axis=1)[:, None] * inverse[r]
        self.share = (abs(kernel) ** 2).mean(axis=(1, 2))
        self.kernel = kernel.repeat(3, axis=1).repeat(3, axis=2)
        self.places = [self._places(star) for star in self.unknown_stars]
        # Each leg serves as the anchor once. In sorted order, neighbors share the first steps.
        self.jobs = []
        directions = anchor_directions(crystal)
        for k, star in enumerate(self.stars):
            weights = anchor_weights(points[list(star.key)], directions)
            for anchor in np.flatnonzero(weights).tolist():
                rest = sorted((leg for leg in range(order) if leg != anchor), key=star.key.__getitem__)
                self.jobs.append((tuple(star.key[leg] for leg in rest), k, (anchor, *rest), weights[anchor]))
        self.jobs.sort()

    def _places(self, star):
        """All ordered wavevector tuples of a star: arm, order of the legs, complex conjugate, free wavevectors."""
        negative, out = self.mesh.negative, []
        for arm, legs in enumerate(star.legs.tolist()):
            seen = set()
            for mirror in (False, True):
                for order in itertools.permutations(range(self.order)):
                    key = tuple(negative[legs[i]] if mirror else legs[i] for i in order)
                    if key not in seen:
                        seen.add(key)
                        out.append((arm, order, mirror, key[1:]))
        return out

    def prepare(self, covariance):
        # An interpolated tensor meets the displacements of all fine wavevectors near a coarse one.
        near = np.einsum("qc,qab->cab", self.share, covariance)
        near = _average(self.mesh, near)
        for star in self.unknown_stars:
            star.prepare(near)

    def _step(self, q, level, dtype):
        """Kernel of one leg, shaped for the tensor with that leg at position `level` after the anchor."""
        shape = [self.dim] + [1] * level + [self.dim] + [1] * (self.order - 2 - level)
        return np.moveaxis(self.kernel[q], -1, 0).astype(dtype).reshape(-1, *shape)

    def spread(self, tensors):
        """Tensors of the fine stars from those of the coarse stars."""
        n, d = self.order, self.dim
        dtype = tensors[0].dtype
        grid = np.zeros([len(self.mesh.points)] * (n - 1) + [d] * n, dtype)
        for star, tensor, places in zip(self.unknown_stars, tensors, self.places, strict=True):
            for arm, group in itertools.groupby(places, key=lambda p: p[0]):
                x = star.carry(tensor, arm)
                for _, order, mirror, key in group:
                    grid[key] = x.conj().transpose(order) if mirror else x.transpose(order)
        out = [np.zeros([d] * n, dtype) for _ in self.stars]
        partial, done = [grid] + [None] * (n - 1), [None] * (n - 1)
        for rest, k, order, weight in self.jobs:
            for level in range(next((i for i in range(n - 1) if done[i] != rest[i]), n - 1), n - 1):
                partial[level + 1] = sum(x * y for x, y in zip(partial[level], self._step(rest[level], level, dtype), strict=True))
            done = rest
            out[k] += weight * partial[-1].transpose(np.argsort(order))
        return [star.project(x) for star, x in zip(self.stars, out, strict=True)]

    def collect(self, gradients):
        """Transpose of `spread`."""
        n, d = self.order, self.dim
        dtype = gradients[0].dtype
        fine = [star.project(x) for star, x in zip(self.stars, gradients, strict=True)]
        partial = [np.zeros([len(self.mesh.points)] * (n - 1 - level) + [d] * n, dtype) for level in range(n)]

        def finish(rest, first):
            for level in range(n - 2, first - 1, -1):
                for x, y in zip(partial[level], self._step(rest[level], level, dtype), strict=True):
                    x += partial[level + 1] * y.conj()
                partial[level + 1][...] = 0

        done = None
        for rest, k, order, weight in self.jobs:
            if done is not None and rest != done:
                finish(done, next(i for i in range(n - 1) if done[i] != rest[i]))
            done = rest
            partial[-1] += weight * fine[k].transpose(order)
        finish(done, 0)
        out = []
        for star, places in zip(self.unknown_stars, self.places, strict=True):
            total = np.zeros([d] * n, dtype)
            for arm, group in itertools.groupby(places, key=lambda p: p[0]):
                x = np.zeros([d] * n, dtype)
                for _, order, mirror, key in group:
                    x += (partial[0][key].conj() if mirror else partial[0][key]).transpose(np.argsort(order))
                total += star.carry(x, arm, back=True)
            out.append(total)
        return out


def _average(mesh, covariance):
    """Covariance matrices with the symmetry of the crystal."""
    total = np.zeros_like(covariance)
    for image, matrices in mesh.transforms:
        for q, matrix in enumerate(matrices):
            total[q] += matrix.T @ covariance[image[q]] @ matrix.conj()
    return total / len(mesh.transforms)


def _same_lattice(a, b):
    """Whether two supercell matrices have the same lattice vectors."""
    change = np.linalg.solve(a, b)
    return np.allclose(change, np.rint(change), atol=1e-8) and abs(round(np.linalg.det(change))) == 1


def _resolved(crystal, mesh, points):
    """Whether values at the points determine an interpolated function on the mesh."""
    cells = cells_in_supercell(mesh)
    if len(cells) > len(points):
        return False
    phases = [np.exp(2j * np.pi * points @ np.asarray(shortest_images(crystal, mesh, c, 0, 0)).T).mean(axis=1) for c in cells]
    return np.linalg.matrix_rank(np.array(phases), tol=1e-8 * len(points)) == len(cells)


class _System:
    """Forces of displaced supercells as a linear function of all unknowns, and the transpose."""

    def __init__(self, crystal, supercell, meshes, symprec):
        self.crystal, self.points, self.phases = crystal, *_lattice_waves(supercell)
        self.second = OrderMesh(crystal, supercell, 2, symprec)
        self.cells, self.dim, self.negative = len(self.points), self.second.dim, np.array(self.second.negative)
        self.gamma, self.constant = self.second.index[0, 0, 0], _allowed_forces(self.second)
        self.parts = {}
        for order in sorted({2, *meshes}):
            fine = self.second if order == 2 else OrderMesh(crystal, supercell, order, symprec)
            stars = _stars(fine)
            own = meshes.get(order)
            if order == 2 or _same_lattice(own, supercell):
                self.parts[order] = _Fine(stars)
            else:
                if not _resolved(crystal, own, self.points):
                    raise ValueError(f"the mesh of order {order} is finer than the supercell")
                self.parts[order] = _Coarse(crystal, own, order, self.points, stars, symprec)
            self.parts[order].fine_mesh = fine
        self.count = len(self.constant) + sum(p.count for p in self.parts.values())

    def displacement_waves(self, u):
        return np.einsum("rq,srj->sqj", self.phases.conj(), u.reshape(len(u), self.cells, -1), optimize=True) / np.sqrt(self.cells)

    def force_waves(self, f):
        # Forces are derivatives with respect to the displacement waves and carry the opposite phase.
        return self.displacement_waves(f).conj()

    def forces(self, waves):
        f = np.einsum("rq,sqj->srj", self.phases.conj(), waves, optimize=True).real * np.sqrt(self.cells)
        return f.reshape(len(waves), self.cells, -1, 3)

    def prepare(self, waves):
        covariance = _average(self.second, np.einsum("sqa,sqb->qab", waves, waves.conj(), optimize=True) / len(waves))
        for part in self.parts.values():
            for star in part.stars:
                star.prepare(covariance)
            part.prepare(covariance)

    def _chunks(self, star, samples):
        # Work arrays of at most about 100 MB.
        rows = max(1, int(1e8 / (16 * star.dim ** min(2, star.order - 1))))
        step = min(samples, 512)
        arms = max(1, rows // step)
        for i in range(0, len(star.legs), arms):
            for j in range(0, samples, step):
                yield np.arange(i, min(i + arms, len(star.legs))), slice(j, j + step)

    def tensors(self, unknowns):
        """Tensors on the mesh of each order, and all tensors on the mesh of the supercell."""
        own, fine, start = {}, {}, 1
        for order, part in self.parts.items():
            stars = part.unknown_stars
            own[order] = [s.tensor(x) for s, x in zip(stars, unknowns[start : start + len(stars)], strict=True)]
            fine[order] = part.spread(own[order]) if own[order] else []
            start += len(stars)
        return own, fine

    def apply(self, unknowns, waves):
        """Force waves from the scaled unknowns."""
        out = np.zeros_like(waves)
        _, fine = self.tensors(unknowns)
        for order, part in self.parts.items():
            for star, tensor in zip(part.stars, fine[order], strict=True):
                for arms, some in self._chunks(star, len(waves)):
                    star.add_forces(tensor, waves[some], out[some], arms)
        out = out + out[:, self.negative].conj()
        out[:, self.gamma] += (unknowns[0] @ self.constant).astype(out.dtype)
        return out

    def transpose(self, rest, waves):
        out = [rest[:, self.gamma].sum(axis=0).real @ self.constant.T]
        rest = rest + rest[:, self.negative].conj()
        for part in self.parts.values():
            gradients = []
            for star in part.stars:
                total = np.zeros([star.dim] * star.order, waves.dtype)
                for arms, some in self._chunks(star, len(waves)):
                    total += star.gradient(waves[some], rest[some], arms)
                gradients.append(total)
            if gradients:
                out += [s.unknown(x) for s, x in zip(part.unknown_stars, part.collect(gradients), strict=True)]
        return out

    def undo_averages(self, unknowns):
        """Fitted tensors at zero displacement instead of averages over the displacements.

        Returns the tensors of each order on its mesh, the forces at zero
        displacement, and the change of second order at every wavevector.
        """
        own, fine = self.tensors(unknowns)
        force = unknowns[0] @ self.constant
        change = np.zeros((self.cells, self.dim, self.dim), complex)
        for order, part in self.parts.items():
            for star, tensor in zip(part.stars, fine[order], strict=True):
                for i, j, rest in star.pairs:
                    mean = star.averaged(tensor, i, j)
                    for arm, weight in enumerate(star.weight):
                        a = star.matrices[arm][rest[0]]
                        x = weight * (a @ mean if order == 3 else a @ mean @ star.matrices[arm][rest[1]].T)
                        x = x.conj() if star.reverse[arm] else x
                        if order == 3:
                            force = force + 2 * x.real
                        else:
                            k, m = star.legs[arm][rest]
                            change[m] += x.T
                            change[k] += x
        return own, force, change + change[self.negative].conj()


def _least_squares(apply, transpose, b, tolerance, max_iterations):
    """Ordinary least squares by the LSQR algorithm of Paige and Saunders.

    Returns the solution, the relative residual, the relative gradient and the number of iterations.
    """

    def norm(x):
        return np.sqrt(sum(float(np.vdot(y, y).real) for y in x))

    size = beta = np.linalg.norm(b)
    u = b / beta
    v = transpose(u)
    alpha = norm(v)
    if not alpha:
        return v, 1.0, 0.0, 0
    v = [x / alpha for x in v]
    w = [x.copy() for x in v]
    solution = [np.zeros_like(x) for x in v]
    phi, rho, start = beta, alpha, alpha * beta
    for iteration in range(1, max_iterations + 1):
        u = apply(v) - alpha * u
        beta = np.linalg.norm(u)
        if beta:
            u = u / beta
        v = [x - beta * y for x, y in zip(transpose(u), v, strict=True)]
        alpha = norm(v)
        if alpha:
            v = [x / alpha for x in v]
        radius = np.hypot(rho, beta)
        cosine, sine = rho / radius, beta / radius
        solution = [x + cosine * phi / radius * y for x, y in zip(solution, w, strict=True)]
        w = [x - sine * alpha / radius * y for x, y in zip(v, w, strict=True)]
        rho, phi = -cosine * alpha, sine * phi
        gradient = phi * alpha * abs(cosine) / start
        if gradient < tolerance:
            break
    # The recurrences lose accuracy in single precision, so calculate both numbers again.
    rest = b - apply(solution)
    return solution, np.linalg.norm(rest) / size, norm(transpose(rest)) / start, iteration


@dataclass
class AnharmonicFit:
    """Force constants of second to fourth order fitted to displaced supercells.

    Attributes
    ----------
    harmonic
        `HarmonicModel` of the second derivatives at zero displacement. Modes can be unstable.
    effective
        `HarmonicModel` of the second derivatives averaged over the displacements of the fit.
    forces
        Forces in eV/Å at zero displacement, shape (atoms, 3), as far as symmetry allows them.
    meshes
        `OrderMesh` of each order.
    tensors
        For each order the Cartesian derivatives of the representative
        wavevectors in eV/Å^N. `OrderMesh.tensors` turns them into those of all wavevectors.
    residual
        Part of the forces that the fit leaves over, as a ratio of root mean squares.
    count
        Number of unknowns.
    iterations
        Number of iterations.
    """

    harmonic: HarmonicModel
    effective: HarmonicModel
    forces: np.ndarray
    meshes: dict
    tensors: dict
    residual: float
    count: int
    iterations: int
    _system: object = field(repr=False)
    _solution: list = field(repr=False)

    @cached_property
    def cubic(self):
        """Third-order `OrderInterpolator`, for any wavevectors. The fit uses its "weighted" packing."""
        return self._interpolator(3)

    @cached_property
    def quartic(self):
        """Fourth-order `OrderInterpolator`, for any wavevectors. The fit uses its "weighted" packing."""
        return self._interpolator(4)

    def _interpolator(self, order):
        if order not in self.meshes:
            raise ValueError(f"the fit has no order {order}")
        return OrderInterpolator(self.meshes[order], self.tensors[order])

    def predict(self, displacements):
        """Forces in eV/Å for other displacements in the layout of the fit."""
        u = np.asarray(displacements, float)
        waves = self._system.displacement_waves(u).astype(self._solution[-1].dtype)
        return self._system.forces(self._system.apply(self._solution, waves))


def fit_anharmonic_force_constants(crystal, supercell, displacements, forces, meshes, *, born=None, dielectric=None,
                                   symprec=1e-5, tolerance=1e-6, max_iterations=500, precision="double"):
    r"""Force constants of second, third and fourth order from the forces in displaced supercells.

    All orders are fitted together by ordinary least squares. Second order has
    the wavevectors of the supercell. Third and fourth order have meshes of
    their own, which can be coarser because their force constants usually
    decay faster with distance. They are interpolated to the wavevectors of the
    supercell during the fit. Repeat the fit with finer meshes to see whether they suffice.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`, with the positions from which the displacements are measured.
    supercell
        Integer 3×3 matrix or three divisions.
    displacements
        Displacements in Å, shape (samples, cells, atoms, 3). The cells follow `cells_in_supercell`.
    forces
        Forces in eV/Å in the same layout.
    meshes
        Mesh of each order above two, for example ``{3: [2, 2, 2], 4: [2, 2, 2]}``.
        The mesh of the supercell itself gives a fit without interpolation.
    born, dielectric
        Born charges in e, shape (atoms, 3, 3), and dielectric tensor of a polar crystal.
    symprec
        Symmetry tolerance in Å.
    tolerance
        The iterations stop when the gradient of the squared residual has fallen by this factor.
    max_iterations
        Largest number of iterations.
    precision
        'double', or 'single' for half the memory and time and a tolerance not below 1e-5.

    Returns
    -------
    AnharmonicFit
        Harmonic models, interpolators of third and fourth order, and a function that predicts forces.

    Notes
    -----
    The fit minimizes

    .. math:: \sum \left| f - f_0 + \Phi\,u + \tfrac12 \Phi_3\,uu + \tfrac16 \Phi_4\,uuu \right|^2 .

    The matrix of this problem is never formed. The program calculates the
    forces from the tensors and the transpose of this step, with one tensor for
    each star of wavevectors, and solves by the LSQR iteration. For fast
    convergence the higher orders are first replaced by their deviations from
    the thermal average. The result does not depend on this replacement.
    """
    supercell = _supercell(supercell)
    if (born is None) != (dielectric is None):
        raise ValueError("give both Born charges and the dielectric tensor, or neither")
    if precision not in ("double", "single"):
        raise ValueError("precision must be 'double' or 'single'")
    if not tolerance > 0 or (precision == "single" and tolerance < 1e-5):
        raise ValueError("the tolerance must be positive, and at least 1e-5 in single precision")
    if not meshes or not set(meshes) <= {3, 4}:
        raise ValueError("give a mesh for order 3, order 4 or both")
    meshes = {int(n): _supercell(m) for n, m in meshes.items()}
    cells = abs(round(np.linalg.det(supercell)))
    u, f = np.asarray(displacements, float), np.asarray(forces, float)
    if u.shape[1:] != (cells, crystal.n_atoms, 3) or f.shape != u.shape or not len(u) or not (np.isfinite(u).all() and np.isfinite(f).all()):
        raise ValueError(f"finite displacements and forces must have the shape (samples, {cells}, {crystal.n_atoms}, 3)")
    f = f - f.mean(axis=(1, 2), keepdims=True)
    if not f.any():
        raise ValueError("all forces are zero")
    system = _System(crystal, supercell, meshes, symprec)
    different = len(np.unique(u.reshape(len(u), -1), axis=0))
    equations = 3 * crystal.n_atoms * cells - 3
    if different * equations < system.count:
        needed = -(-system.count // equations)
        raise ValueError(f"{different} different supercells cannot determine {system.count} unknowns, use at least {needed} or coarser meshes")
    dtype = np.complex64 if precision == "single" else complex
    waves, pulls = system.displacement_waves(u), system.force_waves(f)
    system.prepare(waves)
    waves, pulls = waves.astype(dtype), pulls.astype(dtype)
    # The scale of the unknowns belongs to averages over the samples.
    scale = 1 / np.sqrt(len(u))
    x, residual, gradient, iterations = _least_squares(
        lambda v: scale * system.apply(v, waves), lambda r: [scale * y for y in system.transpose(r, waves)], pulls, tolerance, max_iterations
    )
    if gradient >= 2 * tolerance:
        warnings.warn(f"the fit stopped after {iterations} iterations with a relative gradient of {gradient:.1e}, "
                      "more supercells or coarser meshes make it converge faster", RuntimeWarning, stacklevel=2)
    x = [scale * y for y in x]
    own, force, change = system.undo_averages(x)
    second = system.second

    def model(tensors):
        full = {o.indices: np.zeros((second.dim,) * 2, complex) for o in second.orbits}
        full.update({s.key: t for s, t in zip(system.parts[2].stars, tensors, strict=True)})
        pairs = second.pairs(second.project(full))
        return HarmonicModel(crystal, pairs) if born is None else HarmonicModel.from_full(crystal, pairs, supercell, born, dielectric)

    bare = [t - change[s.key[0]] for s, t in zip(system.parts[2].stars, own[2], strict=True)]
    result_meshes, tensors = {2: second}, {2: {s.key: t for s, t in zip(system.parts[2].stars, bare, strict=True)}}
    for order in meshes:
        part = system.parts[order]
        result_meshes[order] = getattr(part, "mesh", part.fine_mesh)
        tensors[order] = {s.key: t.astype(complex) for s, t in zip(part.unknown_stars, own[order], strict=True)}
    return AnharmonicFit(model(bare), model(own[2]), force.reshape(-1, 3), result_meshes, tensors, float(residual), system.count, iterations, system, x)
