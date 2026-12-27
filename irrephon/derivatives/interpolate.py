"""Compact cell-phase Fourier interpolation of incoming order-N derivatives."""

from functools import cached_property
from itertools import combinations_with_replacement, product
from math import comb, prod

import numpy as np

from ..harmonic.interpolate import anchor_directions, anchor_weights, shortest_images
from ..symmetry.mechanical import atom_map, cartesian_rotation
from ..symmetry.supercell import cells_in_supercell


def _acoustic(value, sites):
    """Whether a uniform translation of the first leg leaves the tensor zero."""
    total = value.reshape(sites, 3, -1).sum(axis=0)
    return np.max(abs(total)) <= 1e-8 * max(1.0, np.max(abs(value)))


def _inverse(grid, transform, legs):
    for axis in range(legs):
        grid = np.moveaxis(np.tensordot(transform, grid, axes=(1, axis)), 0, axis)
    if abs(grid.imag).max() > 1e-9 * max(1.0, abs(grid).max()):
        raise ValueError("mesh violates time reversal")
    return grid.real.copy()


class OrderInterpolator:
    r"""Force constants of any order at arbitrary wavevectors.

    Fitted derivatives on a mesh are transformed to real space. One atom, the
    anchor, stays in cell 0, and the other legs use their shortest periodic
    images. Mesh points reproduce the fit. Between them, interactions beyond
    the supercell boundary cause errors that only a larger mesh reveals.

    Parameters
    ----------
    model
        `OrderMesh` that defines the coefficients.
    coefficients
        Fitted irreducible derivatives in eV/Å^N.
    backend
        'dense', 'blocked' for less memory, or 'auto'.
    max_elements
        Largest array 'auto' stores densely.

    Notes
    -----
    For a mesh of n points,

    .. math:: \Phi_{0,R_2\cdots R_N} = \frac{1}{n^{N-1}}
        \sum_{q_2\cdots q_N} D_{q_1\cdots q_N}\,
        e^{-2\pi i(q_2\cdot R_2+\cdots+q_N\cdot R_N)} .
    """

    def __init__(self, model, coefficients, *, backend="auto", max_elements=50_000_000):
        self._build(model, coefficients, max_elements, backend, False)

    @classmethod
    def from_tensors(cls, model, tensors, *, backend="auto", max_elements=50_000_000):
        """Import a full ordered mesh in the atom-cell phase convention."""
        obj = cls.__new__(cls)
        obj._build(model, tensors, max_elements, backend, True)
        return obj

    def _build(self, model, data, limit, backend, imported):
        self.crystal = model.crystal
        self.mesh = model.mesh.copy()
        self.order = r = model.order
        n = len(model.points)
        a = self.crystal.n_atoms
        d = model.dim
        shape = (n,) * (r - 1) + (d,) * r
        if backend not in ("auto", "dense", "blocked"):
            raise ValueError("expected auto, dense or blocked backend")
        if not isinstance(limit, (int, np.integer)) or limit < 1:
            raise ValueError("expected positive integer max_elements")
        self.backend = ("blocked" if prod(shape) > limit else "dense") if backend == "auto" else backend
        self.dense_elements = prod(shape)
        self.cells = np.asarray(cells_in_supercell(self.mesh), int)
        if self.backend == "blocked":
            self._packed(model, data, limit, imported)
        else:
            source = data.items() if imported else model.tensors(data)
            self._dense(model, source, limit, shape)
        offsets = []
        images = []
        for anchor, cell, b in product(range(a), self.cells, range(a)):
            offsets.append(len(images))
            images.extend(shortest_images(self.crystal, self.mesh, cell, anchor, b))
        self.images = np.asarray(images, int)
        self.offsets = np.asarray(offsets)
        self.counts = np.diff([*offsets, len(images)])
        self._needs_projection = self._ambiguous()

    def _dense(self, model, source, limit, shape):
        r = self.order
        n = len(model.points)
        a = self.crystal.n_atoms
        d = model.dim
        if prod(shape) > limit:
            raise ValueError(f"dense transform exceeds max_elements={limit}")
        grid = np.empty(shape, complex)
        seen = set()
        zero = model.index[(0, 0, 0)]
        for key, value in source:
            key = tuple(key)
            if (
                len(key) != r
                or any(not isinstance(i, (int, np.integer)) or not 0 <= i < n for i in key)
                or key in seen
                or np.any(model.keys[list(key)].sum(axis=0) % n)
                or np.shape(value) != (d,) * r
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"invalid order-{r} tensor at {key}")
            seen.add(key)
            grid[key[1:]] = value
            if key[0] == zero and not _acoustic(np.asarray(value), a):
                raise ValueError("mesh violates acoustic sum rule")
        if len(seen) != n ** (r - 1):
            raise ValueError("incomplete ordered mesh")
        # Adjacent swaps generate all permutations, including changes of anchor.
        for key in seen:
            for i in range(r - 1):
                other = list(key)
                other[i], other[i + 1] = other[i + 1], other[i]
                if not np.allclose(
                    grid[key[1:]].swapaxes(i, i + 1), grid[tuple(other[1:])], atol=1e-8, rtol=1e-8
                ):
                    raise ValueError("mesh violates permutation symmetry")
        del seen
        inverse = np.exp(-2j * np.pi * self.cells @ model.points.T) / n
        real = _inverse(grid, inverse, r - 1)
        del grid
        # Shape (anchor site, Cartesian, cell/site, Cartesian, ...).
        legs = list(range(r - 1))
        axes = [r - 1, r]
        for i in legs:
            axes.extend([i, r + 1 + 2 * i, r + 2 + 2 * i])
        self.blocks = (
            real.reshape((n,) * (r - 1) + (a, 3) * r)
            .transpose(axes)
            .reshape(a, 3, *([n * a, 3] * (r - 1)))
        )

    def _packed(self, model, data, limit, imported):
        """One q multiset per input, one free-cell multiset per output."""
        n = len(model.points)
        r = self.order
        d = model.dim
        a = self.crystal.n_atoms
        free = r - 1
        cell_count = comb(n + free - 1, free)
        slab = n ** (free - 1) * d**r
        if max(cell_count * d**r, slab, n**free) > limit:
            raise ValueError(f"packed transform exceeds max_elements={limit}")
        reps = list(combinations_with_replacement(range(n), free))
        anchor_index = {tuple(k): i for i, k in enumerate(model.keys)}

        def incoming(tail):
            return (anchor_index[tuple(-model.keys[list(tail)].sum(0) % n)], *tail)

        keys = sorted({tuple(sorted(incoming(t))) for t in reps})
        position = {key: i for i, key in enumerate(keys)}
        # Complex amplitudes need only one copy even when the anchor moves.
        values = np.empty((len(keys),) + (d,) * r, complex)
        zero = model.index[(0, 0, 0)]
        seen = set()
        for key, value in (
            data.items() if imported else model.tensors(data, keys=keys, cache_basis=False)
        ):
            key = tuple(key)
            if (
                len(key) != r
                or any(not isinstance(i, (int, np.integer)) for i in key)
                or key in seen
                or tuple(sorted(key)) not in position
                or np.shape(value) != (d,) * r
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"invalid order-{r} tensor at {key}")
            seen.add(key)
            if key == tuple(sorted(key)):
                values[position[key]] = value
                for i in range(r - 1):
                    if key[i] == key[i + 1] and not np.allclose(
                        value, value.swapaxes(i, i + 1), rtol=1e-8, atol=1e-8
                    ):
                        raise ValueError("mesh violates permutation symmetry")
                    if key[i] == zero and not _acoustic(np.moveaxis(value, i, 0), a):
                        raise ValueError("mesh violates acoustic sum rule")
        if len(seen) != (n**free if imported else len(keys)):
            raise ValueError("incomplete ordered mesh")
        if imported:
            for key in seen:
                idx = position[tuple(sorted(key))]
                if not np.allclose(
                    data[key].transpose(np.argsort(key, kind="stable")),
                    values[idx],
                    atol=1e-8,
                    rtol=1e-8,
                ):
                    raise ValueError("mesh violates permutation symmetry")
        del seen
        # A full ordered tail maps to a representative and an axis shuffle.
        # Group equal shuffles so a whole component batch uses one gather.
        groups = {}
        unpack = {}
        ranks = {t: i for i, t in enumerate(reps)}
        for index, tail in enumerate(product(range(n), repeat=free)):
            key = incoming(tail)
            perm = tuple(np.argsort(key, kind="stable"))
            groups.setdefault(perm, []).append((index, position[tuple(sorted(key))]))
            perm = tuple(np.argsort(tail, kind="stable"))
            unpack.setdefault(perm, []).append((index, ranks[tuple(sorted(tail))]))
        images = np.array(reps).T
        inverse = np.exp(-2j * np.pi * self.cells @ model.points.T) / n
        self.blocks = np.empty((cell_count, d**r), float)
        # Use at most about 8 MiB per complex Fourier work array.
        size = min(d**r, max(1, min(limit, 524288) // n**free))
        ordered = [(perm, *np.asarray(pairs).T) for perm, pairs in groups.items()]
        for start in range(0, d**r, size):
            end = min(start + size, d**r)
            cart = np.array(np.unravel_index(np.arange(start, end), (d,) * r))
            grid = np.empty((n**free, end - start), complex)
            for perm, rows, source in ordered:
                columns = np.ravel_multi_index(cart[list(perm)], (d,) * r)
                grid[rows] = values.reshape(len(keys), -1)[source[:, None], columns]
            real = _inverse(grid.reshape((n,) * free + (-1,)), inverse, free)
            self.blocks[:, start:end] = real[tuple(images)]
            del grid, real
        # Precompute the relative leg order within each first-cell slice.
        self._segments = [[] for _ in range(n)]
        for perm, pairs in unpack.items():
            indices, sources = np.asarray(pairs).T
            axes = (0, *(i + 1 for i in np.argsort(perm)))
            for cell in np.unique(indices // (n ** (free - 1))):
                keep = indices // (n ** (free - 1)) == cell
                self._segments[cell].append((indices[keep] % (n ** (free - 1)), sources[keep], axes))
        self.blocks = self.blocks.reshape(cell_count, *([d] * r))

    def _chunks(self, atom):
        """Yield offset and free-leg slices with one first-cell range at a time."""
        if self.backend == "dense":
            yield 0, self.blocks[atom]
            return
        n = len(self.cells)
        a = self.crystal.n_atoms
        d = a * 3
        r = self.order
        for cell, segments in enumerate(self._segments):
            part = np.empty((n ** (r - 2), 3, *([d] * (r - 1))))
            for rows, source, axes in segments:
                view = self.blocks.transpose(0, *(i + 1 for i in axes))
                part[rows] = view[source, 3 * atom : 3 * atom + 3]
            axes = [r - 2]
            for leg in range(r - 1):
                if leg:
                    axes.append(leg - 1)
                axes.extend((r - 1 + 2 * leg, r + 2 * leg))
            yield (
                cell * a,
                part.reshape((n,) * (r - 2) + (3,) + (a, 3) * (r - 1))
                .transpose(axes)
                .reshape(3, a, 3, *([n * a, 3] * (r - 2))),
            )

    def _ambiguous(self):
        """Skip projection when every significant cluster has consistent unique images."""
        a = self.crystal.n_atoms
        width = len(self.cells) * a
        s = self.mesh
        n = len(self.cells)
        adj = np.rint(n * np.linalg.inv(s)).astype(int)
        lookup = {tuple(adj @ t % n): i for i, t in enumerate(self.cells)}
        blocks = self.blocks
        threshold = 1e-13 * abs(blocks).max()
        for anchor in range(a):
            # Only two free sites are needed because free legs are interchangeable.
            for offset, block in self._chunks(anchor):
                if self.order == 2:
                    indices = np.diag(abs(block).max(axis=(0, 2)) > threshold)
                else:
                    reduce_axes = tuple(i for i in range(block.ndim) if i not in (1, 3))
                    indices = abs(block).max(axis=reduce_axes) > threshold
                for i, j in zip(*np.nonzero(indices), strict=True):
                    i += offset
                    if self.order == 2:
                        j += offset
                    left, right = anchor * width + i, anchor * width + j
                    if self.counts[left] > 1 or self.counts[right] > 1:
                        return True
                    delta = self.images[self.offsets[right]] - self.images[self.offsets[left]]
                    k = lookup[tuple(adj @ delta % n)]
                    pair = (i % a) * width + k * a + j % a
                    if self.counts[pair] != 1 or np.any(delta != self.images[self.offsets[pair]]):
                        return True
        return False

    def phases(self, q):
        """Phase for each anchor and each free supercell site, averaged over ties."""
        phase = np.exp(2j * np.pi * (self.images @ q))
        return (np.add.reduceat(phase, self.offsets) / self.counts).reshape(self.crystal.n_atoms, -1)

    def mean_bonds(self):
        """Mean Cartesian vector from each anchor to the shortest images of each site.

        The shape is (anchor atom, cell, atom, 3), in Å.
        """
        a = self.crystal.n_atoms
        xyz = self.crystal.cartesian
        shifts = np.add.reduceat(self.images @ self.crystal.lattice.T, self.offsets)
        shifts = (shifts / self.counts[:, None]).reshape(a, -1, a, 3)
        return shifts + xyz - xyz[:, None, None]

    def _anchored(self, atom):
        """All force constants of one anchor atom, in the layout of the dense backend."""
        return np.concatenate([block for _, block in self._chunks(atom)], axis=1)

    def contract_field(self, field):
        """Contract the last leg with a displacement field in real space.

        The field has shape (anchor atom, cell, atom, 3) and is measured from
        the anchor. The result holds force constants of order N-1, with shape
        (anchor atom, 3, site, 3, ...). A site is cell * n_atoms + atom.
        """
        a = self.crystal.n_atoms
        u = np.asarray(field, float)
        if self.order < 3 or u.shape != (a, len(self.cells), a, 3):
            raise ValueError("expected order three or higher and one displacement per anchor, cell and atom")
        return np.stack(
            [
                np.concatenate(
                    [np.tensordot(block, u[i].reshape(-1, 3), axes=2) for _, block in self._chunks(i)], axis=1
                )
                for i in range(a)
            ]
        )

    def check_symmetry(self, operations, *, rtol=1e-6, symprec=1e-5):
        """Raise unless every real-space block maps onto its image.

        The blocks and the point-symmetric image weights fix the tensor at all
        wavevectors, so this holds away from the mesh as well.

        Parameters
        ----------
        operations
            Space-group operations of the crystal.
        rtol
            Largest accepted error relative to the largest force constant.
        symprec
            Tolerance in Å with which the operations were found.
        """
        blocks = [self._anchored(i) for i in range(self.crystal.n_atoms)]
        self._check_blocks(blocks, operations, rtol, symprec)

    def _check_blocks(self, blocks, operations, rtol, symprec=1e-5):
        """Symmetry check on the blocks of every anchor atom, in the layout of the dense backend."""
        a = self.crystal.n_atoms
        n = len(self.cells)
        inverse = np.linalg.inv(self.mesh)

        def labels(cells):
            # A translation is unique modulo the finite translation group.
            return np.rint(cells @ inverse.T * n).astype(int) % n

        lookup = {tuple(x): i for i, x in enumerate(labels(self.cells))}
        scale = max(np.max(abs(block)) for block in blocks)
        for op in operations:
            mapped = inverse @ op.rotation @ self.mesh
            if np.max(abs(mapped - np.rint(mapped))) > 1e-9:
                raise ValueError("the supercell breaks the crystal symmetry, use symmetry=False")
            images, shifts = atom_map(self.crystal, op, symprec)
            turn = cartesian_rotation(self.crystal, op)
            base = (self.cells @ op.rotation.T)[:, None] + shifts
            for i, image in enumerate(images):
                # Site reached by every site, relative to the image of the anchor.
                moved = labels(base - shifts[i]).reshape(-1, 3)
                sites = np.array([lookup[tuple(x)] for x in moved]) * a + np.tile(images, n)
                turned, target = blocks[i], blocks[image]
                for leg in range(self.order):
                    turned = np.moveaxis(np.tensordot(turn, turned, axes=(1, 2 * leg)), 0, 2 * leg)
                    if leg:
                        target = np.take(target, sites, axis=2 * leg - 1)
                error = np.max(abs(turned - target))
                if error > rtol * scale:
                    raise ValueError(
                        f"order-{self.order} tensor breaks the crystal symmetry, "
                        f"relative error {error / scale:.2g}, use symmetry=False"
                    )

    def _anchor(self, phases, legs):
        # Contract specified modes before forming the Cartesian output.
        a = self.crystal.n_atoms
        out = []
        for i in range(a):
            accumulated = 0.0
            for offset, block in self._chunks(i):
                if legs[0] is not None:
                    block = np.tensordot(legs[0][i], block, axes=1)
                axis = int(legs[0] is None)
                for j, (ph, vector) in enumerate(zip(phases[1:], legs[1:], strict=True)):
                    view = np.moveaxis(block, axis, 0)
                    phase = ph[i, offset : offset + view.shape[0]] if j == 0 else ph[i]
                    view = view.reshape(-1, a, *view.shape[1:])
                    phase = phase.reshape(-1, a)
                    if vector is None:
                        value = np.einsum("tb,tb...->b...", phase, view)
                        block = np.moveaxis(value, 0, axis)
                        axis += 2
                    else:
                        view = np.moveaxis(view, axis + 2, 2)
                        block = np.einsum("tb,bc,tbc...->...", phase, vector, view)
                accumulated = accumulated + block
            out.append(accumulated)
        if legs[0] is not None:
            return np.sum(out, axis=0)
        return np.asarray(out)

    @cached_property
    def _directions(self):
        return anchor_directions(self.crystal)

    def tensor(self, points, *, packing="symmetric"):
        """Incoming reduced q vectors, with sum equal to a reciprocal lattice vector."""
        return self.contract(points, (), packing=packing)

    def contract(self, points, vectors, *, packing="symmetric"):
        """Contract the first k incoming legs with Cartesian vectors, without conjugation."""
        q = np.asarray(points, float)
        if q.shape != (self.order, 3) or not np.isfinite(q).all():
            raise ValueError(f"expected {self.order} finite wavevectors")
        q = q - np.rint(q)
        if np.max(abs(q.sum(axis=0) - np.rint(q.sum(axis=0)))) > 1e-10:
            raise ValueError("crystal momentum is not conserved")
        project = self._project(packing)
        a = self.crystal.n_atoms
        k = len(vectors)
        if k > self.order or any(np.shape(v) != (3 * a,) or not np.isfinite(v).all() for v in vectors):
            raise ValueError("expected one Cartesian vector of length 3*n_atoms per contracted leg")
        legs = [np.asarray(v).reshape(a, 3) for v in vectors] + [None] * (self.order - k)
        phases = [self.phases(v) for v in q]
        shape = (3 * a,) * (self.order - k)
        if not project and packing == "first":
            return self._anchor(phases, legs).reshape(shape)

        def averaged(inputs, fractions):
            # Place each leg first once. Only uncontracted legs have output axes.
            result = fractions[0] * self._anchor(phases, inputs).reshape(shape)
            for i in range(1, self.order):
                order = [i, *range(i), *range(i + 1, self.order)]
                other = self._anchor([phases[j] for j in order], [inputs[j] for j in order]).reshape(
                    shape
                )
                result += fractions[i] * (np.moveaxis(other, 0, i - k) if i >= k else other)
            return result

        equal = np.full(self.order, 1 / self.order)
        if not project:
            fractions = anchor_weights(q, self._directions) if packing == "weighted" else equal
            return averaged(legs, fractions)

        # Apply the transposed filters to contracted inputs and the ordinary
        # filters to surviving outputs. The same reference is used on every leg.
        total = np.zeros(shape, complex)
        for b in range(a):
            weights = [ph[b].reshape(-1, a).mean(axis=0) for ph in phases]
            inputs = legs.copy()
            for i in range(k):
                w = weights[i]
                inputs[i] = legs[i] - w.conj()[:, None] * (w @ legs[i]) / a
            block = averaged(inputs, equal)
            for axis, w in enumerate(weights[k:]):
                view = np.moveaxis(block, axis, 0)
                u = view.reshape(a, 3, -1)
                mean = np.einsum("i,ijk->jk", w.conj(), u) / a
                corrected = u - w[:, None, None] * mean
                block = np.moveaxis(corrected.reshape(view.shape), 0, axis)
            total += block
        return total / a

    def _project(self, packing):
        if packing not in ("first", "symmetric", "projected", "mean", "weighted"):
            raise ValueError("expected first, symmetric, projected, mean or weighted packing")
        return packing == "projected" or (packing == "symmetric" and self._needs_projection)

    def real_space(self, atoms, cells, *, packing="symmetric"):
        """Return a single unfolded (3,)*N derivative for N atom/cell pairs.

        Expand the finite image factors only for the requested cluster.
        All cell vectors are integer primitive translations.
        """
        if packing in ("weighted", "mean"):
            raise ValueError("use first or symmetric packing for real-space lookup")
        sites = np.asarray(atoms)
        shifts = np.asarray(cells)
        a = self.crystal.n_atoms
        if (
            sites.shape != (self.order,)
            or not np.issubdtype(sites.dtype, np.integer)
            or np.any(sites < 0)
            or np.any(sites >= a)
            or shifts.shape != (self.order, 3)
            or not np.isrealobj(shifts)
            or not np.isfinite(shifts).all()
            or np.any(shifts != np.rint(shifts))
        ):
            raise ValueError("one valid atom index and integer cell per leg required")
        shifts = shifts.astype(int) - shifts[0].astype(int)

        n = len(self.cells)
        width = n * a

        # A site in the finite packing is identified by its atom and translation.
        def images(b, site):
            for index in range(site, width, a):
                position = b * width + index
                start = self.offsets[position]
                count = self.counts[position]
                for u in self.images[start : start + count]:
                    yield index, tuple(u), 1.0 / count

        def filter_leg(b, site):
            # One real-space coefficient of I - w w† / a has translation
            # equal to the output image minus the input image.
            kernel = {(site, (0, 0, 0)): 1.0}
            if b is not None:
                right = [v for j in range(a) for v in images(b, j)]
                for _, u, f in images(b, site):
                    for index, v, g in right:
                        key = index % a, tuple(np.subtract(u, v))
                        kernel[key] = kernel.get(key, 0.0) - f * g / (n * n * a)
            return kernel

        projected = self._project(packing)
        references = range(a) if projected else [None]
        anchors = range(self.order) if projected else [0]
        result = np.zeros((3,) * self.order)
        for b in references:
            filters = {j: filter_leg(b, j) for j in set(sites)}
            for leg in anchors:
                for (atom, offset), weight in filters[sites[leg]].items():
                    origin = shifts[leg] - offset
                    for start, block in self._chunks(atom):
                        for i in range(self.order - 1, -1, -1):
                            if i == leg:
                                continue
                            # Sum all images that place this leg at its requested cell.
                            free = filters[sites[i]]
                            factors = np.zeros(width)
                            for j in range(a):
                                for idx, t, f in images(atom, j):
                                    factors[idx] += f * free.get((j, tuple(shifts[i] - origin - t)), 0.0)
                            if i - int(i > leg) == 0:
                                factors = factors[start : start + block.shape[1]]
                            if not factors.any():
                                break
                            axis = 1 + 2 * (i - int(i > leg))
                            block = np.tensordot(block, factors, axes=(axis, 0))
                        else:
                            result += weight * np.moveaxis(block, 0, leg)
        return result / (len(references) * len(anchors))
