"""Real order-N energy derivatives in normalized symmetric tensor coordinates."""

from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import combinations_with_replacement, groupby
from math import comb, factorial, prod

import numpy as np

from ..harmonic.interpolate import pairs_from_mesh
from ..symmetry.mechanical import atom_map
from ..symmetry.operations import space_group_operations
from ..symmetry.supercell import cells_in_supercell, minimum_supercell_waves
from .wave_mesh import WaveMesh


def _degree(n):
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("order must be an integer >= 2")
    return int(n)


def _symmetric_chars(traces):
    """Complete homogeneous symmetric polynomials from power sums."""
    h = [1]
    for n in range(1, len(traces) + 1):
        value = sum(h[n - i] * traces[i - 1] for i in range(1, n + 1))
        h.append(value // n if isinstance(value, int) else value / n)
    return h


def invariant_counts(crystal, mesh, max_order, symprec=1e-5):
    """Number of irreducible derivatives of every order from 2 to `max_order`.

    The counts come from characters of the space group in real space. They are
    an independent check of `OrderMesh.count`.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    mesh
        Integer supercell matrix with lattice vectors in columns.
    max_order
        Highest derivative order.
    symprec
        Symmetry tolerance in Å.

    Returns
    -------
    list of int
        Counts of orders 2, 3, and so on.

    Examples
    --------
    >>> import numpy as np
    >>> from irrephon import Crystal, invariant_counts
    >>> nacl = Crystal(2.83 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
    ...                ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]], [22.99, 35.45])
    >>> invariant_counts(nacl, 2 * np.eye(3, dtype=int), 3)
    [11, 33]
    """
    degree = _degree(max_order)
    lattice = WaveMesh(crystal, mesh, symprec)
    cells = cells_in_supercell(lattice.mesh)
    size = len(cells)
    adj = np.rint(size * np.linalg.inv(lattice.mesh)).astype(int)
    lookup = {tuple(adj @ v % size): i for i, v in enumerate(cells)}
    ops = space_group_operations(crystal, symprec)
    totals = [0] * (degree + 1)
    for op in ops:
        images, shifts = atom_map(crystal, op, symprec)
        sites = (cells @ op.rotation.T)[:, None, :] + shifts
        traces = [int(np.trace(np.linalg.matrix_power(op.rotation, k))) for k in range(1, degree + 1)]
        for t in cells:
            keys = ((sites + t) @ adj.T % size).reshape(-1, 3)
            perm = np.array([lookup[tuple(k)] for k in keys]) * crystal.n_atoms + np.tile(images, size)
            identity = np.arange(len(perm))
            power = identity
            chars = []
            for trace in traces:
                power = perm[power]
                chars.append((int(np.count_nonzero(power == identity)) - 1) * trace)
            totals = [x + y for x, y in zip(totals, _symmetric_chars(chars))]
    group_size = size * len(ops)
    if any(v % group_size for v in totals):
        raise ValueError("nonintegral real-space count")
    return [v // group_size for v in totals[2:]]


@lru_cache(maxsize=128)
def occupations(d, m):
    """Multisets of m Cartesian indices, their norms and single-leg removal."""
    words = list(combinations_with_replacement(range(d), m))
    indices = np.array(words, dtype=int).reshape(len(words), m)
    counts = np.array([np.bincount(w, minlength=d) for w in words], int).reshape(len(words), d)
    norm = np.sqrt([factorial(m) / prod(factorial(k) for k in row) for row in counts])
    if not m:
        return indices, norm, None, None
    prev = {w: i for i, w in enumerate(combinations_with_replacement(range(d), m - 1))}
    remove = np.zeros_like(counts)
    for i, w in enumerate(words):
        for j in set(w):
            k = w.index(j)
            remove[i, j] = prev[w[:k] + w[k + 1 :]]
    return indices, norm, remove, np.sqrt(counts)


def _lift(matrix, m):
    """Symmetric power via removal of one output index and all possible inputs."""
    if m == 1:
        return matrix
    d = len(matrix)
    prev = _lift(matrix, m - 1)
    words, _, remove, root = occupations(d, m)
    rows = np.arange(len(words))
    first = words[:, 0]
    result = np.zeros((len(words), len(words)), complex)
    for j in range(d):
        active = np.flatnonzero(root[:, j])
        result[:, active] += (
            prev[np.ix_(remove[rows, first], remove[active, j])]
            * matrix[first, j, None]
            * root[active, j]
        )
    return result / root[rows, first, None]


def _square(matrix, stack):
    """Symmetric power 2 applied along the first axis, without forming its matrix."""
    d = len(matrix)
    words, norm, _, _ = occupations(d, 2)
    i, j = words.T
    packed = stack.reshape(len(words), -1) / norm[:, None]
    full = np.empty((d, d, packed.shape[1]), complex)
    full[i, j] = full[j, i] = packed
    half = np.tensordot(matrix, full, axes=(1, 0))
    # Only the products with i <= j are needed.
    moved = np.tensordot(matrix, half, axes=(1, 1))
    return (moved[j, i] * norm[:, None]).reshape(stack.shape)


def _trace(order, matrices, powers):
    """Trace of a permutation of symmetric powers, one product per cycle."""
    remaining = set(range(len(order)))
    value = 1.0
    while remaining:
        i = remaining.pop()
        mat = matrices[i]
        j = order[i]
        while j != i:
            remaining.remove(j)
            mat = mat @ matrices[j]
            j = order[j]
        traces = [np.trace(np.linalg.matrix_power(mat, k)) for k in range(1, powers[i] + 1)]
        value *= _symmetric_chars(traces)[-1]
    return 2 * value.real


@dataclass
class TensorAction:
    """Action of one symmetry operation on an order-N coefficient tensor.

    Attributes
    ----------
    model
        Parent `OrderMesh`.
    op
        Index of the space-group operation.
    order
        Source block for each output block.
    sources
        Mesh index of each source wavevector.
    powers
        Multiplicity of each source wavevector.
    reverse
        True if the operation includes time reversal.
    """

    model: object
    op: int
    order: tuple
    sources: tuple
    powers: tuple
    reverse: bool

    def apply(self, stack):
        """Carry a stack of symmetric-power tensors. The last axis enumerates the stack."""
        out = stack.transpose((*self.order, len(self.order)))
        for axis, (q, m) in enumerate(zip(self.sources, self.powers)):
            if m == 2 and comb(self.model.dim + 1, 2) > 256:
                out = np.moveaxis(_square(self.model.transforms[self.op][1][q], np.moveaxis(out, axis, 0)), 0, axis)
                continue
            mat = self.model.lift(self.op, q, m)
            out = np.moveaxis(np.tensordot(mat, out, axes=(1, axis)), 0, axis)
        return out.conj() if self.reverse else out


def groups(key):
    """Distinct entries of a sorted key with their multiplicities."""
    return [(q, len(list(items))) for q, items in groupby(key)]


def _permutations(key):
    """One axis permutation for each distinct ordering, including repeated q."""
    left = dict(groups(key))

    def visit(prefix):
        if len(prefix) == len(key):
            yield prefix
            return
        for q, count in left.items():
            if count:
                left[q] -= 1
                yield from visit(prefix + (q,))
                left[q] += 1

    yield from visit(())


@dataclass
class OrderOrbit:
    """Symmetry-equivalent wavevector multisets of order N and their invariant tensors.

    Attributes
    ----------
    indices
        Sorted mesh indices of the representative.
    points
        Reduced wavevectors of the representative.
    arms
        Map from each sorted multiset of the orbit to the transport that reaches it.
    stabilizer
        Transports that fix the representative.
    count
        Number of real irreducible derivatives.
    """

    indices: tuple
    points: np.ndarray
    arms: dict
    stabilizer: list
    count: int

    @cached_property
    def cell(self):
        """Smallest supercell commensurate with the representative wavevectors."""
        return minimum_supercell_waves(self.points[:-1])

    @property
    def multiplicity(self):
        """Number of ordered wavevector tuples in the orbit."""
        return (
            len(self.arms)
            * factorial(len(self.indices))
            // prod(factorial(m) for _, m in groups(self.indices))
        )

    @cached_property
    def basis(self):
        """Real coordinates of the invariant tensors. The last axis enumerates coefficients."""
        return self._basis()

    def _basis(self):
        """Last axis indexes real coefficients. Leading axes are symmetric powers."""
        model = self.stabilizer[0].model
        shape = tuple(len(occupations(model.dim, m)[0]) for _, m in groups(self.indices))
        if not self.count:
            return np.empty((*shape, 0), complex)
        rng = np.random.default_rng(320)
        size = (*shape, self.count + 4)
        seed = rng.normal(size=size) + 1j * rng.normal(size=size)
        projected = sum(a.apply(seed) for a in self.stabilizer) / len(self.stabilizer)
        flat = projected.reshape(prod(shape), -1)
        q, r = np.linalg.qr(np.vstack([flat.real, flat.imag]))
        if np.min(abs(np.diag(r)[: self.count])) < 1e-9 or np.linalg.norm(r[self.count :]) > 1e-7:
            raise ValueError("order-N projector and trace disagree")
        n = len(flat)
        return (q[:n, : self.count] + 1j * q[n:, : self.count]).reshape(*shape, self.count)


class OrderMesh(WaveMesh):
    r"""All irreducible derivatives of order N on a wavevector mesh.

    The mesh holds the wavevectors that fit in the supercell `mesh`. The class
    groups all momentum-conserving N-tuples into symmetry orbits and finds the
    independent parameters of each. `count` is their total number, `orbits` the
    list of orbits and `points` the reduced wavevectors. The mesh must be
    invariant under the point group.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    mesh
        Integer supercell matrix with lattice vectors in columns, invariant under the point group.
    order
        Derivative order N.
    symprec
        Symmetry tolerance in Å.

    Notes
    -----
    The energy per primitive cell at order N is

    .. math:: \frac{1}{N!} \sum_{q_1+\cdots+q_N \in \mathbb{Z}^3}
        D_{q_1\cdots q_N}[u_{q_1}, \ldots, u_{q_N}], \qquad
        D_{q_1\cdots q_N} = \sum_i d_i\, \Theta_i.

    The Θ are invariant tensors, and the real numbers d are the coefficients
    that a design fits. No leg is conjugated. Space-group operations, exchange
    of legs, time reversal and uniform translations are all taken into account.

    Examples
    --------
    >>> import numpy as np
    >>> from irrephon import Crystal, OrderMesh
    >>> nacl = Crystal(2.83 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
    ...                ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]], [22.99, 35.45])
    >>> mesh = 2 * np.eye(3, dtype=int)
    >>> OrderMesh(nacl, mesh, 2).count  # 1 at Γ, 4 at L, 6 at X
    11
    >>> OrderMesh(nacl, mesh, 3).count
    33
    """

    def __init__(self, crystal, mesh, order, symprec=1e-5):
        self.order = _degree(order)
        super().__init__(crystal, mesh, symprec)
        self._cached_lift = lru_cache(maxsize=128)(self._lift)
        self.lookup = {}
        self.orbits = []
        n = len(self.points)
        for prefix in combinations_with_replacement(range(n), self.order - 1):
            last = self.index[tuple(-self.keys[list(prefix)].sum(axis=0) % n)]
            key = prefix + (last,)
            if last < prefix[-1] or key in self.lookup:
                continue
            orbit = self._orbit(key)
            self.orbits.append(orbit)
            self.lookup.update(dict.fromkeys(orbit.arms, orbit))
        self.count = sum(o.count for o in self.orbits)

    def lift(self, op, q, m):
        """Symmetric power m of the representation matrix of operation `op` at mesh point q."""
        # Keep the cache below 128 MiB even for large symmetric powers.
        if comb(self.dim + m - 1, m) > 256:
            return self._lift(op, q, m)
        return self._cached_lift(op, q, m)

    def _lift(self, op, q, m):
        return _lift(self.transforms[op][1][q], m)

    def _orbit(self, key):
        arms, stabilizer = {}, []
        trace = 0.0
        entries = groups(key)
        for op, (image, matrices) in enumerate(self.transforms):
            for reverse in (False, True):
                dest = [self.negative[image[q]] if reverse else image[q] for q, _ in entries]
                order = tuple(sorted(range(len(dest)), key=dest.__getitem__))
                src, powers = zip(*(entries[i] for i in order))
                target = tuple(dest[i] for i in order for _ in range(entries[i][1]))
                if target in arms and target != key:
                    continue
                action = TensorAction(self, op, order, src, powers, reverse)
                arms.setdefault(target, action)
                if target == key:
                    stabilizer.append(action)
                    if not reverse:
                        trace += _trace(order, [matrices[q] for q in src], powers)
        rank = trace / len(stabilizer)
        if abs(rank - round(rank)) > 1e-7:
            raise ValueError(f"nonintegral rank {rank} at {key}")
        return OrderOrbit(key, self.points[list(key)], arms, stabilizer, round(rank))

    def ordered_keys(self):
        """Every ordered tuple of mesh indices whose wavevectors sum to a reciprocal lattice vector."""
        return [arm for key in self.lookup for arm in _permutations(key)]

    def tensors(self, coefficients, *, keys=None, cache_basis=True):
        """Stream dense Cartesian derivatives, optionally only specified ordered index tuples.

        `coefficients` holds the irreducible derivatives, or a dictionary with
        the dense invariant tensor of the representative of each orbit, which
        avoids the bases of the invariant tensors. Missing orbits are zero.
        """
        dense = isinstance(coefficients, dict)
        if dense:
            if not coefficients.keys() <= {o.indices for o in self.orbits}:
                raise ValueError("expected tensors of representative wavevectors")
        else:
            x = np.asarray(coefficients)
            if x.shape != (self.count,) or not np.isrealobj(x) or not np.isfinite(x).all():
                raise ValueError("expected one finite real coefficient per derivative")
        requested = None
        if keys is not None:
            requested = {}
            for arm in keys:
                key = tuple(sorted(arm))
                if key not in self.lookup:
                    raise ValueError(f"invalid momentum tuple {arm}")
                requested.setdefault(key, set()).add(tuple(arm))
        slices = self.slices
        for orbit in self.orbits:
            if requested is not None and requested.keys().isdisjoint(orbit.arms):
                continue
            if dense:
                block = self._pack(orbit, coefficients.get(orbit.indices, np.zeros((self.dim,) * self.order)))
            else:
                basis = orbit.basis if cache_basis or "basis" in vars(orbit) else orbit._basis()
                block = basis @ x[slices[orbit.indices]]
                del basis
            for key, action in orbit.arms.items():
                if requested is not None and key not in requested:
                    continue
                value = action.apply(block[..., None])[..., 0]
                for axis, (_, m) in reversed(list(enumerate(groups(key)))):
                    if m == 1:
                        continue
                    words, norm, _, _ = occupations(self.dim, m)
                    lookup = {tuple(w): i for i, w in enumerate(words)}
                    index = np.fromiter(
                        (lookup[tuple(sorted(w))] for w in np.ndindex((self.dim,) * m)), int
                    ).reshape((self.dim,) * m)
                    value = np.take(np.moveaxis(value, axis, -1) / norm, index, axis=-1)
                    value = np.moveaxis(value, range(value.ndim - m, value.ndim), range(axis, axis + m))
                for arm in _permutations(key) if requested is None else sorted(requested[key]):
                    yield arm, value.transpose(np.argsort(np.argsort(arm, kind="stable")))

    def pairs(self, coefficients):
        """Harmonic pair force constants in eV/Å² from second-order coefficients."""
        if self.order != 2:
            raise ValueError("pair force constants need a model of order 2")
        blocks = {key[1]: value for key, value in self.tensors(coefficients)}
        ordered = [blocks[i] for i in range(len(self.points))]
        return pairs_from_mesh(self.crystal, self.mesh, ordered, self.points)

    def _pack(self, orbit, tensor):
        """Normalized symmetric-power coordinates of the dense tensor of a representative."""
        value = np.asarray(tensor)
        if value.shape != (self.dim,) * self.order or not np.isfinite(value).all():
            raise ValueError("invalid Cartesian tensor")
        for axis, (_, m) in enumerate(groups(orbit.indices)):
            words, norm, _, _ = occupations(self.dim, m)
            leading = np.moveaxis(value, range(axis, axis + m), range(m))
            packed = leading[tuple(words.T)]
            value = np.moveaxis(np.moveaxis(packed, 0, -1) * norm, -1, axis)
        return value

    def project(self, tensors, *, cache_basis=True):
        """Read coefficients from dense representative blocks of an invariant tensor."""
        x = np.zeros(self.count)
        slices = self.slices
        for orbit in self.orbits:
            value = self._pack(orbit, tensors[orbit.indices])
            basis = orbit.basis if cache_basis or "basis" in vars(orbit) else orbit._basis()
            x[slices[orbit.indices]] = (basis.reshape(value.size, -1).conj().T @ value.ravel()).real
            del basis
        return x
