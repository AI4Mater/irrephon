"""Third derivatives of energy per primitive cell in cell-phase Fourier coordinates.

The tensor multiplies u(q1) u(q2) u(q3) without conjugating any leg. Its
real parameters include permutation symmetry, reality and the acoustic rule.
"""
from dataclasses import dataclass
from functools import cached_property
from itertools import permutations, product
import warnings

import spglib

import numpy as np

from .interpolate import mesh_points
from .mechanical import mechanical_matrix
from .supercell import minimum_supercell_waves
from .symmetry import space_group_operations


@dataclass
class Action:
    """Transport of a cubic coefficient tensor by one symmetry operation.

    Attributes
    ----------
    order
        Source leg for each output leg.
    matrices
        Representation matrix acting on each output leg.
    conjugate
        True if the operation includes time reversal.
    """

    order: tuple
    matrices: tuple
    conjugate: bool

    def apply(self, tensors):
        """Transport a stack of coefficient tensors to one ordered arm."""
        out = tensors.transpose((*self.order, 3))
        for axis, matrix in enumerate(self.matrices):
            out = np.moveaxis(np.tensordot(matrix, out, axes=(1, axis)), 0, axis)
        return out.conj() if self.conjugate else out

    def trace(self):
        """Real trace on complex tensors. An antilinear map has zero real trace."""
        if self.conjugate:
            return 0.
        remaining = set(range(3))
        value = 1.
        while remaining:
            i = remaining.pop()
            m = self.matrices[i]
            j = self.order[i]
            while j != i:
                remaining.remove(j)
                m = m @ self.matrices[j]
                j = self.order[j]
            value *= np.trace(m)
        return 2 * value.real


@dataclass
class Orbit:
    """Symmetry-equivalent wavevector triplets and their invariant tensors.

    Attributes
    ----------
    indices
        Mesh indices of the representative triplet.
    points
        Reduced wavevectors of the representative.
    arms
        Map from every ordered triplet of the orbit to the `Action` that reaches it.
    stabilizer
        Actions that fix the representative.
    count
        Number of real irreducible derivatives.
    """

    indices: tuple
    points: np.ndarray
    arms: dict
    stabilizer: list
    count: int

    @cached_property
    def basis(self):
        """Orthonormal real coordinates in the complex invariant tensor space."""
        d = self.stabilizer[0].matrices[0].shape[0]
        if not self.count:
            return np.empty((d, d, d, 0), complex)
        # Project an oversampled set of seeds, then verify its rank against
        # the trace. This avoids constructing a dense (2*d**3)^2 projector.
        rng = np.random.default_rng(320)
        shape = (d, d, d, self.count + 6)
        seeds = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        projected = np.zeros_like(seeds)
        for action in self.stabilizer:
            projected += action.apply(seeds)
        flat = projected.reshape(d**3, -1) / len(self.stabilizer)
        q, r = np.linalg.qr(np.vstack([flat.real, flat.imag]))
        if (np.min(abs(np.diag(r)[:self.count])) < 1e-8 or
                np.linalg.norm(r[self.count:]) > 1e-7):
            raise ValueError("cubic projector and trace disagree")
        z = q[:d**3, :self.count] + 1j * q[d**3:, :self.count]
        return z.reshape(d, d, d, self.count)

    @cached_property
    def cell(self):
        """Smallest supercell commensurate with the representative wavevectors."""
        return minimum_supercell_waves(self.points[:2])


class WaveMesh:
    """Finite mesh with cell-phase actions on incoming energy tensor legs."""

    def __init__(self, crystal, mesh, symprec=1e-5):
        self.crystal = crystal
        self.symprec = symprec
        numbers = [crystal.species.index(name)+1 for name in crystal.species]
        structure = (crystal.lattice.T, crystal.frac, numbers)
        current = spglib.get_symmetry_dataset(structure, symprec=symprec)
        if current is None:
            raise ValueError("could not identify crystal symmetry")
        self.space_group = f"{current.international} ({current.number})"
        relaxed = spglib.get_symmetry_dataset(structure, symprec=10*symprec)
        if relaxed is not None and len(relaxed.rotations) > len(current.rotations):
            warnings.warn(
                f"At symprec={symprec:g} Å the structure is {self.space_group}, but at "
                f"{10*symprec:g} Å it has higher symmetry {relaxed.international} "
                f"({relaxed.number}). Check coordinate rounding or physical distortion. "
                "Keeping the requested tolerance.", stacklevel=2)

        mesh = np.asarray(mesh)
        if (mesh.shape != (3, 3) or not np.isfinite(mesh).all()
                or not np.array_equal(mesh, np.rint(mesh)) or abs(np.linalg.det(mesh)) < .5):
            raise ValueError("expected a nonsingular integer mesh")
        self.mesh = mesh.astype(int)
        self.points = np.array(mesh_points(self.mesh))
        n = len(self.points)
        # All mesh points are integer multiples of 1 / |det S|.
        self.keys = np.rint(n * self.points).astype(int) % n
        self.index = {tuple(k): i for i, k in enumerate(self.keys)}
        self.dim = 3 * crystal.n_atoms
        acoustic = np.tile(np.eye(3), (crystal.n_atoms, 1))
        optical = np.eye(self.dim) - acoustic @ acoustic.T / crystal.n_atoms
        self.transforms = []
        for op in space_group_operations(crystal, symprec):
            inv = np.rint(np.linalg.inv(op.rotation)).astype(int)
            try:
                image = [self.index[tuple(k)] for k in (self.keys @ inv) % n]
            except KeyError as exc:
                raise ValueError("mesh is not closed under the space group") from exc
            matrices = []
            for j in image:
                # Cell phase is essential here. A fractional global translation
                # cannot be dropped separately on individual legs at Umklapp.
                u = mechanical_matrix(crystal, op, self.points[j], translation_phase="cell",
                                      symprec=symprec).conj()
                matrices.append(u @ optical if not self.keys[j].any() else u)
            self.transforms.append((image, matrices))
        self.negative = [self.index[tuple(-k % n)] for k in self.keys]

    def hierarchical_groups(self):
        """Group stars with symmetry-equivalent minimal translation lattices."""
        groups = {}
        n = len(self.points)
        for orbit in self.orbits:
            if not orbit.count:
                continue
            cell = orbit.cell
            inside = np.flatnonzero(np.all((self.keys @ cell) % n == 0, axis=1))
            key = min(tuple(sorted(image[i] for i in inside)) for image, _ in self.transforms)
            if key not in groups:
                groups[key] = (cell, [])
            groups[key][1].append(orbit)
        return sorted(groups.values(), key=lambda item: abs(round(np.linalg.det(item[0]))))

    @property
    def slices(self):
        """Map from orbit indices to the slice of its coefficients in the full vector."""
        start = 0
        result = {}
        for orbit in self.orbits:
            result[orbit.indices] = slice(start, start + orbit.count)
            start += orbit.count
        return result


class CubicMesh(WaveMesh):
    """Enumerate ordered triplets on a point-group-invariant column supercell."""

    def __init__(self, crystal, mesh, symprec=1e-5):
        super().__init__(crystal, mesh, symprec)
        n = len(self.points)
        self.orbits = []
        self.lookup = {}
        self.count = 0
        for i, j in product(range(n), repeat=2):
            k = self.index[tuple((-self.keys[i] - self.keys[j]) % n)]
            triplet = (i, j, k)
            if triplet in self.lookup:
                continue
            orbit = self._orbit(triplet)
            self.orbits.append(orbit)
            self.lookup.update(dict.fromkeys(orbit.arms, orbit))
            self.count += orbit.count

    def _orbit(self, triplet):
        arms, stabilizer = {}, []
        for image, matrices in self.transforms:
            for order in permutations(range(3)):
                indices = tuple(triplet[i] for i in order)
                dest = tuple(image[j] for j in indices)
                for reverse in (False, True):
                    key = tuple(self.negative[j] for j in dest) if reverse else dest
                    if key != triplet and key in arms:
                        continue
                    action = Action(order, tuple(matrices[j] for j in indices), reverse)
                    arms[key] = action
                    if key == triplet:
                        stabilizer.append(action)
        rank = sum(op.trace() for op in stabilizer) / len(stabilizer)
        if abs(rank - round(rank)) > 1e-7:
            raise ValueError(f"nonintegral cubic projector trace {rank}")
        return Orbit(triplet, self.points[list(triplet)], arms, stabilizer, round(rank))

    def tensors(self, coefficients):
        """Yield each ordered triplet and its Cartesian energy derivative."""
        coefficients = np.asarray(coefficients)
        if (coefficients.shape != (self.count,) or not np.isrealobj(coefficients)
                or not np.isfinite(coefficients).all()):
            raise ValueError(f"expected {self.count} real cubic coefficients")
        slices = self.slices
        for orbit in self.orbits:
            tensor = orbit.basis @ coefficients[slices[orbit.indices]]
            for key, action in orbit.arms.items():
                yield key, action.apply(tensor[..., None])[..., 0]
