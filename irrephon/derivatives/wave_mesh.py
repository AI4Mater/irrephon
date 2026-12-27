"""Uniform wavevector mesh and the action of the space group on it, shared by all orders above two."""
import warnings

import numpy as np
import spglib

from ..harmonic.interpolate import mesh_points
from ..symmetry.mechanical import mechanical_matrix
from ..symmetry.operations import space_group_operations


class WaveMesh:
    """Finite mesh with cell-phase actions on incoming energy tensor legs.

    `OrderMesh` adds the symmetry-distinct products of wavevectors.
    """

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
