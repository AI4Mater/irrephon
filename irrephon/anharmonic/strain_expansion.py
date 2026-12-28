"""Irreducible phonon derivatives as polynomials of a general strain (PRB 106, 014314, Sec. III C)."""

from itertools import product

import numpy as np

from ..derivatives.wave_mesh import WaveMesh
from ..harmonic.dynamical import Pair
from ..harmonic.interpolate import shortest_images
from ..harmonic.model import HarmonicModel
from ..harmonic.nac import NonanalyticCorrection
from ..symmetry.mechanical import atom_map, cartesian_rotation
from ..symmetry.operations import space_group_operations
from ..symmetry.structure import Crystal
from ..symmetry.supercell import cells_in_supercell
from .elastic import STRAINS, StrainInvariants, _monomials, biot_strain, components, deformed_crystal


class StrainExpansion:
    r"""Phonons of a crystal at any small strain, from phonons of a few strained cells.

    The harmonic force constants at every wavevector of a mesh become a
    polynomial of the strain that has the full symmetry of the unstrained
    crystal. `at` returns the phonons at any strain, and `Quasiharmonic`
    accepts the expansion in place of a list of models.

    Parameters
    ----------
    crystal
        Unstrained primitive cell.
    phonons
        `HarmonicModel` of strained cells, such as those of `design_strains`
        with source="phonons". The strain is read from each lattice.
    mesh
        Integer supercell matrix of the harmonic calculation, invariant under the point group.
    order
        Highest power of the strain.
    symmetric
        Use only strains that preserve all symmetry, enough for thermal expansion.
    symprec
        Symmetry tolerance in Å.

    Attributes
    ----------
    extent
        Norm of the largest strain that entered the fit.
    residual
        Misfit of the force constants relative to their change with strain.

    Notes
    -----
    .. math:: \Phi(q, \epsilon) = \sum_{n} \frac{1}{n!} \sum_{i_1 \ldots i_n}
        \frac{\partial^n \Phi(q)}{\partial\epsilon_{i_1} \cdots \partial\epsilon_{i_n}}
        \epsilon_{i_1} \cdots \epsilon_{i_n}

    Polar crystals need a `HarmonicModel` with a nonanalytic correction for
    every cell. The short-range force constants, the Born charges and the
    dielectric tensor are then expanded separately. Shifts of the atoms inside
    the cell are expanded as well.
    """

    def __init__(self, crystal, phonons, mesh, *, order=2, symmetric=False, symprec=1e-5):
        phonons = list(phonons)
        space = StrainInvariants(crystal, order, symmetric)
        waves = WaveMesh(crystal, mesh, symprec)
        self.crystal, self.mesh, self.order, self.symmetric = crystal, waves.mesh, space.order, space.symmetric
        self._space = space
        self.strains = np.array([biot_strain(crystal, m.crystal) for m in phonons]).reshape(-1, 3, 3)
        self.extent = float(np.max(np.linalg.norm(self.strains, axis=(1, 2)), initial=0))
        if self.extent < 1e-8:
            raise ValueError("expected phonons of strained cells")
        polar = [m.nac is not None for m in phonons]
        if any(polar) != all(polar):
            raise ValueError("give either all or none of the strained cells a nonanalytic correction")
        self._polar = polar[0]
        if self._polar:
            self._options = phonons[0].nac._options
            if any(m.nac._options != self._options for m in phonons):
                raise ValueError("the nonanalytic corrections use different settings")
        y = space.coordinates(self.strains) / self.extent
        operations = space_group_operations(crystal, symprec)
        turns = [cartesian_rotation(crystal, op) for op in operations]
        b = space.directions
        actions = [b.T @ components(np.einsum("ab,ibc,dc->iad", r, STRAINS, r)).T @ b for r in turns]
        # Every sample also holds for the rotated crystal, which makes the fit symmetric.
        design = np.vstack([self._table(y @ a.T) for a in actions])
        sv = np.linalg.svd(design, compute_uv=False)
        if len(design) < design.shape[1] or sv[-1] < 1e-8 * sv[0]:
            raise ValueError(
                f"these strains do not determine all derivatives up to order {order}, use design_strains(source='phonons')"
            )
        inverse = np.linalg.pinv(design).reshape(design.shape[1], len(actions), len(y))
        # An atom on a cell face can be listed on the opposite face. Both the shifts and
        # the force constants are taken for the images next to the atoms of `crystal`.
        shift = np.array([m.crystal.frac - crystal.frac for m in phonons])
        shift -= shift[:, :1]
        images = np.rint(shift)
        shift -= images
        if np.max(abs(shift)) > 0.25:
            raise ValueError("the atoms of a strained cell do not match those of the unstrained cell")
        shift -= shift.mean(axis=1, keepdims=True)
        blocks = np.array([[self._short(m, q, n) for q in waves.points] for m, n in zip(phonons, images, strict=True)])
        samples = {"shift": shift}
        if self._polar:
            samples["born"] = np.array([m.nac._born for m in phonons])
            samples["dielectric"] = np.array([m.nac._dielectric for m in phonons])
        phi = np.zeros((design.shape[1], *blocks.shape[1:]), complex)
        fits = {k: np.zeros((design.shape[1], *v.shape[1:])) for k, v in samples.items()}
        for g, (op, r, (image, matrices)) in enumerate(zip(operations, turns, waves.transforms, strict=True)):
            weight = inverse[:, g]
            moved = np.empty_like(blocks)
            for i, target in enumerate(image):
                moved[:, target] = matrices[waves.negative[i]] @ blocks[:, i] @ matrices[i].T
            phi += np.tensordot(weight, moved, axes=1)
            to = atom_map(crystal, op, symprec)[0]
            for name, value in samples.items():
                turned = np.empty_like(value)
                if name == "shift":
                    turned[:, to] = value @ op.rotation.T
                elif name == "born":
                    turned[:, to] = r @ value @ r.T
                else:
                    turned = r @ value @ r.T
                fits[name] += np.tensordot(weight, turned, axes=1)
        table = self._table(y)
        error = np.linalg.norm(np.tensordot(table, phi, axes=1) - blocks)
        change = np.linalg.norm(blocks - phi[0])
        self.residual = float(error / change) if change else 0.0
        self._fits = fits
        self._cells, self._phi = _real_space(crystal, self.mesh, waves.points, phi)

    @staticmethod
    def _short(model, q, images):
        """Force constants at q without the dipole part, for atoms moved back by whole cells."""
        phase = np.exp(2j * np.pi * (model._cells @ q))
        moved = np.repeat(np.exp(2j * np.pi * (images @ q)), 3)
        phi = moved.conj()[:, None] * np.tensordot(phase, model._phi, axes=1) * moved
        return (phi + phi.conj().T) / 2

    def _table(self, y, degrees=None):
        """Monomials of the scaled strain coordinates."""
        degrees = range(self.order + 1) if degrees is None else degrees
        return np.hstack([_monomials(y, self._space.powers[n]) for n in degrees])

    def at(self, strain):
        """`HarmonicModel` of the cell (1 + ε)A at a symmetric 3×3 strain ε."""
        cell = deformed_crystal(self.crystal, strain)
        row = self._table(self._space.coordinates(strain) / self.extent)[0]
        value = {k: np.tensordot(row, v, axes=1) for k, v in self._fits.items()}
        frac = cell.frac + value["shift"]
        cell = Crystal(cell.lattice, cell.species, frac, cell.masses)
        # `Crystal` keeps atoms inside the cell, and the bonds follow.
        moved = np.rint(frac - cell.frac)
        phi = np.tensordot(row, self._phi, axes=1)
        n = cell.n_atoms
        pairs = [
            Pair(i, j, c + moved[j] - moved[i], block[i, :, j])
            for c, block in zip(self._cells, phi.reshape(-1, n, 3, n, 3), strict=True)
            for i, j in product(range(n), repeat=2)
            if block[i, :, j].any()
        ]
        if not self._polar:
            return HarmonicModel(cell, pairs)
        nac = NonanalyticCorrection(
            cell, value["born"], value["dielectric"], symmetrize_tensors=True, **self._options
        )
        return HarmonicModel(cell, pairs, nac)

    def derivative(self, q, *strains):
        """Strain derivative of the force constants Φ(q) at zero strain, in eV/Å².

        One symmetric 3×3 tensor is needed for each order. Between symmetry-adapted
        displacements and strains these are the irreducible derivatives of the
        paper. In a polar crystal only the short-range part is included.

        Parameters
        ----------
        q
            Reduced wavevector.
        strains
            Strain directions.
        """
        order = len(strains)
        if order > self.order:
            raise ValueError(f"expected at most {self.order} strain tensors")
        phase = np.exp(2j * np.pi * (self._cells @ np.asarray(q, float)))
        start = sum(len(self._space.powers[n]) for n in range(order))
        phi = self._phi[start : start + len(self._space.powers[order])]
        y = np.concatenate([self._space.coordinates(s) for s in strains]) / self.extent if strains else np.zeros((0, 1))
        total = 0.0
        # Polarization of a homogeneous polynomial.
        for signs in product((0, 1), repeat=order):
            at = np.array([signs @ y]) if strains else np.zeros((1, self._space.directions.shape[1]))
            total = total + (-1) ** (order - sum(signs)) * np.tensordot(self._table(at, [order])[0], phi, axes=1)
        return np.tensordot(phase, total, axes=1)


def _real_space(crystal, mesh, points, blocks):
    """Force constants between shortest images for every term, from their values on the mesh.

    The images are those of the unstrained cell, so that they do not jump
    with the strain.
    """
    cells = cells_in_supercell(mesh)
    phase = np.exp(-2j * np.pi * cells @ points.T) / len(points)
    real = np.moveaxis(np.tensordot(phase, blocks, (1, 1)), 0, 1)
    if np.linalg.norm(real.imag) > 1e-6 * max(1.0, np.linalg.norm(real.real)):
        raise ValueError("the strained force constants are not real")
    real = real.real
    n = crystal.n_atoms
    images = {}
    for c, cell in enumerate(cells):
        for i, j in product(range(n), repeat=2):
            near = shortest_images(crystal, mesh, cell, i, j)
            for image in near:
                key = tuple(int(x) for x in np.rint(image))
                images.setdefault(key, []).append((c, i, j, 1 / len(near)))
    phi = np.zeros((len(blocks), len(images), 3 * n, 3 * n))
    for k, terms in enumerate(images.values()):
        for c, i, j, share in terms:
            part = np.s_[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
            phi[(slice(None), k, *part)] = share * real[(slice(None), c, *part)]
    return np.array(list(images)), phi
