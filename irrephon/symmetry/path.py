"""Standard cells and the standard path through the Brillouin zone.

Primitive cell and path are those of seekpath: Y. Hinuma, G. Pizzi, Y. Kumagai, F. Oba and
I. Tanaka, Comput. Mater. Sci. 128, 140 (2017). For a crystal in another
primitive cell, the points are carried back to that cell.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import seekpath
import spglib

from .labels import _cell, _locate, standard_setting
from .operations import little_group, space_group_operations
from .structure import Crystal

_GREEK = {"GAMMA": "GM", "DELTA": "DT", "LAMBDA": "LD", "SIGMA": "SM"}


@dataclass(frozen=True)
class BandPath:
    """Straight pieces that join points of high symmetry.

    Attributes
    ----------
    points
        Reduced wavevector of each point, for example `points["X"]`.
    segments
        Names of the two ends of each piece. Where a piece does not start at the
        end of the previous one, the path jumps.
    """

    points: dict
    segments: list


def standard_cells(crystal: Crystal, symprec: float = 1e-5) -> tuple[Crystal, Crystal]:
    """Standard conventional cell of spglib and standard primitive cell of seekpath.

    Parameters
    ----------
    crystal
        Any cell of the crystal.
    symprec
        Symmetry tolerance in Å.

    Returns
    -------
    tuple of Crystal
        Conventional and primitive cell. Lattice and positions have the exact
        symmetry of the space group, and the Cartesian axes are the standard ones
        of spglib. In triclinic crystals seekpath orders the axes in its own way.
    """
    found = spglib.get_symmetry_dataset(_cell(crystal), symprec=symprec)
    if found is None:
        raise RuntimeError("spglib failed to find the space group")
    path = seekpath.get_path(_cell(crystal), symprec=symprec)

    def cell(lattice, positions, kinds):
        return Crystal(lattice.T, [crystal.species[i] for i in kinds], positions, crystal.masses[kinds])

    return (
        cell(found.std_lattice, found.std_positions, found.std_types),
        cell(path["primitive_lattice"], path["primitive_positions"], path["primitive_types"]),
    )


def standard_primitive(crystal: Crystal, symprec: float = 1e-5) -> Crystal:
    """Standard primitive cell, or the crystal itself if it already has this form.

    Some space groups fit their standard setting in several ways, which differ by a
    shift or a rotation that keeps lattice and symmetry. All of them count as standard.
    """
    primitive = standard_cells(crystal, symprec)[1]
    if primitive.n_atoms != crystal.n_atoms or not np.allclose(primitive.lattice, crystal.lattice, rtol=0, atol=1e-6):
        return primitive
    # A structure with rounded coordinates has fewer operations at the smaller tolerance.
    here, there = (
        {tuple(op.rotation.ravel()) for op in space_group_operations(c, min(symprec, 1e-5))} for c in (crystal, primitive)
    )
    return crystal if here == there else primitive


def band_path(crystal: Crystal, symprec: float = 1e-5) -> BandPath:
    """Standard path of seekpath in the reciprocal basis of the given cell.

    The names are written like those of irreps, 'GM' for Γ and 'SM_0' for Σ₀.
    Points of high symmetry have the letters of Cracknell, Davies, Miller and
    Love (CDML), which are also those of seekpath except in triclinic crystals.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    symprec
        Symmetry tolerance in Å.

    Examples
    --------
    >>> import numpy as np
    >>> from irrephon import Crystal, band_path
    >>> nacl = Crystal(2.83 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
    ...                ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]], [22.99, 35.45])
    >>> path = band_path(nacl)
    >>> path.segments
    [('GM', 'X'), ('X', 'U'), ('K', 'GM'), ('GM', 'L'), ('L', 'W'), ('W', 'X')]
    >>> path.points["L"]
    array([0.5, 0.5, 0.5])
    """
    found = seekpath.get_path(_cell(crystal), symprec=symprec)
    # Columns of `change` hold the vectors of this cell in units of those of seekpath.
    change = np.linalg.solve(found["primitive_lattice"].T, found["rotation_matrix"] @ crystal.lattice)
    whole = np.rint(change)
    if round(abs(np.linalg.det(change))) != 1:
        raise ValueError("expected a primitive cell, for example from Crystal.standardized")
    if np.linalg.norm(found["primitive_lattice"].T @ (change - whole), axis=0).max() > 100 * symprec:
        raise RuntimeError("the cell does not fit the primitive cell of seekpath")
    names, points = {}, {}
    for name in dict.fromkeys(name for piece in found["path"] for name in piece):
        letter, *index = name.split("_")
        q = whole.T @ found["point_coords"][name] + 0.0
        names[name] = "_".join([_GREEK.get(letter, letter), *index])
        if found["spacegroup_number"] < 3:
            names[name] = _triclinic_letter(crystal, q, symprec)
        points[names[name]] = q
    if len(points) != len(names):
        raise RuntimeError("two points of the path have the same name")
    return BandPath(points, [(names[a], names[b]) for a, b in found["path"]])


def _triclinic_letter(crystal, q, symprec):
    """CDML letter, because seekpath orders the axes of triclinic cells differently."""
    setting = standard_setting(crystal, symprec)
    order = len(little_group(space_group_operations(crystal, symprec), q))
    family, *_ = _locate(setting.wavevector(q), setting.number, order)
    return family.letter
