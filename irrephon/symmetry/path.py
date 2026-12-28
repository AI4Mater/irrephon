"""Standard path through the Brillouin zone.

The path is the one of seekpath: Y. Hinuma, G. Pizzi, Y. Kumagai, F. Oba and
I. Tanaka, Comput. Mater. Sci. 128, 140 (2017). seekpath works with its own
primitive cell. The points are carried back to the cell of the user here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import seekpath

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
        raise ValueError("expected a primitive cell, see standard_cells")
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
