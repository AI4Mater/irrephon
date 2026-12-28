"""Primitive-cell crystal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Crystal:
    r"""Primitive cell of a crystal: lattice, atoms and masses.

    Every calculation starts from this object. Read a VASP file with
    `Crystal.from_poscar` or give the arrays directly. `standardized` converts any
    cell to the standard primitive cell.

    Parameters
    ----------
    lattice
        3×3 matrix with primitive vectors in columns, in Å.
    species
        Chemical symbol of each atom.
    frac
        Fractional coordinates, one row per atom, wrapped into [0, 1).
    masses
        Atomic masses in amu.

    Notes
    -----
    Atom κ of cell R sits at the Cartesian position

    .. math:: r_{R\kappa} = A\,(R + x_\kappa),

    where the columns of A are the lattice vectors and x is a row of `frac`.

    Examples
    --------
    >>> import numpy as np
    >>> from irrephon import Crystal
    >>> nacl = Crystal(2.83 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
    ...                ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]], [22.99, 35.45])
    >>> nacl.n_atoms
    2
    >>> nacl.cartesian[1]
    array([2.83, 2.83, 2.83])
    """

    lattice: np.ndarray
    species: list[str]
    frac: np.ndarray
    masses: np.ndarray

    def __post_init__(self) -> None:
        self.lattice = np.asarray(self.lattice, dtype=float)
        self.frac = np.mod(np.asarray(self.frac, dtype=float), 1.0)
        self.masses = np.asarray(self.masses, dtype=float)
        if self.frac.shape != (len(self.species), 3):
            raise ValueError("frac must be (n_atoms, 3)")
        if self.masses.shape != (len(self.species),):
            raise ValueError("masses must have one entry per atom")

    @property
    def n_atoms(self) -> int:
        """Number of atoms in the primitive cell."""
        return len(self.species)

    @property
    def cartesian(self) -> np.ndarray:
        """Cartesian positions in Å, one row per atom."""
        return self.frac @ self.lattice.T

    def standardized(self, symprec: float = 1e-5) -> "Crystal":
        """Standard primitive cell of the same crystal, as defined by seekpath.

        The result has the Cartesian axes of the standard cell, which can differ
        from those of the input. Atomic positions and lattice get the exact
        symmetry of the space group. A crystal in standard form is returned
        unchanged.

        Parameters
        ----------
        symprec
            Largest distance in Å between equivalent atoms. Increase it for
            coordinates with few digits.
        """
        from .path import standard_primitive  # that module needs this class

        return standard_primitive(self, symprec)

    def write_poscar(self, path: str) -> None:
        """VASP POSCAR with species grouped in order of first occurrence.

        Lattice vectors are rows. Coordinates are Direct. The written atom
        order is not the stored order when two species are interleaved;
        `vasp_site_permutation` maps written rows back to stored sites.
        """
        order = []
        for name in self.species:
            if name not in order:
                order.append(name)
        groups = [[index for index, name in enumerate(self.species) if name == item] for item in order]
        lines = ["generated", "1.0"]
        for row in self.lattice.T:
            lines.append(" ".join(f"{value:.16g}" for value in row))
        lines.append(" ".join(order))
        lines.append(" ".join(str(len(group)) for group in groups))
        lines.append("Direct")
        for group in groups:
            for index in group:
                frac = np.mod(self.frac[index], 1.0)
                lines.append(" ".join(f"{value:.16g}" for value in frac))
        with open(path, "w") as handle:
            handle.write("\n".join(lines) + "\n")

    def lattice_vectors(self, n: int = 2) -> tuple[np.ndarray, np.ndarray]:
        """Cartesian vectors in Å and integer labels of the cells from -n to n along each axis."""
        ranges = range(-n, n + 1)
        cells = np.array([[i, j, k] for i in ranges for j in ranges for k in ranges], dtype=float)
        return cells @ self.lattice.T, cells

    @classmethod
    def from_poscar(
        cls, path: str, masses: dict[str, float] | None = None, *, standardize: bool = False, symprec: float = 1e-5
    ) -> "Crystal":
        """Read a VASP POSCAR in direct or Cartesian coordinates.

        Parameters
        ----------
        path
            File to read.
        masses
            Mass in amu by species. Overrides a short built-in table, and is required for elements outside it.
        standardize
            Convert to the primitive cell of seekpath, see `standardized`. By default
            the cell stays exactly as in the file.
        symprec
            Symmetry tolerance in Å of this conversion.
        """
        with open(path) as stream:
            lines = [ln.strip() for ln in stream]
        while lines and not lines[-1]:
            lines.pop()
        scale_tokens = [float(x) for x in lines[1].split()]
        # POSCAR stores lattice vectors as rows. This class stores them as columns.
        raw = np.array([[float(x) for x in lines[i].split()] for i in range(2, 5)]).T
        volume = abs(float(np.linalg.det(raw)))
        if len(scale_tokens) == 3:
            if any(value <= 0 for value in scale_tokens):
                raise ValueError("a three-component POSCAR scale must be positive")
            # Each entry scales one Cartesian component of every lattice vector.
            factor = np.asarray(scale_tokens, dtype=float)
            lattice = raw * factor[:, None]
        elif len(scale_tokens) == 1:
            scale = scale_tokens[0]
            # A negative scale is the cell volume in Å³, not a signed multiplier.
            factor = (-scale / volume) ** (1.0 / 3.0) if scale < 0 else scale
            lattice = factor * raw
        else:
            raise ValueError("POSCAR scale must be one number or three positive numbers")
        tokens = lines[5].split()
        if tokens[0].replace(".", "", 1).isdigit():
            counts = [int(x) for x in tokens]
            species = [f"X{i}" for i, c in enumerate(counts) for _ in range(c)]
            start = 6
        else:
            names = tokens
            counts = [int(x) for x in lines[6].split()]
            species = [n for n, c in zip(names, counts) for _ in range(c)]
            start = 7
        if lines[start].lower().startswith("s"):
            start += 1
        cartesian = lines[start].lower().startswith(("c", "k"))
        if lines[start].lower().startswith(("d", "c", "k")):
            start += 1
        coords = np.array([[float(x) for x in lines[start + i].split()[:3]] for i in range(sum(counts))])
        if cartesian:
            coords = coords * np.asarray(factor, dtype=float)
            frac = coords @ np.linalg.inv(lattice.T)
        else:
            frac = coords
        default = {"H": 1.008, "C": 12.011, "Si": 28.085, "Cs": 132.905, "Pb": 207.2, "I": 126.904, "Ge": 72.63, "Cl": 35.45, "Br": 79.904, "Sn": 118.71, "Zr": 91.224, "O": 15.999, "Na": 22.990, "Ga": 69.723, "As": 74.922}
        table = {**default, **(masses or {})}
        missing = sorted({name for name in species if name not in table})
        if missing:
            raise ValueError(f"no mass given for {', '.join(missing)}")
        mass = np.array([table[s] for s in species])
        crystal = cls(lattice, species, frac, mass)
        return crystal.standardized(symprec) if standardize else crystal


def diamond(a: float = 3.57) -> Crystal:
    """Primitive cell of diamond (Fd-3m), two atoms. Nonsymmorphic."""
    lattice = (a / 2.0) * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    frac = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    return Crystal(lattice, ["C", "C"], frac, np.array([12.011, 12.011]))


def perovskite(a: float = 5.763) -> Crystal:
    """Cubic perovskite Pm-3m, symmorphic. Species order matches the CsPbI3 POSCAR."""
    lattice = a * np.eye(3)
    frac = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.0, 0.0, 0.5],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
        ]
    )
    masses = np.array([207.2, 132.905, 126.904, 126.904, 126.904])
    return Crystal(lattice, ["Pb", "Cs", "I", "I", "I"], frac, masses)
