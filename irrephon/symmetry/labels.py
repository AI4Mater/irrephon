"""Standard names of space-group irreps.

The names follow Cracknell, Davies, Miller and Love (CDML), as tabulated by
Stokes and Campbell in ISO-IR. A name belongs to an irrep in one setting of the
space group. The crystal is therefore carried to the standard conventional cell
of spglib, with the origin at the inversion centre where the International
Tables offer two origins. There the characters are compared with the table.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
import spglib

from .structure import Crystal

_CODES = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
_GREEK = {"GM": r"\Gamma", "DT": r"\Delta", "LD": r"\Lambda", "SM": r"\Sigma"}
_TOL = 1e-6

# Primitive vectors of seekpath in columns, in units of the conventional vectors.
_PRIMITIVE = {
    "P": np.eye(3),
    "F": np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) / 2,
    "I": np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]) / 2,
    "R": np.array([[2, -1, -1], [1, 1, -2], [1, 1, 1]]) / 3,
    "oC": np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 2]]) / 2,
    "oA": np.array([[0, 0, 2], [1, 1, 0], [-1, 1, 0]]) / 2,
    "mC": np.array([[1, -1, 0], [1, 1, 0], [0, 0, 2]]) / 2,
}


@dataclass(frozen=True)
class Setting:
    """Affine map x_std = P x + p from a crystal to the setting of the table.

    Attributes
    ----------
    number, symbol
        Space group.
    hall
        Hall number of spglib that fixes axes and origin.
    transformation
        Matrix P. Its inverse holds the conventional vectors in columns.
    origin
        Vector p.
    primitive
        Primitive vectors of seekpath in columns, in units of the conventional vectors.
    """

    number: int
    symbol: str
    hall: int
    transformation: np.ndarray
    origin: np.ndarray
    primitive: np.ndarray

    def wavevector(self, q) -> np.ndarray:
        """Conventional coordinates of a reduced wavevector."""
        return np.linalg.solve(self.transformation.T, np.asarray(q, float))

    def fits_primitive(self) -> bool:
        """Whether the cell of the crystal has the volume of a primitive cell."""
        return abs(np.linalg.det(self.transformation) - np.linalg.det(self.primitive)) <= 1e-4


@dataclass(frozen=True)
class _Family:
    """Irreps of all wavevectors k0 + Σ a_i f_i that share one letter."""

    letter: str
    constant: np.ndarray
    free: np.ndarray
    little: tuple
    names: tuple
    mulliken: tuple
    characters: np.ndarray


@lru_cache(maxsize=1)
def _table() -> dict:
    text = Path(__file__).with_name("cdml.txt").read_text(encoding="utf-8")
    head, *groups = text.split("\n@")
    values = next(line for line in head.split("\n") if line.startswith("="))[1:].split()
    groups = {int(group.split(maxsplit=1)[0]): group for group in groups}
    return groups, np.array([complex(*map(float, v.split(","))) for v in values])


@lru_cache(maxsize=None)
def _group(number: int):
    """Hall number, symbol, rotations, translations and families of one space group."""
    groups, values = _table()
    head, operations, *lines = groups[number].strip().split("\n")
    _, hall, symbol = head.split(maxsplit=2)
    rotations, translations = [], []
    for item in operations.split():
        rotation, shift = item.split("/")
        rotations.append(np.array([int(c) - 1 for c in rotation]).reshape(3, 3))
        translations.append([int(x) / 24 for x in shift.split(",")])
    families = []
    for block in "\n".join(lines).split("&")[1:]:
        first, *rows = block.strip().split("\n")
        letter, wave, little = first.split()
        constant, *free = [[float(Fraction(x)) for x in row.split(",")] for row in wave.split(";")]
        rows = [row.split() for row in rows]
        families.append(
            _Family(
                letter,
                np.array(constant),
                np.array(free).reshape(-1, 3),
                tuple(_CODES.index(c) for c in little),
                tuple(letter + row[0] for row in rows),
                tuple(row[2] if len(row) > 2 else None for row in rows),
                values[[[_CODES.index(c) for c in row[1]] for row in rows]],
            )
        )
    return int(hall), symbol, np.array(rotations), np.array(translations), families


def _cell(crystal: Crystal) -> tuple:
    """spglib cell in which atoms of different mass are different."""
    kinds = list(zip(crystal.species, np.round(crystal.masses, 8)))
    return np.ascontiguousarray(crystal.lattice.T), crystal.frac, [kinds.index(kind) for kind in kinds]


@lru_cache(maxsize=1)
def _kovalev() -> dict:
    """Rows {group: {CDML letter: (point, numbers)}}."""
    text = Path(__file__).with_name("kovalev.txt").read_text(encoding="utf-8")
    result: dict = {}
    for group in text.split("\n@")[1:]:
        number, *lines = group.strip().split("\n")
        rows = (line.split() for line in lines)
        result[int(number)] = {letter: (point, serial.split(",")) for letter, point, serial in rows}
    return result


@lru_cache(maxsize=1)
def _bradley_cracknell() -> dict:
    """Rows {group: {CDML letter: [(point, numbers, reciprocal vector, type of the zone)]}}."""
    text = Path(__file__).with_name("bradley_cracknell.txt").read_text(encoding="utf-8")
    result: dict = {}
    for group in text.split("\n@")[1:]:
        number, *lines = group.strip().split("\n")
        rows = result[int(number)] = {}
        for line in lines:
            letter, point, serial, *rest = line.split()
            shift = np.array([int(x) for x in rest.pop(0).split(",")] if rest and "," in rest[0] else [0, 0, 0])
            rows.setdefault(letter, []).append((point, serial.split(","), shift, rest[0] if rest else ""))
    return result


def _centring(number: int, symbol: str) -> str:
    if symbol[0] in "PFIR":
        return symbol[0]
    return ("m" if number < 16 else "o") + symbol[0]


_settings: dict = {}


def standard_setting(crystal: Crystal, symprec: float = 1e-5) -> Setting:
    """Standard setting of the space group and the map that leads to it.

    The axes are those of the standard conventional cell of spglib. Where the
    International Tables list two origins, the second one is used, which lies
    on an inversion centre.

    A crystal can fit the same setting in several ways. In rocksalt either
    species may sit at the origin, and the choice exchanges the names of some
    irreps. The attribute `origin` records the choice of spglib.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    symprec
        Symmetry tolerance in Å.
    """
    cell = _cell(crystal)
    key = (cell[0].tobytes(), cell[1].tobytes(), tuple(cell[2]), symprec)
    if key not in _settings:
        found = spglib.get_symmetry_dataset(cell, symprec=symprec)
        if found is None:
            raise RuntimeError("spglib failed to find the space group")
        hall, symbol, *_ = _group(found.number)
        if hall != found.hall_number:
            found = spglib.get_symmetry_dataset(cell, symprec=symprec, hall_number=hall)
        if len(_settings) >= 64:
            _settings.pop(next(iter(_settings)))
        _settings[key] = Setting(
            found.number,
            symbol,
            hall,
            np.array(found.transformation_matrix),
            np.array(found.origin_shift),
            _PRIMITIVE[_centring(found.number, symbol)],
        )
    return _settings[key]


@lru_cache(maxsize=None)
def _reciprocal_translations(centring: str) -> np.ndarray:
    """Short reciprocal vectors in conventional coordinates."""
    vectors = np.linalg.inv(_PRIMITIVE[centring])
    span = np.arange(-4, 5)
    grid = np.stack(np.meshgrid(span, span, span, indexing="ij"), -1).reshape(-1, 3) @ vectors
    return grid[abs(grid).max(axis=1) <= 4 + _TOL]


def _locate(q, number: int, order: int):
    """Family, parameters and operation with k(parameters) W⁻¹ = q modulo G.

    Several solutions describe the same point, for example with parameters a
    and -a. The table refers to the first one in the zone, which has the
    smallest parameters and positive ones where possible.
    """
    _, symbol, rotations, _, families = _group(number)
    if order == 1:
        # A general point fits with every operation, and its single irrep has one name.
        general = next((f for f in families if len(f.free) == 3 and len(f.little) == 1), None)
        if general is not None and all(len(f.little) > 1 for f in families if f is not general):
            return general, q @ np.linalg.inv(general.free), 0
    shifts = _reciprocal_translations(_centring(number, symbol))
    # k = (q - G) W for every reciprocal vector and operation.
    images = np.einsum("gi,wij->wgj", q - shifts, rotations)
    for family in sorted(families, key=lambda f: len(f.free)):
        if len(family.little) != order:
            continue
        rest = images - family.constant
        parameters = rest @ np.linalg.pinv(family.free) if len(family.free) else np.zeros((*rest.shape[:2], 0))
        hits = np.argwhere(abs(rest - parameters @ family.free).max(axis=2) < _TOL)
        if len(hits):
            found = parameters[hits[:, 0], hits[:, 1]]
            # The last key of lexsort counts first.
            keys = [hits[:, 0], *(-np.round(found, 6)).T[::-1], np.round(abs(found).sum(axis=1), 6)]
            best = np.lexsort(keys)[0]
            return family, found[best], hits[best, 0]
    return None


def _place(setting: Setting, q, order: int):
    """Family, parameters and operation of a reduced wavevector whose little co-group has `order` elements."""
    # Fold q into the first cell of the standard primitive lattice.
    wave = setting.wavevector(np.asarray(q, float) - np.rint(q))
    wave = wave - np.rint(wave @ setting.primitive) @ np.linalg.inv(setting.primitive)
    return _locate(wave, setting.number, order)


def _bradley_cracknell_row(crystal, setting: Setting, family: _Family, parameters):
    """Point and numbers of Bradley and Cracknell for the irreps of a family.

    Their book divides some lines in two, one part inside the Brillouin zone
    and one on its surface. Both parts lie on one line of the table, shifted
    by a reciprocal vector g. The part with the shortest k - g is in the zone.
    """
    rows = _bradley_cracknell()[setting.number][family.letter]
    cell = crystal.lattice @ np.linalg.inv(setting.transformation)
    reciprocal = np.linalg.inv(cell)
    a, _, c = np.linalg.norm(cell, axis=0)
    zone = "a" if (a > c if setting.number < 143 else a * np.sqrt(1.5) > c) else "b"
    rows = [row for row in rows if row[3] in ("", zone)]
    k = family.constant + abs(np.asarray(parameters)) @ family.free
    lengths = np.linalg.norm((k - np.array([row[2] for row in rows])) @ reciprocal, axis=1)
    return rows[np.flatnonzero(lengths < lengths.min() * (1 + 1e-4) + 1e-12)[0]][:2]


def special_point(crystal, q, order: int, labels: str, symprec: float = 1e-5):
    """Name of a point of high symmetry in the system `labels`, or None for another point.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    q
        Reduced wavevector.
    order
        Number of operations in the little group of q.
    labels
        'BC' or 'Kovalev'.
    symprec
        Symmetry tolerance in Å.
    """
    setting = standard_setting(crystal, symprec)
    if not setting.fits_primitive():
        return None
    place = _place(setting, q, order)
    if place is None or len(place[0].free):
        return None
    if labels == "Kovalev":
        return _kovalev()[setting.number][place[0].letter][0]
    return _bradley_cracknell_row(crystal, setting, *place[:2])[0]


def irrep_names(crystal, q, operations, characters, *, labels="CDML", symprec=1e-5):
    """Standard names of irreps from their characters.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    q
        Reduced wavevector.
    operations
        Little group of q, a list of `Operation`.
    characters
        One row per irrep with the characters of {W|w} for functions of Bloch
        phase exp(2πi q·r), such as the values of `symmetry_report(...)["characters"]`.
    labels
        'CDML', 'Mulliken' for CDML names with Mulliken names at Γ, 'BC' for
        the names of Bradley and Cracknell, or 'Kovalev'.
    symprec
        Symmetry tolerance in Å.

    Returns
    -------
    list of str or None
        None if the table does not apply, as for a cell that is not primitive,
        for part of a little group, or for a line that Kovalev's tables lack.

    Notes
    -----
    In the table a translation t has the character exp(2πi k·t). A Bloch
    function has exp(-2πi q·t), so its characters are conjugated first.
    """
    if labels not in ("CDML", "Mulliken", "BC", "Kovalev"):
        raise ValueError("labels must be 'CDML', 'Mulliken', 'BC' or 'Kovalev'")
    setting = standard_setting(crystal, symprec)
    matrix, origin = setting.transformation, setting.origin
    if not setting.fits_primitive():
        return None
    _, _, rotations, translations, _ = _group(setting.number)
    place = _place(setting, q, len(operations))
    if place is None:
        return None
    family, parameters, arm = place
    k = family.constant + parameters @ family.free
    inverse = np.linalg.inv(matrix)
    turn, shift = rotations[arm], translations[arm]
    back = np.rint(np.linalg.inv(turn))
    index, phases = [], []
    for operation in operations:
        # {W|w} in the standard setting, then conjugated into the first arm.
        w = matrix @ operation.rotation @ inverse
        rotation = np.rint(w)
        if abs(w - rotation).max() > 1e-3:
            return None
        t = matrix @ operation.translation + origin - rotation @ origin
        t = back @ (rotation @ shift + t - shift)
        rotation = back @ rotation @ turn
        hit = np.flatnonzero((rotations[list(family.little)] == rotation).all((1, 2)))
        if len(hit) != 1:
            return None
        listed = translations[family.little[hit[0]]]
        cell = np.linalg.solve(setting.primitive, t - listed)
        if abs(setting.primitive @ (cell - np.rint(cell))).max() > 1e-2:
            return None
        index.append(hit[0])
        # The exact translation, free of the noise in the atomic positions.
        phases.append(np.exp(2j * np.pi * k @ (listed + setting.primitive @ np.rint(cell))))
    table = family.characters[:, index] * np.array(phases)
    overlap = np.conj(characters) @ table.conj().T / len(operations)
    best = abs(overlap).argmax(axis=1)
    exact = np.zeros_like(overlap)
    exact[np.arange(len(best)), best] = 1
    if abs(overlap - exact).max() > 1e-3:
        return None
    names = family.names
    if labels == "Mulliken" and family.letter == "GM":
        names = family.mulliken
    elif labels == "BC":
        point, serial = _bradley_cracknell_row(crystal, setting, family, parameters)
        names = [point + number for number in serial]
    elif labels == "Kovalev":
        row = _kovalev()[setting.number].get(family.letter)
        if row is None:
            return None
        names = [f"{row[0]}t{number}" for number in row[1]]
    return [names[i] for i in best]


def name_blocks(blocks, crystal, q, operations, *, labels="CDML", symprec=1e-5):
    """Replace the serial labels of `IrrepBlock` objects at q by standard names, in place.

    The serial labels '#1', '#2', … stay if the table does not apply.
    """
    # The matrices carry exp(2πi q·w). Without it the characters refer to {W|w} itself.
    phases = np.exp(-2j * np.pi * np.array([op.translation for op in operations]) @ np.asarray(q, float))
    characters = np.array([block.character for block in blocks]) * phases
    names = irrep_names(crystal, q, operations, characters, labels=labels, symprec=symprec)
    if names is not None:
        for block, name in zip(blocks, names, strict=True):
            block.label = name
    return blocks


def latex_symbol(name: str) -> str:
    r"""LaTeX form of the name of an irrep or wavevector, for figures.

    Parameters
    ----------
    name
        CDML name such as 'GM4-', BC name such as "T'1", Kovalev name such as 'k11t4', Mulliken name such as 'T1u', or point of a
        `BandPath` such as 'GM'.

    Examples
    --------
    >>> from irrephon import latex_symbol
    >>> latex_symbol("GM4-"), latex_symbol("DT5"), latex_symbol("T1u"), latex_symbol("GM")
    ('$\\Gamma_{4}^{-}$', '$\\Delta_{5}$', '$T_{1u}$', '$\\Gamma$')
    """
    cdml = re.fullmatch(r"([A-Z]{1,2})('?)(\d+)([+-]?)", name)
    if cdml:
        letter, prime, serial, parity = cdml.groups()
        return f"${_GREEK.get(letter, letter)}{prime}_{{{serial}}}" + (f"^{{{parity}}}$" if parity else "$")
    point = re.fullmatch(r"([A-Z]{1,2})(?:_(\d+))?", name)
    if point:
        letter, index = point.groups()
        return f"${_GREEK.get(letter, letter)}" + (f"_{{{index}}}$" if index else "$")
    kovalev = re.fullmatch(r"k(\d+)(?:t(\d+))?", name)
    if kovalev:
        index, serial = kovalev.groups()
        return f"$k_{{{index}}}" + (rf"\tau_{{{serial}}}$" if serial else "$")
    mulliken = re.fullmatch(r"([¹²]?)([ABET])(\d?[gu]?)('*)", name)
    if mulliken:
        mark, letter, index, primes = mulliken.groups()
        front = {"": "", "¹": "{}^{1}", "²": "{}^{2}"}[mark]
        return f"${front}{letter}" + (f"_{{{index}}}" if index else "") + primes + "$"
    return name
