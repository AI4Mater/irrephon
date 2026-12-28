"""Build `irrephon/symmetry/cdml.txt` from the ISO-IR tables.

Usage: python benchmarks/build_irrep_table.py CIR_data.txt data_irreps.txt

`CIR_data.txt` is the table of complex irreps of H. T. Stokes and B. J. Campbell,
https://iso.byu.edu/irtables.php (version 1.1.1). Its labels follow Cracknell,
Davies, Miller and Love (CDML). `data_irreps.txt` belongs to FROZSL of the same
authors, https://iso.byu.edu/frozsl.php, and gives the Mulliken names at Γ.

The source holds matrices of full stars. The result keeps the first arm only, and
of its small irreps only the characters, without the phase of the translation.
"""

import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import spglib

CODES = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
HEADER = re.compile(r'\s*\d+\s+(\d+)\s+"([^"]*)"\s+"([^"]*)"(.*)')


def read_irreps(path):
    """Yield (group, symbol, label, k constant, k free, rotations, translations, little, characters)."""
    lines = Path(path).read_text().split("\n")[3:]
    starts = [i for i, line in enumerate(lines) if '"' in line] + [len(lines)]
    for first, last in zip(starts, starts[1:]):
        found = HEADER.match(lines[first])
        size, _, arms, _, order = map(int, found[4].split())
        numbers = np.array(re.sub(r"[(),]", " ", " ".join(lines[first + 1 : last])).split(), float)
        k = numbers[: 16 * arms].reshape(arms, 4, 4)
        special = not k[:, 1:, :3].any()
        rows = numbers[16 * arms :].reshape(order, -1)
        affine = rows[:, :16].reshape(order, 4, 4)
        rotations, shifts = affine[:, :3, :3] / affine[:, 3:, 3:], affine[:, :3, 3] / affine[:, 3:, 3]
        body = rows[:, 16 if special else 20 :]
        matrices = (body[:, ::2] + 1j * body[:, 1::2]).reshape(order, size, size)
        small = size // arms
        little = np.flatnonzero(abs(matrices[:, :small, small:]).max((1, 2), initial=0) < 1e-6)
        constant = k[0, 0, :3] / k[0, 0, 3]
        free = np.array([row[:3] / row[3] for row in k[0, 1:] if row[:3].any()]).reshape(-1, 3)
        # χ({W|w}) = strip(W) exp(2πi k·w). A general k stores its own translation part.
        phase = -shifts if special else rows[:, 16:19] / rows[:, 19:20] - shifts
        if abs(phase[little] @ free.T).max(initial=0) > 1e-9 and not special:
            raise ValueError("a phase depends on the free parameters")
        characters = np.trace(matrices[little][:, :small, :small], axis1=1, axis2=2)
        characters = characters * np.exp(2j * np.pi * phase[little] @ constant)
        yield int(found[1]), found[2].strip(), found[3].strip(), constant, free, rotations, shifts, little, characters


def read_mulliken(path):
    """{(group, label): Mulliken name} at Γ. Joined pairs of complex irreps are split into ¹E and ²E."""
    text = Path(path).read_text()

    def column(name):
        body = re.search(rf"^{name}\s*\n(.*?)(?=^[a-z])", text, re.S | re.M)[1]
        return [x.strip() for x in re.findall(r'"([^"]*)"', body)] or body.split()

    names = {}
    for group, label, name in zip(column("irrep_space_group"), column("irrep_label"), column("irrep_label_pg")):
        parts = re.findall(r"GM\d[+-]?", label)
        name = name.rstrip("*")
        if 168 <= int(group) <= 176:
            # FROZSL exchanges E1 and E2 in 6 and 6/m. E1 has the character +1 for C6, as in its table of 622.
            name = name.translate(str.maketrans("12", "21"))
        for mark, part in zip("¹²" if len(parts) == 2 else ("",), parts):
            names[int(group), part] = mark + name
    return names


def hall_number(group, rotations, shifts):
    """Setting of spglib with exactly these operations."""
    for hall in range(1, 531):
        if spglib.get_spacegroup_type(hall).number != group:
            continue
        known = spglib.get_symmetry_from_database(hall)
        if all(
            any(
                np.array_equal(w, r) and abs(t - s - np.rint(t - s)).max() < 1e-6
                for w, t in zip(known["rotations"], known["translations"])
            )
            for r, s in zip(rotations, shifts)
        ):
            return hall
    raise ValueError(f"no setting of group {group} matches")


def main(source, frozsl):
    mulliken = read_mulliken(frozsl)
    values, lines, group, family = [], [], None, None
    for number, symbol, label, constant, free, rotations, shifts, little, characters in read_irreps(source):
        if number != group:
            group, family = number, None
            operations = " ".join(
                "".join(str(int(x) + 1) for x in w.ravel()) + "/" + ",".join(str(round(24 * x)) for x in s)
                for w, s in zip(rotations, shifts)
            )
            lines += [f"@{number} {hall_number(number, rotations, shifts)} {symbol}", operations]
        letter, serial = re.fullmatch(r"([A-Z]+)(\d[+-]?)", label).groups()
        if letter != family:
            family = letter
            wave = ";".join(",".join(str(Fraction(x).limit_denominator(12)) for x in row) for row in [constant, *free])
            lines.append(f"&{letter} {wave} {''.join(CODES[i] for i in little)}")
        word = ""
        for c in characters:
            near = [i for i, v in enumerate(values) if abs(v - c) < 1e-4]
            if not near:
                values.append(c)
            word += CODES[near[0] if near else len(values) - 1]
        lines.append(f"{serial} {word}" + (f" {mulliken[number, label]}" if letter == "GM" else ""))
    # The source rounds to five digits. All values are sums of two exact ones.
    exact = [0, *(a * np.sqrt(b) / 2 for a in range(1, 13) for b in (1, 2, 3))]

    def sharpen(x):
        return np.sign(x) * min(exact, key=lambda e: abs(e - abs(x)))

    table = [complex(sharpen(v.real), sharpen(v.imag)) for v in values]
    if max(abs(a - b) for a, b in zip(table, values)) > 1e-4:
        raise ValueError("unexpected character")
    head = [
        "# Characters of the small irreps of the 230 space groups with the labels of Cracknell, Davies, Miller and Love.",
        "# Derived by benchmarks/build_irrep_table.py from ISO-IR (2011 version, file of 2022) and FROZSL,",
        "# H. T. Stokes, D. M. Hatch and B. J. Campbell, ISOTROPY Software Suite, iso.byu.edu.",
        "# Please cite H. T. Stokes, B. J. Campbell and R. Cordes, Acta Cryst. A 69, 388 (2013).",
        "# @group hall symbol, then its operations: rotation entries plus 1, translation in 1/24.",
        "# &letter k0;free directions, then the operations of the little group.",
        "# irrep, code of each character without exp(2πi k·w), Mulliken name at Γ.",
        "= " + " ".join(f"{v.real:.12g},{v.imag:.12g}" for v in table),
    ]
    target = Path(__file__).parents[1] / "irrephon" / "symmetry" / "cdml.txt"
    target.write_text("\n".join(head + lines) + "\n", encoding="utf-8")
    print(target, target.stat().st_size, "bytes,", len(table), "values")


if __name__ == "__main__":
    main(*sys.argv[1:])
