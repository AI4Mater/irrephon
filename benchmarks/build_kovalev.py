"""Build `irrephon/symmetry/kovalev.txt` from table 1 of ISO-KOV.

Source: H. T. Stokes and B. J. Campbell, ISO-KOV, ISOTROPY Software Suite, https://iso.byu.edu.
Usage: python benchmarks/build_kovalev.py isokovtable1.html

The source equates full irreps of the space group: k9t1=LE1=LD1* says that the irrep k9t1 is the
complex conjugate of LD1. A translation t has the character exp(-2πi k·t) in Kovalev's tables, as for
a Bloch wave in irrephon, and exp(2πi k·t) in the CDML tables. irrephon therefore gives a mode the
CDML name N if its irrep is the conjugate of N. Its Kovalev name is that of the conjugate of N.
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from irrephon.symmetry import labels  # noqa: E402


def conjugates(number, family):
    """For each irrep N of a family, the irrep of the same family that is equivalent to N*.

    N* belongs to -k. If the star of k contains -k, its name is that at k. Otherwise it is the name at
    another point of the family, as a rule the one with the opposite parameters.
    """
    _, symbol, rotations, translations, _ = labels._group(number)
    shifts = labels._reciprocal_translations(labels._centring(number, symbol))
    values = np.array([0.137, 0.211, 0.071])[: len(family.free)]
    here = family.constant + values @ family.free
    images = []
    for i, turn in enumerate(rotations):
        rest = -here @ turn - shifts - family.constant
        found = rest @ np.linalg.pinv(family.free) if len(values) else np.zeros((len(shifts), 0))
        for parameters in found[abs(rest - found @ family.free).max(axis=1) < 1e-9]:
            images.append((abs(parameters - values).sum() > 1e-9, abs(parameters + values).sum() > 1e-9,
                           round(abs(parameters).sum(), 6), i, tuple(parameters)))  # fmt: skip
    if not images:
        raise ValueError(f"no conjugate for {family.letter} in group {number}")
    # The same point, then all parameters reversed, then the smallest ones. The order matters in one case, the
    # plane F of group 117, where CDML exchanges F1 and F2 if one of the two parameters changes its sign.
    *_, i, parameters = min(images)
    turn, back = rotations[i], np.rint(np.linalg.inv(rotations[i]))
    there = family.constant + np.array(parameters) @ family.free
    return _partners(family, rotations, translations, here, there, turn, translations[i], back)


def _partners(family, rotations, translations, here, there, turn, shift, back):
    """Match N* at -here, carried to `there` by {turn|shift}, with the irreps at `there`."""
    little = list(family.little)

    def characters(k):
        return family.characters * np.exp(2j * np.pi * np.array([k @ translations[i] for i in little]))

    index, phases = [], []
    for i in little:
        # g = {turn|shift} h {turn|shift}^-1 runs over the little group, and h = back g turn.
        rotation = turn @ rotations[i] @ back
        t = turn @ translations[i] + shift - rotation @ shift
        j = next(n for n, m in enumerate(little) if np.array_equal(rotations[m], rotation))
        index.append(j)
        phases.append(np.exp(2j * np.pi * there @ (t - translations[little[j]])))
    # χ_M(g) for every h of the list, against χ_N(h)*.
    overlap = abs(np.conj(characters(here)) @ (characters(there)[:, index] * phases).conj().T) / len(little)
    if abs(np.sort(overlap, axis=1)[:, -1] - 1).max() > 1e-6:
        raise ValueError(f"no conjugate for {family.letter}")
    return [family.names[n] for n in overlap.argmax(axis=1)]


def main(source, target):
    found = {}
    page = Path(source).read_text(encoding="utf-8")
    for number, setting, body in re.findall(r"<p>(\d+) \S+(?: ([KI]))?: (.*?)</p>", page, re.S):
        if setting == "K":
            continue  # Kovalev's own axes. The second list of these groups has those of the International Tables.
        names = found[int(number)] = defaultdict(list)
        for entry in body.split(","):
            kovalev, *cdml = entry.strip().split("=")
            point, serial = re.fullmatch(r"(k\d+)t(\d+)", kovalev).groups()
            names[cdml[-1]].append((int(point[1:]), serial))
    out = [
        "# Names of Kovalev for the irreps of cdml.txt, in the same order.",
        "# From H. T. Stokes and B. J. Campbell, ISO-KOV, ISOTROPY Software Suite, iso.byu.edu.",
        "# @group, then rows: CDML letter, number of the wavevector, numbers of the irreps.",
    ]
    for number in range(1, 231):
        out.append(f"@{number}")
        for family in labels._group(number)[4]:
            names = family.names
            if not any(name in found[number] or f"{name}*" in found[number] for name in names):
                print("not in Kovalev's tables:", number, family.letter)
                continue
            # A star says that the Kovalev irrep is N*. Without a star it is N.
            starred = [f"{name}*" in found[number] for name in names]
            wanted = [f"{name}*" for name in names] if all(starred) else list(names)
            if not all(starred):
                wanted = [f"{n}*" if s else c for n, s, c in zip(names, starred, conjugates(number, family))]
            values = [found[number][name] for name in wanted]
            if not all(values):
                raise ValueError(f"{number} {family.letter}: {wanted} {values}")
            # Some points are listed twice, as two arms of one star. The first one is kept.
            point = min(k for k, _ in values[0])
            serial = [dict(v)[point] for v in values]
            if len(set(serial)) != len(serial):
                raise ValueError(f"{number} {family.letter}: {serial}")
            out.append(f"{family.letter} k{point} {','.join(serial)}")
    Path(target).write_text("\n".join(out) + "\n")
    print(target, len(out), "lines", Path(target).stat().st_size, "bytes")


if __name__ == "__main__":
    main(sys.argv[1], Path(__file__).parents[1] / "irrephon/symmetry/kovalev.txt")
