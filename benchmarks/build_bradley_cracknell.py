"""Build `irrephon/symmetry/bradley_cracknell.txt` from the published correspondence of names.

Source: supplementary material, section 3, of G.-B. Liu, M. Chu, Z. Zhang, Z.-M. Yu and Y. Yao,
Comput. Phys. Commun. 265, 107993 (2021), https://doi.org/10.1016/j.cpc.2021.107993.
Usage: python benchmarks/build_bradley_cracknell.py SUPPLEMENT.pdf
The program pdftotext of Poppler reads the file.
"""

import html
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from irrephon.symmetry import labels  # noqa: E402

GREEK = {"Γ": "GM", "Λ": "LD", "Σ": "SM", "Δ": "DT"}
# One irrep: CDML name, dimension, BC name, then the Mulliken name and the reality, which are skipped.
IRREP = re.compile(
    r"(?<![-\w])([A-Z]{1,2})(\d{1,2})([+-]?)\s+(\d)\s+([A-ZΓΛΣΔ]{1,2})( ?')?([+-]?)(\d{1,2})([+-]?)(?![\w′])"
    r"(?:\s+(?:[1-4] ?)?[ABETFH]\d? ?\d?[gu]?[′″]?\d?\s+[x123](?=\s|$))?"
)
# Numbers that the text of the PDF loses, read from its pages. The order is that of the CDML numbers.
LOST = {
    (83, "", "LD", "LD"): "1 3 4 2", (85, "", "GM", "GM"): "1+ 1- 2+ 2- 3+ 3- 4+ 4-",
    (87, "a", "LD", "LD"): "1 3 4 2", (87, "b", "LD", "LD"): "1 3 4 2",
    (88, "a", "LD", "LD"): "1 3 2 4", (88, "b", "LD", "LD"): "1 3 2 4",
    (123, "", "DT", "DT"): "1 3 2 4",
    **{(g, "", "GM", "GM"): "1+ 1- 3+ 3- 2+ 2- 4+ 4- 5+ 5-" for g in (124, 127, 128)},
    (175, "", "DT", "DT"): "1 4 5 2 6 3", (176, "", "DT", "DT"): "1 4 5 2 6 3",
    (192, "", "GM", "GM"): "1+ 1- 2+ 2- 4+ 4- 3+ 3- 6+ 6- 5+ 5-",
    (194, "", "R", "R"): "2 4 1 3",
    (198, "", "GM", "GM"): "1 2 3 4", (199, "", "GM", "GM"): "1 2 3 4",
}  # fmt: skip


def linear_map(text, primitive):
    """Matrix from conventional coordinates to those of the BC primitive cell, from the row GP of the table."""
    rows = []
    for part in text.split(","):
        part = re.sub(r"^\W*1\s|[^-+\duvw]", "", part)
        terms = re.findall(r"([+-]?)(\d?)([uvw])", part)
        rows.append([sum(int((sign or "+") + (n or "1")) for sign, n, x in terms if x == y) for y in "uvw"])
    rows = np.array(rows, float)
    # The denominators are left out. The map has to carry the reciprocal lattice to all integers.
    for i, row in enumerate(rows):
        rows[i] /= np.gcd.reduce(np.rint(abs(row @ np.linalg.inv(primitive.T))).astype(int))
    if not np.isclose(abs(np.linalg.det(rows @ np.linalg.inv(primitive.T))), 1):
        raise ValueError(f"no lattice map in {text}: {rows.tolist()}")
    return rows


def read_points(page, primitive):
    """BC points and reciprocal vectors {CDML letter: [(point, vector)]} from the word positions of a page."""
    words = [(float(x), (float(top) + float(low)) / 2, html.unescape(text)) for x, top, low, text in
             re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="[\d.]+" yMax="([\d.]+)">(.*?)</word>', page)]
    head = next(y for x, y, text in words if text == "BCSconv")
    column = {text: x - 1 for x, y, text in words if y == head}
    end = next((y for x, y, text in words if text == "No." and y > head), np.inf)
    points, change = defaultdict(list), None
    for left, base, letter in words:
        if not (abs(left - column["BCS"]) < 3 and head < base < end):
            continue
        near = sorted(w for w in words if abs(w[1] - base) < 1.5)
        point = "".join(t for x, _, t in near if column["BC"] <= x < column["BCprim"]).rstrip("*∗")
        vector = "".join(t for x, _, t in near if x >= column["gn"])
        try:
            vector = [int(x) for x in vector.strip("{}").split(",")] if vector else [0, 0, 0]
        except ValueError:
            vector = [np.nan] * 3
        points[letter].append((_ascii(point), vector))
        if letter == "GP":
            # Numerators stand higher. Digits up there belong to fractions, also to those of the row above.
            upper = sorted(w for w in words if abs(w[1] - base) < 1.5 or (-6 < w[1] - base < 0 and not w[2].isdigit()))
            change = linear_map(" ".join(t for x, _, t in upper if column["BCStoBCprim"] <= x < column["BC"]), primitive)
    inverse = np.linalg.inv(change)
    return {k: [(p, inverse @ g) for p, g in v] for k, v in points.items()}


def read_numbers(lines):
    """Numbers {CDML letter: {BC point: {CDML name: number}}} from the lines of a section."""
    numbers, table = defaultdict(lambda: defaultdict(dict)), False
    for line in lines:
        if "(double)" in line:
            break
        table = table or bool(re.match(r"\s*No\. \d+ {2,}\S", line))
        if table:
            for m in IRREP.finditer(line):
                numbers[m[1]][_ascii(m[5]) + ("'" if m[6] else "")][m[1] + m[2] + m[3]] = m[8] + (m[7] or m[9])
    return numbers


def _ascii(point):
    return GREEK.get(point[0], point[0]) + point[1:]


def complete(found, names, key):
    """Numbers in the order of the CDML names. A single lost number is the one that no other irrep has."""
    if key in LOST:
        return LOST[key].split()
    values = [found.get(name) for name in names]
    signed = any(v and v[-1] in "+-" for v in values)
    count = len(names) // 2 if signed else len(names)
    pool = [f"{i + 1}{s}" for i in range(count) for s in ("+-" if signed else [""])]
    rest = [v for v in pool if v not in values]
    if values.count(None) == 1 and len(rest) == 1:
        values[values.index(None)] = rest[0]
    if sorted(map(str, values)) != sorted(pool):
        raise ValueError(f"{key}: {values}")
    return values


def sections(pdf):
    """Space group, type of the zone, points and numbers of every section."""
    lines = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, text=True, check=True).stdout
    lines = lines.replace("\f", "\n").split("\n")
    pages = subprocess.run(["pdftotext", "-bbox", pdf, "-"], capture_output=True, text=True, check=True).stdout
    pages = [page for page in pages.split("<page ") if ">BCStoBCprim</word>" in page and ">rot</word>" in page]
    heads = [(i, int(m[1]), m[2] or "") for i, line in enumerate(lines)
             if (m := re.match(r"\s*No\. (\d+) ,(?:.*BZ type \((\w)\))?", line))]  # fmt: skip
    for (i, number, zone), (end, *_), page in zip(heads, [*heads[1:], (len(lines),)], pages, strict=True):
        primitive = labels._PRIMITIVE[labels._centring(number, labels._group(number)[1])]
        yield number, zone, read_points(page, primitive), read_numbers(lines[i:end])


def rows_of_group(number, found):
    """Rows (letter, point, numbers, vector, zone) of a group from its sections {zone: [(letter, point, ...)]}."""
    rows = list(dict.fromkeys(row for section in found.values() for row in section))
    result = []
    for row in rows:
        others = {r[2] for r in rows if r[:2] == row[:2]}
        zones = [zone for zone, section in found.items() if row in section]
        # In tetragonal and trigonal groups two vectors of the same length can lead to other numbers.
        result.append((*row, zones[0] if number > 74 and len(others) > 1 else ""))
    letters = list(dict.fromkeys(row[0] for row in rows))
    return sorted(result, key=lambda row: (letters.index(row[0]), any(row[3])))


def main(pdf, target):
    groups = defaultdict(dict)
    for number, zone, points, numbers in sections(pdf):
        rows = groups[number][zone] = []
        for family in labels._group(number)[4]:
            k = family.letter
            for point, vector in points[k]:
                if np.isnan(vector).any():
                    # Misprinted as 10/9. The other groups of the same lattice give the vector.
                    vector = np.array([0, 1, -1] if number < 143 else [0, 0, 0])
                if abs(vector - np.rint(vector)).max() > 1e-9:
                    raise ValueError(f"{number}{zone} {k}: {vector}")
                values = complete(numbers[k][point], family.names, (number, zone, k, point))
                rows.append((k, point, ",".join(values), tuple(int(x) for x in np.rint(vector))))
    out = [
        "# Names of Bradley and Cracknell for the irreps of cdml.txt, in the same order.",
        "# From G.-B. Liu, M. Chu, Z. Zhang, Z.-M. Yu and Y. Yao, Comput. Phys. Commun. 265, 107993 (2021).",
        "# @group, then rows: CDML letter, BC point, numbers of the irreps, reciprocal vector g if not zero,",
        "# type of the Brillouin zone if it matters. A letter with several rows is a line with several names,",
        "# and the row with the shortest k - g applies. UN and GP are points without a name in the book.",
    ]
    for number, found in groups.items():
        out.append(f"@{number}")
        for letter, point, numbers, vector, zone in rows_of_group(number, found):
            shift = ",".join(map(str, vector)) if any(vector) else ""
            out.append(" ".join(filter(None, (letter, point, numbers, shift, zone))))
    Path(target).write_text("\n".join(out) + "\n")
    print(target, len(groups), "groups", len(out), "lines", Path(target).stat().st_size, "bytes")


if __name__ == "__main__":
    main(sys.argv[1], Path(__file__).parents[1] / "irrephon/symmetry/bradley_cracknell.txt")
