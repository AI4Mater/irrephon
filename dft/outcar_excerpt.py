"""Keep the results that the readers use from a VASP OUTCAR.

The excerpt holds the convergence markers, energies, lattice, forces and
dielectric tensors. It leaves out the POTCAR headers, which VASP licenses.

    python -m dft.outcar_excerpt OUTCAR excerpt
"""

import re
import sys
from pathlib import Path

# First line of each block and its length, or what ends it.
BLOCKS = (
    (r"Iteration\s+\d+\(\s*1\)", 1),
    (r"aborting loop", 1),
    (r"free\s+energy\s+TOTEN", 1),
    (r"^\s*direct lattice vectors", 4),
    (r"TOTAL-FORCE", "drift"),
    (r"MACROSCOPIC STATIC DIELECTRIC TENSOR", 6),
    (r"BORN EFFECTIVE CHARGES \(including", "ions"),
    (r"Elapsed time \(sec\)", 1),
)


def excerpt(text):
    lines = text.splitlines()
    first = next(i for i, line in enumerate(lines) if re.search(BLOCKS[0][0], line))
    kept = [f"Excerpt of an OUTCAR from {lines[0].split()[0]}"]
    i = first
    while i < len(lines):
        match = [size for pattern, size in BLOCKS if re.search(pattern, lines[i])]
        if not match:
            i += 1
            continue
        size = match[0]
        if size == "drift":
            size = next(j for j, line in enumerate(lines[i:]) if "total drift" in line) + 1
        elif size == "ions":
            rows = (j for j, line in enumerate(lines[i + 2 :], 2) if not re.match(r"\s*(ion\s+)?\d", line))
            size = next(rows)
        kept += lines[i : i + size]
        i += size
    return "\n".join(line.rstrip() for line in kept) + "\n"


if __name__ == "__main__":
    source, target = map(Path, sys.argv[1:])
    target.write_text(excerpt(source.read_text(errors="replace")))
