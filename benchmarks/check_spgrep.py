"""Compare the decomposition of the displacements with the irreps of spgrep.

spgrep builds all irreps of a little group from the operations alone. irrephon
splits the matrices of the atomic displacements and never sees an irrep table.
Both must find the same irreps, the same number of copies and the same
subspaces. The projector onto all copies of one irrep does not depend on the
choice of partners, so it can be compared entry by entry.

Run `python -m benchmarks.check_spgrep`. It needs spgrep and takes about a
minute per process; `--part 0/6` to `--part 5/6` divide the work.
"""

import argparse
from collections import Counter

import numpy as np
import spglib

from irrephon.symmetry.mechanical import mechanical_matrix
from irrephon.symmetry.reduce import assign_time_reversal, reduce_representation
from irrephon.symmetry.structure import Crystal, diamond
from irrephon.symmetry.operations import little_group, space_group_operations

POINTS = [(0, 0, 0), (0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5),
          (0.5, 0.5, 0.5), (1 / 3, 1 / 3, 0), (1 / 3, 1 / 3, 0.5), (0.25, 0.25, 0.25), (0, 0, 0.21), (0.25, 0.75, 0.5)]


def compare(crystal, q, tol=1e-5):
    """(dimension, copies) of every irrep and the largest projector difference.

    Raises RuntimeError if the two programs disagree. Irreps that do not occur
    in the displacements are listed with zero copies.
    """
    from spgrep.core import get_spacegroup_irreps_from_primitive_symmetry as spgrep_irreps

    q = np.asarray(q, float)
    operations = space_group_operations(crystal)
    rotations = np.array([op.rotation for op in operations], dtype="intc")
    translations = np.array([op.translation for op in operations])
    irreps, mapping = spgrep_irreps(rotations, translations, q)
    little = [operations[i] for i in mapping]
    if {id(op) for op in little} != {id(op) for op in little_group(operations, q)}:
        raise RuntimeError(f"different little groups at {q}")
    matrices = [mechanical_matrix(crystal, op, q, translation_phase="cell") for op in little]
    blocks = reduce_representation(matrices)
    projectors = [block.basis @ block.basis.conj().T for block in blocks]

    listed, worst, matched = [], 0.0, set()
    for irrep in irreps:
        dimension = irrep.shape[1]
        character = np.trace(irrep, axis1=1, axis2=2)
        projector = dimension / len(little) * np.einsum("g,gij->ij", character.conj(), np.array(matrices))
        copies = round(np.trace(projector).real / dimension)
        listed.append((dimension, copies))
        if not copies:
            continue
        errors = [np.abs(projector - ours).max() for ours in projectors]
        best = int(np.argmin(errors))
        if errors[best] > tol or (blocks[best].dimension, blocks[best].multiplicity) != (dimension, copies):
            raise RuntimeError(f"irrep of dimension {dimension} with {copies} copies has no counterpart at {q}")
        matched.add(best)
        worst = max(worst, errors[best])
    if len(matched) != len(blocks) or sum(d * m for d, m in listed) != 3 * crystal.n_atoms:
        raise RuntimeError(f"the irreps do not account for all displacements at {q}")
    return sorted(listed), worst


def compare_time_reversal(crystal, q):
    """Compare the degeneracies including time reversal, where q and −q are equivalent.

    Returns False if the comparison does not apply. Every irrep has to occur in
    the displacements, because spgrep lists them all.
    """
    from spgrep.core import get_spacegroup_irreps_from_primitive_symmetry as spgrep_irreps

    q = np.asarray(q, float)
    if not np.allclose(2 * q, np.rint(2 * q)) or any(copies == 0 for _, copies in compare(crystal, q)[0]):
        return False
    operations = space_group_operations(crystal)
    matrices = [mechanical_matrix(crystal, op, q, translation_phase="cell") for op in little_group(operations, q)]
    blocks = assign_time_reversal(reduce_representation(matrices), matrices, q, crystal=crystal, operations=operations)
    ours, pairs = [], Counter()
    for block in blocks:
        doubled = block.corep_dimension != block.dimension
        if doubled and np.abs(block.character.imag).max() > 1e-5:
            pairs[block.corep_dimension] += 1  # two different irreps share one set
        else:
            ours.append(block.corep_dimension)
    for dimension, count in pairs.items():
        ours += [dimension] * (count // 2)
    real, _ = spgrep_irreps(np.array([op.rotation for op in operations], dtype="intc"),
                            np.array([op.translation for op in operations]), q, real=True)
    theirs = sorted(irrep.shape[1] for irrep in real)
    if sorted(ours) != theirs:
        raise RuntimeError(f"degeneracies {sorted(ours)} and {theirs} differ at {q}")
    return True


def general_crystal(number, rng):
    """Primitive crystal of space group `number` with atoms in general positions."""
    hall = next(h for h in range(1, 531) if spglib.get_spacegroup_type(h).number == number)
    symmetry = spglib.get_symmetry_from_database(hall)
    rotations, translations = symmetry["rotations"], symmetry["translations"]
    # Averaging a random metric over the rotations gives a cell of the right shape.
    cell = np.diag([5.0, 6.1, 7.3]) + 0.6 * rng.normal(size=(3, 3))
    metric = np.mean([r.T @ cell.T @ cell @ r for r in rotations], axis=0)
    lattice = np.linalg.cholesky(metric).T
    orbits = 2 if len({r.tobytes() for r in rotations}) <= 16 else 1
    frac, kinds = [], []
    for kind in range(orbits):
        x = rng.uniform(0.03, 0.97, 3)
        frac += [(r @ x + t) % 1 for r, t in zip(rotations, translations, strict=True)]
        kinds += [kind] * len(rotations)
    lattice, frac, kinds = spglib.find_primitive((lattice.T, frac, kinds), symprec=1e-4)
    if spglib.get_symmetry_dataset((lattice, frac, kinds), symprec=1e-5).number != number:
        raise RuntimeError(f"the random crystal does not have space group {number}")
    return Crystal(lattice.T, ["AB"[k] for k in kinds], frac, [10.0 + 10 * k for k in kinds])


def named_crystals():
    """Rutile, graphene, diamond and wurtzite at points where irreps are easily confused."""
    u, a, c, z = 0.305, 3.11, 4.98, 0.382
    rutile = Crystal(np.diag([4.594, 4.594, 2.959]), ["Ti"] * 2 + ["O"] * 4,
                     [[0, 0, 0], [0.5, 0.5, 0.5], [u, u, 0], [-u, -u, 0], [0.5 - u, 0.5 + u, 0.5], [0.5 + u, 0.5 - u, 0.5]],
                     [47.87] * 2 + [16.0] * 4)
    hexagonal = np.array([[1, -0.5, 0], [0, np.sqrt(3) / 2, 0], [0, 0, 1]])
    graphene = Crystal(hexagonal @ np.diag([2.46, 2.46, 20]), ["C"] * 2,
                       [[1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]], [12.011] * 2)
    wurtzite = Crystal(hexagonal @ np.diag([a, a, c]), ["Al"] * 2 + ["N"] * 2,
                       [[1 / 3, 2 / 3, 0], [2 / 3, 1 / 3, 0.5], [1 / 3, 2 / 3, z], [2 / 3, 1 / 3, 0.5 + z]],
                       [26.98] * 2 + [14.007] * 2)
    return [("rutile X", rutile, (0.5, 0, 0)), ("rutile A", rutile, (0.5, 0.5, 0.5)),
            ("graphene K", graphene, (1 / 3, 1 / 3, 0)), ("diamond X", diamond(), (0.5, 0, 0.5)),
            ("diamond W", diamond(), (0.5, 0.25, 0.75)), ("wurtzite A", wurtzite, (0, 0, 0.5)),
            ("wurtzite H", wurtzite, (1 / 3, 1 / 3, 0.5))]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", default="0/1", help="k/n: every n-th space group, starting from k")
    part, parts = map(int, parser.parse_args().part.split("/"))
    for name, crystal, q in named_crystals():
        irreps, worst = compare(crystal, q)
        print(f"{name:11s} (dimension, copies): {irreps}  projector difference {worst:.0e}")
    cases = reversal = 0
    largest = 0.0
    numbers = [n for n in range(1, 231) if n % parts == part]
    for number in numbers:
        crystal = general_crystal(number, np.random.default_rng(number))
        for q in POINTS:
            largest = max(largest, compare(crystal, q)[1])
            cases += 1
            reversal += compare_time_reversal(crystal, q)
    print(f"{len(numbers)} space groups, {cases} cases agree, largest projector difference {largest:.0e}")
    print(f"{reversal} cases with time reversal agree")


if __name__ == "__main__":
    main()
