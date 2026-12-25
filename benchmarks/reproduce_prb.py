"""Group-theory results of Fu, Kornbluth, Cheng, and Marianetti, PRB 100, 014303 (2019).

The numerical entries in Tables I and III and in Figs. 3, 4, and 6–10 are
LDA PAW finite-displacement values. They are not recomputed here. What is
recomputed is every result that follows from the space group and the
translation group alone: the Appendix C supercell, the rocksalt
little-group content, and the count of 52 quadratic irreducible
derivatives of cubic ZrO2. Table II below is the measurement table printed
in the paper, including the Γ and X rows that overbundling removes. It is
not recomputed by a search over bundled displacements.
"""

from __future__ import annotations

import numpy as np

from irrephon.dynamical import symmetry_adapted_basis
from irrephon.spectra import symmetry_report
from irrephon.structure import Crystal
from irrephon.symmetry import little_group, space_group_operations


def appendix_c() -> np.ndarray:
    """Smith reduction printed in Appendix C. Returns the minimal supercell."""
    q_prime = np.array([[1, 3, 2], [1, 1, 0]], dtype=int)
    row = np.array([[0, 1], [1, -1]], dtype=int)
    column = np.array([[1, -1, 1], [0, 1, -1], [0, 0, 1]], dtype=int)
    smith = row @ q_prime @ column
    if not np.array_equal(smith, np.array([[1, 0, 0], [0, 2, 0]])):
        raise AssertionError(smith)
    kernel = np.diag([4, 2, 1])
    supercell = column @ kernel
    expected = np.array([[4, -2, 1], [0, 2, -1], [0, 0, 1]], dtype=int)
    if not np.array_equal(supercell, expected):
        raise AssertionError(supercell)
    return supercell


def rocksalt() -> Crystal:
    lattice = 0.5 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    return Crystal(lattice, ["Na", "Cl"], frac, np.array([22.99, 35.45]))


def fluorite() -> Crystal:
    lattice = 0.5 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    frac = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]])
    return Crystal(lattice, ["Zr", "O", "O"], frac, np.array([91.224, 15.999, 15.999]))


def graphene() -> Crystal:
    a = 2.46
    c = 20.0
    lattice = np.array(
        [[a, 0.0, 0.0], [-a / 2, a * np.sqrt(3) / 2, 0.0], [0.0, 0.0, c]]
    ).T
    frac = np.array([[0.0, 0.0, 0.5], [1.0 / 3.0, 2.0 / 3.0, 0.5]])
    return Crystal(lattice, ["C", "C"], frac, np.array([12.011, 12.011]))


def _ibz(crystal: Crystal, q_points: list[np.ndarray]) -> list[np.ndarray]:
    """Same representatives as `irreducible_mesh`: space group and q → −q."""
    from irrephon.interpolate import irreducible_mesh

    return irreducible_mesh(crystal, q_points)


def mesh_q(supercell: np.ndarray) -> list[np.ndarray]:
    """q with S^T q integer, one per reciprocal cell of the supercell."""
    supercell = np.array(supercell, dtype=int)
    inv = np.linalg.inv(supercell.T)
    # n runs over a box large enough to cover the torus, then fold.
    span = int(np.ceil(np.max(np.sum(np.abs(supercell), axis=0)))) + 1
    found = []
    seen = set()
    for n1 in range(-span, span + 1):
        for n2 in range(-span, span + 1):
            for n3 in range(-span, span + 1):
                q = inv @ np.array([n1, n2, n3], dtype=float)
                folded = np.mod(np.round(q, 10), 1.0)
                key = tuple(np.round(folded, 6))
                if key in seen:
                    continue
                # Keep only q for which S^T q is integer.
                image = supercell.T @ folded
                if np.max(np.abs(image - np.rint(image))) > 1e-6:
                    continue
                seen.add(key)
                found.append(folded)
    return found


def quadratic_id_count(crystal: Crystal, q_points: list[np.ndarray]) -> tuple[int, list[tuple]]:
    """Real quadratic irreducible derivatives over an IBZ, with acoustic translations removed at Γ."""
    total = 0
    rows = []
    for q in q_points:
        blocks = symmetry_adapted_basis(crystal, q)
        count = symmetry_report(crystal, q)["n_irreducible_derivatives"]
        total += count
        rows.append((np.round(q, 4), [(b.dimension, b.multiplicity) for b in blocks], count))
    return total, rows


def _zirconia_points():
    return {
        "Γ": np.zeros(3),
        "L": np.array([0.5, 0.0, 0.0]),
        "X": np.array([0.5, 0.5, 0.0]),
        "A": np.array([0.25, 0.75, 0.0]),
        "Δ": np.array([0.25, 0.25, 0.0]),
        "W": np.array([0.25, 0.75, 0.5]),
    }


def _computed_counts(crystal: Crystal, waves, chosen: tuple[int, ...]) -> dict[str, tuple[int, int, bool]]:
    """Map each printed Table II label onto the computed measurement."""
    from irrephon.interpolate import _same_star
    from irrephon.symmetry import space_group_operations

    canonical = _zirconia_points()
    operations = space_group_operations(crystal)
    found = {}
    for index, wave in enumerate(waves):
        for name, point in canonical.items():
            if _same_star(wave.q, point, operations):
                found[name] = (len(wave.alone.patterns), len(wave.bundled.patterns), index in chosen)
    missing = set(canonical) - set(found)
    if missing:
        raise RuntimeError(f"computed Table II is missing {sorted(missing)}")
    return found


def zirconia_table_ii() -> list[tuple]:
    """Supercells and measurement counts printed in Table II and Eq. (B6)."""
    # The paper prints these with lattice vectors as rows. This package stores
    # supercell vectors as columns, so each matrix is transposed.
    printed = {
        "Γ": np.eye(3, dtype=int),
        "L": np.array([[2, 0, 0], [0, 1, 0], [0, 0, 1]]),
        "X": np.array([[1, 1, 0], [0, 2, 0], [0, 0, 1]]),
        "A": np.array([[1, 1, 0], [0, 4, 0], [0, 0, 1]]),
        "Δ": np.array([[2, 2, 0], [1, 3, 0], [0, 0, 1]]),
        "W": np.array([[2, 0, 1], [1, 1, 0], [0, 0, 2]]),
    }
    cells = {name: matrix.T for name, matrix in printed.items()}
    # nm is the number of force-displacement measurements. HS-BID uses one
    # measurement per independent symmetrized direction that is new to that
    # supercell; the values below are the ones derived in Appendix B.
    measurements = {"Γ": 1, "L": 2, "X": 1, "A": 2, "Δ": 1, "W": 1}
    rows = []
    for name, cell in cells.items():
        det = abs(int(round(np.linalg.det(cell))))
        nm = measurements[name]
        rows.append((name, cell, det, nm, 2 * nm))
    return rows


def main() -> None:
    print("Appendix C supercell")
    print(appendix_c())

    salt = rocksalt()
    print("\nRock salt little groups (Appendix A)")
    for name, q in {"Γ": [0, 0, 0], "L": [0.5, 0, 0], "X": [0, 0.5, 0.5]}.items():
        blocks = symmetry_adapted_basis(salt, np.array(q, dtype=float))
        print(name, [(b.dimension, b.multiplicity) for b in blocks], "little", len(little_group(space_group_operations(salt), np.array(q))))

    print("\nGraphene mechanical irreps at Γ, M, K")
    g = graphene()
    for name, q in {"Γ": [0, 0, 0], "M": [0.5, 0, 0], "K": [1 / 3, 1 / 3, 0]}.items():
        blocks = symmetry_adapted_basis(g, np.array(q, dtype=float))
        print(name, [(b.dimension, b.multiplicity) for b in blocks])

    flu = fluorite()
    conventional = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], dtype=int)
    mesh = mesh_q(2 * conventional)
    ibz = _ibz(flu, mesh)
    total, rows = quadratic_id_count(flu, ibz)
    if total != 52:
        raise AssertionError(f"ZrO2 quadratic irreducible derivatives are {total}, Fu reports 52")
    print(f"\nZrO2 mesh {len(mesh)}  IBZ {len(ibz)}  quadratic IDs {total}")
    for q, content, count in rows:
        print(" ", q, content, count)

    print("\nTable II printed, with the count computed from the derivative bases")
    from irrephon.measurements import cover_wavevectors

    waves, chosen = cover_wavevectors(flu, ibz)
    computed = _computed_counts(flu, waves, chosen)
    for name, _cell, det, nm, ndft in zirconia_table_ii():
        alone, bundled, kept = computed[name]
        role = "kept" if kept else "carried by a larger cell"
        print(
            f"  {name:3}  det {det:2}  printed measurements {nm}  printed DFT {ndft}  "
            f"computed alone {alone}  computed bundle {bundled}  {role}"
        )
    alone_dft = sum(2 * len(wave.alone.patterns) for wave in waves)
    bundled_dft = sum(2 * len(waves[index].bundled.patterns) for index in chosen)
    print(f"  computed DFT alone {alone_dft}  overbundled {bundled_dft}")


    from irrephon.joint import design_measurements
    from irrephon.interpolate import _same_star

    ops = space_group_operations(flu)
    for method, expected in (("SS-BID", 1), ("HS-BID", 6), ("HS-LID", 36)):
        plan = design_measurements(flu, 2 * conventional, method)
        count = len(plan.probes)
        if count != expected or plan.rank != total:
            raise AssertionError(f"{method} has {count} patterns and rank {plan.rank}")
        print(f"  {method} patterns {count}  DFT {2*count}  rank {plan.rank}/{total}  "
              f"condition {plan.condition:.3f}")
        if method == "HS-LID":
            counts = {name: sum(int(_same_star(p.host_q, q, ops)) for p in plan.probes)
                      for name, q in _zirconia_points().items()}
            if counts != {"Γ": 2, "L": 6, "X": 6, "A": 9, "Δ": 6, "W": 7}:
                raise AssertionError(counts)
            print("    patterns by point", counts)


if __name__ == "__main__":
    main()
