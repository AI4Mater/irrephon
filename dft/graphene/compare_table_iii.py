"""Signed comparison of supplement Table III with the archived 3×3 graphene forces.

Fu gives neither the coupling coefficients of his table nor their signs. Two
sign conventions are inferred here from the comparison itself, see `reversed_sign`.
"""

import csv

import numpy as np

from irrephon.cubic_io import read_cubic_stencil

from .benchmark_3x3 import BASE, designs
from .fu_modes import coordinates


def reversed_sign(names, irreps, coupling):
    """Whether Fu's coupling has the opposite overall sign to `SymmetryCoordinates`.

    This holds when the coupling changes sign under exchange of two legs from
    one star, and for the (√3, -1) couplings of E2g at Γ Δ1 Δ4.
    """
    block = coupling[irreps]
    if names == ("Γ", "Δ1", "Δ4") and abs(block.ravel()[0]) > 1.5:
        return True
    if block.size == 1:
        for i, j in ((0, 1), (0, 2), (1, 2)):
            swapped = list(irreps)
            swapped[i], swapped[j] = swapped[j], swapped[i]
            other = coupling.get(tuple(swapped))
            if other is not None and np.allclose(other, -block):
                return True
        return False
    return block.shape == (2, 1, 2) and np.allclose(block[:, 0], -block[:, 0].T)


def main():
    train, stencil, _ = designs()
    model = train.cell.model
    y = read_cubic_stencil(stencil, BASE).intercept
    n = len(train.matrix)
    x, _ = train.fit(y[:n])
    table, rows, order = coordinates(model)
    fitted = table.values(x)[order]
    fu = np.array([row[3] for row in rows])
    flip = np.array(
        [
            reversed_sign(row[0], table.derivatives[i].irreps, table.couplings[i])
            for i, row in zip(order, rows, strict=True)
        ]
    )
    ours = np.where(flip, -fitted, fitted)
    with (BASE / "table_iii.csv").open("w", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["wavevectors", "irreps", "copy", "Fu_eV_A3", "fit_eV_A3", "delta_eV_A3", "sign_reversed"])
        for row, a, b, s in zip(rows, fu, ours, flip, strict=True):
            out.writerow([" ".join(row[0]), " ".join(row[1]), row[2], a, f"{b:.3f}", f"{b - a:.3f}", int(s)])
    scale = ours @ fu / (fu @ fu)
    print(f"{len(fu)} derivatives, {flip.sum()} with reversed coupling sign")
    print(f"relative difference {np.linalg.norm(ours - fu) / np.linalg.norm(fu):.2%}, best scale {scale:.3f}")
    print(f"relative difference after scaling {np.linalg.norm(ours - scale * fu) / np.linalg.norm(ours):.2%}")
    print(f"mean absolute difference {np.mean(abs(ours - fu)):.2f}, largest {max(abs(ours - fu)):.2f} eV/Å³")
    for i in np.flatnonzero(ours * fu < 0):
        print("opposite sign:", *rows[i][0], *rows[i][1], rows[i][2], fu[i], round(ours[i], 3))
    published = np.empty(model.count)
    published[order] = np.where(flip, -fu, fu)
    imported = table.coefficients(published)
    for name, part in (("training", slice(0, n)), ("holdout", slice(n, None))):
        errors = [np.linalg.norm(stencil.matrix[part] @ c - y[part]) / np.linalg.norm(y[part]) for c in (x, imported)]
        print(f"{name} third-order forces: fit {errors[0]:.2%}, Fu's table {errors[1]:.2%}")


if __name__ == "__main__":
    main()
