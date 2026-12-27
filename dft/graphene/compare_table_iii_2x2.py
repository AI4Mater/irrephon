"""Signed comparison of supplement Table III with the 2×2 graphene forces.

Two of Fu's conventions for Γ M M, with both M at the same point, are inferred
here from the comparison itself. The (√3, -1) couplings of E2g have the opposite
sign to ours, as on the 3×3 mesh. Entries with two different M modes are printed
at twice the derivative of `SymmetryCoordinates`.
"""

import csv

import numpy as np

from irrephon.io.order import fit_order_manifest

from ..thesis.prepare import ROOT
from ..thesis.remaining import graphene_plan, graphene_steps
from .fu_modes import coordinates

SET = "sbb_n3_2x2"


def convention(points, irreps):
    """Fu's printed value divided by our derivative."""
    if points[1] != points[2]:
        return 1
    if irreps[1] != irreps[2]:
        return 2
    return -1 if points[0] == "Γ" and points[1] != "Γ" and irreps[0] == "E2g" else 1


def main():
    plan, root = graphene_plan(SET), ROOT / "graphene" / SET
    result = fit_order_manifest(plan, root, graphene_steps(SET))
    x = result.fit.coefficients
    table, rows, order = coordinates(plan.model)
    factor = np.array([convention(row[0], row[1]) for row in rows])
    fu = np.array([row[3] for row in rows])
    ours = factor * table.values(x)[order]
    with (root / "table_iii.csv").open("w", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["wavevectors", "irreps", "copy", "Fu_eV_A3", "fit_eV_A3", "delta_eV_A3", "convention_factor"])
        for row, a, b, f in zip(rows, fu, ours, factor, strict=True):
            out.writerow([" ".join(row[0]), " ".join(row[1]), row[2], a, f"{b:.3f}", f"{b - a:.3f}", f])
    scale = ours @ fu / (fu @ fu)
    print(f"{len(fu)} derivatives, {np.sum(ours * fu > 0)} with the same sign, holdout {result.holdout_relative:.2%}")
    print(f"relative difference {np.linalg.norm(ours - fu) / np.linalg.norm(fu):.2%}, best scale {scale:.3f}")
    print(f"relative difference after scaling {np.linalg.norm(ours - scale * fu) / np.linalg.norm(ours):.2%}")
    for label, f in (("with the factor of two removed", factor), ("as printed", np.sign(factor))):
        published = np.empty(len(fu))
        published[order] = fu / f
        error = np.linalg.norm(table.coefficients(published) - x) / np.linalg.norm(x)
        print(f"Fu's table as force constants, {label}: {error:.2%}")


if __name__ == "__main__":
    main()
