"""Second and third strain derivatives of the graphene phonons, article Fig. 6(b, c).

`fit FOLDER` fits the third to fifth order on the 2×2 mesh from finished runs of
`dft/thesis/graphene` and saves the irreducible derivatives. `compare` needs
only the saved files. Strain is the trace of the in-plane strain tensor.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from dft.joint_archive import read_archive
from irrephon import read_order_plan
from irrephon.anharmonic.higher_strain import HigherStrainResponse
from irrephon.derivatives.interpolate import OrderInterpolator
from irrephon.derivatives.order import OrderMesh
from irrephon.io.order import fit_order_manifest

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fig6bc"
MESH = np.diag([2, 2, 1])
# Set: order and smallest step times √3, Å. Smaller steps of the fifth order carry more force noise.
SETS = {"sbb_n3_2x2": (3, 0), "sbb_n4_2x2": (4, 0), "cno_n4_2x2": (4, 0), "sbb_n5_2x2": (5, 0.055)}
POINTS = {"Γ": (0, 0, 0), "M": (1 / 2, 0, 0), "K": (1 / 3, 1 / 3, 0)}


def fit(raw):
    """Fit every set and save the derivatives with the error of the predicted holdout forces."""
    saved = {}
    for name, (order, smallest) in SETS.items():
        folder = Path(raw) / name
        plan = read_order_plan(folder)
        steps = json.loads((folder / "manifest.json").read_text())["steps"]
        use = [h for h in steps if h * np.sqrt(3) > smallest]
        result = fit_order_manifest(plan, folder, steps, fit_steps=use, select=True,
                                    residual_warn=None, residual_raise=None)
        saved[name] = dict(order=order, holdout_relative=float(result.holdout_relative),
                           coefficients=result.fit.coefficients.tolist())
        print(name, f"holdout error {result.holdout_relative:.1%}")
    (OUT / "derivatives.json").write_text(json.dumps(saved) + "\n")


def compare():
    saved = json.loads((OUT / "derivatives.json").read_text())
    archive = read_archive(ROOT.parent / "thesis/graphene/harmonic12")
    crystal, harmonic = archive.plan.model.crystal, archive.pairs(archive.fit())

    def tensor(name):
        return OrderMesh(crystal, MESH, saved[name]["order"]), np.array(saved[name]["coefficients"])

    cubic, quintic = OrderInterpolator(*tensor("sbb_n3_2x2")), tensor("sbb_n5_2x2")
    responses = {name: HigherStrainResponse(cubic, harmonic, tensor(name), quintic, dimensions=2)
                 for name in ("sbb_n4_2x2", "cno_n4_2x2")}
    rows = []
    for name, response in responses.items():
        for point, q in POINTS.items():
            values = response.modes(np.array(q), variable="trace").stiffness_derivatives
            rows += [(k, point, name, *np.sort(values[k - 1])) for k in (2, 3)]
    with (OUT / "fu_points.csv").open() as file:
        fu = [(int(r[0]), r[1], f"Fu {r[2]}", *map(float, r[3:])) for r in list(csv.reader(file))[1:]]
    with (OUT / "comparison.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["strain_order", "point", "source", *(f"value_{i}" for i in range(1, 7))])
        for r in sorted(rows + fu, key=lambda r: (r[0], "ΓMK".index(r[1]), r[2])):
            line = (*r[:3], *(int(round(v)) for v in r[3:]))
            writer.writerow(line)
            print(*line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "compare"])
    parser.add_argument("folder", nargs="?")
    args = parser.parse_args()
    if args.action == "fit":
        fit(args.folder)
    else:
        compare()
