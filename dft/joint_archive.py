"""Harmonic force calculations archived in the "joint-1" layout of version 0.1.0.

Every pattern has one folder for each sign, p000_plus, p000_minus and so on.
manifest.json holds the crystal, the mesh, the patterns and their largest
displacement. New calculations use `write_order_inputs`.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from irrephon.fitting import amplitude_for_displacement, read_geometry, supercell_crystal, vasp_site_permutation
from irrephon.order import OrderMesh
from irrephon.order_design import OrderPlan
from irrephon.structure import Crystal


@dataclass
class JointArchive:
    """Patterns and central differences in the row order of `plan`.

    `labels` names the pattern behind each block of rows. `ratios` holds the
    even part of each signed pair divided by its odd part.
    """

    plan: OrderPlan
    response: np.ndarray
    labels: list
    ratios: dict

    def fit(self, **limits):
        """`OrderFit` of all patterns together."""
        return self.plan.fit(self.response, **limits)

    def pairs(self, fit):
        """Harmonic pair force constants in eV/Å²."""
        return self.plan.model.pairs(fit.coefficients)


def read_plan(directory):
    """Plan, labels and largest displacement of an archive, without forces."""
    data = json.loads((Path(directory) / "manifest.json").read_text())
    if data["format"] != "joint-1":
        raise ValueError("expected a joint-1 manifest")
    crystal = Crystal(np.array(data["lattice"]), data["species"], np.array(data["frac"]), np.array(data["masses"]))
    model = OrderMesh(crystal, np.array(data["mesh"]), 2)
    probes = [(np.array(p["supercell"], int), np.array(p["pattern"], float)) for p in data["probes"]]
    plan = OrderPlan.from_patterns(model, probes, data["method"])
    # The plan groups the patterns by supercell, in order of first appearance.
    keys = [tuple(s.ravel()) for s, _ in probes]
    labels = [f"p{i:03d}" for key in dict.fromkeys(keys) for i, k in enumerate(keys) if k == key]
    return plan, labels, data["maximum_displacement"]


def read_archive(directory):
    """`JointArchive` of a finished calculation. Checks positions, cells and convergence."""
    root = Path(directory)
    plan, labels, maximum = read_plan(root)
    names, seen, rows, ratios = iter(labels), set(), [], {}
    for m in plan.measurements:
        host = supercell_crystal(plan.model.crystal, m.cell.cell)
        order = vasp_site_permutation(host.species)
        for u in m.directions[:, 0]:
            name = next(names)
            step = amplitude_for_displacement(u, maximum)
            plus, minus = (
                read_geometry(root, host, order, u.shape, f"{name}_{side}", sign * step * u, seen)
                for side, sign in (("plus", 1), ("minus", -1))
            )
            odd = np.linalg.norm(plus - minus)
            ratios[name] = float(np.linalg.norm(plus + minus) / odd) if odd else None
            rows.append((plus - minus).ravel() / (2 * step))
    return JointArchive(plan, np.concatenate(rows), labels, ratios)
