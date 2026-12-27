"""Harmonic and strain calculations archived in the layouts of version 0.1.0.

In a "joint-1" folder every pattern has one folder for each sign, p000_plus,
p000_minus and so on. manifest.json holds the crystal, the mesh, the patterns
and their largest displacement. A "strain-1" folder has one of these per
strained cell. New calculations use `write_order_inputs` and
`write_strain_inputs`.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from irrephon.anharmonic.gruneisen import relaxed_crystal
from irrephon.harmonic.model import HarmonicModel, same_crystal
from irrephon.derivatives.order import OrderMesh
from irrephon.derivatives.design import OrderPlan
from irrephon.io.strain import DirectStrain
from irrephon.symmetry.structure import Crystal
from irrephon.symmetry.supercell import supercell_crystal
from irrephon.io.vasp import read_dielectric, read_geometry, vasp_site_permutation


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
            step = maximum / np.linalg.norm(u, axis=-1).max()
            plus, minus = (
                read_geometry(root, host, order, u.shape, f"{name}_{side}", sign * step * u, seen)
                for side, sign in (("plus", 1), ("minus", -1))
            )
            odd = np.linalg.norm(plus - minus)
            ratios[name] = float(np.linalg.norm(plus + minus) / odd) if odd else None
            rows.append((plus - minus).ravel() / (2 * step))
    return JointArchive(plan, np.concatenate(rows), labels, ratios)


def read_strain_archive(directory, *, reference=None):
    """`DirectStrain` of an archived strain folder."""
    root = Path(directory)
    data = json.loads((root / "strain.json").read_text())
    if data["format"] != "strain-1":
        raise ValueError("expected a strain-1 manifest")
    crystal = Crystal(np.array(data["lattice"]), data["species"], np.array(data["frac"]), np.array(data["masses"]))
    internal = data.get("internal")
    models = []
    for i, h in enumerate(data["steps"]):
        pair = []
        for name, sign in (("minus", -1), ("plus", 1)):
            folder = root / f"s{i:02d}_{name}"
            target = relaxed_crystal(crystal, sign * h, data["strain"], internal)
            archive = read_archive(folder)
            if not same_crystal(archive.plan.model.crystal, target):
                raise ValueError(f"{folder} does not match its strained cell")
            pairs = archive.pairs(archive.fit())
            if data["polar"]:
                born, dielectric = read_dielectric(folder / "dielectric/OUTCAR", target)
                mesh = np.array(data["mesh"])
                pair.append(HarmonicModel.from_full(target, pairs, mesh, born, dielectric, symmetrize_tensors=True))
            else:
                pair.append(HarmonicModel(target, pairs))
        models.append(tuple(pair))
    return DirectStrain(crystal, data["strain"], np.array(data["steps"]), models, reference, internal)
