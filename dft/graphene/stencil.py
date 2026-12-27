"""Read the archived second force differences of the graphene runs.

A folder holds F(0) in `equilibrium` and F(±hu) in `hJJ_pPPP_plus` and
`hJJ_pPPP_minus` for step J and pattern P. Its manifest lists the crystal, the
supercell, the patterns u and the steps h. The response of pattern u is

    [F(hu) + F(-hu) - 2 F(0)] / h²,

which is the central difference of `irrephon` along (u, u) with step h/2.
"""
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from irrephon.derivatives.differences import quadratic_tail
from irrephon.symmetry.supercell import supercell_crystal
from irrephon.io.vasp import read_geometry, vasp_site_permutation
from irrephon.derivatives.design import OrderCell


def check_residual(label, measured, predicted, patterns, warn=.01, reject=.10):
    """Relative error over all patterns and for each pattern, across any step axis."""
    y = np.atleast_2d(measured)
    parts = [a.reshape(len(y), patterns, -1) for a in (y - predicted, y)]
    ratios = {"global": np.linalg.norm(parts[0]) / max(np.linalg.norm(parts[1]), 1e-12)}
    each = [np.linalg.norm(a, axis=(0, 2)) for a in parts]
    ratios.update((f"p{i:03d}", r) for i, r in enumerate(each[0] / np.maximum(each[1], 1e-12)))
    for limit, fatal in ((reject, True), (warn, False)):
        bad = [f"{key} {r:.2%}" for key, r in ratios.items() if r > limit]
        if bad:
            message = f"{label} relative residual exceeds {limit:.1%}: " + ", ".join(bad)
            if fatal:
                raise ValueError(message)
            warnings.warn(message, stacklevel=2)


@dataclass
class Stencil:
    """Patterns of one archived folder and, once read, their force responses in eV/Å³."""

    root: Path
    cell: OrderCell
    patterns: np.ndarray
    steps: np.ndarray

    @classmethod
    def open(cls, root, model):
        """Take the patterns from the manifest after comparing the crystal with the model."""
        data = json.loads((Path(root) / "manifest.json").read_text())
        c = model.crystal
        same = (data["format"] == "cubic-1" and data["second"] is None and data["output"] is None
                and data["species"] == list(c.species) and data["mesh"] == model.mesh.tolist()
                and data["count"] == model.count and data["space_group"] == model.space_group
                and np.array_equal(data["lattice"], c.lattice) and np.array_equal(data["frac"], c.frac)
                and np.array_equal(data["masses"], c.masses))
        if not same:
            raise ValueError(f"{root}: the manifest belongs to another model")
        return cls(Path(root), OrderCell(model, data["cell"]), np.array(data["patterns"]), np.array(data["steps"]))

    def design(self, orbits=None):
        """Map from the third derivatives to the responses of all patterns."""
        return self.cell.repeated(self.patterns, orbits)

    def read(self, *, weight_h4=False):
        """Check every position, then return responses at each step, zero-step values and the step residual."""
        host = supercell_crystal(self.cell.model.crystal, self.cell.cell)
        order = vasp_site_permutation(host.species)
        seen = set()

        def forces(label, shift):
            return read_geometry(self.root, host, order, self.cell.shape, label, shift, seen)

        base = forces("equilibrium", np.zeros(self.cell.shape))
        rows = np.array([[
            (forces(f"h{j:02d}_p{i:03d}_plus", h*u) + forces(f"h{j:02d}_p{i:03d}_minus", -h*u) - 2*base) / h**2
            for i, u in enumerate(self.patterns)] for j, h in enumerate(self.steps)]).reshape(len(self.steps), -1)
        tail = quadratic_tail(self.steps, rows, select=False, derivative_order=2 if weight_h4 else 0)
        expected = tail.intercept + self.steps[:, None]**2 * tail.slope
        check_residual("step fit", rows, expected, len(self.patterns))
        return rows, tail.intercept, float(np.linalg.norm(rows - expected))


def solve(matrix, response):
    """Least-squares derivatives and residual norm. Raises when the patterns do not fix them all."""
    x, _, rank, _ = np.linalg.lstsq(matrix, response, rcond=1e-10)
    if rank != matrix.shape[1]:
        raise ValueError(f"the patterns fix {rank} of {matrix.shape[1]} derivatives")
    return x, float(np.linalg.norm(matrix @ x - response))
