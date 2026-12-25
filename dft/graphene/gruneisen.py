"""Small-mesh Grüneisen predictions using the archived graphene calculations."""
import json

import numpy as np

from irrephon.cubic_design import fit_hierarchy
from irrephon.cubic_interpolate import CubicInterpolator
from irrephon.cubic_io import read_cubic_responses, read_cubic_stencil
from irrephon.gruneisen import StrainResponse
from irrephon.interpolate import pairs_from_mesh
from . import fit_derivatives as harmonic
from .cubic_k import ROOT, designs, primitive_design


def response():
    model, plans, stencil = designs()
    c = model.crystal
    cell = harmonic.reference._load(json.loads((ROOT/"k_forces.json").read_text())["cells"]["k"])
    sites = harmonic._sites(c, cell["crystal"].cartesian)
    probes = [harmonic._unit_pattern(6, i) for i in (0, 2)]
    forces = [harmonic._central_difference(cell, axis+"p", axis+"m") for axis in ("x","z")]
    matrices = []
    for q in model.points:
        fit = harmonic._fit_one(c, q, [harmonic._extract(v, sites, q, 3) for v in probes],
                                [harmonic._extract(v, sites, q, 3) for v in forces])
        if fit["rank"] != fit["expected"]:
            raise ValueError("incomplete harmonic fit")
        matrices.append(fit["phi"])
    pairs = pairs_from_mesh(c, model.mesh, matrices, model.points)
    gamma = read_cubic_responses(primitive_design(), ROOT/"gamma_cubic")
    measured = read_cubic_stencil(stencil, ROOT/"k_cubic")
    # Only p000 trains the tensor. p001 is the held-out pattern.
    x, _ = fit_hierarchy(model, plans, [gamma.intercept, measured.intercept[:18]])
    cubic = CubicInterpolator(model, x)
    return StrainResponse(cubic, pairs, dimensions=2)


if __name__ == "__main__":
    result = response()
    print("Graphene Γ/K mesh only. Predicted area Grüneisen parameters, no strained DFT.")
    print(f"Γ acoustic correction (unapplied) {result.acoustic_correction_norm:.3e} eV/Å² "
          f"(relative {result.acoustic_correction_relative:.3e})")
    for name, q in zip(("Γ", "K", "Kbar"), ((0,0,0), (2/3,2/3,0), (1/3,1/3,0))):
        modes = result.modes(q)
        print(name, "THz", modes.frequencies.round(5), "gamma", modes.gamma.round(5))
        raw = result.force_derivative(q, raw=True)
        print("Relative anti-Hermitian part", np.linalg.norm(raw-raw.conj().T)/(2*np.linalg.norm(raw)))
