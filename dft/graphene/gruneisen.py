"""Small-mesh Grüneisen predictions using the archived graphene calculations."""
import json

import numpy as np

from irrephon.anharmonic.gruneisen import StrainResponse
from irrephon.harmonic.interpolate import pairs_from_mesh
from irrephon.derivatives.interpolate import OrderInterpolator
from . import fit_derivatives as harmonic
from .cubic_gamma import ROOT, read_responses
from .cubic_k import Hierarchy


def response():
    plan = Hierarchy()
    model = plan.model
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
    # Only p000 trains the tensor. p001 is the held-out pattern.
    x, _ = plan.solve(read_responses(plan.gamma)[1], plan.stencil.read()[1])
    cubic = OrderInterpolator(model, x)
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
