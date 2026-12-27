"""Zero-point strain and elastic constants of ThO2 from the printed derivatives of PRB 106, 014314, Table II.

Run `python -m benchmarks.reproduce_quasiharmonic`. The phonons are those of the
conventional cell, Γ and three X points, without Fourier interpolation or the
nonanalytic term, so small differences from the printed results are expected.
"""

import numpy as np
from scipy.optimize import brentq

from irrephon import Crystal, design_strains, fit_strain_energy
from irrephon.anharmonic.elastic import STRAINS, StrainEnergy, StrainInvariants
from irrephon.harmonic.dynamical import eigenvalues_to_thz
from irrephon.harmonic.modes import H

# The shear strains of the paper have 1/2 off the diagonal, as engineering strains.
A1G, EG, T2G = np.eye(3) / np.sqrt(3), np.diag([-1, -1, 2]) / np.sqrt(6), STRAINS[5] / np.sqrt(2)
TH, O = 232.0377, 15.999
# Lattice parameter, elastic derivatives, then pairs of a displacement derivative and its A1g strain derivative.
TABLE = {
    "LDA": (5.531, (170, 67.1, 23.0, -955, -108, -180), (12.42, -63.4), (13.58, -133.9), (20.8, -80.3), (4.90, -48.4),
            (42.3, -176.1), (2.91, -44.0), (12.71, -111.3), (-0.9, 71.8), (11.77, -57.1)),
    "SCAN": (5.592, (166, 70.8, 22.5, -938, -116, -189), (12.31, -63.4), (12.88, -129.9), (21.0, -79.8), (4.60, -46.7),
             (41.5, -168.1), (2.53, -43.0), (12.05, -105.3), (-0.7, 69.5), (12.02, -56.3)),
}
PRINTED = {"LDA": (383.8, 129.6, 87.0), "SCAN": (375.9, 116.6, 82.4)}
# Lattice parameter at T = 0 with zero-point motion, of the same order N <= 3 for LDA and from a strain of 3.25e-3 for SCAN.
ZERO_POINT = {"LDA": 5.5415, "SCAN": 5.592 * (1 + 3.25e-3 / np.sqrt(3))}


def elastic(name):
    """Energy with the printed second and third strain derivatives."""
    a, d = TABLE[name][:2]
    lattice = a / 2 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    crystal = Crystal(lattice, ["Th", "O", "O"], [[0, 0, 0], [0.25] * 3, [0.75] * 3], [TH, O, O])
    space = StrainInvariants(crystal, 3)
    probe = [StrainEnergy(space, x, 0.0, 1.0, 1.0) for x in np.eye(sum(space.counts))]
    sets = [(A1G,), (A1G, A1G), (EG, EG), (T2G, T2G), (A1G, A1G, A1G), (A1G, EG, EG), (A1G, T2G, T2G), (EG, EG, EG),
            (EG, T2G, T2G), (STRAINS[3], STRAINS[4], STRAINS[5])]
    rows = np.array([[p.derivative(*s) for p in probe] for s in sets])
    x = np.linalg.lstsq(rows, [0, *d[:6], 0, 0, 0], rcond=None)[0]
    return crystal, StrainEnergy(space, x, 0.0, 1.0, 1.0)


def zero_point(name, strain):
    """Zero-point energy per cell at an A1g strain, from Γ and three X points."""
    t2g, t1u, a1g, eg, a2u, b1u, eu, mixed, eu1 = (d + strain * slope for d, slope in TABLE[name][2:])
    pair = np.array([[eu / TH, mixed / np.sqrt(TH * O)], [mixed / np.sqrt(TH * O), eu1 / O]])
    gamma = [t2g / O] * 3 + [t1u * (4 / TH + 2 / O) / 6] * 3
    x = [a1g / O, b1u / O, a2u / TH] + [eg / O] * 2 + [*np.linalg.eigvalsh(pair)] * 2
    return H / 2 * eigenvalues_to_thz(np.array(gamma + 3 * x)).sum() / 4


def main():
    for name in TABLE:
        crystal, energy = elastic(name)
        c = energy.elastic_constants()
        found = c[0, 0], c[0, 1], c[3, 3]
        print(name, "C11 C12 C44:", *np.round(found, 1), "printed", *PRINTED[name])
        assert np.allclose(found, PRINTED[name], atol=2.0)

        def force(x, name=name, energy=energy):
            h = 1e-5
            total = [energy.expand((x + s * h) * A1G)[0] + zero_point(name, x + s * h) for s in (1, -1)]
            return (total[0] - total[1]) / (2 * h)

        strain = brentq(force, 0, 0.02)
        a = TABLE[name][0] * (1 + strain / np.sqrt(3))
        print(f"{name} zero-point strain {strain:.2e}, lattice parameter {a:.4f} Å, printed {ZERO_POINT[name]:.4f}")
        assert abs(a - ZERO_POINT[name]) < 0.002
        cells = [len(design_strains(crystal, 4, source=s)) for s in ("stress", "energy")]
        print("strained cells for the fourth-order elastic energy: from stresses", cells[0], "from energies", cells[1])
        strains = design_strains(crystal, 3)
        again = fit_strain_energy(crystal, strains, stresses=[energy.stress(e) for e in strains], order=3)
        assert np.allclose(again.elastic_constants(), c, atol=1e-6)


if __name__ == "__main__":
    main()
