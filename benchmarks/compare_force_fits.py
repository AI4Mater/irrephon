"""Joint and step-by-step fits to the forces of thermally displaced supercells.

The crystal is the example of docs/THERMAL_PHONONS.md, with an unstable optical
mode. Both fits use the same displacements, drawn from the converged effective
phonons, and the wavevectors of the 2×2×2 supercell. The first step of the
step-by-step way fits effective harmonic force constants alone, which is
`order=2`. Run from the project root with

    PYTHONPATH=. python benchmarks/compare_force_fits.py
"""

import numpy as np

from irrephon import Crystal, HarmonicModel, thermal_displacements, scph_from_forces
from irrephon.harmonic.dynamical import Pair
from irrephon.symmetry.supercell import cells_in_supercell

SUPERCELL, TEMPERATURE, GAMMA = 2 * np.eye(3, dtype=int), 600.0, [0, 0, 0]
CRYSTAL = Crystal(3.2 * np.eye(3), ["A", "B"], [[0, 0, 0], [0.5, 0.5, 0.5]], [60.0, 30.0])


def forces(S, u):
    """Bonds with terms up to sixth order between A and B, and springs between equal atoms."""
    cells = cells_in_supercell(S)
    index = {tuple(c % 2): k for k, c in enumerate(cells)}
    result = np.zeros_like(u)
    for shift in np.ndindex(2, 2, 2):
        axis = (2 * np.array(shift) - 1) / np.sqrt(3)
        far = [index[tuple((c + shift) % 2)] for c in cells]
        s = (u[far, 0] - u[:, 1]) @ axis
        pull = (-0.35 * s - 8 * s**2 / 2 + 60 * s**3 / 6 + 800 * s**5 / 120)[:, None] * axis
        result[:, 1] += pull
        result[far, 0] -= pull
    for shift in np.eye(3, dtype=int):
        far = [index[tuple((c + shift) % 2)] for c in cells]
        pull = (0.8 + 1.2 * shift) * (u[far] - u)
        result += pull
        result[far] -= pull
    return result


def harmonic():
    """The second derivatives of the same bonds."""
    pairs = []
    for shift in np.ndindex(2, 2, 2):
        axis = (2 * np.array(shift) - 1) / np.sqrt(3)
        k = -0.35 * np.outer(axis, axis)
        pairs += [Pair(1, 0, np.array(shift), -k), Pair(0, 1, -np.array(shift), -k)]
        pairs += [Pair(i, i, np.zeros(3), k) for i in (0, 1)]
    for atom, shift, sign in ((i, e, s) for i in (0, 1) for e in np.eye(3, dtype=int) for s in (1, -1)):
        k = np.diag(0.8 + 1.2 * shift)
        pairs += [Pair(atom, atom, sign * shift, -k), Pair(atom, atom, np.zeros(3), k)]
    return HarmonicModel(CRYSTAL, pairs)


def main():
    start = harmonic()
    fit = dict(supercell=SUPERCELL, mesh=[2, 2, 2], temperature=TEMPERATURE)
    print(f"harmonic {start.frequencies(GAMMA)[0]:.3f} THz")
    converged = scph_from_forces(CRYSTAL, start, forces, samples=700, seed=99, **fit).harmonic
    print("calculations   step by step      joint fit       (THz)")
    for count in (26, 51, 150, 400):
        found = []
        for seed in range(8):
            u = thermal_displacements(converged, SUPERCELL, TEMPERATURE, count, seed=seed)
            data = u, np.array([forces(SUPERCELL, x) for x in u])
            found.append([scph_from_forces(CRYSTAL, start, None, order=n, data=data, **fit).harmonic.frequencies(GAMMA)[-1 if n == 2 else 3]
                          for n in (2, 4)])
        mean, scatter = np.mean(found, axis=0), np.std(found, axis=0, ddof=1)
        print(f"{count:12d}   {mean[0]:.2f} ± {scatter[0]:.2f}   {mean[1]:.3f} ± {scatter[1]:.3f}")


if __name__ == "__main__":
    main()
