"""Lattice parameter and elastic constants of ThO2 at 0 and 300 K, from the derivatives printed in PRB 106, 014314.

Run `python -m benchmarks.reproduce_quasiharmonic`. The input is Tables I and II
of the paper and Table S3 of its supplement (arXiv:2202.14016). They give the
elastic energy and the force constants at Γ and X up to fourth order in
displacements and strains together, in equations (S27) to (S31). The Born
charges and the dielectric tensor keep their unstrained values. The output is
compared with Tables I and III. Derivatives that do not enter these quantities
are not printed in the paper and are left out here.

Two details of the printed fourth-order equations change under operations of
the crystal, and this file differs from them. The terms of (S31) with an A1g
and a T2g strain take the signs of (S29). The factor √6/12 of the Eg Eg terms
in (S30) is √3/12.
"""

import numpy as np

from irrephon import HarmonicModel, Quasiharmonic, StrainExpansion, design_strains, fit_strain_energy
from irrephon.anharmonic.elastic import deformed_crystal
from irrephon.derivatives.wave_mesh import WaveMesh
from irrephon.harmonic.interpolate import pairs_from_mesh
from irrephon.symmetry.mechanical import cartesian_rotation
from irrephon.symmetry.operations import space_group_operations
from irrephon.symmetry.structure import Crystal

NAMES = "LDA", "GGA", "SCAN"
CONVENTIONAL = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
A0 = 5.531, 5.621, 5.592
EPSILON = 4.88, 4.79, 4.46
# Born charge of Th, after the same shift of all three charges that makes the cell neutral.
Z = 5.407, 5.393, 5.413
# Elastic constants of the crystal at rest from Table I.
STATIC = (383.8, 129.6, 87.0), (352.7, 108.1, 72.0), (375.9, 116.6, 82.4)
# Lattice parameter in Å and adiabatic C11, C12, C44 in GPa from Table III.
PRINTED = {
    0: ((5.541, 376.3, 127.6, 85.0), (5.632, 345.3, 106.3, 70.2), (5.603, 367.3, 114.3, 79.7)),
    300: ((5.549, 368.7, 125.0, 82.4), (5.642, 336.1, 102.9, 67.2), (5.611, 358.5, 111.1, 76.3)),
}

# The strains are A = A1g, E and T = Eg and T2g. At X they are A, 1 = Eg1, B = Eg0, S = T2g0 and T = (T2g1, T2g2).
ELASTIC = """
AA 170 158 166;  EE 67.1 67.8 70.8;  TT 23.0 19.9 22.5
AAA -955 -895 -938;  AEE -108 -115 -116;  ATT -180 -185 -189
AAAA 4428 4226 3530;  AAEE -30.4 54.7 -20.6;  AATT -256.9 -238.6 -341.1
"""
GAMMA = """
T2g - 12.42 11.31 12.31;  T2g A -63.4 -58.1 -63.4;  T2g E -29.1 -27.8 -29.4;  T2g T -6.5 -5.2 -6.8
T1u - 13.58 10.87 12.88;  T1u A -133.9 -118.0 -129.9;  T1u E 0.0 -1.7 0.2;  T1u T -28.3 -25.1 -30.4
T2g AA 247.9 241.0 172.6;  T2g AE 170.9 157.0 156.6;  T2g AT 0.3 2.1 -24.3
T1u AA 688.4 627.7 402.4;  T1u AE -207.9 -183.0 -174.4;  T1u AT 50.4 73.6 -6.7
T2g 0EE -29.0 -32.9 -35.0;  T2g 1EE -149.6 -131.3 -134.6;  T2g 0TT 4.4 14.9 -10.1;  T2g 1TT 44.0 38.9 47.1
T1u 0EE -353.0 -312.3 -354.6;  T1u 1EE 0.5 6.5 4.6;  T1u 0TT 101.2 113.0 56.9;  T1u 1TT 92.2 80.2 94
"""
X = """
A1g A1g - 20.8 19.5 21.0;  Eg Eg - 4.90 3.81 4.60;  A2u A2u - 42.3 38.7 41.5;  B1u B1u - 2.91 1.93 2.53
Eu Eu - 12.71 10.38 12.05;  Eu 1Eu - -0.9 0.2 -0.7;  1Eu 1Eu - 11.77 10.87 12.02
A1g A1g A -80.3 -75.5 -79.8;  Eg Eg A -48.4 -42.6 -46.7;  A2u A2u A -176.1 -160.0 -168.1;  B1u B1u A -44.0 -38.2 -43.0
Eu Eu A -111.3 -98.4 -105.3;  Eu 1Eu A 71.8 63.1 69.5;  1Eu 1Eu A -57.1 -52.5 -56.3
Eg Eg B -5.9 -4.0 -4.7;  Eu Eu B -33.7 -32.4 -32.4;  Eu 1Eu B -6.2 -7.3 -7.4;  1Eu 1Eu B 57.0 53.8 56.9
A1g A1g 1 -23.9 -22.7 -24.3;  Eg Eg 1 7.8 8.2 8.1;  A2u A2u 1 44.2 39.3 44.5;  B1u B1u 1 -9.5 -11.1 -10.0
Eu Eu 1 -22.1 -18.0 -20.6;  Eu 1Eu 1 -8.4 -9.2 -9.2;  1Eu 1Eu 1 23.2 21.2 23.0
Eg Eg S 13.7 12.8 14.5;  A2u B1u S 38.8 37.5 39.1;  Eu Eu S -19.2 -17.1 -20.7;  Eu 1Eu S 20.0 18.6 21.2
1Eu 1Eu S -4.8 -3.4 -4.9;  A1g Eg T -22.5 -21.7 -23.2;  A2u Eu T -89.3 -82.8 -89.7;  A2u 1Eu T 32.0 28.6 31.7
B1u Eu T 22.3 19.1 23.0;  B1u 1Eu T -9.3 -8.5 -10.3
A1g A1g AA 270.3 271.9 235.0;  Eg Eg AA 241.1 222.2 180.8;  A2u A2u AA 748.0 688.5 646.6
B1u B1u AA 242.1 219.5 187.0;  Eu Eu AA 577.0 521.2 363.8;  Eu 1Eu AA -427.9 -382.8 -323.3
1Eu 1Eu AA 228.6 219.1 169.6;  A1g A1g A1 94.3 81.6 73.8;  Eg Eg A1 23.8 14.4 17.1
A2u A2u A1 -309.0 -276.6 -292.8;  B1u B1u A1 -70.3 -56.3 -52.8;  Eu Eu A1 211.8 185.9 191.6
Eu 1Eu A1 -56.2 -43.3 -30.9;  1Eu 1Eu A1 -104.5 -89.7 -66.5;  Eg Eg AB 103.1 91.4 99.1
Eu Eu AB 9.4 19.0 25.4;  Eu 1Eu AB -50.1 -35.1 -52.0;  1Eu 1Eu AB -215.5 -194.2 -189.9
Eg Eg AS 2.1 -8.8 25.4;  A2u B1u AS -33.7 -16.4 23.2;  Eu Eu AS 20.8 41.7 -24.3;  Eu 1Eu AS -7.0 -18.2 25.2
1Eu 1Eu AS 16.9 17.9 -7.4;  A1g Eg AT 8.7 -5.8 31.5;  A2u Eu AT -242.9 -251.2 -214.5
A2u 1Eu AT 163.4 143.4 134.2;  B1u Eu AT 113.9 109.7 55.6;  B1u 1Eu AT 4.3 -12.0 24.1
A1g A1g 11 221.7 192.9 203.6;  Eg Eg 11 -180.2 -163.1 -173.6;  A2u A2u 11 -247.7 -234.5 -251.4
B1u B1u 11 -131.4 -125.9 -138.2;  Eu Eu 11 -134.8 -108.2 -132.3;  Eu 1Eu 11 73.4 64.2 80.0
1Eu 1Eu 11 -21.8 -16.8 -17.5;  Eg Eg 1B 12.4 5.9 7.9;  Eu Eu 1B 120.1 116.5 119.6
Eu 1Eu 1B -71.9 -55.2 -57.7;  1Eu 1Eu 1B 120.6 107.6 112.2;  A1g A1g BB -80.7 -71.8 -79.5
Eg Eg BB -72.6 -63.9 -77.6;  A2u A2u BB -228.0 -162.2 -176.1;  B1u B1u BB -228.9 -202.1 -222.5
Eu Eu BB -166.7 -139.9 -168.4;  Eu 1Eu BB -55.4 -44.9 -44.5;  1Eu 1Eu BB 30.5 23.3 16.9
A1g A1g SS 50.9 50.6 41.0;  Eg Eg SS -0.2 9.5 -10.0;  A2u A2u SS 143.9 146.1 112.1
B1u B1u SS 99.6 99.7 66.3;  Eu Eu SS 20.2 38.3 -8.1;  Eu 1Eu SS -60.1 -69.6 -41.9
1Eu 1Eu SS -20.6 -9.5 -33.1;  A1g A1g 0TT -10.7 2.2 -25.9;  Eg Eg 0TT 73.5 78.2 49.0
Eg Eg 1TT -7.0 0.3 -20.0;  A2u A2u 0TT 80.6 108.6 75.2;  B1u B1u 0TT 30.1 39.4 -0.2
Eu Eu 0TT 168.8 168.3 121.2;  Eu Eu 1TT -113.4 -114.0 -123.0;  Eu 1Eu 0TT -108.5 -104.7 -86.0
Eu 1Eu 1TT 26.4 17.4 25.4;  1Eu 1Eu 0TT 1.5 6.5 -9.4;  1Eu 1Eu 1TT -21.6 -14.9 -25.2
"""


def table(text):
    """Labels and the three printed values of every entry."""
    entries = [e.split() for line in text.strip().splitlines() for e in line.split(";")]
    return [(*e[:-3], np.array(e[-3:], float)) for e in entries]


def amplitudes(strain):
    """A1g, Eg0, Eg1 and T2g0 to T2g2 parts. The shear strains of the paper have 1/2 off the diagonal."""
    x, y, z = np.diag(strain)
    shear = 2 * strain[0, 1], 2 * strain[1, 2], 2 * strain[0, 2]
    return ((x + y + z) / np.sqrt(3), (x - y) / np.sqrt(2), (2 * z - x - y) / np.sqrt(6), *shear)


def elastic_energy(strain, which):
    a, e0, e1, *t = amplitudes(strain)
    size = {"A": a**2, "E": e0**2 + e1**2, "T": np.dot(t, t)}
    factor = {"AA": 1 / 2, "AAA": a / 6, "AAAA": a**2 / 24}
    total = 0.0
    for label, value in table(ELASTIC):
        weight = factor.get(label, a ** (len(label) - 2) / (2 if len(label) < 4 else 4))
        total += value[which] * weight * size[label[-1]]
    return total


def symmetric(i, j):
    m = np.zeros((3, 3))
    m[i, j] = m[j, i] = 1
    return m


def gamma_matrix(strain, which):
    """Force constants Φ at Γ, equations (S28) and (S30)."""
    a, b, e, s, p, r = amplitudes(strain)
    # Partners in the order Th, O, O with x, y, z each.
    rows = {
        "T2g": np.kron([0, 1, -1], np.eye(3)[[2, 0, 1]]) / np.sqrt(2),
        "T1u": np.kron([2, -1, -1], np.eye(3)) / np.sqrt(6),
    }
    first = {"T2g": np.diag([0.0, 1, -1]), "T1u": np.diag([1.0, -1, 0])}
    second = {"T2g": np.diag([2.0, -1, -1]), "T1u": np.diag([-1.0, -1, 2])}
    shear = {
        "T2g": s * symmetric(1, 2) + p * symmetric(0, 2) + r * symmetric(0, 1),
        "T1u": s * symmetric(0, 1) + p * symmetric(1, 2) + r * symmetric(0, 2),
    }
    phi = np.zeros((9, 9))
    for irrep, label, value in table(GAMMA):
        f, g, one = first[irrep], second[irrep], np.eye(3)
        form = {
            "-": one,
            "A": a * one,
            "E": np.sqrt(3) * b * f + e * g,
            "T": shear[irrep],
            "AA": a**2 / 2 * one,
            "AE": a * (b * f + e * g / np.sqrt(3)),
            "AT": a * shear[irrep],
            "0EE": (b**2 + e**2) / 2 * one,
            "1EE": b * e * f + (b**2 - e**2) * g / (2 * np.sqrt(3)),
            "0TT": (s**2 + p**2 + r**2) / 2 * one,
            "1TT": ((p**2 - r**2) * f + (2 * s**2 - p**2 - r**2) * g / 3) / 2,
        }[label]
        phi += value[which] * rows[irrep].T @ form @ rows[irrep]
    return phi


def x_matrix(strain, which):
    """Force constants Φ at X = (1/2, 1/2, 0), equations (S29) and (S31)."""
    a, b, e, s, p, r = amplitudes(strain)
    x, y, z = np.eye(3)
    rows = {
        "A1g": [np.kron([0, 1, -1], z)], "A2u": [np.kron([1, 0, 0], z)], "B1u": [np.kron([0, 1, 1], z)],
        "Eg": [np.kron([0, 1, -1], y), np.kron([0, -1, 1], x)], "Eu": [np.kron([1, 0, 0], x), np.kron([1, 0, 0], y)],
        "1Eu": [np.kron([0, 1, 1], y), np.kron([0, 1, 1], x)],
    }  # fmt: skip
    rows = {k: np.array(v) / np.linalg.norm(v[0]) for k, v in rows.items()}
    mixed = {"A1g Eg": (p, -r), "A2u Eu": (r, p), "A2u 1Eu": (r, p), "B1u Eu": (p, r), "B1u 1Eu": (p, r)}
    even = {"-": 1, "A": a, "1": e, "AA": a**2 / 2, "A1": a * e, "11": e**2 / 2, "BB": b**2 / 2, "SS": s**2 / 2, "0TT": (p**2 + r**2) / 2}
    odd = {"B": b, "AB": a * b, "1B": e * b, "1TT": (p**2 - r**2) / 2}
    phi = np.zeros((9, 9))
    for left, right, label, value in table(X):
        n = len(rows[left])
        if label in ("T", "AT"):
            form = np.array([mixed[f"{left} {right}"]]) * (a if label == "AT" else 1)
        elif label in even:
            form = even[label] * np.eye(n)
        elif label in odd:
            form = odd[label] * np.diag([1.0, -1])
        else:
            form = {"S": s, "AS": a * s}[label] * (np.array([[0, 1], [1, 0]]) if n == 2 else np.eye(1))
        block = value[which] * rows[left].T @ form @ rows[right]
        phi += block if left == right else block + block.T
    return phi


class Thoria:
    """Crystal, elastic energy and phonons at any strain from the printed derivatives."""

    def __init__(self, name):
        self.which = NAMES.index(name)
        lattice = A0[self.which] / 2 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
        self.crystal = Crystal(lattice, ["Th", "O", "O"], [[0] * 3, [0.25] * 3, [0.75] * 3], [232.0377, 15.999, 15.999])
        self.waves = WaveMesh(self.crystal, CONVENTIONAL)
        self.turns = [cartesian_rotation(self.crystal, op) for op in space_group_operations(self.crystal)]
        self.start = next(i for i, q in enumerate(self.waves.points) if np.allclose(q, [0.5, 0.5, 0]))

    def phonons(self, strain):
        blocks = {}
        for r, (image, matrices) in zip(self.turns, self.waves.transforms):
            target = image[self.start]
            if target not in blocks:
                m = matrices[self.start]
                blocks[target] = m.conj() @ x_matrix(r.T @ strain @ r, self.which) @ m.T
        blocks = [blocks.get(i, gamma_matrix(strain, self.which)) for i in range(4)]
        cell = deformed_crystal(self.crystal, strain)
        born = np.array([1, -0.5, -0.5])[:, None, None] * Z[self.which] * np.eye(3)
        pairs = pairs_from_mesh(cell, CONVENTIONAL, blocks, self.waves.points)
        return HarmonicModel.from_full(cell, pairs, CONVENTIONAL, born, EPSILON[self.which] * np.eye(3))

    def elastic(self):
        strains = design_strains(self.crystal, 4, (0.02, 0.04), source="energy")
        return fit_strain_energy(self.crystal, strains, energies=[elastic_energy(e, self.which) for e in strains])

    def expansion(self, amplitude=0.02):
        strains = design_strains(self.crystal, 2, (amplitude,), source="phonons")
        return StrainExpansion(self.crystal, [self.phonons(e) for e in strains], CONVENTIONAL)


def main(mesh=6):
    for i, name in enumerate(NAMES):
        thoria = Thoria(name)
        elastic, expansion = thoria.elastic(), thoria.expansion()
        c = elastic.elastic_constants()
        found = c[0, 0], c[0, 1], c[3, 3]
        assert np.allclose(found, STATIC[i], atol=1.0)
        qha = Quasiharmonic(thoria.crystal, elastic, expansion, (mesh,) * 3)
        assert expansion.residual < 1e-3
        print(f"{name}: misfit of the force constants {expansion.residual:.1e}, of the free energy {qha.residual:.1e}")
        print("  at rest               C11 C12 C44", *(f"{x:.1f} ({y})" for x, y in zip(found, STATIC[i])))
        for t, rows in PRINTED.items():
            s = qha.state(t)
            c = s.adiabatic
            found = A0[i] * (1 + s.strain[0, 0]), c[0, 0], c[0, 1], c[3, 3]
            print(f"  {t:3d} K  a {found[0]:.4f} ({rows[i][0]})  C11 C12 C44", *(f"{x:.1f} ({y})" for x, y in zip(found[1:], rows[i][1:])),
                  f" expansion {1e6 * s.expansion[0, 0]:.2f} per 10^6 K")  # fmt: skip
            assert abs(found[0] - rows[i][0]) < 1e-3 and np.allclose(found[1:], rows[i][1:], atol=1.0)


if __name__ == "__main__":
    main()
