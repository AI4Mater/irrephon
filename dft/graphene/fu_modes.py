"""Fu's graphene symmetry coordinates and cubic derivatives (supplement Tables II and III).

Rows of `PARTNERS[q]` give the symmetrized amplitudes in terms of
(C1 x, y, z, C2 x, y, z). A leading 1 marks the second copy of an irrep.
Fu's axes are the archived Cartesian axes (+y, -x, +z) and his primitive
translations are (b, a+b) of the archived cell.
"""

import numpy as np

_S, _T = np.sqrt(2) / 8, np.sqrt(6) / 8


def _row(*entries):
    """Entries are (√2, √6) multiples of 1/8 for the real, then the imaginary part."""
    out = []
    for e in entries:
        a, b, c, d = e if e else (0, 0, 0, 0)
        out.append(a * _S + b * _T + 1j * (c * _S + d * _T))
    return out


def _plane(x1, y1, x2, y2):
    return [_row(x1, y1, None, x2, y2, None)]


def _z(z1, z2):
    return [_row(None, None, z1, None, None, z2)]


def _x(x1, x2):
    return _plane(x1, None, x2, None)


def _y(y1, y2):
    return _plane(None, y1, None, y2)


# Fu's reduced wavevectors, Fig. 1(c).
POINTS = {
    "Γ": (0, 0), "K": (2/3, 1/3), "K̄": (1/3, 2/3),
    "Mx": (1/2, 1/2), "Ma": (1/2, 0), "Mb": (0, 1/2),
    "Δ0": (1/3, 1/3), "Δ1": (1/3, 0), "Δ2": (0, -1/3),
    "Δ3": (-1/3, -1/3), "Δ4": (-1/3, 0), "Δ5": (0, 1/3),
    "Σ0": (1/3, 1/6), "Σ1": (1/6, -1/6), "Σ2": (-1/6, -1/3),
    "Σ3": (-1/3, -1/6), "Σ4": (-1/6, 1/6), "Σ5": (1/6, 1/3),
}

_P, _M, _I, _J = (4, 0, 0, 0), (-4, 0, 0, 0), (0, 0, 4, 0), (0, 0, -4, 0)
PARTNERS = {
    "Γ": {"B2g": _z(_P, _M), "E2g": _y(_P, _M) + _x(_M, _P)},
    "Mx": {"A1g": _x(_P, _M), "B3g": _y(_M, _P), "B2g": _z(_M, _P),
           "B1u": _x(_P, _P), "B2u": _y(_M, _M), "B3u": _z(_M, _M)},
    "Ma": {"A1g": _plane((2, 0, 0, 0), (0, 2, 0, 0), (2, 0, 0, 0), (0, 2, 0, 0)),
           "B3g": _plane((0, 2, 0, 0), (-2, 0, 0, 0), (0, 2, 0, 0), (-2, 0, 0, 0)),
           "B2g": _z(_P, _P),
           "B1u": _plane((2, 0, 0, 0), (0, 2, 0, 0), (-2, 0, 0, 0), (0, -2, 0, 0)),
           "B2u": _plane((0, 2, 0, 0), (-2, 0, 0, 0), (0, -2, 0, 0), (2, 0, 0, 0)),
           "B3u": _z(_P, _M)},
    "Mb": {"A1g": _plane((2, 0, 0, 0), (0, -2, 0, 0), (2, 0, 0, 0), (0, -2, 0, 0)),
           "B3g": _plane((0, -2, 0, 0), (-2, 0, 0, 0), (0, -2, 0, 0), (-2, 0, 0, 0)),
           "B2g": _z(_P, _P),
           "B1u": _plane((2, 0, 0, 0), (0, -2, 0, 0), (-2, 0, 0, 0), (0, 2, 0, 0)),
           "B2u": _plane((0, -2, 0, 0), (-2, 0, 0, 0), (0, 2, 0, 0), (2, 0, 0, 0)),
           "B3u": _z(_P, _M)},
    "K": {"A1'": [[.5, -.5j, 0, -.5, -.5j, 0]], "A2'": [[-.5j, -.5, 0, -.5j, .5, 0]],
          "E'": [[-.5j, .5, 0, -.5j, -.5, 0], [.5, .5j, 0, -.5, .5j, 0]],
          "E''": _z(_I, _I) + _z(_P, _M)},
    "Δ0": {"A1": _x((0, 2, 2, 0), _J), "1B2": _y((-2, 0, 0, 2), _M),
           "1A1": _x((2, 0, 0, -2), _P), "B1": _z((0, -2, -2, 0), _I),
           "1B1": _z((-2, 0, 0, 2), _M), "B2": _y((0, -2, -2, 0), _I)},
    "Δ1": {"A1": _plane((0, 1, 1, 0), (3, 0, 0, 1), (0, 1, 1, 0), (3, 0, 0, 1)),
           "1B2": _plane((0, -1, 3, 0), (1, 0, 0, -1), (0, 1, -3, 0), (-1, 0, 0, 1)),
           "1A1": _plane((-1, 0, 0, 1), (0, -1, 3, 0), (1, 0, 0, -1), (0, 1, -3, 0)),
           "B1": _z((0, 2, 2, 0), (0, 2, 2, 0)), "1B1": _z((-2, 0, 0, 2), (2, 0, 0, -2)),
           "B2": _plane((3, 0, 0, 1), (0, -1, -1, 0), (3, 0, 0, 1), (0, -1, -1, 0))},
    "Δ2": {"A1": _plane((0, 1, -1, 0), (-3, 0, 0, 1), (0, 1, -1, 0), (-3, 0, 0, 1)),
           "1B2": _plane((0, 1, 3, 0), (1, 0, 0, 1), (0, -1, -3, 0), (-1, 0, 0, -1)),
           "1A1": _plane((-1, 0, 0, -1), (0, 1, 3, 0), (1, 0, 0, 1), (0, -1, -3, 0)),
           "B1": _z((0, 2, -2, 0), (0, 2, -2, 0)), "1B1": _z((-2, 0, 0, -2), (2, 0, 0, 2)),
           "B2": _plane((-3, 0, 0, 1), (0, -1, 1, 0), (-3, 0, 0, 1), (0, -1, 1, 0))},
    "Σ0": {"A1": _plane((-1, 0, 0, 1), (0, 1, -3, 0), (-1, 0, 0, -1), (0, 1, 3, 0)),
           "1A1": _plane((3, 0, 0, 1), (0, 1, 1, 0), (3, 0, 0, -1), (0, 1, -1, 0)),
           "A2": _z((2, 0, 0, -2), (2, 0, 0, 2)), "B1": _z((0, -2, -2, 0), (0, -2, 2, 0)),
           "B2": _plane((0, 1, 1, 0), (-3, 0, 0, -1), (0, 1, -1, 0), (-3, 0, 0, 1)),
           "1B2": _plane((0, -1, 3, 0), (-1, 0, 0, 1), (0, -1, -3, 0), (-1, 0, 0, -1))},
    "Σ1": {"A1": _x(_P, _M), "1A1": _y(_I, _I), "A2": _z(_P, _M), "B1": _z(_I, _I),
           "B2": _x(_I, _I), "1B2": _y(_P, _M)},
    "Σ2": {"A1": _plane((-1, 0, 0, -1), (0, -1, -3, 0), (-1, 0, 0, 1), (0, -1, 3, 0)),
           "1A1": _plane((3, 0, 0, -1), (0, -1, 1, 0), (3, 0, 0, 1), (0, -1, -1, 0)),
           "A2": _z((2, 0, 0, 2), (2, 0, 0, -2)), "B1": _z((0, 2, -2, 0), (0, 2, 2, 0)),
           "B2": _plane((0, -1, 1, 0), (-3, 0, 0, 1), (0, -1, -1, 0), (-3, 0, 0, -1)),
           "1B2": _plane((0, 1, 3, 0), (-1, 0, 0, -1), (0, 1, -3, 0), (-1, 0, 0, 1))},
}
PARTNERS = {q: {k: np.array(v, complex) for k, v in rows.items()} for q, rows in PARTNERS.items()}
# The printed rows at -q are the complex conjugates.
for _q, _r in {"K": "K̄", "Δ0": "Δ3", "Δ1": "Δ4", "Δ2": "Δ5", "Σ0": "Σ3", "Σ1": "Σ4", "Σ2": "Σ5"}.items():
    PARTNERS[_r] = {k: v.conj() for k, v in PARTNERS[_q].items()}


def _table():
    """(q triplet, irreps, copy, value in eV/Å³, imaginary) in printed order."""
    text = """
Γ Γ Γ | E2g E2g E2g 425.751
K K K | A1' A1' A1' 440.064 | A1' A2' A2' 11.138 | A1' E' E' 289.379 | A1' E'' E'' -53.543 | E' E' E' -239.640
K K K | E'' E'' E' 24.732
Γ K̄ K | B2g E' E'' -41.699 | E2g A1' E' -455.829 | E2g A2' E' -50.356 | E2g E' E' 204.211 | E2g E'' E'' -32.416
Γ Ma Ma | B2g A1g B2g 70.441 | B2g B3u B1u -99.263 | E2g A1g A1g 298.766 | E2g A1g B3g -36.092
Γ Ma Ma | E2g B3g B3g -19.077 | E2g B2g B2g -27.189 | E2g B1u B1u -29.640 | E2g B1u B2u -486.529
Γ Ma Ma | E2g B2u B2u -212.230 | E2g B3u B3u 37.543
Mb Ma Mx | A1g A1g A1g 14.488 | A1g B3g B3g 10.848 | A1g B2g B2g -2.958 | A1g B1u B1u 177.514
Mb Ma Mx | A1g B1u B2u 237.612 | A1g B2u B2u -470.290 | A1g B3u B3u -42.955 | B3g B1u B2u -40.434
Mb Ma Mx | B3u B2g B1u 18.495 | B3u B2g B2u -37.350
Δ1 Δ1 Δ1 | A1 A1 A1 -436.018 | A1 A1 1A1 227.741 | A1 1B2 1B2 26.582 | A1 B2 1B2 -15.646 | A1 1A1 1A1 -87.165
Δ1 Δ1 Δ1 | A1 B1 B1 39.935 | A1 B1 1B1 -10.958 | A1 1B1 1B1 2.723 | A1 B2 B2 19.200 | 1A1 1B2 1B2 480.616
Δ1 Δ1 Δ1 | 1A1 B2 1B2 20.383 | 1A1 1A1 1A1 120.459 | 1A1 B1 B1 -23.923 | 1A1 B1 1B1 -2.194
Δ1 Δ1 Δ1 | 1A1 1B1 1B1 -65.764 | 1A1 B2 B2 -17.793
Γ Δ1 Δ4 | B2g A1 B1 26.406 | B2g A1 1B1 -3.170 | B2g 1A1 B1 -26.686 | B2g 1A1 1B1 -37.848
Γ Δ1 Δ4 | E2g A1 A1 223.912 | E2g A1 1B2 9.310 | E2g A1 1A1 -134.127 | E2g A1 B2 -12.347 | E2g 1B2 1B2 -213.728
Γ Δ1 Δ4 | E2g 1A1 1B2 -246.533 | E2g B2 1B2 6.551 | E2g 1A1 1A1 45.390 | E2g 1A1 B2 8.234 | E2g B1 B1 -18.560
Γ Δ1 Δ4 | E2g B1 1B1 14.058 | E2g 1B1 1B1 24.850 | E2g B2 B2 -13.493
Δ5 Δ0 K | A1 A1 A1' -4.236 | A1 A1 E' 8.858 | A1 1B2 A1' 304.435 | A1 1B2 A2' 23.571 | A1 1B2 E' 145.674 74.788
Δ5 Δ0 K | A1 1A1 A1' -186.870 | A1 1A1 A2' 1.822 | A1 1A1 E' 74.362 66.328 | A1 B1 E'' -2.302 -0.653
Δ5 Δ0 K | A1 1B1 E'' -16.893 -8.944 | A1 B2 A1' 14.571 | A1 B2 A2' 2.219 | A1 B2 E' 6.752 -1.103
Δ5 Δ0 K | 1B2 1B2 A1' -225.493 | 1B2 1B2 E' -175.016 | 1A1 1B2 A1' 11.093 | 1A1 1B2 A2' -38.387
Δ5 Δ0 K | 1A1 1B2 E' -157.204 -22.503 | 1B2 B1 E'' -4.814 17.955 | 1B2 1B1 E'' -16.316 0.547
Δ5 Δ0 K | B2 1B2 A1' 10.543 | B2 1B2 A2' -12.249 | B2 1B2 E' -4.175 -15.267
Δ5 Δ0 K | 1A1 1A1 A1' 317.967 | 1A1 1A1 E' 33.615 | 1A1 B1 E'' 3.435 -12.095 | 1A1 1B1 E'' 2.724 17.058
Δ5 Δ0 K | 1A1 B2 A1' -10.362 | 1A1 B2 A2' 4.928 | 1A1 B2 E' -10.524 6.659
Δ5 Δ0 K | B1 B1 A1' -15.471 | B1 B1 E' 1.985 | B1 1B1 A1' -13.834 | B1 1B1 A2' -5.750 | B1 1B1 E' 11.903 9.025
Δ5 Δ0 K | B2 B1 E'' 0.036 1.326 | 1B1 1B1 A1' -6.537 | 1B1 1B1 E' -18.147 | B2 1B1 E'' 2.834 -0.408
Δ5 Δ0 K | B2 B2 A1' 11.488 | B2 B2 E' -0.836
Δ2 Δ0 Δ4 | A1 A1 A1 9.394 | A1 A1 1A1 2.919 | A1 1B2 1B2 404.476 | A1 1A1 1B2 -209.150 | A1 B2 1B2 -1.569
Δ2 Δ0 Δ4 | A1 1A1 1A1 -154.116 | A1 1A1 B2 4.525 | A1 B1 B1 -0.807 | A1 B1 1B1 5.721 | A1 1B1 1B1 29.175
Δ2 Δ0 Δ4 | A1 B2 B2 6.769 | 1A1 1B2 1B2 -269.381 | 1A1 B2 1B2 32.167 | 1B2 B1 1B1 -33.262
Δ2 Δ0 Δ4 | 1A1 1A1 1A1 287.307 | 1A1 B1 B1 5.655 | 1A1 B1 1B1 -19.974 | 1A1 1B1 1B1 -6.030
Δ2 Δ0 Δ4 | 1A1 B2 B2 -1.052 | B2 B1 1B1 2.146
Σ5 Σ5 K | A1 A1 A1' 180.855 | A1 A1 E' 249.418 | A1 1A1 A1' -192.517 | A1 1A1 E' 48.790 | A1 A2 E'' -11.721
Σ5 Σ5 K | A1 B1 E'' 4.346 | A1 B2 A2' 23.369 | A1 B2 E' 29.227 | A1 1B2 A2' 50.879 | A1 1B2 E' 132.721
Σ5 Σ5 K | 1A1 1A1 A1' -188.298 | 1A1 1A1 E' 44.022 | 1A1 A2 E'' 9.675 | 1A1 B1 E'' 10.623 | 1A1 B2 A2' -0.814
Σ5 Σ5 K | 1A1 B2 E' 46.018 | 1A1 1B2 A2' 6.529 | 1A1 1B2 E' 134.812 | A2 A2 A1' -1.717 | A2 A2 E' -20.716
Σ5 Σ5 K | B1 A2 A2' -7.955 | B1 A2 E' -13.991 | B2 A2 E'' 5.302 | 1B2 A2 E'' 26.705 | B1 B1 A1' 23.971
Σ5 Σ5 K | B1 B1 E' -7.807 | B2 B1 E'' 2.715 | 1B2 B1 E'' 17.152 | B2 B2 A1' -57.089 | B2 B2 E' 21.198
Σ5 Σ5 K | B2 1B2 A1' -173.347 | B2 1B2 E' 45.414 | 1B2 1B2 A1' -471.762 | 1B2 1B2 E' 69.964
Mb Σ5 Σ4 | A1g A1 A1 -141.872
Mb Σ5 Σ4 | B1u A1 A1 -301.439i | A1g A1 1A1 -109.958 | B3g A1 1A1 -9.164 | B1u A1 1A1 -132.515i | B2u A1 1A1 235.949i
Mb Σ5 Σ4 | B2g A1 A2 8.262 | B3u A1 A2 22.623i | B2g A1 B1 16.052 | B3u A1 B1 26.436i | A1g A1 B2 80.782
Mb Σ5 Σ4 | B3g A1 B2 -5.583 | B1u A1 B2 86.537i | B2u A1 B2 -123.248i | A1g A1 1B2 175.373 | B3g A1 1B2 -38.167
Mb Σ5 Σ4 | B1u A1 1B2 201.913i | B2u A1 1B2 -414.675i | A1g 1A1 1A1 -128.254 | B1u 1A1 1A1 4.740i | B2g 1A1 A2 10.697
Mb Σ5 Σ4 | B3u 1A1 A2 -15.937i | B2g 1A1 B1 14.668 | B3u 1A1 B1 -2.632i | A1g 1A1 B2 77.133 | B3g 1A1 B2 4.962
Mb Σ5 Σ4 | B1u 1A1 B2 10.637i | B2u 1A1 B2 3.227i | A1g 1A1 1B2 210.031 | B3g 1A1 1B2 6.306 | B1u 1A1 1B2 2.669i
Mb Σ5 Σ4 | B2u 1A1 1B2 1.167i | A1g A2 A2 18.415 | B1u A2 A2 38.262i | A1g B1 A2 22.173 | B3g B1 A2 0.118
Mb Σ5 Σ4 | B1u B1 A2 -20.011i | B2u B1 A2 -14.664i | B2g B2 A2 -8.420 | B3u B2 A2 4.242i | B2g 1B2 A2 -29.138
Mb Σ5 Σ4 | B3u 1B2 A2 42.006i | A1g B1 B1 -20.442 | B1u B1 B1 7.009i | B2g B2 B1 -9.925 | B3u B2 B1 -2.409i
Mb Σ5 Σ4 | B2g 1B2 B1 -21.360 | B3u 1B2 B1 12.592i | A1g B2 B2 51.453 | B1u B2 B2 2.199i | A1g B2 1B2 115.644
Mb Σ5 Σ4 | B3g B2 1B2 15.825 | B1u B2 1B2 15.411i | B2u B2 1B2 -24.197i | A1g 1B2 1B2 328.828 | B1u 1B2 1B2 91.722i
Mb Σ0 K | A1g A1 A1' 401.037 | B2u A1 A1' 221.542i | B3g A1 A2' -13.827 | B1u A1 A2' 27.944i | A1g A1 E' 213.540
Mb Σ0 K | B3g A1 E' -18.944 | B1u A1 E' 45.800i | B2u A1 E' -104.512i | B2g A1 E'' 23.521 | B3u A1 E'' -19.911i
Mb Σ0 K | A1g 1A1 A1' -2.290 | B2u 1A1 A1' 270.601i | B3g 1A1 A2' -0.473 | B1u 1A1 A2' -8.225i | A1g 1A1 E' -3.526
Mb Σ0 K | B3g 1A1 E' -3.643 | B1u 1A1 E' 85.938i | B2u 1A1 E' -64.733i | B2g 1A1 E'' 1.054 | B3u 1A1 E'' -15.602i
Mb Σ0 K | B2g A2 A1' 7.113 | B3u A2 A2' -2.134i | B2g A2 E' 15.591 | B3u A2 E' -19.272i | A1g A2 E'' 21.144
Mb Σ0 K | B3g A2 E'' -2.602 | B1u A2 E'' -16.408i | B2u A2 E'' -13.075i | B3u B1 A1' -24.539i | B2g B1 A2' 4.617
Mb Σ0 K | B2g B1 E' 0.307 | B3u B1 E' 10.715i | A1g B1 E'' -0.524 | B3g B1 E'' 1.503 | B1u B1 E'' 3.825i
Mb Σ0 K | B2u B1 E'' -21.368i | B3g B2 A1' 20.653 | B1u B2 A1' -106.253i | A1g B2 A2' 17.505 | B2u B2 A2' 2.670i
Mb Σ0 K | A1g B2 E' 8.195 | B3g B2 E' 5.474 | B1u B2 E' 41.609i | B2u B2 E' -91.532i | B2g B2 E'' 1.348
Mb Σ0 K | B3u B2 E'' -4.488i | B3g 1B2 A1' 21.077 | B1u 1B2 A1' -321.298i | A1g 1B2 A2' 13.971 | B2u 1B2 A2' 42.715i
Mb Σ0 K | A1g 1B2 E' 27.848 | B3g 1B2 E' 13.058 | B1u 1B2 E' 105.945i | B2u 1B2 E' -248.180i | B2g 1B2 E'' -0.740
Mb Σ0 K | B3u 1B2 E'' -16.443i
Σ0 Σ4 Σ2 | A1 A1 A1 322.116 | A1 A1 1A1 175.766 | A1 1A1 1A1 101.982 | A1 1A1 B2 -57.242
Σ0 Σ4 Σ2 | A1 1A1 1B2 -183.588 | A1 A2 A2 -3.310 | A1 B1 A2 -29.470 | A1 B1 B1 10.911 | A1 B2 B2 -44.272
Σ0 Σ4 Σ2 | A1 B2 1B2 -121.089 | A1 1B2 1B2 -409.868 | 1A1 1A1 1A1 -4.927 | 1A1 A2 A2 14.205 | 1A1 B1 A2 -8.683
Σ0 Σ4 Σ2 | 1A1 B1 B1 0.995 | 1A1 B2 B2 14.192 | 1A1 B2 1B2 6.969 | 1A1 1B2 1B2 19.523 | B2 B1 A2 -5.612
Σ0 Σ4 Σ2 | 1B2 B1 A2 -21.150
Γ Σ5 Σ2 | B2g A1 A2 -17.400 | B2g 1A1 A2 13.294 | B2g B1 B2 8.316 | B2g B1 1B2 41.786
Γ Σ5 Σ2 | E2g A1 A1 -218.733 | E2g A1 1A1 67.423 | E2g A1 B2 54.590 | E2g A1 1B2 198.646 | E2g 1A1 1A1 62.433
Γ Σ5 Σ2 | E2g 1A1 B2 59.590 | E2g 1A1 1B2 158.426 | E2g A2 A2 6.113 | E2g A2 B1 -21.345 | E2g B1 B1 -2.209
Γ Σ5 Σ2 | E2g B2 B2 9.852 | E2g B2 1B2 53.232 | E2g 1B2 1B2 206.393
"""
    out = []
    for line in text.strip().splitlines():
        head, *items = [part.split() for part in line.split("|")]
        for item in items:
            for copy, value in enumerate(item[3:]):
                out.append((tuple(head), tuple(item[:3]), copy, float(value.rstrip("i")), value.endswith("i")))
    return out


TABLE_III = _table()


def mesh_index(model, name):
    """Index of one of Fu's wavevectors on a mesh of the archived cell."""
    b, ab = POINTS[name]
    # q·a1 = q·b and q·a2 = q·(a+b), with Fu's translations a1 = b, a2 = a+b.
    key = np.array([ab - b, b, 0]) * len(model.points)
    if np.max(abs(key - np.rint(key))) > 1e-9:
        return None
    return model.index.get(tuple(np.rint(key).astype(int) % len(model.points)))


def coordinates(model):
    """`SymmetryCoordinates` in Fu's partners and printed order, with the matching rows."""
    from irrephon.derivatives.irreducible import SymmetryCoordinates

    index = {name: mesh_index(model, name) for name in POINTS}
    index = {name: i for name, i in index.items() if i is not None}
    axes = np.kron(np.eye(2), [[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    partners = {i: {k: v @ axes for k, v in PARTNERS[name].items()} for name, i in index.items()}
    rows = [r for r in TABLE_III if all(q in index for q in r[0])]
    listing = [(tuple(index[q] for q in r[0]), r[1]) for r in rows]
    result = SymmetryCoordinates(model, partners, listing)
    lookup = {(d.points, d.irreps, d.copy): i for i, d in enumerate(result.derivatives)}
    order = [lookup[tuple(index[q] for q in r[0]), r[1], r[2]] for r in rows]
    if sorted(order) != list(range(model.count)):
        raise ValueError(f"the table lists {len(set(order))} of {model.count} derivatives")
    for i, row in zip(order, rows, strict=True):
        if result.derivatives[i].imaginary != row[4]:
            raise ValueError(f"{row[0]} {row[1]} has the wrong reality")
    return result, rows, np.array(order)
