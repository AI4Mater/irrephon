"""Signed-pair comparisons of the graphene Γ pilot, using the archived OUTCARs."""

import csv
import re

import numpy as np

from .quartic_diagnosis import AMPLITUDES, BASE, OUT, REFERENCE, load, save


def paw_terms(text):
    terms = re.findall(r"PAW double counting\s*=\s*(\S+)\s+(\S+)", text)
    if not terms:
        raise ValueError("missing PAW double counting")
    return np.array(terms, float)


def directional(t, energy, restoring):
    """Fit coefficients of t^4 in signed-pair mean TOTEN and its force integral."""
    s = t**2
    scale = s.max()
    x = s / scale
    basis = x[:, None] ** np.arange(4)
    fit_e = np.linalg.lstsq(basis, energy - energy[0], rcond=None)[0]
    # The two atoms move in opposite directions. dE_even/ds = restoring/t.
    slope = restoring / t
    fit_f = np.linalg.lstsq(basis[:, :3] * t[:, None], restoring, rcond=None)[0]
    error = np.diff(energy) - 0.5 * (slope[1:] + slope[:-1]) * np.diff(s)
    return fit_e[2] / scale**2, fit_f[1] / (2 * scale), error


def smooth_error(t, restoring, *, equal_slopes=False):
    """Trapezoid error for the fitted odd force through fifth degree."""
    s = t**2
    x = s / s.max()
    weight = np.ones_like(t) if equal_slopes else t
    a = np.linalg.lstsq(
        weight[:, None] * x[:, None] ** np.arange(3), weight * (restoring / t), rcond=None
    )[0]
    return -(a[2] / (3 * s.max() ** 2)) * np.diff(s) ** 3 / 2


def pair_contrast(ref, plus, minus, t):
    """Even PAW contrast per squared half-relative amplitude."""
    return ((plus[-1] - ref[-1]) + (minus[-1] - ref[-1])) / (2 * t * t)


def main():
    axes, energies, (_, xml, _) = load()
    t = AMPLITUDES
    windows = []
    for j, name in enumerate(("p000", "p001", "holdout")):
        g = xml[j] @ axes[j]
        e4, f4, error = directional(t, energies[j], g)
        print(name, "energy and force quartic terms", e4, f4)
        baseline = smooth_error(t, g)
        equal = smooth_error(t, g, equal_slopes=True)
        for lo, hi, delta, truncation, other in zip(t[:-1], t[1:], error, baseline, equal, strict=True):
            windows.append(
                {
                    "direction": name,
                    "low_A": lo,
                    "high_A": hi,
                    "trapezoid_error_eV": delta,
                    "smooth_error_eV": truncation,
                    "equal_slope_error_eV": other,
                    "excess_eV": delta - truncation,
                }
            )
    save("energy_windows.csv", windows)
    ref = paw_terms((REFERENCE / "OUTCAR").read_text()).sum(axis=1)
    rows = []
    signed = {}
    names = ("p000", "p001", "holdout")
    with (OUT / "files.csv").open() as file:
        records = list(csv.DictReader(file))
    for r in records:
        for folder in (
            BASE,
            BASE.parent / "gamma_quartic_k200",
            BASE.parent / "gamma_quartic_translation",
        ):
            path = folder / r["folder"] / "OUTCAR"
            if folder != BASE and r["folder"] not in {f"train_c00_g{i:05d}" for i in range(12, 16)}:
                continue
            terms = paw_terms(path.read_text())
            paw = terms.sum(axis=1)
            axis = axes[int(r["pattern"])]
            h = float(r["amplitude"])
            if folder == BASE:
                signed[names[int(r["pattern"])], h] = paw
            rows.append(
                {
                    "dataset": folder.name,
                    "folder": r["folder"],
                    "amplitude_A": h,
                    "in_plane_A": abs(h) * np.linalg.norm(axis[:2]),
                    "iter6_delta_eV": paw[5] - ref[5],
                    "final_delta_eV": paw[-1] - ref[-1],
                    "last_change_1_eV": terms[-1, 0] - terms[-2, 0],
                    "last_change_2_eV": terms[-1, 1] - terms[-2, 1],
                    "last_change_sum_eV": paw[-1] - paw[-2],
                }
            )
    save("paw_terms.csv", rows)
    for i, h in enumerate((0.01, 0.02, 0.03)):
        for sign, suffix in ((1, "plus"), (-1, "minus")):
            folder = REFERENCE.parent / f"h{i:02d}_p000_{suffix}"
            signed["pure_x", sign * h] = paw_terms((folder / "OUTCAR").read_text()).sum(axis=1)
    pairs = []
    for (name, h), plus in sorted(signed.items()):
        if h <= 0:
            continue
        minus = signed[name, -h]
        value = pair_contrast(ref, plus, minus, h)
        print(name, h, value)
        pairs.append(
            {
                "direction": name,
                "amplitude_A": h,
                "plus_eV": plus[-1] - ref[-1],
                "minus_eV": minus[-1] - ref[-1],
                "even_over_t2_eV_A2": value,
            }
        )
    save("paw_pairs.csv", pairs)


if __name__ == "__main__":
    main()
