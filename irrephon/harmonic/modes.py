"""Physical constants and small functions of phonon modes, shared by many modules."""

import numpy as np

H = 4.135667696e-3  # Planck constant in eV/THz
KB = 8.617333262e-5  # eV/K

# ν = sqrt(λ) * VaspToTHz, with λ in eV/Å²/amu. VaspToTHz is phonopy's
# conversion, equal to sqrt(e / (amu * Å²)) / (2π * 10^12).
EV_OVER_AMU_TO_THZ2 = 15.633302**2


def bose(x):
    """Bose factor of a reduced energy hν / kT."""
    x = np.minimum(x, 700.0)  # exp overflows later, and the factor is zero by then
    return 1 / np.expm1(x)


def occupation(f, t, cutoff):
    """Bose factors of frequencies in THz at temperature `t` in K, zero up to the cutoff."""
    if not np.isfinite(t) or t < 0:
        raise ValueError("expected nonnegative finite temperature in K")
    out = np.zeros_like(f)
    mask = f > cutoff
    if t:
        out[mask] = bose(H * f[mask] / (KB * t))
    return out


def heat_capacity(frequencies, temperature, *, cutoff=1e-4):
    """Mode heat capacities in eV/K, excluding unresolved modes."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("heat capacity requires a positive temperature in K")
    f = np.asarray(frequencies, float)
    if not np.isfinite(f).all() or not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError("invalid frequencies or cutoff")
    cv = np.zeros_like(f)
    use = f > cutoff
    with np.errstate(over="ignore"):
        x = H * f[use] / (KB * temperature)
    # Avoid overflow for frozen modes, and cancellation at high T.
    x = np.minimum(x, 750.0)
    cv[use] = KB * (x * np.exp(-x / 2) / (-np.expm1(-x))) ** 2
    return cv


def multiplets(f):
    """Slices of degenerate modes in an ascending list of frequencies."""
    i = 0
    while i < len(f):
        j = i + 1
        while j < len(f) and abs(f[j] - f[i]) < 1e-7:
            j += 1
        yield slice(i, j)
        i = j


def average_multiplets(values, f):
    """Replace each value by its mean over the degenerate modes."""
    out = values.copy()
    for group in multiplets(f):
        out[group] = values[group].mean(axis=0)
    return out
