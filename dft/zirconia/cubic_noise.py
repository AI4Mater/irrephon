"""Compare minimum and augmented HS-BID cells with the same candidate search."""
import numpy as np

from irrephon.cubic_design import (CubicCell, CubicDesign, check_residual,
                                     fit_hierarchy, fit_joint, hierarchical_designs, joint_matrix)
from benchmarks.reproduce_cubic import indices, zirconia


def noise_plans(model):
    targets = {"G L L": 2, "A3 -W2 L2": 1, "A2 -W2 -W": 1}
    extras = {model.lookup[indices(model, key)].indices: count for key, count in targets.items()}
    return hierarchical_designs(model, extra_patterns=lambda _, group: sum(
        extras.get(orbit.indices, 0) for orbit in group))


def validation_probe(model):
    """One independent repeated direction on the entire 32-point mesh."""
    cell = CubicCell(model, model.mesh)
    u = np.random.default_rng(4591).standard_normal((1, *cell.shape))
    u -= u.mean(axis=(1, 2), keepdims=True)
    u /= np.linalg.norm(u, axis=-1).max()
    matrix = cell.design(u)
    return CubicDesign(cell, u, matrix, np.linalg.svd(matrix, compute_uv=False))


def fit_validated(model, plans, responses, holdout):
    """Return joint coefficients and cell residual norms after independent validation."""
    plans, responses = list(plans), list(responses)
    fit_hierarchy(model, plans, responses, residual_warn=.02, residual_raise=None)
    x, residuals = fit_joint(model, plans, responses)
    prediction = validation_probe(model).matrix @ x
    measured = np.asarray(holdout)
    if measured.shape != prediction.shape or not np.isrealobj(measured) or not np.isfinite(measured).all():
        raise ValueError("expected a finite real holdout response on the full mesh")
    check_residual("zirconia holdout", measured, prediction, 1, reject=.02)
    return x, residuals


def compare_noise(model, plans):
    """Six matched Gaussian response perturbations at each of two noise levels."""
    rng = np.random.default_rng(17)
    matrix = joint_matrix(model, plans)
    probe = validation_probe(model).matrix
    truth = rng.normal(size=model.count)
    clean = matrix @ truth
    cuts = np.cumsum([d.patterns.size for d, _ in plans])[:-1]
    rms = np.concatenate([np.full(y.size, np.sqrt(np.mean(y*y))) for y in np.split(clean, cuts)])
    noise = rms[:, None] * rng.normal(size=(len(clean), 6))
    # Pair the same six noise draws and solve all twelve right-hand sides together.
    levels = (.001, .003)
    perturbed = np.hstack([clean[:, None] + level*noise for level in levels])
    joint, _, rank, sv = np.linalg.lstsq(matrix, perturbed, rcond=1e-10)
    if rank != model.count:
        raise ValueError(f"noise benchmark rank {rank} of {model.count}")
    sequential = np.column_stack([
        fit_hierarchy(model, plans, np.split(y, cuts), residual_warn=None, residual_raise=None)[0]
        for y in perturbed.T])
    print(f"Joint matrix {matrix.shape}, rank {rank}, condition {sv[0]/sv[-1]:.2f}")
    for level, seq, combined in zip(levels, np.hsplit(sequential, 2), np.hsplit(joint, 2)):
        for label, estimates in (("sequential", seq), ("joint", combined)):
            error = estimates - truth[:, None]
            coeff = np.linalg.norm(error, axis=0).mean() / np.linalg.norm(truth)
            prediction = np.linalg.norm(probe @ error, axis=0).mean() / np.linalg.norm(probe @ truth)
            print(f"{level:.1%} noise, {label}: coefficients {coeff:.3%}, holdout {prediction:.3%}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-noise", action="store_true")
    args = parser.parse_args()
    mesh = zirconia()
    baseline = hierarchical_designs(mesh)
    augmented = noise_plans(mesh)
    print(mesh.space_group, mesh.count, "cubic coefficients")
    for (a, group), (b, _) in zip(baseline, augmented, strict=True):
        if len(a.patterns) != len(b.patterns):
            print(f"{a.matrix.shape[1]} coefficients: {len(a.patterns)} -> {len(b.patterns)} patterns, "
                  f"RMS amplification {a.noise_amplification:.3f} -> {b.noise_amplification:.3f}")
    print(sum(len(b.patterns) for b, _ in augmented), "patterns per amplitude")
    if args.compare_noise:
        compare_noise(mesh, augmented)
