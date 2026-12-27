"""Effect of one extra pattern per cell on the noise of the third-order zirconia fit."""
import numpy as np

from benchmarks.reproduce_cubic import zirconia
from irrephon.derivatives.design import OrderCell, design_order

LEVELS = (.001, .003)


def noise_errors(plan, probe, *, levels=LEVELS, draws=6):
    """Mean relative errors of the coefficients and of a predicted force response, one row per level.

    Every cell receives Gaussian noise in proportion to its own root-mean-square response.
    """
    rng = np.random.default_rng(17)
    truth = rng.normal(size=plan.model.count)
    clean = plan.matrix @ truth
    cuts = np.cumsum([len(m.matrix) for m in plan.measurements])[:-1]
    rms = np.concatenate([np.full(y.size, np.sqrt(np.mean(y*y))) for y in np.split(clean, cuts)])
    noise = rms[:, None] * rng.normal(size=(len(clean), draws))
    # The fit is linear, so the error of the coefficients is the fit of the noise alone.
    error = np.linalg.lstsq(plan.matrix, noise, rcond=1e-10)[0]
    relative = [np.linalg.norm(a, axis=0).mean() / np.linalg.norm(b)
                for a, b in ((error, truth), (probe @ error, probe @ truth))]
    return np.outer(levels, relative)


def validation_matrix(model):
    """Response of the full 96-atom supercell to one independent random pattern."""
    cell = OrderCell(model, model.mesh)
    u = np.random.default_rng(4591).standard_normal((1, *cell.shape))
    u -= u.mean(axis=(1, 2), keepdims=True)
    return cell.repeated(u / np.linalg.norm(u, axis=-1).max())


def main():
    model = zirconia()
    probe = validation_matrix(model)
    print(model.space_group, model.count, "third derivatives")
    for extra in (0, 1):
        plan = design_order(model, "HS-BID", trials=3, extra_patterns=extra)
        print(f"{extra} extra patterns per cell: {plan.pattern_count} patterns, {len(plan.matrix)} rows, "
              f"condition {plan.condition:.0f}")
        for level, (coefficients, response) in zip(LEVELS, noise_errors(plan, probe), strict=True):
            print(f"  {level:.1%} noise: coefficients {coefficients:.3%}, predicted forces {response:.3%}")


if __name__ == "__main__":
    main()
