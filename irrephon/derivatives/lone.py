"""Energy measurements of a few chosen derivatives, to replace their values from a bundled fit.

This is the hybrid approach of Bandi and Marianetti, Phys. Rev. B 107, 174302
(2023). Energies converge faster than forces with the numerical settings of a
first-principles code, so sensitive derivatives are measured again alone.
"""

from itertools import product

import numpy as np

from ..symmetry.supercell import minimum_supercell_waves
from .design import Measurement, OrderCell, OrderPlan, Selection
from .probes import select_lone, snap_waves, standing_waves


def design_lone(coordinates, selection):
    """Energy measurements that involve only the selected irreducible derivatives.

    Every pattern combines standing waves of irrep partners in the smallest
    supercell that holds it. Measure the plan like any other, with a callback
    that returns the supercell energy in eV, or write it with
    `write_order_inputs` and holdout_seed=None. The coefficients of its fit are
    the selected derivatives in the given order. `OrderPlan.replace` puts them
    into the coefficients of a complete fit.

    Parameters
    ----------
    coordinates
        `SymmetryCoordinates` that name the derivatives.
    selection
        Positions in `coordinates.derivatives`.

    Returns
    -------
    OrderPlan
        Plan of the selected derivatives only.
    """
    model = coordinates.model
    chosen = [int(i) for i in np.atleast_1d(np.asarray(selection))]
    if not chosen or len(set(chosen)) != len(chosen) or min(chosen) < 0 or max(chosen) >= coordinates.count:
        raise ValueError(f"expected distinct positions between 0 and {coordinates.count - 1}")
    unit = np.eye(coordinates.count)
    # Columns are the model coefficients of a unit value of each derivative.
    columns = np.array([coordinates.coefficients(e) for e in unit]).T
    groups = {}
    for i in chosen:
        points = coordinates.derivatives[i].points
        cell = minimum_supercell_waves(model.points[list(points)])
        groups.setdefault(tuple(cell.ravel()), []).append(i)
    measurements = []
    for key, members in groups.items():
        cell = OrderCell(model, np.reshape(key, (3, 3)))
        probes = _probes(coordinates, cell, members, chosen, columns)
        matrix = cell.observable(probes, 0)
        measurements.append(Measurement(cell, probes, matrix, len(members), 0))
    functionals = np.array([coordinates.values(e) for e in np.eye(model.count)]).T[chosen]
    return OrderPlan(model, "LID", measurements, Selection(chosen, functionals, columns[:, chosen]))


def _probes(coordinates, cell, members, chosen, columns):
    """Mixed standing waves whose energy depends on the chosen derivatives only."""
    model = coordinates.model
    waves = {}

    def wave(q, label):
        if (q, label) not in waves:
            rows = coordinates.partners[q][label]
            patterns = standing_waves(cell, q, lambda *_: rows.conj().T)
            # Opposite wavevectors share standing waves, possibly under other labels.
            for (other, _), known in waves.items():
                if other in (q, model.negative[q]):
                    patterns = snap_waves(known, patterns)
            waves[q, label] = patterns
        return waves[q, label]

    others = np.setdiff1d(np.arange(coordinates.count), chosen)
    probes, seen = [], set()
    for i in members:
        d = coordinates.derivatives[i]
        legs = tuple(zip(d.points, d.irreps, strict=True))
        if legs not in seen:
            seen.add(legs)
            probes += [np.array(p) for p in product(*(wave(q, label) for q, label in legs))]
    rows = cell.observable(np.array(probes), 0) @ columns
    size = np.linalg.norm(rows, axis=1)
    alone = (size > 1e-9 * size.max()) & (np.linalg.norm(rows[:, others], axis=1) <= 1e-9 * size)
    wanted = rows[:, members]

    def candidates():
        order = np.argsort([np.count_nonzero(abs(r) > 1e-9 * np.linalg.norm(r)) for r in wanted], kind="stable")
        for k in order:
            # Only rank and separation matter here, so compare rows of unit length.
            if alone[k] and np.linalg.norm(wanted[k]) > 1e-9 * size[k]:
                yield probes[k], wanted[k][None] / size[k]

    try:
        return select_lone(candidates, len(members))[0]
    except ValueError:
        touched = size > 1e-9 * size.max()
        mixed = [int(j) for j in others if np.any(abs(rows[touched, j]) > 1e-9 * size[touched])]
        raise ValueError(f"energies cannot separate these derivatives from {mixed}, select those as well") from None
