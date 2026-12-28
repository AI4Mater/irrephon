"""Irreducible derivatives in named symmetry coordinates (PRB 100, 014303, equations 22–24).

The mesh classes store a tensor in arbitrary orthonormal coordinates. Here
each derivative is D = sum_j theta_j d_j along displacement partners that the
caller names, so values can be compared with a published table or stored
independently of this package.

`partners` maps a mesh index to {irrep label: rows}. The rows are Fu's
symmetrized amplitudes, u_sym = rows @ u, in atom-major Cartesian order and
the cell phase. Copies of one irrep need separate labels.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np

from ..symmetry.labels import irrep_names
from ..symmetry.operations import clean_wavevector, little_group, space_group_operations
from .order import groups, occupations


def _copy_label(label, copy):
    return label if copy == 0 else f"{copy}{label}"


def _opposite_names(model, q, blocks):
    """Name at -q of the complex conjugate of every irrep at q."""
    operations = little_group(space_group_operations(model.crystal, model.symprec), q)
    phases = np.exp(-2j * np.pi * np.array([op.translation for op in operations]) @ q)
    characters = np.array([block.character for block in blocks]) * phases
    names = irrep_names(model.crystal, -q, operations, characters.conj(), symprec=model.symprec)
    labels = [block.label for block in blocks]
    return dict(zip(labels, labels if names is None else names, strict=True))


def little_group_partners(model):
    """Irrep partners at every mesh point, for use in `SymmetryCoordinates`.

    Use this for crystals without a published table of partners.

    One point of each star is decomposed under its little group. Space-group
    operations carry the rows to the other points, and rows at -q are the
    complex conjugates of those at q.

    The labels are CDML names. A digit in front counts further copies of the
    same irrep, so '1X5-' is the second copy of 'X5-'.

    Parameters
    ----------
    model
        `OrderMesh` whose points are decomposed.
    """
    from ..harmonic.spectra import phonon_spectrum

    result = {}
    for start, point in enumerate(model.points):
        if start in result:
            continue
        blocks = phonon_spectrum(model.crystal, [], [point], symprec=model.symprec)[0].derivatives
        opposite_names = _opposite_names(model, clean_wavevector(point), blocks) if blocks else {}
        rows, reverse = {}, {}
        for block in blocks:
            size = block.basis.shape[1] // block.multiplicity
            for copy in range(block.multiplicity):
                columns = block.basis[:, copy * size : (copy + 1) * size]
                rows[_copy_label(block.label, copy)] = columns.conj().T
                reverse[_copy_label(block.label, copy)] = _copy_label(opposite_names[block.label], copy)
        result[start] = rows
        for image, matrices in model.transforms:
            target = image[start]
            if target in result:
                continue
            # The stored matrices act on energy legs, conjugate to displacements.
            result[target] = {k: v @ matrices[start].T for k, v in rows.items()}
            opposite = model.negative[target]
            if opposite not in result:
                result[opposite] = {reverse[k]: v.conj() for k, v in result[target].items()}
        opposite = model.negative[start]
        if opposite not in result:
            result[opposite] = {reverse[k]: v.conj() for k, v in rows.items()}
    return result


def check_partners(model, partners, *, atol=1e-8):
    """Raise unless the rows are complete, orthonormal and closed under each little group."""
    acoustic = np.tile(np.eye(3), (model.crystal.n_atoms, 1)) / np.sqrt(model.crystal.n_atoms)
    for q in sorted(partners):
        rows = {k: np.atleast_2d(np.asarray(v, complex)) for k, v in partners[q].items()}
        stack = np.vstack(list(rows.values()))
        if stack.shape[1] != model.dim or not np.isfinite(stack).all():
            raise ValueError(f"partners at {model.points[q]} need {model.dim} finite columns")
        if np.max(abs(stack @ stack.conj().T - np.eye(len(stack)))) > atol:
            raise ValueError(f"partners at {model.points[q]} are not orthonormal")
        missing = np.eye(model.dim) - stack.conj().T @ stack
        if not model.keys[q].any():
            # Uniform translations at Γ carry no derivative and may be left out.
            missing = missing - missing @ acoustic @ acoustic.T
        if np.max(abs(missing)) > atol:
            raise ValueError(f"partners at {model.points[q]} are incomplete")
        for image, matrices in model.transforms:
            if image[q] != q:
                continue
            for label, v in rows.items():
                legs = v.T
                moved = matrices[q] @ legs
                if np.max(abs(moved - legs @ (legs.conj().T @ moved))) > atol:
                    raise ValueError(f"partners {label} at {model.points[q]} mix under the little group")


@dataclass(frozen=True)
class Derivative:
    """One irreducible derivative. An imaginary one has the value i times a real number."""

    points: tuple
    irreps: tuple
    copy: int
    imaginary: bool


class SymmetryCoordinates:
    """Named irreducible derivatives, for comparison with published tables.

    Coefficients of an `OrderMesh` refer to an arbitrary basis. This class
    converts them to derivatives along named irrep partners, and back.

    `listing` is an optional sequence of (mesh indices, irrep labels). It fixes
    the wavevector tuple used for its orbit and which ordering of equivalent
    irreps is reported. Anything not listed follows in partner order.

    `couplings[i]` holds the coefficients of derivative i for every component
    it enters, so that D = sum_i couplings[i] * values[i], with a further
    factor i for an imaginary derivative.

    Normalization follows Fu's tables. Over all orderings of the irreps on
    symmetry-equivalent legs, the smallest nonzero coupling coefficient has
    magnitude one. The first independent component of the reported ordering
    has a positive coefficient. A published table can use the opposite sign.
    Partners in an arbitrary gauge can spread the coefficients over more than
    a factor of ten, and then the reported component has coefficient one.

    Parameters
    ----------
    model
        `OrderMesh` that defines the coefficients.
    partners
        Irrep partners at each mesh point, such as from `little_group_partners`.
    listing
        Preferred wavevector tuples and irrep labels.
    """

    def __init__(self, model, partners, listing=()):
        check_partners(model, partners)
        self.model = model
        self.partners = {
            q: {k: np.atleast_2d(np.asarray(v, complex)) for k, v in rows.items()}
            for q, rows in partners.items()
        }
        chosen = {}
        for key, irreps in listing:
            orbit = self._orbit(tuple(key))
            first = chosen.setdefault(orbit.indices, (tuple(key), []))
            if first[0] != tuple(key):
                raise ValueError(f"two wavevector tuples {first[0]} and {tuple(key)} for one orbit")
            if tuple(irreps) not in first[1]:
                first[1].append(tuple(irreps))
        self.derivatives = []
        self.couplings = []
        self._blocks = []
        for orbit in model.orbits:
            if orbit.count:
                key, wanted = chosen.get(orbit.indices, (orbit.indices, []))
                self._add(orbit, key, wanted)
        self.count = len(self.derivatives)

    def _orbit(self, key):
        for q in key:
            if q not in self.partners:
                raise ValueError(f"no partners at {self.model.points[q]}")
        orbit = self.model.lookup.get(key) or self.model.lookup.get(tuple(sorted(key)))
        if orbit is None or len(key) != len(orbit.indices):
            raise ValueError(f"{key} is not a wavevector tuple of this mesh")
        return orbit

    def _cartesian(self, orbit, key):
        """Dense tensor of every coefficient of one orbit, coefficient axis last."""
        model = self.model
        if not hasattr(model, "order"):
            return orbit.arms[key].apply(orbit.basis)
        ordered = tuple(sorted(key))
        value = orbit.arms[ordered].apply(orbit.basis)
        # Expand each occupation-number axis of equal wavevectors into its legs.
        for axis, (_, m) in reversed(list(enumerate(groups(ordered)))):
            if m == 1:
                continue
            words, norm, _, _ = occupations(model.dim, m)
            lookup = {tuple(w): i for i, w in enumerate(words)}
            index = np.array([lookup[tuple(sorted(w))] for w in np.ndindex((model.dim,) * m)])
            shape = [1] * value.ndim
            shape[axis] = len(norm)
            value = np.take(value / norm.reshape(shape), index.reshape((model.dim,) * m), axis=axis)
        legs = np.argsort(np.argsort(key, kind="stable"))
        return value.transpose(*legs, len(key))

    def _add(self, orbit, key, wanted):
        self._orbit(key)
        tensor = self._cartesian(orbit, key)
        rows = {}
        for irreps in [*wanted, *product(*(self.partners[q] for q in key))]:
            if irreps in rows:
                continue
            block = tensor
            for q, label in zip(key, irreps, strict=True):
                if label not in self.partners[q]:
                    raise ValueError(f"no irrep {label} at {self.model.points[q]}")
                block = np.tensordot(block, self.partners[q][label].conj(), axes=(0, 1))
                # The contracted leg is now last. Restore the coefficient axis.
                block = np.moveaxis(block, -2, -1)
            rows[irreps] = block.reshape(-1, orbit.count)
        scale = max(np.linalg.norm(b, axis=1).max() for b in rows.values())
        active = {k: b for k, b in rows.items() if np.linalg.norm(b, axis=1).max() > 1e-8 * scale}
        for irreps in wanted:
            if irreps not in active:
                raise ValueError(f"symmetry forbids {irreps} at {key}")
        real = {k: np.vstack([b.real, b.imag]) for k, b in active.items()}
        done, matrix = set(), []
        for start in active:
            if start in done:
                continue
            group = _coupled(real, start)
            done.update(group)
            stacked = np.vstack([real[k] for k in group])
            owner = [(k, row) for k in group for row in range(len(real[k]))]
            pivots = _independent(stacked)
            chosen_rows = [owner[p] for p in pivots]
            for irreps in group:
                if irreps in wanted and irreps not in [k for k, _ in chosen_rows]:
                    raise ValueError(f"{irreps} at {key} repeats another listed derivative")
            functionals = stacked[pivots]
            inverse = np.linalg.pinv(functionals)
            theta = {k: active[k] @ inverse for k in group}
            copies = {}
            for column, (irreps, row) in enumerate(chosen_rows):
                imaginary = row >= len(active[irreps])
                sizes = np.concatenate([abs(t[:, column]) for t in theta.values()])
                unit = sizes[sizes > 1e-6].min()
                if sizes.max() > 10 * unit:
                    unit = 1.0
                matrix.append(functionals[column] * unit)
                factor = unit * (1j if imaginary else 1)
                self.couplings.append(
                    {
                        k: (t[:, column] / factor).reshape(
                            [len(self.partners[q][a]) for q, a in zip(key, k, strict=True)]
                        )
                        for k, t in theta.items()
                    }
                )
                copy = copies.get(irreps, 0)
                copies[irreps] = copy + 1
                self.derivatives.append(Derivative(key, irreps, copy, imaginary))
        matrix = np.array(matrix)
        if matrix.shape != (orbit.count, orbit.count) or np.linalg.cond(matrix) > 1e8:
            raise ValueError(f"partners at {key} give {len(matrix)} of {orbit.count} derivatives")
        self._blocks.append((self.model.slices[orbit.indices], matrix))

    def values(self, coefficients):
        """Irreducible derivatives in eV/Å^N, the real factor of any imaginary one."""
        x = self._vector(coefficients)
        return np.concatenate([m @ x[s] for s, m in self._blocks]) if self._blocks else np.zeros(0)

    def coefficients(self, values):
        """Mesh coefficients of a complete set of values, the inverse of `values`."""
        d = self._vector(values)
        x = np.zeros(self.model.count)
        start = 0
        for s, m in self._blocks:
            x[s] = np.linalg.solve(m, d[start : start + len(m)])
            start += len(m)
        return x

    def _vector(self, x):
        x = np.asarray(x)
        if x.shape != (self.model.count,) or not np.isrealobj(x) or not np.isfinite(x).all():
            raise ValueError(f"expected {self.model.count} finite real values")
        return x.astype(float)


def _coupled(rows, start):
    """`start` and every irrep tuple that shares a derivative with it, in order."""
    group = [start]
    while True:
        _, size, vectors = np.linalg.svd(np.vstack([rows[k] for k in group]), full_matrices=False)
        span = vectors[size > 1e-7 * size[0]]
        found = [
            k for k, b in rows.items()
            if k not in group and np.linalg.norm(b @ span.T) > 1e-7 * np.linalg.norm(b)
        ]
        if not found:
            return group
        group += found


def _independent(rows):
    """Indices of the first rows that are well separated from those already taken."""
    chosen, span = [], np.empty((0, rows.shape[1]))
    scale = np.linalg.norm(rows, axis=1).max()
    while True:
        rest = rows - (rows @ span.T) @ span
        rest -= (rest @ span.T) @ span
        size = np.linalg.norm(rest, axis=1)
        if size.max() < 1e-7 * scale:
            return chosen
        # Skip components that vanish or nearly repeat an earlier one.
        i = int(np.flatnonzero(size > 0.1 * size.max())[0])
        chosen.append(i)
        span = np.vstack([span, rest[i] / size[i]])


def write_table(path, coordinates, values, names=None):
    """CSV with one row per derivative, readable without this package."""
    import csv

    values = coordinates._vector(values)
    points = coordinates.model.points
    with open(path, "w", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["wavevectors", "irreps", "copy", "value_eV_per_A^N", "factor"])
        for d, v in zip(coordinates.derivatives, values, strict=True):
            if names is None:
                q = [" ".join(f"{x:.10g}" for x in points[i]) for i in d.points]
            else:
                q = [names[i] for i in d.points]
            out.writerow(["; ".join(q), "; ".join(d.irreps), d.copy, repr(float(v)), "i" if d.imaginary else "1"])
