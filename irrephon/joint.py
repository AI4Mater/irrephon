"""Harmonic LID and BID measurements, with real forces in cell-major order.

One column is one real coefficient at an IBZ representative. Its contribution
to a supercell force includes every distinct commensurate member of its star,
with the same coefficient. A row corresponds to one Cartesian force component.
"""
from dataclasses import dataclass

import numpy as np

from .fitting import derivative_basis, reconstruct_phi
from .interpolate import expand_mesh, irreducible_mesh, mesh_points, pairs_from_mesh
from .measurements import _grow, _pool, commensurate, cover_wavevectors, singular_report
from .spectra import phonon_spectrum
from .structure import Crystal
from .supercell import cells_in_supercell, minimum_supercell


@dataclass(frozen=True)
class Probe:
    """One displacement pattern in its supercell.

    Attributes
    ----------
    supercell
        Integer supercell matrix with lattice vectors in columns.
    pattern
        Real displacements with shape (cells, atoms, 3).
    host_q
        Wavevector the probe was designed for, or None for a joint pattern.
    """

    supercell: np.ndarray
    pattern: np.ndarray
    host_q: np.ndarray | None = None


@dataclass(frozen=True)
class JointFit:
    """Harmonic coefficients fitted to all probes together.

    Attributes
    ----------
    coefficients
        One real number per derivative, in eV/Å².
    matrices
        Unweighted force constants at each representative wavevector, in eV/Å².
    residual
        L2 norm of the fit error, in eV/Å².
    response_norm
        L2 norm of the measured response.
    pattern_residuals
        Relative residual of each probe, None for a vanishing response.
    pair_ratios
        Norm of the even part over the odd part of each signed pair, as read from files.
    """

    coefficients: np.ndarray
    matrices: list[np.ndarray]
    residual: float
    response_norm: float
    pattern_residuals: tuple[float | None, ...] = ()
    pair_ratios: tuple[float | None, ...] = ()

    @property
    def relative_residual(self):
        """Residual divided by the response norm, or None for a vanishing response."""
        return self.residual / self.response_norm if self.response_norm > 1e-8 else None


class JointPlan:
    """A fixed list of real patterns and its joint force-response matrix."""

    def __init__(self, crystal, mesh, method, points, bases, probes, matrix):
        self.crystal = crystal
        self.mesh = mesh
        self.method = method
        self.points = points
        self.bases = bases
        self.probes = probes
        self.matrix = matrix
        self.rank, self.singular_values, self.condition = singular_report(matrix)
        if self.rank != matrix.shape[1]:
            raise ValueError(f"{method} measurement rank {self.rank} of {matrix.shape[1]}")

    def reconstruct(self, coefficients):
        """Unweighted Φ in eV/Å² at each representative in self.points."""
        values = np.asarray(coefficients, dtype=float)
        if values.shape != (self.matrix.shape[1],):
            raise ValueError("expected one real coefficient per derivative")
        result = []
        start = 0
        dim = 3 * self.crystal.n_atoms
        for basis in self.bases:
            stop = start + len(basis)
            result.append(reconstruct_phi(basis, values[start:stop]) if basis else np.zeros((dim, dim)))
            start = stop
        return result

    def pairs(self, fit):
        """Expand a fitted IBZ to the full mesh and interpolate to pair constants."""
        points, blocks = expand_mesh(self.crystal, self.points, fit.matrices, self.mesh)
        return pairs_from_mesh(self.crystal, self.mesh, blocks, points)

    def fit(self, responses):
        """Fit (F(+δu) - F(-δu))/(2δ) for each pattern u, in eV/Å²."""
        rows = []
        for probe, response in zip(self.probes, responses, strict=True):
            data = np.asarray(response)
            if data.shape != probe.pattern.shape or not np.isrealobj(data) or not np.all(np.isfinite(data)):
                raise ValueError(f"expected finite real response of shape {probe.pattern.shape}")
            rows.append(data.ravel())
        y = np.concatenate(rows) if rows else np.empty(0)
        x, _, rank, _ = np.linalg.lstsq(self.matrix, y, rcond=None)
        if rank != self.matrix.shape[1]:
            raise ValueError("rank deficient joint fit")
        error = self.matrix @ x - y
        relative = []
        start = 0
        for row in rows:
            norm = np.linalg.norm(row)
            distance = np.linalg.norm(error[start:start + row.size])
            relative.append(float(distance / norm) if norm > 1e-8 else
                            (float("inf") if distance > 1e-8 else None))
            start += row.size
        return JointFit(x, self.reconstruct(x), float(np.linalg.norm(error)),
                        float(np.linalg.norm(y)), tuple(relative))


def _arm_blocks(crystal, points, bases):
    for q, basis in zip(points, bases):
        if not basis:
            continue
        # expand_mesh applies U† H U to the stack of all generators at once.
        arms, blocks = expand_mesh(crystal, [q], [np.stack(basis)])
        yield list(zip(arms, blocks))


class _CellResponse:
    """Fourier maps restricted to the commensurate arms in one cell."""

    def __init__(self, crystal, supercell, stars):
        self.supercell = supercell
        cells = cells_in_supercell(supercell)
        self.shape = (len(cells), crystal.n_atoms, 3)
        self.parts = []
        start = 0
        for star in stars:
            stop = start + len(star[0][1])
            active = [(q, h) for q, h in star if commensurate(supercell, q)]
            if active:
                q, h = zip(*active)
                phases = np.exp(2j * np.pi * cells @ np.array(q).T)
                self.parts.append((slice(start, stop), phases, np.stack(h)))
            start = stop
        self.width = start

    def design(self, pattern):
        if pattern.shape != self.shape or not np.all(np.isfinite(pattern)) or not np.isrealobj(pattern):
            raise ValueError(f"expected real displacement of shape {self.shape}")
        u = pattern.reshape(self.shape[0], -1)
        columns = np.zeros((u.size, self.width))
        for section, phases, h in self.parts:
            amplitude = phases.conj().T @ u / len(u)
            response = -np.einsum('qaij,qj->qia', h, amplitude)
            # Both q and -q are in phases. No separate factor of two.
            full = np.einsum('cq,qia->cia', phases, response)
            if np.max(abs(full.imag)) > 1e-7 * max(1., np.max(abs(full))):
                raise ValueError("star expansion produced a complex real-space force")
            columns[:, section] = full.real.reshape(u.size, -1)
        return columns


def _single_cell(cell):
    """Prefer one well-conditioned pattern, then grow a rank-complete set."""
    if not cell.width:
        return []
    pool = _pool(int(np.prod(cell.shape)), 24)
    patterns = [u.reshape(cell.shape) for u in pool]
    designs = [cell.design(p) for p in patterns[:24]]
    candidates = []
    for i, matrix in enumerate(designs):
        rank, _, condition = singular_report(matrix)
        if rank == cell.width:
            candidates.append((condition, i))
    if candidates:
        selected = [min(candidates)[1]]
    else:
        designs.extend(cell.design(p) for p in patterns[24:])
        selected = _grow(designs, cell.width)
    return [Probe(cell.supercell, patterns[i]) for i in selected]


def _lone_patterns(crystal, q):
    """Probe a single partner of each optical irrep copy in its minimum cell.

    Rotate each partner to make its largest component real. Its real Bloch
    wave has both q and -q and yields the corresponding force column.
    """
    supercell = minimum_supercell(q)
    cells = cells_in_supercell(supercell)
    phase = np.exp(2j * np.pi * cells @ q)[:, None]
    blocks = phonon_spectrum(crystal, [], [q])[0].derivatives
    for block in blocks:
        dimension = block.basis.shape[1] // block.multiplicity
        for vector in block.basis.T[::dimension]:
            wave = phase * vector * np.exp(-1j * np.angle(vector[np.argmax(abs(vector))]))
            pattern = wave.real.reshape(len(cells), crystal.n_atoms, 3)
            peak = np.linalg.norm(pattern, axis=-1).max()
            yield Probe(supercell, pattern / peak, q)


def design_measurements(crystal: Crystal, mesh: np.ndarray, method: str = "HS-BID",
                        *, probes: list[Probe] | None = None) -> JointPlan:
    """Build a harmonic plan for a column supercell, or refit saved patterns.

    SS-BID uses the entire mesh. HS-BID uses overbundled minimum cells,
    HS-BID-alone keeps each representative separate, and HS-LID isolates
    irrep copies. All fits include the measured responses at every arm.
    """
    if method not in ("SS-BID", "HS-BID", "HS-BID-alone", "HS-LID"):
        raise ValueError(f"unknown measurement method {method}")
    mesh = np.asarray(mesh)
    if mesh.shape != (3, 3) or not np.array_equal(mesh, np.rint(mesh)) or abs(np.linalg.det(mesh)) < .5:
        raise ValueError("mesh must be a nonsingular integer supercell")
    mesh = mesh.astype(int)
    points = irreducible_mesh(crystal, mesh_points(mesh))
    bases = [derivative_basis(crystal, q) for q in points]
    stars = list(_arm_blocks(crystal, points, bases))
    cache = {}

    def cell(s):
        key = tuple(s.ravel())
        if key not in cache:
            # Every q in the probe must be represented in the target mesh.
            # For column cells this means mesh = s @ integer_matrix.
            if (s.shape != (3, 3) or not np.isfinite(s).all() or
                    not np.array_equal(s, np.rint(s)) or abs(np.linalg.det(s)) < .5):
                raise ValueError("probe requires a nonsingular integer supercell")
            transform = np.linalg.solve(s, mesh)
            if not np.allclose(transform, np.rint(transform), atol=1e-9, rtol=0):
                raise ValueError("probe has wavevectors outside the target mesh")
            cache[key] = _CellResponse(crystal, s, stars)
        return cache[key]

    if probes is None:
        if method == "SS-BID":
            probes = _single_cell(cell(mesh))
        elif method == "HS-LID":
            probes = [p for q in points for p in _lone_patterns(crystal, q)]
        else:
            waves, chosen = cover_wavevectors(crystal, points)
            probes = []
            for index in (chosen if method == "HS-BID" else range(len(waves))):
                w = waves[index]
                measurement = w.bundled if method == "HS-BID" else w.alone
                probes.extend(Probe(w.supercell, u, w.q) for u in measurement.patterns)
    rows = [cell(p.supercell).design(p.pattern) for p in probes]
    matrix = np.vstack(rows) if rows else np.zeros((0, sum(map(len, bases))))
    return JointPlan(crystal, mesh, method, points, bases, probes, matrix)
