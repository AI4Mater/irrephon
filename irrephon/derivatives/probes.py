"""Probe supercells and standing-wave displacement patterns, shared by all orders above two."""
import numpy as np

from ..symmetry.supercell import cells_in_supercell


class ForceCell:
    """Cell-major phases and the subset of mesh points on a probe cell."""

    def __init__(self, model, cell):
        self.model = model
        self.cell = np.asarray(cell)
        if (self.cell.shape != (3, 3) or not np.array_equal(self.cell, np.rint(self.cell))
                or abs(np.linalg.det(self.cell)) < .5):
            raise ValueError("invalid measurement cell")
        transform = np.linalg.solve(self.cell, model.mesh)
        if not np.allclose(transform, np.rint(transform), rtol=0, atol=1e-9):
            raise ValueError("measurement cell includes points outside the target mesh")
        cells = cells_in_supercell(self.cell)
        self.shape = (len(cells), model.crystal.n_atoms, 3)
        inside = np.all(model.keys @ self.cell % len(model.keys) == 0, axis=1)
        self.indices = np.flatnonzero(inside)
        self.local = {k: i for i, k in enumerate(self.indices)}
        self.phase = np.exp(-2j*np.pi * model.points[inside] @ cells.T)


def standing_waves(cell, index, vectors):
    """Independent cosine/sine patterns from single little-group partners."""
    from ..harmonic.spectra import phonon_spectrum

    model = cell.model
    if vectors is None:
        blocks = phonon_spectrum(model.crystal, [], [model.points[index]], symprec=model.symprec)[0].derivatives
        columns = [v for block in blocks for v in block.basis.T]
    else:
        columns = vectors(model, index).T
    phase = cell.phase[cell.local[index]].conj()
    span = []
    patterns = []
    for vector in columns:
        wave = phase[:, None] * vector
        for part in (wave.real, wave.imag):
            v = part.ravel().copy()
            for axis in span:
                v -= axis * (axis @ v)
            if np.linalg.norm(v) > 1e-8:
                span.append(v / np.linalg.norm(v))
                pattern = part.reshape(cell.shape)
                patterns.append(pattern / np.linalg.norm(pattern, axis=-1).max())
    return np.asarray(patterns)


def select_lone(candidates, width, *, staged=True):
    """Prefer well separated rows. Revisit weaker directions at lower cutoffs.

    A probe can supply multiple singular directions of different strength.
    Count each probe only once, even if more of its rows become useful later.
    """
    span = np.empty((0, width))
    chosen = {}
    thresholds = [0.3, 0.1, 0.03, 0.01, 0.001, 1e-5, 1e-7, 1e-9] if staged else [1e-9]
    for threshold in thresholds:
        for i, (probe, block) in enumerate(candidates()):
            residual = block - (block @ span.T) @ span
            residual -= (residual @ span.T) @ span
            if np.linalg.norm(residual) <= threshold:
                continue
            _, sv, axes = np.linalg.svd(residual, full_matrices=False)
            extra = axes[sv > threshold]
            if not len(extra):
                continue
            extra -= (extra @ span.T) @ span
            span = np.vstack([span, np.linalg.qr(extra.T)[0].T])
            if i not in chosen:
                chosen[i] = (probe.copy(), block.copy())
            if len(span) == width:
                probes, rows = zip(*chosen.values())
                return np.array(probes), np.vstack(rows)
    raise ValueError(f"incomplete lone measurement basis {len(span)} of {width}")


def snap_waves(reference, waves):
    """Use identical Cartesian arrays for equivalent standing waves."""
    result = waves.copy()
    for a in reference:
        for sign in (1, -1):
            same = np.max(np.abs(waves - sign * a), axis=(1, 2, 3)) <= 1e-12
            result[same] = sign * a
    return result
