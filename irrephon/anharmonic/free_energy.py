"""Leading anharmonic terms of the free energy at a fixed cell."""

from dataclasses import dataclass

import numpy as np

from ..harmonic.model import same_crystal
from ..harmonic.modes import KB, H, bose, occupation
from ..symmetry.operations import grid_symmetry
from ..symmetry.structure import Crystal
from .self_energy import vertex

# Step of the temperature derivatives, relative to the temperature, and the
# weights of the first and second derivative on five equidistant points.
_STEP = 0.01
_POINTS = np.arange(-2, 3)
_FIRST = np.array([1, -8, 0, 8, -1]) / 12
_SECOND = np.array([-1, 16, -30, 16, -1]) / 12


@dataclass
class AnharmonicProperties:
    """Corrections to the harmonic properties per primitive cell, one entry per temperature.

    Add them to the values of `thermal_properties` at the same temperatures, or
    pass those of several strained cells to `Quasiharmonic`.

    Attributes
    ----------
    crystal
        Primitive cell of the force constants.
    temperatures
        Temperatures in K.
    bubble, tadpole
        Free energy in eV from two cubic vertices.
    loop
        Free energy in eV from one quartic vertex, or None without quartic force constants.
    entropy
        Sum of the three contributions to the entropy in eV/K, or None without quartic force constants.
    heat_capacity
        The same for the heat capacity at constant volume in eV/K.
    """

    crystal: Crystal
    temperatures: np.ndarray
    bubble: np.ndarray
    tadpole: np.ndarray
    loop: np.ndarray | None
    entropy: np.ndarray | None
    heat_capacity: np.ndarray | None

    @property
    def free_energy(self):
        """Sum of the three contributions in eV. Requires quartic force constants."""
        if self.loop is None:
            raise ValueError("the anharmonic free energy requires quartic force constants")
        return self.bubble + self.tadpole + self.loop

    @property
    def energy(self):
        """Correction to the vibrational energy in eV."""
        return self.free_energy + self.temperatures * self.entropy


def bubble_occupations(first, second, third, temperature, cutoff):
    r"""Thermal factor of the bubble in 1/THz, for modes with frequencies f1, f2 and f3.

    .. math:: \frac{(1+n_1)(1+n_2+n_3) + n_2 n_3}{f_1+f_2+f_3}
        + 3\,\frac{n_1(1+n_2+n_3) - n_2 n_3}{f_2+f_3-f_1}

    The second numerator equals :math:`(1+n_2+n_3)\,[n(f_1)-n(f_2+f_3)]`. It
    vanishes together with the denominator, so the term is finite and no
    broadening is needed.
    """
    n1, n2, n3 = (occupation(f, temperature, cutoff) for f in (first, second, third))
    pair, total = second + third, first + second + third
    value = np.divide((1 + n1) * (1 + n2 + n3) + n2 * n3, total, out=np.zeros_like(total), where=total > cutoff)
    if temperature == 0:
        return value
    scale = H / (KB * temperature)
    low, high = np.minimum(first, pair), np.maximum(first, pair)
    active = low > cutoff
    low, high = low[active] * scale, high[active] * scale
    gap = high - low
    # n(low) - n(high) = n(low) [1 + n(high)] [1 - exp(-gap)]
    ratio = np.divide(-np.expm1(-gap), gap, out=np.ones_like(gap), where=gap > 0)
    value[active] += 3 * scale * (1 + n2 + n3)[active] * bose(low) * (1 + bose(high)) * ratio
    return value


class _Loop:
    """Quartic coupling of one mode with all others, summed over both orders of a pair.

    The tensor of the wavevectors (-q, q, -p, p) is a weighted mean over its four
    anchors. Exchanging the names of q and p turns the terms anchored at p into
    those anchored at q, so twice the latter give the same sum over q and p.
    The external mode is then contracted once for all p.
    """

    def __init__(self, engine, quartic, legs):
        if quartic.order != 4 or not same_crystal(engine.crystal, quartic.crystal):
            raise ValueError("expected fourth-order force constants of the same crystal and masses")
        a = engine.crystal.n_atoms
        phases = np.stack([quartic.phases(p) for p in engine.points]).reshape(engine.nq, a, -1, a)
        self.quartic, self.legs = quartic, legs
        self.scale = 1 / (24 * engine.nq)
        # Free legs [anchor atom, component, wavevector, mode].
        self.free = [
            np.einsum("pcb,pbxj->cbxpj", phases[:, i], legs.reshape(engine.nq, a, 3, -1)).reshape(
                -1, engine.nq, legs.shape[2]
            )
            for i in range(a)
        ]
        self.weights = None
        if engine.average:
            # See `anchor_weights`. The two legs of one wavevector have equal weights.
            self.weights = np.sum(np.sin(np.pi * engine.points @ quartic._directions.T) ** 2, axis=1)

    def coupling(self, row):
        """Energies in eV with shape (external mode, wavevector, mode)."""
        nq, d = self.legs.shape[0], self.legs.shape[2]
        out = np.zeros((d, nq, d))
        external = self.legs[row].reshape(-1, 3, d)
        for i, free in enumerate(self.free):
            width = len(free)
            flat = free.reshape(width, -1)
            field = np.zeros((d, width * width), complex)
            for offset, block in self.quartic._chunks(i):
                size = 3 * block.shape[1]
                leg = free[3 * offset : 3 * offset + size, row]
                drive = np.einsum("xj,bj->jxb", external[i].conj(), leg).reshape(d, -1)
                field += drive @ block.reshape(3 * size, -1)
            for j in range(d):
                out[j] += np.einsum("cp,cp->p", flat.conj(), field[j].reshape(width, width) @ flat).real.reshape(nq, d)
        if self.weights is not None:
            total = self.weights[row] + self.weights
            share = np.divide(self.weights[row], total, out=np.full(nq, 0.5), where=total > 0)
            out *= 2 * share[None, :, None]
        return out * self.scale


def anharmonic_properties(engine, temperatures, *, quartic=None, symmetry=True, symmetry_rtol=1e-4):
    r"""Anharmonic corrections to free energy, entropy and heat capacity at a fixed cell.

    The three terms have the same order in the size of the vibrations: the
    cubic energy in second-order and the quartic energy in first-order
    perturbation theory. They are the counterpart of the frequency shifts
    `SelfEnergy.shifts` for the whole crystal.

    Parameters
    ----------
    engine
        `SelfEnergy` with the harmonic and cubic force constants and the mesh.
    temperatures
        Temperatures in K. Zero gives the correction to the zero-point energy.
    quartic
        Fourth-order `OrderInterpolator` for the loop.
    symmetry
        Calculate the interactions at symmetry-distinct wavevectors only.
    symmetry_rtol
        Largest accepted symmetry error, see `HarmonicModel.check_symmetry`.

    Returns
    -------
    AnharmonicProperties
        Corrections per primitive cell.

    Notes
    -----
    Per primitive cell, with the interaction energies Ψ of `SelfEnergy`,

    .. math::

        F_\mathrm{loop} &= \frac{3}{N_q} \sum_{ab} \Psi_{-a,a,-b,b}\,(2n_a+1)(2n_b+1), \\
        F_\mathrm{tadpole} &= -\frac{9}{N_q} \sum_\nu \frac{1}{h f_\nu}
            \Big| \sum_b \Psi_{-b,b,\nu}\,(2n_b+1) \Big|^2, \\
        F_\mathrm{bubble} &= -\frac{6}{h N_q} \sum_{abc} |\Psi_{abc}|^2 \left[
            \frac{(1+n_a)(1+n_b+n_c) + n_b n_c}{f_a+f_b+f_c}
            + 3\,\frac{n_a(1+n_b+n_c) - n_b n_c}{f_b+f_c-f_a} \right].

    The entropy is :math:`-\partial F/\partial T` and the heat capacity
    :math:`-T\,\partial^2 F/\partial T^2`, both from differences of fourth
    order with steps of 1% of the temperature.
    """
    temperatures = np.atleast_1d(np.asarray(temperatures, float))
    if temperatures.ndim != 1 or not np.isfinite(temperatures).all() or np.any(temperatures < 0):
        raise ValueError("expected nonnegative temperatures in K")
    if symmetry:
        grid = grid_symmetry(engine.crystal, engine.mesh)
        operations = {op.rotation.tobytes(): op for op in grid.operations}.values()
        engine.harmonic.check_symmetry(operations, rtol=symmetry_rtol)
        engine.cubic.check_symmetry(operations, rtol=symmetry_rtol)
        if quartic is not None:
            quartic.check_symmetry(operations, rtol=symmetry_rtol)
        rows, sizes = grid.representatives, np.bincount(grid.star)
    else:
        rows, sizes = np.arange(engine.nq), np.ones(engine.nq)
    samples = np.outer(temperatures, 1 + _STEP * _POINTS).ravel()
    modes = [engine._modes(p) for p in engine.points]
    f = np.stack([m[0] for m in modes])
    legs = np.stack([m[1] for m in modes])
    # 2n + 1, shape (samples, points, modes). Modes below the cutoff have empty legs.
    square = np.stack([2 * occupation(f, t, engine.cutoff) + 1 for t in samples])

    bubble, loop = np.zeros((2, len(samples)))
    pairs = None if quartic is None else _Loop(engine, quartic, legs)
    for row, size in zip(rows, sizes, strict=True):
        q = engine.points[row]
        second, third, strength = map(np.stack, zip(*engine._triplets(q)))
        frequencies = np.broadcast_arrays(f[row][None, :, None, None], second[:, None, :, None], third[:, None, None, :])
        for i, t in enumerate(samples):
            bubble[i] -= 6 / H * size * np.vdot(strength, bubble_occupations(*frequencies, t, engine.cutoff))
        if pairs is not None:
            loop += 3 * size * np.einsum("ti,ipj,tpj->t", square[:, row], pairs.coupling(row), square, optimize=True)

    # Mean force of the vibrations on the optical modes at Γ.
    optical, z = modes[0]
    drive = np.zeros((len(samples), len(optical)), complex)
    for i, p in enumerate(engine.points):
        tensor = engine.cubic.tensor([-p, p, np.zeros(3)], packing=engine._packing)
        drive += square[:, i] @ np.einsum("iij->ij", vertex(tensor, [legs[i].conj(), legs[i], z], engine.nq))
    inverse = np.divide(1.0, optical, out=np.zeros_like(optical), where=optical > engine.cutoff)
    tadpole = -9 / H * abs(drive) ** 2 @ inverse

    shape = (len(temperatures), len(_POINTS))
    bubble, tadpole, loop = (x.reshape(shape) / engine.nq for x in (bubble, tadpole, loop))
    middle = len(_POINTS) // 2
    entropy = capacity = None
    if quartic is not None:
        # At zero temperature all five samples agree, and both derivatives vanish.
        step = np.where(temperatures > 0, _STEP * temperatures, 1.0)
        total = bubble + tadpole + loop
        total = total - total[:, middle, None]
        entropy = -(total @ _FIRST) / step
        capacity = -temperatures * (total @ _SECOND) / step**2
    loop = None if quartic is None else loop[:, middle]
    return AnharmonicProperties(
        engine.crystal, temperatures, bubble[:, middle], tadpole[:, middle], loop, entropy, capacity
    )
