"""Generalized quasiharmonic approximation (PRB 106, 014314): strain, elasticity and heat at any temperature and stress."""

import warnings
from copy import copy
from dataclasses import dataclass

import numpy as np

from ..harmonic.dynamical import eigenvalues_to_thz
from ..harmonic.modes import KB, H, bose, heat_capacity
from ..harmonic.thermal import thermal_properties
from ..symmetry.operations import grid_symmetry
from .elastic import (
    GPA,
    StrainInvariants,
    _work,
    _work_slope,
    biot_strain,
    cauchy_stress,
    components,
    deformed_crystal,
    design_strains,
    elastic_tensor,
    fit_invariants,
    lagrangian_maps,
    sound_velocities,
    stress_strain_tensor,
    tensor,
)
from .gruneisen import strained_crystal, taylor
from .strain_expansion import StrainExpansion

_VOIGT = np.array([1, 1, 1, np.sqrt(0.5), np.sqrt(0.5), np.sqrt(0.5)])


class StrainedPhonons:
    """Phonons of the cell (1 + tE)A from strain derivatives at the reference cell.

    A polar response known only along exp(tE) uses that cell instead.

    Use it in place of a `HarmonicModel` of the strained cell in `Quasiharmonic`.
    A `StrainResponse` gives the dynamical matrix to first order in t, a
    `HigherStrainResponse` to the order of its tensors.

    Parameters
    ----------
    response
        `StrainResponse` or `HigherStrainResponse` along the strain E.
    amplitude
        Amplitude t.
    """

    def __init__(self, response, amplitude):
        self.response, self.amplitude = response, float(amplitude)
        self.first = getattr(response, "first", response)
        self.harmonic = self.first.harmonic
        crystal, strain = self.harmonic.crystal, self.first.strain
        self._orders, self._variable = 1, "trace"
        if self.first is not response:
            self._orders = response.orders
            self._variable = response.variable
        if self._variable == "trace":
            self.crystal = deformed_crystal(crystal, self.amplitude * strain)
        else:
            self.crystal = strained_crystal(crystal, self.amplitude, strain)

    def frequencies(self, q):
        """Signed frequencies in THz at a reduced wavevector."""
        t = self.amplitude
        if self._orders == 1:
            terms = [self.first.derivative(q)]
        else:
            terms = [self.response.derivative(q, n, variable=self._variable) for n in range(1, self._orders + 1)]
        return eigenvalues_to_thz(np.linalg.eigvalsh(self.harmonic.dynamical(q) + taylor(t, terms)))


class VibrationalFreeEnergy:
    r"""Vibrational free energy of one strained cell at several temperatures.

    Use it in place of a `HarmonicModel` of the strained cell in `Quasiharmonic`,
    with the free energies of `scph_from_force_constants`,
    `corrected_free_energy` or `sampled_free_energy`.

    Parameters
    ----------
    crystal
        Strained primitive cell. The strain is read from its lattice.
    temperatures
        Temperatures in K.
    free_energies
        Free energies in eV per primitive cell, relative to the atoms at rest in the strained cell.
    model, mesh
        `HarmonicModel` without unstable modes at the same strain, for example
        self-consistent phonons at one of the temperatures, and its wavevector mesh.
    errors
        Standard errors of the free energies in eV. The default gives all the same weight.
    degree
        Degree of the polynomial in the temperature.

    Attributes
    ----------
    residual
        Root mean square misfit in eV, or in units of the errors if they are given.

    Notes
    -----
    A least-squares fit describes the difference from the free energy of the model:

    .. math:: F(T) = F_\mathrm{model}(T) + \sum_{k=0}^{K} c_k T^k .

    The entropy and the heat capacity are derivatives of this function. With
    a free energy at zero temperature, c₁ = 0, so that the entropy vanishes
    there. If all cells have errors, `Quasiharmonic` gives each of them the
    inverse of its error as weight in the fit of the strain.
    """

    def __init__(self, crystal, temperatures, free_energies, model, mesh, *, errors=None, degree=2):
        t, f = np.asarray(temperatures, float), np.asarray(free_energies, float)
        if t.ndim != 1 or f.shape != t.shape or not np.isfinite([t, f]).all() or np.any(t < 0) or len(np.unique(t)) < len(t):
            raise ValueError("expected one finite free energy for each of several different temperatures")
        if not isinstance(degree, (int, np.integer)) or not 1 <= degree < len(t):
            raise ValueError(f"expected a degree between 1 and {len(t) - 1} for {len(t)} temperatures")
        if np.max(abs(model.crystal.lattice - crystal.lattice)) > 1e-6:
            raise ValueError("the model belongs to another cell")
        if model.crystal.species != crystal.species or not np.allclose(model.crystal.masses, crystal.masses):
            raise ValueError("the model has other atoms")
        if errors is not None:
            errors = np.asarray(errors, float)
            if errors.shape != t.shape or not np.isfinite(errors).all() or np.any(errors <= 0):
                raise ValueError("expected one positive error for each free energy")
        self.crystal, self.temperatures, self.free_energies, self.errors = crystal, t, f, errors
        self.model, self.mesh, self.degree, self._known = model, mesh, degree, {}
        self._fit()

    def _fit(self):
        t, f, errors, degree = self.temperatures, self.free_energies, self.errors, self.degree
        self._middle, self._scale = (t.max() + t.min()) / 2, (t.max() - t.min()) / 2
        weight = np.ones(len(t)) if errors is None else 1 / errors
        rest = (f - self._harmonic(t)[0]) * weight
        if t.min() == 0:
            if degree < 2:
                raise ValueError("a table that starts at 0 K needs a degree of at least 2, since its entropy vanishes there")
            self._middle, self._scale = 0.0, t.max()
        rows = np.vander((t - self._middle) / self._scale, degree + 1, increasing=True) * weight[:, None]
        used = np.arange(degree + 1) != (1 if t.min() == 0 else -1)
        self._x = np.zeros(degree + 1)
        self._x[used], _, rank, _ = np.linalg.lstsq(rows[:, used], rest, rcond=1e-10)
        if rank < used.sum():
            raise ValueError("the errors differ too much between the temperatures to determine the polynomial")
        self.residual = float(np.sqrt(np.mean((rows @ self._x - rest) ** 2)))

    def _harmonic(self, t):
        t = np.atleast_1d(t)
        new = [x for x in t if x not in self._known]
        if new:
            found = thermal_properties(self.model.crystal, self.model, self.mesh, new)
            self._known.update(zip(new, np.transpose([found.free_energy, found.entropy, found.heat_capacity]), strict=True))
        return np.transpose([self._known[x] for x in t])

    def sample(self, t):
        """Free energy in eV, entropy and heat capacity in eV/K at one temperature."""
        low, high = self.temperatures.min(), self.temperatures.max()
        if not low - 1e-9 <= t <= high + 1e-9:
            raise ValueError(f"no free energy at {t:g} K, only between {low:g} and {high:g} K")
        change = np.polynomial.Polynomial(self._x, domain=[self._middle - self._scale, self._middle + self._scale])
        slope = change.deriv()
        return self._harmonic(t)[:, 0] + [change(t), -slope(t), -t * slope.deriv()(t)]

    def resampled(self, rng):
        """The same table with a random error added to each free energy."""
        if self.errors is None:
            raise ValueError("a resampled table needs the errors of the free energies")
        found = copy(self)
        found.free_energies = self.free_energies + self.errors * rng.normal(size=len(self.errors))
        found._fit()
        return found


@dataclass
class QuasiharmonicState:
    """Equilibrium of a crystal at one temperature and stress, per primitive cell.

    Attributes
    ----------
    temperature
        Temperature in K.
    stress
        True stress in GPa, positive under tension.
    strain
        Biot strain ε of the cell (1 + ε)A.
    lattice
        Lattice vectors as columns, in Å.
    volume
        Cell volume in Å³.
    free_energy
        Static plus vibrational Helmholtz energy in eV.
    entropy
        Entropy in eV/K.
    expansion
        Thermal expansion tensor in 1/K. Its value along a unit vector n is
        the linear coefficient nᵀαn, and its trace is the volume coefficient.
    heat_capacity
        Heat capacity at fixed strain in eV/K.
    heat_capacity_stress
        Heat capacity at fixed stress in eV/K.
    isothermal, adiabatic
        Elastic constants in GPa as 6×6 Voigt matrices, the second derivatives
        of the energy by the Lagrangian strain from this cell. None if only
        symmetric strains were sampled.
    density
        Mass density in g/cm³.
    """

    temperature: float
    stress: np.ndarray
    strain: np.ndarray
    lattice: np.ndarray
    volume: float
    free_energy: float
    entropy: float
    expansion: np.ndarray
    heat_capacity: float
    heat_capacity_stress: float
    isothermal: np.ndarray | None
    adiabatic: np.ndarray | None
    density: float

    def _elastic(self, adiabatic):
        if self.isothermal is None:
            raise ValueError("elastic constants need strained cells that lower the symmetry")
        return self.adiabatic if adiabatic else self.isothermal

    def stiffness(self, *, adiabatic=False):
        """Change of the true stress with strain in GPa. It equals the elastic constants at zero stress."""
        return stress_strain_tensor(self._elastic(adiabatic), self.stress)

    def bulk_modulus(self, *, adiabatic=False):
        """Voigt average of the bulk modulus in GPa, exact for a cubic crystal under pressure."""
        return float(self.stiffness(adiabatic=adiabatic)[:3, :3].mean())

    def sound_velocities(self, direction, *, adiabatic=True):
        """Speeds in m/s, ascending, and polarizations of elastic waves along a Cartesian direction."""
        return sound_velocities(self._elastic(adiabatic), self.stress, self.density, direction)


class Quasiharmonic:
    r"""Free energy of a crystal as a function of temperature and strain.

    The static energy and the phonons depend on the strain, and the phonons at
    fixed strain are harmonic unless `anharmonic` corrects them. The equilibrium
    strain follows from the balance of the free energy with the applied stress.

    Parameters
    ----------
    crystal
        Unstrained primitive cell.
    energy
        `StrainEnergy` from `fit_strain_energy`.
    phonons
        `HarmonicModel` of several strained primitive cells, or `StrainedPhonons`.
        The strain is read from the lattice of each. Or one `StrainExpansion`,
        which is evaluated at as many strains as `order` needs. Or a
        `VibrationalFreeEnergy` of several strained cells, which includes the
        interactions of the phonons. `state` then accepts only temperatures
        between those of the tables.
    mesh
        Three divisions of the wavevector mesh. None for `VibrationalFreeEnergy`.
    order
        Order in the strain of the vibrational free energy. The default is 2
        for a list of models and 4 for a `StrainExpansion`.
    symmetric
        Use only strains that preserve all symmetry. Fewer cells are needed,
        and the elastic constants are not available.
    cutoff
        Frequency in THz below which a mode is left out. These must be the
        three acoustic modes at Γ.
    anharmonic
        `AnharmonicProperties` of several strained cells, which add the
        interactions of the phonons. The strain is read from the crystal of
        each. `state` then accepts only the temperatures of these results.
    anharmonic_order
        Order in the strain of the anharmonic free energy.

    Attributes
    ----------
    residual
        Relative misfit of the vibrational free energy at zero temperature, or
        at the lowest temperature of the tables.

    Notes
    -----
    .. math:: F(T, \epsilon) = V(\epsilon) + \frac{1}{N_q} \sum_{qj} \left[
        \frac{h f_{qj}(\epsilon)}{2} + k_B T \ln\left(1 - e^{-h f_{qj}(\epsilon)/k_B T}\right) \right]

    At each temperature the vibrational part is fitted by the invariant
    polynomials of the point group, the same ones that describe V. The
    anharmonic part gets its own polynomial.
    """

    def __init__(self, crystal, energy, phonons, mesh=None, *, order=None, symmetric=False, cutoff=1e-2,
                 anharmonic=None, anharmonic_order=2):
        if not np.allclose(energy.invariants.crystal.lattice, crystal.lattice, atol=1e-8, rtol=0):
            raise ValueError("the elastic energy belongs to another reference cell")
        if energy.invariants.symmetric and not symmetric:
            raise ValueError("the elastic energy covers only symmetric strains, set symmetric=True")
        if not isinstance(phonons, StrainExpansion):
            phonons = list(phonons)
        tables = not isinstance(phonons, StrainExpansion) and any(isinstance(x, VibrationalFreeEnergy) for x in phonons)
        if tables:
            if not all(isinstance(x, VibrationalFreeEnergy) for x in phonons):
                raise ValueError("give either phonons or tables of free energies for all strained cells")
            if mesh is not None or anharmonic is not None:
                raise ValueError("tables of free energies contain the mesh and the interactions, leave out `mesh` and `anharmonic`")
            mesh = (1, 1, 1)
        mesh = np.asarray(mesh)
        if mesh.shape != (3,) or not np.issubdtype(mesh.dtype, np.integer) or np.any(mesh <= 0):
            raise ValueError("expected three positive integer mesh divisions")
        self.crystal, self.energy, self.mesh = crystal, energy, mesh
        if isinstance(phonons, StrainExpansion):
            order = 4 if order is None else order
            if phonons.symmetric and not symmetric:
                raise ValueError("the expansion covers only symmetric strains, set symmetric=True")
            if not np.allclose(phonons.crystal.lattice, crystal.lattice, atol=1e-8, rtol=0):
                raise ValueError("the expansion belongs to another reference cell")
            count = (order + 1) // 2
            sizes = phonons.extent * np.arange(1, count + 1) / count
            samples = design_strains(crystal, order, sizes, source="energy", symmetric=symmetric)
            phonons = [phonons.at(e) for e in samples]
        order = 2 if order is None else order
        self.invariants = StrainInvariants(crystal, order, symmetric)
        self.strains = np.array([biot_strain(crystal, m.crystal) for m in phonons])
        # Fails early if the cells do not determine the polynomial.
        fit_invariants(self.invariants, self.strains, np.zeros(len(self.strains)))
        self.tables = phonons if tables else None
        self._weights = None
        if tables and all(x.errors is not None for x in phonons):
            self._weights = [1 / np.sqrt(np.mean(x.errors**2)) for x in phonons]
        self.modes = None if tables else [self._modes(m, e, cutoff) for m, e in zip(phonons, self.strains, strict=True)]
        lowest = max(x.temperatures.min() for x in phonons) if tables else 0.0
        self.extent = float(np.max(np.linalg.norm(self.strains, axis=(1, 2))))
        self.residual = float(fit_invariants(self.invariants, self.strains, self._sample(lowest)[0], weights=self._weights)[1])
        self._corrections = None
        if anharmonic is not None:
            self._corrections = self._correct(list(anharmonic), anharmonic_order, symmetric)

    def _correct(self, results, order, symmetric):
        """Temperatures, invariants and their coefficients for F, S and C of the anharmonic part."""
        if not results or any(r.loop is None for r in results):
            raise ValueError("the anharmonic part needs results with quartic force constants for several strained cells")
        temperatures = results[0].temperatures
        if any(not np.array_equal(r.temperatures, temperatures) for r in results):
            raise ValueError("all anharmonic results must have the same temperatures")
        invariants = StrainInvariants(self.crystal, order, symmetric)
        strains = np.array([biot_strain(self.crystal, r.crystal) for r in results])
        self.extent = min(self.extent, float(np.max(np.linalg.norm(strains, axis=(1, 2)))))
        values = np.array([[r.free_energy, r.entropy, r.heat_capacity] for r in results])
        x = fit_invariants(invariants, strains, values.reshape(len(results), -1))[0]
        return temperatures, invariants, x.reshape(len(x), 3, -1)

    def _modes(self, model, strain, cutoff):
        grid = grid_symmetry(model.crystal, self.mesh)
        waves = np.indices(tuple(self.mesh)).reshape(3, -1).T[grid.representatives] / self.mesh
        f = np.array([model.frequencies(q) for q in waves])
        if f.min() < -cutoff:
            raise ValueError(f"unstable mode at {f.min():.4g} THz in the cell with strain {strain.round(4).tolist()}")
        used = f > cutoff
        if used[0].sum() != f.shape[1] - 3 or not used[1:].all():
            raise ValueError(f"only the three acoustic modes at Γ may lie below the cutoff of {cutoff:g} THz")
        weight = np.bincount(grid.star)[:, None] / len(grid.star) * used
        return H * f[used], weight[used]

    def _sample(self, t):
        """Vibrational free energy, entropy and heat capacity of every strained cell."""
        if self.tables is not None:
            return np.array([x.sample(t) for x in self.tables]).T
        rows = []
        for x, w in self.modes:
            free, entropy, capacity = w @ x / 2, 0.0, 0.0
            if t > 0:
                reduced = x / (KB * t)
                logarithm = np.log(-np.expm1(-reduced))
                free += KB * t * (w @ logarithm)
                entropy = KB * (w @ (reduced * bose(reduced) - logarithm))
                capacity = w @ heat_capacity(x / H, t)
            rows.append((free, entropy, capacity))
        return np.array(rows).T

    def _expand(self, t):
        """Functions of the strain for free energy, entropy and heat capacity at one temperature."""
        parts = [(self.invariants, fit_invariants(self.invariants, self.strains, self._sample(t).T, weights=self._weights)[0])]
        if self._corrections is not None:
            temperatures, invariants, x = self._corrections
            found = np.flatnonzero(np.isclose(temperatures, t, rtol=1e-9, atol=1e-9))
            if not len(found):
                raise ValueError(f"no anharmonic result at {t:g} K, only at {temperatures.tolist()} K")
            parts.append((invariants, x[:, :, found[0]]))
        b = self.invariants.directions

        def at(strain):
            y = self.invariants.coordinates(strain)

            def total(i, k):
                return sum(np.tensordot(inv.rows(y, k)[0], x[:, i], (0, 0)) for inv, x in parts)

            f, s = ([total(i, k) for k in range(3)] for i in range(2))
            static = self.energy.expand(strain)
            capacity = float(total(2, 0))
            return (
                (static[0] + float(f[0]), static[1] + b @ f[1], static[2] + b @ f[2] @ b.T),
                (float(s[0]), b @ s[1]),
                capacity,
            )

        return at

    def resampled(self, seed=0):
        """The same calculation with a random error added to every free energy of the tables.

        The scatter of the states of several such copies is their standard error.
        """
        if self.tables is None:
            raise ValueError("only tables of free energies have errors")
        rng = np.random.default_rng(seed)
        return Quasiharmonic(self.crystal, self.energy, [x.resampled(rng) for x in self.tables], None, order=self.invariants.order,
                             symmetric=self.invariants.symmetric)

    def state(self, temperature, *, pressure=None, stress=None):
        """Equilibrium at a temperature and a pressure or stress.

        Parameters
        ----------
        temperature
            Temperature in K.
        pressure
            Hydrostatic pressure in GPa.
        stress
            True stress as a symmetric 3×3 tensor in GPa, positive under
            tension. The default is zero stress.

        Returns
        -------
        QuasiharmonicState
            Strain, thermal expansion, heat capacities and elastic constants.
        """
        t = float(temperature)
        if not np.isfinite(t) or t < 0:
            raise ValueError("expected nonnegative finite temperature in K")
        if pressure is not None and stress is not None:
            raise ValueError("give either a pressure or a stress")
        target = -float(pressure or 0) * np.eye(3) if stress is None else np.asarray(stress, float)
        if target.shape != (3, 3) or not np.isfinite(target).all() or not np.allclose(target, target.T, atol=1e-10):
            raise ValueError("expected a finite symmetric 3×3 stress")
        b = self.invariants.directions
        wanted = components(target)
        if np.max(abs(b @ (b.T @ wanted) - wanted)) > 1e-8 * max(1.0, np.max(abs(wanted))):
            raise ValueError("this stress lowers the symmetry, which symmetric=True excludes")
        true = target / GPA
        rest = abs(np.linalg.det(self.crystal.lattice))
        at = self._expand(t)
        y = np.zeros(b.shape[1])
        for _ in range(60):
            strain = tensor(b @ y)
            (_, slope, curve), _, _ = at(strain)
            force = b.T @ (slope - _work(true, strain, rest))
            jacobian = b.T @ (curve - _work_slope(true, strain, rest)) @ b
            if np.linalg.eigvalsh((jacobian + jacobian.T) / 2)[0] <= 0:
                raise ValueError(f"no stable cell at {t:g} K and this stress within the fitted strains")
            step = -np.linalg.solve(jacobian, force)
            # Newton steps stay inside the region where the polynomials are known.
            step *= min(1.0, self.extent / max(np.linalg.norm(step), 1e-300))
            y = y + step
            if np.linalg.norm(step) < 1e-13:
                break
        else:
            raise ValueError(f"the strain at {t:g} K did not converge")
        limit = min(self.extent, self.energy.extent)
        if np.linalg.norm(y) > 1.05 * limit:
            warnings.warn(
                f"strain {np.linalg.norm(y):.3g} at {t:g} K lies outside the sampled range {limit:.3g}",
                RuntimeWarning,
                stacklevel=2,
            )
        strain = tensor(b @ y)
        (free, slope, curve), (entropy, entropy_slope), capacity = at(strain)
        jacobian = b.T @ (curve - _work_slope(true, strain, rest)) @ b
        # At fixed stress the entropy gradient drives the strain, since ∂²F/∂ε∂T = -∂S/∂ε.
        rate = b @ np.linalg.solve(jacobian, b.T @ entropy_slope)
        cell = np.eye(3) + strain
        velocity = tensor(rate) @ np.linalg.inv(cell)
        volume = rest * np.linalg.det(cell)
        isothermal = adiabatic = None
        if t > 0 and capacity <= 0 and self.tables is not None:
            warnings.warn(f"the heat capacity at {t:g} K is not positive, use more accurate free energies or a lower `degree`; "
                          "without it `adiabatic` equals `isothermal`", RuntimeWarning, stacklevel=2)
        if not self.invariants.symmetric:
            isothermal = elastic_tensor(slope, curve, strain, rest)
            adiabatic = isothermal.copy()
            if capacity > 0:
                heat = lagrangian_maps(strain)[0] @ entropy_slope * _VOIGT
                adiabatic += t / (capacity * volume) * np.outer(heat, heat)
            isothermal, adiabatic = GPA * isothermal, GPA * adiabatic
        return QuasiharmonicState(
            temperature=t,
            stress=GPA * cauchy_stress(slope, strain, rest),
            strain=strain,
            lattice=cell @ self.crystal.lattice,
            volume=volume,
            free_energy=free,
            entropy=entropy,
            expansion=(velocity + velocity.T) / 2,
            heat_capacity=capacity,
            heat_capacity_stress=capacity + t * float(entropy_slope @ rate),
            isothermal=isothermal,
            adiabatic=adiabatic,
            density=float(self.crystal.masses.sum() * 1.66053906660 / volume),
        )
