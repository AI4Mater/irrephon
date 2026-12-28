# Harmonic properties

This guide explains how to calculate phonon frequencies, the density of states, thermal properties and neutron intensities from harmonic force constants.

**Before you start.** [Harmonic phonons](theory/1-lattice-dynamics.md#harmonic-phonons) defines the dynamical matrix. For insulators with charged ions read [Polar crystals](theory/4-interpolation.md#polar-crystals) as well.

**In short.** Use `HarmonicModel(crystal, pairs)` for a nonpolar crystal or a metal, and `HarmonicModel.from_full(...)` with Born charges and the dielectric tensor for a polar insulator. Call `frequencies(q)` for the phonons. Negative values stand for imaginary frequencies.

## Usage

`pairs` is a list of force constants between pairs of atoms, for example from [`OrderMesh.pairs`](ORDER.md). A `HarmonicModel` combines it with the nonanalytic correction of a polar crystal. Functions such as `SelfEnergy`, `StrainResponse` and `density_of_states` accept either.

```python
from irrephon import HarmonicModel, density_of_states

model = HarmonicModel.from_full(crystal, pairs, supercell, born, dielectric)
model.frequencies([0, 0, 0], q_direction=[1, 0, 0])   # signed THz
dos = density_of_states(crystal, model, [20, 20, 20])
print(dos.frequencies, dos.total, dos.projected)
```

The force constants of a supercell calculation contain the dipole part. `from_full` subtracts it, so that only the short-range part is interpolated. Use `HarmonicModel(crystal, short_pairs, nac)` if this has already been done. Born charges follow the phonopy layout of [`NonanalyticCorrection`](../irrephon/harmonic/nac.py). `irrephon.io.vasp.read_dielectric(path, crystal)` reads both tensors from a VASP `LEPSILON` OUTCAR in the site order of `crystal`.

The dipole term is the reciprocal part of the Ewald sum. The real-space part, which phonopy includes since version 4.16, is short ranged and stays in the interpolated remainder. On a $4\times4\times4$ supercell of rocksalt or fluorite the two programs agree to $10^{-9}\ \mathrm{eV}/(\mathrm{Å}^2\,\mathrm{amu})$ in the dynamical matrix. A supercell only a few $\mathrm{Å}$ wide needs a longer sum: pass `n_g=3000` to `from_full` or `phonon_spectrum`. In a triclinic $2\times1\times2$ test cell this lowered the difference from $10^{-3}$ to $5\times10^{-9}$.

At $\Gamma$ the frequencies of a polar crystal depend on the direction of approach. Pass it in reduced coordinates as `q_direction`. Without it the macroscopic field is zero. `gradient(q)` is the analytic derivative of $\mathcal D$ with respect to the Cartesian wavevector $k$. At $\Gamma$ it always uses zero field.

## Branches along a path

`band_structure` follows the standard path of [seekpath](https://seekpath.readthedocs.io), or the corners that you pass as a third argument. It returns one `BandSegment` for each straight piece. A column of `frequencies` follows one branch through crossings with branches of other irreps. Branches of the same irrep are sorted by frequency, so columns exchange their patterns if two of them cross by accident. [Chapter 2](theory/2-symmetry.md#following-a-branch) explains the method. The irreps have their [standard names](conventions.md#names-of-irreps), by default those of CDML, which belong to one line of the Brillouin zone. End a segment of your own path where it leaves the zone or meets a point of higher symmetry.

```python
from irrephon import band_structure

for segment in band_structure(crystal, model):
    print(segment.names)                # ('GM', 'X') for the segment from Γ to X
    for irrep, branch in zip(segment.irreps, segment.frequencies.T):
        ...  # plot branch against segment.distances, one colour per irrep
    print(segment.start, segment.end)   # compatibility relations
```

For a polar model the value at $\Gamma$ is the limit along the segment, so the longitudinal branch joins its own line. Force constants that lack the symmetry of the atomic positions raise an error. Average them first with `symmetrize_force_constants` from `irrephon.harmonic.realspace`.

## Rotational invariance

`invariance_residual` measures how well force constants obey the conditions for translations, rotations and a crystal without stress. `enforce_invariance` finds the smallest correction. [Chapter 1](theory/1-lattice-dynamics.md#turning-the-crystal) derives the rules.

```python
from irrephon import enforce_invariance, invariance_residual

print(invariance_residual(crystal, pairs).largest)   # eV/Å², eV/Å, eV
pairs = enforce_invariance(crystal, pairs)
```

* **When it matters.** Mainly for the bending modes of sheets and chains. In a bulk crystal the correction chiefly changes the acoustic slopes.
* **Supercell.** The correction also changes frequencies that the supercell had measured directly. The change shrinks as the supercell grows. With our DFT forces for graphene on the smallest mesh that contains $K$, the lowest branch becomes quadratic, but its frequency at $K$ falls from $16.2$ to $14.2\ \mathrm{THz}$. Always compare both sets of frequencies. If such a shift is too large, use a larger supercell instead.
* **Stress.** The Huang conditions assume a relaxed cell. Pass `stress_free=False` for a stretched sheet. Its bending branch is linear. The conditions do not detect an isotropic pressure on a bulk crystal, because it cancels in them.
* **Polar crystals.** Dipole forces decay too slowly for these sums. C. Lin, S. Poncé and N. Marzari, [npj Comput. Mater. **8**, 236 (2022)](https://doi.org/10.1038/s41524-022-00920-6), treat that case. It is not implemented here.

## Density of states

The total has units of states per $\mathrm{THz}$ and primitive cell and integrates to $3n_a$. `projected[a]` is the share of atom $a$. The default uses linear tetrahedra. `sigma` selects Gaussian broadening in $\mathrm{THz}$. Unstable modes appear at negative frequency.

**Frequencies.** By default the result is an average over equal intervals of frequency. Their sum times the width is exactly $3n_a$, also for flat bands. If you pass `frequencies`, you get the values at these points. The code then warns about flat bands and about bands that lie between two of the points.

**Symmetry.** The code diagonalizes the dynamical matrix only at wavevectors that symmetry does not relate. The force constants, Born charges and dielectric tensor must therefore have the symmetry of the crystal. The code raises an error if their relative deviation exceeds `symmetry_rtol`, by default $10^{-4}$. A smaller deviation can still affect soft modes and long acoustic waves. Near an instability, decrease the limit, or compare with `symmetry=False`.

## Free energy, heat capacity and displacements

`thermal_properties` adds up the harmonic modes on a mesh. [Chapter 1](theory/1-lattice-dynamics.md#vibrations-at-a-temperature) explains the formulas.

```python
from irrephon import thermal_properties

thermal = thermal_properties(crystal, model, [20, 20, 20], [0, 100, 300])
print(thermal.free_energy, thermal.entropy, thermal.heat_capacity)   # eV, eV/K, eV/K per primitive cell
print(thermal.displacements[2, 0])                                   # Å², atom 0 at 300 K
```

The free energy and the energy include the zero-point part. `displacements` holds the tensors $\langle u_\alpha u_\beta\rangle$ in Cartesian axes. For an isotropic site the crystallographic factor is $B=8\pi^2\langle u_x^2\rangle$.

* **Volume.** All values belong to the fixed cell of the force constants. For thermal expansion see [this guide](QUASIHARMONIC.md), and for the effect of the interactions between phonons [this one](SELF_ENERGY.md#free-energy-entropy-and-heat-capacity).
* **Mesh.** The three acoustic modes at $\Gamma$ have zero frequency and are left out. Their share vanishes as the mesh grows, slowest for the displacements, whose error at $T>0$ falls as the inverse of the mesh division in three dimensions. Compare two meshes. In a sheet or a chain the harmonic displacements at $T>0$ grow without limit as the mesh is refined.
* **Soft and unstable modes.** Imaginary frequencies are counted as negative. Modes between $-$`cutoff` and `cutoff`, by default $0.01\ \mathrm{THz}$, are left out, with a warning if there are more than the three acoustic ones at $\Gamma$. A frequency below $-$`cutoff` raises an error, since the mode has no harmonic free energy.

## Neutron intensities

`phonon_scattering` predicts how strongly each phonon appears in coherent inelastic neutron scattering. [Chapter 1](theory/1-lattice-dynamics.md#seeing-phonons-with-neutrons) explains the formula.

```python
from irrephon import phonon_scattering

result = phonon_scattering(crystal, model, wavevectors, {"Na": 3.63, "Cl": 9.577}, 300,
                           displacements=thermal.displacements[2])
print(result.frequencies, result.creation)   # THz, fm² per primitive cell
```

* **Wavevectors.** Give the full momentum transfer in reduced coordinates of the primitive cell, including the reciprocal lattice vector. For indices `hkl` of a conventional cell with lattice vectors in the columns of `conventional`, use `hkl @ np.linalg.inv(conventional) @ crystal.lattice`.
* **Scattering lengths.** Take the coherent values in fm from a table such as that of [NIST](https://www.ncnr.nist.gov/resources/n-lengths/). For X-rays pass an array of form factors with shape (wavevectors, atoms).
* **Temperature.** `creation` is the peak where the neutron loses energy and `annihilation` the one where it gains energy. Pass displacement tensors for the same temperature, or the Debye–Waller factors are one.
* **Degenerate modes.** Only their summed intensity is defined. It is divided equally among them.
* **Modes near zero frequency.** The one-phonon formula fails there. Intensities of modes below `cutoff` and of unstable modes are NaN, while `structure_factors` remain available.
* **Comparison with an experiment.** The measured cross section contains the additional factor $k_\mathrm{final}/k_\mathrm{initial}$. Instrument resolution, incoherent scattering and multiphonon scattering are not included. The scale agrees with phonopy after multiplication of its result by $0.0662607$, which is Planck's constant in its units.

## Tests

```sh
python -m unittest tests.test_polar tests.test_dos tests.test_thermal tests.test_bands tests.test_scattering
python -m benchmarks.check_polar    # requires phono3py
```

The tests compare gradients with finite differences for rocksalt and wurtzite, and compare the site-projected DOS of wurtzite with a sum over the full grid. A one-dimensional chain checks the tetrahedron DOS against its analytic form. The thermal properties are compared with closed forms for independent oscillators, with the classical limit, and with sums over the full grid of wurtzite. The connected branches are compared with sorted frequencies, and the compatibility relations with a published example. The invariance tests use springs at rest, bonds under tension and a sheet. The neutron intensities reproduce the acoustic structure factors of $\mathrm{KLiSO_4}$ printed in the UNISOFT manual and an exact sum over all modes. The [material comparisons](FU_COVERAGE.md) contain NaCl calculations on several meshes.
