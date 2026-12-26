# Harmonic model and density of states

Start with the force constants, include the macroscopic electric field for a polar insulator, then use the phonon frequencies to count the modes in each frequency interval.

**Before you start.** [Harmonic phonons](theory/1-lattice-dynamics.md#harmonic-phonons) defines the dynamical matrix. For insulators with charged ions read [Polar crystals](theory/4-interpolation-strain.md#polar-crystals) as well.

**In short.** Use `HarmonicModel(crystal, pairs)` for a nonpolar crystal or a metal, and `HarmonicModel.from_full(...)` with Born charges and the dielectric tensor for a polar insulator. Call `frequencies(q)` for the phonons. Negative values stand for imaginary frequencies.

## Usage

`HarmonicModel` joins short-range force constants to the nonanalytic correction that was removed from them. It can replace a pair list in `SelfEnergy`, `StrainResponse` and `density_of_states`. Plain pair lists still work.

```python
from irrephon import HarmonicModel, density_of_states

model = HarmonicModel.from_full(crystal, pairs, supercell, born, dielectric)
model.frequencies([0, 0, 0], q_direction=[1, 0, 0])   # signed THz
dos = density_of_states(crystal, model, [20, 20, 20])
print(dos.frequencies, dos.total, dos.projected)
```

`from_full` expects ordinary supercell force constants and subtracts the dipole interpolation of that supercell. Use `HarmonicModel(crystal, short_pairs, nac)` only when the pairs are already short ranged. Born charges follow the phonopy layout of [`NonanalyticCorrection`](../irrephon/nac.py). `strain_io.read_dielectric(path, crystal)` reads both tensors from a VASP `LEPSILON` OUTCAR in the site order of `crystal`.

The dipole term is the reciprocal part of the Ewald sum. The real-space part, which phonopy includes since version 4.16, is short ranged and stays in the interpolated remainder. On a $4\times4\times4$ supercell of rocksalt or fluorite the two programs agree to $10^{-9}\ \mathrm{eV}/(\mathrm{Å}^2\,\mathrm{amu})$ in the dynamical matrix. A supercell only a few $\mathrm{Å}$ wide needs a longer sum: pass `n_g=3000` to `from_full` or `phonon_spectrum`. In a triclinic $2\times1\times2$ test cell this lowered the difference from $10^{-3}$ to $5\times10^{-9}$.

`gradient(q)` is the analytic derivative of the mass-weighted matrix with respect to the Cartesian angular wavevector. It differentiates the reciprocal dipole sum term by term. At $\Gamma$, `gradient(q)` omits the singular term and uses zero macroscopic field. For the **frequencies** in a directional limit, pass the approach direction in reciprocal coordinates to `frequencies(q, q_direction=...)`.

## Density of states

The total has units of states per $\mathrm{THz}$ and primitive cell and integrates to $3n_a$. `projected[a]` is the share of atom $a$. The default uses linear tetrahedra. `sigma` selects Gaussian broadening in $\mathrm{THz}$. Unstable modes appear at negative frequency.

Without explicit `frequencies` the tetrahedron DOS is averaged over equal bins, so the sum times the bin width is exactly $3n_a$, also for flat bands. Explicit `frequencies` return point values. The code then warns about states in flat parts of a band, including a flat branch that crosses others, and about bands between two samples.

Diagonalization uses symmetry-distinct points. Every real-space force-constant block is compared with its image under each operation. Born charges and the dielectric tensor must be invariant under the same operations. Relative errors above `symmetry_rtol`, by default $10^{-4}$, are rejected. The error is summed over all blocks and divided by the summed size of the force constants. A term that passes can still change soft or long-wavelength acoustic modes strongly. Near an instability, tighten the limit, or set `symmetry=False` and compare. Site weights at the other points follow the atom permutation of each operation, including nonsymmorphic ones. Members of a degenerate multiplet share their average site weight. The tetrahedron sum uses the full grid.

## Checks

```sh
python -m unittest tests.test_polar tests.test_dos
python -m benchmarks.check_polar    # requires phono3py
```

The tests compare gradients with finite differences for rocksalt and wurtzite, and compare the site-projected DOS of wurtzite with a sum over the full grid. A one-dimensional chain checks the tetrahedron DOS against its analytic form. These are synthetic models. For the NaCl calculations and their sensitivity to mesh size, see the [material comparisons](FU_COVERAGE.md).
