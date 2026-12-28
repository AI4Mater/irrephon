# Phonon linewidths and fixed-cell frequency shifts

This guide shows how to compute how fast phonons decay and how much their frequencies shift through interactions.

**Before you start.** You need a harmonic model and a cubic fit, and a quartic fit for complete shifts. [Interactions and transport](theory/6-interactions-transport.md) explains the processes and the formulas.

**In short.** `SelfEnergy.linewidth(q, temperature)` returns a `Widths` object for a single temperature. Its `hwhm` array gives the half width at half maximum $\Gamma$ in $\mathrm{THz}$ for each branch at $q$. The lifetime is $1/(4\pi\Gamma)$ in $\mathrm{ps}$. Repeat the calculation on a finer integration mesh before you trust a number. When you compare with another code or with an experiment, check first whether it reports half or full widths.

## What it computes

`SelfEnergy` implements the on-shell calculations in [Fu's thesis](https://doi.org/10.7916/d8-wkbr-m336) §§5.2–5.3. The package uses cyclic $\mathrm{THz}$ throughout this interface. The Planck constant $h$ is in $\mathrm{eV}/\mathrm{THz}$. Temperature is in K.

## Example

This uses a synthetic nearest-neighbour model on the silicon lattice.

```python
from benchmarks.check_self_energy import engine

calc = engine([5, 5, 5])
q = [0.4, 0.2, 0]
widths = calc.linewidth(q, 300)
print(widths.frequencies, widths.fwhm, widths.lifetime_ps)
print(calc.linewidth(q, 300, sigma=0.35).hwhm)
shifts = calc.shifts(q, 300, epsilon=0.2)
print(shifts.bubble, shifts.tadpole)
```

Use `SelfEnergy(cubic, pairs, mesh)` with a third-order `OrderInterpolator`, harmonic pairs, and three positive integer mesh divisions. Pass `quartic=(model4, x4)` to `shifts` for the loop. The tuple interface requires the external and integration points to lie on the quartic mesh. Pass `quartic=OrderInterpolator(model4, x4)` for [off-mesh quartic interpolation](ORDER_INTERPOLATION.md). The interpolated quartic loop uses `packing="weighted"` by default. Setting `SelfEnergy(..., average=False)` selects first-anchor interpolation for both cubic and quartic vertices. This overrides the finite-support packing default of `OrderInterpolator.tensor`. The projected acoustic filter can suppress the leading long-wavelength term on aliased meshes. The tuple path expands only requested quartet blocks. The interpolation path builds a full inverse transform once. Without that input, `loop` is `None` and `total` raises. The three contributions exclude thermal expansion and changes in the macroscopic electric field.

A sequence of temperatures returns a list, `calc.linewidth(q, [100, 200, 300])`, and computes the vertices once.

## Normalization

With $N$ integration points and $r$ incoming legs, the energy vertex is

$$
\Psi_r=\frac{N^{1-r/2}}{r!}\,D[L_1,\ldots,L_r].
$$

Each mode column $L$ includes the eigenvector, inverse square root mass and zero-point displacement in $\mathrm{Å}$. The Fourier convention is that of `OrderInterpolator`, with momenta $(-q,p,q-p)$ for the bubble. At $-q$ the eigenvector is the conjugate of the one at $q$. The normalization in thesis Eq. (5.3) gives $1/\sqrt N$ at cubic order. The quartic factor is $1/N$, since the cell sum gives one factor of $N$ while each normal coordinate gives $N^{-1/2}$.

## Widths

The two terms in Eq. (5.4) are returned as `decay` and `collision`. Their sum is the half width $\Gamma$. The thesis plots the full width $2\Gamma$. Multiply $\mathrm{THz}$ by $4.135667696$ to get $\mathrm{meV}$. The lifetime is $1/(4\pi\Gamma)$ $\mathrm{ps}$. A zero width yields infinity, including for excluded modes. A negative numerical width has undefined lifetime.

By default `linewidth` uses linear tetrahedra on the full $\Gamma$-centred mesh. Every mesh cell is cut into six of them along its shortest diagonal, and the frequencies are taken as linear inside each one ([Lehmann and Taut](https://doi.org/10.1002/pssb.2220540211), [Blöchl, Jepsen and Andersen](https://doi.org/10.1103/PhysRevB.49.16223)). The curvature correction of the second paper is not included. A positive `sigma` switches to Gaussian delta functions with that standard deviation in $\mathrm{THz}$. The result averages over degenerate external modes. Tetrahedron weights can differ within a degenerate internal multiplet, so the implementation averages the corresponding squared vertices over that space too. The default degeneracy tolerance is $10^{-7}\ \mathrm{THz}$.

## Real part and differences from printed Eq. (5.5)

Set $P(x)=x/(x^2+\epsilon^2)$ with positive `epsilon` in $\mathrm{THz}$. Let $w$ be the external frequency and $a,b$ the two internal frequencies, with Bose occupations $n_a,n_b$. The bubble sums $18|\Psi_3|^2/h^2$ times

$$
(1+n_a+n_b)[P(w-a-b)-P(w+a+b)]
 +(n_a-n_b)[P(w+a-b)-P(w-a+b)].
$$

This restores the difference-frequency denominator and the opposite signs of the two sum-frequency poles. The test integrates the odd Lorentzian spectral function independently using a Cauchy principal value. The chosen regularization matches phono3py's real bubble. It differs from the thesis's principal-value tetrahedron integration. Converge both $\epsilon$ and mesh density. A Gaussian-broadened width and this Lorentzian-regularized shift have different broadening kernels.

The loop sums $12\Psi_4(2n+1)/h$ for paired opposite momenta. The positive vacuum term comes from the harmonic displacement variance. The tadpole sums the product of the two cubic vertices joined by a $\Gamma$ optical mode, conjugating one vertex, with factor $-36(2n+1)/(h^2 f_{\Gamma})$. Uniform translations are removed explicitly. For a single oscillator at zero temperature, direct number-state perturbation theory gives $+12\Psi_4/h$ and $-60\Psi_3^2/(h^2 f)$, split into bubble $-24$ and tadpole $-36$.

## Polar crystals

Pass a [`HarmonicModel`](HARMONIC.md) with a nonanalytic correction in place of `pairs`. All external and internal modes then include the dipole term. For an external $\Gamma$ point, `linewidth(q, T, q_direction=[1, 1, 0])` and `shifts(..., q_direction=...)` select the reduced approach direction and hence the LO branch. The direction is ignored at other points. A direction must be nonzero and requires a nonanalytic correction. In the linewidth and the bubble shift, internal legs that land on $\Gamma$ share the direction of an external $\Gamma$ point. The thermal pairs in the loop and tadpole do not depend on the external momentum, so they use zero-field modes at $\Gamma$, as does the tadpole's static $\Gamma$ propagator. The cubic vertex has no separate nonanalytic term.

## Validation and limits

Run `python -m tests.test_self_energy` for the internal checks. phono3py is not a dependency of the package. To repeat the comparison, install it with `python -m pip install --group compare` and run `python -m benchmarks.check_self_energy`. The original comparison used phono3py 4.15.0, phonopy 4.15.0 and phonors 0.9.1.

The comparison independently builds real-space supercell FC2 and FC3 for phono3py from the same Si bond potential. At $0$ and $300\ \mathrm{K}$ on a $5\times5\times5$ mesh, six branches each at $\Gamma$, $(0.2,0,0)$ and $(0.4,0.2,0)$ gave the following maximum absolute differences.

| Observable | $\mathrm{THz}$ |
|---|---:|
| Gaussian half width, $\sigma=0.35\ \mathrm{THz}$ | $3.37\times10^{-9}$ |
| Tetrahedron half width | $2.83\times10^{-9}$ |
| Bubble shift, $\epsilon=0.2\ \mathrm{THz}$ | $4.21\times10^{-8}$ |

The external comparison uses degenerate weight averaging on both sides. The loop and tadpole have separate oscillator checks. This validates a model calculation. It does not establish convergence for DFT silicon or reproduce the thesis's material plots.

`python -m benchmarks.check_polar` compares a synthetic polar rocksalt crystal with phono3py at $300\ \mathrm{K}$ on a $4^3$ mesh. Widths at three points, and at $\Gamma$ approached along $[110]$, agree to $5\times10^{-8}\ \mathrm{THz}$. Bubble shifts at the three points agree to $1.2\times10^{-7}\ \mathrm{THz}$.

The default low-frequency cutoff is $0.0001\ \mathrm{THz}$. Check convergence near soft branches. Harmonic pairs must obey the acoustic sum rule at $\Gamma$. The calculation uses stable harmonic modes, fixed force constants, and momentum-weighted cubic anchors by default (`average=True`) for exchange symmetry and the acoustic sum rule. Use `average=False` for the earlier first-anchor convention. See [off-mesh limitations](GRUNEISEN.md). Compare interaction meshes before trusting linewidths. A finite tetrahedralization can change under a shear of the primitive basis. The full-grid implementation stores arrays scaling as $N(3n_a)^3$ per external point. Large production meshes will require batching.
