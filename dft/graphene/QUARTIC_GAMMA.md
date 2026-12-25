# Graphene Γ quartic pilot

This two-atom pilot tests fourth derivatives, VASP force precision and the amplitude range before a larger mesh calculation. All displacement legs are at Γ. A Γ-only tensor cannot reproduce the spatial moments in Fu's Fig. 6(b).

[Inputs](gamma_quartic) contain 24 training and 12 validation calculations. Each folder contains POSCAR, INCAR and KPOINTS. Use the same carbon PAW dataset as the archived Γ cubic jobs. POTCAR and scheduler scripts are outside this bundle. The electronic settings come from the primitive Γ cubic equilibrium run, including ENCUT 625 eV, SIGMA 0.2 eV, a Γ-centered 100×100×1 mesh and KPAR 16. Run static calculations only.

## Measurements

SS-BID seed 167 gives two training directions for the three independent quartic coefficients, with rank 3 and condition 2.007. The independent direction uses seed 718. In each case C2 moves opposite C1. For a direction $u$ normalized to unit maximum atomic displacement, the third force difference is

$$
y(h)=\frac{F(3hu)-3F(hu)+3F(-hu)-F(-3hu)}{8h^3}.
$$

Steps are 0.006, 0.008, 0.018 and 0.024 Å. Each pattern needs six distinct magnitudes after sharing 0.018 and 0.024 Å. Both signs are needed. The maximum motion of **each atom** is 0.072 Å and the relative shift can reach 0.144 Å. The stencil cancels constant forces. It uses no equilibrium run.

The old 0.108 Å inputs are archived in `gamma_quartic_superseded_0108`. Use only `gamma_quartic` for calculations. The smaller range reduces the risk of sampling strong electronic nonlinearity. A gap opening at the previous maximum is a model prediction and has not been established by DFT.

The pilot fits an intercept and slope in $h^2$ with weights $h^6$, retaining all steps. A second fit omits the 0.024 Å stencil. The shared 0.024 Å geometry is still needed by the 0.008 Å stencil. Inspect both extrapolations before accepting DFT values. The four estimates share force files, so these weights approximate the noise model. Noise propagation combines shared file weights before estimating the uncertainties. The default raw tolerance of 0.0000005 eV/Å covers six-decimal printing only. Estimate electronic noise independently.

## Commands

From the workspace root, run the analytic test with synthetic OUTCARs in a temporary directory.

```sh
python -m dft.graphene.quartic_gamma check
```

The analytic energy uses normalized relative coordinates $(x,y,z)=(u_1-u_2)/\sqrt{2}$, with $r^2=x^2+y^2$. Its quartic part per primitive cell is

$$
U_4=(A r^4+6 B r^2 z^2+C z^4)/24.
$$

The script reports the Cartesian derivatives $xxxx,xxzz,zzzz$ in this convention. Synthetic values $(2400,-260,320)$ eV/Å⁴ give $(2399.9910,-260.0357,319.9428)$ at printed precision, with harmonic and sixth-order terms also present. Without the largest step the synthetic result is (2400.2590, −259.7418, 319.3030) eV/Å⁴. These numbers only exercise the pipeline.

After all 36 static OUTCARs arrive, run

```sh
python -m dft.graphene.quartic_gamma fit --force-atol 5e-7
```

Both fits reject holdout or weighted step residuals above 1%. The raw unweighted step check also uses 1% when the error exceeds the propagated printing or force tolerance. At six-decimal precision the synthetic unweighted residuals reach 1.53% and 1.85%, while the weighted values are 0.059% and 0.123%. Small steps magnify printing errors through division by the step cubed.

Inspect training and independent prediction errors, coefficients at each step, extrapolated values and the noise ratio. The holdout tests another direction at the same amplitudes. A common force scale error or shared truncation bias can survive this test. The `prepare` action only creates a fresh directory and refuses to overwrite existing inputs.
