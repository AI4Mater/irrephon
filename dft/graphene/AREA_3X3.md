# Graphene area response

The 18-atom cell uses a Γ-centered 33×33×1 grid (99×99×1 in the primitive basis). The six-atom K cells use 58×58×1 at both strains. The primitive reference has in-plane lattice constant 2.44994 Å and vacuum height 20 Å. All runs use the archived carbon PAW dataset and electronic settings. The 36 generic displacements use KPAR=4, with KPAR=16 retained for equilibrium and direct strain.

Run from the workspace root. The `prepare` action creates a new `area_3x3` directory and refuses to overwrite it. The remaining actions read local OUTCARs.

```sh
python -m dft.graphene.check_benchmark_3x3
python -m dft.graphene.benchmark_3x3 equilibrium
python -m dft.graphene.benchmark_3x3 direct
python -m dft.graphene.benchmark_3x3 compare
```

The first command is a synthetic radial-potential test using the saved geometries and temporary force files. It checks both the infinitesimal response and the finite-strain secant against analytic Hessians.

For each of six patterns and three maximum atom displacements (0.02, 0.04, 0.06 Å), the measured odd and even responses are

$$
y_2(h)=\frac{F(hu)-F(-hu)}{2h},\qquad
y_3(h)=\frac{F(hu)+F(-hu)-2F(0)}{h^2}.
$$

An unweighted linear regression in $h^2$ gives each zero-step intercept. Only p000 through p004 enter the two least-squares fits. The 270 training rows give rank 15 for the harmonic fit and 121 for the cubic fit, with condition numbers 7.19 and 14.44. Pattern p005 is independent and reserved for prediction in both fits. The analytic strain contraction averages the two phonon anchors, with acoustic repair disabled.

For the direct reference the first carbon moves by ±0.01 Å along x and z separately. Each strained K cell supplies six independent harmonic coefficients at Γ and K combined. The area slope uses

$$
\gamma=-\frac{\ln(\omega_+/\omega_-)}{2\ln(1.005/0.995)}.
$$

The Γ array starts with the out-of-plane optical singlet followed by the in-plane doublet. The K array follows the archived ascending branch order E″, A₂′, E′, A₁′, retaining both members of each doublet. Inspect the printed frequencies for crossings before assigning labels. This is a single strain interval and displacement size. Neither the finite-strain reference nor the 3×3 moment establishes mesh convergence.

