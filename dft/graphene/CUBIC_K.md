# Graphene cubic derivatives on the Γ/K mesh

## Results

All 13 six-atom VASP calculations reached EDIFF. Equilibrium TOTEN was −60.55807069 eV and the printed forces were zero. The table gives the equal-weight zero-amplitude estimates in eV/Å³. The last digits show numerical comparisons, not experimental precision.

| Triplet | Modes | HS-BID | Fu Table I |
|---|---|---:|---:|
| ΓΓΓ | E₂g³ | 382.059 | 425.751 |
| KKK | A₁′³ | 386.712 | 440.064 |
| KKK | A₁′ A₂′² | 13.778 | 11.138 |
| KKK | A₁′ E′² | 267.282 | 289.379 |
| KKK | A₁′ E″² | −49.856 | −53.543 |
| KKK | E′³ | −225.432 | −239.640 |
| KKK | E″² E′ | 24.060 | 24.732 |
| Γ K̄ K | B₂g E′ E″ | −39.385 | −41.699 |
| Γ K̄ K | E₂g A₁′ E′ | −418.232 | −455.829 |
| Γ K̄ K | E₂g A₂′ E′ | **+45.497** | **−50.356** |
| Γ K̄ K | E₂g E′² | 189.428 | 204.211 |
| Γ K̄ K | E₂g E″² | −29.952 | −32.416 |

The K step residual was 0.242%. The relative force-response errors were 0.292% on p000 and 0.972% on p001. The earlier 0.01 Å single-carbon x and z measurements gave 0.525% and 0.749%. In a separate total-energy check the extrapolated cubic contractions were −48.293 and 463.053 eV/Å³, compared with −49.786 and 461.418 from the fitted tensor. The smaller contraction differs by 3.1%. This check is sensitive to subtracting two large energies and dividing by the cube of a small displacement.

The [weighted fit](k_cubic/weighted.txt) gives 0.694% held-out error and changes individual coefficients by up to 1.05 eV/Å³. The archived z error rises to 1.089%. We retained equal weights as in the Γ pilot. See the [full diagnostic output](k_cubic/check.txt).

## Sign check for the mixed A₂′ coupling

The [full 3×3 comparison](../../docs/IRREDUCIBLE.md) points to the sign of the coupling coefficient. Couplings that are antisymmetric under exchange of two legs from one star come out reversed, including entries without A₂′, and this one has the same antisymmetric form in E₂g and E′. An opposite phase of the A₂′ row would also reverse four Δ₅Δ₀K entries that already agree. With the opposite coupling sign Fu’s −50.356 becomes +50.356 eV/Å³ in our convention. Our +45.497 eV/Å³ is 9.65% smaller in magnitude.

The coefficient here multiplies $2\operatorname{Re}[c(x\bar q-y\bar p)]$ from PRB Eq. (24), with the mode definitions below. Each pattern independently determines its sign. To isolate this coefficient, project its force column orthogonally to the span of the other eleven columns, then normalize to give unit response to the original column. The [check script](check_cubic_k.py) builds those columns directly by evaluating the energy polynomial, independently of the package's symmetry-adapted tensor basis.

| Pattern | 0.02 Å | 0.04 Å | 0.06 Å | Extrapolated |
|---|---:|---:|---:|---:|
| p000 | +45.446 | +46.620 | +47.816 | +45.272 |
| p001 | +44.979 | +46.121 | +47.276 | +44.812 |

These diagnostic fits let Γ vary, while the primary HS-BID fit uses the primitive Γ result. They do not feed back into the primary estimate. Replacing +45.497 by −45.497 with the other coefficients fixed raises the p001 error from 0.972% to 12.201% and the archived x error from 0.525% to 11.897%. Even refitting all other coefficients separately on p001 gives 4.409% error for the negative sign versus 0.152% for the positive sign.

Multiplying the A₂′ basis vectors at K and K̄ by −1 reverses only this coefficient among the twelve. The other A₂′ term contains it twice. Rephasing the basis and coefficient together preserves the Cartesian forces. The sign tests above deliberately keep the basis fixed.

## Measurement

The primitive [Γ series](CUBIC.md) supplies one derivative. The six-atom K cell has lattice columns given by the primitive lattice times the matrix

$$
S=\begin{pmatrix}2&-1&0\\1&1&0\\0&0&1\end{pmatrix}.
$$

The two remaining triplet classes have five and six derivatives. The training design selects one full-rank real displacement (p000) by conditioning over 256 candidates. Its 18 by 11 matrix has condition number 4.42. The independent pattern p001 uses seed 8482. The common equilibrium and the two patterns at both signs of 0.02, 0.04 and 0.06 Å require 13 K-cell calculations. Each amplitude is the maximum atomic displacement.

The runs use the K-cell harmonic settings, including the Γ-centered 58×58×1 electronic mesh, and the carbon PAW dataset from the primitive cubic pilot. Jobs 767720–767732 correspond to equilibrium, then increasing amplitude, pattern and sign (minus first).

For a normalized pattern $u$ and step $h$, the measured response is

$$
R(h)=\frac{F(hu)+F(-hu)-2F(0)}{h^2}.
$$

Each force component is extrapolated linearly in $h^2$. The HS-BID fit subtracts the primitive Γ contribution from p000 before solving for the eleven remaining coefficients. Neither p001 nor the archived 0.01 Å single-carbon displacements contribute to the fit. The energy check compares $-u\cdot R(0)$ with the intercept of $3[E(hu)-E(-hu)+2hF(0)\cdot u]/h^3$ using total supercell energies.

## Mode and sign conventions

Fu's axes are the archived Cartesian axes $(+y,-x,+z)$. His primitive translations in the local basis are $(b,a+b)$, so Eq. (12)'s K maps to $(2/3,2/3,0)$. The shift from the center of the hexagon to C1 is common to both atoms. Supplementary Table II gives the unitary transformation from Cartesian amplitudes to modes. The tensor projection uses its inverse on each index.

The eight in-plane terms follow PRB Eq. (24) and thesis Eq. (7.4). Those equations omit the four out-of-plane invariants. To specify their convention explicitly, write $B,x,y$ for the Γ modes B₂g and the two E₂g partners. Write $a,c,p,q,r,s$ for K modes A₁′, A₂′, E′ and E″ in partner order. With a bar denoting complex conjugation, the four polynomials multiplying the reported derivatives in the energy per primitive cell are

| Coupling | Polynomial |
|---|---|
| KKK A₁′ E″ E″ | $\operatorname{Re}[a(r^2+s^2)]$ |
| KKK E″ E″ E′ | $\operatorname{Re}[2prs+q(r^2-s^2)]$ |
| Γ K̄ K B₂g E′ E″ | $2B\operatorname{Re}[\bar p r+\bar q s]$ |
| Γ K̄ K E₂g E″ E″ | $2x\operatorname{Re}[\bar r s]+y(|r|^2-|s|^2)$ |

These choices fix the first nonzero partner component to +1. The printed in-plane equation alone cannot establish the overall sign of these four terms. No sign or scale was chosen by fitting to the values in Table I.

## Reproduction

Run from the project root.

```sh
python -m dft.graphene.check_cubic_k
python -m dft.graphene.cubic_k
python -m dft.graphene.cubic_k --weight-h4
```

The synthetic check evaluates a separate cubic energy polynomial on Cartesian displacements, extracts forces by polarization, and checks recovery after rounding artificial OUTCARs. The real-force fit reads both the primitive and six-atom OUTCARs. Use `--prepare` only to generate a fresh K directory in a workspace where it does not already exist.
