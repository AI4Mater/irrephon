# Reading Fu's paper and thesis

Why does a graphene supercell with six atoms need only **six harmonic and twelve cubic derivatives**? By the end of this page you should be able to explain both counts, read an entry in Table I and recognise the same derivative in the energy expansion.

Keep these references open alongside the [graphene example](#graphene-step-by-step).

* **PRB** refers to Lyuwen Fu, Mordechai Kornbluth, Zhengqian Cheng and Chris A. Marianetti, [Group theoretical approach to computing phonons and their interactions](https://doi.org/10.1103/PhysRevB.100.014303), *Physical Review B* **100**, 014303 (2019). Its supplement has its own table numbers. Supplementary Table I is a glossary. Supplementary Table II gives displacement patterns.
* **Thesis** refers to Lyuwen Fu, [Thermodynamics of Interacting Phonons](https://doi.org/10.7916/d8-wkbr-m336), Columbia University (2021). The page numbers below are the numbers printed on the thesis pages. The [coverage table](FU_COVERAGE.md) uses the same numbers.

If a *pattern*, a *partner* or an *irreducible derivative* is unfamiliar, start with the [chain](theory/0-chain.md) and the [triangle](theory/2-symmetry.md#part-i-a-triangle). You can follow the counting argument below without running Python.

## A reading plan

| Question | PRB | Thesis | What to look for |
|---|---|---|---|
| What does symmetry save? | §§I B, I D–E | §§1.2–1.4 | Distinguish independent energy derivatives from the number of calculations needed to measure them. |
| Which waves fit? | §§II A–D | §§2.1–2.4, pp. 13–20 | Use Eq. (12) to list the three wavevectors, then form the nine ordered triples. |
| Which products survive? | §§II E–G, Table I | §§2.5–2.7, pp. 20–26 | Compare the full table with the in-plane terms in Eq. (24). |
| How are the derivatives measured? | §§III B–F, Fig. 4 | §§4.2–4.7, pp. 35–55 | Follow one displacement pattern through a pair of force calculations and the extrapolation to zero step. |
| What lies between mesh points? | §II H, Figs. 2–3 | §§3.1–3.3, pp. 27–33 | Identify where a choice of real-space image first enters the calculation. |
| How do frequencies change with strain? | §IV B, Fig. 6 | §5.1, p. 56 | Check whether the independent variable is length, area or volume. |
| How do phonons carry heat? | The paper supplies the interaction tensors. | §§5.2–5.4, pp. 57–62 | Follow the linewidth through the lifetime to the thermal conductivity. |

For a worked material example, return to graphene in thesis §7.2 (p. 102). Chapter 6 describes Fu's software. The [irrephon API](api.md) uses different names.

## The central ideas in plain words

The last column uses the graphene supercell $\hat{\mathbf S}_K$ with three primitive cells, unless it names another crystal. The [step-by-step section](#graphene-step-by-step) works through it.

### Waves and symmetry

| Fu writes | In plain words | Example |
|---|---|---|
| Born–von Karman (BvK) supercell | A block of primitive cells. Every displacement pattern repeats from one block to the next. | $\hat{\mathbf S}_K$ contains three cells and six atoms. |
| Finite translation group (FTG) | The different ways to shift the crystal by whole primitive cells, when a shift by a whole supercell counts as no shift. There are as many as there are cells in the supercell. | Three shifts: $(0,0)$, $(1,0)$ and $(0,1)$. |
| Irreducible representation of the translation group | A wave with one wavevector $q$. A shift by $t$ cells keeps the shape of the wave. It only multiplies the amplitude by a phase factor with the angle $2\pi\,t\cdot q$. | The waves at $\Gamma$, $K$ and $\bar K$. |
| Identity representation of the translation group | A product of waves that does not change when the whole crystal is shifted. The energy can contain only such products. The rule is that the wavevectors add up to integers. | $K+K+K=(2,1)$, so $[K,K,K]$ is allowed. |
| Star | All wavevectors that rotations and reflections of the crystal turn into one another. | $K$ and $\bar K$ |
| Little group of $q$ | The rotations and reflections that leave the wave with its wavevector $q$, up to integers. | $D_{3h}$ at $K$ |
| Irreducible representation $\alpha$ and its row $a$ | $\alpha$ names a type of vibration pattern. A type can consist of several patterns that symmetry mixes with each other. The row $a$ says which one is meant. This manual calls the rows *partners*. | $E_{2g}$ at $\Gamma$ has two rows, one for each in-plane axis. |
| Symmetric direct product | All products of the patterns, where the order of the factors does not matter. One then looks for the combinations that symmetry leaves unchanged. | Three $E_{2g}$ factors give $x^3$, $x^2y$, $xy^2$ and $y^3$. Only $3x^2y-y^3$ is unchanged. |
| Space group irreducible derivatives | The numbers that you still have to find after symmetry has been used. Every other derivative of the same order on this mesh follows from them. | Six numbers at second order, twelve at third. |

### Measuring the derivatives

| Fu writes | In plain words | Example |
|---|---|---|
| Perturbative derivatives $PD_\eta$ | Derivatives of the energy that the electronic-structure code computes by itself, without displacing atoms by hand. The number $\eta$ is their order. | $PD_0$ is the energy alone. $PD_1$ adds the forces, which are minus the first derivatives. |
| Central finite difference (CFD) | Move the atoms forward by $\Delta$ and back by $\Delta$, and compare the results. The remaining derivatives are obtained in this way. | Cubic terms from forces need two such differences. |
| Measurement | Everything that is computed for one choice of displacement directions: all signs, all step sizes, and the extrapolation to zero step. It is not a single calculation. | Two directions and five step sizes take $4\times5=20$ force calculations. They count as one measurement. |
| Quadratic error tail | The error of a central difference grows as $\Delta^2$ while the steps are small. Plotted against $\Delta$ the results follow a parabola. Its value at $\Delta=0$ is the derivative. | The red curves in PRB Fig. 4 |
| Lone irreducible derivative (LID) | Choose the displacements so that you measure one irreducible derivative at a time, or as few as symmetry permits. Accurate, but it takes many calculations. | The points in PRB Fig. 4 |
| Bundled irreducible derivatives (BID) | Displace many patterns at once, so that one measurement contains as many irreducible derivatives as possible. Then solve linear equations to separate them. | The dashed lines in PRB Fig. 4 |
| Bundled basis | The displacement directions used for BID. The simple bundled basis (SBB) is a fixed list of cosines. The condition number optimized (CNO) basis is the best of many random choices. | PRB Eq. (46) |
| SS-BID and HS-BID | *Single supercell*: do everything in the full supercell. *Hierarchical supercells*: measure each derivative in the smallest supercell that can hold it. | NaCl with $2\times2\times2$ cells: one measurement in eight cells, or two in four cells. |
| Overbundling | A measurement can have more equations than unknowns. Use the spare ones for derivatives that would also fit in a smaller supercell. | The four-cell measurements of NaCl in PRB Appendix A |
| Chain rule matrix $\hat{\mathbf C}$ | A table of known factors. Row by row, it says how much each irreducible derivative contributes to each measured number. | [Chapter 3](theory/3-measurement.md#designs) calls it the design matrix. |
| Minimum supercell multiplicity (MSM) | The number of primitive cells in the smallest supercell that holds a given set of waves. | $[K,K,K]$ needs three cells. |

### From the mesh to other wavevectors, and strain

| Fu writes | In plain words | Example |
|---|---|---|
| Fourier interpolation | Turn the values on the mesh into springs between atoms. Then use the springs to calculate the values at any other wavevector. | The lines in PRB Fig. 3 |
| Repacking into the Wigner–Seitz cell | A supercell calculation cannot tell an atom from its periodic copies. Attach each spring to the closest copy. If several copies are equally close, divide the spring equally among them. | PRB Fig. 2 |
| Identity strain $\epsilon_A$ | Stretch the crystal by the same fraction along every axis. $\epsilon_A$ is the sum of these fractions, not one of them. | $\epsilon_A=0.01$ stretches both axes of a sheet by $0.5\%$. |

## Dictionary of symbols

**Decorations.** A hat marks a matrix, a tilde marks a set, and round brackets enclose an ordered tuple. A bar is a minus sign: $\bar q=-q$ and $\bar1=-1$. The subscript $BZ$ means "for the whole supercell or mesh", and $IBZ$ means "one representative of each symmetry class".

**Rows and columns.** Fu stacks lattice vectors in rows. In this manual the columns of $A$ are the primitive vectors. The same translation is $\mathbf t\hat{\mathbf a}$ in the paper and $AR$ here. Transpose lattice and supercell matrices when you switch.

**Energy per cell.** In the paper $V$ is the energy *per primitive cell*. In [chapter 1](theory/1-lattice-dynamics.md#energy-expansion) it is the energy of the whole periodic sample with $n$ cells, so Fu's $V$ is our $V/n$.

**Fu's own lists.** Supplementary Table I and thesis Table A.1 (p. 136) contain the same glossary. The tables below cover every entry of it and add the symbols that appear only in equations. Fu prints vectors and matrices in bold. Here the subscripts are not bold. Equation numbers without a prefix refer to PRB.

**Names in the column "Here".** `model` is an `OrderMesh`, `table` a `SymmetryCoordinates` object and `plan` the result of `design_order`. `engine` is a `SelfEnergy` object, `widths` the result of its `linewidth`, `transport` a `Transport` object and `result` the result of its `solve`. The [API overview](api.md) describes them.

### Crystal, supercell and mesh

| Fu | Meaning | Here | Where |
|---|---|---|---|
| $d$ | Number of dimensions in which the crystal repeats | 3, or 2 for a sheet | §II A |
| $\mathbf a_i$, $\hat{\mathbf a}$ | Primitive lattice vectors, and the matrix with these vectors in rows | $A^T$ | §II A |
| $\mathbf b_i$, $\hat{\mathbf b}$ | Reciprocal lattice vectors, with $\hat{\mathbf a}\hat{\mathbf b}^T=2\pi\hat{\mathbf 1}$ | $2\pi A^{-1}$ | §II A |
| $\mathbf A_i$ | Cartesian position of basis atom $i$ | $Ax_\kappa$ | §II A |
| $n_a$, $n_p$ | Atoms per primitive cell, displacement directions per atom | $n_a$, 3 | §II A |
| $\hat{\mathbf S}$, $\hat{\mathbf S}_{BZ}$ | Any supercell matrix, and the one that defines the mesh | $S^T$ | (5), (6) |
| $\hat{\mathbf a}_{BZ}$, $\hat{\mathbf b}_{BZ}$ | Lattice vectors of the supercell, and the spacing of the mesh in reciprocal space | $(AS)^T$, $2\pi(AS)^{-1}$ | (5) |
| $n_q$ | Number of cells in the supercell, equal to the number of wavevectors in the mesh | $n$ | §II B |
| $\mathbf t$, $\tilde t_{BZ}$ | A lattice translation, and the set of cells in the supercell | $R$, `cells_in_supercell(S)` | (7) |
| $\mathbf q$, $\tilde q_{BZ}$ | A wavevector in reduced coordinates, $0\le q_i<1$, and the mesh. The Cartesian wavevector is $\mathbf q\hat{\mathbf b}$. | $q$, `model.points` | (8) |
| $L_m$ | Least common denominator of all wavevector components on the mesh | $m$ for an $m\times m\times m$ mesh | §II B |

### Symmetry

| Fu | Meaning | Here | Where |
|---|---|---|---|
| $\hat{\mathbf R}$, $\tilde G$, $h$ | A point operation, the point group, and the number of its operations | $W$, and the set of all $W$ | §II C |
| $\tilde G_q$ | Little group of $q$ | $G_q$ | §II C |
| $\tilde s_q$, $\tilde s_{BZ}$ | Star of $q$, and the set of all stars | star | §II C |
| $\tilde q_{IBZ}$ | One wavevector from each star | representatives of the mesh | §II C |
| $\alpha$, $a$ | Name of an irrep, and one of its rows | irrep, partner | §II E |
| $\mathcal U_q$ | List of the irreps of the displacements at $q$. Repeated irreps are listed repeatedly. | `symmetry_report(crystal, q)["irreps"]` | (19) |
| $a_q^\alpha$ | How often irrep $\alpha$ occurs at $q$ | multiplicity in the same output | (44) |

### Products of waves

| Fu | Meaning | Here | Where |
|---|---|---|---|
| $\mathcal N$ | Order of the derivative, that is, the number of factors | $N$ | §II A |
| $\mathcal Q$ | *Ordered* tuple $(q_1,\ldots,q_{\mathcal N})$ whose sum is a vector of integers | tuple | §II D |
| $Q$ | The same wavevectors *without* order, $[q_1,\ldots,q_{\mathcal N}]$. Repetitions are kept. | sorted tuple | §II D |
| $\mathbb S(Q)$ | Sorts $Q$ into an ordered tuple by a fixed rule | sorting | §II D |
| $\tilde{\mathcal Q}_{BZ}$, $\tilde Q_{BZ}$ | All ordered tuples on the mesh, and all unordered ones. For another supercell the subscript is $\hat{\mathbf S}$, as in $\tilde Q_{\hat{\mathbf S}}$. There are $n_q^{\mathcal N-1}$ ordered tuples. | the keys of `model.tensors(x)` for the ordered ones | (13), (16) |
| $\tilde{\mathcal S}_Q$, $\tilde{\mathcal S}_{BZ}$ | Star of $Q$: all $Q$ related by point operations. The second symbol is the set of all these stars. | orbit | (18) |
| $\tilde Q_{IBZ}$ | One $Q$ from each star | `model.orbits` | (17) |
| $\mathcal T$, $\tilde{\mathcal T}_{BZ}$ | Tuple of cells $(0,t_1,\ldots,t_{\mathcal N-1})$, and the set of all of them. In supercell $\hat{\mathbf S}$ the set is $\tilde{\mathcal T}_{\hat{\mathbf S}}$. | $(0,R_2,\ldots,R_N)$ | (15) |
| $\tilde A_Q$ | The combinations of irreps, one for each $q_i$, whose product symmetry allows | irreps in `table.derivatives` | (20) |

### Displacements, derivatives and energy

| Fu | Meaning | Here | Where |
|---|---|---|---|
| $u_t^{(b,\beta)}$ | Displacement of atom $b$ in cell $t$ along $\beta$ | $u_{R\kappa\alpha}$ | (10) |
| $u_q^{(b,\beta)}$ | Amplitude of the wave $q$ on atom $b$ along $\beta$, averaged over the cells | $u_{q\kappa\alpha}$ | (9) |
| $u_q^{(\alpha,a)}$ | Amplitude of row $a$ of irrep $\alpha$ at $q$ | symmetry-adapted amplitude | §II E |
| $V$, $V^{(\mathcal N)}$ | Born–Oppenheimer energy per primitive cell, and its part of order $\mathcal N$ | $V/n$ | (23) |
| $\Phi_{\mathcal T}$ | Force tensor: derivatives with respect to displacements of single atoms | $\Phi$, force constants | (3) |
| $D_{\mathcal Q}$ | Dynamical tensor: derivatives with respect to wave amplitudes. At second order it does *not* contain the masses. | $D_{q_1\cdots q_N}$, and $\Phi(q)$ at second order | (4), (22) |
| ${}^jd_Q^{\alpha_1\cdots\alpha_{\mathcal N}}$ | Irreducible derivative for given wavevectors and irreps. It does not depend on the rows. | $d_i$, up to the choice of basis | (22) |
| ${}^j\theta^{\alpha_1\cdots\alpha_{\mathcal N}}_{a_1\cdots a_{\mathcal N}}$ | Clebsch–Gordan coefficient: the known factor of ${}^jd$ in the derivative for the rows $a_1,\ldots,a_{\mathcal N}$ | `table.couplings` | (22) |
| $j$ | Counts the independent derivatives when the same irreps allow more than one | index of $d_i$ | (22) |
| $P_Q^\alpha$ | Number of distinct orderings of the factors in a product | number of permutations | (23) |
| $n_{ir}^Q$, $n_{ir}^{\tilde{\mathcal S}}$, $n_{ir}^{\hat{\mathbf S}}$ | Number of irreducible derivatives for one $Q$, for its star (the same number), and for the whole supercell | `orbit.count`, `model.count` | (21) |

### Finite differences and supercell designs

| Fu | Meaning | Here | Where |
|---|---|---|---|
| $\eta$, $PD_\eta$ | Order of the derivatives that the code supplies | `derivative` | §III A |
| $\mathcal N'=\mathcal N-\eta$ | Number of differentiations left for finite differences | $r=N-\eta$ | (40) |
| $\Delta$ | Displacement amplitude | $h$, `steps` | (40) |
| $V^{u'_1\cdots u'_\eta}_{u_1\cdots u_{\mathcal N'}}(\Delta)$ | Central difference. The code differentiates with respect to the *upper* variables, finite displacements with respect to the lower ones. | response | (40) |
| $\hat{\boldsymbol{\mathcal Q}}$, $\hat{\boldsymbol{\mathcal T}}$ | Matrices with the wavevectors or the cells of a tuple in rows | array of shape `(N, 3)` | (26) |
| $\hat{\boldsymbol{\mathcal Q}}'$ | The integer matrix made from $\hat{\boldsymbol{\mathcal Q}}$ by dropping one row and multiplying by $L$ | | (31) |
| $L$ | Least common denominator of the components of one $Q$ | | §III B |
| $\hat{\mathbf N}$ | Smith normal form of $\hat{\boldsymbol{\mathcal Q}}'$. Its diagonal gives the size of the smallest supercell. | | (32) |
| $\hat{\mathbf S}_Q$ | Smallest supercell that holds all wavevectors of $Q$ | $S^T$ from `minimum_supercell_waves` in `irrephon.symmetry.supercell` | (35), (36) |
| $q^c$, $q^s$ | Cosine and sine wave made from $q$ and $-q$ | real standing waves | (41) |
| $n_m^{\hat{\mathbf S}}$ | Number of measurements needed in supercell $\hat{\mathbf S}$ | number of patterns | (44), (45) |
| $n_F^{\hat{\mathbf S}}$ | Number of independent force equations per measurement, $n_qn_an_p-d$ in the full supercell | $3n\,n_a-3$ for a crystal | (45) |
| $\mathbf b_1^i,\ldots$ | Displacement vectors of measurement $i$ in the bundled basis | patterns | §III E |
| $V_b^{\hat{\mathbf S}}$, $d_{ir}^{\hat{\mathbf S}}$ | Column of all measured derivatives, and column of all irreducible derivatives | $y$, $d$ | §III E |
| $\hat{\mathbf C}_{\hat{\mathbf S}}$ | Chain rule matrix in $V_b=\hat{\mathbf C}\,d_{ir}$ | $C$, `plan.matrix` | §III E |
| $j_n$ | Sequence $0,\frac12,\frac13,\frac23,\ldots$ in the simple bundled basis | `basis="SBB"` | (46) |
| $\tilde{\mathrm S}_{BZ}$ | List of the smallest supercells that together hold every star of $Q$ | supercells of an HS-BID plan | (48) |
| $\tilde{\mathcal S}_{\hat{\mathbf S}}$ | The stars of $Q$ that fit in supercell $\hat{\mathbf S}$. One member of the star has to fit. | | §III F |
| $\tilde{\mathcal S}^\vee_{\hat{\mathbf S}}$, $\tilde{\mathcal S}^\wedge_{\hat{\mathbf S}}$ | Of these, the stars that fit in *no* smaller supercell, and the others. The marks $\vee$ and $\wedge$ mean the same on $n_{ir}$, $d_{ir}$ and $\hat{\mathbf C}$. | | (49) |

### Interpolation and strain

| Fu | Meaning | Here | Where |
|---|---|---|---|
| $\hat{\mathbf U}_q$ | Matrix that takes the symmetrized displacements to atoms and Cartesian axes | built from the partner patterns `partners[q]` | (25) |
| $D'_{\mathcal Q}$ | Dynamical tensor in the basis of atoms and Cartesian axes | $D_{q_1\cdots q_N}$ | (25) |
| $w_t^{i,j}$ | Closest copies of atom $j$ in cell $t$, seen from atom $i$ | shortest images | (27) |
| $W_{\mathcal T}^{a_1\cdots a_{\mathcal N}}$ | The same for a whole cluster of atoms. The number of its elements is the number of ways to choose the copies. | products of shortest images | (28) |
| $\Phi^{WS}$ | Force tensor after repacking, divided equally among the tied copies | weighted force constants | (29) |
| $\epsilon_A$ | Identity strain, the sum of the stretches along all axes | $t$ in `variable="trace"` | (50) |
| $\psi_\Gamma^\alpha$ | Uniform translation along axis $\alpha$ | rigid shift | (50) |
| $\hat{\mathbf M}$ | Diagonal matrix of the atomic masses | masses in `crystal.masses` | (51) |
| $\gamma_q^i$ | Grüneisen parameter of mode $i$ | $\gamma$, `modes.gamma` | (51) |

### Linewidths and transport, thesis chapter 5

The paper stops before this point. These symbols occur only in the thesis.

| Fu | Meaning | Here | Where |
|---|---|---|---|
| $\omega_{q,j}$, $W_{q,j}$ | *Angular* frequency and eigenvector of branch $j$ | $2\pi f$, eigenvector | (5.1), (5.3) |
| $\Psi$ | Interaction strength of $\mathcal N$ phonons, an energy | $\Psi$ | (5.3) |
| $N$ | Number of wavevectors in the integration mesh | $N_q$ | (5.3) |
| $n_{q,j}$, $\bar n$ | Average number of phonons in a mode (Bose–Einstein) | $n$ | (5.4), (5.5) |
| $\Gamma_{q,j}$ | Half width at half maximum. The drawn bands have the full width $2\Gamma$. | $\Gamma$ in cyclic $\mathrm{THz}$, `widths.hwhm` | (5.4) |
| $\kappa=(q,j)$ | One label for wavevector and branch together | mode label | (5.5) |
| $\Delta_\kappa$ | Shift of the frequency of mode $\kappa$ | `engine.shifts(q, T, epsilon=...)` | (5.5) |
| $C_{q,j}$, $\mathbf v_{q,j}$ | Heat capacity and group velocity of a mode | `result.capacities`, `transport.velocities` | (5.6) |
| $\tau_{q,j}$ | Lifetime | $1/(4\pi\Gamma)$, `widths.lifetime_ps` | (5.7) |
| $\kappa_{RTA}$, $\Omega$ | Thermal conductivity, and volume of the primitive cell | `result.rta`, `transport.volume` | (5.6) |

### Symbols that are easy to confuse

| Symbol | Meanings |
|---|---|
| $N$, $\mathcal N$, $\hat{\mathbf N}$ | Mesh size in the thesis, order of the derivative, and Smith normal form. This manual uses $N$ for the order. |
| $h$ | Number of point operations in the paper. In this manual $h$ is the displacement step. In formulas with frequencies it is Planck's constant. |
| $d$ | Dimension without decorations, irreducible derivative with labels |
| $V$ | Energy in the paper, and volume in thesis Eq. (5.1) |
| $\Delta$ | Displacement step, frequency shift in thesis Eq. (5.5), and a line in the Brillouin zone |
| $\Gamma$ | Zone centre, and linewidth |
| $\kappa$ | Mode label in thesis Eq. (5.5), conductivity in Eq. (5.6). In this manual a subscript $\kappa$ is an atom. |
| $W$ | Map to the closest copies in Eq. (28), and eigenvector in the thesis. In this manual $W$ is a rotation. |
| $\hat{\boldsymbol{\mathcal U}}_q$, $\hat{\mathbf U}_q$ | In script, the representation matrices of §II E. In plain type, the change of basis in Eq. (25) and the phonon eigenvectors in Eq. (51). |
| $\hat{\mathbf R}$, $\hat{\mathbf C}$ | Point operation and chain rule matrix. In Eq. (32) they are the row and column transformations of the Smith normal form. |
| $\hat{\mathbf S}$, $\tilde{\mathcal S}$, $\tilde{\mathrm S}$, $\mathbb S$, $\tilde s$ | A supercell, a star of $Q$, a list of supercells, the sorting rule, and a star of $q$. Only the typeface and the accent differ. |
| $a$ | Row of an irrep. With an index, $\mathbf a_i$, it is a lattice vector, and $a_i$ in Eq. (28) is an atom. |

### Reading a decorated symbol

PRB Appendix A lists this derivative of rocksalt:

$$
{}^{1}d\,{}^{T_{1u}}_{\Gamma}\,{}^{E_g}_{L_a}\,{}^{E_u}_{L_a}
$$

Each column is one factor: a $T_{1u}$ pattern at $\Gamma$, an $E_g$ pattern at $L_a$ and an $E_u$ pattern at $L_a$. These three irreps allow two independent derivatives. The superscript on the *left* of $d$ says which of them is meant, here the second, because the appendix counts from zero.

A superscript on the left of an *irrep* means something else. In ${}^{1}A_{2u}$ it says that $A_{2u}$ occurs more than once at this wavevector, and that the second copy is meant. No row appears anywhere, because $d$ does not depend on the rows.

Two more pairs are easily confused.

* **$D$ and $d$.** $D$ has a value for every choice of rows. All these values follow from a few numbers $d$ through $D=\sum_j\theta_jd_j$, Eq. (22). In the triangle of [chapter 2](theory/2-symmetry.md#cubic-terms) one number $d_3$ gives $\partial_x^2\partial_yV=d_3$ and $\partial_y^3V=-d_3$.
* **$\mathcal Q$ and $Q$.** Round brackets keep the order, square brackets do not.

## Graphene step by step

### From the cell to the wavevectors

PRB Eqs. (1)–(2) give the lattice and the two carbon positions. In fractional coordinates the in-plane positions are $(1/3,1/3)$ and $(2/3,2/3)$. The code below adds a perpendicular lattice vector so that it can use a three-dimensional crystal object. Both atoms lie in the same plane.

The in-plane supercell matrix in Eqs. (5)–(12) is symmetric, so transposing it leaves it unchanged.

$$
S_K=\begin{pmatrix}2&-1\\-1&2\end{pmatrix}.
$$

Its determinant is $2\cdot2-1=3$. Hence there are three primitive cells, six atoms and three distinct wavevectors. To check the last claim, multiply each candidate by $S_K^T$.

| Point | Reduced coordinates | $S_K^T q$ |
|---|---|---|
| $\Gamma$ | $(0,0)$ | $(0,0)$ |
| $K$ | $(2/3,1/3)$ | $(1,0)$ |
| $\bar K$ | $(1/3,2/3)$ | $(0,1)$ |

All three products have integer components, so every wave repeats across the supercell boundary. The two corners satisfy $K+\bar K=(1,1)$. This is why $\bar K$ represents $-K$ even though the table uses positive coordinates. Graphene's point group $D_{6h}$ exchanges the two corners, so they form one **star**. The zone centre forms a star by itself.

### Why six harmonic derivatives?

A harmonic term pairs a wave with its opposite. At $\Gamma$ the six displacement components split into three rigid translations, the in-plane optical pair $E_{2g}$ and the out-of-plane optical singlet $B_{2g}$. Rigid translations cost no energy. Symmetry gives the two partners of $E_{2g}$ the same stiffness, leaving **two** optical stiffnesses.

At $K$ there are two singlets, $A_1'$ and $A_2'$, and two doublets, $E'$ and $E''$. Each irrep occurs once, giving **four** more stiffnesses. The opposite corner supplies the conjugate amplitudes. These are the six harmonic entries at the top of PRB Table I.

### Why twelve cubic derivatives?

Choose the first two wavevectors freely. Momentum conservation fixes the third up to a reciprocal lattice vector. This gives nine ordered triples. Ignoring permutations leaves four multisets, meaning that we retain repetitions but ignore order. The all-$K$ and all-$\bar K$ multisets are related by symmetry. That leaves three classes (PRB Eqs. (13)–(18)).

| Representative | Ordered triples | In-plane derivatives | Derivatives with two out-of-plane factors | Total |
|---|---:|---:|---:|---:|
| $[\Gamma,\Gamma,\Gamma]$ | 1 | 1 | 0 | 1 |
| $[\Gamma,\bar K,K]$ | 6 | 3 | 2 | 5 |
| $[K,K,K]$ and its conjugate | 2 | 4 | 2 | 6 |
| **Total** | **9** | **8** | **4** | **12** |

The **second column counts arrangements of wavevectors**. The **last column counts independent energy coefficients**. They answer different questions. For example, three distinct wavevectors have six orderings, but permutation symmetry relates their tensors. The five independent coefficients come from the allowed products of displacement patterns.

You can reconstruct the two middle columns from Table I. Reflection in the graphene plane reverses the out-of-plane patterns $B_{2g}$ and $E''$. An invariant product contains an even number of these factors. For the mixed triple, one term pairs $B_{2g}$ with $E'$ and $E''$, and another pairs $E_{2g}$ with two $E''$ factors. The other three terms are entirely in plane. The same test on the three-corner terms gives four in-plane and two mixed terms. Equation (24) keeps only the eight in-plane derivatives.

### Check the counts with irrephon

Run this example after [installing the package](../README.md#installation). It needs the structure and symmetry alone. No force data enter the count.

```python
import numpy as np
from irrephon import Crystal, OrderMesh

x, y = 2.44994 * np.sqrt(3) / 2, 2.44994 / 2
graphene = Crystal(
    lattice=np.array([[x, x, 0], [y, -y, 0], [0, 0, 15]]),
    species=["C", "C"],
    frac=[[1 / 3, 1 / 3, 0.5], [2 / 3, 2 / 3, 0.5]],
    masses=[12.011, 12.011],
)
S_K = np.array([[2, -1, 0], [-1, 2, 0], [0, 0, 1]])
print("harmonic:", OrderMesh(graphene, S_K, 2).count)

names = {(0, 0): "Γ", (2, 1): "K", (1, 2): "K̄"}
cubic = OrderMesh(graphene, S_K, 3)
for orbit in cubic.orbits:
    thirds = (3 * cubic.points[list(orbit.indices)]).round().astype(int)
    label = [names[a, b] for a, b, _ in thirds]
    noun = "triple" if orbit.multiplicity == 1 else "triples"
    print(label, orbit.count, "from", orbit.multiplicity, "ordered", noun)
print("cubic:", cubic.count)
```

```text
harmonic: 6
['Γ', 'Γ', 'Γ'] 1 from 1 ordered triple
['Γ', 'K̄', 'K'] 5 from 6 ordered triples
['K̄', 'K̄', 'K̄'] 6 from 2 ordered triples
cubic: 12
```

The code chooses $\bar K$ as the representative of the last orbit. Exchanging $K$ and $\bar K$ leaves the count unchanged. The all-$K$ term is allowed because $3K=(2,1)$, a reciprocal lattice vector.

### Read one term of Eq. (24)

Call the amplitudes of the two $E_{2g}$ partners at $\Gamma$ $x$ and $y$. Write $d$ for the corresponding cubic derivative in Table I. The first term of Eq. (24) becomes

$$
V_3(x,y)=\frac{d}{6}(3x^2y-y^3).
$$

Why does one coefficient multiply two monomials? The three orderings of $x,x,y$ give the same derivative, whereas $y,y,y$ has only one ordering. The Taylor factor is $1/3!$. Symmetry fixes the relative minus sign in this partner basis, just as in the [triangle](theory/2-symmetry.md#cubic-terms).

What would a force calculation measure? Take the negative derivative with respect to $y$ and set $y=0$. The cubic term gives a **mode force per cell**,

$$
F_y^{(3)}(x,0)=-\left.\frac{\partial V_3}{\partial y}\right|_{y=0}=-\frac{d}{2}x^2.
$$

Reversing $x$ leaves this force unchanged. The harmonic force is linear in the displacement and changes sign. If $F_y$ includes all orders and $h$ is a step in the **mode amplitude** $x$, then

$$
F_y(h,0)+F_y(-h,0)-2F_y(0,0)=-d h^2+O(h^4).
$$

Thus the negative of the left side divided by $h^2$ approaches the Table I derivative. For example, the printed $d=425.751\ \mathrm{eV}/\mathrm{Å}^3$ gives a cubic contribution of $-0.0213\ \mathrm{eV}/\mathrm{Å}$ to the mode force at $h=0.010\ \mathrm{Å}$.

To use Cartesian forces, project them onto the normalized partner vector for $y$ in Supplementary Table II. For a partner with opposite components $\pm1/\sqrt 2$ on the two atoms, the projection is the corresponding force difference divided by $\sqrt 2$. Likewise, displacing just one atom by $h$ along the first partner's axis gives a mode amplitude of magnitude $h/\sqrt 2$. This factor enters **twice** in the squared amplitude.

In the remaining terms, “c.c.” adds the complex conjugate. For a real displacement field this exchanges the two corners and makes the energy real.

## Places where readers get stuck

**Symmetric direct products of stars (Sec. II E).** Some operations exchange $K$ and $\bar K$. To represent all those operations, include both sets of patterns and count invariant products in the combined space. An individual product can contain $K$ three times. The corresponding $\bar K$ product then enters the real energy as its complex conjugate. An equivalent calculation starts with one unordered triple. Average over operations that preserve it, including the permutations they induce on the three factors. Then impose the reality condition. This is the approach in [chapter 2](theory/2-symmetry.md#any-order) and in irrephon.

**The Smith normal form (Sec. III B).** Eqs. (31)–(36) solve a simple problem: find the smallest cell in which all given waves repeat. For one wave the multiplicity is the least common denominator of its reduced components. The matrices are needed for several waves. Appendix C of the paper works out an example.

**Avoiding the full supercell (Eq. 37).** For a uniform three-dimensional mesh with $m$ divisions per axis, one harmonic pair needs at most $m$ primitive cells. One cubic triple needs at most $m^2$. The full mesh contains $m^3$ cells. Hierarchical supercell bundled irreducible derivatives (HS-BID) exploit this saving across many measurements.

**Real and complex amplitudes (Eq. 41).** Atoms move by real amounts, while $u_q$ is complex. The cosine and sine combinations $u_{q^c}$ and $u_{q^s}$ are real waves that can be frozen into a supercell. For distinct $q$ and $-q$, each real standing wave combines both. Even a lone irreducible derivative (LID) measurement can therefore probe more than one coefficient.

**One measurement for 33 derivatives.** For rocksalt with $\hat{\mathbf S}_{BZ}=2\hat{\mathbf 1}$ the paper states that a single measurement determines all 33 cubic derivatives. Sixteen atoms give 48 force components. Zero net force removes three, leaving at most 45 independent equations. That upper bound makes one measurement plausible. Appendix A confirms that one pattern suffices in the full eight-cell supercell (SS-BID). It also shows that two measurements suffice in a four-cell supercell if the $[\Gamma,L,L]$ and $[L_a,L_b,X_z]$ derivatives are fitted together. [Chapter 3](theory/3-measurement.md#designs) shows a third choice, a hierarchical design with three patterns split between two cell sizes.

**Where the acoustic sum rule enters (Sec. II F).** The uniform translations at $\Gamma$ are left out of the list of patterns. No derivative with respect to them ever appears.

**Data points and lines (Fig. 3).** The dots are frequencies computed on the mesh. The curves interpolate between them. Agreement at the dots tests the transform but cannot establish accuracy between them. The label $12\hat{\mathbf 1}$ means 12 divisions along each in-plane direction, giving 144 wavevectors. Compare the [figure in chapter 4](theory/4-interpolation-strain.md#from-the-mesh-to-real-space).

## Conventions and known differences

* **Transposed matrices.** Transpose a nonsymmetric $\hat{\mathbf S}$ from the paper before you use it in the package.
* **Fourier phases.** PRB Eq. (10) reconstructs a displacement with a positive phase. Differentiating with respect to its wave amplitude gives the same positive phase in the transform from real-space force constants to the dynamical tensor. The package uses that sign and a negative sign for the inverse. As printed, Eq. (26) uses a positive sign for the inverse and Eq. (30) a negative sign for the forward transform. Reversing every wavevector relates the two conventions. For real Cartesian force constants this conjugates the Fourier tensor and leaves the harmonic frequencies unchanged.
* **Partner conventions.** Changing a partner's sign changes any derivative in which that partner occurs an odd number of times. A rotation among degenerate partners can mix components. Align the basis and the coupling coefficients before comparing signed entries. The [named derivatives guide](IRREDUCIBLE.md) documents two sign rules inferred from the graphene comparison.
* **Interaction energies.** For $N_q$ integration points, the cubic prefactor in thesis Eq. (5.3) is $1/\sqrt{N_q}$. At quartic order the package uses $1/N_q$. The [derivation](theory/5-interactions-transport.md#phonon-operators) counts one factor from the cell sum and one inverse square root per phonon.
* **Frequency shifts.** The loop in thesis Eq. (5.5) prints $2\bar n-1$. The package uses $2\bar n+1$, which includes zero-point motion. The [self-energy guide](SELF_ENERGY.md#real-part-and-differences-from-printed-eq-55) gives the bubble denominators and signs used in the code and the single-oscillator check.
* **Lifetimes.** Thesis Eq. (5.7) writes $\tau=1/\Gamma$. In irrephon, $\Gamma$ is the half width in cyclic $\mathrm{THz}$. Convert to angular frequency and double the amplitude decay rate to obtain the [population lifetime](theory/5-interactions-transport.md#factors-of-two) in picoseconds, $\tau=1/(4\pi\Gamma)$.
* **Symmorphic groups.** Graphene, rocksalt and cubic $\mathrm{ZrO_2}$, the three materials of the paper, have symmorphic groups. The package also handles [nonsymmorphic ones](theory/2-symmetry.md#part-iv-nonsymmorphic-groups).

The [coverage table](FU_COVERAGE.md) lists every figure and table of both works and how far the package reproduces it.
