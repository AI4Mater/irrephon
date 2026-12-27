# 1. Lattice dynamics

**How can we predict the vibrations of a crystal from its energy as a function of atomic positions?**

As in the [chain](0-chain.md), we expand the energy, describe displacements as waves and diagonalize a small matrix for each wavevector. In three dimensions we must also specify the lattice basis, the order of the atomic coordinates and the phase of each wave. Check these conventions before comparing formulas from different sources.

## Crystal, supercell and wavevector

### The crystal

A crystal repeats a **primitive cell**. The matrix $A$ holds the three primitive vectors in its *columns*, in $\mathrm{Å}$. Atom $\kappa$ has the fractional position $x_\kappa$. Its copy in the cell $R$, a triple of integers, sits at

$$
r_{R\kappa}=A\,(R+x_\kappa).
$$

When the crystal vibrates, the atom is displaced from this site by $u_{R\kappa}(t)$:

![Primitive cell origin AR, basis vector Ax_kappa, equilibrium site and atomic displacement u](../_static/position_vectors.svg)

*Two steps lead to an atom: $AR$ to its cell and $Ax_\kappa$ to its place in the cell. The displacement $u_{R\kappa}$ starts from there.*

### The wavevector

A **reduced wavevector** $q$ has three components, one along each reciprocal lattice vector. From one cell to another the wave changes by the phase $e^{2\pi i\,q\cdot R}$, just as in the chain. Many textbooks use the Cartesian wavevector $k$ and write $e^{ik\cdot r}$. The two are related by $k=2\pi A^{-T}q$.

To derive the conversion, take a step along the first column of the lattice matrix. The wave must advance by $2\pi q_1$, where $q_1$ is the first reduced component. Its Cartesian phase advance is the dot product of the Cartesian wavevector with that column. Repeat for all three columns. The three dot products form the vector obtained by multiplying the wavevector by the **transpose** of the lattice matrix. Solving these three equations gives the inverse transpose above.

For example, a reduced component of $\frac14$ advances the phase by $90^\circ$ in one step. A cosine sampled along this direction gives $1, 0, -1, 0, 1$. This sequence makes sense even if the primitive vectors meet at oblique angles.

Adding a vector of integers $G$ to $q$ changes nothing, because $G\cdot R$ is an integer. Two wavevectors that differ by such a **reciprocal lattice vector** describe the same wave.

Special points carry letters. These are the ones used most in this manual, for a face-centred cubic crystal in its primitive basis:

| Point | Reduced $q$ | Motion of the cells |
|---|---|---|
| $\Gamma$ | $(0,0,0)$ | all move alike |
| $X$ | $(\frac12,\frac12,0)$ | alternates along a cube axis |
| $L$ | $(\frac12,0,0)$ | alternates along a cube diagonal |

### The supercell

A **supercell** is described by an integer matrix $S$. Its lattice vectors are the columns of $AS$, and it contains $n=|\det S|$ primitive cells. The familiar $2\times2\times2$ supercell is $S=2\cdot\mathbf 1$. Matrices with elements off the diagonal give other shapes. The cube with 8 atoms that is usually drawn for rocksalt, for instance, is a supercell of 4 primitive cells.

Crossing a periodic boundary means taking a step along one column of the supercell matrix in primitive coordinates. The wave must return to exactly the same value. Its phase advance along **each** column must therefore be a whole number of cycles. Taking the three dot products gives the transpose in the following test.

A supercell with periodic boundaries supports only the waves that fit in it. For the chain the condition was that $nq$ is an integer. Now it reads

$$
S^T q\in\mathbb Z^3 ,
$$

and exactly $n$ different wavevectors satisfy it. This set is the **mesh** of $S$. For $S=2\cdot\mathbf 1$ in a face-centred cubic crystal it has eight points: $\Gamma$, four $L$ points and three $X$ points.

```python
import numpy as np
from irrephon.harmonic.interpolate import mesh_points

mesh = 2 * np.eye(3, dtype=int)
print(len(mesh_points(mesh)))
```

```text
8
```

The paper and the thesis describe the same object as a finite translation group. The [reading companion](../reading-fu.md) translates their symbols.

## Energy expansion

Hold the nuclei at prescribed positions and let the electrons settle into their ground state. Add the repulsion between nuclei to the electronic energy. Repeating this for nearby positions gives a potential energy surface for the nuclei. Treating the electrons as following the nuclei this way is the **Born–Oppenheimer approximation**. A density functional theory (DFT) calculation approximates this surface and its slopes, the negatives of the atomic forces.

Let $u_{R\kappa\alpha}$ be the displacement of an atom along the Cartesian axis $\alpha$. We expand $V$ about the reference structure:

$$
V=V_0+\sum_{N\ge1}\frac{1}{N!}\sum_{1\cdots N}\Phi_{1\cdots N}\,u_1\cdots u_N,\qquad
\Phi_{1\cdots N}=\frac{\partial^N V}{\partial u_1\cdots\partial u_N}.
$$

This is an ordinary Taylor series in many variables. Each number under the sum stands for a triple $(R\kappa\alpha)$: which cell, which atom, which direction. The derivatives $\Phi$ are the **force constants** of order $N$, in $\mathrm{eV}/\mathrm{Å}^N$.

| Order | What it describes |
|---|---|
| $1$ | Minus the force. Zero in an equilibrium structure |
| $2$ | Harmonic springs, and hence phonons |
| $3$ | Collisions of three phonons, thermal expansion |
| 4 and higher | Further frequency shifts, stability of soft modes |

Everything beyond second order is called **anharmonic**.

**Why the factorial?** For two different coordinates, the second-order sum contains the same mixed term twice, once in each order. Dividing by two counts it once. For a repeated coordinate there is just one term and the factor of $\frac12$ remains, as in the energy of a spring. Taking two derivatives recovers the same stiffness convention in both cases.

**What one force constant does.** For a pair of atoms the second-order constants form a $3\times3$ block. Move atom 2 by $u$ and hold all other atoms. The force on atom 1 is then

$$
F_1=-\Phi_{1,2}\,u .
$$

The force need not point along $u$, as this spring shows:

![Moving atom 2 to the right pulls atom 1 along the slanted spring](../_static/spring_block.svg)

*Atom 2 moves to the right. The spring pulls atom 1 along the bond.*

Let the spring have the stiffness $K=10\ \mathrm{eV/Å^2}$ and the direction $n=(0.8,0.6,0)$. A displacement $u=(0.1,0,0)\ \mathrm{Å}$ stretches it by $n\cdot u=0.08\ \mathrm{Å}$ to first order. The force on atom 1 is $K\,(n\cdot u)\,n=(0.64,0.48,0)\ \mathrm{eV/Å}$, so the block is $\Phi_{1,2}=-K\,n\,n^T$. Its first column is what we have just found: the forces on atom 1 for a displacement along $x$, with the sign reversed and divided by $0.1\ \mathrm{Å}$. This is also how force constants are measured in a DFT calculation: move an atom a little and read the forces on all others.

Three rules restrict the force constants of any crystal, whatever its symmetry.

* **Permutation.** The order of differentiation does not matter, so $\Phi$ stays the same when two of its indices are exchanged. We call the $N$ indices **legs**.
* **Translation.** All cells are alike, so only differences between cells matter. The first leg can always be placed in cell 0.
* **Acoustic sum rule.** Moving the whole crystal costs no energy. The sum over all atoms on any one leg is therefore zero.

<div class="lab" data-lab="acoustic">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*Two atoms joined by one spring. $s$ moves both atoms together. A positive $r$ moves them apart.*

**Try it.** Leave $r$ at zero and drag $s$. The spring does not change length, and both forces stay zero. Then set $s=0$ and drag $r$. The forces appear, equal and opposite, and their sum remains zero. A uniform translation is therefore an eigenvector of the force-constant matrix with eigenvalue zero.

[Chapter 2](2-symmetry.md) adds the rules that follow from rotations and reflections.

## Fourier convention

We write the displacements as a sum of waves:

$$
u_{R\kappa\alpha}=\sum_q e^{2\pi i\,q\cdot R}\,u_{q\kappa\alpha},\qquad
u_{q\kappa\alpha}=\frac1n\sum_R e^{-2\pi i\,q\cdot R}\,u_{R\kappa\alpha}.
$$

Two choices are hidden here. The phase depends on the *cell* $R$ and not on the position of the atom inside the cell. And the factor $\frac1n$ stands in the second formula only, so a wave of a given height has the same amplitude $u_q$ in every supercell. The displacements are real, which requires $u_{-q}=u_q^*$.

Insert this in the energy. Each leg contributes a phase $e^{2\pi iq\cdot R}$. Shifting a cluster of atoms by one cell multiplies its term by the phases of all legs together. In the sum over all cells these phases cancel, unless the wavevectors add up to a vector of integers. What remains is the change in energy per primitive cell

$$
\frac {V-V_0}{n}=\sum_{N\ge 1}\frac1{N!}\sum_{q_1+\cdots+q_N\in\mathbb Z^3}
D_{q_1\cdots q_N}[u_{q_1},\ldots,u_{q_N}].
$$

The bracket means: multiply each leg of the tensor $D$ by its amplitude and sum over atoms and directions. The restriction on the wavevectors is **conservation of crystal momentum**. In the chain it told us that $q=\frac12$ must occur an even number of times.

<div class="lab" data-lab="phases">
<img src="../_static/phases.svg" alt="Six arrows point in the same direction when the three wavevectors add to one.">
</div>

**Why do the phases cancel?** Consider three waves on a ring of six cells. Each arrow represents the product of their three phase factors in one cell. Right means $1$, up means $i$, and left means $-1$. Multiplying phases adds their angles.

**Try it.** Start with $\frac16$, $\frac26$ and $\frac36$. Each step advances the product by a full turn. Change just the last numerator to 2. The six arrows now form a regular hexagon when placed head to tail, so their sum is zero. Can you make the sum survive with three identical waves?

The **dynamical tensor** $D$ is the Fourier transform of the force constants with the first leg in cell 0,

$$
D_{q_1\cdots q_N}
=\sum_{R_2\cdots R_N}\Phi_{0,R_2,\ldots,R_N}\;e^{2\pi i(q_2\cdot R_2+\cdots+q_N\cdot R_N)}.
$$

Every leg has $3n_a$ components for $n_a$ atoms per cell, ordered by atom and then by $x,y,z$. No leg is complex conjugated, so all wavevectors count as *incoming*. If they add up to a nonzero vector of integers, the term is called **Umklapp**.

## Harmonic phonons

At second order momentum conservation leaves the pairs $(-q,q)$, and one wavevector labels a matrix of size $3n_a\times3n_a$:

$$
\Phi(q)=D_{-q,q}=\sum_R \Phi_{0,R}\,e^{2\pi i\,q\cdot R}.
$$

It is Hermitian because $\Phi$ is real and symmetric. Newton's equation $m_\kappa\ddot u=-\partial V/\partial u$ with $u\propto e^{-i\omega t}$ becomes the eigenvalue problem of the **dynamical matrix** $\mathcal D$,

$$
\mathcal D_{\kappa\alpha,\kappa'\beta}(q)=\frac{\Phi_{\kappa\alpha,\kappa'\beta}(q)}{\sqrt{m_\kappa m_{\kappa'}}},\qquad
\mathcal D(q)\,e_j=\omega_j^2\,e_j .
$$

An infinite set of coupled equations has become one small matrix for each $q$. Its size is 6 for rocksalt, silicon or graphene.

**Branches.** Each $q$ has $3n_a$ solutions $j$, with frequency $\omega_j$ and eigenvector $e_j$. The eigenvector tells how the atoms move: atom $\kappa$ is displaced in proportion to $e_{j,\kappa}/\sqrt{m_\kappa}$. A plot of $\omega_j(q)$ along a path through the Brillouin zone is the **phonon dispersion**.

**Acoustic and optical.** At $\Gamma$, three solutions are uniform translations along $x$, $y$ and $z$. The acoustic sum rule gives them zero frequency. In a stable bulk crystal their slopes near $\Gamma$ give the sound speeds in the chosen direction. A freely suspended sheet can also bend. Its out-of-plane acoustic branch is quadratic near $\Gamma$ in the absence of tension, as [shown below](#turning-the-crystal). The other $3n_a-3$ branches at $\Gamma$ are optical.

**Unstable modes.** If an eigenvalue $\omega^2$ is negative, the energy *falls* along that displacement and the structure is unstable. The code reports such a frequency as a negative number.

The code returns the cyclic frequency $f=\omega/2\pi$ in $\mathrm{THz}$. Multiply by $4.13567$ for $\mathrm{meV}$ and by $33.3564$ for $\mathrm{cm}^{-1}$.

### Example: diamond with springs

Two carbon atoms per cell give six branches. This code builds $\Phi(q)$ at $X$, applies the mass factors by hand and compares with the function of the package.

```python
from irrephon import HarmonicModel
from irrephon.harmonic.dynamical import central_force_model
from irrephon.symmetry.structure import diamond

crystal = diamond(3.57)
springs = central_force_model(crystal, bond=2.53, stiffness=8.0)
model = HarmonicModel(crystal, springs)

q = np.array([0.5, 0.5, 0.0])
phi = model.force_constants(q)
masses = np.repeat(crystal.masses, 3)
eigenvalues = np.linalg.eigvalsh(phi / np.sqrt(np.outer(masses, masses)))
print(np.allclose(phi, phi.conj().T))
print((15.633302 * np.sqrt(eigenvalues)).round(3))
print(model.frequencies(q).round(3))
```

```text
True
[25.517 25.517 32.943 32.943 38.978 38.978]
[25.517 25.517 32.943 32.943 38.978 38.978]
```

The factor $15.633302$ converts $\sqrt{\mathrm{eV/(Å^2\,amu)}}$ to cyclic $\mathrm{THz}$. The frequencies come in pairs. This is no accident of the springs. [Chapter 2](2-symmetry.md#part-iv-nonsymmorphic-groups) shows that symmetry forces it for any crystal with the diamond structure.

### Reading a dispersion plot

Phonon frequencies depend on a wavevector with three components, but a page has only one horizontal axis. A dispersion plot therefore follows straight lines between special points. This is the plot for the diamond model:

![Phonon branches of the diamond spring model along lines between special points, with the density of states](../_static/dispersion.svg)

*Phonon branches of the spring model. The panel on the right counts the modes at each frequency.*

Read it in this order.

1. **Count.** Two atoms per cell give six modes at every $q$. Between $\Gamma$ and $X$ only four curves are visible, because two of them (thick) stand for two modes each.
2. **Look at $\Gamma$.** Three branches start at zero. These are the sound waves. The other three are optical and meet at one frequency.
3. **Look for lines that join.** Branches that coincide along a line or meet at a special point usually do so because of symmetry. Here all modes at $X$ come in pairs. [Chapter 2](2-symmetry.md) explains which ones have to.
4. **Look for flat parts.** Many wavevectors then share nearly the same frequency, and the **density of states** on the right has a peak.
5. **Look at the axis.** Each panel is a straight line in the Brillouin zone, and its width is proportional to the length of the line. The points $X$ in the first and second panel differ by a reciprocal lattice vector. This is why the path can leave $X$ in a new direction and pass through $K$ on its way back to $\Gamma$.

Only a small part of all wavevectors lies on these lines. The highest frequency or an instability may be found elsewhere, so check the density of states on a full mesh too.

Real crystals follow the same pattern with more curves. A simple metal with one atom per cell has three acoustic branches and nothing else. In crystals built from molecules or tight groups such as $\mathrm{SO_4}$, the stiff bonds inside the group give nearly flat branches at high frequency, far above the modes in which the groups move as a whole.

### The slope is the speed of sound

Near $\Gamma$ all atoms of a cell move almost together. The cell then acts like a small piece of a continuous solid, and an acoustic phonon is a sound wave.

**Why the branch is a straight line.** Expand the phase factor of $\Phi(q)$ for small $q$:

$$
e^{2\pi i\,q\cdot R}=1+2\pi i\,(q\cdot R)-2\pi^2\,(q\cdot R)^2+\cdots
$$

The first term gives no force, because a uniform shift costs no energy (acoustic sum rule). The second gives none either, because a uniform rotation costs no energy. What remains is of second order, so $\omega^2\propto|k|^2$ and $\omega\propto|k|$. The slope depends only on the direction of the wave.

**Sound in any direction.** Elasticity theory gives the slopes from the mass density $\rho$ and the elastic constants $C$. For a wave along the unit vector $n$ with the displacement $u$,

$$
\rho\,v^2\,u_i=\sum_l M_{il}(n)\,u_l,\qquad
M_{il}(n)=\sum_{jm} C_{ijlm}\,n_j\,n_m .
$$

This is the **Christoffel equation**. The symmetric $3\times3$ matrix $M$ has three perpendicular eigenvectors, the directions of motion of the three sound waves. Its eigenvalues are $\rho v^2$. In a cubic crystal they are

* $C_{11}$ and twice $C_{44}$ for a wave along $[100]$,
* $\frac12(C_{11}+C_{12}+2C_{44})$, $C_{44}$ and $\frac12(C_{11}-C_{12})$ for a wave along $[110]$.

The slopes of the phonon branches therefore give elastic constants without straining the cell:

```python
a, t = 3.57, 0.01
density = crystal.masses.sum() * 1.66054e-27 / (abs(np.linalg.det(crystal.lattice)) * 1e-30)
for name, direction in (("[100]", [1, 0, 0]), ("[110]", [1 / np.sqrt(2), 1 / np.sqrt(2), 0])):
    q_dir = crystal.lattice.T @ (np.array(direction) * t / a)
    speeds = model.frequencies(q_dir)[:3] * a / t * 100  # THz Å = 100 m/s
    print(name, "speeds (km/s):", (speeds / 1000).round(2), "rho*v^2 (GPa):", (density * speeds**2 / 1e9).round(0))
```

```text
[100] speeds (km/s): [14.31 14.31 21.06] rho*v^2 (GPa): [ 718.  718. 1556.]
[110] speeds (km/s): [10.12 14.31 23.37] rho*v^2 (GPa): [ 359.  718. 1915.]
```

Here $k/2\pi$ has the length $t/a$, so the speed is $v=fa/t$. The first line gives $C_{44}=718\ \mathrm{GPa}$ and $C_{11}=1556\ \mathrm{GPa}$. The slowest wave of the second line gives $\frac12(C_{11}-C_{12})=359\ \mathrm{GPa}$, hence $C_{12}=838\ \mathrm{GPa}$. The longitudinal wave along $[110]$ is then a check: $\frac12(1556+838+2\cdot718)=1915\ \mathrm{GPa}$, as found.

These numbers belong to the two springs and not to real diamond. A wave gives the elastic constants with relaxed atoms, since the two atoms of the cell are free to shift against each other. [Chapter 4](4-interpolation-strain.md#strain) treats that shift. In crystals without inversion symmetry, some directions also need a correction for the electric field that a strain creates.

This gives a useful test of force constants. If the slopes disagree with elastic constants from a separate calculation, the supercell may be too small or the forces too noisy.

### Turning the crystal

*This section can be skipped on first reading.*

Shifting a crystal costs no energy, and this gave the acoustic sum rule. Turning it costs no energy either. If no force acts on the atoms, a small rotation must not create any. With the vector $r$ from atom $\kappa$ to atom $\kappa'$ in cell $R$, this requires for every atom

$$
\sum_{\kappa'R}\left(\Phi_{\alpha\beta}\,r_\gamma-\Phi_{\alpha\gamma}\,r_\beta\right)=0 .
$$

A crystal without stress also satisfies the **Huang conditions**

$$
\sum_{\kappa\kappa'R}\left(\Phi_{\alpha\beta}\,r_\gamma r_\delta-\Phi_{\gamma\delta}\,r_\alpha r_\beta\right)=0 .
$$

The space group contains only certain large rotations and says nothing about small ones, so symmetric force constants can still break these rules. In a sheet the damage is visible. When a wave bends a free sheet, each small piece merely turns, and only the curvature costs energy. The bending branch must therefore start as $\omega\propto q^2$. The example couples the heights of neighbouring atoms by crude springs, which resist a tilt, and then repairs the model:

```python
from irrephon import Crystal, enforce_invariance
from irrephon.harmonic.dynamical import Pair

sheet = Crystal(np.array([[2.46, -1.23, 0], [0, 2.1304, 0], [0, 0, 20]]), ["C", "C"],
                [[1/3, 2/3, 0.5], [2/3, 1/3, 0.5]], [12.011, 12.011])
bonds = central_force_model(sheet, bond=2.84, stiffness=8.0)
crude = list(bonds)
for p in bonds:
    if p.kappa != p.kappa_prime or np.any(p.cell):
        height = np.diag([0, 0, 1.0])  # eV/Å²
        crude += [Pair(p.kappa, p.kappa_prime, p.cell, -height), Pair(p.kappa, p.kappa, np.zeros(3), height)]
repaired = enforce_invariance(sheet, crude)
for name, pairs in {"crude": crude, "repaired": repaired}.items():
    bending = [HarmonicModel(sheet, pairs).frequencies([t, 0, 0])[0] for t in (0.01, 0.02, 0.04)]
    print(name, np.round(bending, 3))
```

```text
crude [0.543 1.085 2.165]
repaired [0.006 0.024 0.094]
```

Doubling $q$ doubles the crude frequency and quadruples the repaired one. `enforce_invariance` makes the smallest change to the force constants that satisfies all the rules. The [guide](../HARMONIC.md#rotational-invariance) explains when to use it.

### From waves to phonons

So far a mode is a pattern of motion with a frequency. How much of it is present? Any motion of the crystal is a sum of all patterns,

$$
u_{R\kappa}=\frac1{\sqrt{N_q\,m_\kappa}}\sum_{qj}Q_{qj}\,e_{\kappa,qj}\,e^{2\pi i\,q\cdot R} ,
$$

for a crystal of $N_q$ cells. The number $Q_{qj}$ is the **normal coordinate** of the mode. It says how far the crystal is displaced along this one pattern. Because the eigenvectors are orthogonal, all mixed terms drop out of the energy:

$$
H=\frac12\sum_{qj}\left(|\dot Q_{qj}|^2+\omega_{qj}^2\,|Q_{qj}|^2\right).
$$

The atoms push on each other, but the normal coordinates do not. Each behaves like a single mass on a single spring. This is what the diagonalization has achieved.

Quantum mechanics allows such an oscillator only the energies $(n+\frac12)\hbar\omega$ with $n=0,1,2,\ldots$

![Energy levels of one mode and the probability of each level at a low and at a high temperature](../_static/ladder.svg)

*Left: the energy levels of one mode are equally spaced. Middle and right: probability of finding the mode in each level when $k_BT$ is half or twice the spacing.*

Since all steps are equal, we can count them as if they were particles. A mode in level $n$ is said to hold $n$ **phonons** of energy $\hbar\omega$. The lowest level holds none, and still has the energy $\frac12\hbar\omega$.

Temperature decides how high the mode climbs. Each level is less likely than the one below by the factor $x=e^{-\hbar\omega/k_BT}$. The probabilities are $p_n=(1-x)\,x^n$, and their average gives the mean number of phonons used below. At $300\ \mathrm{K}$, a mode of $5\ \mathrm{THz}$ has $x=0.45$ and holds $0.82$ phonons on average. A mode of $40\ \mathrm{THz}$ has $x=0.002$ and is practically always in its lowest level. It is **frozen**.

Independent oscillators are an approximation. The cubic terms of the energy couple them, and phonons then collide. That is the subject of [chapter 5](5-interactions-transport.md).

### Vibrations at a temperature

At the temperature $T$ a mode holds on average

$$
\bar n=\frac{1}{e^{\hbar\omega/k_BT}-1}
$$

phonons. Everything else at fixed volume follows by adding up modes. The free energy per cell is

$$
F=\frac1{N_q}\sum_{qj}\left[\frac{\hbar\omega_{qj}}2+k_BT\ln\left(1-e^{-\hbar\omega_{qj}/k_BT}\right)\right],
$$

and its derivatives give the entropy $S=-\partial F/\partial T$ and the heat capacity $C_V=T\,\partial S/\partial T$. The atoms move about their sites with the mean-square displacement

$$
\langle u_{\kappa\alpha}u_{\kappa\beta}\rangle=\frac1{N_q}\sum_{qj}\frac{\hbar\,(2\bar n_{qj}+1)}{2m_\kappa\omega_{qj}}\,\mathrm{Re}\left(e_{\kappa\alpha,qj}\,e_{\kappa\beta,qj}^*\right).
$$

The factor $1/\omega$ means that soft modes contribute most. Diffraction experiments measure these tensors, because moving atoms weaken the Bragg peaks.

```python
from irrephon import thermal_properties

thermal = thermal_properties(crystal, model, [16, 16, 16], [0, 300, 3000])
print("heat capacity (k_B per cell):", (thermal.heat_capacity / 8.617333e-5).round(2))
print("rms displacement along x (Å):", np.sqrt(thermal.displacements[:, 0, 0, 0]).round(3))
```

```text
heat capacity (k_B per cell): [0.   1.52 5.89]
rms displacement along x (Å): [0.04  0.042 0.095]
```

At high temperature each mode holds $k_BT$, and the heat capacity approaches $3n_ak_B=6k_B$ per cell. This model is far below that limit at room temperature, because most of its quanta are larger than $k_BT$. The atoms move even at $T=0$. This is the **zero-point motion** of quantum mechanics, and here heating to $300\ \mathrm{K}$ adds only little to it.

![Density of states and heat capacity of the diamond spring model compared with a Debye model](../_static/thermal.svg)

*Left: density of states of the spring model and of the Debye model with the same sound speeds. Middle: their heat capacities. Right: the same at low temperature on logarithmic scales, with the Einstein model added. Its single frequency is the root mean square of all frequencies.*

Two classic models explain the shape of the curve without knowing the branches.

The **Einstein model** gives all modes the same frequency. This is a fair picture of flat optical branches. When $k_BT$ falls below the one quantum $\hbar\omega_E$, all modes freeze together and the heat capacity drops exponentially, much faster than in a real crystal. What is missing are the sound waves, whose quanta can be as small as we like.

The **Debye model** replaces all branches by sound waves with constant speed, up to a frequency $f_D$ at which the number of modes is right. The two densities of states agree at low frequency, so the model gets the heat capacity right at low temperature, where only sound waves are excited. In three dimensions it grows as $T^3$. At high temperature every model with the same number of modes agrees. In between, the real density of states matters. For a crystal with several atoms per cell one can combine the two: Debye for the acoustic branches and Einstein for the optical ones.

### Seeing phonons with neutrons

A neutron that passes through a crystal can create or absorb a phonon. Its loss of energy is $\hbar\omega$ and its change of momentum is $\hbar Q$. Inelastic neutron scattering measures both and so maps the branches. Here $Q$ is the full wavevector, including the reciprocal lattice vector: $Q=q+G$. All values of $G$ give the same frequencies, but not the same brightness.

Atom $\kappa$ scatters neutrons with the **scattering length** $b_\kappa$, a tabulated number that can be negative. The waves from all atoms of a cell add up to

$$
F_j(Q)=\sum_\kappa\frac{b_\kappa}{\sqrt{m_\kappa}}\;e^{-W_\kappa}\;(Q\cdot e_{\kappa j})\;e^{-iQ\cdot x_\kappa},
\qquad W_\kappa=\tfrac12\sum_{\alpha\beta}Q_\alpha Q_\beta\langle u_{\kappa\alpha}u_{\kappa\beta}\rangle .
$$

Here $Q$ is Cartesian and includes the factor $2\pi$. The peak at $+\omega_j$, where a phonon is created, has the intensity

$$
S_j(Q)=\frac{\hbar}{2\omega_j}\,|F_j(Q)|^2\,(\bar n_j+1).
$$

The peak at $-\omega_j$, where a phonon is absorbed, has $\bar n_j$ instead of $\bar n_j+1$. It vanishes in a cold crystal, which has no phonons to give. The formula contains three rules:

* The factor $Q\cdot e$ selects atoms that move along $Q$. A transverse wave is invisible when $Q$ is parallel to $q$.
* The phases $e^{-iQ\cdot x}$ make the atoms interfere. Where the Bragg peak at $G$ is strong, all atoms scatter in step, and the acoustic modes nearby are bright. Where the Bragg peak is forbidden, only modes in which the atoms move against each other show up.
* The **Debye–Waller factor** $e^{-W}$ dims the signal at large $Q$, because moving atoms blur the interference.

We follow the longitudinal waves of the diamond model along $Q=(h,0,0)$, in units of $2\pi/a$ of the cubic cell:

```python
from irrephon import phonon_scattering

u = thermal.displacements[1]  # Å², at 300 K
for h in (2.4, 3.6, 4.4, 5.6):
    Q = np.array([h, 0, 0]) @ crystal.lattice / 3.57  # reduced coordinates of the primitive cell
    peaks = phonon_scattering(crystal, model, [Q], {"C": 6.646}, 300, displacements=u)
    print(h, peaks.frequencies[0].round(1), peaks.creation[0].round(2))
```

```text
2.4 [15.  15.  22.2 25.7 25.7 29. ] [0.   0.   0.   0.   0.   2.24]
3.6 [15.  15.  22.2 25.7 25.7 29. ] [0.   0.   6.46 0.   0.   0.  ]
4.4 [15.  15.  22.2 25.7 25.7 29. ] [0.   0.   9.32 0.   0.   0.  ]
5.6 [15.  15.  22.2 25.7 25.7 29. ] [ 0.    0.    0.    0.    0.   10.59]
```

All four points have the same six frequencies. Only one mode is visible at each of them. It is the acoustic one near the strong Bragg peak $(4,0,0)$ and the optical one near $(2,0,0)$ and $(6,0,0)$, which are forbidden in diamond.

![Calculated neutron intensities of the diamond spring model along two lines through several Brillouin zones](../_static/neutrons.svg)

*Calculated intensity at $300\ \mathrm{K}$, blurred by $0.45\ \mathrm{THz}$. Dashed lines are the phonon branches. Left: only longitudinal modes appear. Right: the transverse branches dominate.*

An experiment thus has to look in the right zone, and a calculation tells which one that is. In return, the brightness tests the eigenvectors, which frequencies alone do not. The [guide](../HARMONIC.md#neutron-intensities) lists the options.

### Comparing eigenvectors with phonopy

Phonopy attaches the phase to the atomic position $R+x_\kappa$. Frequencies are identical, but matrices and eigenvectors differ by phases on each atom,

$$
e^{\rm phonopy}_\kappa=e^{-2\pi i\,q\cdot x_\kappa}\,e_\kappa,\qquad
\mathcal D^{\rm phonopy}_{\kappa\kappa'}=e^{-2\pi i\,q\cdot x_\kappa}\,\mathcal D_{\kappa\kappa'}\,e^{2\pi i\,q\cdot x_{\kappa'}} .
$$

Both conventions are common in textbooks. With the cell phase, the matrices at $q$ and $q+G$ are equal, which simplifies the symmetry analysis.

## What is left out

The theory assumes that the electrons follow the nuclei without delay and that displacements are small enough for the expansion. The energy itself comes from elsewhere. Force constants from density functional theory inherit the errors of its functional, cutoff, $k$-point mesh and smearing.

## Summary

* Force constants are derivatives of the energy. Permutation, translation and the acoustic sum rule restrict them in every crystal.
* A supercell $S$ holds the $|\det S|$ wavevectors with $S^Tq$ integral.
* For each $q$, a matrix of size $3n_a$ has the squared frequencies as eigenvalues.
* Normal coordinates turn the crystal into independent oscillators. The quanta of their energy are the phonons.
* Acoustic slopes are sound speeds. Sums over all modes give the free energy, the heat capacity and the size of the atomic motion.
* Neutron scattering sees a mode only in some zones. The brightness depends on its eigenvector.

## Exercises

1. A crystal has five atoms per primitive cell. How many branches does it have, and how many are acoustic?
2. Show that the supercell $S=\begin{pmatrix}1&-1&0\\1&1&0\\0&0&1\end{pmatrix}$ holds the wavevector $X$. How many cells does it have, and how much cheaper is it than $2\times2\times2$ if the cost grows as the second to third power of the number of atoms?
3. At which temperature does a mode of $10\ \mathrm{THz}$ hold one phonon on average? Use $h=4.136\ \mathrm{meV/THz}$ and $k_B=0.08617\ \mathrm{meV/K}$.
4. PRB Table I lists the second derivative $113.986\ \mathrm{eV/Å^2}$ for the optical $E_{2g}$ mode of graphene at $\Gamma$, for a normalized pattern. Both atoms are carbon with $12.011\ \mathrm{amu}$. What is the frequency in $\mathrm{THz}$ and in $\mathrm{cm}^{-1}$?

<details>
<summary>Solutions</summary>

**1.** Fifteen branches, of which three are acoustic.

**2.** $S^Tq=(1,0,0)$ is integral. The determinant is 2, so two cells are enough instead of eight. The $2\times2\times2$ cell costs $4^2=16$ to $4^3=64$ times as much.

**3.** $\bar n=1$ requires $e^{\hbar\omega/k_BT}=2$, so $T=\hbar\omega/(k_B\ln2)=41.36/(0.08617\cdot0.6931)=692\ \mathrm{K}$.

**4.** With equal masses $\omega^2=d/m$, so $f=15.633\sqrt{113.986/12.011}=48.16\ \mathrm{THz}$, or $1606\ \mathrm{cm}^{-1}$. This mode is the one seen as the $G$ line in Raman spectra of graphene, at about $1580\ \mathrm{cm}^{-1}$.

</details>

**Further reading.** G. Eckold, *Phonons*, International Tables for Crystallography Vol. D, chapter 2.1 (2013), [doi:10.1107/97809553602060000911](https://doi.org/10.1107/97809553602060000911). Section 2.1.2 derives the same equations at a slower pace and continues to heat capacity and thermal expansion. Several explanations in this chapter follow its order, in particular those of the force-constant block, the dispersion plot, the normal coordinates and the Einstein and Debye models. Its figures 2.1.2.3 to 2.1.2.7 show measured dispersions, from a metal to a molecular crystal. Section 2.1.3 treats the symmetry of chapter 2, with a worked example in the space group $P4mm$. Mind one sign: its equation (2.1.2.76) defines the Grüneisen parameter without the minus sign of [chapter 4](4-interpolation-strain.md#gruneisen-parameters), although the positive values it quotes need one. The program UNISOFT by G. Eckold, M. Stein-Arsic and H. J. Weber, [J. Appl. Cryst. **20**, 134 (1987)](https://doi.org/10.1107/S0021889887086977), applied this symmetry analysis to lattice-dynamical models and neutron experiments. Its manual, G. Eckold, report Jül-2639 (Forschungszentrum Jülich, 1992), derives the neutron intensities on pages 18–20. The structure factors printed there on page 95 belong to eigenvectors that are not normalized, so they cannot be compared between modes.
