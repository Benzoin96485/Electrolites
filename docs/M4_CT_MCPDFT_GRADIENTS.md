# Analytic gradients of complex-translated MC-PDFT

[ct_mcpdft_grad](../electrolites/ct_mcpdft_grad.py) differentiates a
single energy returned by [ct_mcpdft.energy](M4_CAS_SRDFT.md). It
includes changes of the CAS eigenvector, the CASSCF orbitals, the
atom-centered grid, the AO basis and the molecular integrals. The
input orbitals may be stationary for that state or for a fixed-weight
average. Even after averaging, the requested derivative belongs to
one state.

```python
from pyscf import fci, gto, mcscf, scf
from electrolites.ct_mcpdft_grad import response, gradient

mol = gto.M(atom='Li 0 0 0; H 0 0 4.4', unit='Bohr', basis='6-31g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
mc = mcscf.CASSCF(mf, 2, 2)
mc.fcisolver = fci.direct_spin0.FCI(mol)
mc.state_average_([.5, .5])
mc.conv_tol = 1.e-12
mc.conv_tol_grad = 1.e-9
mc.ah_lindep = 1.e-21
mc.ah_conv_tol = 1.e-18
mc.ah_start_tol = 1.e-7
mc.fcisolver.conv_tol = 1.e-16
mc.fcisolver.lindep = 1.e-26
mc.fcisolver.conv_tol_residual = 1.e-13
mc.kernel()

r = response(mc, 'ctPBE', state=1)
r.e_tot                      # Eh
r.gradient()                 # Eh/bohr, NumPy array
r.gradient(atmlst=[1])       # just the hydrogen
r.make_rdm1(ao_repr=True)    # relaxed one-electron derivative
r.dipole(origin=(0., 0., 0.))  # total dipole, e bohr
r.diagnostics                # gaps, conditioning, components and residuals

# For a single-state optimization omit state_average_ and request state=0.
g = gradient(mc, 'ctPBE0', state=0, hybrid='spinfree', device='gpu')
```

`state` indexes the supplied CI vectors. Their signs and input order
are arbitrary. `cas_root` in the diagnostics gives the corresponding
energy-ordered index in the chosen spin block. No additional sorting by
the final PDFT energy is performed. For example, the H₄ test using
`state_specific_(1)` supplies a single CI vector, so `state=0`
corresponds to `cas_root=1`.

## Energy definition

Let $E_{\rm cl}=E_{\rm nuc}+D:h+\frac12 D:J[D]$ and $E_{\rm wf}$ be the
target state's ordinary CASSCF energy. The on-top terms $E_x,E_c$ are
integrals of full-range complex-translated exchange and correlation.
The hybrid convention is the same as in the energy driver.

| Functional | `hybrid` | Total energy |
|---|---|---|
| ctLDA, ctPBE | any | $E_{\rm cl}+E_x+E_c$ |
| ctPBE0 | `mcscf`, default | $0.75(E_{\rm cl}+E_x+E_c)+0.25 E_{\rm wf}$ |
| ctPBE0 | `exchange` | $E_{\rm cl}+0.75 E_x+E_c-0.125\sum_s D_s:K[D_s]$ |
| ctPBE0 | `spinfree` | $E_{\rm cl}+0.75 E_x+E_c-0.0625 D:K[D]$ |

Here $D=D_\alpha+D_\beta$. The last two forms coincide in a singlet.
The spin-free option is used for comparisons with ORCA. The response
density is a total-energy derivative. It includes the relaxation of the
wave function under a one-electron perturbation. Its trace in an
orthonormal basis is the electron count. Translating the dipole origin
by $a$ shifts the dipole by $-Qa$ for total charge $Q$.

### Translation and partial derivatives

[Li Manni et al., 2014](https://doi.org/10.1021/ct500483t), Eq. (11),
defines the translated GGA convention. The [2015 correction](https://doi.org/10.1021/acs.jctc.5b01182)
updates numerical nonsinglet energies. [Rodrigues, Scott and Delcey,
2023](https://doi.org/10.1021/acs.jpca.3c05663), Sec. 2 and
[Supporting Information](https://doi.org/10.1021/acs.jpca.3c05663.s001),
Eqs. (S3)–(S15), give the complex extension and the spin powers.
Their VWN3 example concerns the continuation. The present ctLDA uses
VWN5, consistent with the energy implementation and
[ORCA 7, Sec. 3.21](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/casdft.html).
We use the unordered pair density $\Pi$ for which a determinant has
$\Pi=\rho_\alpha\rho_\beta$. The ordered pair density of Rodrigues
et al. and ORCA equals $2\Pi$.

```math
n=\rho,\quad \sigma=\nabla n\cdot\nabla n,\quad R=4\Pi/n^2,
\quad z=\sqrt{1-R},\quad y_\pm=1\pm z,
\qquad n_\pm=\tfrac12 y_\pm n,\quad
(\nabla n)_\pm=\tfrac12 y_\pm\nabla n.
```

There is no spatial gradient of $z$ in the last expression. Its
variation **does** contribute when the molecule or CI vector changes.
For $R>1$, the two principal spin powers are complex conjugates. A
clipped polarization would remove their derivative.

[The closed-form partials](../electrolites/_ct_partials.py) differentiate
the scalar definitions using only real inputs and paired complex powers.
Writing $a=y_+^{1/3}$ and $b=y_-^{1/3}$, evaluate $y_-$ as $R/y_+$
and use the cubic identity

```math
d=\frac{a-b}{2z}=\frac{1}{a^2+ab+b^2},\qquad
\partial_R \tfrac12(a^4+b^4)=-\frac{2d}{3},\qquad
\partial_R \tfrac12(a^2+b^2)=\frac{d}{3 R^{1/3}}.
```

Consequently $R=1$ requires neither a discontinuous branch nor a
regularizer. The PBE exchange derivative uses the same divided
difference on the rational enhancement. For correlation put
$\phi=(a^2+b^2)/2$, $g=\gamma\phi^3$, $\ell=\exp(-\epsilon_c/g)-1$,
$t=(\beta/\gamma)t_{\rm PBE}^2$. The correction is $g\log(1+F)$, where

```math
F=\frac{t\ell(\ell+t)}{D},\qquad D=\ell^2+\ell t+t^2,\qquad
F_\ell=\frac{t^3(2\ell+t)}{D^2},\qquad
F_t=\frac{\ell^3(\ell+2t)}{D^2}.
```

This form avoids dividing by $\epsilon_c$ at a zero of the uniform
correlation. At $R=0$ the independent PBE spin-scaling partial can be
singular. The physical pair density is a squared norm. If the norm
vanishes, its variation is at least quadratic and its $2/3$ power
has zero first variation. The code uses this composite limit at exactly
zero. It keeps every positive ratio, including values below $10^{-12}$.
The density screen $n>10^{-10}$ is shared with the energy driver.
Derivatives refer to a fixed selected set of points. Numerical energy
differences can pick up small screening changes when points cross it.

### Pair density, grid and AO motion

For core and active densities $n_c,n_a$, let
$B_{I,pq}=\langle I |a_{q\beta}a_{p\alpha}|C\rangle$ on the active
space. At each point, with $v_{pq}=\varphi_p\varphi_q$,

```math
\Pi = \tfrac14 n_c^2+\tfrac12 n_c n_a+\|Bv\|^2 .
```

Symmetrizing $B$ in $p,q$ and retaining the triangular factor of a
thin QR when useful reduces storage. This sum of squares avoids
spurious negative values near pair nodes. The energy check uses the
original driver's independent two-particle density contraction.

For the scaled energy density $e$, the derivatives at fixed $\Pi$ or $n$
are $v_n=e_n-2R e_R/n$ and $v_\Pi=4e_R/n^2$. The gradient term is
$2e_\sigma \nabla n\cdot d\nabla n$. [The grid integration](../electrolites/_ct_grid.py)
forms the active one- and two-body potentials, the unrestricted
coefficient of MO changes and three explicit contributions to the
nuclear derivative.

- `grid_basis` moves AO centers at fixed points. The GGA needs second
  spatial derivatives of the basis functions.
- `grid_motion` moves each point with its owning atom and has the
  opposite sign to the sum of the AO-center motions for that point.
- `grid_weight` contracts the **unweighted** local energy with the
  derivative of the atom partition. It is independent of the first
  two terms.

### CI and orbital relaxation

Write $H$ for the ordinary active-space CI Hamiltonian. Diagonalize it
in the $S=M_S$ subspace and match the weighted CI projector supplied
by CASSCF. If the target is $i$, the source operator $V$ consists
of the one-electron and Hartree terms, the grid potentials and any
exact-exchange operator. All terms carry the coefficients in the energy
table. A multiple of $H$ in $V$ has no off-diagonal matrix elements.

```math
|z_i\rangle=\sum_{j\ne i} |j\rangle
       \frac{\langle j|V|i\rangle}{E_i-E_j},
\qquad dE_{\rm CI}=2\langle z_i|dH|i\rangle .
```

This contribution includes mixing **within** an equally weighted
average, even though such mixing does not affect the orbital objective.
A spin-dependent exchange source is projected onto the same spin
sector before the reduced resolvent is applied.

For the orbital objective $L=\sum_i p_i E_i$, the CI projector
derivative instead contains $2(p_i-p_j)/(E_i-E_j)$. The exact reduced
Hessian and solution of $L_{\kappa\kappa} Z=-E_\kappa$ are shared with
[the CASSCF response used for DCD-CAS(2)](M5_DCDCAS_GRADIENTS.md).
The orbital field includes the explicit MO dependence of the grid.
The relaxed overlap coefficient is $-\mathrm{sym}(W)/2$ for the
total coefficient $W$ of $C\mapsto C(I+dK)$ before antisymmetrization.
In the input MO basis `one`, `two` and `overlap` are the coefficients
of $dh$, $d(pq|rs)$ and $dS$, including signs and all prefactors.
`gradient()` contracts them against analytic integral derivatives and
adds the three explicit grid terms and nuclear repulsion once.
No displaced energies, contours or finite fields enter this calculation.

## Numerical validation

The [geometry driver](../benchmarks/ct_mcpdft_gradient.py) uses the
original energy implementation at displaced geometries. It reoptimizes
both orbitals and CI each time, including a second solve with orbital
convergence target $10^{-11}$. Starting orbitals only follow the chosen
branch. Centered derivatives $D(h)$ and $D(h/2)$ are extrapolated as
$(4D(h/2)-D(h))/3$. Energy derivatives in this section are in Eh/bohr
unless otherwise noted.

### Independent scalar and real-spin limits

A [70-decimal-place scalar calculation](../benchmarks/ct_mcpdft_partials.py)
uses the complex spin sum and the conventional PBE $A$ without any of the
production derivative algebra. It checks exchange and correlation
separately for 12 input triples, including $R=1\pm10^{-12}$, $R=1$,
$10^{-24}$ and $10$, as well as $\sigma=0$. For values and partials
the largest absolute discrepancy divided by
$\max(1,|\text{reference}|)$ was $3.32\times10^{-15}$ on CPU and
$2.81\times10^{-15}$ on A100.

Where $R\leq1$, PySCF's ordinary translated analytic gradients can
serve as a separate implementation. The H₂ and H₂⁺ tests use one active
orbital in 6-31G, at 1.6 and 2.1 bohr respectively. CH₂ is a triplet
CAS(2,2) in STO-3G. The following are maximum absolute discrepancies
over all components on PySCF grid level 1.

| Case | ctLDA vs tLDA,VWN | ctPBE vs tPBE |
|---|---:|---:|
| H₂, $R=1$ | 5.21e−12 | 5.07e−12 |
| H₂⁺, $R=0$ | 7.21e−12 | 4.34e−10 |
| CH₂, triplet | 1.29e−9 | 2.92e−9 |

### Reoptimized molecule checks

For the table each case includes **every** Cartesian component on
grid level 1. Each LiH singlet calculation uses 6-31G at 4.4 bohr.
The other molecules use STO-3G. LiH, NH₂, BeH₂⁺, singlet CH₂ and
H₄ include ctLDA, ctPBE and all three ctPBE0 conventions. The last
two rows include ctPBE and spin-free ctPBE0. H₄ uses a complete CAS,
isolating the effect of CI relaxation without orbital response.

| Case | CAS | $h=.002$ | $h=.001$ | Extrapolated |
|---|---|---:|---:|---:|
| LiH, single state | (2,2) | 1.01e−8 | 2.79e−9 | 4.86e−10 |
| LiH, both roots of a two-singlet average | (2,2) | 6.52e−9 | 1.64e−9 | 5.92e−10 |
| LiH, both roots with weights 0.7 and 0.3 | (2,2) | 1.34e−7 | 3.62e−8 | 3.85e−9 |
| NH₂, doublet | (3,3) | 5.12e−7 | 1.28e−7 | 6.16e−11 |
| BeH₂⁺, doublet | (3,3) | 1.87e−5 | 4.68e−6 | 2.04e−9 |
| CH₂, singlet | (2,2) | 4.80e−7 | 1.21e−7 | 1.15e−9 |
| H₄, singlet | (4,4) | 7.35e−7 | 1.84e−7 | 2.66e−12 |
| CH₂, triplet | (2,2) | 4.85e−7 | 1.22e−7 | 5.81e−11 |
| H₂O, both roots of a two-singlet average | (4,3) | 2.17e−6 | 5.42e−7 | 8.77e−11 |

LiH with fixed weights 0.7 and 0.3 is particularly sensitive to the
reference residual. The second root's ctPBE $z$ derivative differed
from extrapolated energy differences by $2.88\times10^{-7}$ with
the first solve alone. Tightening the displaced calculations reduced
that discrepancy to $2.15\times10^{-9}$. For an independent test
of the labeling, reversing the order of equally weighted water CI
vectors, inverting their signs and rotating the inactive, active
and virtual subspaces separately preserves the corresponding energy,
gradient and relaxed AO density to within $2\times10^{-10}$.

### Resolving grid and wave-function terms

At constant MO coefficients and CI amplitudes, three independent
finite perturbations change only the AO centers, the position of
each atom's points or the partition weights. For the hydrogen in the
two-root LiH average, ctPBE at grid level 1 gives

| Singlet | Basis | Motion | Weight |
|---|---:|---:|---:|
| Lower | 0.05133239 | 0.07200953 | −0.07200750 |
| Upper | 0.01737931 | 0.04660526 | −0.04660415 |

Point and weight terms nearly cancel. The isolated variations at
$2\times10^{-4}$ and $10^{-4}$ bohr check each term to within
$4\times10^{-12}$ after extrapolation. Changing the partition
between original Becke and Stratmann and independently using
Treutler radii, Becke radii or no radii adjustment gives six different
single-state LiH slopes. The largest discrepancy from the corresponding
reoptimized energy differences is $5.6\times10^{-11}$.

The uniform-field check adds $-tz$ to the electronic one-body operator
and $t\sum_A Z_A R_{Az}$ to the energy. At $t=0$ this derivative equals
the total dipole in $e\,a_0$. For NH₂ the ctPBE result 0.688322708 agrees
with extrapolation at $2\times10^{-4}$ and $10^{-4}$ a.u. within
$2.0\times10^{-10}$. The two LiH singlets give −2.08911930 and
2.48610616, with differences below $1.9\times10^{-8}$.

A separate test changes the AO one-electron Hamiltonian, the full
permutation-symmetric ERI tensor and the AO overlap along three
random directions, one at a time. The basis functions at grid points
stay fixed. The reference is reoptimized for each change. For a
metric change the starting orbitals are reorthonormalized in the new
metric. The table gives the maximum error of the three extrapolated
slopes for ctPBE and spin-resolved exchange ctPBE0 together, with
steps of $2\times10^{-4}$ and $10^{-4}$ and random seed 394.

| System | $dh$ | $d(pq\vert rs)$ | $dS$ |
|---|---:|---:|---:|
| H₄ | 9.54e−12 | 1.68e−11 | 1.43e−11 |
| NH₂ | 3.10e−10 | 3.78e−11 | 3.24e−10 |
| LiH, both singlets | 1.56e−9 | 7.51e−9 | 1.74e−8 |

### ORCA 7.0.0 energy scans

The [independent scans](../benchmarks/ct_mcpdft_gradient_orca.py) use
TRAH with conventional integrals, no frozen core, and a new CASSCF
optimization at every point. [The archive](../benchmarks/data/ct_mcpdft_gradient_orca7.json)
includes the central inputs, five energies per scan and the final
orbital gradient norms. For LiH the displaced inputs change the hydrogen's
$z$ coordinate by $\pm0.02$ and $\pm0.01$ bohr. The ct energies come
from `MCPDFT STATES FOR BLOCK`. In these jobs `FINAL SINGLE POINT ENERGY`
is the CASSCF energy, including for state averages. For example, in
the single-root ctPBE scan at 4.4 bohr the reported root is
−8.0158127407 Eh and the final single-point line gives −7.975370980003 Eh.

In the table, $\Delta$ is Electrolites **minus** ORCA. All six
LiH CAS(2,2)/6-31G scans agree on the central CASSCF energy within
$1.24\times10^{-11}$ Eh. The first column of differences gives the
central ct energy in microhartree. The slopes use PySCF grid level 6
on this side and the indicated ORCA grid on the other side.

| LiH model | ORCA grid | $\Delta E$ (μEh) | Analytic slope | $\Delta$ vs $D(.02)$ | $\Delta$ vs $D(.01)$ | $\Delta$ vs extrapolated |
|---|---|---:|---:|---:|---:|---:|
| ctLDA | DefGrid3 | −0.199 | 0.0279026191 | −3.35e−6 | −4.14e−6 | −4.40e−6 |
| ctPBE | DefGrid3 | −4.267 | 0.0272124855 | −3.06e−6 | −3.86e−6 | −4.13e−6 |
| ctLDA | RefGrid | +0.026 | 0.0279026191 | +1.01e−6 | +2.99e−7 | +6.08e−8 |
| ctPBE | RefGrid | −4.143 | 0.0272124855 | +1.05e−6 | +3.06e−7 | +5.72e−8 |
| ctPBE0, spin-free | RefGrid | −3.077 | 0.0358874682 | +9.93e−7 | +2.78e−7 | +3.99e−8 |
| ctPBE, average root 0 | RefGrid | −4.159 | 0.0233236860 | +4.71e−7 | +1.86e−7 | +9.10e−8 |
| ctPBE, average root 1 | RefGrid | −3.989 | −0.0167179147 | −3.87e−7 | −9.70e−9 | +1.16e−7 |

Changing the [ORCA numerical integration](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/numericalintegration.html)
from DefGrid3 to RefGrid increases the central point count from
23,767 to 147,267. For both ctLDA and ctPBE this change reduces
the extrapolated derivative difference by about a factor of 72.
The upper singlet's analytic slope changes by $1.06\times10^{-7}$
when increasing the PySCF grid from level 6 to 7. Thus the remaining
slope differences are sensitive to the quadrature in both programs.

Four additional ctPBE scans use RefGrid. These bring the archive to
52 ORCA calculations including a smaller step for N₂. The largest
final TRAH macroiteration gradient norm in the archive is below
$10^{-9}$. For NH₂ the displaced coordinate is the $z$ coordinate of
the hydrogen at $(0,1.6,1.15)$ bohr, with N at the origin and the
other H at $(0,-1.6,1.1)$. For N₂ at 2.2 bohr the derivative is along
the bond, oriented either along $z$ or along $(0,0.6,0.8)$.

| ctPBE | Central $\Delta E$ (μEh) | Analytic slope | $\Delta$ vs $D(.02)$ | $\Delta$ vs $D(.01)$ | $\Delta$ vs extrapolated |
|---|---:|---:|---:|---:|---:|
| NH₂, CAS(3,3)/STO-3G | −11.539 | −0.0395536000 | +2.53e−9 | +1.50e−8 | +1.92e−8 |
| NH₂, CAS(5,5)/cc-pVDZ | −11.795 | −0.0079358311 | +4.79e−6 | +1.18e−6 | −1.77e−8 |
| N₂, CAS(6,6)/6-31G | −21.354 | 0.0723964486 | +2.88e−4 | +7.12e−5 | −8.43e−7 |
| N₂, same, tilted | −21.254 | 0.0723959729 | +2.87e−4 | +7.02e−5 | −1.86e−6 |

**NH₂ active pair.** The small NH₂ calculation has several CASSCF
stationary solutions. The solution used in the internal checks gives
−54.85232225153 Eh and active occupations (1.97598, 1, 0.02402).
The longer-bond branch gives −54.85305870158 Eh and occupations
(1.97443, 1, 0.02557), matching ORCA's −54.853058701506 Eh and
printed (1.9744, 1, 0.0256). Their ctPBE derivatives differ by
0.00138 Eh/bohr.

Projecting an optimized solution from the geometry with the hydrogen
`z` coordinates exchanged selected the longer bond in 29 of 35 repeats
at one to three threads. Five reached the shorter-bond solution and
one reached −54.84364249038 Eh. The diagonal active-space projector
in the symmetrically orthogonalized AO basis distinguishes them.
The two H 1s weights were (0.981, 0.007), (0.007, 0.981) and
(0.493, 0.507), respectively. All three met the convergence thresholds.

This distinction also affects the internal gradient regression.
At grid level 1 the largest absolute difference between the exchange
and spin-free ctPBE0 gradients is 0.000199970 Eh/bohr for the
shorter-bond solution, 0.000197409 for the longer bond, and
0.000029660 for the third solution. The last value reproduces an
intermittent failure even though the analytic derivatives passed
the finite differences. The [internal benchmark](../benchmarks/ct_mcpdft_gradient.py)
starts from the reflected [pair guess](../benchmarks/_ct_nh2.py) to select the shorter
bond. A separate regression starts near the third solution and checks
both its active populations and the smaller gradient difference. No
production orbital solver uses these geometry-specific guesses.

The [comparison script](../benchmarks/ct_mcpdft_gradient_orca.py)
now orthogonalizes a rounded PySCF initial guess for the longer bond.
It fully reoptimizes the orbitals and CI at every geometry and requires
weights above 0.9 on H1 and below 0.1 on H2. The check uses no target
energy. Two passes at each of one through four threads reproduced
all five reference points within 8.1e−11 Eh. Reflecting the initial
orbitals selects the wrong bond and must fail the check.

**N₂ orientation.** With steps of 0.01 and 0.005 bohr the axial
extrapolation changes the last N₂ axial discrepancy to −8.31e−7.
Rotating the bond changes the ORCA extrapolated slope by +5.41e−7,
and its central CASSCF energy by only $10^{-12}$ Eh. The number of
ORCA points changes from 153,224 to 153,348. The rotation changes
the analytic slope by −4.76e−7 on PySCF grid level 6 and +1.89e−8
on level 7. The finite angular quadratures thus resolve orientation
differently. The measured orientation dependence and step-size checks
do not uniquely apportion the residual between codes.

### Sensitivity to published constants

The much more persistent ctPBE **energy** difference has a separate
control. The PBE exchange coefficient in the energy implementation is
$\mu=\beta\pi^2/3$ with $\beta=0.06672455060314922$. The optional
`--constants` calculation uses, sequentially,

1. $\mu=0.21951$ for exchange,
2. $\beta=0.066725$ for correlation,
3. the original PW92 $A$ values $(0.031091,0.015545,0.016887)$ in
   place of $(0.0310907,0.01554535,0.0168869)$.

These are the printed values from [Perdew, Burke and Ernzerhof,
Eqs. (4), (6), (12)–(14)](https://doi.org/10.1103/PhysRevLett.77.3865)
and [Perdew and Wang, Table I](https://doi.org/10.1103/PhysRevB.45.13244).
The control holds $\gamma=(1-\log 2)/\pi^2$ fixed. It rescales
$\sigma$ independently in exchange and correlation to substitute the
first two coefficients. For the third step it evaluates the correlation
integrand with the alternate uniform-gas prefactors. Orbitals,
densities and grids stay identical. There is no fitting. This test
changes only the benchmark integrals. The production ct energy
and gradient both retain their original parameters.

For LiH ctPBE the sequential energy changes are +4.270, +0.328 and
−0.443 μEh. The changes to the slope from finite differences of these
three corrections are −4.76e−8, −1.53e−8 and +3.77e−8 Eh/bohr. The
total change is much smaller than the grid effect in the DefGrid3
scan. The following central energy differences are in μEh, with the
same constants applied to every case.

| Case | Standard | After all three substitutions |
|---|---:|---:|
| LiH ctPBE | −4.143 | +0.012 |
| LiH ctPBE0, spin-free | −3.077 | +0.011 |
| NH₂ ctPBE, STO-3G | −11.539 | +0.017 |
| NH₂ ctPBE, cc-pVDZ | −11.795 | +0.015 |
| N₂ ctPBE, axial | −21.354 | +0.161 |
| N₂ ctPBE, tilted | −21.254 | +0.261 |
| H₂ ctPBE, earlier archive | −1.398 | −0.098 |
| N₂ ctPBE, earlier archive | −21.113 | +0.613 |
| O₂ ctPBE, earlier archive | −26.479 | −0.681 |
| C₂H₄ ctPBE, three roots, earlier archive | −19.260 to −18.980 | −0.139 to +0.026 |

The last four rows reuse [the earlier ORCA data](../benchmarks/data/cas_srdft_orca7.json)
and its CASSCF starting procedure. The agreement across molecules is
consistent with differences in parameter precision accounting for most
of the energy offset. Black-box energies cannot identify which constants
are in ORCA or establish a defect in either code. These comparisons are
for state energies. They do not address the distinct linearized
CI-ctPBE Hamiltonian discrepancy.

## Execution and scope

The tested stack is PySCF 2.13.0 with NumPy, and optionally CuPy
14.0.1 and GPU4PySCF 1.8.1 on a Perlmutter A100. The scalar validation
uses mpmath 1.3.0. Pass a **host** CASSCF reference and PySCF grids
even for `device='gpu'`. CAS spin projection, dense CI diagonalization,
transition densities, orbital integral generation, point construction,
Becke weight derivatives and derivative integral generation run on
the host. The CUDA path evaluates AO values and spatial derivatives
through GPU4PySCF. The on-top contractions, scalar partials, grid
fields, orbital Hessian and eigensolve, ERI back-transform and
integral derivative contractions run on device. A GPU request never
switches to a CPU derivative. A response stores the six tensor
coefficients on its selected backend. The public `gradient`,
`make_rdm1` and `dipole` methods return NumPy arrays.

Six GPU tests inspect the AO blocks, Hessian and back-transform
arrays and compare every tensor, total energy, dipole and gradient
against the host. Their largest gradient discrepancy is below
$10^{-14}$ Eh/bohr. Two larger ctPBE tests check atom 1 along $z$
against displaced host energies. With grid level 4 their A100
derivative discrepancies after extrapolation are $4.38\times10^{-12}$
Eh/bohr for N₂ CAS(6,6)/6-31G and $8.12\times10^{-11}$ Eh/bohr for
NH₂ CAS(5,5)/cc-pVDZ. The level 1 direct CPU–A100 comparisons gave
$1.05\times10^{-14}$ and $2.45\times10^{-15}$ Eh/bohr respectively.

- Use real restricted molecular CASSCF with a complete MO basis and
  conventional all-electron integrals or a [common Coulomb fit](M4_CT_MCPDFT_DF.md)
  supplied as `density_fit=mc.with_df`. The reference must be converged
  without frozen orbitals, symmetry constraints on orbital rotations,
  ECP, solvent or X2C. Use a single spin sector
  $S=M_S\geq0$. Mixing CI solvers or spin sectors is unsupported.
  Complex translation concerns the effective spin densities only.
- The differentiated quantity is one post-CASSCF state energy. CASCI,
  variational short-range DFT, the real clipped translation and
  [linearized CI-ct functionals](M4_CI_CT_MCPDFT.md) have different response equations.
  State-average weights are constant. There is no derivative of a
  geometry-dependent weight or of a degenerate cluster.
- `gap_tol` defaults to $10^{-6}$ Eh for the target state and for
  pairs with unequal weights. The weighted reference projector and
  orbital residual must pass `stationarity_tol` (default $10^{-6}$).
  The reconstructed reference energy must agree with CASSCF within
  $10^{-8}$ Eh. Inspect `diagnostics` and tighten the input CASSCF
  well beyond these acceptance tolerances for precise derivatives.
  The default minimum absolute orbital curvature is $10^{-8}$ Eh.
  An isolated stationary solution can be a saddle. Inspect
  `negative_curvatures` and verify the active orbitals and states
  along a path. This routine performs no branch selection between
  geometries.
- The implementation stores dense integrals, the CAS eigenbasis and
  reduced orbital Hessian. The default `max_det=400` counts
  $\binom{n_a}{N_\alpha}\binom{n_a}{N_\beta}$ before spin projection.
  The memory estimate is checked against `mc.max_memory`, in MB.
  It is an estimate for in-core arrays and excludes integral library
  workspaces, allocator caches and parts of the host quadrature.
- `grids=None` uses PySCF level 4. Use the same molecule instance
  for any supplied `Grids` object. The original Becke and Stratmann
  partitions are supported with Treutler, Becke or no radii adjustment.
  A built grid must match the regenerated atom-centered quadrature.
  Arbitrary points, density-truncated grids and edited weights have
  no supported derivative. `block_size` defaults to 8192 grid points.
  Check grid convergence separately from CASSCF convergence.

## Reproduction

Run from the project root. The archive comparison requires no ORCA
installation. The last two commands regenerate the 52 single points
in a new scratch directory and overwrite the compact JSON only after
checking the input decks, version, termination, CASSCF convergence,
grid and root records.

```bash
python -m pytest -q tests/test_ct_mcpdft_gradient.py tests/test_ct_mcpdft_gradient_gpu.py
python -m pytest -q tests/test_dcdcas.py tests/test_dcdcas_gradient*.py tests/test_cas_srdft.py
python -m benchmarks.ct_mcpdft_partials
python -m benchmarks.ct_mcpdft_partials --gpu
python -m benchmarks.ct_mcpdft_gradient --real-limit
python -m benchmarks.ct_mcpdft_gradient --cases lih sa unequal nh2 beh ch2 h4 --models lda pbe pbe0 ex sf
python -m benchmarks.ct_mcpdft_gradient --cases water triplet --models pbe sf
python -m benchmarks.ct_mcpdft_gradient --cases sa nh2 h4 --models pbe ex --single-component --split --integrals
python -m benchmarks.ct_mcpdft_gradient --cases n2 nh2-large --models pbe --gpu --level 4 --single-component
python -m benchmarks.ct_mcpdft_gradient_orca --level 6
python -m benchmarks.ct_mcpdft_gradient_orca --gpu --level 6
python -m benchmarks.ct_mcpdft_gradient_orca --constants --level 6
python -m benchmarks.ct_mcpdft_gradient_orca --run "$SCRATCH/ct-scans"
python -m benchmarks.ct_mcpdft_gradient_orca --collect "$SCRATCH/ct-scans"
```
