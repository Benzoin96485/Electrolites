# Analytic nuclear gradients of DCD-CAS(2)

The derivative is for an **isolated dressed root** with its requested
finite-order bias correction. `root=0` is the default. Indices follow
the zero-based order before the bias is applied. The reference must
optimize the lowest CAS root or a fixed-weight average of the lowest
CAS roots of the same spin. A selected DCD state need not be in that
average. Its derivative includes orbital and CI response to the
reference stationarity equations.

```python
from pyscf import fci, gto, mcscf, scf
from electrolites.dcdcas_grad import response, gradient

mol = gto.M(atom='Li 0 0 0; H 0 0 4.4', unit='Bohr', basis='6-31g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
mc = mcscf.CASSCF(mf, 2, 2)
mc.fcisolver = fci.direct_spin0.FCI(mol)
mc.state_average_([.5, .5])     # omit for a single-state reference
mc.conv_tol = 1.e-12
mc.conv_tol_grad = 1.e-9
mc.ah_lindep = 1.e-21
mc.ah_conv_tol = 1.e-18
mc.ah_start_tol = 1.e-7
mc.fcisolver.conv_tol = 1.e-16
mc.fcisolver.lindep = 1.e-26
mc.fcisolver.conv_tol_residual = 1.e-13
mc.kernel()

r = response(mc, order=2, device='cpu')
r.e_tot                         # Eh
r.gradient()                    # Eh/bohr
r.gradient(atmlst=[1])          # just the hydrogen
r.make_rdm1(ao_repr=True)       # relaxed spin-summed density
r.dipole(origin=(0., 0., 0.))   # e bohr, origin in bohr
r.diagnostics                   # conditioning and residuals

g = gradient(mc, device='gpu')   # shortcut, default order=1

excited = response(mc, root=1, order=2)
gap_gradient = excited.gradient() - r.gradient()
print(excited.diagnostics["bias_ratio_bound"])
```

For a density-fitted calculation replace the Hartree–Fock line above by
`mf = scf.RHF(mol).density_fit(auxbasis='weigend').run(conv_tol=1.e-13)`.
Use the resulting DF-CASSCF object and explicitly pass its fit through
the response.

```python
r = response(mc, root=1, order=2, density_fit=mc.with_df)
g = r.gradient()
parts = r.df_terms(atmlst=[1])
print(parts["auxiliary"] + parts["metric"])
```

The CPU energy solver [dcdcas2](M5_DCDCAS.md) supplies the dressed
eigenpairs. Its original `make_rdm1(spin)` still gives the zeroth-order
remixed CAS density. The relaxed density above is the derivative of the
**total** energy with respect to a one-electron perturbation, including
the response of all denominators. Its occupations need not be those of a
wavefunction expectation.

In the canonical MO basis `r.mo_coeff`, the arrays `r.one`, `r.two` and
`r.overlap` multiply the one-electron, chemists' ERI and overlap derivatives
respectively. They include all signs and factors, including the ERI
factor of one half. For an arbitrary fixed-AO one-electron operator `O`,
contract `r.make_rdm1(ao_repr=True)` with `O`. Under a translation of
the dipole origin by $a$, the reported total dipole shifts by $-Qa$
for molecular charge $Q$.

## Equations and sources

[Pathak, Lang and Neese, JCP 147, 234109 (2017)](https://doi.org/10.1063/1.5017942)
define the outer Hamiltonian and first-order interacting space in
Eqs. (12)–(16), the bias series in Eqs. (22)–(24) and the common
closed-shell MP2 contribution in Eq. (33). [Lang and Neese, JCP 150,
104104 (2019)](https://doi.org/10.1063/1.5085203), Eqs. (2)–(6),
repeat the scalar model before adding spin operators. See also
[ORCA 7, §3.24](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/dcdcas2.html),
Eqs. (3.188)–(3.192). The following derivatives are obtained directly
from those scalar energy definitions. They do not use a magnetic property
operator.

### Dressed eigenvector and denominator response

Use a fixed spin-adapted basis for the whole CAS and write $A$ for the
bare CAS energy matrix (including the common core and nuclear energy).
Let $E_0$ be its lowest eigenvalue, $D=H_\mathrm{Dyall}-E_0$ in the
uncontracted first-order space and $V$ the coupling from the CAS to that
space. With $R=D^{-1}$, set

```math
B_k=V^T R^{k+1} V,\qquad
H=A-B_0,\qquad Hu=\lambda u,\qquad
\Delta=u^T A u-E_0 .
```

For bias order $m$, the differentiated energy is
$E=\lambda-\sum_{k=1}^m\Delta^k b_k$, where $b_k=u^T B_k u$.
With `difference_dedicated=True` the double-core to double-virtual
class contributes the common positive MP2 sum to $B_0$ only. Its
derivative survives in an absolute energy even though that shift cancels
from excitation energies. Setting `difference_dedicated=False` includes
the class in all moments using its active-space denominators.

Define $w=\sum_{k=1}^m k\Delta^{k-1} b_k$. The component of the
bias derivative along $du$ is included by solving in the complement of
the normalized selected eigenvector,

```math
z=(\lambda I-H)^+_\perp
  \left[-\sum_{k=1}^m\Delta^k B_k u-w(A-E_0)u\right] .
```

For a selected root $r$, the reduced inverse is the sum of the
projectors $u_j u_j^T/(\lambda_r-\lambda_j)$ over **both** lower
and higher roots $j\ne r$. We check the projected equation and
$u_r^T z=0$. The lowest bare energy $E_0$ stays fixed as the choice of
reference across the whole spin block. Its differential is always that
of the lowest bare CAS eigenvalue. The energy solver keeps only the
products $B_k u_r$ needed for the requested response. Changing
`response_root` in `dcdcas2` leaves its energies and state indices intact.

The resulting first variation is

```math
dE=(u u^T + u z^T+z u^T):dH
     - w (u^T dA\,u-dE_0)
     -\sum_{k=1}^m\Delta^k u^T dB_k\,u .
```

This requires only $V u$ and $V z$ in each external channel. The code
reconstructs every selected-root moment independently and checks it
against the all-root energy solver. In each inverse power it inserts

```math
d(R^{k+1})=-\sum_{\ell=0}^k
 R^{\ell+1}(dD)R^{k-\ell+1}.
```

The derivative $dD$ includes the active-sector Hamiltonian, the full
virtual and inactive Fock blocks for every particle and hole, and the
derivative of $-E_0$. Off-diagonal insertions matter even in canonical
orbitals. Exact degeneracies *within* these blocks and degenerate
excited Dyall poles require no division by eigenvalue differences.
The two coupling derivatives and the insertions are accumulated in
[the pole adjoint](../electrolites/_dcdcas_poles.py). The common
closed-shell energy in $H_\mathrm{Dyall}$ and $E_0$ cancels in $D$.

### Orbital stationarity and the CI projector

Let $p_i$ be the CASSCF weights, extended by zeros, and $e_i$ the
spin-pure CAS energies. At fixed orbitals, the variation of the weighted
projector is determined by the transitions between differently weighted
roots. With real symmetric operators, the coefficients and orbital
transition gradients used in the reduced CASSCF Hessian are

```math
c_{ij}=2\frac{p_i-p_j}{e_i-e_j},\qquad
T_{ij}=\partial_\kappa \langle i|A|j\rangle,\qquad i<j .
```

Equal weights give zero and require no gap. For the orbital coordinates
$\kappa$ between inactive, active and virtual spaces, elimination of the
CI variables adds $\sum c_{ij} T_{ij} T_{ij}^T$ to the fixed-CI orbital
Hessian. The derivative of the common Fock density in the DCD energy
uses the same projector response. If $X=\partial E/\partial F$,
the transition perturbation is
$\langle i|J(X)-K(X)/2|j\rangle$ on the active space.

For `nfrozen>0` only the DCD step freezes orbitals. The CASSCF still
optimizes the full inactive space. Between a frozen orbital $i$ and
a correlated inactive orbital $p$ the additional rotation is
$dF_{pi}/(\epsilon_i-\epsilon_p)$. This term contributes to $X$ and
therefore to its CI response. The code checks that these are separated
canonical subspaces. Rotations that mix frozen and correlated core change
the model.

Write $L$ for the weighted CASSCF energy and $E_\kappa$ for the
orbital derivative of the target with the CI response included. One
adjoint equation $L_{\kappa\kappa}Z=-E_\kappa$ yields the relaxed
integral coefficients through $E_x+Z^T L_{\kappa x}$. The contractions
are implemented in [dcdcas_grad.py](../electrolites/dcdcas_grad.py).
For real orthonormal orbitals the remaining metric response follows
from the symmetric part of $C^T S\,dC=-\tfrac12 C^T dS C+\kappa$.
With $W$ the coefficient of an unrestricted MO-column change in the
Lagrangian, the overlap coefficient is $-\mathrm{sym}(W)/2$. Nuclear
gradients contract these relaxed densities with PySCF's analytic core,
overlap and ERI derivatives and add nuclear repulsion once. No finite
differences enter the implementation.

## Numerical checks

All numbers below use real double precision. For two centered differences
$D(h)$ and $D(h/2)$, the last column uses $(4D(h/2)-D(h))/3$. Each
displaced calculation reoptimizes the reference. A previous orbital
guess follows the same state. It is not a constraint on the optimized
coefficients.

### Independent determinant calculation

[The H₄ check](../benchmarks/dcdcas_gradient.py) uses all 36
determinants at $M_S=0$ in STO-3G. It builds three singlet functions of
CAS(2,2) explicitly, constructs full determinant matrices of $H$ and
$H_\mathrm{Dyall}$ and solves the projected linear systems directly.
With one core and one virtual, the 32 determinants outside the CAS
span the entire outer space. The common-shift variant removes the
double-core to double-virtual sector and adds its common MP2 energy.
At both settings of `difference_dedicated` the absolute difference in
the unperturbed order-two energy is below $2.3\times 10^{-15}$ Eh.

Random symmetric perturbations independently probe the three relaxed
integral coefficients. The overlap perturbation changes orthonormality
without moving the nuclei. The following absolute derivative differences
are maxima over both treatments of the double-core class.

| Perturbation | $h=2\times10^{-4}$ | $h=10^{-4}$ | Extrapolated |
|---|---:|---:|---:|
| One-electron integrals | 4.12e−7 | 1.02e−7 | 1.64e−9 |
| Two-electron integrals | 3.24e−5 | 8.14e−6 | 6.62e−8 |
| Overlap | 1.04e−7 | 2.51e−8 | 1.10e−9 |

### Complete geometric derivatives

Largest absolute error over **all** Cartesian components in Eh/bohr.
The order is two. CH₂ freezes one core orbital only in the correlation
step. BeH₂⁺ uses the full denominator treatment of the double-core class.

| System | CAS | $h=0.002$ bohr | $h=0.001$ bohr | Extrapolated |
|---|---|---:|---:|---:|
| LiH/6-31G, two equally weighted singlets | (2,2) | 4.17e−9 | 5.35e−9 | 8.51e−9 |
| CH₂/STO-3G, singlet | (2,2) | 4.73e−7 | 1.15e−7 | 1.01e−8 |
| BeH₂⁺/STO-3G, doublet | (3,3) | 1.90e−6 | 4.73e−7 | 3.01e−9 |
| NH₂/STO-3G, doublet | (3,3) | 5.26e−7 | 1.32e−7 | 1.84e−10 |

Finite-difference noise matters here. In LiH, keeping the default
Davidson linear-dependence threshold while tightening only the CASSCF
orbital test left CAS coefficients with enough error to produce
$10^{-6}$ Eh/bohr differences at 0.001 bohr. The example sets both
the CI residual tolerance and the subspace threshold. A CASSCF
convergence flag by itself is insufficient.

### Water orbital solutions

One distorted H₂O/STO-3G geometry in the benchmark has several
stationary CAS(4,3) references. Each freezes one core in DCD only.
The orbital curvatures refer to the reduced CASSCF Hessian after
CI relaxation. These are unrelated to vibrational frequencies.
The last column is again the maximum error over nine components
using 0.002 and 0.001 bohr steps followed by extrapolation.
The figures use one host thread and the GPU derivative.

| Case | DCD energy (Eh) | Negative curvatures | Smallest absolute curvature (Eh) | $\lVert Z\rVert_2$ | Error (Eh/bohr) |
|---|---:|---:|---:|---:|---:|
| `water`, two equal singlets | −75.0035615667 | 0 | 0.07433 | 0.02785 | 2.98e−10 |
| `water-min`, single singlet | −75.0040553028 | 0 | 0.001413 | 2.770 | 2.47e−10 |
| `water-saddle`, single singlet | −74.9923028643 | 3 | 0.001291 | 1.548 | 3.19e−8 |

Starting from RHF orbitals 3, 5 and 6 (one-based) converges to the
saddle. A separate check perturbs every interspace orbital rotation
by $\pm10^{-5}$ radians, rediagonalizes the CAS and differences PySCF's
orbital gradients. It confirms the three negative eigenvalues and
reproduces the smallest absolute curvature within $10^{-8}$ Eh.
The gradient at this stationary solution is well defined, even though
the reference is unstable with respect to rotations.

For the soft minimum, changing the optimizer or thread count can
lead to a different stationary point. The benchmark includes rounded
starting orbitals to select that branch. They are reorthonormalized
before a fresh CASSCF solve. A second pass tightens the orbital
convergence target from $10^{-9}$ to $10^{-11}$ at **every** geometry.
No such starting coefficients or optimization settings enter the
analytic derivative routines. With this initial guess the first pass
alone gives a maximum derivative discrepancy of $2.61\times10^{-8}$
Eh/bohr. Repeating the refined calculation on the CPU with one and two
threads gives discrepancies below $2.47\times10^{-10}$ Eh/bohr and
CPU–A100 differences below $1.45\times10^{-14}$ Eh/bohr.

In a separate run starting from RHF with PySCF's orbital optimizer
level shift set to 0.03, the unrefined single-state solution had a
stationarity residual of $1.48\times10^{-10}$. Its extrapolated
derivative differed by $1.31\times10^{-6}$ Eh/bohr. The second pass
reduced the residual to $5.81\times10^{-13}$ and the discrepancy to
$2.13\times10^{-10}$ Eh/bohr. Using the Newton optimizer for that pass
instead gave $2.16\times10^{-10}$ Eh/bohr. This convergence sensitivity
is expected when orbital relaxation has a large coefficient. A small
error $r$ in a reference equation can change a nonvariational target
energy to first order by $|Z^T r|$. Differencing divides such energy
errors by the displacement. No shift is applied to the DCD
denominators or the response Hessian.

### Relaxed dipoles

The same four models were reoptimized in a uniform perturbation with
one-electron term $-t z$ and nuclear term $t\sum_A Z_A R_{Az}$.
A derivative with respect to $t$ in this convention is the total
dipole. The calculations use the coordinate origin, field steps
$10^{-4}$ and $5\times 10^{-5}$ a.u., and two-step extrapolation.
Moving the origin for BeH₂⁺ also tests the sign of the net charge.

| System | $\mu_z$ ($e\,a_0$) | Absolute extrapolated error |
|---|---:|---:|
| LiH, equally weighted reference | −2.61573745 | 1.30e−7 |
| CH₂ | 0.55289383 | 6.70e−8 |
| BeH₂⁺ | −0.75066357 | 9.38e−9 |
| NH₂ | 0.67415635 | 1.05e−10 |

### ORCA 7.0.0

[The archived scans](../benchmarks/data/dcdcas_gradient_orca7.json)
are 15 independent calculations of LiH/6-31G at $4.4$ bohr and four
displacements. All electrons are correlated. ORCA and PySCF optimize
their CASSCF orbitals separately. The three scans use a single
singlet, two equally weighted singlets, and the same two singlets
with `DiffDed false`. Each run prints the dressed energies and separate
order-one and order-two tables. Across the nine models the largest
center-energy discrepancy is $2.93\times10^{-10}$ Eh. The error
bound from rounding the nine-decimal corrected energies alone is
$7.5\times10^{-8}$ Eh/bohr on the extrapolated derivative.

| Scan | Analytic order-two $dE/dR$ | Largest extrapolated discrepancy over orders 0, 1 and 2 |
|---|---:|---:|
| Single singlet | 0.0240869922 | 2.46e−8 |
| Two singlets | 0.0276418978 | 3.95e−8 |
| Two singlets, full denominators | 0.0276418979 | 3.96e−8 |

In the two-state default scan the uncorrected derivative is
0.0276476114 Eh/bohr. Omitting the bias derivative thus changes
this result by $5.71\times10^{-6}$ Eh/bohr.

**Which ORCA energy to differentiate.** At 4.4 bohr, the two dressed
roots of the equal-weight calculation are −7.9659343182 and
−7.8830060028 Eh. Their average is −7.9244701605 Eh and the printed
`FINAL SINGLE POINT ENERGY` is −7.924470160519 Eh. The corrected
ground root in the order-two table is −7.965937550 Eh. For every
point the final line agrees with the mean of the requested **uncorrected**
roots within the printed precision. In the single-state scan it follows
the uncorrected ground energy. This behavior is consistent with the
state-averaged reporting convention. The comparison uses root zero
from each corresponding energy table. It makes no claim about the
internal gradient implementation of ORCA.

### Excited roots and state identity

`root` always denotes an adiabatic eigenstate of the dressed Hamiltonian.
The denominator reference, CASSCF weights and selected DCD column are
independent choices. The dressed isolation test considers every other
root of the spin block. `diagnostics["corrected_gap"]` records the nearest
distance after applying the bias, which does not enter the eigenvector
response. Degenerate spectator roots are allowed when they have the same
reference weight. For example, Be/STO-3G CAS(2,4) has a unique lowest
singlet, a triply degenerate first excited singlet term and an isolated
highest singlet. Both ends of the triplet of spatial roots are rejected
while the two isolated roots have zero atomic force.

To prevent a scan from silently changing state character, supply an
anchor from the last accepted point in the same Cartesian frame.

```python
previous = response(mc, root=1, order=2)
current = response(next_mc, root=1, order=2, anchor=previous.anchor)
print(current.diagnostics["anchor_overlap"])
```

For each spin we take all occupied minors of the cross-geometry orbital
overlap, including every inactive orbital. The two matrices of determinants
contract the previous CAS vector against every new dressed vector.
`previous.anchor.overlaps(dcdcas2(next_mc))` returns these signed overlaps
in the selected spin sector. The requested root must have absolute overlap
at least `min_overlap` (0.7) and beat all competitors by `min_margin`
(0.05). The check uses remixed CAS states and ignores global signs. It
can reject a genuine rapid physical change as well as a root switch.
Use aligned geometries, a fixed atom sequence and small steps. A check
never changes the root index or hides a singular spectral gap.

The bias ratio bound can exceed one for high roots. For LiH with the
two-root reference above, root 2 has a bound of 1.971. At order 2
its energy is −7.44142022 Eh. Continuing the polynomial to order 25
gives −9.19063620 Eh, even below the lowest dressed state. This is a
divergence diagnostic. `require_bias_bound=True` refuses a nonzero bias
order unless the sufficient convergence bound is below one. By default
the derivative is that of the requested finite polynomial. It makes no
convergence assumption. Lang and Neese's choice to restrict high-root
biases in a spin-dependent Hamiltonian (2019, p. 104104-3) is separate
from the scalar energy differentiated here.

The [three-state ORCA scans](../benchmarks/data/dcdcas_three_orca7.json)
add ten independent LiH/6-31G jobs at the same positions as the earlier
archive. For each nonzero printed root we compare three bias orders
and two treatments of the double-inactive to double-virtual class,
using the corresponding energy column. Over 18 excited-root comparisons
the maximum absolute deviations were 5.02e−10 Eh at the center and
4.45e−8 Eh/bohr against the extrapolated ORCA derivative.

| Averaged singlets | Root | Order-two derivative, dedicated | Full denominators |
| ---: | ---: | ---: | ---: |
| 2 | 1 | 0.0008187288 | 0.0008187278 |
| 3 | 1 | 0.0049053564 | 0.0049053566 |
| 3 | 2 | −0.0479144672 | −0.0479144917 |

Additional independent controls in the exact-integral model include

- The 36-determinant H₄ construction at order two for roots 1 and 2,
  both double-excitation treatments, and independent perturbations of
  the one-body operator, ERIs and overlap. With steps 1e−4 and 5e−5
  and tighter orbital convergence the largest extrapolated error
  was 3.81e−9. In full CAS(4,4) the root-1 gradient agrees with PySCF
  CASCI to 2.6e−15 Eh/bohr.
- The hydrogen $z$ displacement at 0.004 and 0.002 bohr and the dipole
  test above at order two. For CH₂ with one frozen core and root 1
  the extrapolated errors were 3.49e−9 Eh/bohr and 6.24e−10 $e a_0$.
  For BeH₂⁺ root 2 with full denominators they were 2.64e−9 Eh/bohr
  and 2.14e−8 $e a_0$. The refined orbital solve matters. At 0.002
  and 0.001 bohr without refinement, the first of these CH₂ errors
  was 1.08e−6 Eh/bohr.
- The odd singlet of planar CH₂ is alone in its reflection sector.
  Its dressed adjoint therefore vanishes even though its bias and
  orbital response are nonzero. The other excited singlet mixes
  with the lowest state and has a nonzero dressed adjoint.

### LiF near an avoided crossing

The two-singlet average in def2-SVP uses the
[previously archived orbitals](../benchmarks/data/dcdcas_orca7.json) to
initialize the active pair. Each center and each displaced geometry then
undergoes its own PySCF optimization. The weight is the squared overlap
of the bare and dressed lowest singlets. The table shows analytic
$dE/dR$ in Eh/bohr and the largest error over the three orders compared
with extrapolated total-energy differences at 0.004 and 0.002 bohr.

| $R$ (bohr) | Weight | No bias | Order 1 | Order 2 | Max error |
|---:|---:|---:|---:|---:|---:|
| 7.0 | 0.82391 | 0.023019999 | 0.023185830 | 0.023189538 | 1.20e−9 |
| 7.5 | 0.87020 | 0.015538646 | 0.015818793 | 0.015822618 | 1.80e−9 |
| 8.0 | 0.93070 | 0.009059237 | 0.009259194 | 0.009260299 | 1.28e−9 |

At 7.0 bohr the dressed-state adjoint has norm 0.02254 at order two.
The second-order term alone changes the derivative by
$3.71\times10^{-6}$ Eh/bohr. This case tests a sizable response of
a mixed state. In triplet CH₂ with two alpha electrons in two active
orbitals the CAS spin block has dimension one. The bias and dressed
adjoint vanish there. For the hydrogen $z$ component the extrapolated
derivative agrees within $1.7\times10^{-12}$ Eh/bohr.

On the excited LiF surface at 7.0 bohr, the bare-to-dressed weight
is 0.82391 and the order-zero through order-two bond derivatives are
0.00492052, 0.00449344 and 0.00445864 Eh/bohr. Across 7.0, 7.5 and
8.0 bohr the largest extrapolated root-1 error was 2.07e−9 Eh/bohr.

### Density fitting and motion of the auxiliary basis

The restricted DF-CASSCF reference, its canonical Fock matrix, all
perturber classes and the orbital Hessian use the same fitted Coulomb
integrals. Let $B_{P,ij}=(P|ij)$, $V_{PQ}=(P|Q)$ and $G=B^T V^+B$.
At fixed orbitals the explicit two-electron term is $T:G^x$, with
$T$ the relaxed coefficient `r.two` including the factor of one half.
For full rank, $Z=V^{-1}B$, $\Gamma=2ZT$, and
$\Lambda=\operatorname{sym}(\Gamma Z^T)$, giving

$$
T:G^x=\Gamma:B^x-\tfrac12\Lambda:V^x.
$$

`df_terms` separates the two moving primary functions in $B$, the
auxiliary function in $B$, and both auxiliary functions in $V$. These
three contributions are already included in `gradient`. Core, Pulay
and nuclear terms enter separately. See the
[PySCF DF-CASSCF gradient](https://pyscf.org/_modules/pyscf/df/grad/casscf.html)
and [auxiliary response routines](https://pyscf.org/_modules/pyscf/df/grad/casdm2_util.html)
for the underlying three- and two-center integral conventions.

With a truncated metric we differentiate the spectral inverse at
locally constant rank. The shared
[retained-space derivative](M4_CAS_SRDFT_GRAD.md#fitted-integrals-and-changes-of-the-retained-metric-space)
includes retained–omitted divided differences. `diagnostics` reports
`auxiliary_size`, `auxiliary_rank`, `auxiliary_gap`, `df_integral_residual`
and `df_contraction_residual`. The stored fit must reproduce the metric
reconstruction of the entire MO tensor to an absolute tolerance of
$10^{-8}$ Eh. A retained minimum eigenvalue or boundary gap at or below
$10^{-14}\max(1,\lambda_{\max})$ is rejected. Use a fixed rank across
the neighborhood of interest. A change of rank is a discontinuity.

For LiH/6-31G at 4.4 bohr the two-singlet average, root 1, order 2,
`DiffDed true` and `weigend` give the following hydrogen $z$ terms in
Eh/bohr. At 59 functions the Coulomb eigenvalue cutoff is 0.01.

| Rank | Primary | Auxiliary | Metric | Total gradient | Extrapolated error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 60/60 | −0.143708949 | −0.123920372 | +0.123948724 | 0.0008438032 | 5.81e−11 |
| 59/60 | −0.143670105 | −0.124290302 | +0.124296911 | 0.0008539137 | 5.22e−11 |

Independent displacements of each integral center group with $T$
held fixed give extrapolated errors below $10^{-12}$ Eh/bohr at
0.002 and 0.001 bohr. Freezing only the 59-dimensional retained
projector changes the metric derivative by −4.78e−7 Eh/bohr. The
total-gradient check instead rebuilds the fit and resolves all
orbitals, CI and DCD states at 0.004 and 0.002 bohr. Independent
finite fields give dipole errors below $2\times10^{-9}$ $e a_0$
for both ranks.

Other order-two `weigend` controls include the following.

- Full CAS(4,4) H₄/STO-3G gives the native PySCF DF-CASSCF gradient
  within $1.03\times10^{-15}$ Eh/bohr.
- With one inactive, two active and one virtual orbital in the same
  H₄, the 36-determinant energy check solves the Coulomb equations
  directly in the AO pair basis from raw three-center integrals. For
  root 1 with a full 44-function fit and dedicated treatment and root 2
  with rank 42 (cutoff 0.1) and full denominators, the center energies
  agree within $8\times10^{-16}$ Eh. Independent displacements of the
  second hydrogen along $z$ by 0.002 and 0.001 bohr give extrapolated
  errors below $2.44\times10^{-11}$ Eh/bohr for both roots.
- For BeH₂⁺/STO-3G, root 2 with full denominators, the maximum errors
  over all nine Cartesian components at 0.002, 0.001 bohr and after
  extrapolation are 1.20e−5, 2.99e−6 and 6.29e−9 Eh/bohr.
- For NH₂/cc-pVDZ CAS(5,5), one frozen core and root 1, a hydrogen
  $z$ derivative of −0.10038384 Eh/bohr agrees with the reoptimized
  0.004 and 0.002 bohr extrapolation within 3.81e−11 Eh/bohr.

The fitted tests also cover a 70/30 LiH state average, root 1, with
full denominators and third-order bias. The hydrogen $z$ derivative
and dipole errors after extrapolation are 2.78e−10 Eh/bohr and
3.73e−9 $e a_0$, respectively. In the single-root spin block of
triplet CH₂, a frozen-core derivative agrees within 1.16e−12 Eh/bohr.
An artificial rank boundary through one of the degenerate transverse
LiH auxiliary pairs triggers the gap check.

The [RI-DCD-CAS(2) archive](../benchmarks/data/dcdcas_df_orca7.json)
adds ten independent ORCA 7.0.0 energies for the two-singlet LiH
reference. Both codes use the 69-function `def2/JK` fit for all
steps (PySCF `def2-universal-jkfit`). The inputs request `RIJK`,
explicit `AuxC`, [`TrafoStep RI`](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/CASSCF.html)
and `DCD_RITrafo true` as defined in
[ORCA 7 section 3.24](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/dcdcas2.html).
The collector checks the reported RI flags, transformation, auxiliary
sizes, convergence and state tables. Setting `ETol 1e-18` prevents
premature energy-only convergence at this geometry. The initial
`1e-14` trial stopped at an orbital gradient norm of $1.63\times10^{-8}$.
For both roots, both `DiffDed` choices and orders 0–2 the largest
center discrepancy is 4.01e−10 Eh and the largest deviation from
the extrapolated energy derivative is 3.64e−8 Eh/bohr. The root-1,
order-2 derivatives are 0.0008224494 and 0.0008224484 Eh/bohr for
dedicated and full denominators respectively.

### Execution paths

`device='cpu'` uses NumPy. `device='gpu'` explicitly requires CuPy and
a CUDA device. The original all-root energy, PySCF CASSCF optimization,
AO integrals, MO integrals, CI strings, spin projections, small active
eigenproblems and CAS transition densities are host operations. The GPU
performs the two-vector pole contractions, active-sector density
contractions, orbital Hessian construction and eigensolve, adjoint
assembly, AO back-transform and derivative contractions. The GPU tests
inspect the array backend at the poles, Hessian and back-transform.
There is no fallback to a host derivative when a GPU is requested.

For density fitting, PySCF also generates the raw auxiliary integrals
on the host. The GPU forms and differentiates the metric inverse,
contracts the relaxed pair map and reduces the three integral terms.
Across five tests including the truncated LiH fit, CH₂, BeH₂⁺ and
NH₂/cc-pVDZ, host and A100 gradients differed by at most
$9.83\times10^{-15}$ Eh/bohr.

A Perlmutter A100 was compared with its host. As an example, the
frozen-core NH₂/cc-pVDZ doublet CAS(5,5) has 24 MOs. The largest
gradient difference was $4.0\times10^{-15}$ Eh/bohr. One independently
reoptimized hydrogen $z$ component, −0.00694724047 Eh/bohr, agreed
with an extrapolation at 0.004 and 0.002 bohr within
$1.34\times10^{-9}$ Eh/bohr. The GPU replay of all nine ORCA results
gives the same table to the displayed precision.

For root 1 of that NH₂ reference with second-order bias the largest
A100 to host difference was 1.83e−14 Eh/bohr. Tightening the orbital
optimization at each geometry gave −55.447116009681 Eh at the center
and a hydrogen $z$ derivative of −0.100206032 Eh/bohr. The errors at
0.004 and 0.002 bohr were 3.82e−6 and 9.55e−7 Eh/bohr, falling to
1.56e−11 after extrapolation. On the GPU all eighteen excited-state
ORCA comparisons stayed within the same bounds as on the host.

N₂/6-31G at 2.2 bohr uses CAS(6,6), freezes the two lowest core
orbitals during DCD and reaches a 400-determinant active sector.
Its order-two total energy is −109.0837154150 Eh. The analytic bond
derivative, 0.0669715831 Eh/bohr, differed from its CPU counterpart by
$1.96\times10^{-14}$ Eh/bohr. Independent energy differences at 0.004
and 0.002 bohr differed from the analytic result by $1.19\times10^{-5}$
and $2.97\times10^{-6}$ Eh/bohr. Extrapolation reduced the difference
to $3.77\times10^{-11}$ Eh/bohr.

## Boundaries

- Restricted real orbitals, all electrons, nonrelativistic molecular
  integrals, a full orthonormal MO basis and a stationary CASSCF with
  no orbital constraints. A frozen core here refers to the subsequent
  DCD calculation. ECP, X2C, solvent response and external-field
  derivative integrals are excluded.
- Integrals are exact or fitted with a single ordinary PySCF DF-CASSCF
  object, full-range Coulomb metric and atom-centered co-moving auxiliary
  basis. Both Coulomb and exchange must use that fit. Mixed exact and
  fitted models and custom non-spectral truncations are outside this
  derivative. The dense four-index MO tensors are still required.
- The selected spin is $S=M_S\ge 0$. There is no search over other spins or
  resorting after the bias correction. Fixed-weight averages must match
  the projector of the lowest roots of one spin. Arbitrary CASCI
  orbitals, user-specified Fock densities and mixed-spin averages are
  outside this derivative.
- The lowest bare state and selected dressed state must each be isolated. Atomic
  O($^{3}P$), STO-3G, CAS(4,3), with three orbitally degenerate roots
  at $M_S=1$, is rejected. The default `gap_tol` is $10^{-6}$ Eh for
  root separations, unequal-weight root pairs and the frozen boundary.
  A Dyall excitation gap at or below $10^{-3}$ Eh is rejected. A
  finite-order polynomial does not guarantee convergence of the
  infinite bias series. The diagnostic `bias_ratio_bound` gives the
  absolute shift divided by the smallest denominator included in the
  bias expansion. It can overestimate the largest contributing ratio
  because some poles have zero coupling. A value below unity is sufficient
  for convergence of the geometric series.
- The code checks the reference projector and orbital stationarity
  (`stationarity_tol=1.e-6`) and requires a nonsingular reduced Hessian
  (`curvature_tol=1.e-8` Eh, absolute eigenvalue). A stationary saddle
  with invertible Hessian is permitted. There is no response regularizer.
  The diagnostics include the number of negative orbital curvatures.
  Check the minimum absolute curvature and the adjoint norm before
  relying on derivatives near an instability.
- This is a dense implementation for small molecules. It holds
  four-index MO tensors, the dense orbital Hessian and an active-sector
  amplitude tensor for one external class at a time. A conservative
  storage estimate is checked against `mc.max_memory`. The default
  `max_det=400` bounds the largest active sector. Library and device
  workspace can require additional memory.

## Reproduction

Run from the project root with PySCF and NumPy. The GPU commands
additionally require CuPy and a CUDA device. The finite-difference
program [dcdcas_gradient.py](../benchmarks/dcdcas_gradient.py) prints
the gradient, reference and response diagnostics and two-step errors.
The second program [dcdcas_gradient_orca.py](../benchmarks/dcdcas_gradient_orca.py)
replays the archived scans without an ORCA installation.

```sh
python -m pytest -q tests/test_dcdcas.py tests/test_dcdcas_gradient.py
python -m pytest -q tests/test_dcdcas_excited.py
python -m pytest -q tests/test_dcdcas_df_gradient.py
python -m pytest -q -s tests/test_dcdcas_gradient_gpu.py
python -m benchmarks.dcdcas_gradient --lif --integrals
python -m benchmarks.dcdcas_gradient --gpu --cases sa ch2 beh nh2
python -m benchmarks.dcdcas_gradient --gpu --cases water-min water water-saddle
python -m benchmarks.dcdcas_gradient --gpu --cases nh2-large triplet n2 --single-component
python -m benchmarks.dcdcas_gradient_orca
python -m benchmarks.dcdcas_gradient_orca --gpu
python -m benchmarks.dcdcas_gradient --root 1 --lif --cases ch2 --refine --integrals --single-component
python -m benchmarks.dcdcas_gradient --root 2 --cases beh --refine --integrals --single-component
python -m benchmarks.dcdcas_gradient --root 1 --cases nh2-large --refine --single-component
python -m benchmarks.dcdcas_gradient_orca --root 1
python -m benchmarks.dcdcas_gradient_orca --three --root 1
python -m benchmarks.dcdcas_gradient_orca --three --root 2
python -m benchmarks.dcdcas_gradient --cases sa nh2-large --root 1 --auxbasis weigend --refine --single-component --integrals
python -m benchmarks.dcdcas_gradient --cases sa --root 1 --auxbasis weigend --metric-cutoff .01 --refine --single-component --integrals
python -m benchmarks.dcdcas_gradient --cases beh --root 2 --auxbasis weigend --refine --integrals
python -m benchmarks.dcdcas_gradient_orca --ri
python -m benchmarks.dcdcas_gradient_orca --ri --root 1 --gpu
```

For new ORCA 7.0.0 calculations, put the `orca` executable on `PATH`.
The first command creates a new output directory. The second validates
the inputs, version, treatment of double excitations, convergence and
energy tables before replacing the small JSON archive.

```sh
python -m benchmarks.dcdcas_gradient_orca --run "$SCRATCH/dcd-lih"
python -m benchmarks.dcdcas_gradient_orca --collect "$SCRATCH/dcd-lih"
python -m benchmarks.dcdcas_gradient_orca --three --run "$SCRATCH/dcd-lih-three"
python -m benchmarks.dcdcas_gradient_orca --three --collect "$SCRATCH/dcd-lih-three"
python -m benchmarks.dcdcas_gradient_orca --ri --run "$SCRATCH/dcd-lih-ri"
python -m benchmarks.dcdcas_gradient_orca --ri --collect "$SCRATCH/dcd-lih-ri"
```
