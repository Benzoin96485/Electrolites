# Nuclear derivatives of DKH hyperfine tensors

[`dkh_hfc.gradients`](../electrolites/dkh_hfc.py) differentiates the
[one-electron DKH model](M6_DKH_HFC.md) on a scalar UHF or UKS determinant.
It includes the spin term, explicit mixed derivative and spin-orbit (SOC)
relaxation against the nucleus–orbit (NOC) operator. Both `analyze` and
`gradients` support vacuum and equilibrium C-PCM, COSMO, IEF-PCM or
SS(V)PE on SWIG and ISWIG surfaces.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import dkh_hfc
from electrolites.scalar_rel import scalar_relativistic

mol = gto.M(atom='N 0 0 0; H .1 .8 .62; H -.05 -.83 .55',
            basis='6-31g', spin=1, verbose=0)
base = scalar_relativistic(scf.UHF(mol), 'dkh2')
mf = base.PCM()
mf.with_solvent.set(eps=80.151, lebedev_order=17)
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
a = dkh_hfc.analyze(mf, [0])
g = dkh_hfc.gradients(mf, [0])
v = np.array([[0., 0., 0.], [0., 1., 0.], [0., -1., 0.]])
direction = dkh_hfc.gradients(mf, [0], directions=v)
print(a['A_iso'][0], g['dA_iso'][0], direction['dA_iso'][0, 0])
```

Run the SCF on `base` directly for vacuum. For the point sampling of
the solute potential use `scalar_point_potential.attach(base, ...)`
as in the [scalar PCM examples](M6_SCALAR_PCM_GRAD.md). The distinction
between point and Gaussian probes at the surface is independent of the
charge and magnetization profiles of the nuclei.

* `atoms` selects probe nuclei by zero-based index. All atoms can move.
  `dA_spin`, `dA_mixed`, `dA_orb` and their sum `dA_model` have shape
  `(nprobe, natm, 3, 3, 3)` in MHz/bohr. The last two indices are
  electron spin and nuclear moment. `dA_iso` drops those indices and
  gives one third of the trace.
* A direction `(natm, 3)` or stack `(nvec, natm, 3)` replaces both
  displacement indices by one vector index, even for one vector.
  The calculation solves for the independent directions and restores
  their original lengths. Repeated vectors and zeros are allowed.
* `picture_change=1` on DKH2 keeps the scalar DKH2 reference, including
  its nuclear derivative, and uses first-order magnetic operators.
  The mixed derivative then vanishes. `magnetization` and `g_factors`
  follow `analyze`. The nuclear widths and moments stay fixed.
* `response_residual` reports the largest magnetic solve residual.
  `nuclear_residual` covers the real orbital response. `grid_response=False`
  fixes the XC quadrature in space. The cavity still moves.

Use real all-electron DKH1 or DKH2 orbitals with positive excitation
gaps and an independent uncontracted basis. The SCF interaction can be
direct, RI-J or RI-JK in vacuum or with Gaussian sampling of the solute
potential. Point sampling requires the direct C-PCM route.
HF, LDA, GGA and tau-based meta-GGAs are supported, including global
and range-separated hybrids. Laplacian dependence and nonlocal
correlation are excluded.
For a one-electron solution in PCM use iterative `scf.uhf.UHF` to
converge the reaction field. In vacuum `HF1e` and one-electron UHF
with a shared J/K interaction use the core spectrum. Iterative UHF with
RI-J and direct exchange retains the residual J−K. A frozen or
inconsistent cavity needs a new SCF.
The model omits two-electron SOC, two-electron picture change and
an independent Pauli gauge term.
The [spin-only derivative](M6_MAGNETIC_PC_GRAD.md) has broader coverage
of scalar Hamiltonians and solvent models.

## Stationary derivative

Write $Z$ and $J$ for the real coefficients of the imaginary SOC and
NOC virtual–occupied blocks. Spin signs are included in $Z$. Let $L$ be
the time-odd SCF orbital Hessian in the normalization of the
[magnetic equations](M6_DKH_HFC.md). For each Cartesian pair, with
the nuclear prefactor removed,

$$
LU=-Z,\qquad LV=-J,\qquad A_{\rm orb}=2 U^T J,
$$
$$
dA_{\rm orb}=2\left[(dZ)^T V+U^T dJ+V^T(dL)U\right].
$$

Differentiating the first equation and using the second eliminates
$dU$. The three SOC solutions serve all nuclei. Each probe needs three
adjoint NOC solutions. The [implementation](../electrolites/_dkh_hfc_grad.py)
uses a real nuclear solve shared by all probes. It keeps the full
occupied and virtual Fock variations in the symmetric orthonormalization
gauge. This avoids energy differences within either space. The two
induced fields enter the moving orbital projections. The
explicit exchange integral derivative occurs once, contracted with
the antisymmetric SOC density. Each direct term uses both $dD_s$ and
$dO$ in the derivative of $\mathrm{Tr}(D_s O)$ for the spin density $D_s$.

For a real scalar reference a time-odd density has zero pointwise
charge. Its Coulomb, semilocal density and scalar reaction potentials
vanish. The real displacement changes all three. This includes grid
coordinates and weights, surface motion, charge relaxation and the
derivative of the surface potential integrals. We keep the reaction
potential outside the scalar decoupling and rebuild the field on a
private reference.

The [AO derivatives](../electrolites/_dkh_operator_grad.py) use
coordinates relative to each source. A basis function on $i$ contributes
$(dR_N-dR_i)\cdot\nabla$ for a source on $N$. Differentiating both
sides of the magnetic integrals gives spatial derivatives up to third
order. For SOC the cross products are summed over nuclear charges.
In the uncontracted orthonormal frame the metric contribution to
an operator $M$ is $-\{S',M\}/2$, with $S'$ the transformed overlap
derivative. The inverse transformation adds the corresponding term.
For each odd block $O$, differentiate $EY+YE=O$ by solving

$$
E\,dY+dY\,E=dO-(dE)Y-Y(dE).
$$

The denominators contain sums of positive free energies. Equal momenta
are allowed. Host libcint supplies the one-electron derivatives.
With GPU4PySCF the transformations, orbital solves, XC and J/K
derivatives run on device. The operator derivatives are evaluated in
batches of up to three displacements. Public result arrays are on host.

## Equilibrium solvent response

Choose the model before SCF with, for example,
`mf.with_solvent.set(method="IEF-PCM", eps=12., lebedev_order=17)`.
For transfer to GPU4PySCF apply `density_fit` before `PCM`. The GPU
backend rejects the reverse order at conversion. Both orders were
checked for RI-J with IEF-PCM on CPU.
The [scalar PCM validation](M6_SCALAR_PCM_GRAD.md) rebuilds a private
reaction field and checks the energy and orbital stationarity.
Use a differentiable cavity. Frozen charges and GPU low-memory PCM
matrices are unsupported. The [point-solute](../electrolites/scalar_point_potential.py)
C-PCM route retains its separate operator derivatives.

For Gaussian sampling, write $q=M\phi$ with
$M=(K^{-1}R+R^TK^{-T})/2$. The fixed-density derivative includes the
derivatives of the cavity, the solute potential $\phi$ and both PCM
matrices $K,R$. Only the symmetric response acts on the real,
spin-summed change of density. The orbital hyperfine derivative also
uses virtual–virtual rotations, so the native PCM routine must return
the full AO matrix. On GPU its MO projection is supplied the identity
and all columns. The magnetic solves include exchange and, for
meta-GGAs, the current contribution.

```sh
python -m benchmarks.dkh_hfc_pcm
python -m pytest -q tests/test_dkh_hfc_pcm{,_gpu}.py
```

Nine [displacement controls](../benchmarks/dkh_hfc_pcm.py) cover the
three additional models with direct, RI-J and RI-JK references,
including fixed XC quadrature, CAM-B3LYP and one-electron UHF.
The NH₂/6-31G tests use $c=17$ a.u. and the finite-charge model below.
A five-point derivative uses steps of 0.001 bohr or 0.0005 with a
fixed XC grid. The maxima in MHz/bohr are 1.10e−7 for spin,
6.28e−10 for the mixed term, 5.74e−9 for orbital response and
1.11e−7 for the sum. The largest difference from the separate
spin derivative is 6.61e−7 MHz/bohr for IEF-PCM with RI-JK
CAM-B3LYP. The [auxiliary subspace check](#auxiliary-basis-response)
explains the analogous vacuum and C-PCM difference.

## Meta-GGA current

For each spin, both SOC and NOC solves use Dobson's variable

$$
 \widetilde{\tau}=\tau-\mathbf{j}\cdot\mathbf{j}/(2\rho).
$$

At a real reference the current vanishes. Its first-order response to
an imaginary antisymmetric AO density $iP$ is
$\mathbf{j}_P=-\sum_{ij}\chi_i P_{ij}\nabla\chi_j$. The kernel for two
magnetic perturbations contains the bilinear term
$-\sum_g q_g\,\mathbf{j}_{P,g}\cdot\mathbf{j}_{Q,g}$ with
$q=w v_\tau/\rho$. We set $q$ and its derivative to zero when the spin
density is at most $10^{-12}$ a.u. No London phase is present for these
two internal operators.

The [explicit derivative](../electrolites/_dkh_hfc_current.py) moves the
AO values and spatial gradients in both currents and uses
$dq=[d(w v_\tau)-q\,d\rho]/\rho$ at fixed density matrices. The
spin-coupled XC Hessian gives $dv_\tau$ for both the explicit term and
the change of the real density. The latter uses the
[shared current kernel](../electrolites/_london_tau.py) after the nuclear
solve. The orbital projections in $dL$ include the induced current
potentials for both odd perturbations.

```sh
python -m benchmarks.dkh_hfc_current
python -m benchmarks.dkh_hfc_current --case fixed-series
python -m pytest -q tests/test_dkh_hfc_current{,_gpu}.py
```

The [field control](../benchmarks/dkh_hfc_current.py) builds local
density, gradient, kinetic energy and current matrices independently
and reoptimizes a complex UKS determinant for each sign of each field.
For NH₂/STO-3G, DKH2, $c=17$ a.u. and a (20,50) grid, the largest
difference after two-step extrapolation is 5.26e−8 MHz across TPSS,
RI-JK TPSSh and RI-J r²SCAN. Interchanging SOC and NOC gives a
maximum difference of 4.93e−14 MHz in the analytic tensors.

Six NH₂/6-31G displacement checks cover DKH1 and DKH2, the same three
functionals, direct and fitted references, Gaussian IEF-PCM and
point-solute C-PCM. The largest five-point errors in MHz/bohr are
9.08e−8 for spin, 3.17e−10 for the mixed term, 3.37e−9 for orbital
response and 9.06e−8 for the sum. The separate spin derivative agrees
within 3.67e−11 MHz/bohr. The step is 0.001 bohr except for fixed-grid
TPSS, where 0.000125 bohr resolves the steep variation near the nucleus.

| Fixed-grid step (bohr) | Orbital error (MHz/bohr) | Total error (MHz/bohr) |
|---:|---:|---:|
| 0.0005 | 5.87e−7 | 1.96e−5 |
| 0.00025 | 4.63e−8 | 5.55e−7 |
| 0.000125 | 3.36e−9 | 3.83e−8 |
| 0.0000625 | 1.14e−9 | 8.96e−8 |

## Auxiliary basis response

Call `base.density_fit(auxbasis="def2-universal-jkfit", only_dfj=True)`
for RI-J and set `only_dfj=False` for RI-JK. Converge this reference
before calling either DKH entry point. The self-consistent response
uses the reference J and K. A real antisymmetric density carries
zero Coulomb potential, so the SOC and NOC equations use explicit K,
including any long-range exchange. Semilocal LDA and GGA kernels
contribute only to the even channel.

For three-center integrals $B$ and Coulomb metric $M$, the
[RI derivatives](../electrolites/_dkh_hfc_ri.py) factor the AO pair
product $B^T M^+ B$. With a full-rank metric let $X=M^{-1}B$ and
$T=dB-(d_1 M)X$, where $d_1 M$ moves the first metric index. Then

$$
 d(B^T M^{-1}B)=T^T X + X^T T .
$$

Both orbital centers move relative to their auxiliary center.
The half exchange contraction $T D X$ for each auxiliary function
combines with its transpose with a plus sign for the ground density
and a minus sign for the SOC density. RI-J uses direct K derivatives.
Host libcint supplies the three- and two-center integrals. The
contractions run on the orbital backend. A single displacement
needs storage of order $N_{aux}N_{AO}^2 + N_{aux}^2$. The result
arrays scale linearly in the number of independent directions.

The fitted exchange rank can drop for a long-range interaction.
For retained and discarded metric eigenvalues $a$ and $b$, the
off-diagonal divided difference of the truncated inverse is
$1/[a(a-b)]$. Including this block accounts for the motion of the
retained subspace. The code checks that the SCF rank matches a split
at the backend cutoff. A full-rank metric with condition number
at least $10^{12}$ is rejected. A perturbation that changes the
selected rank is outside the differentiable regime.

```sh
python -m benchmarks.dkh_hfc_ri
python -m pytest -q tests/test_dkh_hfc_ri{,_gpu}.py
```

The [fitted controls](../benchmarks/dkh_hfc_ri.py) include six
independent complex GHF/GKS checks on NH₂ and triplet CH₂. They
use STO-3G orbitals and a deliberately small 6-31G auxiliary basis
to distinguish RI-J and RI-JK. Explicit dense fitted integrals
enter the spinor Fock matrices. For HF, PBE0 and CAM-B3LYP the
maximum discrepancy in either field order after step extrapolation
was 1.09e−8 MHz. The two analytic solve orders agreed to 6.35e−14 MHz.

Sixteen additional controls reoptimize 6-31G/def2-universal-jkfit
orbitals at four displaced geometries with $c=17$ a.u. and both
magnetic solve orders. The largest five-point differences are in MHz/bohr.

| Interaction | Spin | Explicit mixed | Orbital | Sum |
| --- | ---: | ---: | ---: | ---: |
| RI-J | 1.42e−7 | 6.00e−10 | 6.11e−9 | 1.46e−7 |
| RI-JK | 1.37e−7 | 6.00e−10 | 6.14e−9 | 1.40e−7 |

The [separate spin route](M6_MAGNETIC_PC_GRAD.md) agreed to
2.83e−11 MHz/bohr except for CAM-B3LYP with RI-JK. There the
long-range metric retained 86 of 113 functions. In C-PCM the two
spin routes differed by 6.61e−7 MHz/bohr, while the derivative here
agreed with displaced spin tensors to 1.19e−7 MHz/bohr. The two
routes use different fitted exchange derivative implementations.

Run `python -m benchmarks.dkh_hfc_ri --case cutoff` to suppress only
the rotation between the retained and discarded long-range metric
spaces. The closest eigenvalues are 7.26e−8 and 1.16e−7 around a
cutoff of 1e−7. The table shows the most discrepant component at
the second H (site 2) along `benchmarks.efg_hfc_grad.DIRECTION`.
The last column differentiates the static `efg_hfc.hfc` tensors with
a five-point step of 0.002 bohr. Values are in MHz/bohr.

| Environment and component | `hfc_grad` | Frozen subspace | Full derivative | Reoptimized |
| --- | ---: | ---: | ---: | ---: |
| Vacuum, zz | −68.158298925 | −68.158298955 | −68.158299538 | −68.158299516 |
| C-PCM, yy | −71.177104502 | −71.177104576 | −71.177105163 | −71.177105062 |

The rotation term accounts for 95% and 89% of these component
differences. Across both sites, the remaining discrepancies between
`hfc_grad` and the frozen calculation are at most 4.74e−8 and
7.37e−8 MHz/bohr. Their exact source remains unresolved.
Varying the step from 0.0005 to 0.002 bohr gives maximum errors
below 1.19e−7 for the full derivative and above 5.48e−7 for
`hfc_grad`. These comparisons test two numerical treatments of
the same model. The ORCA magnetic-operator conventions are independent.

## Independent checks

1. [Explicit state sums](../benchmarks/dkh_operator_grad.py) rebuild the
   generalized restricted kinetic balance (RKB) problem on displaced
   HeH₂³⁺. A negative-energy sum gives the effective Hamiltonian. A
   separate sum over excited positive states gives the orbital response.
   Five-point differences test DKH1/PC1, DKH2/PC1 and DKH2/PC2 for
   $c=5.7$ and $137.0359895$ and four charge and magnetization pairs.
   In 24 cases the largest AO derivative errors for SOC, NOC and the
   explicit mixed term were 1.20e−13, 2.54e−11 and 8.91e−13 in atomic
   units. The orbital and explicit contributions to the stripped tensor
   derivative agreed to 3.04e−14 and 9.20e−13 bohr⁻⁴.
2. [Reoptimized NH₂](../benchmarks/dkh_hfc_grad.py) uses 6-31G, $c=17$
   and, for finite charge, a nitrogen exponent of 13.17 bohr⁻².
   Fourteen controls include an eightfold ionized one-electron system,
   CAM-B3LYP, moving and fixed grids, both surface potentials and
   SWIG and ISWIG. Six independent displaced solutions per control give
   two five-point stencils using both magnetic solve orders. For the
   fine step of 0.001 bohr (0.0005 on the fixed grid) maximum errors
   in MHz/bohr were 1.58e−7 for spin, 6.01e−10 for the mixed term,
   6.61e−9 for orbital relaxation and 1.62e−7 for the sum. The separate
   `efg_hfc.hfc_grad` spin route agreed to 3.69e−12 MHz/bohr.
3. [Cartesian tests](../tests/test_dkh_hfc_grad.py) check the translation
   sum rule, infinitesimal rotation of each tensor in triplet CH₂,
   dependent directions and cavity state preservation. The
   [device comparisons](../tests/test_dkh_hfc_grad_gpu.py) converge
   separate CPU and GPU determinants.

## Displaced ORCA 7.0.0 controls

The [archive](../benchmarks/data/dkh_hfc_grad_orca7.json) contains
72 converged SOC0 calculations with `OneCenter false`, `Tol 1e-12`
and `PPP=1000000`. These are numerical derivatives of the external
`aorb` plus direct tensor. They exclude the FC and SD terms. We use
the raw matrices in `calc.property.txt` and divide by the input
prefactor. The separate `A(DIA)` line prints only four decimals.
Each system has DKH1/PC1, DKH2/PC1 and point and finite DKH2/PC2
calculations. The [benchmark](../benchmarks/dkh_hfc_grad_orca.py)
uses displacements of ±0.0025, ±0.005 and ±0.010 bohr along one
specified Cartesian vector.

Maximum element differences in bohr⁻⁴ follow. PC1 and PC2 compare
the analytic orbital plus explicit derivative with the finer external
stencil. Half uses only half the explicit term at PC2. Step change is
the PC2 difference between external stencils. Prediction uses new
Electrolites orbitals and the [NOC diagnostic](M6_DKH_NOC_AUDIT.md)
at all six PC2 displacements.

| System | PC1 | PC2 | Half | Step change | Prediction |
|---|---:|---:|---:|---:|---:|
| CLi₃¹⁴⁺ | 6.64e−10 | 3.56e−4 | 9.63e−7 | 4.52e−9 | 1.39e−12 |
| NH₂ | 4.79e−9 | 4.51e−4 | 2.84e−6 | 2.75e−9 | 2.96e−9 |
| PH₂ | 6.47e−6 | 2.63e−3 | 6.84e−5 | 5.61e−6 | 5.97e−6 |

The PH₂ PC1 stencil itself changes by 6.08e−6 bohr⁻⁴ on halving the
step. The same local SCFs give an independent derivative check on the
production operator, with maximum error 3.80e−10 bohr⁻⁴ over all 12
comparisons. The largest SCF energy difference from ORCA is 3.65e−11
Hartree. The largest raw matrix error of the diagnostic with freshly
solved densities is 2.45e−8 bohr⁻³.

The candidate rule was fixed before comparing these geometries. In a
second test use ORCA's own `scfr` and `psoc0_el` densities. The latter
already contains the SOC normalization. Combine half the explicit term
with the NOC correction using the negated upper triangle reflected
in ascending kinetic energy order. This reproduces all 72 matrices
to 8.55e−15 bohr⁻³ and the 12 slopes to 8.95e−13 bohr⁻⁴. The paired
tests separate density sensitivity from an operator difference.
They constrain the contractions observed in ORCA 7.0.0. The internal
cause remains unknown. The RKB check supports the parent Hamiltonian
derivatives used in Electrolites.

## Reproduction

```bash
python -m pytest -q -rs tests/test_dkh_hfc_grad*.py tests/test_dkh_operator_grad.py
python -m benchmarks.dkh_operator_grad
python -m benchmarks.dkh_hfc_grad
python -m benchmarks.dkh_hfc_grad_orca --predict
```

For fresh native runs set `ORCA_PATH` to the directory of ORCA 7.0.0.

```bash
cases=$(mktemp -d)
python -m benchmarks.dkh_hfc_grad_orca --inputs "$cases"
for d in "$cases"/*; do
    (cd "$d" && "$ORCA_PATH/orca" calc.inp >calc.out &&
        "$ORCA_PATH/orca_2json" calc.gbw >conv.log)
done
python -m benchmarks.dkh_hfc_grad_orca --collect "$cases" --output "$cases/reference.json"
python -m benchmarks.dkh_hfc_grad_orca --densities "$cases"
```
