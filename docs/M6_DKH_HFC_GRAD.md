# Nuclear derivatives of DKH hyperfine tensors

[`dkh_hfc.gradients`](../electrolites/dkh_hfc.py) differentiates the
[one-electron DKH model](M6_DKH_HFC.md) on a scalar UHF or UKS determinant.
It includes the spin term, explicit mixed derivative and spin-orbit (SOC)
relaxation against the nucleus–orbit (NOC) operator. Both `analyze` and
`gradients` support vacuum and equilibrium C-PCM.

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
gaps, conventional integrals and an independent uncontracted basis.
HF, LDA, GGA and global and range-separated GGA hybrids are supported.
For a one-electron solution in C-PCM use iterative `scf.uhf.UHF` to
converge the reaction field. In vacuum the one-electron HF response
uses the core spectrum. A frozen or inconsistent cavity needs a new SCF.
The model omits two-electron SOC, two-electron picture change, an
independent Pauli gauge term and the meta-GGA current correction.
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
induced exchange fields enter the moving orbital projections. The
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
