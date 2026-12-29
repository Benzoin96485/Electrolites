# Native MNDO, AM1 and PM3

`electrolites.nddo.NDDO` solves the valence RHF or UHF equations and evaluates
Cartesian first derivatives. ORCA and OpenMOPAC are independent comparison
programs. Neither is called by the implementation.

```python
from pyscf import gto
from electrolites.nddo import NDDO

mol = gto.M(atom="O 0 0 0; H .1 0 .96; H .73 .57 -.33", basis="sto-3g")
mf = NDDO(mol, "AM1", profile="orca7").run()
print(mf.e_tot, mf.scf_summary)  # Eh
print(mf.gradient())            # Eh/bohr
print(mf.charges(), mf.spin_square())
print(mf.stability().curvature)
print(mf.cis(3).energies, mf.mp2().e_corr)
```

The [shared valence solver](M6_NDO.md#scf-states-and-correlated-properties)
also supports occupation tracking, stability, spin-conserving CIS and
canonical MP2 energies. Direct determinant checks cover RHF and UHF.
Analytic [CIS](M6_NDO_CIS_GRAD.md) and [MP2](M6_NDO_MP2_GRAD.md) gradients
include orbital relaxation. See the [ORCA printing control](M6_NDO_MP2_GRAD.md#orca-700-printing-controls)
and [MP2 gradient discrepancy](M6_NDO_MP2_GRAD.md#orca-700-engrad-discrepancy)
before using external outputs as references.

Only coordinates, element identities, charge and spin enter from the
molecule. The basis consists of one 1s function on H and one valence s,p
shell elsewhere, ordered s, px, py, pz. `get_ovlp()` is the identity.
`make_rdm1()`, an optional `kernel(dm0)` guess and `energy_tot(dm)` use this
basis. RHF takes the total density and UHF takes two spin blocks. Energies
are absolute **valence** energies including core repulsion. A heat of
formation also needs atomic reference data and may include extra empirical
corrections. There is no conversion to a heat of formation here.

The default is RHF at zero spin and UHF otherwise. Use `unrestricted=True`
for broken symmetry with a spin-polarized initial density. Convergence tests
both the energy change and spin-resolved Fock commutator. As with other SCF
solvers, a stationary solution can be metastable. `backend="gpu"` keeps
integral blocks, densities, diagonalizations, and J/K contractions in CuPy.
Pair construction, the small Pulay solve and the gradient use the CPU.
Storage is quadratic in atom count with padded 4⁴ pair blocks. The solver
rejects periodic systems, ECPs, ghosts, unsupported elements and insufficient
in-core memory. This implementation covers the molecular s,p model and first
derivatives. It excludes d-shell extensions, dispersion, solvent and CI.

## Parameter provenance

The [OpenMOPAC release](https://doi.org/10.21105/joss.08025) and its
[model tables](https://github.com/openmopac/mopac/tree/13735b584a1a9b2965ec99d5bf039799e829751c/src/models)
supply numeric parameters under the Apache 2.0 license. See
[nddo_params.py](../electrolites/nddo_params.py) for the exact fields,
element subset and attribution. The two profiles have different parameter
values and unit conventions.

| Profile | Methods | Tested elements |
|---|---|---|
| `mopac` (default) | all three | H Li Be B C N O F Na Mg Al Si P S Cl Ga Ge As Se Br In Sn Sb Te I |
| `orca7` | MNDO, AM1 | H Li Be B C N O F Al Si P S Cl Ge Br I |
| `orca7` | PM3 | H Li B C N O F Al Si P S Cl Ga Ge As Se Br In Sn Sb Te I |

OpenMOPAC uses 27.211386245988 eV/Eh and 0.529177210903 Å/bohr for this
comparison. For ORCA 7.0.0 we use 27.2113834 and 0.5291772083. The archive
converts **the same input in Å** separately for each profile. An ordinary
PySCF molecule already has Cartesian positions in bohr. These positions are
used directly.

The ORCA profile starts from the published tables and switches only the
documented fields in `_orca7()`. The ordinary ORCA 7.0.0 output gives
`SLATER BASIS SET`, U, Beta, one-center Coulomb and Slater–Condon parameters.
Its printed G(p,p) corresponds to F⁰, with
$G_{pp}=F^0+4F^2/25$, $G_{p p'}=F^0-2F^2/25$ and $H_{sp}=G^1/3$.
The tables retain published precision where compatible with print rounding.
In AM1, the ORCA s exponents of F and P are 3.770820 and 2.981280, and the
one-center parameters on P and S match the MNDO values. The older Li
exponent for core repulsion in MNDO/AM1 also appears in
[MOPAC 7, file fortran/block.f](https://deb.debian.org/debian/pool/main/m/mopac7/).
Further differences were checked by explicitly setting the relevant
parameter via ORCA manual §3.5.1, Table 3.25. The matching control decks and
reference energies are included. They establish agreement on these probes,
without assuming access to ORCA's source or claiming bitwise parity.

Pass element-specific changes in the **OpenMOPAC sign and unit convention**
after choosing a profile. For example, ORCA `%ndoparas P[6,25] 20.0 end`
corresponds to `parameters={"C": {"betas": -20.0}}`. Slater exponents are
in inverse bohr, energies in eV, α in inverse Å. Gaussian triples are
(K in eV Å, L in Å⁻², M in Å). OpenMOPAC's explicitly tabulated pair
repulsions and AM1 B–H, B–C and B–halogen corrections take precedence
over ordinary atom terms where present.

**Two verified examples.** In PM3, ORCA uses a negative first Gaussian
coefficient for Sb. Setting `P[51,56] -3.002028` as part of the explicit
core parameter deck leaves SbH₃ unchanged. Setting `P[51,56] 3.002028`,
the OpenMOPAC value, changes the ORCA nuclear energy from 4.426583680234 to
4.450427338466 Eh. For AM1 SiH₄, `P[14,59] 0.061523` leaves the original
ORCA energy unchanged. Setting the published 0.061513 lowers it by
1.015521 × 10⁻⁶ Eh. These are parameter differences. Neither comparison
establishes which parameterization is chemically more accurate.

## Equations and derivatives

See [MNDO](https://doi.org/10.1021/ja00457a004),
[the two-center interaction model](https://doi.org/10.1007/BF00548085),
[AM1](https://doi.org/10.1021/ja00299a024),
[PM3](https://doi.org/10.1002/jcc.540100208) and
[OpenMOPAC theory](https://openmopac.net/Manual/semiempirical_theory.html).

Only integrals $(\mu_A\nu_A|\lambda_B\sigma_B)$ survive, including A = B.
The atomic block contains empirical Coulomb and exchange integrals with
$H_{pp'}=(G_{pp}-G_{pp'})/2$. The two-center blocks are computed in a
bond frame. Slater exponents give the dipole and quadrupole distances

$$
d=\frac{(2n+1)(4\zeta_s\zeta_p)^{n+1/2}}
        {\sqrt{3}(\zeta_s+\zeta_p)^{2n+2}},\qquad
q=\frac{\sqrt{(4n^2+6n+2)/20}}{\zeta_p}.
$$

Each density product becomes a weighted set of points with a soft Coulomb
kernel $[|\mathbf R+\mathbf r_B-\mathbf r_A|^2+(\rho_A+\rho_B)^2]^{-1/2}$.
For a monopole $2\rho=1/G_{ss}$ in atomic units. The dipole and quadrupole
radii solve the corresponding one-center exchange equations. The OpenMOPAC
profile floors the quadrupole target at 0.1 eV as in `calpar.F90`. This
affects the screening radii only. In particular, omitting this floor in
the ORCA profile matters for PM3 Cl. Axial symmetry fixes the transverse
shear integral.

The on-site Hamiltonian subtracts $Z_B(\mu_A\nu_A|s_Bs_B)$ from the atomic
block for each other site. Off-site terms use
$h_{\mu\nu}=(\beta_\mu+\beta_\nu)S^\text{STO}_{\mu\nu}/2$.
The normalized overlaps and their derivatives are integrated in prolate
spheroidal coordinates. For $u=R$ expressed in Å and $\gamma=(ss|ss)$,
the ordinary repulsion in eV is

$$
Z_A Z_B\left[\gamma(1+t_A+t_B)+
  \sum_{X=A,B}\sum_i K_{Xi} e^{-L_{Xi}(u-M_{Xi})^2}/u\right].
$$

Here $t_X=e^{-\alpha_Xu}$, multiplied by $u$ for N or O paired with H.
The OpenMOPAC pair-specific form replaces the bracket by
$\gamma(1+2x_{AB}e^{-\alpha_{AB}u})$.

With $D=D_\alpha+D_\beta$, each spin Fock matrix uses
$F_s=h+J[D]-K[D_s]$. Coulomb contracts only on-site densities while
exchange also uses the off-site density. The orthonormal metric is constant,
so the stationary energy derivative contracts integral derivatives with
the unperturbed spin densities. The code differentiates the soft kernel,
the core repulsion and the STO moments. An infinitesimal rotation
$(\mathbf e_i\hat R^T-\hat R\mathbf e_i^T)/R$ acts on each Cartesian p
index. This removes dependence on the arbitrary choice of transverse axes.

## Validation and observed differences

[The archive](../benchmarks/data/nddo.json) includes input geometries,
charge/spin, energies, gradients and the selected overlap diagnostics.
The main comparison covers 156 successful cases per reference, including
UHF radicals, ions, a hydrogen-bonded dimer, benzene, formamide, hydrides
and 15 ORCA parameter probes. Another 27 ORCA decks reported no basis for
an element. The corresponding profile rejects them. A separate eight-point
GeH₄ scan tests a numerical discontinuity below.

| Main comparison, maximum absolute error | Total energy (Eh) | Core repulsion (Eh) | Cartesian derivative (Eh/bohr) |
|---|---:|---:|---:|
| ORCA 7.0.0 | 2.22 × 10⁻⁶ | 1.14 × 10⁻¹³ | 1.04 × 10⁻⁴ |
| OpenMOPAC 23.2.6 | 3.20 × 10⁻⁶ | 1.84 × 10⁻⁷ | 1.03 × 10⁻⁶ |

Both CPU and A100 replayed the main comparisons. OpenMOPAC prints absolute
energies in eV to five fractional digits, a rounding interval of ±1.84 ×
10⁻⁷ Eh. We use `NOMM` throughout to disable its separate peptide torsion
correction. In PM3 formamide the maximum gradient discrepancy drops from
0.003499 to 4.9 × 10⁻⁸ Eh/bohr with that switch.

### ORCA gradient step

The ORCA 7 manual §3.5 describes analytic gradients. The following probes
are consistent with internal central differences of the integrals at
fixed density using a 0.01 bohr step. The table gives the second atom's
z derivative in Eh/bohr. ORCA SCF columns use displaced **independent**
single points. The frozen column uses the converged Electrolites density
at the original geometry, without reoptimizing it.

| Case | ORCA gradient | Frozen ±0.01 | ORCA SCF ±0.01 | ORCA SCF ±0.0001 | Analytic |
|---|---:|---:|---:|---:|---:|
| MNDO H₂ | 0.048891703 | 0.048891703 | 0.048891703 | 0.048900992 | 0.048900993 |
| MNDO H₂O | 0.023091120 | 0.023091197 | 0.023093264 | 0.023116077 | 0.023116079 |
| MNDO N₂ | −0.053933352 | −0.053933352 | −0.053927391 | −0.053830228 | −0.053830218 |
| PM3 CO | 0.013451664 | 0.013451658 | 0.013466065 | 0.013528250 | 0.013528247 |

Across H₂, water, OH, CO and N₂ for all three models, 60 displaced ORCA
energies give 15 checks at both steps. Maximum absolute differences are
1.07 × 10⁻⁸ between the small-step SCF derivative and our analytic result,
and 7.69 × 10⁻⁸ between the large-step frozen derivative and reported ORCA
gradient. Relaxing the density at the large step misses the reported
gradient by up to 1.44 × 10⁻⁵. These observations constrain the likely
source of the discrepancy without proving the internal ORCA algorithm.

### A discontinuity in hydride overlaps

The [OpenMOPAC bfn routine](https://github.com/openmopac/mopac/blob/13735b584a1a9b2965ec99d5bf039799e829751c/src/integrals/bfn.F90)
changes the Taylor order of $\exp(-b\eta)$ in the Slater integral at
$|b|=1$, where $b=R(\zeta_A-\zeta_B)/2$. Just below 1 it stops after
order 7 and just above 1 it uses order 12. Independent Gauss–Laguerre ×
Gauss–Legendre quadrature in `test_hydride_overlap_diagnostic` agrees with
the native recurrence to 5 × 10⁻¹³. Replacing the exponential in that
quadrature by the indicated polynomial instead reproduces the OpenMOPAC
overlaps within 3 × 10⁻¹² and the six-digit ORCA printout within its
rounding accuracy. Examples for the heavy pₓ and first H 1s overlap are

| Model | Full exponential | Truncated expansion | Printed by ORCA |
|---|---:|---:|---:|
| MNDO SnH₄ | 0.2775402887752 | 0.2775389280223 | no basis |
| PM3 GeH₄, `gelong` | 0.3202704080101 | 0.3202691349038 | 0.320269 |

Substituting just these bond overlaps into the SCF reduces the SnH₄
OpenMOPAC energy error from 3.20 × 10⁻⁶ to 1.06 × 10⁻⁷ Eh and the
elongated GeH₄ error from 2.01 × 10⁻⁶ to 1.70 × 10⁻⁷ Eh. The test
exercises that substitution separately from production calculations.

For tetrahedral PM3 GeH₄ set every Ge–H length to
$R_0\pm h$, $R_0=2/(1.5924319-0.967807)$ bohr. The archive stores both
sides for $h=10^{-3},10^{-4},10^{-5},10^{-6}$ bohr. ORCA's breathing-mode
energy difference quotient changes from +0.20521 at the largest step to
−1.15706 Eh/bohr at the smallest. The two smallest-step energies are
−5.394487300700 and −5.394489614815 Eh. The printed pₓ–s overlaps increase
from 0.313621 to 0.313622 across this tiny stretch. The native quotient
stays between 0.20 and 0.21, varying by less than 5 × 10⁻⁷ Eh/bohr.
The eight diagnostic geometries produce maximum energy differences of
2.74 × 10⁻⁶ Eh against ORCA and 2.86 × 10⁻⁶ against OpenMOPAC, and maximum
gradient differences of 3.42 × 10⁻⁵ and 3.61 × 10⁻³ Eh/bohr respectively.
This behavior is consistent with the observed series cutoff in both
references. Electrolites retains the converged overlap and its derivative
in both profiles. See `test_ge_h_breathing_limit` for the continuity check.

## Reproduction

```bash
python -m pytest -q tests/test_ndo_slater.py tests/test_nddo.py
python -m benchmarks.nddo
python -m benchmarks.nddo --backend gpu
```

To regenerate the reference, set `ORCA` and `MOPAC` to absolute executable
paths. Build OpenMOPAC from the revision in the archive with its default
CMake options. Use the executable-specific runtime environments if needed.

```bash
root="$SCRATCH/nddo-reference"
python -m benchmarks.nddo --inputs "$root"
for input in "$root"/*/calc.inp; do
    (cd "$(dirname "$input")" && "$ORCA" calc.inp > calc.out 2>&1)
done
for input in "$root"/*/job.mop; do
    (cd "$(dirname "$input")" && "$MOPAC" job.mop)
done
python -m benchmarks.nddo --extract "$root" --output "$root/regenerated.json"
python -m benchmarks.nddo --archive "$root/regenerated.json"
```

The loops include the expected missing-basis cases, so run them without
shell exit-on-error. Extraction checks input tokens, termination and
gradient lengths, and treats only ORCA's specific missing-basis diagnostic
as an expected rejection. The parser reads `TOTAL ENERGY` and
`CORE-CORE REPULSION` in eV and `GRADIENTS:KCAL/MOL/ANGSTROM` from the
OpenMOPAC auxiliary file, with 23.060547830619029 kcal mol⁻¹ per eV.
The ORCA data use `.engrad` and the printed high-precision SCF energies.
