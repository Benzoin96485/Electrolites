# Valence MP2 gradients and ORCA 7.0.0 controls

The native derivative covers unscaled canonical RHF-MP2 and UHF-MP2 for
[CNDO, INDO and ZINDO](M6_NDO.md), [MNDO, AM1 and PM3](M6_NDDO.md), and
[ZNDDO/1 and /2](M6_ZNDDO.md). The fitted valence Hamiltonian defines the
energy being differentiated. Its parametrization can already account for
some correlation. Agreement of derivatives does not establish that adding
MP2 improves a particular chemical prediction.

```python
from pyscf import gto
from electrolites.nddo import NDDO

mol = gto.M(atom='N 0 0 0; H 1.013 0 .09; H -.26 1.02 0',
            basis='sto-3g', spin=1, verbose=0)
mf = NDDO(mol, 'AM1', profile='orca7', backend='cpu')
mf.conv_tol, mf.conv_tol_grad = 1.e-13, 1.e-12
mf.run()
window = dict(frozen=(1, 0), nvir=(1, 2))
energy = mf.mp2(**window)
result = mf.mp2_gradient(**window, solver='davidson')
print(energy.e_tot, result.e_tot, result.e_corr_os, result.e_corr_ss)
print(result.gradient, result.correlation_gradient)  # Eh/bohr
print(result.density_correction, result.response_residual)
```

## Interface and limits

- The energy and gradient interfaces use the same orbital counts. `frozen`
  removes the lowest occupied orbitals. `nvir` retains the lowest virtual
  orbitals. Defaults are 0 and `None`, so the entire valence space is active.
  An integer applies to each spin. UHF accepts an independent
  `(alpha, beta)` pair for either keyword, including `None` for all virtual
  orbitals of a spin. CIS continues to use common counts.
- `gradient` is the sum of `ground_gradient` and `correlation_gradient`.
  The latter is the sum of `unrelaxed_gradient` and `response_gradient`.
  The one-electron derivative of the correlation energy is
  `density_correction = unrelaxed_density + response_density` in AO order.
  Its leading axis has length one for the spin-summed RHF derivative and
  two for the separate UHF derivatives. All reported arrays are on the host.
- `solver='dense'` diagonalizes the static orbital Hessian and solves one
  adjoint equation. `solver='davidson'` checks the lowest real curvatures
  by matrix-free Davidson and solves the adjoint by preconditioned CG.
  The latter exposes `diagnostics` with Ritz data, iteration counts and
  the CG residual threshold. Solver controls follow
  [the CIS response](M6_NDO_CIS_GRAD.md#matrix-free-adjoint). Both paths
  keep MP2 doubles in memory. `doubles_memory_mb` estimates workspace and
  the allocation is checked against `mf.max_memory`. This estimate excludes
  BLAS and CUDA library scratch and reserved allocator pools.
- Require a converged canonical determinant with integer occupations and
  a resolved occupied–virtual gap. The SCF residual and largest canonical
  Fock error must be at most $10^{-7}$ Eh. Use tighter SCF controls for
  displacement checks. The default `tol=1e-7` Eh applies to orbital gaps,
  separations at active-window boundaries and unscaled real orbital
  curvatures. Singular or unstable response, including RHF spin breaking,
  is rejected. Degeneracy entirely within a retained or discarded
  subspace is allowed. The reference stability check covers real rotations.
  It does not certify a global minimum or remove UHF spin contamination.
- The curvature reported in the result includes the same energy scaling as
  `mf.stability()`. If there is no occupied–virtual rotation the gap and
  internal curvature are infinite and no response solve is needed.
  A stable one-electron reference or an empty doubles space has zero MP2
  correction. The energy-only interface can evaluate some states rejected
  by the derivative checks.
- `backend='gpu'` uses CuPy for the SCF, compact orbital products, doubles
  amplitudes, density derivatives and response. Parameter evaluation,
  pair integral derivatives and the final Cartesian assembly use the CPU.

## Derivative of the valence model

The SCF metric is the identity. Slater overlap enters the resonance
Hamiltonian. Its derivative belongs in $h'$, with no overlap multiplier
in the variational equations. In each spin block define

$$
G_{ia,jb}=(ia|jb),\qquad
D_{ia,jb}=\epsilon_a-\epsilon_i+\epsilon_b-\epsilon_j.
$$

Here $i,j$ run over retained occupied and $a,b$ over retained virtual
orbitals of their respective spins. Use $H=G$, $w=1$ for the single
opposite-spin block and $H_{ia,jb}=G_{ia,jb}-G_{ib,ja}$, $w=1/4$ for each
like-spin block. RHF combines two identical like-spin terms. The stationary
doubles functional is

$$
L_2=w\big(2\langle T,H\rangle+\langle T,\Gamma(F)T\rangle\big),\qquad
T=-H/D.
$$

$\Gamma(F)$ acts with a positive virtual and a negative occupied Fock
matrix on each of the two legs. Its diagonal canonical form is $D$.
Retaining the *matrix* derivative within each occupied or virtual space
keeps the result invariant under rotations within a degenerate subspace.
At stationarity $E_2=w\langle T,H\rangle$. Its unrelaxed Fock derivative
$U$ on the first leg contains

$$
U_{ac}=w\sum_{ijb}T_{ia,jb}T_{ic,jb},\qquad
U_{ik}=-w\sum_{ajb}T_{ia,jb}T_{ka,jb}.
$$

The second leg gives the matching contribution on its own spin, with
both contributions accumulated in one spin-summed block for RHF. These
contractions have zero trace. The derivative $X=\partial L_2/\partial G$
is $2T$ for opposite spin and $4wT$ for like spin, since like-spin $T$
is antisymmetric under $a\leftrightarrow b$.

### Compact two-electron contractions

In [the implementation](../electrolites/ndo_mp2_grad.py), a product
$Q_{\mu\nu,ia}=C_{\mu i}C_{\nu a}$ has rows only for orbitals on the
same atom. For an AO repulsion matrix $V$ in this ordering,
$G=Q_r^T V Q_s$. The two coefficient derivatives follow from
$(VQ_s)X^T$ and $(VQ_r)X$. The explicit two-electron derivative uses
$Q_r X Q_s^T$. Both directions of each unordered atom pair contribute.
For CNDO, INDO and ZINDO, interatomic Coulomb terms require only the
diagonal AO products. The local one-center tensors still enter $VQ$ and
the coefficient derivatives. The implementation avoids a full AO
four-index derivative and stores the active doubles blocks explicitly.

### Relaxation and nuclear derivatives

For each orbital rotation, differentiate the products above and the term
$U:F$ with fixed MO components of $U$. This includes the rotation of $U$
and the SCF potential induced by the rotation of the occupied density.
The resulting antisymmetric orbital derivative supplies the right-hand
side of the [shared adjoint](../electrolites/_ndo_grad.py). First eliminate
occupied–occupied and virtual–virtual rotations across window boundaries
using their canonical energy differences. Their induced Fock potential
contributes to the full occupied–virtual right-hand side. Solve one
untruncated static response equation to form the remaining part of the
density correction $W$. See the [adjoint conventions](M6_NDO_CIS_GRAD.md#adjoint-response)
for the factors of two and signs. For a Cartesian component $x$,

$$
E^x = E_{\rm SCF}^x +
\sum_\sigma (U_\sigma+W_\sigma):F_\sigma^{[x]}+
\sum_{rs}(Q_r X_{rs} Q_s^T):V^{[x]}.
$$

The bracketed derivatives hold the reference density fixed. They include
the explicit geometry dependence of core attraction, resonance and
repulsion integrals. The ground-state term includes nuclear repulsion.
The analytic derivative integrates directly with the family-specific
pair expressions, including modified interactions, core charges and d
orbitals where the underlying model provides them.

## Independent validation

[The tests](../tests/test_ndo_mp2_grad.py) exercise all 14 models, using
the method variants 1, 2 and S for CNDO, INDO and ZINDO, both ZNDDO
variants and MNDO, AM1 and PM3. Additional cases include ScF₃, Cu₂Cl₂,
its open-shell cation, formaldehyde, custom interactions, a separate
MOPAC parameter profile and UHF constrained to the RHF limit. The metal
calculations test internal differentiation, with no claim of a uniquely
preferred physical state. A symmetric one-electron perturbation checks
the relaxed density correction against reoptimized correlation energies.
Equal and opposite one-electron perturbations of the two spin channels
also check the spin-density response against conventional UHF-MP2
energies from PySCF. Another test blocks dense orbital-Hessian and full
MO-integral builders on the iterative path. Other tests reject inconsistent references,
split degenerate windows, unstable determinants and unconverged CG solves.

The [replay](../benchmarks/ndo_mp2_grad.py) uses independent ground-state
SCF and energy-only MP2 evaluations at $-2h,-h,h,2h$. For native checks
$h=0.00035$ bohr in a reproducible normalized random Cartesian direction.
Maximum-overlap occupation tracking starts from the central determinant.
Each retained occupied and virtual space and the entire occupied space
must have a minimum singular value of at least 0.99 against the central
space. Displaced points use the energy API, bypassing the derivative's
orbital product and density machinery.

A separate [PySCF control](../benchmarks/_ndo_mp2_proxy.py) expands dense
central AO integrals, independently solves the density fixed point and
uses conventional MP2 with explicit lists of excluded spin orbitals. It
shares the underlying valence AO integrals but bypasses the valence SCF
driver, MO transform and post-SCF formulas. The maximum total-energy
difference was $1.43\times10^{-14}$ Eh across 42 full and 28 truncated
calculations. The existing [determinant tests](../tests/test_ndo_post.py)
also check individual double-excitation couplings.

### Closed-form hydrogen check

For H₂ with identical 1s Slater functions, let $t=\zeta R$. In the
non-spectroscopic CNDO, INDO, ZINDO and ZNDDO variants use

$$
\begin{aligned}
h_{AB}&=-\beta e^{-t}(1+t+t^2/3), \quad \Gamma=5\zeta/8,\\
\gamma&=\frac{1-e^{-2t}(1+11t/8+3t^2/4+t^3/6)}R,\\
\Delta&=\epsilon_u-\epsilon_g=\gamma-2h_{AB},
\qquad G=(gu|gu)=(\Gamma-\gamma)/2,\\
E_{\rm HF}&=2U_s+2h_{AB}+\Gamma/2-3\gamma/2+1/R,\qquad
E_2=-G^2/(2\Delta).
\end{aligned}
$$

Differentiating the sole opposite-spin double gives

$$
E' = 2h'_{AB}-3\gamma'/2-1/R^2+
\frac{G\gamma'}{2\Delta}
+\frac{G^2(\gamma'-2h'_{AB})}{2\Delta^2}.
$$

The test evaluates these expressions directly at 1.10, 1.45 and 1.62
bohr for all eight variants and checks both the correlation and total
derivatives. In particular, a common shift of $U_s$ changes $E_{\rm HF}$
by twice the shift. The orbitals, gap, correlation energy and Cartesian
derivatives are invariant.

## ORCA 7.0.0 printing controls

The [ORCA 7 semiempirical chapter](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/semiempirical.html)
describes `DoMP2 true` for the energy. The [earlier 39 failures](M6_NDO.md#mp2-program-termination)
are reproducible with the local serial Linux AVX2 executable. LEANSCF
stops during output with `cannot recover matrix(calc.SP12.tmp)`. A zero
process exit code alone missed this failure. Retaining the complete deck
and inserting only the `%output` line below before the coordinates let
**all 39 runs finish**. The old records are unchanged.

```text
%method Method AM1 DoMP2 true end
%output Print[P_Loewdin] 0 end
* xyz 0 1
O 0 0 0
H .961 0 .02
H -.26 .904 .03
*
```

Three AM1 probes per alternative isolate the output selection. Suppressing
Mulliken alone or explicitly enabling Löwdin still failed on H₂, H₂O and
NH₂. `! NoPop` and `! MiniPrint` both worked. With the Löwdin line
present, selecting the in-core `%mp2 Q1Opt 1 end` algorithm also worked.
The 35 extended decks gave maximum absolute differences of 4.17 µEh
in the total energy and 0.682 µEh in correlation. The four minimal
decks gave 2.85 µEh and 5.17 µEh, respectively. The extrema can occur
on different molecules. All these comparisons use the original SCF
controls on the external side.

### Energy definitions and spin windows

For every completed external run, the replay compares the final
single-point energy with $E_{\rm SCF}+E_2$. It takes $E_2$ from the
difference of the longer printed total and SCF energies and checks it
against the rounded MP2 line. Where available, the two like-spin pair
sums supply SS and the unlike-spin sum supplies OS. Gradients use
unscaled energies with no heat-of-formation offsets. External displacements
use the printed Ångström coordinates and 0.5291772083 Å/bohr. The NDDO
family uses the `orca7` parameter profile.

The full-space controls use `NoFrozenCore`. An `EWin` line alone left
the full energy unchanged in the six water and NH₂ tests with default
core selection. Removing `NoFrozenCore` and explicitly selecting
`FrozenCore FC_EWIN` activated the cutoff. This AM1 NH₂ input fragment
freezes one alpha orbital and no beta orbitals. It retains one alpha
virtual and two beta virtuals.

```text
%method Method AM1 DoMP2 true FrozenCore FC_EWIN end
%mp2 EWin -1.12,0.18 end
%output Print[P_Loewdin] 0 end
```

| Model | Lower limit for equal frozen counts | NH₂ asymmetric lower limit | H₂O upper limit | NH₂ upper limit |
|---|---:|---:|---:|---:|
| AM1 | −1.00 | −1.12 | 0.18 | 0.18 |
| ZINDO/1 | −1.00 | −1.20 | 0.51 | 0.48 |
| ZNDDO/1 | −1.00 | −1.32 | 0.51 | 0.50 |

Limits are in Eh. All equal-count cases freeze one occupied orbital per
spin. The water windows retain one virtual orbital. The NH₂ windows
retain one alpha and two beta virtuals. Applying the AM1 upper cutoff
of 0.18 Eh to ZINDO/1 or ZNDDO/1 excluded every virtual in the tested
geometries. The archive preserves those four MP2 terminations separately
from the Löwdin failures.

## ORCA 7.0.0 EnGrad discrepancy

The 42 full-space probes cover the Cartesian product of all 14 methods
and H₂, H₂O, NH₂. The nine window probes use the table above. Each
derivative displaces atom 2 along $z$ for H₂ and $x$ for H₂O and NH₂.
All five energies belong to separately launched external calculations.
For the four-point estimate use $h=0.001$ bohr and

$$
E'_{4}=\frac{E(-2h)-8E(-h)+8E(h)-E(2h)}{12h}.
$$

The table gives maximum absolute differences. Energy units are Eh and
gradient units are Eh/bohr. The 147 distinct native checks include 42
full spaces, 84 common-count windows, 17 spin-specific windows and four
hydrogen shifts. Six external windows reuse an existing native check.

| Comparison | Cases | CPU | A100 |
|---|---:|---:|---:|
| Total derivative vs reoptimized native four-point difference | 147 | 1.37e−9 | 1.31e−9 |
| Correlation derivative vs reoptimized native four-point difference | 147 | 1.35e−9 | 1.35e−9 |
| Dense vs iterative derivative, largest Cartesian difference | 147 | 1.84e−12 | 1.84e−12 |
| Total energy vs ORCA, full space | 42 | 2.32e−6 | 2.32e−6 |
| Correlation energy vs ORCA, full space | 42 | 1.28e−8 | 1.28e−8 |
| Total derivative vs ORCA four-point difference, full space | 42 | 1.03e−7 | 1.03e−7 |
| Correlation derivative vs ORCA four-point difference, full space | 42 | 8.38e−8 | 8.38e−8 |
| Total energy vs ORCA, FC_EWIN | 9 | 2.18e−6 | 2.18e−6 |
| Correlation energy vs ORCA, FC_EWIN | 9 | 5.89e−9 | 5.89e−9 |
| Total derivative vs ORCA four-point difference, FC_EWIN | 9 | 1.52e−7 | 1.52e−7 |
| Correlation derivative vs ORCA four-point difference, FC_EWIN | 9 | 6.89e−8 | 6.89e−8 |

Two-point differences with the same $h$ gave maximum deviations of
$7.61\times10^{-7}$ and $7.72\times10^{-7}$ Eh/bohr for the full and
windowed total derivatives. The small residual differences in the
external energies and slopes remain. Although the tight inputs request
`TolG 2e-9` and `TolErr 1e-9`, some printed final diagnostics appear
inconsistent with those tolerances. AM1 water prints 0.73273 for both
the last orbital gradient and DIIS error. The archive retains these
values when present. We rely on displacement and independent controls
instead of inferring convergence quality from configured tolerances.

Across all 42 probes, the energies of both `EnGrad` runs equaled the
corresponding single-point energy to the printed 12 decimal places.
Nevertheless each direct gradient component differed from ORCA's own
four-point slope by between 0.00565 and 1.147 Eh/bohr. Adding
`Z_Tol 1e-10` and `PrintBasis` changed the chosen components by at most
$2.07\times10^{-6}$ Eh/bohr. Selected values follow in Eh/bohr.

| Method, molecule | EnGrad | Tight EnGrad | ORCA four-point | Native analytic | Gaussian control |
|---|---:|---:|---:|---:|---:|
| AM1 H₂O | +0.32237149 | +0.32237151 | −0.00338337 | −0.00338339 | +0.32237151 |
| AM1 NH₂ | +0.15072464 | +0.15072287 | +0.01269810 | +0.01269810 | +0.15072287 |
| CNDO/S H₂O | +0.20765166 | +0.20765154 | −0.93861972 | −0.93861973 | +0.20765154 |
| ZNDDO/1 H₂ | −0.10411686 | −0.10411686 | +0.06441232 | +0.06441232 | −0.10411686 |
| ZNDDO/2 H₂ | −0.21005574 | −0.21005574 | +0.06441232 | +0.06441232 | −0.21005574 |

### Independent substitution of auxiliary Gaussian derivatives

The external runs print a small Gaussian basis. To test whether the
reported derivatives follow these auxiliary integrals, the control
starts from central valence $h_0,V_0,E_{\rm nuc,0}$ and $S_0=I$. It
perturbs *only* these arrays by Gaussian integral differences at
$\pm 5\times10^{-5}$ bohr. For example,

$$
S_{\rm ctrl}(R_0+x)=I+S_{\rm G}(R_0+x)-S_{\rm G}(R_0).
$$

The same prescription applies to the kinetic plus nuclear attraction
matrix, AO repulsions and nuclear repulsion. Use the printed exponents
and coefficients, removing the primitive normalization already included
in the coefficients before passing them to PySCF. Nuclear terms use the
valence core charges. An independent density fixed-point solve checks
both the absolute residual and proximity to the original determinant.
PySCF conventional MP2 then supplies the perturbed energy.

The finite differences of this artificial energy reproduced all **336**
tight `EnGrad` components to within $3.00\times10^{-7}$ Eh/bohr.
Replacing effective core charges by the full nuclear charges in the AM1
water control missed its chosen component by 0.917 Eh/bohr. This is
evidence for a derivative path using Gaussian integral changes. It does
not identify an internal implementation or establish behavior on other
versions. The native derivative uses only valence model integrals.

### Independent on-site shift

A second control needs only H₂, the printed 1s Gaussian contraction and
the closed form above. Shifting both $U_s$ by $\delta$ changes the
valence one-electron matrix by $\delta I$. If the derivative instead
uses a changing Gaussian metric, $S'_{gg}=s'$ and $S'_{uu}=-s'$, where
$s'$ is the derivative of the interatomic Gaussian overlap. The
occupied energy derivative changes by $-\delta s'$ and the virtual by
$+\delta s'$. The double's integral derivative is unchanged. The net
change in the reported slope predicted by this metric is

$$
\Delta E'_{\rm ctrl}= -\left(2-\frac{G^2}{\Delta^2}\right)\delta s'.
$$

For H₂ at 0.75 Å, change `P[1,0]` from −7 to −20 eV. Here
$\delta=-13/27.2113834$ Eh and the overlap difference uses $10^{-5}$
bohr. A separate ORCA energy difference uses $10^{-4}$ bohr.

| Method | Change in direct EnGrad | Metric prediction | Absolute change of ORCA energy slope |
|---|---:|---:|---:|
| CNDO/2 | −0.319122275082 | −0.319122275080 | < 6e−13 |
| ZNDDO/1 | −0.319463112445 | −0.319463112443 | < 6e−13 |

All values are in Eh/bohr. The native slope is unchanged and agrees with
the four individual ORCA energy differences to $1.34\times10^{-9}$
Eh/bohr. No coefficient was fitted to an external gradient.

## Reproduction

The [compact archive](../benchmarks/data/ndo_mp2_grad.json) contains 459
outputs. The [input generator](../benchmarks/_ndo_mp2_archive.py) reuses
the exact original decks for the paired tests. The four directories
contain 141 printing and central cases, 207 gradient and displacement
cases, 66 tighter-gradient, shift and cutoff controls, and 45 spin-window
calculations. There were 410 normal terminations, 45 LEANSCF failures and
four empty-virtual-space errors. The extractor checks the executable
version, input file, echoed input, failure signatures or normal
termination, energy components and gradient file consistency. It retains
only the scalar data, gradients and auxiliary basis needed for replay.

Run these commands from the repository root. The CPU replay uses PySCF
and SciPy. The GPU replay additionally requires CuPy and CUDA.

```sh
python -m pytest -q tests/test_ndo_mp2_grad.py
python -m benchmarks.ndo_mp2_grad --native --auxiliary
python -m benchmarks.ndo_mp2_grad --native --backend gpu
```

Add `--verbose` to list the individual differences. The auxiliary Gaussian
control runs on CPU only. The GPU replay exercises the native gradients
and all reoptimized native differences on that backend.

To regenerate the external controls on a compute node with a licensed
ORCA 7.0.0 installation, set `ORCA` to the executable's absolute path.
Choose a fresh scratch directory and a new output path. Each deck has its
own directory. The shell loop continues after the recorded failures so
the extractor can validate their signatures.

```sh
work=$(mktemp -d "$SCRATCH/ndo-mp2.XXXXXXXX")
python -m benchmarks.ndo_mp2_grad --inputs "$work/cases"
for dir in "$work"/cases/*/*; do
    (cd "$dir" && "$ORCA" calc.inp > calc.out 2>&1) || echo "Review $dir"
done
python -m benchmarks.ndo_mp2_grad --extract "$work/cases" --output "$work/results.json"
python -m benchmarks.ndo_mp2_grad --archive "$work/results.json" --native --auxiliary
```
