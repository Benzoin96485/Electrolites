# GFN0-xTB in ALPB solvents (A12, C04)

[Native GFN0](M6_GFN0.md) accepts all 25
[named ALPB solvents](../electrolites/gfn_data.py), with the
[GFN-FF solvent tables selected for level 0 by xTB 6.8.0](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/solv/model.f90#L352-L385).
It uses the same optional verified archive as gas GFN0. No separate
tblite data archive is needed. The separate [xTB GFN0 COSMO option](M6_GFN0_COSMO.md) uses
a different parameter selection with the same P16 kernel.
The [GFN1/2 solvation page](M6_GFN_ALPB.md)
describes the P16 kernel, surface quadrature and reference states.

```python
from pyscf import gto
from electrolites.gfn0 import GFN0
from electrolites import xtb

mol = gto.M(atom='O 0 0 0; H .961 0 .015; H -.251 .927 -.06', verbose=0)
mf = GFN0(mol, solvent='water').run()
print(mf.e_tot, mf.components, mf.gradient())
print(mf.charges, mf.charge_stability())
change = xtb.solvation(mol, 0, backend='native', solvent='water', grad=True)
print(change.energy, change.gradient)
```

`change` is the fixed-geometry solution minus gas energy and gradient,
including the change in EEQ charges and orbital energies. `state='gsolv'`
is the default. `'bar1mol'` and `'reference'` add geometry-independent
terms at 298.15 K. `device='cuda'` uses double precision. The native
gradient differentiates the implemented energy, including all solvent
terms. For `backend='xtb'` with GFN0/ALPB the external analytic gradient
remains disabled. Use `grad='central'` to differentiate that executable's
energies. The isolated-ion energy convention itself differs, as shown below.

**Scope.** The GFN-FF parameters were selected to reproduce the external
model. Verification of this selection and its derivatives does not establish
hydration accuracy. In particular, an invertible constrained charge system
can have negative curvature. Inspect the charges and `charge_stability()`
before interpreting results. The [GFN0 energy solver](../electrolites/gfn0.py)
returns the direct stationary solution even when that diagnostic is negative.
The stability check uses a dense CPU eigensolve on the neutral transfer
subspace, repeating it for D4 only when `dispersion=True`. It measures the
EEQ quadratic, independent of the subsequent band energy.

## Derivative of the coupled charge solution

Use the [ALPB energy model](https://doi.org/10.1021/acs.jctc.1c00471)
with the GFN0 Gaussian Coulomb matrix $J$, linear charge term $u$, P16
reaction matrix $K$ and surface-dependent hydrogen-bond coefficients $h$.
Write $D=\operatorname{diag}(h)$. The direct charge equations and their
stationary energy are

```math
M=\begin{pmatrix}J+K+2D&1\\1^T&0\end{pmatrix},\qquad
M\binom{q}{\lambda}=\binom{-u}{Q},\qquad
E_c=u^Tq+\tfrac12q^T(J+K+2D)q.
```

Add cavity surface energy, the standard-state shift, band free energy,
repulsion, short-range and D4 terms. The D4 EEQ problem is separate
and remains gas-phase. The xTB `electrostat energy` line is compared to
the sum of native `electrostatic`, `electrostatic_solvation`,
`hydrogen_bond`, `cavity` and `shift`. The printed `-> Gsolv` field can be
zero even when the solution energy and charges differ from gas.

At fixed total charge the direct solvent derivative of $E_c$ is
$q^T K' q/2+q^T D'q$. The band energy also changes through $q$. Define
$p_i=\operatorname{Tr}(P\,\partial H_0/\partial q_i)$ and solve
$M(z,\eta)^T=(p,0)^T$. Differentiating the charge constraint adds
$-z^T(K'+2D')q$ to the band derivative, besides the gas terms evaluated
at the solution charges. Here primes indicate a single coordinate
derivative. The [production implementation](../electrolites/_gfn0_model.py)
differentiates the entire charge solve. The
[diagnostic](../benchmarks/gfn0_alpb.py) separately builds $M$ in NumPy,
solves for $z$, and contracts the derivatives of $K$ and $h$.

## Why the reported external gradient differs

The comparison applies to the external `otool_xtb` 6.8.0
(`4b8c987066c7e9bd0c2b727ce026fb9a581c273a`) in ORCA 7.0.0.
The four matching [ORCA driver controls](../benchmarks/data/xtb_orca7.json)
reproduce the standalone gradient. This isolates the discrepancy to the
external path and leaves ORCA's native GFN1/2 outside the assessment.

1. The [EEQ charge solve](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/eeq_model.f90#L1154-L1209)
   uses the solvent matrix. In the
   [derivative dispatch](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/solv/gbsa.f90#L1106-L1124),
   the Still kernel is handled but the P16 branch is empty. Both the direct
   and response contributions of $K'$ are therefore absent.
2. The [hydrogen-bond routine](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/solv/gbsa.f90#L1127-L1154)
   adds $D'q$ to the derivative buffer. This is sufficient for the direct
   contraction with $q$. The [charge derivative](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/eeq_model.f90#L1228-L1290)
   reuses that buffer. Since the charge matrix contains $2D$, its derivative
   requires another $D'q$.

This predicts a signed discrepancy with no adjustable constants,

```math
g_\text{native}-g_\text{external}
= \tfrac12 q^T K' q - z^T K' q - z^T D' q .
```

For the first H x coordinate in the water example, in Eh/Bohr,

| Quantity | Water solvent | Hexane solvent |
|---|---:|---:|
| External printed gradient | −0.010935450919 | −0.002722007690 |
| Explicit P16 term | −0.011643166339 | −0.001493808338 |
| Band response to P16 | +0.012302772897 | +0.001385800108 |
| Remaining half of the band response to hydrogen bonding | +0.003050113534 | 0 |
| Native analytic gradient | −0.007225730833 | −0.002830015918 |
| Five-point difference of external energies | −0.007225731249 | −0.002830022417 |

Across 173 successful central molecular calculations, max $|\Delta E|$
is 6.92e−11 Eh. The largest Cartesian gradient discrepancy is 0.0153132
Eh/Bohr for the CoH probe. Removing the three predicted contributions
leaves at most 7.01e−11 Eh/Bohr. Ten independent external five-point
checks use atom 2 along x at ±0.001 and ±0.002 Bohr, including radicals,
a cation, Yb₂H, and solvents with and without hydrogen bonding. The
largest discrepancy with the finite difference is 6.50e−9 Eh/Bohr for
the native derivative and 0.004801 Eh/Bohr for the external gradient.
No fitted correction is applied to native results.

## Isolated ions and the paired-ion control

For a single atom, $q=Q$ and $c=0$ exactly. Let $a$ be the atomic
radius, $b$ the Born radius, $\beta=0.571412/\epsilon$ and
$k=(1/\epsilon-1)/(1+\beta)$. The charge-dependent energy is

```math
E_c=\chi Q + \tfrac12 Q^2\left(\gamma+\sqrt{2/\pi}/w\right)
+\tfrac12 Q^2 k(1/b+\beta/a)+hQ^2 .
```

The external [single-atom branch](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/eeq_model.f90#L1114-L1119)
returns the requested charge but zero charge energy. Its solution retains
the cavity and shift. The gas calculation retains the EEQ self energy,
so the error also appears in a solution-minus-gas energy. The native
model evaluates the same quadratic at every atom count.

| Ion | Solvent | Gas EEQ (Eh) | Polar (Eh) | Hydrogen bond (Eh) | Native minus external (Eh) |
|---|---|---:|---:|---:|---:|
| Cl⁻ | water | −1.183565036 | −0.112200749 | −0.006627749 | −1.302393535 |
| Cl⁺ | water | +1.766254964 | −0.112200749 | −0.006627749 | +1.647426465 |
| Mg²⁺ | water | +4.003223379 | −0.399940809 | 0 | +3.603282570 |
| Cl⁻ | acetonitrile | −1.183565036 | −0.086914312 | 0 | −1.270479348 |
| Mg²⁺ | hexane | +4.003223379 | −0.213903040 | 0 | +3.789320338 |

This expression accounts for all 38 single-atom solution records to
2.78e−12 Eh, including Cl, Mg and Na at 11 charge states in water,
acetonitrile and hexane. Opposite charges isolate the odd $\chi Q$
part. In a separate internal test the hydrogen-bond coefficients are
zeroed, keeping all radii, surface terms and shifts fixed while varying
$\epsilon$ through 80.2, 1.01, 1.0001 and 1. The polar contribution
vanishes at 1 and the entire gas EEQ term survives.

A second control uses two identical Cl⁻ or Mg²⁺ ions at $r=120,420,900$
Bohr. Symmetry fixes each charge at $Q$. Beyond all neighbor cutoffs,
the size of two equal spheres is $A=[a^2(a^2+r^2/1.6)^2]^{1/6}$ and
$f=r+b(1+1.028r/(16b))^{-16}$. The total charge energy is

```math
2E_\text{gas EEQ}^\text{atom} + Q^2/r +
Q^2 k (1/b + 1/f + 2\beta/A) + 2hQ^2 .
```

The molecule has two cavity terms but one state shift. Its size term
also differs from the sum of isolated shifts in the infinite-separation
limit. Accounting for both, the 18 external pair records retain the
self energies and agree with this expression to 1.03e−8 Eh, consistent
with [gas-phase near-zero CN rounding](M6_GFN0.md#checks-and-limits).
The printed second-atom z derivative equals $-Q^2/r^2$ within 4.45e−13
Eh/Bohr. Direct differentiation of $1/f+2\beta/A$ supplies the missing
part, agreeing with the native pair gradient to 1.13e−17 Eh/Bohr on CPU.

## Numerical conditioning versus charge stability

In RbH at 3.74971379 Bohr in water, the executable reports
`eeq_chrgeq_gbsa: Coulomb matrix is singular, cannot solve lin. eq.`
The same error occurs at 3.8, 4.1 and 4.3 Bohr. The seven additional
points from 4.5 to 7 Bohr succeed. The
[OBC expression](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/solv/born.f90#L76-L98)
has zero radius offset in all 25 GFN-FF parameter sets. With $x$ the
OBC polynomial, $s$ the solvent scale and $a$ the atomic radius, the
effective radius is $B=sa/(1-\tanh x)$. For H in the first geometry,
$x=31.3611$ and binary64 rounds $\tanh x$ to one. A scalar 75-digit
calculation gives $B=2.69786\,10^{27}$ Bohr. The resulting KKT matrix
has 2-norm condition number 3.18 and the constrained EEQ curvature is
+0.72593 Eh/e². The failure is consistent with loss of precision before
the charge solve.

For zero-offset GFN0 we compute $\log B=\log(sa/2)+\log(1+\exp(2x))$
using a stable log sum. With $u=1/\sqrt{B_iB_j}$ the P16 factor becomes
$u/[ru+(1+1.028ru/16)^{-16}]$. This keeps the large-radius limit finite.
Near the estimated binary64 rounding boundary at 4.415180257 Bohr,
the independent high-precision radii and native radii agree within
1.04e−13 relative on CPU. The derivatives at ±10⁻⁶ Bohr around the
boundary are −0.00185906973 and −0.00185905815 Eh/Bohr. The force
difference shrinks tenfold on each tenfold step reduction from 10⁻⁴
to 10⁻⁶ Bohr. These extreme radii are numerical stress cases, without
a physical interpretation as molecular sizes.

Conversely, symmetric H₂ in water has zero EEQ charges but a
fixed-charge curvature of −0.0786533 Eh/e². A transfer along
$(1,-1)/\sqrt{2}$ decreases the charge quadratic. The direct solution
is a stationary point with no finite charge minimum in that direction.
In NH₄⁺ the smallest curvature is +0.0244832 Eh/e², but the nitrogen
charge reaches −3.55865 e. Treat these systems as equation checks.
Agreement with a reference gradient cannot resolve such model limitations.

## Reproduction

```bash
python -m benchmarks.gfn0_alpb --fd
python -m benchmarks.gfn0_alpb --device cuda --fd
python -m pytest -q tests/test_gfn0.py tests/test_gfn0_alpb.py
python -m benchmarks.gfn0_alpb --run /path/to/otool_xtb --jobs 4 \
    --work /scratch/fresh --out /scratch/gfn0_alpb.json
python -m benchmarks.gfn0_alpb --extract --work /scratch/fresh \
    --out /scratch/checked.json
```

The [290 records](../benchmarks/data/gfn0_alpb.json) include 173 central
molecular comparisons, 38 isolated atoms and ions, 18 separated pairs,
17 corresponding gas controls, 40 external displacements and four retained
RbH failures. The [tests](../tests/test_gfn0_alpb.py) include the reference
state, single-sphere and two-sphere limits, the missing-response prediction,
charge stability, the RbH threshold and the external gradient guard.

Five-point directional checks cover all 250 central geometries, including
those where the external calculation failed. With a fixed displacement
of 0.001 Bohr the maximum CPU error is 7.80e−8 Eh/Bohr. The 230-point
surface quadrature drops visibility at or below 10⁻⁶. Even reducing the
step can cross a cutoff. In water/hexane, the error at 0.0001 Bohr
is 4.32e−8 Eh/Bohr. An independent geometry-only check starts at
0.0001 Bohr and halves the step until all five points retain the same
visibility mask. Four halvings are needed for water/hexane and then the
error is 1.93e−10 Eh/Bohr. This selection uses no gradient information.
The raw fixed-step errors remain in the replay output. Derivatives
exactly at a change of visibility mask are outside the smooth regime.

| Maximum absolute discrepancy | CPU | CUDA A100 |
|---|---:|---:|
| Native directional FD5, fixed 0.001 Bohr (Eh/Bohr) | 7.80e−8 | 7.80e−8 |
| Native directional FD5, fixed mask (Eh/Bohr) | 5.47e−10 | 5.58e−10 |
| Native analytic versus external FD5 (Eh/Bohr) | 6.50e−9 | 6.50e−9 |
| External gradient after the three diagnostic terms (Eh/Bohr) | 7.01e−11 | 7.01e−11 |
| Isolated-ion discrepancy after the three energy terms (Eh) | 2.78e−12 | 2.78e−12 |
