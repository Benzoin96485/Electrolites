# Why the RHF CVS-IP water energy differs from ORCA 7.0.0

At the [water control](M3_CVS_GRAD.md#orca-700-controls), Electrolites
and a direct PySCF projection give 19.96712083376 Eh. ORCA 7.0.0 MDCI
reports 19.96715705061 Eh from its total energies. The difference of
$3.622\times10^{-5}$ Eh is much larger than the discrepancy on removing
CVS. **The external results are consistent with a contribution from
core-containing doubles into valence single-hole rows that depends on
the order of the occupied orbitals.** This explains the energy scale,
the intermediate solver iterations and a change across a valence orbital
crossing. A smaller contribution comes from terminating the iteration.

Electrolites keeps the two-sided projection. All alternative matrices
below are confined to the [diagnostic](../benchmarks/cvs_ip_projection.py).
The comparisons identify an effective action on the sampled vectors.
External output cannot uniquely identify a source implementation, the
cause of an omitted projection, or the behavior of other versions,
solvers or spin references.

## A distinguishing matrix element

Let $J$ be the full spin-adapted RHF IP-EOM-CCSD Jacobian in the basis
of singles $r_i$ and doubles $t_{jk}^a$. Indices are zero-based canonical
spatial MO columns. The two hole indices are ordered. The calculations
correlate all occupied orbitals in the ground state. For one selected
core $c$, the [standard CVS projector](M3_CVS.md#projection-and-solver)
retains $r_c$ and all $t_{jk}^a$ with $j=c$ or $k=c$, including $j=k=c$.
This is the at-least-one-core-hole convention discussed by
[Halbert et al., Sec. II B](https://arxiv.org/pdf/2011.08549#page=4).
Diagonalizing $PJP$ removes all other rows and columns.

For the diagnostic, start with **all** single holes and the same retained
doubles. Keep the ordinary core single and double rows on these columns.
For each noncore single output $i\ne c$ set

$$
 A_{i,l}=0 \quad\text{for every single }l,\qquad
 A_{i,jk^a}=\mathbf{1}_{\max(j,k)>i}\ J_{i,jk^a}.
$$

For $c=0$, both orders $(0,k)$ and $(k,0)$ contribute for $k>i$.
A noncore single created in this way can feed back into the core single
and double rows on a later application. Zeroing every noncore single
after the full action eliminates this feedback. A partial zeroing during
an ordered accumulation could leave such a block. The rule contains no
fitted parameters, orbital energies or molecular labels.

This form makes several predictions.

* A single-hole initial guess gives the same first action as strict CVS.
  After doubles enter the trial space the second residual can differ
  while its Ritz energy is still unchanged.
* With one occupied orbital the two spaces coincide. With two occupied
  orbitals and $c=0$, no pair satisfies $\max(j,k)>1$. On the accessible
  subspace the two actions still coincide.
* With three occupied orbitals and $c=0$, only the single $i=1$ can
  receive the terms $(0,2)$ and $(2,0)$. In linear centrosymmetric H₆
  that single has opposite parity to the core and the scalar Hamiltonian
  decouples it. In linear BeH₂ it has the same parity. Both controls have
  six electrons.
* Exchanging two valence labels leaves the strict pole invariant.
  The additional block can change, even if the orbitals and $J$ have
  merely been relabeled.

## Independent solver histories

The [ORCA driver](../benchmarks/cvs_ip_projection_orca.py) uses
[core IP with `DoCore` and `DoCVS`](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/eomcore.html).
`DoLanczos true` removes the preconditioner. `PrintLevel 3` records every
Ritz energy and squared residual. The [solver manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/eom.html)
describes these controls and the squared-norm convergence criterion.
The [archive](../benchmarks/data/cvs_ip_projection_orca7.json) includes
the CCSD and final total energies, printed threshold and complete
iteration sequences.

The independent calculation builds each column with PySCF's full
right action. Start with the unit core single, use metric Arnoldi, select
the Ritz vector with the largest initial overlap, and stop at the first
squared residual below $10^{-8}$. No iteration count is supplied. In
these packed coordinates the metric giving the unprojected histories is

$$
 \|(r,t)\|_G^2 = r^\mathsf{T} r +
 \tfrac12 \sum_{jka} t_{jk}^a(2t_{jk}^a-t_{kj}^a).
$$

For the 480-component cc-pVDZ water Jacobian, strict CVS retains 172
components. Keeping the other four singles gives 176. On the first
application ORCA reports 20.553691963667 Eh and 0.692287026518 for the
squared residual. The strict and ordered matrices reproduce both to
$2\times10^{-9}$. Both also give 20.28084973065 Eh on the second step.

| Water, cc-pVDZ | Second squared residual | Third Ritz energy, Eh |
|---|---:|---:|
| ORCA, CVS | 1.315393232177 | 19.992291401877 |
| Strict CVS | 1.315269104191 | 19.992422374585 |
| All single-hole rows unchanged | 1.316661760025 | 19.991416336837 |
| Extra block with $(0,k)$ only | 1.315435462417 | 19.992251573245 |
| Extra block with $(k,0)$ only | 1.315272190348 | 19.992424242294 |
| Extra block with both orders | 1.315393231650 | 19.992291401684 |

For the 19 water CVS iterations the maximum Ritz energy difference
with both orders is $8.37\times10^{-10}$ Eh. The maximum absolute
squared residual difference is $1.44\times10^{-8}$. The following
rows use the same rule. The direct column subtracts the last ORCA
Ritz energy from a fully diagonalized **strict** pole. The last column
compares all iterations with the extra block.

| System | Basis | Steps | Direct difference, Eh | Max Ritz difference, Eh |
|---|---|---:|---:|---:|
| He | cc-pVDZ | 2 | +1.26e-12 | 1.26e-12 |
| HeH⁺ | cc-pVDZ | 6 | +3.05e-9 | 3.05e-9 |
| Be | STO-3G | 1 | +8.46e-12 | 8.46e-12 |
| LiH | STO-3G | 7 | +4.12e-11 | 1.74e-10 |
| H₄ | STO-3G | 4 | +2.15e-9 | 2.19e-9 |
| H₆ | STO-3G | 6 | −1.42e-9 | 2.45e-9 |
| BeH₂ | STO-3G | 7 | −3.11e-6 | 7.27e-10 |
| H₂O | STO-3G | 9 | −5.80e-6 | 8.19e-10 |
| H₂O | 6-31G | 16 | −3.36e-5 | 8.50e-10 |
| H₂O | cc-pVDZ | 19 | −3.60e-5 | 8.37e-10 |

Three held-out molecules, CO, H₂CO and CH₃F, test both 1s cores in
STO-3G. All 98 Ritz energies across these six jobs agree within
$3.47\times10^{-9}$ Eh. For the second core, replacing $\max(j,k)$ by
the spectator index alone changes the maximum discrepancy to
$1.90\times10^{-6}$ Eh for CO and $1.52\times10^{-6}$ Eh for H₂CO.
For $c=0$ these two choices are indistinguishable.

Including the two water bends below, 18 projected histories and 12
unprojected controls match in length. The largest energy discrepancy
over their 332 steps is $7.56\times10^{-9}$ Eh. Two additional CVS
probes, symmetric NH₃ and CH₄, have degenerate occupied subspaces whose
internal axes were not aligned between programs. In one run the last
Ritz energies agreed to $1.1\times10^{-9}$ Eh but intermediate
differences reached $2.85\times10^{-3}$ and $1.91\times10^{-3}$ Eh.
Replacing occupied columns 2 and 3 by their normalized sum and difference
in the independent calculation changed intermediate ordered Ritz
energies by up to $1.79\times10^{-3}$ and $1.24\times10^{-2}$ Eh in
one run. Strict trajectories changed by less than $10^{-12}$ Eh.
The driver reports these probes separately. Their numerical differences
depend on the original axes. A specific orbital frame inside ORCA cannot
be inferred from this comparison.

## Changing the occupied ordering

First, keep the cc-pVDZ water calculation fixed. Transform $J$ on both
sides by the same orbital frame change, acting on every occupied tensor
index. Reapply each rule and diagonalize to completion.

| Change on columns 1 and 4 | Strict pole, Eh | Ordered pole, Eh |
|---|---:|---:|
| Original | 19.967120833755 | 19.967157269553 |
| Exchange labels | 19.967120833755 | 19.967121817454 |
| Symmetric and antisymmetric combinations | 19.967120833755 | 19.967139808780 |

The pure permutation changes the ordered pole by
$-3.5452\times10^{-5}$ Eh. The invariant strict result is a reason to
retain the current Electrolites definition.

Next, change a **physical geometry** in ORCA and PySCF. For symmetric
STO-3G water with both O–H distances 0.96 Å, changing the angle from
68.20° to 68.22° swaps canonical columns 2 and 3. The signs of the
products of the two H 1s coefficients are $(+,-)$ and $(-,+)$,
respectively. Each product is insensitive to an overall MO phase.
The occupied gaps are $4.20\times10^{-5}$ and $5.79\times10^{-5}$ Eh.
The table subtracts the smooth strict pole at each geometry.

| Energy above the strict pole, Eh | 68.20° | 68.22° | Change |
|---|---:|---:|---:|
| ORCA last Ritz energy | 5.797951e-6 | 5.560313e-6 | −2.376374e-7 |
| Ordered, direct | 5.823526e-6 | 5.584524e-6 | −2.390015e-7 |
| Ordered, same stopping criterion | 5.798519e-6 | 5.560881e-6 | −2.376376e-7 |
| Exchange 2 and 3 at both points, direct | 5.583892e-6 | 5.824091e-6 | +2.401991e-7 |

This is an external check on the sign and size of an order-sensitive
effect. The two points alone do not determine an exact jump at the
crossing.

## What remains after the matrix change

For the original water geometry the direct change is
$+3.64358\times10^{-5}$ Eh. The resulting 19.967157269553 Eh exceeds
ORCA's original Davidson result by $2.19\times10^{-7}$ Eh. The same
direct pole exceeds the ORCA unpreconditioned result by
$4.73\times10^{-7}$ Eh. The finite solver tolerance matters here.
In the default and tight probes, requesting `DTol 1e-8` and `DTol 1e-12`
gave the **same printed threshold** `1.00E-08`, 18 iterations and
final squared residual $1.721\times10^{-9}$. These inputs do not
establish convergence at a tighter threshold.

An independent Davidson check uses the positive denominator convention
in [Eqs. 5.88–5.89](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/eom.html),
with dressed orbital diagonals $o_i=(L_{oo})_{ii}$ and
$v_a=(L_{vv})_{aa}$ from PySCF. Divide the two residual blocks by
$\omega-o_i$ and $\omega+v_a-o_j-o_k$ before orthogonalization.
At the center its intermediate energies differ by up to
$3.29\times10^{-5}$ Eh from ORCA and the last Ritz energies differ
by $5.17\times10^{-10}$ Eh. This is a check of the numerical scale of
early termination. The precise Davidson update in ORCA remains unknown.

The [37-point PySCF archive](../benchmarks/data/cvs_grad/water_ip_projection.npz)
holds CCSD energies, strict and ordered direct poles, the ordered
Davidson pole and the iteration count. All 37 independent calculations
stop after 18 steps. Compare to the original
[37 ORCA energies](../benchmarks/data/cvs_grad_orca7.json) with the
same central stencils at 0.006 and 0.012 Bohr, extrapolated to fourth
order. The errors below are absolute maxima in Eh or Eh/Bohr.
The printed CCSD reference has nine digits after the decimal point,
which limits derivatives of the energy difference.

| Error vs ORCA Davidson | Strict direct | Ordered direct | Ordered Davidson |
|---|---:|---:|---:|
| Ionization energy | 3.63e-5 | 2.27e-7 | 9.78e-10 |
| Total energy | 3.63e-5 | 2.27e-7 | 3.92e-10 |
| Ionization energy derivative | 3.76e-6 | 5.73e-7 | 5.51e-8 |
| Total energy derivative | 3.77e-6 | 5.83e-7 | 8.49e-9 |

Finally, the [older RHF cases](../benchmarks/data/cvs_ip_orca7.json)
use cc-pVDZ with `DTol 1e-6` per the [G09 input](M3_CVS.md).
The same check gives 25.651332661 Eh for HF, 19.966718005 for water,
19.978546944 for O 1s in H₂CO and 10.927578805 for its C 1s.
All four round to the archived six decimal places. These earlier
points are a consistency check with limited printed precision.

## Reproduction

Use the repository root on a CPU compute node. The default run reads
the archives and recalculates the independent iterative controls. The
historical run also constructs the larger full H₂CO matrix.

```sh
python -m pytest -q tests/test_cvs_ip_projection.py
python -m benchmarks.cvs_ip_projection
python -m benchmarks.cvs_ip_projection --historical
python -m benchmarks.cvs_ip_projection --generate "$SCRATCH/water_ip_projection.npz" --jobs 3
python -m benchmarks.cvs_ip_projection_orca --generate "$SCRATCH/ips" --orca "$ORCA_PATH/orca" --jobs 3
python -m benchmarks.cvs_ip_projection_orca --extract "$SCRATCH/ips" > "$SCRATCH/ips.json"
```

For the 37 original ORCA points use the
[CVS gradient controls](M3_CVS_GRAD.md#reproduction). The diagnostic
does not change any energy, derivative, tracker or default setting.
