# Left and right RHF EOM-CCSD(2) eigenvectors

[The RHF driver](M3_EOM_CCSD2.md) accepts `left=True` in the IP, EA
and singlet EE sectors. The reference, frozen orbitals, orbital energies
and exact or fitted integrals are the same for both sides.

```python
import numpy as np
from pyscf import gto, scf
from electrolites.eom_ccsd2 import EOMCCSD2

mol = gto.M(atom="O 0 0 0; H 0 .757 .587; H .015 -.757 .587",
            basis="cc-pvdz")
mf = scf.RHF(mol).run(conv_tol=1e-11, conv_tol_grad=1e-9)
model = EOMCCSD2(mf)
for sector in ("IP", "EA", "EE"):
    x = model.solve(sector, nroots=3, left=True, degeneracy_tol=1e-7)
    print(x.energies, x.left_energies, x.groups)
    print(x.right_residual, x.left_residual)
    np.testing.assert_allclose(x.overlap, np.eye(len(x.energies)), atol=1e-9)
```

The host arrays `right` (alias `vectors`) and `left` hold one packed
vector per row. Each left row is a **covector**. With right vectors
$r_k$, left covectors $l_k^T$ and the packed Jacobian $J$,

$$
Jr_k=\omega_k r_k,\qquad l_k^TJ=\omega_k l_k^T,\qquad l_i^T r_j=\delta_{ij}.
$$

Use `left @ right.T` directly. `energies` and `left_energies` are the
right and matched left Ritz energies, respectively, in Eh. `right_residual`
and `left_residual` give the Euclidean residual norm divided by the row
norm in Eh, using `energies` on both sides. `groups` contains zero-based
root indices. `nrequested` records the original request, which can be
smaller than the number returned.

The default `left=False` still returns `Roots` and reports convergence
flags. Paired solves fail explicitly on unconverged roots, unmatched
partners, a poorly conditioned overlap, or residuals above tolerance.
The left vectors belong to the excited-state Jacobian. The calculation
does not solve a ground-state Lambda equation or return transition moments.

## Fixed amplitudes and the commutator

[Lange and Berkelbach, Eq. (37)](https://arxiv.org/pdf/1805.00043#page=8)
give the first-order spin-orbital MP2 doubles in a canonical HF basis.
For the spatial closed-shell convention here $t_1=0$ and
$t_{ij}^{ab}=(ia|jb)/(\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b)$.
All EOM blocks are retained, including the interacting doubles block.
[Goings, PhD dissertation, University of Washington (2017)](https://digital.lib.washington.edu/researchworks/bitstream/handle/1773/39985/Goings_washington_0250E_17166.pdf?isAllowed=y&sequence=1#page=100)
gives the neutral model in Eqs. (7.11)–(7.12), its four spin-orbital
blocks in Appendix D, Eqs. (D.11)–(D.14), and the amplitude reduction
in Eqs. (D.16)–(D.17). See also this
[discussion of second-order EOM models](https://doi.org/10.1063/5.0061242).
CC2, partitioned doubles and a converged CCSD ground state lead to
different matrix actions.

Let $\bar H=e^{-T_2}He^{T_2}$, $B_\nu=R_\nu|\Phi\rangle$, and
$G=B^T B$. The packed right action used here is

$$
J_{:\nu}=G^{-1} B^T[\bar H,R_\nu]|\Phi\rangle .
$$

For the neutral Jacobian this follows by differentiating the cluster
residual at a trial amplitude
[Kjønstad, Folkestad and Koch, Eqs. (5)–(7)](https://arxiv.org/pdf/2004.07773#page=5).
We check all three sectors against explicit fermion operators below.
With $E=\langle\Phi|\bar H|\Phi\rangle$, replacing this commutator
by $(\bar H-E)R_\nu|\Phi\rangle$ omits a subtraction
$R_\nu(\bar H-E)|\Phi\rangle$. In particular,
$Z_j^b=\langle\Phi_j^b|\bar H|\Phi\rangle$ is generally nonzero
at MP2. Ground-state CCSD convergence would remove this singles residual.

## Transpose in packed coordinates

The charged IP and EA contractions already evaluate $J^T$ on
Euclidean covectors. Although the corresponding determinant columns
are nonorthogonal, no extra multiplication by $G$ is required there.

For EE, let $P$ interchange the two virtual indices and let $D=1$
on a diagonal pair $(ia)=(jb)$ and $D=2$ otherwise. A packed symmetric
pair stores only one ordering. The spin metric maps a ket into
a packed covector by

$$
M(x,y)=(2x,D(2-P)y),\qquad
M^{-1}(x,y)=(x/2,(2+P)D^{-1}y/3).
$$

In the neutral sector $M=G$. The left action in the Lambda basis is
the linear part of the usual CCSD Lambda residual with a correction
on singles. For input $(u,v)=M^{-1}l$, subtract

$$
C(v)_i^a=\sum_{jb}(2v_{ij}^{ab}-v_{ij}^{ba})Z_j^b.
$$

This removes the adjoint of the disconnected singles product in
the shifted projection. If the corrected action is $A$, the packed
transpose is $J^T=M A M^{-1}$. The GPU contracts $Z$ once at the
fixed MP2 amplitudes and applies both metric maps by index exchange
and diagonal weights. No determinant matrix enters a production solve.

## Root selection and pairing

Both modes share the right-hand block Davidson search. The default
returns exactly the requested rows, with individual convergence flags.
It never constructs or evaluates the transpose. Paired solves
add products with $J^T$.
It can keep the subspace in pinned host memory (`EOM_DAVIDSON_HOST=1`).
For $m$ requested roots in a space of dimension $d$ with $p$ primary
coordinates (1h, 1p, or singles), the initial window of actively
expanded Ritz vectors has size

$$
n=\min\{d,\max[m+2,4,\min(8,p)]\}.
$$

This reserves space for at least two pairs where possible and allows
up to eight initial targets when many primary states can compete.
For a window of $n$ roots the initial subspace takes the lowest
$k=n+\max(3,\lfloor n/2\rfloor)$ diagonal coordinates in the primary
block and $2k$ in the secondary block (2h1p,
2p1h, or doubles). Each count is capped by the block dimension.
Ties within 1e-6 Eh at a diagonal cut can add up to the same number
of extra starts. This avoids starving the second block when the
lowest diagonal entries all belong to the first.

In paired mode a group begins at the first remaining energy and ends
at the last root within
`degeneracy_tol` Eh of that energy. This bounds the group width even
in a chain of small adjacent gaps. If the group containing the requested
last root reaches the edge of the window, the solver widens the window
until it sees a gap or reaches the full dimension. Energies in a group
are kept distinct. For a tied root compare the invariant projector
`right[indices].T @ left[indices]`, since individual axes can rotate.

The adjoint solve starts from the right space and targets left Ritz
vectors by projection onto that space. An assignment minimizes energy
differences with overlap as a tie breaker. Before normalization the
solver checks $(\omega^L_i-\omega^R_j)l_i^T r_j$ and the matched
energies. It solves a linear system in root space with $S=LR^T$
to form $S^{-1}L$, retaining the right vectors. A singular value
below $10^{-8}\max(1,\sigma_{\max})$ is rejected. See the
[discussion of nondefective crossings and dual bases](https://arxiv.org/pdf/1708.01252#page=3).
The solver requires a biorthogonality error below $10^{-9}$ and
reapplies both actions to the returned rows. With
$\tau=\min(10^{-9},\sqrt{\mathtt{conv\_tol}})$, the final bounds are
$2\tau$ on the right and $10\tau$ on the left. Complex eigenpairs
and defective subspaces are outside this real solver's scope.

Residuals certify individual eigenpairs. A finite trial space can
still miss a lower state, especially for weak satellites or close
levels. On ZnH₂/cc-pVDZ, a narrower IP search sometimes found the
fourth state at 0.65662836 Eh in place of the third at 0.65654158 Eh
even with both residuals below 3e-10 Eh. With the two classes seeded
separately, expanding just three through five candidates missed this
root in both exact and DF runs. Six through ten included it. Check
the spectrum with more roots if assignments are sensitive.

## Reproducing the controls

Run from the repository root with its directory on `PYTHONPATH`.

```sh
python -m pytest -q tests/test_eom_ccsd2_left.py
python -m pytest -q tests/test_eom_ccsd2_left_gpu.py
python tests/test_eom_ccsd2_gpu.py
python -m benchmarks.eom_ccsd2_left hf water nh3 h2co mgh2 znh2
python -m benchmarks.eom_ccsd2_left_nitrogen
```

The first test runs on a CPU. The others require a GPU. The six-molecule benchmark
defaults to HF and water and runs both exact and density-fitted cases.
Use `--integrals exact` or `--integrals df` for one path. The benchmark
keeps the exact RHF reference in both cases and fits the correlation
integrals with cc-pVDZ-RI, except for ZnH₂, which uses def2-TZVP-RI
because the PySCF cc-pVDZ-RI library lacks Zn. The orbital bases,
geometries, frozen orbitals and right-root assignments are those in
[the original energy controls](M3_EOM_CCSD2.md#controls).

### Six-molecule comparison

On an A100-SXM4 40 GB, the benchmark checked 132 root pairs. Each
integral path contributed three IP, five EA and three EE pairs per
molecule. The largest packed space, ZnH₂ EE, had 83,435 coordinates.
The CPU control sets the MP2 amplitudes independently in PySCF,
diagonalizes a larger window iteratively and applies PySCF's right
and charged left actions to the returned vectors. For neutral left
vectors it uses the host PySCF Lambda update, subtracts its constant
and applies the singles correction and spin metric.

| Integral path | Pairs | Max CPU energy difference (Eh) | Max left/right energy difference (Eh) | Max CPU right residual (Eh) | Max CPU left residual (Eh) | Max pairing error |
|---|---:|---:|---:|---:|---:|---:|
| Exact | 66 | 4.15e-9 | 3.10e-12 | 3.57e-10 | 5.09e-10 | 1.45e-15 |
| DF | 66 | 2.77e-9 | 1.26e-11 | 1.72e-10 | 8.17e-10 | 2.11e-15 |

Across both paths the largest device residual was below 8.17e-10 Eh
and the MP2 correlation energy agreed with PySCF within 1.19e-13 Eh.
In the exact path the 54 matched ORCA 7 right-root energies differed
by at most 9.35e-7 Eh. The DF benchmark compares like-for-like
auxiliary bases against the corresponding host calculation.

### Determinant check

[The H₄ reference](../benchmarks/eom_ccsd2_h4.py) builds the Hamiltonian
from one- and two-electron MO integrals and fermion operators on all
256 bit strings of eight spin orbitals. It constructs the MP2 doubles
directly. In this space $T_2^3=0$, so $e^{\pm T_2}=1\pm T_2+T_2^2/2$
is exact. In the DF control the fitted fluctuation potential is combined
with the same RHF Fock matrix. For
$E_{ai}=\sum_\sigma a^\dagger_{a\sigma}a_{i\sigma}$, the operators
defining the columns of $B$ are

| Sector | First block | Second block | Dimension |
|---|---|---|---:|
| IP | $a_{i\alpha}$ | $E_{bj}a_{i\alpha}$ | 10 |
| EA | $a^\dagger_{a\alpha}$ | $a^\dagger_{a\alpha} E_{bj}$ | 10 |
| EE | $E_{ai}$ | $(1-\delta_{ia,jb}/2)E_{ai}E_{bj}$, one pair order | 14 |

On H₄/STO-3G the CPU commutator and PySCF actions agreed within
5e-14 Eh in both integral paths. In the exact case the shifted
projection instead differed by 0.009184 Eh for IP and EA and
0.018368 Eh for EE. The [A100 tests](../tests/test_eom_ccsd2_left_gpu.py)
check every column of both $J$ and $J^T$ against the determinant
construction at 1e-9 Eh, then compare eigenvalues, both residuals,
biorthogonality and the spectral projectors. These tests leave the
MP2 amplitudes unchanged.

### Degeneracies and low satellite states

- On symmetric NH₃/STO-3G, requesting two roots returns three
  in each sector. Shifting a hydrogen by 2e-5 Å splits the second and
  third by 3.3e-6 to 1.3e-5 Eh. Both roots keep their individual energies
  when grouped at 1e-4 Eh. The shifted tests use the pinned host subspace.
- CH₄/STO-3G has threefold lowest spatial roots in all three sectors.
  H₂/STO-3G checks the end of a two-dimensional space.
- N₂/STO-3G with two frozen orbitals probes states invisible to
  guesses made solely from singles. At 1.00 Å the two lowest EA pairs
  are at 0.37692893 and 0.83747047 Eh. At 1.05 Å they are at 0.35720876
  and 0.76728999 Eh. Both RHF references passed internal and external
  stability checks. The latter pair in each calculation has negligible
  1p weight. A request for three must return four. The 1.60 Å IP test
  covers a similarly weak 2h1p pair.
- At 1.80 Å the lowest neutral root at 0.35854892 Eh has a packed
  singles norm squared near 0.0003. Using only the globally lowest
  diagonal entries could yield 0.36453270 Eh as the first root, with
  a residual below 1e-9 Eh. The tests compare against all 135 columns
  and rotate degenerate occupied and virtual orbitals at 1.80 and
  1.90 Å. These stretched geometries stress the solver under an
  unstable RHF reference. No spectroscopic accuracy is inferred.

The [N₂ stress benchmark](../benchmarks/eom_ccsd2_left_nitrogen.py)
compares requests for one through six roots against the full PySCF
matrices at the two EA and one IP geometries above. It repeats this
for EE from 1.60 to 1.90 Å in 0.05 Å steps and at 2.00 Å. At each of
the five points from 1.70 to 1.90 Å it also checks ten independent
choices of axes for the two degenerate $\pi$ pairs. On the A100 all
232 solves (116 per mode) returned the expected number of rows and
matched the dense ordering within 1.61e-11 Eh. The stretched references
failed both internal and external RHF stability tests. The GPU tests
also check the 1.00 and 1.05 Å EA, 1.60 Å IP and 1.80 Å EE satellite
states against independent cc-pVDZ-RI matrices in the same STO-3G
orbital basis.

### ORCA 7.0.0

The [EOM manual, §5.10](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/eom.html)
lists `CCSD2`, `DoLeft` and `KCOpt`. For EE the
[stored controls](../benchmarks/data/eom_ccsd2_left_orca7.json)
use `DoLeft true` and `KCOpt KC_AOBLAS` for water, ammonia and
formaldehyde. To regenerate them, point `ORCA` at the ORCA 7.0.0
executable and choose a new directory on scratch.

```sh
directory="$SCRATCH/eom2-left-controls"
python -m benchmarks.eom_ccsd2_left_orca --inputs "$directory"
for mol in water nh3 h2co
do
    (cd "$directory/$mol" && "$ORCA" calc.inp > control.out 2>&1)
done
python -m benchmarks.eom_ccsd2_left_orca --extract "$directory"
```

The parser checks the input echoed in the output, normal termination,
converged Lambda, two converged EOM solves, and three printed roots
per side. Across the nine left energies the maximum difference was
3.85e-7 Eh. To compare the printed amplitudes, set $s=(r^T M r)^{1/2}$.
Use the spin-adapted right ket $r/s$ and left ket $s M^{-1}l$,
preserving their unit pairing. Orbital and state phases are arbitrary,
so the comparison uses absolute coefficients. This checks the printed
subset of amplitudes, including a double excitation in H₂CO. The
determinant tests cover the full vectors.

| EE case | Printed amplitudes per side | Max RHS error | Max LHS error |
|---|---:|---:|---:|
| H₂O | 4 | 5.82e-7 | 2.90e-6 |
| NH₃ | 5 | 3.87e-6 | 1.25e-6 |
| H₂CO | 5 | 1.18e-5 | 2.96e-5 |

The largest difference occurs for the third H₂CO left state,
$5\to8$ in ORCA's zero-based MO numbering. Electrolites gives
0.66715656 in magnitude. With `NRoots 3` ORCA prints 0.667127.
Increasing only `NRoots` to 5 changes the ORCA value to 0.667163,
a larger change than the original difference. Changing only
`KCOpt` to `KC_AOX` preserves the three-root value. An input
`DTol 1e-13` still produced a printed convergence threshold of 1e-8
and the same amplitude. These data establish sensitivity to the ORCA
root window. They do not identify a discrepancy in the equations.

**Limits of the executable comparison.** On the water input, changing
`EE` to `IP` or `EA` and removing `KCOpt` led ORCA 7.0.0 to reject
`DoLeft` before solving. The charged left states are checked through
the determinant calculation and the PySCF adjoint. For water EE,
removing `KCOpt` or selecting `KC_MO` printed three converged right
roots, then aborted in the first ground-state Z-vector step with
`KofC-AO not implemented for CCSD`. The same default-setting failure
occurred with `CCSD2 false`, with an explicitly frozen core, and with
a `TrafoType trafo_ri` transformation plus cc-pVDZ/C. The driver
returned zero despite reporting an MDCI error. Switching `DoLeft`
off completed the right-only job. Specifying `KC_AOBLAS`, `KC_AO`
or `KC_AOX` completed both sides and yielded identical printed water
energies and leading amplitudes. These controls isolate an option
combination in this build. They give no evidence of a wrong right-root
energy or of a general failure of the EE adjoint.

### Nitrogen root assignment

For N₂/STO-3G both the previous right-only search and ORCA can
converge to a higher state when low states have almost zero weight
in the first excitation block. These are two distinct observations.

In the earlier right-only implementation, three-root EA searches
returned 0.83824407 Eh (1.00 Å) and 0.78910280 Eh (1.05 Å) as the
third energy. Both are **fifth** in the respective 48-dimensional
spectrum. The revised search returns the true third energy in
right-only mode and the whole third/fourth pair in paired mode.
On stretched N₂ at 1.80 Å a one-root EE search formerly returned
the second state at 0.36453270 Eh. Both modes now recover the first
at 0.35854892 Eh.

Reproduce the executable control with

```
! RHF EA-EOM-CCSD STO-3G VeryTightSCF NoAutoStart NoSym FrozenCore
%mdci
 NRoots 6
 CCSD2 true
 DTol 1e-8
 MaxIter 150
end
* xyz 0 1
N 0 0 0
N 0 0 1.00
*
```

Repeat at 1.05 Å. ORCA 7.0.0 printed three virtual orbitals, three
CIS guesses and three roots to optimize. Requests for 3, 4, 6 or
10 roots all returned three. Setting `RootHoming false` with
`NRoots 6` also gave the same three. The first two matched the
lowest degenerate EA pair. The third matched a higher state by
energy and singles character.

| Bond (Å) | Dense EA roots 3–4 (Eh) | Dense root 15 (Eh) | ORCA root 3 (Eh) | Dense root 15 1p (%) | ORCA root 3 singles (%) |
|---|---:|---:|---:|---:|---:|
| 1.00 | 0.83747047 | 1.06737767 | 1.067378 | 2.4029 | 2.40 |
| 1.05 | 0.76728999 | 1.03201742 | 1.032017 | 4.4773 | 4.48 |

The dense right vectors at ranks 3–14 had squared 1p norms below
1e-26. A pure 1p search can have negligible overlap with these
states. The observed three-root cap and assignments are consistent
with that limitation. These data establish the roots selected in
these cases, without establishing an internal screening rule.

For the analogous EE input at 1.80 Å, requests for 1, 3, 6 and 10
roots all began at 0.364533 Eh. This also held for six roots with
`RootHoming false`. The MP2 correlation energies agree within
1.1e-8 Eh. The reported first EE root matches the second eigenvalue
of the commutator, consistent with the low singles weight of the
missing state. The unstable reference precludes drawing conclusions
about physical excitation energies at this geometry.
