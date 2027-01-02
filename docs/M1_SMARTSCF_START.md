# SmartSCF full diagonalization and AO-DIIS

Use `start='ao'` with [SmartSCF](M1_SMARTSCF.md) for a shifted
full-diagonalization opening followed by AO commutator DIIS. This
choice supports real molecular RHF, RKS, UHF and UKS with integer
occupations. The existing projected opening remains the default. It
also handles ROHF and ROKS. The new opening preserves orbital labels
for fixed occupations, frozen lists and windows.

```python
from pyscf import gto, scf
from electrolites import smartscf

mol = gto.M(atom='H 0 0 0; H 0 0 2.5', basis='def2-svp', verbose=0)
mf = scf.UHF(mol)
r = smartscf.kernel(mf, start='ao', method='diis', conv_tol_grad=1.e-8)
print(r['status'], r['stable'], r['fallback'], r['saddles'], mf.e_tot)
```

`method='diis'` keeps the first-order solver through stationarity.
It is the closest AO route here to ORCA 7's bare `SmartSCF`.
`method='bfgs'` and `method='ah'` use their respective local solvers
after this opening. `method='nr'` and `method='auto'` also work, with
their [existing launch policy](M1_SMARTSCF.md#choosing-a-solver).
ORCA's NR and AUTO presets additionally permit MO-DIIS. To enable that
stage use [`start='mixed'`](M1_SMARTSCF_KDIIS.md). The AO route here uses
no MO history. Neither ordinary `mf.kernel()` nor
`start='local'` uses this opening.

**Keep the stability check for difficult guesses.** AO-DIIS can converge
to a saddle. `check=True` tests internal stability and `fallback=True`
allows a TRAH continuation with the remaining macroiteration budget.
Turning off the continuation returns the accepted saddle with
`status='unstable'`. Turning off the check accepts stationary points
regardless of curvature. A stable UHF solution may still break spin
symmetry, and more than one stable solution can exist.

## Steps and safeguards

The [ORCA 7.0 manual](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/scf.html),
sections 2.8.2 and 2.8.4, Tables 2.21, 2.24, 2.31 and Eqs. (2.15), (2.16),
(2.20), gives the following public ingredients. The [implementation](../electrolites/_smartscf_start.py)
uses explicit numerical choices where the manual leaves details open.

1. The first trial diagonalizes the current physical Fock matrix in
   the free orbital space. Diagonalize its occupied and virtual blocks
   separately to find $F_{ai}$ and $\epsilon_a-\epsilon_i$ in the
   semicanonical frame. For each spin add the smallest nonnegative
   shift to the virtual block that satisfies
   $\epsilon_a-\epsilon_i+\Delta\ge\max(10^{-6}, |F_{ai}|/c_{\max})$
   in Eh for every pair. `max_first_order` sets $c_{\max}$, default
   0.1. This bounds the **first-order estimate**. Physical energies,
   gradients and stability products always use unshifted Focks.
2. AO-DIIS combines accepted Focks with Pulay coefficients of unit sum.
   It minimizes the norm of the corresponding combination of
   $R=FPS-SPF$, with density $P$ and AO overlap $S$. UHF and UKS stack
   both spin errors. For a constrained or rank-reduced basis, write
   $Y=SC_{\rm free}$, $f=C_{\rm free}^T F C_{\rm free}$ and $n$ for
   the diagonal free occupations. Use $Y f Y^T$ and $Y(fn-nf)Y^T$.
   With a complete, unconstrained set these are the original Fock and
   AO commutator. The extrapolated Fock uses the same shift safeguard.
3. `memory` limits the number of Fock and residual pairs, default 15.
   The Gram matrix is scaled by its largest magnitude and regularized
   by $10^{-14}I$. The implementation applies the manual's 1.05 bias
   to all diagonal entries except the lowest-energy vector's. A
   singular system or coefficient magnitude above 10 drops the oldest
   pair and retries. A rejected extrapolation and half step clear the
   history and retry a physical diagonalization. No rejected Fock is
   stored. The AO arrays stay on the selected backend.
4. The full diagonalization supplies the occupied subspace, independent
   of the eigenvectors' signs or equal-occupation gauge. Partition its
   coefficients in the current frame into occupied and virtual rows
   $A$ and $B$. With $A=U\cos(\theta)V^T$, the Cayley generator has
   $K_{vo}=BV\,\mathrm{diag}[2/(1+\cos\theta)]\,U^T$ and
   $K_{ov}=-K_{vo}^T$. This reaches the exact target projector even
   for a principal angle of 90°. We halve the generator up to ten times
   on a failed physical trial. This is an orbital path that keeps the
   projector idempotent. The precise ORCA FDMP density damping and
   adaptive history policy are unknown.
5. An AH/NR rollback restarts full diagonalization at the accepted
   point. BFGS keeps the AO history through two accepted steps. The
   first plateau triggers one empty-history relaunch. A subsequent
   plateau or an exhausted physical descent search permits one
   **Camp–King** attempt, disabled by `camp_king=False`. Its endpoint
   is the unshifted current Fock eigenspace. The full endpoint and up
   to six halvings on this Cayley path must improve the energy. If
   all fail, the saved density, energy and solvent state are restored
   before return or continuation. Plateau detection begins after 14
   accepted steps and uses the eight-step gradient reduction test.
   All Fock matrices are built from the actual trial density.

The trial history uses `fdii`, `aodiis` and `camp_king`. The first two
record the largest first-order coefficient, maximum level shift in Eh
and maximum absolute AO error at their accepted origin. The event list
includes history drops, resets, plateau relaunches and rescue attempts.
A forced small bound of 0.0001 in the test suite triggers an AO reset
at step 14 and a successful full Camp–King trial at step 28. A separate
PCM test rejects all seven trials and checks the restored state.

## Checks against ORCA 7.0.0

The [archive](../benchmarks/data/smartscf_start_orca7.json) contains
eight fresh direct-integral inputs, solver stages, status, and the
occupied orbitals of the two stretched diatomics. The water and
water-cation cases use the [existing geometry](M1_SMARTSCF.md#numerical-checks),
def2-SVP and PBE0 for KS. ORCA uses DefGrid3, PySCF uses grid level 4.
The bare `SmartSCF` and `SmartSCF(AODIIS)` RHF controls give identical
steps and energy.

| Reference | ORCA SCF, Eh | Here, Eh | ORCA macroiterations | Here, accepted AO steps |
|---|---:|---:|---:|---:|
| RHF | −75.957229516670 | −75.957229516762 | 11 | 12 |
| UHF | −75.563382939156 | −75.563382939264 | 17 | 16 |
| RKS | −76.274855834098 | −76.274845358984 | 9 | 9 |
| UKS | −75.827674780712 | −75.827664311720 | 13 | 11 |

The calculations use their respective initial guesses and counting
conventions. The independent host control with identical grids uses
ordinary PySCF. Across all five methods and four references, the maximum
absolute errors were $2.0\times10^{-13}$ Eh in energy and
$1.92\times10^{-8}$ in density matrix entries, without TRAH.

### Stretched diatomics

Both unrestricted $M_S=0$ inputs reached small orbital gradients in
ORCA. The independent [orbital analysis](../benchmarks/smartscf_start.py)
uses the exported occupied subspaces, completes virtuals with a QR
factorization in the overlap metric, and reproduces the two energies
within $1.3\times10^{-10}$ Eh. The states have
$\langle S^2\rangle$ below $10^{-12}$.

The check builds the complete real UHF orbital Hessian from four-index
integrals. With $i,j$ occupied and $a,b$ virtual the physical Hessian
block is

$$
H^{\sigma\tau}_{ai,bj}=2\left[2(ai|bj)+\delta_{\sigma\tau}
(F_{ab}\delta_{ij}-\delta_{ab}F_{ji}-(ab|ij)-(aj|bi))\right].
$$

The benchmark also exponentiates the lowest mode with steps ±0.01
and ±0.005 and Richardson extrapolates the second difference. Neither
the optimizer Hessian products nor the optimizer Cayley transform
enters these two checks.

| Geometry | ORCA energy, Eh | Pairs | Lowest curvature, Eh | Energy-difference curvature, Eh | ΔE at either ±0.01, Eh |
|---|---:|---:|---:|---:|---:|
| H₂, 2.50 Å | −0.865261876456 | 18 | −0.612356461 | −0.612356461 | −3.06e−5 |
| N₂, 2.20 Å | −108.116700481852 | 294 | −0.910331129 | −0.910331120 | −4.55e−5 |

Both ORCA determinants are stationary saddles in this UHF space.
This is compatible with ORCA's default gradient convergence criterion.
It illustrates why a converged energy alone is insufficient when
comparing solvers. Starting here from the same occupied subspaces with
a $10^{-7}$ gradient tolerance triggers one TRAH saddle escape on
each molecule. The resulting broken-symmetry solutions are lower
in energy and spin contaminated. These checks make no assignment
of spin-pure ground states.

### Difficult starts and multiple FeO solutions

All 15 host runs using the five methods with `start='ao'`, the default
coefficient bound and fresh initial guesses reached internally stable
solutions. H₂ and FeO used TRAH in all five runs. N₂ reached the same
energy with or without continuation. The following independent dense
checks use `method='auto'`. Every fresh PySCF restart **from the accepted
density** converged within $2\times10^{-12}$ Eh of the original energy.

| Geometry | Opening | Energy, Eh | $\langle S^2\rangle$ | Lowest curvatures, Eh |
|---|---|---:|---:|---|
| H₂ | AO | −0.999362218334 | 0.97770 | +0.71956, +0.75312 |
| N₂ | AO | −108.664374301728 | 2.89371 | +0.58726, +0.58726 |
| FeO, 1.62 Å, quintet | AO, bound 0.1 | −1336.920908650639 | 6.64110 | ≈0, +0.008800 |
| FeO | AO, bound 0.2 | −1336.994889042175 | 6.82607 | ≈0, +0.000872 |
| FeO | Original projected opening | −1336.994889042175 | 6.82607 | ≈0, +0.000872 |

The two FeO states differ by 73.9804 mEh. Neither exhibits a negative
mode below −$10^{-5}$ Eh in the full 944-dimensional internal Hessian.
The original ORCA AO-only FeO run reached `MAXITER` at 100 cycles,
with last printed maximum gradient 0.01472. It supplied no converged
reference energy. We use this result only as a convergence diagnostic.

## Reproduction

```sh
python -m pytest -q tests/test_smartscf_start.py tests/test_smartscf.py tests/test_trah.py
python -m benchmarks.smartscf --start ao
python -m benchmarks.smartscf --start ao --rough
python -m benchmarks.smartscf_start
python -m pytest -q tests/test_smartscf_gpu.py
python -m benchmarks.smartscf --start ao --gpu --fastjk
```

The archive is sufficient for orbital replay. To regenerate from a
local ORCA 7.0.0 installation, supply a new scratch directory.

```sh
python -m benchmarks.smartscf_start --run "$SCRATCH/ao-control" \
  --orca /path/to/orca --data "$SCRATCH/ao-reference.json"
```
