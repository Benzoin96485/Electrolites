# Comparing SCF routes and initial densities

A low orbital gradient can describe a saddle, and two internally
stable solutions can have different energies. The optional
[`smartscf.multistart`](../electrolites/_smartscf_multi.py)
compares [SmartSCF](M1_SMARTSCF.md) routes under the same physical
settings. It retains the lowest converged, internally stable solution
among the attempts. Ordinary `mf.kernel()` and `smartscf.kernel`
keep their previous defaults.

## One guess, several routes

```python
from pyscf import gto, scf
from electrolites import smartscf

mol = gto.M(atom='Fe 0 0 0; O 0 0 1.62', spin=4, basis='def2-svp', verbose=0)
mf = scf.UHF(mol)
r = smartscf.multistart(mf, routes=[('ao', 'bfgs'), ('lean2ah', 'ah')])
for trial in r['runs']:
    print(trial['guess'], trial['start'], trial['status'], trial['delta'])
if r['converged']:
    print(r['selected'], mf.e_tot, r['verification']['eigenvalues'])
```

Pass a single initial density `dm0` or omit it to generate one guess
with `mf.get_init_guess`. Each route gets its own copy. The default
list uses `method='bfgs'` with the projected `'diis'`, [`'ao'`](M1_SMARTSCF_START.md),
[`'mixed'` and `'mo'`](M1_SMARTSCF_KDIIS.md), and [`'lean'`](M1_SMARTSCF_LEAN.md)
openings, followed by `('lean2ah', 'ah')`. Each pair is `(start, method)`.

## Multiple guesses

When several distinct densities are available, `guesses` accepts a
mapping from names to arrays. For example, this stretched singlet
starts once with opposite spins on different atoms and once with the
same spatial orbitals for both spins.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import smartscf

mol = gto.M(atom='H 0 0 0; H 0 0 2.5', basis='6-31g', verbose=0)
closed = scf.RHF(mol).run(conv_tol=1.e-12)
symmetric = np.stack([closed.make_rdm1()/2]*2)
separated = np.zeros_like(symmetric)
for spin, ao in enumerate(mol.aoslice_by_atom()[:, 2]):
    separated[spin, ao, ao] = 1.

mf = scf.UHF(mol)
r = smartscf.multistart(mf, guesses={'separated': separated, 'symmetric': symmetric},
                        routes=[('diis', 'bfgs'), ('ao', 'diis')], fallback=False)
print([(t['guess'], t['start'], t['status']) for t in r['runs']])
```

Here `fallback=False` exposes the spin-symmetric saddle. By default
a solver can follow an instability with TRAH. The single-guess and
named-guess forms are mutually exclusive. RHF/RKS require one AO
density matrix and UHF/UKS require two, alpha first. All densities
use the same basis and charge and spin settings as `mf`.

## Interpreting the result

* `runs` contains one complete solver report for every guess and
  route, in that order. Each attempt has its own `max_macro` budget,
  default 100. The callback receives each trial with `guess`, `start`
  and `method` attached. Input, callback and backend exceptions
  propagate. Expected convergence and stability failures are retained
  as individual statuses.
* A ranked state must have finite energy and pass the ordinary
  [gradient and curvature checks](M1_SMARTSCF.md#choosing-a-solver).
  In particular, the lowest internal curvature must be resolved
  and at least −$10^{-5}$ Eh. A restricted solution is tested only
  in its restricted space. No global optimality, spin purity or
  stability to complex rotations is certified.
* `selected` is the zero-based index of the lowest energy in `runs`.
  `delta` in each ranked report gives the difference in Eh from that
  energy. Unranked attempts have `delta=None`. Ordering of numerically
  degenerate energies can change across machines.
* To restore the selected determinant, the implementation saves the
  best orbitals on the working backend and rebuilds the physical Fock,
  energy, gradient and stability at the end. This also restores the
  mean-field summary and relaxed solvent. The final audit is in
  `verification`. A discrepant energy or gradient gives `rebuild_failed`.
  An unsuccessful stability recheck has its own status. In either case
  `selected` and `e_tot` are unset and `mf.converged` is false.
* With `status='no_stable_solution'` every attempt failed the selection
  criteria. The last unsuccessful point remains available on `mf` for
  diagnosis. There is no selected energy.
* Supported inputs are real molecular RHF, RKS, UHF and UKS on CPU
  or GPU with integer occupations. The comparison is unconstrained.
  For frozen orbitals, orbital windows or the explicit-orbital
  `'local'` route, use individual `smartscf.kernel` calls.

## Independent checks on difficult guesses

The [stress test](../benchmarks/smartscf_hard.py) uses one PySCF initial
density per system, a fresh mean-field object per attempt, def2-SVP,
a 100-step budget and orbital gradient tolerance $10^{-6}$. The six
default routes are tested alongside ordinary PySCF, direct TRAH, and
a diagnostic `'lean2ah'` run with fallback disabled. Geometry and spin
are stored in the [archive](../benchmarks/data/smartscf_hard.json).
The tests use PySCF's angstrom conversion, which can shift the last
digits relative to the fixed bohr conversion in the ORCA audits.

Each endpoint is tested again with a physical Fock. For each stationary
UHF result, an [independent four-index construction](M1_SMARTSCF_START.md)
diagonalizes the full real internal orbital Hessian. For UKS, the
benchmark uses PySCF's Newton Hessian products and a separate Davidson
solve initialized by three orbital pairs with random components. The
C-PCM response uses equilibrium solvation, as in the PySCF stability
wrapper. All lowest modes are checked by finite energy rotations at
±0.01 and ±0.005 with fourth-order extrapolation.

The replay distinguishes failed stationarity, saddles, unresolved
checks, higher stable solutions and the lowest stable solutions. It
requires the independent energy to agree within $10^{-8}$ Eh, the
Davidson residual to be at most $3\times10^{-6}$ and the two curvature
estimates to agree within $10^{-5}$ Eh and give the same stability
classification. Energies within $10^{-7}$ Eh of the minimum share
the lowest label. This grouping applies only to the diagnostic table.

### Outcomes

Among 72 runs, 53 reached the lowest stable energy group and six
reached higher internally stable solutions. Six stationary points had
negative modes and seven runs failed the gradient test. Of 65 stationary
points, all passed the independent energy and curvature consistency
checks. The largest absolute energy difference was $1.14\times10^{-12}$
Eh. The largest finite-difference curvature discrepancy was
$7.47\times10^{-7}$ Eh and the largest Davidson residual was
$1.84\times10^{-6}$.

| System | Lowest checked E (Eh) | Other stable energies above it | Ordinary PySCF | Lean2AH with fallback disabled |
|---|---:|---|---|---|
| H₂, 2.5 Å UHF | −0.999362218366 | | Saddle | AH rejected |
| N₂, 2.2 Å UHF | −108.664374301448 | TRAH +119.06366 mEh | Saddle | AH rejected |
| FeO, 1.62 Å quintet UHF | −1336.99488904032 | AO, mixed, MO +73.98039 mEh | Saddle | Cycle limit |
| Cr₂, 1.7 Å UHF | −2086.20760991681 | | Saddle | AH rejected |
| CoF₂, 1.75 Å quartet UHF | −1580.00820787771 | | Saddle | Saddle |
| OH doublet UKS/B3LYP | −75.667326213189 | | Lowest group | Lowest group |
| OH UKS/B3LYP, C-PCM | −75.673718223335 | | Cycle limit | Lowest group |
| CoF₂ quartet UKS/B3LYP | −1582.19488106372 | Mixed, LeanSCFStart +30.25 µEh | Cycle limit | AH rejected |

All 48 default SmartSCF runs passed the internal stability checks.
The first five ordinary UHF calculations returned convergence, yet
each energy decreased in both directions along an independent
negative mode. For example, ordinary Cr₂ gave −2085.5712726624 Eh,
$\|g\|=3.05\times10^{-7}$ and curvature −0.81279 Eh. Rotations of
±0.01 lowered the energy by $4.06\times10^{-5}$ Eh on both sides.
For nominal singlets, lowering the unrestricted energy often breaks
spin symmetry. The stable stretched H₂ solution has
$\langle S^2\rangle=0.97770$.

### CoF₂ orientation and angular pruning

The two quartet B3LYP energies differ by 30.24652 µEh. For a linear
molecule an axial rotation of **all** occupied spatial orbitals leaves
the nuclei fixed. The exact energy functional is invariant under that
rotation. To isolate angular quadrature effects,
[the scan](../benchmarks/smartscf_axis.py) rotates both spin blocks
from a separate `mixed` run at −1582.194850817201 Eh. It reuses these
[archived occupied coefficients](../benchmarks/data/smartscf_axis.json)
without another SCF step. Setting `small_rho_cutoff=0` on every grid
eliminates density-dependent screening of grid points.

Changes relative to the unrotated energy on each grid, in µEh

| PySCF level | Pruning | Points | 11.25° | 45° |
|---:|---|---:|---:|---:|
| 3 | NWChem | 49,432 | +77.023363 | −30.231724 |
| 3 | Off | 84,360 | −0.030831 | +0.157231 |
| 5 | NWChem | 133,536 | +75.909682 | −29.956338 |
| 5 | Off | 254,104 | +0.001379 | +0.001084 |
| 7 | NWChem | 267,144 | +75.237188 | −29.708865 |
| 7 | Off | 504,840 | +0.000093 | +0.000025 |

The 90° control is invariant to $10^{-12}$ Eh on each grid. Across all
24 points, the occupied overlap matrices differ from identity by less
than $2\times10^{-15}$. The spread in $E-E_{\rm xc}$ is below
$5\times10^{-12}$ Eh. A separate UHF energy calculation on each
rotated density, including full exact exchange, varies by less than
$10^{-12}$ Eh.

On level 3 the 45° rotation alone reproduces 99.95% of the observed
splitting. This points to angular quadrature as the dominant effect.
Raising the level with PySCF 2.13's `nwchem_prune` still leaves 50
and 86 angular points in the two innermost radial regions. Disabling
pruning at level 7 reduces both orientation effects below 0.0001 µEh.
The two optimized determinants also relax slightly differently
($\langle S^2\rangle$ of 3.761870 and 3.761918). The scan does
not establish identical orbitals or resolve other possible states.
It measures the PySCF grid only. ORCA DefGrid is outside this test.

### Device controls

The full independent Hessian matrix above was evaluated on CPU.
Device tests check the selection and final density for RHF and UKS
with density fitting, and restoration after a failed spin-symmetric
UHF attempt. On one A100, [Lean2AH](M1_SMARTSCF_LEAN.md) with
direct J/K and `conv_tol_grad=1.e-8` also reached the same stable
energy group for H₂, N₂ and FeO. These separate checks used the
fixed bohr conversion of `benchmarks.smartscf`.

| UHF case | Accepted steps | E (Eh) | Final gradient norm |
|---|---:|---:|---:|
| H₂ | 12 | −0.999362218334 | 7.10×10⁻⁹ |
| N₂ | 23 | −108.664374301727 | 6.26×10⁻¹⁰ |
| FeO | 25 | −1336.994889042083 | 8.27×10⁻¹⁰ |

All three followed one saddle with TRAH. The GPU FeO run switched
to AH at cycle 15 and took two AH steps before the saddle escape.
On CPU that opening stalled and switched directly to TRAH after 20
ordinary cycles. Different numerical paths can reach the same state.
The full 72-case device comparison, larger metal clusters and global
minimum searches remain outside this validation.

### Reproduction

```sh
python -m benchmarks.smartscf_hard
python -m benchmarks.smartscf_axis --recompute
python -m pytest -q tests/test_smartscf_multi.py tests/test_smartscf_gpu.py
python -m benchmarks.smartscf --start lean2ah --rough --gpu --fastjk
```

To regenerate all eight CPU cases, use one scratch folder. Each case
reuses one generated density across all nine runs. The individual
jobs below can also be run separately.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m benchmarks.smartscf_hard --run "$SCRATCH/hard" --cases h2 n2 feo cr2
python -m benchmarks.smartscf_hard --run "$SCRATCH/hard" --cases cof2_uks
python -m benchmarks.smartscf_hard --run "$SCRATCH/hard" --cases cof2 oh oh_pcm
python -m benchmarks.smartscf_hard --collect "$SCRATCH/hard" --data "$SCRATCH/hard.json"
```
