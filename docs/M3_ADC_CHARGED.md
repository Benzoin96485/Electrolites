# Complete low-energy windows for IP- and EA-ADC(2)

`electrolites.adc_charged.solve` returns the lowest removal (`"ip"`) or
addition (`"ea"`) poles, including the entire last energy group. It works
with closed-shell RHF and spin-unrestricted UHF references on CPU or CUDA.
Use it to see both the main lines and weak satellite states. The
one-electron spectral weights exclude outgoing-electron matrix elements
and absolute cross sections.
For a selected ionization edge use
[CVS-IP windows](M3_ADC_CVS_IP_WINDOW.md) with `ncvs` or `core_orbitals`.
To separate main and satellite contributions to the eigenvectors,
use [spin configurations](M3_ADC_ION_CONFIGURATIONS.md).

```python
from pyscf import gto, scf
from electrolites import adc_charged as ions

mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
a = ions.solve(mf, "ea", 2, solver="lanczos")
print(a.window_sizes)                   # (2, 3)
for g in a.pole_groups:
    print(g.indices, g.centroid, g.pole_strength)
pi = a.pole_groups[-1]                  # (1, 2)
residue = pi.density()                  # (2, nao, nao)
moment = pi.density(order=1)

u = ions.solve(mf.to_uhf(), "ea", 3, solver=ions.Rootwise(method="lanczos"))
print(u.window_sizes, u.spin_channels)  # (3, 6), both spins of each spatial root
print(u.rank_check["spin_observed"])
```

## Energies and spin

Energies `E` are $E_k(N\pm1)-E_0(N)$ in hartree. Positive IP is a cost
to remove an electron. Negative EA-sector energy means a bound addition
in this vertical model. The conventional positive electron affinity of a
bound state is $-E_k$ in this convention. `U` stores column eigenvectors,
`P` the pole strengths, `X` the active MO Dyson coefficients, and `dyson`
their AO representation in shape `(2, nao, nroot)`. These public arrays
and `conv` and `residual` reside on the host.

- Each RHF column represents one spatial doublet. Its `spin_channels`
  label is `"both"`. Its two equal Dyson rows describe **separate**
  removal or addition partners. $P_k=2\|X_k\|^2$.
- A UHF column has label `"alpha"` or `"beta"` for the electron removed
  or added. `X` is a pair of arrays. Only the labeled spin contributes
  to $P_k$. No pure total spin is assumed. The lowest $k$ roots refer
  to the union over both spins. A UHF calculation at the RHF limit
  counts both partners separately and can include other total spins.
  [Charged spin matrices](M3_UADC_ION_SPIN.md) resolve the total spin
  expectation within each conserved projection.

For full second-order intermediate-state representation (ISR) moments,
$X^s=T^sU$ and $d_k^s=C^s X_k^s$. See
[Banerjee and Sokolov, Eqs. (15)–(18), (44)](https://arxiv.org/pdf/2012.06714#page=3)
and [the restricted metric and moments in Eqs. (46)–(50)](https://arxiv.org/pdf/2012.06714#page=14).
For each complete group $G$ the spin-resolved AO spectral moment is

```math
D^s_m(G)=\sum_{k\in G} E_k^m d^s_k (d^s_k)^T,\qquad m=0,1 .
```

`density(order=m)` returns the two matrices. Contract each with the AO
overlap and sum the traces for `pole_strength` or `first_moment`.
`strengths` retains the two spin contributions per root. `centroid` is the
first moment divided by the weight, or `None` for zero weight. Both
matrices are invariant under rotations among exactly degenerate roots.
The first moment uses each actual energy in a group of nearby roots.
An AO Dyson residue differs from the full ion density. For fixed-orbital
populations see [RHF](M3_RADC_CHARGED.md) and [UHF](M3_UADC_POPULATION.md).
For signed vibrational bands see [tracked ions](M3_ADC_ION_VIBRATION.md).

## Solving and checking the window

A converged real canonical gas-phase molecular reference, a positive
active gap and at least one active occupied and virtual orbital in each
spin are required. `frozen` accepts a common core count, original
zero-based indices for RHF or one index list per spin for UHF. It may
include virtual orbitals. Set `auxbasis="cc-pvdz-ri"` for a correlation
fit independent of the SCF fit. Set `gpu=True` for the CUDA amplitudes,
matrix actions, eigensolve, ISR moments and Schur counts. Reference
checks and the final group analysis run on the host.

The restricted doubles metric is $2I-P_{ij}$ for removal and $2I-P_{ab}$
for addition. $P$ here exchanges the two like indices. With $i$ main
orbitals and $a$ opposite-type orbitals the physical dimension is
$i+i^2a$. UHF uses orthogonal spin-orbital configurations. For main
counts $i,j$ and opposite counts $a,b$ the two spin dimensions are
$i+\binom{i}{2}a+ijb$ and $j+\binom{j}{2}b+ija$. We solve them separately,
then merge the roots in increasing energy order. The final vectors must
be orthonormal in the original physical metric, and the AO strengths
must agree with the transition calculation.

`solver="auto"` selects dense or Davidson in each physical block.
[Block Lanczos](M3_ADC_LANCZOS.md) and [sequential locking](M3_ADC_ROOTWISE.md)
support `"lanczos"`, `"rootwise"`, `ions.Lanczos(...)` and
`ions.Rootwise(...)`. `lanczos_history` or `rootwise_history` records each
window attempt by spin. The CPU and restricted CUDA solvers can retain
two additional guard states per block. Size limits on an iterative basis
apply to each search, including its guard states. `max_roots` limits the
requested window at each attempt.

A small residual alone can miss a lower root. The independent
[Schur inertia](M3_ADC_EE.md#why-ask-for-additional-roots) sweep counts
roots on either side of every group of overlapping $\pm$`margin`
intervals. UHF checks each spin count and the total. The last computed
root at $E$ could have a missing neighbour in $(E+m,E+2m]$ for
$m=$ `margin`. When the full space has yet to be exhausted, one extra
count at $E+2m$ checks that gap in the same sweep. `rank_check` contains
the expected and observed cumulative ranks and the outer count when
applicable. The counters reject cuts within their numerical clearance
of a doubles pole or a zero of the Schur complement. Choose a different
margin in that case. The defaults are $10^{-6}$ Eh for the margin,
$10^{-9}$ for the count clearance and $10^{-9}$ Eh for `tol_residual`.

An incomplete count starts a larger solve up to `max_roots`, by default
`min(dimension, max(2*nroots, nroots+8))`. Failure at the cap raises an
exception. `requested_nroots` and `window_sizes` preserve the request and
attempts. Only the accepted prefix remains in the public parent and its
excited-state solver. Use a fresh solve for a different window.

## Independent checks

```bash
python -m benchmarks.adc_charged --tiny
python -m benchmarks.adc_charged
python -m benchmarks.adc_charged --tiny --gpu
python -m benchmarks.adc_charged --gpu
python -m benchmarks.adc_charged_orca --audit
```

The [small controls](../benchmarks/adc_charged.py) build antisymmetrized
spin-orbital tensors directly from conventional or independently fitted
AO integrals. EA follows by exchanging particles and holes, negating
orbital energies and restoring the original MO order. A spin-raising
null space selects the restricted doublets. Ten complete STO-3G
spectra cover 443 poles in water, NH₂ and triplet CH₂. The comparison
includes frozen virtuals, unequal spin masks, ambiguous packed integral
axes and the AO matrices before any trace.

The larger controls use independent PySCF solves on explicitly fitted
AO integrals for water, LiH and NH₂ in cc-pVDZ. The Li d exponent is
0.1239 for the same basis as the native probe. NH₂ freezes one core
per spin. Each sector runs with all three solvers. Requesting two LiH
addition roots gives three, at −0.00192243348 and a repeated
0.03916951203 Eh. The nonsymmetric reference can normalize each vector
while leaving a mutual overlap of 0.243 within this Π pair. The control
forms its projector with the inverse physical Gram matrix. A full
independent 595-state particle-hole construction verifies the result.

The table gives maximum absolute differences across each set of runs.
The two AO columns refer to individual spin and AO matrix entries.
Weights include both the zeroth and first overlap traces.

| Control | Backend | Energy (Eh) | AO residue | AO first moment | Weights |
|---|---|---:|---:|---:|---:|
| 443 explicit poles | CPU | 1.96e−14 | 2.77e−14 | 6.48e−14 | 6.45e−14 |
| 443 explicit poles | A100 | 3.02e−14 | 7.11e−14 | 7.19e−14 | 1.71e−13 |
| 18 fitted windows | CPU | 2.82e−13 | 1.57e−10 | 8.88e−11 | 8.02e−12 |
| 18 fitted windows | A100 | 2.80e−13 | 2.90e−10 | 5.55e−11 | 3.77e−12 |

## Native ORCA 7.0.0 diagnostics

[ORCA 7, Sec. 5.5.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
describes closed-shell ADC2 with EOM-like transition moments. The
[dispatch probe](../benchmarks/adc_charged_orca.py) records the actual
solver, simultaneous or separate batches, effective dimensions, residuals
and termination status for each IP-ADC2 and EA-ADC2 input. Run it in a
fresh directory with `--run DIR --orca /absolute/path/to/orca` and replay
with `--read DIR --save replay.json`.

All 24 [recorded cases](../benchmarks/data/adc_charged_orca7.json) exited
with status 11 and an MDCI error. In 19 cases every requested RHS batch
converged and printed energies before failure. In five IP cases the
request exceeded the hole count (three versus two for four LiH modes
and six versus five for water). The header reduced the guess and target
counts to the number of holes and the run stopped in the initial guess.
These records establish dispatch and failure stages for this build only.
No failed RHS printout is used as a reference pole or Dyson strength.
