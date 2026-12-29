# Spin-conserving neutral EOM and spin-resolved Dyson orbitals in pair frames

[Neutral EE-EOM-UCCSD](../electrolites/local_uee_pair.py) and the
[fixed-\(T\) bra and field contractions](../electrolites/local_ueom_pair_dyson.py)
share an unrestricted [pair reference](M3_LOCAL_UEOM_PAIR.md) with IP
and EA. The spin-orbital amplitudes come from completed QRO or ROHF
DLPNO-CCSD. The equations below are an explicit Electrolites projection.
Agreement with a particular published or ORCA excited-state domain
prescription has yet to be established.

[Spin-resolved neutral transition densities](M3_LOCAL_UEE_PAIR_DENSITY.md)
provide unrelaxed length-gauge intensities and separate controls for
the bra and both excited-state projections.

[External determinant estimates](M3_LOCAL_UEE_PAIR_EXTERNAL.md)
separate the omitted left and right residuals, include strong-pair
virtual truncation, and report a small effective matrix for the chosen
root window. Amplitude-based domain growth and root-span comparisons
are available alongside the original residual ranking.

[CUDA graph replay](M3_LOCAL_EE_GRAPH.md) covers repeated neutral
contractions, their initialization cost and the device memory budget.

The neutral model keeps \(M_s\). It does not project onto a pure total
spin \(S\) or provide spin-flip roots. A local ground-state right
amplitude remains fixed throughout. Converging the neutral projection,
the bra projection and the charged projection answers three different
questions at this \(T\). The separate untruncated ground-state control
below tests the DF-UCCSD limit.

## Usage

Given a completed open-shell `solver`, the following keeps the occupied
LMOs, adds weak-pair MP2 strips on demand and starts with the strong
ground-pair particle frames.

```python
from electrolites import local_ueom_pair as pair
from electrolites import local_uee_pair as ee, local_ueom_pair_dyson as dy

ref = pair.from_dlpno(solver, missing='mp2')
p = ee.Problem(ref, mode='projected')
path = p.refine(p.local_space(), 2, left=True, target=1e-6,
                max_steps=12, add=4, coverage=.95)
print(path.converged, path.warnings)
for roots in path.steps:
    print(roots.space.size, roots.energies, roots.singles_weight,
          roots.projected_residual, roots.full_residual)

bra_path = dy.refine_lambda(ref, mode='projected', target=1e-7, add=4,
                            coverage=.95, max_steps=18, warm_start=True)
bra = bra_path.steps[-1]
print(bra_path.converged, bra.full_residual, bra.singles_residual)

for sector in ('IP', 'EA'):
    signed = pair.Problem(ref, sector, mode='projected')
    for spin in ('alpha', 'beta'):
        space = ref.local_space(spin, sector=sector)
        charged = signed.solve_local(space, 2, check_full=True)
        d = dy.orbitals(bra, charged)
        print(charged.energies, charged.full_residual,
              d.spin_residue, d.pole_strength)
```

Use `p.solve(space, nroots, left=True, check_full=True)` and
`dy.solve_lambda(ref, space)` for single projections or supply
`p.full_space()` for every active determinant through doubles.
Both APIs use `mode='direct'` by default. The projected variant
accepts `backend='gpu'`. The host retains the ground-state dressing,
link preparation, iterative eigensolver, GMRES, the disconnected
part of the bra equation, full checks and final Dyson contractions.

For expanded joint-spin charged rows, pass the bra to
`signed.solve(space, 2, dyson=bra)`. The corresponding result is
`roots.dyson`. `dy.orbitals` accepts expanded or reduced rows and
preserves the input packing in `right` and `left`. `batch` limits
the number of roots in intermediate charged panels. The bra and
charged spaces can have different virtual frames, but must use the
same pair reference and occupied rotations.

An [optional Lambda truncation model](M3_LOCAL_UEOM_PAIR_RESPONSE.md)
estimates the effect of discarded virtuals on both charged and
neutral observables. To guide enlargement with these omitted
amplitudes, pass `weight='amplitude'` to `dy.refine_lambda`.
A [separate observable selector](M3_LOCAL_UEOM_PAIR_GOAL.md)
can prioritize a specified signed residue or oscillator strength.

## Determinant metric

Let \(s,t\) denote \(\alpha,\beta\). Singles retain the full canonical
active occupied and virtual coordinates for each spin. The code rotates
the occupied leg to each spin's own LMOs. A hole pair \(i_s,j_t\)
has particle frames \(Q^s_{ij},Q^t_{ij}\) within the active canonical
virtuals. A retained matrix \(A\) represents the physical block
\(Q^s_{ij} A (Q^t_{ij})^T\). The simultaneous reversal rule is
\(A^{ts}_{ji}=(A^{st}_{ij})^T\).

* For equal spins retain \(i>j\) and the strict lower triangle of
  the skew matrix in one common frame. A rank \(k\) gives
  \(k(k-1)/2\) coordinates.
* For the ordered \(\alpha\beta\) sector retain all \(i,j\), with a
  \(k_\alpha\) by \(k_\beta\) matrix. In particular, the beta particle
  space can include singly occupied spatial orbitals.

These are orthonormal determinant coordinates. Each equal-spin pair
contributes half its full squared Frobenius norm, and each independent
opposite-spin pair contributes its full squared norm. The projection
\(P\) into canonical determinant coordinates satisfies \(P^TP=I\).
Reduced vectors are rows. The right rows have unit norm and the paired
left rows obey `left @ right.T = I`. The singles weight is the squared
norm of the right singles. `Space.expand` and `Space.compress` are
diagnostic conversions to and from the canonical packed order of
PySCF. The iterative actions work directly with the reduced rows.

## Neutral commutator

Write \(\bar H=e^{-T}He^T\) and \(J_{\mu\nu}
=\langle\mu|[\bar H,\tau_\nu]|0\rangle\). The retained operator is
\(P^TJP\). The following equations show how the
[one-body responses](../electrolites/_local_uee_pair_global.py)
and [strip action](../electrolites/_local_uee_pair_direct.py)
reuse the spin-resolved charged kernels.

Denote the spin-specific T1-dressed RI factors by \(Z_{Pmi}\)
(occupied-occupied), \(C_{Pae}\) (virtual-virtual) and \(B_{Pia}\)
(occupied-virtual). In the paired order \((s,t,s,t)\), let
\(G_{ijab}^{st}=B^s_{Pia} B^t_{Pjb}
-\delta_{st} B^s_{Pib} B^s_{Pja}\) and
\(w_{st}=1/(1+\delta_{st})\). \(D^{st}_{ijab}\) denotes ground
doubles. Repeated internal indices and spectator spins are contracted.
For singles \(X\) and lifted ordered doubles \(A\), set
\(\rho_P=\sum_{tjb}B^t_{Pjb}X^t_{jb}\). With \(f\) the dressed
occupied-virtual Fock block, the contributions are

\[
\begin{aligned}
 \sigma^s_{ia}={}&(J_{11}X)^s_{ia}+f^t_{jb} A^{st}_{ijab}
 +C^s_{Pac} B^t_{Pjb} A^{st}_{ijcb}
 -Z^s_{Pki} B^t_{Pjb} A^{st}_{kjab},\\
 U^s_{ae}={}& C^s_{Pae}\rho_P-C^s_{Paf}X^s_{mf} B^s_{Pme}
 -w_{st}G^{st}_{ijef}A^{st}_{ijaf},\\
 M^s_{mi}={}& Z^s_{Pmi}\rho_P-B^s_{Pme}X^s_{ne}Z^s_{Pni}
 +w_{st}G^{st}_{mjab}A^{st}_{ijab}.
\end{aligned}
\]

The singles block combines the dressed occupied and virtual Fock
terms with the mixed particle-hole link. Its correlated term is the
composition of a \(G\) and a \(D\) contraction. The transpose reverses
their order. For an ordered target the common doubles response is

\[
 \Gamma^{st}_{ijab}
 = U^s_{ac}D^{st}_{ijcb}-M^s_{mi}D^{st}_{mjab}
 -X^s_{ma}W^{st}_{mbij}+W^{st}_{abej}X^s_{ie}.
\]

The last two terms use the IP and EA singles-to-doubles links in
the local occupied basis. Sum \(\Gamma^{st}_{ijab}\) and
\(\Gamma^{ts}_{jiba}\) and project the equal-spin matrix onto its
skew part. Apply the virtual one-body terms in the same two
orientations. The occupied ladder includes both negative occupied
Fock terms via `occupied`. The mixed \(W_{mbej}\) links act between
pairs sharing a hole, with the exchanged particle order for like
spins and the cross-spin link for unlike spins. The particle ladder
on a given pair has the form

\[
 \mathcal L^{st}_{ab,cd}= C^s_{Pac} C^t_{Pbd}
       + w_{st}^2 D^{st}_{mnab}G^{st}_{mncd}.
\]

Here the \(m,n\) sum runs over all ordered spin-compatible pairs.
The factor \(w_{st}^2\) accounts for both the particle and hole
multiplicities. The algebraic transpose includes the same determinant
weights when lifting the packed inputs. The adjoint of each one-body
response returns to singles and doubles before packing.

## Fixed-\(T\) bra and fields

Set \(E=\langle0|\bar H|0\rangle\), \(b_\nu=\langle0|\bar H|\nu\rangle\)
and \(z_i^a=\langle i^a|\bar H|0\rangle\). The retained bra solves

\[
  [P^T(J+\Delta)P]^T\lambda=-P^T b^T,\qquad
  (J+\Delta)_{\mu\nu}=\langle\mu|(\bar H-E)|\nu\rangle .
\]

The row \(b\) consists of \(f,G\) in determinant coordinates.
Multiplying a trial single by the reference singles residual contributes

\[
 (\Delta X)^{st}_{ijab} =
 X^s_{ia} z^t_{jb} + z^s_{ia} X^t_{jb}
 -\delta_{st}(X^s_{ja}z^s_{ib}+z^s_{ja} X^s_{ib}).
\]

Higher products lie outside singles and doubles. Its transpose gives
\(\sum_{tjb} L^{st}_{ijab}z^t_{jb}\) in the local singles, with \(L\)
the lifted dual pair. This correction can be important for a
nonstationary ground state. It vanishes when the reference singles
residual is zero. The reported `singles_residual` is \(\|z\|\), separate
from the projected and full bra residuals.

The two spin-resolved [Dyson amplitudes](M3_UEOM_DYSON.md) use the
same sign and field order as the canonical UCCSD implementation. Let
\(x,Y\) and \(r,R\) be the left and right charged rows, with the
primary spin \(s\) and the spectator spin \(t\). Use \(u,D\) and
\(\ell,L\) for the ground singles and doubles of \(T\) and Lambda.
Define \(A_{ik}^s=w_{st}D^{st}_{ijab}L^{st}_{kjab}\) and
\(V_{ac}^s=w_{st}D^{st}_{ijab}L^{st}_{ijcb}\). The charged-bra
direction \(c\) and ground-bra direction \(g\) for IP are

\[
\begin{aligned}
 c_i &=x_i, & c_a &=u^s_{ia}x_i-w_{st}D^{st}_{ijab}Y^{st}_{ijb},\\
 g_a &=\ell^s_{ia}r_i-w_{st}L^{st}_{ijab}R^{st}_{ijb}, &
 g_i &=r_i-u^s_{ia}g_a-\ell^t_{jb}R^{st}_{ijb}-A^s_{ik}r_k.
\end{aligned}
\]

EA gives

\[
\begin{aligned}
 c_a &=x_a, & c_i &=-u^s_{ia}x_a-w_{st}D^{st}_{ijab}Y^{st}_{jab},\\
 g_i &=-\ell^s_{ia}r_a-w_{st}L^{st}_{ijab}R^{st}_{jab}, &
 g_a &=r_a+u^s_{ia}g_i+\ell^t_{jb}R^{st}_{jab}-V^s_{ac}r_c .
\end{aligned}
\]

Each contraction fixes one spectator hole \(j_t\) before lifting
ground panels. The implementation contracts \(r\) before forming
the density products. The inactive spin and all frozen MOs remain
exactly zero. MO results are transformed to AOs by the corresponding
spin coefficients. `residue` is the signed product \(c^Tg\) summed
over spins. `pole_strength` is \(\|c\|\|g\|\). Refining Lambda changes
only the ground-bra direction when the charged rows are fixed.

## Numerical and memory controls

The default neutral diagonal consists of dressed one-body gaps in
the active singles or local doubles frames. Real thick-restart
Davidson includes low singles as well as low diagonal guesses. For
`left=True`, independently solve the transpose, match energies and
biorthogonalize within tied groups. `method='dense'` is available for
small checks. The projected residual uses the larger of the relative
two-sided norms. The full check evaluates

\[
 \max\left(
 \frac{\|J P r - \omega P r\|}{\|r\|},
 \frac{\|J^T P l - \omega P l\|}{\|l\|}
 \right)
\]

one target pair at a time, including omitted pairs. The left term is
absent for right-only solves. GMRES uses the same approximate diagonal
in the Lambda equation and tests absolute residuals. A failure of the
projected solve raises. An unmet external target after refinement
leaves `path.converged` false.

Both adaptive solvers project out retained directions on each virtual
leg and use the [leading singular vectors](../electrolites/_local_uee_pair_refine.py)
of the residual panels stacked over roots and available sides.
For equal spins one common frame suffices by skew symmetry. `add` bounds
the new vectors per leg, except that an empty wedge needs two directions.
A completely absent rectangular pair enters with one vector on each
leg. For `coverage` below one, select the requested fraction of the
candidate squared singular-value mass after this per-leg cap and a
\(10^{-13}\) singular-value floor. Directions needed to create a
nonempty block enter together. When the coverage cut lands inside
a group of equal weights, retain all candidate weights within
\(10^{-12}\) relative to the boundary. This rule acts after the
per-leg cap and can exceed the requested fraction. The actual
full residual, including retained components, controls convergence.
`warm_start=True` transfers the previous Lambda solution into the
enlarged frames.

For a single Lambda residual \(Z\) on a previously empty rectangular
pair, the particle legs use \(Z\) and \(Z^T\). Their nonzero singular
values coincide. Keeping the next direction on only one side projects
the corresponding rank-one term to zero. The
[cutoff test](../tests/test_local_uee_pair_refine.py) uses frozen-core
QRO NH₂/6-31G with MP2 weak-pair completion. In the first expansion
with two candidates per leg and 90% coverage, the second squared
singular value on pair \((3\alpha,0\beta)\) was 0.00169409741995909
on both legs. The coverage target fell between the two contributions.
Rounding could therefore select either the 1 by 2 or 2 by 1 frame.
Both 662-dimensional controls gave a full residual of 0.08065694 Eh,
with 1,048,376 or 1,048,032 projected bytes. Taking both directions
gave 664 coordinates, 1,052,304 bytes and 0.06909220 Eh. These values
refer to the first expansion and do not certify convergence.

Check `path.matches` for root order, scores and individually accepted
labels. The score is the absolute cosine of right rows or the geometric
mean of absolute left and right cosines. `path.warnings` reports
unresolved matches and changes of order between solves. Even a small
residual for every computed root cannot exclude a missing root or
provide a universal energy error bound for a non-normal matrix.

* `mode='direct'` uses [spin strips](M3_LOCAL_UEOM_PAIR.md), retaining
  one row per spin ordering of the ground doubles and integrals, and
  a set of mixed links for one hole. With \(o,v\) representative active
  sizes and \(N_\mathrm{aux}\) auxiliary functions the persistent
  three-index factors scale as \(O(N_\mathrm{aux}(o+v)^2)\).
  A full pair panel is \(O(ov^2)\). The response matrices use
  \(O(o^2+v^2)\) per trial. The default iterative path requires neither
  global spin \(T_2,\Lambda_2,R_2\) arrays nor a dense Jacobian.
* `mode='projected'` caches the two singles links, one-body response
  maps, projected pair-to-pair coupling factors and the local particle
  ladder. For \(p\) ordered blocks of typical rank \(k\) the payload
  scales as \(O(pk^4+p(o+v)k^2+p^2 k^2)\). No locality assumption
  eliminates the \(p^2\) occupied coupling count. The cache trades
  storage for repeat cost. `cache_mb` defaults to half the reference
  memory limit and applies to projected links only. A conservative
  precheck can raise `MemoryError`. Use direct mode for a lower
  memory footprint. `cache_bytes` excludes the ground factors,
  eigensolver, work arrays and allocator overhead.
* With `backend='gpu'` the [projected action](../electrolites/_local_uee_pair_projected.py)
  and [one-body factors](../electrolites/_local_uee_pair_device.py)
  stay on device between applications. Weak MP2 strips, when enabled,
  are regenerated on device. Host trial and result rows cross the
  device boundary on every action.

## Validation

[H₅ tests](../tests/test_local_uee_pair.py) use an independent
Hamiltonian on all \(2^{10}\) Fock determinants, exact AO pair
Cholesky factors and independent occupied rotations. The tests evaluate
both \(B^T[\bar H,\tau]|0\rangle\) and \(B^T(\bar H-E)B\) for full and
truncated determinant columns \(B\). They compare the complete right
and transpose actions, both full residuals, the exact finite-dimensional
bra solution and [both field directions](../tests/test_local_ueom_pair_dyson.py)
for all four charged channels. Scaling only the ground doubles by 0.8
produces a nonstationary control. Omitting the disconnected term then
leaves a residual above \(10^{-5}\) Eh even with the exact projected
bra. Additional tests disable global amplitude construction, canonical
integral transformation and trial vector expansion.

The [driver](../benchmarks/local_uee_pair.py) and [numerical records](../benchmarks/data/local_uee_pair.json)
use frozen 1s orbitals, def2-SVP/C fitting and Boys minimum checks.
The screened cases use `T_CUT_PAIRS=.004`, `T_CUT_PNO=1e-4` and MP2
completion. They compare with full PySCF tensor controls at the same
reconstructed \(T\). For the unscreened case a separate DF-UCCSD
calculation converges on the same semicanonical determinant.
The EE and Lambda domains grow independently with `add=4` and
`coverage=.95`. The full residual target is \(10^{-8}\) Eh.
Every row below refers to the two lowest neutral roots.

| Molecule and determinant | EE initial → final / full | Initial energies (Eh) | Final energies (Eh) | Initial maximum full residual (Eh) |
|---|---:|---:|---:|---:|
| NH₂/6-31G QRO | 655 → 1178 / 1199 | 0.077077, 0.290544 | 0.066243, 0.274525 | 0.1918 |
| CH₂/6-31G triplet QRO | 148 → 905 / 905 | 0.243732, 0.289866 | 0.205277, 0.258763 | 0.2241 |
| NH₂/def2-SVP QRO | 2352 → 6292 / 6292 | 0.086258, 0.277904 | 0.074240, 0.264795 | 0.2023 |
| NH₂/def2-SVP ROHF | 2352 → 6292 / 6292 | 0.086202, 0.277908 | 0.074234, 0.264800 | 0.2023 |
| NH₂/def2-SVP QRO, unscreened | 6292 / 6292 | 0.074803, 0.265341 | 0.074803, 0.265341 | 2.1e−10 |

Each adjacent-step match was accepted with a score above 0.986.
The tight residual target uses most or all of the EE space in these
examples. The screened QRO and unscreened QRO first roots still
differ by \(5.64\times10^{-4}\) Eh after excitation refinement.
Both 6-31G cases were also diagonalized explicitly using one PySCF
`EOMEESpinKeep` action per canonical determinant. The maximum
Davidson energy discrepancy was \(1.11\times10^{-12}\) Eh. Complete
two-sided matrix residuals agreed with the strip diagnostics at
every refinement step within \(1.2\times10^{-15}\) Eh.
For the unscreened 6292-dimensional def2-SVP case the same
column-by-column test with the independently converged DF-UCCSD
amplitudes gave 0.07480339215 and 0.26534058133 Eh. The largest
energy difference from the projected solver in complete domains
was \(3.40\times10^{-12}\) Eh, and the two-sided residual norms
agreed within \(1.88\times10^{-12}\) Eh.

For the charged controls, hold the two lowest charged rows fixed in
each local IP and EA spin channel. The following maximum errors
cover both spins and both sectors. The dense comparison uses
PySCF Lambda and all active ground amplitudes.

| System | Lambda dimensions | Initial bra residual (Eh) | Initial → final residue error | Final ground-bra MO error |
|---|---:|---:|---:|---:|
| NH₂/6-31G QRO | 655 → 1169 | 0.2103 | 0.00732 → 8.63e−13 | 2.16e−10 |
| CH₂/6-31G triplet QRO | 148 → 891 | 0.2540 | 0.00680 → 4.45e−12 | 6.68e−10 |
| NH₂/def2-SVP QRO | 2352 → 6292 | 0.06246 | 0.000162 → 5.93e−13 | 1.87e−11 |
| NH₂/def2-SVP ROHF | 2352 → 6292 | 0.06238 | 0.000166 → 5.40e−13 | 1.73e−11 |

In the untruncated NH₂/def2-SVP case the pair bra differs from the
independently converged DF-UCCSD Lambda by at most \(2.14\times10^{-11}\)
per determinant. The eight IP/EA energies, residues and pole strengths
reproduce the earlier [IP](../benchmarks/data/local_ueom_orca7.json)
and [EA](../benchmarks/data/local_uea_orca7.json) Electrolites controls
within \(5.2\times10^{-11}\) in atomic units. The driver also records
the same energy differences to the earlier ORCA 7.0.0 controls.
In particular the second alpha IP is 0.004596 Eh below the direct
local result from ORCA. See the [amplitude counts and threshold comparison](M3_LOCAL_UEOM_PAIR.md#eight-direct-davidson-controls)
and [ORCA open-shell Dyson export diagnostics](M3_LOCAL_EOM.md#nh₂def2-svp-ip-and-orca-700).
No new assumption about the exported orbital convention enters
these tests.

For screened QRO NH₂/def2-SVP the initial 2352-coordinate CPU
calculation took 0.332 s direct and 0.020 s projected for a repeated
two-row right and left action. The latter stored 7.16 MB of links.
Measured allocation peaks including setup and both actions were
1.48 and 9.00 MB respectively. The ground reference was already
built. Timings are medians of three repetitions with two BLAS
threads. Allocation peaks use `tracemalloc` and include tracing
during setup. They do not measure process RSS. The [A100 tests](../tests/test_local_uee_pair_gpu.py)
on NH₂/6-31G with zero and MP2 completion found maximum CPU/GPU
differences of \(4.45\times10^{-15}\) in the neutral action,
\(1.05\times10^{-16}\) in the Lambda coefficients after matching
frames, and \(4.45\times10^{-16}\) in the Dyson residues.

[Additional timings](../benchmarks/data/local_uee_pair_gpu.json)
use a single A100 node, the same CPU reference on both backends,
and the median of five warm forward-plus-transpose repetitions
with host trial and result rows. For the screened def2-SVP case
with 2352 reduced coordinates, two rows took 0.0215 s on two host
threads and 0.516 s on device. Increasing to eight rows gave 0.0434 s
and 0.508 s respectively. The resident CuPy pool increment after
setup was 8.31 MB. The many small separate link operations are costly
on these small test systems. The measurements favor the CPU here.
The GPU setup and action allocation figures exclude the CUDA context
and other allocations outside the CuPy pool.

## Reproduction

Run these commands at the repository root. The last two commands require
a CUDA device. Use scratch for temporary PySCF files.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pytest -q tests/test_local_uee_pair.py tests/test_local_ueom_pair_dyson.py tests/test_local_uee_pair_archive.py
python -m pytest -q tests/test_local_uee_pair_refine.py
python -m benchmarks.local_uee_pair
python -m benchmarks.local_uee_pair --cases limit --full-matrix
python -m pytest -q tests/test_local_uee_pair_gpu.py
python -m benchmarks.local_uee_pair_gpu --out "$TMPDIR/uee-device.json"
```
