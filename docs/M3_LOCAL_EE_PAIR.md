# Singlet and triplet EE-EOM-CCSD in RHF pair spaces

[Code](../electrolites/local_ee_pair.py) · [Independent tests](../tests/test_local_ee_pair.py) · [Water and chains](../benchmarks/data/local_ee_pair.json) · [Root selection](../benchmarks/data/local_ee_pair_roots.json)

The [adaptive-domain guide](M3_LOCAL_EE_PAIR_REFINE.md) covers
selection across pairs, physical root overlaps, warnings and an
optional second-order estimate of the external contribution.
For singlets, [Lambda response](M3_LOCAL_EOM_PAIR_RESPONSE.md#neutral-singlet-transitions)
estimates the effect of the ground-state bra truncation on transition
moments and oscillator strengths.

[CUDA graph replay](M3_LOCAL_EE_GRAPH.md) gives an optional PyTorch
backend for repeated GPU actions, with setup and crossover timings.

The solver consumes the [restricted pair reference](M3_LOCAL_EOM_PAIR.md)
without assembling the full ground-state doubles tensor. It projects the
connected CCSD excitation-energy commutator at a fixed, generally
nonstationary T. Both right and left iterations operate in the reduced
space. The full excitation limit is the [back-transformed EE
model](M3_LOCAL_STEOM.md) for that T. Restoring all excitation directions
does not remove a ground-state approximation. To recover canonical
DF-CCSD energies one must also converge the ground problem in complete
domains on the same fitted Hamiltonian.

This is an explicit Electrolites projection. No equivalence to an
ORCA excited-state domain selection or a published DLPNO-EE threshold
prescription is assumed. STEOM uses a different Hamiltonian and a
[separate pair solver](M3_LOCAL_STEOM_PAIR.md).

## Usage and error controls

Given the completed restricted DLPNO object `solver`, the following
requests four singlets with length-gauge strengths, then enlarges the
excitation domains. Use `missing='zero'` to omit weak ground pairs or
`'mp2'` for the restricted first-order completion documented with the
charged solver. This policy is independent of the excitation domains.

```python
from electrolites import local_eom_pair as pair, local_ee_pair as ee

ref = pair.from_dlpno(solver, missing='mp2')
p = ee.Problem(ref, mode='projected')
sp = p.local_space()
x = p.solve(sp, 4, properties='fixed_t', check_full=True)
print(x.energies, x.absorption.f, x.projected_residual, x.full_residual)
path = p.refine(sp, 4, left=True, properties='fixed_t',
                target=.002, add=3, max_steps=6)
print(path.converged, path.steps[-1].energies)
for x in path.steps:
    print(x.space.size, x.space.full_size, x.full_residual)

t = ee.Problem(ref, triplet=True, mode='direct')
y = t.solve(t.local_space(), 4, left=True, check_full=True)
print(y.energies, y.singles_weight)
```

* `local_space()` starts with strong-pair ground-state PNOs. This can
  produce large excitation errors. Check the full residual and increase
  the domains. `full_space()` retains all active virtual directions for
  every pair. A custom `ee.Space` takes an IP `LocalSpace` with the
  same ground occupied rotation and reverse-pair symmetry.
* `action(space, rows, left=True)` applies the Euclidean transpose in
  the reduced coordinates. `solve` uses a real thick-restart Davidson
  solver or, for small controls, `method='dense'`. Both enforce the
  maximum relative residual per root and side. The denominator uses
  dressed one-body gaps and a singles Coulomb/exchange estimate.
  Non-real target eigenvalues or a failed residual check raise.
* `check_full=True` additionally visits every physical pair, including
  absent pairs. It computes \(\|J P r-\omega P r\|_2/\|r\|_2\) and, if
  requested, the analogous transpose residual. The larger value is
  stored per root. The full checks use host strips even for a GPU solve.
* `refine` projects out existing directions on each particle leg of
  these residuals, combines roots and available sides and appends up
  to `add` leading right singular vectors per pair. It returns the
  complete sequence of solves. Inspect `converged` when the step limit
  is reached. Energies are sorted afresh at each step. Residuals certify
  the eigen-equations, not a state ordering or an energy error bound for
  a non-normal Jacobian.

## Coordinates

For each unordered occupied pair \(i\ge j\), use the same orthonormal
virtual matrix \(Q_{ij}\) for both particles. Its rank may vanish.
Given a reduced matrix \(A^{\rm loc}_{ij}\), the opposite-spin amplitude
is \(A_{ij}=Q_{ij} A^{\rm loc}_{ij} Q_{ij}^T\) and
\(A_{ji}=s A_{ij}^T\), where \(s=+1\) for singlets and \(-1\) for
triplets. Triplets add \(D_{ji}=-D_{ij}\) with \(D_{ij}^T=-D_{ij}\)
in the same pair basis. Singles retain all \(ov\) canonical coordinates
and are rotated to the LMO basis for contractions.

The packing preserves the sum of squared Frobenius norms over **ordered**
pairs. Independent opposite-spin entries have a factor \(\sqrt{2}\)
unless both composite indices coincide. Independent same-spin entries
have a factor 2. Thus \(P^TP=I\) in these coordinates. With \(m=ov\),
the full sizes are \(m+m(m+1)/2\) and
\(m+m(m-1)/2+o(o-1)v(v-1)/4\). The redundant triplet diagonal in the
PySCF convention is excluded. `Space.expand` and `compress` are dense
diagnostic conversions to and from that convention.

The determinant Gram matrix \(G\) multiplies singles by 2. On singlet
doubles it sends \(A\) to \(2A-A^T\), while on triplets it sends
\((A,D)\) to \((A,D/2)\). It commutes with the pair projector because
both particle frames are identical. The reported singles weight is
\(2\|r_1\|^2/(r^T G r)\). The left vectors in `Roots` are algebraic
duals with \(L^T R=I\) for columns. Physical de-excitation amplitudes are
\(G^{-1}L\).

## Connected action

Write \(B_{Pia}\) for the occupied-virtual RI factors,
\(C_{Pac}=B_{Pac}-t_{ia}B_{Pic}\), \(g_{ijab}=B_{Pia}B_{Pjb}\).
Repeated indices below are contracted unless they label the output.
Use the [pair dressing](../electrolites/_local_eom_pair_reference.py)
for the intermediates \(L_o,L_v,f,E,y,W\) and its streamed panels of
ground doubles \(T\). Let \(X\) be the local singles,
\(\Theta_{ij}=2A_{ij}-A_{ij}^T\) for singlets or \(A_{ij}+D_{ij}\)
for triplets. Set \(b=2\) or 0 respectively. The singles and the two
response matrices are

\[
\begin{aligned}
 \sigma_{ia} &= [J_{11}X]_{ia}
     +f_{jd}\Theta_{ijad}-E_{klid}\Theta_{klad}
     +C_{Pac}B_{Pjd}\Theta_{ijcd},\\
 U_{ac} &= b C_{Pac}B_{Pld}X_{ld}-C_{Pad}B_{Plc}X_{ld}
                  -g_{klcd}\Theta_{klad},\\
 H_{ki} &= (b E_{klid}-E_{lkid})X_{ld}+g_{klcd}\Theta_{ilcd}.
\end{aligned}
\]

Here \(J_{11}\) is the dressed singles action in the EE block. The two
common contributions to the ordered pairs are

\[
\begin{aligned}
 \Gamma_{ijab} &= U_{ac}T_{ijcb} - H_{mi}T_{mjab}
        -X_{ma}y_{mbij}+W^{vvvo}_{ab c j} X_{ic},\\
 F_{ij}(Z) &= \tfrac12\left[\sum_P C_P Z_{ij} C_P^T+
       \sum_{mn}T_{mn}(g_{mn}:Z_{ij})+
       \sum_{mn}W_{mnij}^{oooo} Z_{mn}\right]
       + Z_{ij} L_v^T-\sum_m (L_o)_{mj} Z_{im}.
\end{aligned}
\]

Write \(M_{jm},N_{jm}\) for the virtual matrices `wa[m]` and
`wb[m]` from `h.column(j)`. The unsymmetrized outputs are

\[
\begin{aligned}
 a_{ij} &= \Gamma_{ij}+F_{ij}(A)+\sum_m[
 \Theta_{im} M_{jm}^T - A_{im} N_{jm}^T - N_{jm} A_{im}],\\
 d_{ij} &= \Gamma_{ij}+\tfrac12 F_{ij}(D)+\sum_m[
 \Theta_{im}(M_{jm}-N_{jm})^T-N_{jm}A_{im}^T].
\end{aligned}
\]

Project \(a_{ij}+s a_{ji}^T\) and, for triplets,
\(d_{ij}-d_{ji}-d_{ij}^T+d_{ji}^T\) onto the destination frame.
The transpose action reverses the contractions and symmetry factors.
The direct and cached algorithms implement the same projected map.

## Singlet moments

`properties='fixed_t'` solves both sides and the retained adjoint
equation \(J_{\rm loc}^T z=-P^T\partial E/\partial T\) by GMRES.
The physical Lambda is \(G^{-1}z\), and \(r_0=-z^T r\).
The energy derivative uses \(2f_{ia}\) and \(2g_{ijab}-g_{ijba}\).
This uses a connected Jacobian even if the supplied T has a nonzero
CCSD singles residual. `absorption.singles_residual` reports its norm.

Use `properties='fixed_t_bra'` for the physical ground-bra equation
with the disconnected singles residual. The [two-bra comparison](M3_LOCAL_EE_PAIR_DENSITY.md)
also shows how to supply a separately refined Lambda and how to
compare with the unrestricted solver.

Both ordered spin-summed densities use active canonical MOs and the
PySCF one-body convention. The odd part of the ground density under
\(T\mapsto T\pm R\) gives the exact directional derivative because
the density is at most quadratic in T. Adding the reference and
left-contraction terms gives the forward transition. The reverse
density is linear in the physical de-excitation vector. The length
strength is \(2\omega\,\boldsymbol{\mu}_{0k}\cdot
\boldsymbol{\mu}_{k0}/3\). These are unrelaxed fixed-T properties.
No ground-state domain response, spin-orbit coupling or triplet
intensities are included.

## Capacity and cost

* `mode='direct'` (CPU default) obtains one occupied panel of \(T\)
  and \(g\) at a time and builds the mixed terms by column or row.
  It has no global \(o^2v^2\) doubles or mixed tensor, \(ov^3\) tensor,
  or \(v^4\) particle ladder. It retains RI factors of order
  \(n_{\rm aux}(o+v)^2\), \(o^3v\) dressed intermediates, pair frames
  and coefficients, and works with \(ov^2\) panels and tiled RI
  contractions. The Davidson subspace costs retained dimension times
  subspace width. Diagnostics and moments visit additional host panels.
* `mode='projected'` caches the particle ladder for each distinct
  retained frame and a table of projected links. For ranks \(k_p\)
  on ordered pairs the costs include \(\sum_p k_p^4\),
  \((\sum_p k_p)^2\), and \((o+v)\sum_p k_p^2\). This can become
  expensive for complete domains. `cache_mb` limits the projected
  payload with a conservative estimate before construction. Its
  default is half the reference memory setting. It excludes the
  reference, construction temporaries, Davidson vectors and device
  copies of the dressed Hamiltonian. `clear_cache()` releases the
  projected data. Neither implementation promises linear scaling.
* With `mode='projected', backend='gpu'` the right and transpose
  products run in CuPy. Real host rows cross the device boundary once
  per batch in each direction. Setup, Davidson, the full check and
  final densities use host arithmetic.

In water chains with `T_CUT_PAIRS=.001`, `T_CUT_PNO=1e-5` and
zero weak pairs the measurements below use PySCF 2.13.0 and three
CPU threads. These aggressive domain choices exercise storage.
They are unsuitable as evidence of excitation accuracy.

| Waters | Strong ordered pairs | Singlet retained / full | Triplet retained / full |
|---:|---:|---:|---:|
| 1 | 16 | 1213 / 3002 | 1433 / 3952 |
| 2 | 32 | 2648 / 46664 | 3104 / 66044 |
| 3 | 48 | 4216 / 234954 | 4899 / 339606 |
| 4 | 64 | 5952 / 741152 | 6861 / 1081936 |

The largest direct versus cached difference for random two-row forward
and transpose batches was \(3.56\times10^{-14}\). Four waters took
9.18 s versus 0.135 s for the two singlet products and 11.35 s versus
0.178 s for triplets after setup. The projected payload was 30.7 MB.
Python-traced peak allocation during setup and the first two products
was 53.6 MB direct and 84.3 MB cached, starting **after** reference
extraction. These figures exclude the eigensolve, untraced native
workspaces and device memory. Timings use a second, untraced batch.

## Numerical evidence

### A two-root omission in symmetric water

The [root replay](../benchmarks/local_ee_pair_roots.py) forms every
column of the **canonical** DF-CCSD Jacobian on H2O/6-31G with one
frozen orbital and def2-SVP/C fitting. Dense diagonalization of the
560 singlet and 696 nonredundant triplet coordinates gives the
following singlet energies in Hartree.

| Solve | First | Second returned | Third returned |
|---|---:|---:|---:|
| Full matrix | 0.30812149 | 0.39183192 | 0.40164742 |
| PySCF 2.13.0, two requested | 0.30812149 | 0.40164742 | |
| PySCF 2.13.0, three requested | 0.30812149 | 0.39183192 | 0.40164742 |
| Prior two-guess expanded solver | 0.30812149 | 0.40164742 | |
| Revised expanded solver, two requested | 0.30812149 | 0.39183192 | |
| Pair solver, two requested | 0.30812149 | 0.39183192 | |

The first two diagonal guesses have zero-based indices 24 and 16.
The omitted state has its largest component at 25, the third diagonal
guess. Its maximum absolute component on the first two guesses was
\(4.59\times10^{-14}\). A symmetry sector can remain absent from a
Krylov sequence. The previous expanded solve had residuals below
\(4.32\times10^{-11}\) Eh while missing the second singlet by
0.00981550 Eh. This isolates a root-selection issue for these inputs.
It is unrelated to the ORCA comparisons below.

The revised in-memory solver tracks two additional Ritz values when
available, starts with up to twice that enlarged count of low diagonal
directions and includes low singles. The expanded solver retains an
out-of-core fallback with extra roots and singles. Both in-memory
solvers agree with the explicit spectra within \(10^{-7}\) Eh for
requests of 2, 3 and 6 roots of each spin. More trial directions
reduce the risk of missing a sector. They cannot guarantee inclusion
in every system. Use an explicit matrix for small ambiguous cases.

### Fixed T, excitation truncation and external comparisons

For distorted H4 the [tests](../tests/test_local_ee_pair.py) construct
the commutator from the 256-dimensional spin-orbital Fock space.
Full and truncated virtual spaces, converged T and \(0.8T\), test
all singlet matrix elements, the Gram matrix, the two ordered
transition densities, the adjoint and the threefold degeneracy of
the triplets. Additional tests compare random projected actions
and transpose products to the canonical implementation.

For H2O/def2-SVP, the four lowest roots in each spin sector with
complete excitation spaces reproduce the earlier expanded archive
at each of three PNO cutoffs, the zero-cutoff frozen-core limit and
the all-electron limit. The largest absolute deviation over energies,
singles weights, singlet strengths and the singles residual was
\(6.88\times10^{-9}\). Restricting excitation domains to the ground
PNOs alone gives the following maximum energy differences in Eh,
measured against the full excitation result **at the same T**.

| PNO cutoff | Singlet | Triplet |
|---:|---:|---:|
| 1e-5 | 0.066466 | 0.061744 |
| 1e-6 | 0.036836 | 0.034317 |
| 1e-7 | 0.012776 | 0.011801 |

For the first case, including left residuals and adding up to three
directions per pair per step gives the sequence below. The target
0.002 Eh refers to full residuals. Both sequences reach the full
space after four additions. Non-Hermitian eigenvalues have no
variational monotonicity guarantee.

| Step | Singlet size | Error (Eh) | Full residual (Eh) | Triplet size | Error (Eh) | Full residual (Eh) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1213 | .066466 | .431207 | 1433 | .061744 | .572485 |
| 1 | 1843 | .005713 | .153960 | 2252 | .005834 | .205384 |
| 2 | 2409 | .000827 | .062202 | 3071 | .000806 | .082710 |
| 3 | 2965 | .000023 | .011632 | 3897 | .000040 | .018154 |
| 4 | 3002 | <1e-9 | <1e-9 | 3952 | <1e-9 | <1e-9 |

The [ORCA 7.0.0 comparison](M3_LOCAL_STEOM.md#orca-700-checks-and-discrepancies)
uses the original input variants, with no new fit. At zero ground
cutoff the largest four-singlet differences from ORCA bt-PNO EE
are 74.53 and 75.14 µEh for frozen core and all electrons. Canonical
RI differences are 5.47 and 5.86 µEh. The largest bt-PNO length
strength differences are 0.00278 and 0.00273. The bt inputs still
report COSX, and their default left vectors use different approximations.
The data do not isolate an ORCA error.

On an A100, both spins and both weak-pair completions gave a maximum
random forward error \(2.63\times10^{-13}\) against the expanded CPU
product. The largest transpose bilinear discrepancy was
\(2.56\times10^{-13}\). Relative to projected CPU solves, two-root
energy differences fell below \(2.2\times10^{-15}\) Eh and the largest
singlet strength difference was \(4.2\times10^{-17}\).

### Replay

```bash
python -m pytest -q tests/test_local_ee_pair.py tests/test_local_ee_pair_archive.py tests/test_bt_eom.py
python -m pytest -q tests/test_local_ee_pair_gpu.py
python -m benchmarks.local_ee_pair_roots
python -m benchmarks.local_ee_pair
```

The two benchmark modules compare to the archived numerical controls
by default. Use `--out FILE` to write a new record, and optionally
`--section water` or `--section clusters` for the second module.
