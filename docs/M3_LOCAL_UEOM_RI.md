# Direct RI spin IP and EA on local particle spaces

[local_ueom_ri](../electrolites/local_ueom_ri.py) solves the real,
collinear IP/EA-EOM-UCCSD problem in **one spin channel**. The input
is a PySCF or Electrolites DFUCCSD calculation or a reconstructed
QRO/ROHF [local_ueom](M3_LOCAL_EOM.md) reference. The reference
Hamiltonian, packed-coordinate metric and projector agree with that
module. The new implementation contracts the Jacobian in the retained
space. A projected action and its algebraic transpose use no canonical
EOM vectors, no four-virtual integrals and no global EOM driver.

This is an independent projected model. ORCA 7's open-shell DLPNO,
bt-PNO and density-fitted canonical calculations are separate controls.
Only the bt limit here restores every excitation at the supplied
reconstructed T. A full-space solve does not repair reference truncation.

## Use

```python
from pyscf import gto, scf
from pyscf.cc.dfuccsd import DFUCCSD
from electrolites import local_ueom as le, local_ueom_ri as ri

m = gto.M(atom='N 0 0 0; H .03 .8 .62; H 0 -.82 .59', spin=1, basis='def2-svp')
mf = scf.UHF(m).run(conv_tol=1e-13)
cc = DFUCCSD(mf, frozen=1)
cc.with_df.auxbasis = 'def2-svp-ri'
cc.run(conv_tol=1e-10, conv_tol_normt=1e-8, max_cycle=100)

for sector in ('IP', 'EA'):
    p = ri.Problem(cc, sector)
    for spin in ('alpha', 'beta'):
        s = le.pno_space(cc, spin, sector=sector, cutoff=1e-4)
        p.prepare(s)
        print(s.size, s.sector_size, s.full_size, p.action_bytes)
        p.release_intermediates()
        opts = dict(method='davidson', max_space=55, max_cycle=180)
        r = p.solve_local(s, 2, check_full=True, **opts)
        print(r.energies, r.projected_residual, r.full_residual)
        path = p.refine_local(s, 2, add=2, target=.01, **opts)
        print(path.converged, [m.accepted for m in path.matches])
        result = p.solve(path.steps[-1].space, 2, dyson=True, **opts)
        print(result.dyson.spin_residue)
```

* Energies are \(E(N\pm1)-E(N)\) in hartree. Positive EA-sector results
  put the attached state above the neutral in this basis. Both spins
  need at least one active occupied and virtual orbital.
* `size` counts retained coordinates, `sector_size` all coordinates
  of the selected spin and `full_size` both spin channels. Singles stay
  complete and canonical in the selected channel. The occupied rotations
  of the two spins may differ. With fixed active MOs, `le.track`
  compares reduced results in [independent localized frames](M3_LOCAL_UEOM_PAIR.md#tracking-across-localizations).
  Check the root assignments separately from residual convergence.
  Diagonal guesses can miss states near crossings.
* `solve_local` returns packed coordinates and always checks both
  projected residuals. `check_full=True` streams the full residual
  norms. `refine_local` uses both residuals for singular-vector growth.
  `solve` and `refine` explicitly request full rows, for example for
  Dyson orbitals. Ground-state Lambda uses the reference solver and
  its ordinary integrals.
* After an unfragmented UDLPNO run `d`, use `ref = le.back_transform(d)`,
  `ri.Problem(ref, sector)` and `ref.local_space(spin, sector=sector)`.
  `ref.full_space(spin, sector=sector)` gives the bt calculation.
  Reconstruction now uses only the three spin blocks of \((ia|jb)\)
  and the Fock matrices for MP2 completion and the UCCSD energy.
  Dyson properties require the explicit fixed-T option `dyson='fixed_t'`.
* `prepare` caches one spin operator. Treat the reference and the
  supplied spaces as immutable. `release_intermediates` discards host
  construction data, which a new projection or full check regenerates.
  `action_bytes` counts numeric arrays of the reduced operator including
  its diagonal. GPU references default to `backend='gpu'`. Projection,
  Davidson control and full diagnostics run on the host. CuPy handles
  the repeated projected contractions with host input and output rows.

## RI factorization

Use the spin-orbital connected equations in the public
[PySCF IP and EA actions](https://pyscf.org/_modules/pyscf/cc/eom_gccsd.html)
and [similarity intermediates](https://pyscf.org/_modules/pyscf/cc/gintermediates.html)
as algebraic references. The restricted implementation and its separate
spatial metric are described in [M3_LOCAL_EOM_RI](M3_LOCAL_EOM_RI.md).

Write \(i,j,m,n\) for occupied spin orbitals, \(a,b,e,f\) for virtuals,
\(t,D\) for singles and doubles, and
\(G_{mnef}=\sum_P (B^P_{me}B^P_{nf}-B^P_{mf}B^P_{ne})\).
Each RI factor \(B^P\) conserves spin. The [builder](../electrolites/_local_ueom_ri_factors.py)
stores only \(\alpha\alpha,\alpha\beta,\beta\beta\) for \(D,G\), with
ordered spins \((s,t,s,t)\). Reverse and crossed orientations follow by
antisymmetry. No spin-forbidden blocks are allocated.

Transform the particle, hole and virtual-occupied RI factors by \(T_1\).
Here the products are matrix products within spin and auxiliary slice.

\[
 C=B_{vv}-t^T B_{ov},\qquad Z=B_{oo}+B_{ov}t^T,\qquad
 L=B_{vo}-t^T B_{oo}+C t^T,\qquad
 J^P_{bj}=L^P_{bj}+\sum_{ne}B^P_{ne}D_{jnbe}.
\]

With repeated internal spin orbitals and auxiliary labels summed,
\(\mathcal P_{ij} X_{ij}=X_{ij}-X_{ji}\), and dressed one-body block
\(F_{me}=f_{me}+G_{mnef}t_n^f\), collecting the \(T_1\) terms gives

\[
\begin{aligned}
 W_{mnij}&=\mathcal P_{ij}(Z^P_{mi}Z^P_{nj})+\tfrac12 G_{mnef}D_{ijef},\\
 W_{abef}&=\mathcal P_{ab}(C^P_{ae}C^P_{bf})+\tfrac12 D_{mnab}G_{mnef},\\
 W_{mbej}&=B^P_{me}L^P_{bj}-Z^P_{mj}C^P_{be}-G_{mnef}D_{jnfb},\\
 W_{mbij}&=\mathcal P_{ij}(Z^P_{mi}J^P_{bj}+B^P_{me}Z^P_{ni}D_{njbe})
               -F_{me}D_{ijbe}+B^P_{me}C^P_{bf}D_{ijef},\\
 W_{abei}&=\mathcal P_{ab}(C^P_{ae}J^P_{bi}-B^P_{me}C^P_{bf}D_{miaf})
               -F_{me}D_{miab}+B^P_{me}Z^P_{ni}D_{mnab}.
\end{aligned}
\]

For example, in \(W_{mbej}\) with all equal spins both direct and
exchange RI terms survive. For \(m,e\) of spin \(s\) and \(b,j\) of a
different spin only \(B L\) survives in the first two terms. For
\(m,j\) of spin \(s\) and \(b,e\) of the other spin only \(-Z C\)
survives there. The two connected \(G D\) contractions can be evaluated
using the three stored spin blocks and their transposes. Swapping
\(G,D\) and transposing the one-body and transformed RI fields gives
the corresponding adjoint links.

## Projection and residuals

[IP](../electrolites/_local_ueom_ri_action.py) orders a pair as
\((i_s,j_t)\), with \(s\) removed and \(t\) the particle spin. Equal
spins use \(i>j\). Reversing a pair contributes a minus sign. The
virtual Fock block and shared-hole terms use a sparse graph of
projected links. The scalar occupied matrix contains \(W_{mnij}\)
and the negative one-body terms, stored separately for each spectator
spin. Its action uses overlaps of incident frames via bounded virtual
panels. The last term is a product through a common virtual vector
of spin \(s\).

EA orders the virtuals as \((a_s,b_t)\) on a hole \(j_t\). Use the
strict lower triangle for a wedge \(Q_j X Q_j^T\) with \(X=-X^T\).
Opposite spins retain the full rectangle \(Q_j X R_j^T\). For a
rectangular source feeding a wedge, antisymmetrize the result.
The adjoint sends an unpacked wedge into the rectangle with no extra
factor of two, since only the independent lower triangle carries
weight. The RI ladder acts as
\(\sum_P (Q^T C_s^P Q) X (R^T C_t^P R)^T\), plus the factorized
\(D G\) term over independent occupied pairs. Complete particle frames
differ only by orthogonal gauge, so they share one ladder per spin
combination. Scalar and mixed terms and the exact reduced diagonal
remain in the supplied frames.

[Projected EA cache choices](M3_LOCAL_EOM_EA_CACHE.md) allow either
leg of a partial rectangle to share an RI factor with other holes.
The timings below refer to the original `ea_cache='local'` layout.

[Full checks](../electrolites/_local_ueom_ri_residual.py) accumulate
\(\|(H-\omega)r\|/\|r\|\) and \(\|(H^T-\omega)l\|/\|l\|\) in the packed
metric. IP restores a shared-hole strip to contract \(G,D\) once and
consumes the results pair by pair. EA restores one hole at a time.
The maximum of the two norms controls enrichment. The particle cutoffs
and singular-vector policy are unchanged. A singular direction near
the existing \(10^{-13}\) absolute floor can depend on roundoff. For
two NH₂/6-31G alpha IP roots starting from singles alone we observed
a fourth pair singular value of \(9.5\times10^{-14}\). Adding four
directions then gave intermediate residual changes up to
\(2.4\times10^{-7}\) Eh between otherwise equivalent contraction orders.
Adding two resolved directions gave matching paths. Both four-direction
paths reached the same complete-space energies within \(6\times10^{-15}\)
Eh in this check.

## Cost and limits

Let \(o,v\) bound each spin's occupied and virtual counts, \(A\) the
auxiliary count, \(M\) the number of active IP pairs, \(r\) a typical
particle rank and \(L\) the number of IP shared-hole links. Ignoring
spin constants and storing both sides' single-double couplings, the
retained IP operator costs \(O(M^2+Lr^2+M(o+v)r)\). EA costs
\(O(ovr^2+oAr^2+o^3r^2+o^2r^2)\) before sharing identical ladders.
No dense retained Jacobian is needed in Davidson. The explicit
`matrix` and `method='dense'` controls do materialize that matrix.

Setup and full checks still use global \(T_2\), the paired \(G\)
blocks and RI factors of order \(o^2v^2+A(o+v)^2\). The ground solver,
optional Lambda step, large-domain EA ladders and dense occupied-pair
matrix can dominate. This is not a linear-scaling ground and excited
state algorithm. In particular the full-space residual can remain
large at aggressive cutoffs even for tightly converged projected roots.

## Verification

[Exact H₅ tests](../tests/test_local_ueom.py) Cholesky-factorize the
complete AO pair matrix for the RI path. They compare retained
Jacobians and transposes to an explicit Fock-space commutator
\(e^{-T}He^T R-R e^{-T}He^T\) acting on the reference. Cases cover
both channels, IP and EA, converged T and T scaled by 0.8, and both
Dyson directions including fixed-T Lambda. This checks the connected
operator even when the ground singles and doubles equations do not
vanish.

[Further CPU tests](../tests/test_local_ueom_ri.py) cover unequal
spin rotations, discontinuous rank patterns, zero blocks, active masks
with a frozen virtual, a single beta hole and perturbed amplitudes.
The closed-shell test embeds restricted rows and their duals into
both spin channels and checks that the embeddings commute with the
right and left actions. Davidson, streaming and refinement also run
with joint-space maps, dense construction and `cc.ao2mo` disabled.
[A100 tests](../tests/test_local_ueom_ri_gpu.py) use CPU and device
references for NH₂/6-31G and its QRO reconstruction. They check both
actions, diagonals, full and projected residuals, energies, Dyson
residues and the complete EA frame rotations.

```bash
python -m pytest -q tests/test_local_ueom.py tests/test_local_ueom_ri.py
python -m pytest -q tests/test_local_ueom_ri_gpu.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m benchmarks.local_ueom_ri
```

### Open-shell ORCA controls

The [driver](../benchmarks/local_ueom_ri.py) reruns QRO calculations
on the geometry in the existing ORCA 7.0.0
[IP](../benchmarks/data/local_ueom_orca7.json) and
[EA](../benchmarks/data/local_uea_orca7.json) archives. It compares
38 Electrolites roots at truncated and complete cutoffs, including
both Dyson residues and omitted-space residual norms. The maximum
differences from the archived joint-spin projections were
4.93e-11 Eh in energy and 5.10e-11 in residue. The two EA refinement
sequences also reproduce the old dimensions and energies within
4.91e-11 Eh.

The complete IP comparison uses lines 1–3 of alpha and 1, 2, 4 of
beta. The third beta root carries tiny one-hole weight. For EA use
the first three unfiltered RI lines and only the two main bt-PNO
lines. Several other ORCA controls stopped early or selected different
satellites, as [previously documented](M3_LOCAL_EOM.md). For these
matched lines the maximum absolute deviations are

| External control | IP / Eh | EA / Eh |
|---|---:|---:|
| Canonical RI | 7.52e-5 | 7.78e-5 |
| Direct tight DLPNO | 4.60e-3 | unavailable |
| Zero PNO threshold | 1.79e-4 | 8.68e-5 (bt) |

The new contractions reproduce the previous differences without using
the joint EOM implementation. Agreement with the independent internal
Hamiltonian does not establish which external approximations generate
those differences.

### NH₂ and hydrated radicals

The [numerical archive](../benchmarks/data/local_ueom_ri.json) uses
NH₂ and chains with one and two added waters. Def2-SVP orbitals,
def2-SVP-RI fitting, conventional UHF and one frozen core per N or
O are common to all runs. The IP pair cutoff is 0.01 times the
particle threshold. Across 24 spin, sector, geometry and threshold
combinations, the largest absolute right or left action difference
from the joint spin implementation was 8.78e-13. Independently applying
that operator to both roots in every calculation gave a maximum
projected residual of 2.44e-9 Eh. Its full residual norms agree with
the streaming calculation to 9.49e-15 Eh.

The table gives alpha calculations at \(10^{-4}\). `Payload` counts
arrays of the retained action. Peak includes RI setup and one right
and left application after releasing construction intermediates.
The joint comparison projects the ordinary PySCF/Electrolites spin
actions. It shares one precomputed operator between spin channels.
Memory uses `tracemalloc` and excludes the previously built ground
reference, space, disk-backed data and native workspaces invisible
to Python. Times are medians per right or left action over three
paired repeats, with tracing disabled. They do not measure total
time to solution.

| Waters | Sector | Retained / spin | Payload MiB | Peak local / joint MiB | Local / joint ms |
|---:|---|---:|---:|---:|---:|
| 0 | IP | 76 / 358 | 0.07 | 1.88 / 4.25 | 0.16 / 3.06 |
| 0 | EA | 628 / 1843 | 1.19 | 3.12 / 4.25 | 1.30 / 122.60 |
| 1 | IP | 228 / 3256 | 0.41 | 15.41 / 28.57 | 0.40 / 11.61 |
| 1 | EA | 1333 / 16036 | 5.62 | 20.95 / 53.96 | 5.64 / 384.67 |
| 2 | IP | 384 / 11430 | 0.97 | 60.70 / 148.63 | 0.34 / 43.05 |
| 2 | EA | 2038 / 55575 | 14.09 | 73.46 / 273.60 | 9.76 / 811.03 |

At \(10^{-6}\) on the largest chain, alpha IP retained 1022
coordinates and EA 12889. The corresponding stored actions
occupied 3.78 and 89.44 MiB. At full rank on isolated NH₂ the
shared alpha EA ladder reduced stored arrays from 3.66 to 1.64
MiB. Memory benefits depend on rank. The complete local assembly
can exceed the joint peak for small systems. Full checks regenerate
host intermediates after release. The timing archive records that
additional peak separately as `check_peak`. Setup and check timings
include allocation tracing overhead.

### Residual-driven refinement

The loose spaces above are stress tests for truncation. For
NH₂·H₂O, start from \(10^{-4}\), add up to two IP or four EA
directions per step and require both full residuals below 0.02 Eh.
Match the two roots against three complete-sector roots and verify
the final and complete vectors with the independent joint operator.
Each individual assignment passed, with minimum endpoint score
0.99988. Energy errors here compare with complete-sector EOM at
fixed T, without a claim about basis or CCSD model error.

| Sector | Spin | Dimension sequence | Complete | Initial max error / Eh | Final max error / Eh |
|---|---|---:|---:|---:|---:|
| IP | alpha | 228 → 396 → 564 → 732 | 3256 | 1.85e-2 | 7.68e-5 |
| IP | beta | 209 → 363 → 517 | 2954 | 9.75e-3 | 1.45e-4 |
| EA | alpha | 1333 → 2461 → 3941 → 5773 | 16036 | 7.22e-3 | 4.27e-5 |
| EA | beta | 1326 → 2484 → 4010 → 5904 | 17082 | 1.53e-2 | 1.34e-4 |

A small projected residual alone says little about missing particle
directions. The full residual is a diagnostic for this non-Hermitian
problem, with no general variational error bound.
