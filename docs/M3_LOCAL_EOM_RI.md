# Local RI IP/EA-EOM-CCSD for restricted references

[local_eom_ri](../electrolites/local_eom_ri.py) applies the same connected
Jacobian and the same orthogonal projectors as [local_eom](M3_LOCAL_EOM.md).
The source of the Hamiltonian is a PySCF DFCCSD, an Electrolites GPU DFCCSD
or either fitted reference constructed by `local_eom.back_transform`.
Real RHF orbitals and active occupied and virtual MOs are required.
This is an Electrolites implementation of projected CCSD. The local
thresholds and working equations carry no claim of reproducing an ORCA
DLPNO implementation.

## Example

```python
from pyscf import gto, scf
from pyscf.cc.dfccsd import DFCCSD
from electrolites import local_eom as le, local_eom_ri as ri

mol = gto.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .757 .587', basis='def2-svp')
mf = scf.RHF(mol).run(conv_tol=1e-12)
c = DFCCSD(mf, frozen=1)
c.with_df.auxbasis = 'def2-svp-ri'
c.run(conv_tol=1e-12, conv_tol_normt=1e-10)

for sector in ('IP', 'EA'):
    space = le.pno_space(c, sector, cutoff=1e-4)
    p = ri.Problem(c, sector, tile=32).prepare(space)
    print(space.size, space.full_size, p.action_bytes)
    r = p.solve_local(space, 2, method='davidson', check_full=True)
    print(r.energies, r.projected_residual, r.full_residual)
    path = p.refine_local(space, 2, method='davidson', add=4, target=.02)
    print(path.converged, [x.accepted for x in path.matches])
    final = p.solve(path.steps[-1].space, 2, dyson=True)
    print(final.energies, final.dyson.residue)
```

Energies are \(E(N\pm1)-E(N)\) in hartree. A positive EA-sector result
means the finite basis puts the attached state above the neutral.

* `solve_local` returns left and right **rows in retained coordinates**.
  `check_full=True` requests the full residual norm, including omitted
  coordinates. Without it `full_residual` is `None`.
* `refine_local` always checks that norm. Both sides, both hole orders
  for IP and both particle legs for EA contribute to the same singular
  subspace update as `refine`. For `le.track` keep the active MO basis
  fixed. Independent occupied rotations and virtual frames are
  supported for both reduced results. Check both convergence and
  the overlap assignments. See the [rotation check](M3_LOCAL_UEOM_PAIR.md#tracking-across-localizations).
* `solve` and `refine` keep the full-vector API, including the two Dyson
  directions. Reconstructed T requires `dyson='fixed_t'`. For a finished
  RHF DLPNO driver `d`, use `ref = le.back_transform(d)`, then
  `ri.Problem(ref, sector)` with `ref.local_space(sector)` or
  `ref.full_space(sector)`. The latter is the bt-PNO limit at that T.
  The reconstruction needs only the Fock matrix and the fitted
  \((ia|jb)\) block to fill missing MP2 pairs and evaluate its energy.
* `prepare` caches one operator. Treat the reference and spaces as read
  only. For repeated local actions at fixed cutoff, `release_intermediates()`
  after `prepare` frees the host setup tensors. A new space or full norm
  request regenerates them. `action_bytes` counts stored numeric arrays
  for the reduced operator and its diagonal. It excludes the reference,
  input space, setup tensors and scratch.
* With `backend='gpu'`, projected contractions run on the device. The default
  follows the reference. Projection setup, full diagnostics, SVD, tracking
  and Davidson basis management are on the host. The CPU and GPU ground
  solvers retain their own integral and Lambda requirements.

## Contractions

Fix an orthogonal occupied rotation \(U\). Below all occupied labels
refer to its localized basis. IP singles are rotated on input and
returned in the original MO frame. Let \(Q_p\) span the retained
virtuals of pair \(p=(i,j)\) for IP or hole \(p=j\) for EA. The entire
single-excitation sector is kept. The right action is \(P^T J P\)
and the left action is its Euclidean transpose. The same ordered
spatial doubles convention and connected subtraction used in
[M3_LOCAL_EOM.md](M3_LOCAL_EOM.md) apply even for nonstationary T.
The iterative solver uses the exact reduced diagonal for its guesses
and preconditioner. This can change the roots found near crossings.
Use overlap tests and request extra roots where necessary.

### Density fitting and assembly

[The RI builder](../electrolites/_local_eom_ri_factors.py) starts from
the reference Fock matrix, T and orthonormalized three-index factors
\(B^P_{pq}\), where \((pq|rs)=\sum_P B^P_{pq}B^P_{rs}\).
With \(G_{klcd}=(kc|ld)\), define
\(C^P_{ac}=B^P_{ac}-\sum_k t_k^a B^P_{kc}\) and
\(Z^P_{ki}=B^P_{ki}+\sum_c B^P_{kc} t_i^c\). The identities

\[
 W_{abcd}=\sum_P C^P_{ac} C^P_{bd}+\sum_{kl} t_{kl}^{ab}G_{klcd},
 \qquad
 W_{klij}=\sum_P Z^P_{ki} Z^P_{lj}+\sum_{cd}G_{klcd} t_{ij}^{cd}
\]

follow by distributing the products and collecting the \(t_1t_1\)
terms. The first is applied in local frames. The second is evaluated
one occupied slab at a time. The three-virtual couplings are contracted
directly with the requested virtual frames or a batch of singles vectors.
For example the EA singles-from-doubles block for hole \(j\) is
\(2D_{acd}-D_{adc}\) with
\(D_{acd}=\sum_P C^P_{ac}B^P_{jd}+\delta_{ac}F_{jd}\), where \(F\)
is the dressed occupied-virtual block. Both mixed two-virtual blocks
are generated as panels ending at one occupied label. The RI EOM
assembly never builds an unprojected four-virtual tensor.

### IP action

[The IP operator](../electrolites/_local_eom_ri_action.py) caches
projected single/double couplings and three distinct doubles pieces.

1. The virtual one-body term and all mixed terms sharing a hole form
   a sparse matrix in CSR format. Absent pairs have no rows or columns.
2. The scalar
   \(A_{ij,kl}=W_{klij}-L_{ki}\delta_{lj}-L_{lj}\delta_{ik}\)
   acts through \(A_{pq} Q_p^T Q_q x_q\). Store only the scalar
   matrix over active pairs. Multiply by virtual panels of the frames,
   grouped by rank. `tile` controls the panel width.
3. A common virtual vector
   \(z_c=\sum_{kld}(2G_{klcd}-G_{kldc})(Q_{kl}x_{kl})_d\)
   contracts with \(-t_{ij}^{cb}\). Store both factors already
   projected on the incident virtual leg.

### EA action

For target \(j\) and source \(l\), let \(S=Q_j^T Q_l\).
Write \(A=W_{lbdj}\) and \(B=W_{lbjd}\) as matrices with free
indices \(b,d\), and \([D]=Q_j^T D Q_l\). The mixed and one-body
coupling between virtual matrices is

\[
 S X_l M^T - N X_l S^T - S X_l^T [A]^T,\quad
 M=[2A-B-L_{lj}I+\delta_{lj} L_{vv}],\quad
 N=[B-\delta_{lj} L_{vv}].
\]

The transpose of the last term is \(-[A]^T Y_j^T S\).
A shared occupied vector from the spin-combined G block contracts
with T2. The remaining ladder uses the projected \(C^P\) on both
sides of \(X_j\), summed in auxiliary batches of width `tile`.
The T2 and G contribution to the ladder factors through occupied
pairs. This avoids even a per-hole four-index particle tensor.

[Projected EA cache choices](M3_LOCAL_EOM_EA_CACHE.md) describe how
large or repeated particle frames can share the same factors. The
measurements below use the original `ea_cache='local'` layout.

### Residuals and cost

[The full residual check](../electrolites/_local_eom_ri_residual.py)
restores one occupied label at a time, including omitted pairs. For IP,
both orders of each pair can be evaluated together. For EA, the check
visits one full virtual matrix per hole. Occupied orthogonality permits
accumulating squared norms locally. Tracking multiplies through
\(Q_{\rm old}^T Q_{\rm new}\) on each virtual leg. The compact
Davidson solve, checks and refinement do not require a global
excitation vector or a dense Jacobian. `method='dense'` explicitly
forms the reduced Jacobian for small validation cases.

Let \(o,v,a,k,p\) denote occupied, virtual, auxiliary, maximum local
rank and active ordered IP pair count. The IP doubles dimension is
at most \(p k\). The EA bound is \(o k^2\). The IP CSR part stores
\(O(p o k^2)\), with \(O(p^2)\) occupied scalars and \(O(pvk)\)
frame and virtual factors. Its scalar contractions cost
\(O(p^2 v)\) per vector. The EA ladder factors occupy
\(O(o(a+o^2)k^2)\) and the single/double couplings \(O(ovk^2)\).
The leading EA actions include \(O(oa k^3 + o^3k^2 + o^2k^3)\).
At full rank the single/double couplings themselves can reach
\(O(ov^3)\). See the [pair-amplitude backend](M3_LOCAL_EOM_PAIR.md)
for an alternative that streams ground-state doubles as well.
The setup here still uses globally fitted three-index
integrals, dense T2 and \(O(o^2v^2)\) blocks. Ground CCSD, RI setup
and repeated adaptive passes can dominate. There is no linear or
near-linear scaling claim.

## Validation and measurements

The [CPU checks](../tests/test_local_eom_ri.py) include random occupied
frames, unequal ranks, independently rotated reverse pairs, empty
domains and deliberate T perturbations. [H₄](../tests/test_local_eom.py)
uses exact Cholesky factors of its AO pair matrix and a separate
fermionic determinant commutator. The tests also disable the canonical
matrix, full vector conversions and CC integral transformation while
running reduced Davidson, full norm checks and refinement. The
[A100 checks](../tests/test_local_eom_ri_gpu.py) cover both host and
GPU fitted references. On H₂O/def2-SVP the maximum CPU/device
differences were under 6e−12 for actions and 2e−12 for energies
and Dyson residues.

The [chain archive](../benchmarks/data/local_eom_ri.json) uses one to
four waters in def2-SVP with def2-SVP/C fitting and one frozen 1s per
water. The monomers have small rotations and displacements to avoid
degeneracies. The [driver](../benchmarks/local_eom_ri.py) uses two CPU
threads. For the loose series the CCSD density cutoff is 1e−4 and the
IP pair trace cutoff is 1e−6. The tight series uses 1e−6 and 1e−8.

| Waters | Sector | Full size | Loose size | Tight size | Loose action ms | Tight action ms | General action ms¹ | Loose peak MB | General peak MB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | IP | 308 | 98 | 250 | 0.10 | 0.14 | 0.67 | 1.05 | 4.23 |
| 2 | IP | 2440 | 228 | 652 | 0.20 | 0.51 | 2.12 | 8.83 | 10.82 |
| 3 | IP | 8220 | 358 | 1092 | 0.28 | 0.83 | 7.68 | 34.32 | 54.13 |
| 4 | IP | 19472 | 490 | 1560 | 0.42 | 1.33 | 28.59 | 99.75 | 170.59 |
| 1 | EA | 1463 | 83 | 807 | 0.40 | 0.76 | 1.39 | 1.19 | 4.23 |
| 2 | EA | 11590 | 166 | 1614 | 1.40 | 2.80 | 12.34 | 10.13 | 45.29 |
| 3 | EA | 39045 | 249 | 2475 | 3.15 | 6.52 | 52.15 | 39.06 | 252.31 |
| 4 | EA | 92492 | 332 | 3336 | 5.67 | 11.10 | 160.48 | 105.47 | 796.94 |

¹ The general solver projects its full MO actions into the same loose
spaces. Times are medians of five warmed forward/transpose pairs divided
by two. Peaks are incremental Python/NumPy allocations measured by
`tracemalloc` during operator setup and one pair of applications,
excluding the preexisting ground calculation and space, untracked
native workspaces and later eigensolver storage. These are single-node
observations. The two-water tight IP setup used 11.29 MB, slightly
above the general setup. Repeated adaptation on the four-water EA
problem took 40.7 s including local setup. The independent full
Davidson solve took 14.4 s after its intermediates were ready.
Per-action savings alone do not establish an end-to-end speedup.

Across the 16 fixed spaces, maximum random action errors against the
independent full MO implementation were below 1.1e−12 on both sides.
Its re-evaluation of the solved projected residuals gave at most
1.74e−9 Eh. These checks do not control domain error. In particular,
the two lowest loose EA roots can err by 0.0273 Eh. Starting at that
loose cutoff, add four directions per block until the maximum full
residual falls below 0.02 Eh. All matches are accepted and the
final residual norms agree with explicit full-vector checks to
7e−15 Eh. Absolute energy errors are maxima for the first two roots
against a separate full-space solve.

| Waters | IP size | IP max error (µEh) | EA size | EA max error (µEh) |
|---:|---:|---:|---:|---:|
| 1 | 226 | 47.6 | 1463 | <0.001 |
| 2 | 996 | 12.2 | 4646 | 22.9 |
| 3 | 2086 | 18.9 | 6969 | 60.7 |
| 4 | 3562 | 23.2 | 12620 | 36.4 |

The test measures those errors directly. A non-Hermitian residual
threshold does not imply an energy bound.

## Exchange grid and RI ladder controls

The [symmetric water controls](../benchmarks/data/local_eom_cosx_orca7.json)
use the geometry and settings from the [original ORCA 7.0.0 comparison](M3_LOCAL_EOM.md).
The zero-cutoff local RI operator reproduces its independent dense
reference spectrum to the archived precision. The first three IP roots
and the first, second and **sixth** EA roots match ORCA's three-line RI
and direct tight local outputs to within 2e−6 Eh. The sixth EA root
has only 0.219% singles character in the physical spin metric. The
corresponding third printed bt-PNO line lies 0.0011685 Eh below it.
The following table compares this satellite in hartree. All successful
external cases have final residuals below 1e−8 and no early-stop
warnings. Across these cases ORCA prints 0.21–0.22% singles for the line.

| ORCA 7.0.0 setting | EOM COSX points | RI | bt-PNO | Conventional |
|---|---:|---:|---:|---:|
| MO exchange | — | 0.653659 | — | 0.653393 |
| COSX default | 712 | 0.652491 | 0.652492 | 0.652528 |
| DefGrid1 | 1652 | 0.652849 | 0.652851 | — |
| DefGrid3 | 7780 | 0.653355 | 0.653355 | 0.653392 |
| GridX 6, IntAccX 6 | 49240 | 0.653356 | 0.653357 | 0.653393 |

In RI-EA-EOM-CCSD, changing only `DoCOSXEOM` to true reproduces
the default bt-PNO result within 1e−6 Eh. Switching only `DoAOX3e`
to true leaves the MO result unchanged. Explicitly setting both false
and requesting `TrafoType trafo_ri` in bt-PNO leaves `K(R) Formation`
at COSX with 712 points. The two RI tests additionally requesting
`KCOpt KC_AOBLAS` abort with an unsupported ground-state combination
and are excluded from comparisons. See ORCA 7.0 manual sections
5.10 and 5.13 for the EOM exchange options and the bt-PNO method.

**Independent operator test.** The [diagnostic](../benchmarks/local_eom_cosx.py)
keeps the fitted T and all RI blocks fixed, replacing only the bare
external particle ladder of the small dense EA Jacobian by exact
four-centre MO integrals. The change for each hole is
\(\Delta J_{ab,cd}=(ac|bd)_{\mathrm{exact}}-(ac|bd)_{\mathrm{RI}}\).
The selected energy moves from 0.653660516 to 0.653357510 Eh.
Including the corresponding \(\Delta J\,t_j\) correction in the
doubles-from-singles block gives 0.653357696 Eh. A separate conventional
CCSD calculation with fully conventional EOM gives 0.653392622 Eh.

Within ORCA, refining the COSX grid moves the RI and conventional
satellites by 0.000865 Eh each. The remaining RI offset of about
0.000303 Eh agrees with changing the bare ladder alone. These tests
account for the difference on this example through grid sensitivity
and integral choice. They cannot distinguish the two dressing variants
at printed precision or establish the internal algorithm from output.
They give no indication of an error in the PNO back-transformation.

## Reproduction

From the checkout, set the numerical libraries to two CPU threads for
the scaling series. The default commands compare numerical records
with the archives. No timing gate is applied. The optional last
command regenerates 18 ORCA controls, including three cases from the
previous archive, in a fresh scratch directory.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pytest -q tests/test_local_eom.py tests/test_local_eom_ri.py
python -m pytest -sq tests/test_local_eom_ri_gpu.py
python -m benchmarks.local_eom_ri
python -m benchmarks.local_eom_cosx
python -m benchmarks.local_eom_cosx --orca "$ORCA_PATH/orca" --scratch "$TMPDIR" --out "$TMPDIR/cosx.json"
```

For a short CPU check, add `--nwater 1 2` to the RI benchmark. Use
`--out PATH` for a separate chain measurement or `--collect DIR [DIR ...]`
to read existing ORCA scratch directories in the COSX diagnostic.
