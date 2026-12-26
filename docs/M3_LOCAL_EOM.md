# Local IP and EA EOM-CCSD

[local_eom](../electrolites/local_eom.py) solves restricted IP and EA.
[local_ueom](../electrolites/local_ueom.py) solves alpha or beta IP from
UCCSD, including the open-shell ROHF and QRO DLPNO references. Both
modules solve a projected non-Hermitian eigenproblem, can enlarge its
domains, and return paired left and right vectors. Energies are
\(E(N\pm1)-E(N)\) in hartree. Negate EA-sector energies to report
electron affinities. Positive attachment energies in a finite basis
give no evidence of a bound anion.

**Scope.** The local excitation spaces reduce the size of the eigenproblem.
The implementation uses canonical intermediates and applies the full
connected EOM action inside each projection. It still needs dense ground
amplitudes, full-space work vectors, and the underlying EOM integral
storage. There is no linear-scaling claim or ORCA preset equivalence.
The [neutral extensions](M3_LOCAL_STEOM.md) use these spaces in
STEOM and IH-FSMR and support full EE on reconstructed PNO amplitudes.

## Use

```python
from pyscf import cc, gto, scf
from electrolites import local_eom as le

mol = gto.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .757 .587', basis='def2-svp')
mf = scf.RHF(mol).run(conv_tol=1e-12)
c = cc.CCSD(mf, frozen=1).run(conv_tol=1e-12, conv_tol_normt=1e-10)
ip = le.Problem(c, 'IP')
s = le.pno_space(c, 'IP', cutoff=1e-5)
r = ip.solve(s, nroots=2, dyson=True)
print(s.size, s.full_size, r.energies, r.dyson.residue)
print(r.projected_residual, r.full_residual)
path = ip.refine(s, nroots=2, add=2, target=.02, max_steps=12)
print(path.converged, [m.accepted for m in path.matches])
ea = le.kernel(c, le.pno_space(c, 'EA', cutoff=1e-8), nroots=2)
```

The same API accepts a PySCF DF-CCSD, GPU4PySCF conventional CCSD or
Electrolites DFCCSD. Use `electrolites.patch('fastccsd')` before a
frozen-core conventional GPU ground-state calculation. EOM contractions
and the GPU Lambda solver run on device. The local frames, projections,
eigensolver and final property contractions run on the host.

To reuse converged Electrolites DLPNO-CCSD domains and amplitudes,
supply the driver or its solver. The following example continues from
the same `mf`. A GPU DLPNO driver can also be used.

```python
from electrolites.dlpno.reference_cpu import CPUDLPNO

d = CPUDLPNO(mf, triples=None, auxbasis='def2-svp-ri',
             ORCA_COMPAT=True, T_CUT_PNO=1e-5)
d.kernel()
ref = le.back_transform(d, missing='mp2', backend='cpu')
p = le.Problem(ref, 'IP')
local = p.solve(ref.local_space('IP'), 2, dyson='fixed_t')
bt = p.solve(ref.full_space('IP'), 2)
print(ref.e_reference, ref.e_corrected, local.total_energies)
print(le.track(local, bt))
```

For unrestricted IP, select the removal spin separately. A single
`Problem` reuses the intermediates for both spins. Given a converged
PySCF UCCSD or Electrolites DFUCCSD `uc`, use
`ue.kernel(uc, ue.pno_space(uc, 'alpha'), 2, dyson=True)`. A QRO
calculation uses the original open-shell DLPNO determinant.

```python
from electrolites import local_ueom as ue
from electrolites.dlpno.reference_cpu import CPUUDLPNO

rad = gto.M(atom='N 0 0 0; H .03 .8 .62; H 0 -.82 .59', basis='def2-svp', spin=1)
umf = scf.UHF(rad).run(conv_tol=1e-13)
ud = CPUUDLPNO(umf, reference='qro', triples=None, auxbasis='def2-svp-ri')
ud.kernel()
uref = ue.back_transform(ud)
up = ue.Problem(uref)
for spin in ('alpha', 'beta'):
    space = uref.local_space(spin)
    result = up.solve(space, 2, dyson='fixed_t')
    print(spin, space.size, space.sector_size, result.dyson.spin_residue)
```

Both `back_transform` functions use host reconstruction and accept
`backend='gpu'` for subsequent fitted EOM contractions. Keep the original
reference, orbitals and amplitudes fixed for the lifetime of a `Problem`.
Only real orbitals are supported. Open-shell IP requires active occupied
and virtual MOs of both spins. The bridges require unfragmented
calculations, including every diagonal pair in the strong list.

## Scientific definition

The design follows the pair spaces of
[restricted IP](https://doi.org/10.1063/1.5029470),
[restricted EA](https://doi.org/10.1063/1.5089637) and
[open-shell IP](https://doi.org/10.1021/acs.jctc.6c01848). The alternative
[back-transformed PNO approach](https://doi.org/10.1063/1.4958734)
uses the full excitation space. See also the ORCA 7.0 manual, sections
5.5.8, 5.10.4–5.10.5, 5.13 and the MDCI release notes.

For an isometry \(P\) from the retained coordinates to the full active
MO basis, each application is \(P^T J P\) or \(P^T J^T P\). \(J\)
acts through the connected commutator \([\bar H,R]\). Both dense
diagonalization and matrix-free Davidson use this restriction throughout.
A diagonal resolvent is applied in the original coordinates and then
projected back. The projected iteration starts from linearly independent
projections of low diagonal guesses.

1. **Restricted IP.** Keep all 1h amplitudes. Given occupied rotation
   \(U_{iI}\) and a pair virtual frame \(Q_{aA}^{IJ}\), embed the 2h1p
   coefficients as
   \(r_{ij}^a=\sum_{IJA}U_{iI}U_{jJ}Q_{aA}^{IJ}x_{IJ}^A\).
   The two orders of a pair need the same virtual span.
2. **Restricted EA.** Keep all 1p amplitudes. Both particles in
   \(r_i^{ab}\) use the diagonal-pair frame \(Q^{II}\), giving
   \(\sum_I U_{iI}(Q^{II}x_I Q^{II,T})_{ab}\).
3. **Unrestricted IP.** Keep the complete 1h space of the requested
   spin. A same-spin pair uses one antisymmetric occupied coordinate
   \(I>J\). An unlike-spin pair is ordered by primary hole, then
   spectator. Its particle has the spectator spin. `sector_size` counts
   the complete chosen spin sector. `full_size` includes both spins for
   PySCF vector compatibility. The unused spin-removal sector is zero.

### Sources of the domains

* `pno_space` starts with a converged canonical CCSD reference. The
  default occupied rotation maximizes the Boys centroid objective.
  Supply `rotation` to use another orthogonal frame. With \(T=T_{IJ}\)
  in the localized occupied frame and \(B=2T-T^T\), the restricted
  density is \((BT^T+B^TT)/(1+\delta_{IJ})\). The unrestricted
  spectator density is \(T^TT\) for the ordered spin block. These
  densities use **CCSD** doubles. `cutoff` is an absolute occupation
  threshold with a `min_rank` floor and protection against splitting
  tied occupations. `pair_cutoff` screens IP pairs by density trace
  (off-diagonal only for RHF). Zero cutoffs include null directions.
  These parameters do not map numerically to ORCA input thresholds.
* `ref.local_space` reuses actual strong-pair PNOs from the DLPNO
  ground state. Its threshold controls are those of the ground solver.
  The bridge forms \(Q=C_v^T S C_{\rm PAO,domain}X_{\rm PNO}\) and
  \(U=C_o^T S C_{\rm LMO}\) in active MOs. It uses the original frames
  in \(QT_{IJ}Q^T\) and \(Q^{II}T_I\), followed by the occupied
  back-rotation. For QRO/ROHF it semicanonicalizes occupied and virtual
  blocks separately in each spin Fock matrix. The beta virtual domain
  includes the appropriate SOMOs. This preserves the original determinant.
  Weak and omitted doubles use full fitted MP2 transformed to the LMO
  basis, or zero for `missing='zero'`. This fill affects the reference.
  The initial local IP excitation space still excludes those pairs.
* `ref.full_space` uses exactly the same reconstructed T with every
  excitation coordinate retained, a bt-PNO calculation. `e_reference`
  is the determinant energy plus the fitted CC energy of those amplitudes.
  Total charged-state energies use this value. `e_corrected` records the
  solver's corrected CCSD reference including local truncation corrections.
  Neither value includes triples. The bridge leaves `ref.cc.converged`
  false to distinguish frozen amplitudes from canonical CCSD solutions.

### Convergence and properties

The reported left and right rows are expanded in the active MO basis
and obey \(L R^T=I\). For each side, the solver checks the norm of the
projected residual divided by the vector norm. `full_residual` instead
includes the discarded components. Both diagnostics report the larger
of the two sides per root. `refine` adds up to `add` leading singular
directions to each incomplete block from these residuals, combining both
sides and all requested roots. IP combines reversed restricted pairs.
EA includes both particle legs. Even an empty block can re-enter. The
full residual is a diagnostic of the excitation truncation at fixed T.
There is no variational bound on energy errors or guarantee of monotonic
energy changes.

Dense solves reject requested complex eigenpairs. Davidson seeks low real
states and can miss weak roots or change state at a crossing. Solve extra
roots when needed. For fixed active MOs, `track` assigns candidate roots
by maximizing the geometric mean of absolute left and right cosines in
the full coordinates. Check `accepted` for low scores, nonunique matches
or unresolved energies. `Refinement.converged` only tests the full
residual target. Inspect `matches` before using differences by root
number. The tracker does not align different geometries.

The [Dyson equations](M3_UEOM_DYSON.md) give distinct charged-bra and
ground-bra amplitudes. Restricted results give the alpha member of the
doublet. The spin-adapted doubles metric is \(2I-X\), where \(X\)
exchanges the two holes or particles. Apply its inverse \((2I+X)/3\)
to the restricted left doubles before spin expansion. The signed residue
is the scalar product in the orthonormal MO basis. The pole strength is
the product of the two norms. Frozen positions are zero.

`dyson=True` uses the converged CCSD ground state and Lambda. For a
reconstructed reference, only the explicit `dyson='fixed_t'` approximation
is available. Hold the reconstructed T fixed and solve the full-space
Lambda bra equations
\(\langle0|(1+\Lambda)(\bar H-E)|\mu\rangle=0\) on singles and doubles.
This choice omits any response of the local spaces, screening and MP2
fill. The right ground-state residual may be nonzero. The connected EOM
action subtracts \(R\bar H|0\rangle\), including its contribution from the
ground-state singles residual. A converged projected EOM solve alone
cannot justify treating the reconstructed reference as stationary.

## Validation

The CPU [restricted](../tests/test_local_eom.py) and
[open-shell](../tests/test_local_ueom.py) tests build independent H₄
and H₅ determinant Hamiltonians. Explicit fermion operators and finite
exponentials check the projected commutator, its transpose, the Lambda
bra and both Dyson directions, including deliberately nonstationary T.
Other checks cover internal rotations, empty blocks, omitted-pair fill,
the joint spin decomposition, full-space recovery and failure reporting.

The [A100 checks](../tests/test_local_eom_gpu.py) exercised conventional
and fitted ground states and actual GPU DLPNO solvers. On water/def2-SVP
and NH₂/6-31G, the largest CPU/device discrepancies were below
2.6e−11 for random Jacobian actions, 5.4e−13 Eh for energies and
4.4e−13 for Dyson residues. These are numerical checks on small cases.

### H₂O/def2-SVP

The [water archive](../benchmarks/data/local_eom_orca7.json) compares
the first two roots against dense DF-CCSD EOM with one frozen orbital.
Holding the canonical T fixed, the largest absolute errors are in Eh.

| Occupation cutoff | IP dimension | IP error | EA dimension | EA error |
|---|---:|---:|---:|---:|
| 1e−4 | 98 | 7.38e−3 | 83 | 2.18e−2 |
| 1e−5 | 164 | 3.17e−3 | 343 | 9.36e−3 |
| 1e−6 | 250 | 7.02e−4 | 807 | 2.88e−3 |
| 1e−7 | 282 | 1.76e−5 | 923 | 2.27e−3 |
| 0 | 308 | <1e−9 | 1463 | <1e−9 |

Starting from 1e−4 and adding two directions per step, the 0.02 Eh
full-residual target was reached at dimensions 194 and 1315. The
respective energy errors were 4.71e−5 and 2.80e−5 Eh. Both energy
branches were matched by overlap. For EA this example demonstrates
the risk of using ground-pair occupations alone.

With the DLPNO solver's screening and PNO cutoffs removed, the
reconstructed reference differs from independently converged DF-CCSD
by 5.2e−11 Eh. At `T_CUT_PNO=1e-5`, the reconstructed reference is
−76.170294665 Eh and the corrected value is −76.171407826 Eh.

ORCA 7.0.0 direct local IP and EA with six 1e−12 thresholds give the
first two roots within 1.2e−6 Eh of the full DF-CCSD results. For bt-PNO
the corresponding difference reaches 3.0e−5 Eh. The output reports
`K(R) Formation` as `MO` for direct DLPNO and `COSX` for bt-PNO. Adding
`DoCOSXEOM false`, `DoAOX3e false` and `TrafoType trafo_ri` to the
bt-PNO inputs left that line and the printed energies unchanged. This
control does not isolate the source of the small difference.

**EA root order.** With three requested roots, ORCA RI-EOM reports
0.653659 Eh as its third root. This matches the sixth dense root
(0.653660516 Eh). The third and fourth dense roots at 0.508603370 and
0.560092023 Eh have residues of only 1.11e−4 and 5.64e−6. With eight
requested roots ORCA reports 0.594844 Eh in third position, matching
the fifth dense root. Switching `RootHoming` on or off left each of
these lists unchanged. This is evidence of different selection among
weak states. Comparing the third entries directly would misstate the
energy error.

### NH₂/def2-SVP and ORCA 7.0.0

The [NH₂ archive](../benchmarks/data/local_ueom_orca7.json) includes
both spin channels, amplitude counts, QRO overlaps, localized Dyson
coefficients, overlaps and energy-based assignments. In the untruncated
Electrolites limit, the alpha and beta dimensions are 358 and 291.
For six roots per spin the reconstructed calculation and a separately
converged DF-UCCSD on the same QRO determinant agree within 6.1e−12 Eh
and 1.2e−11 in residue. The third ORCA beta line near 0.956 Eh matches
the fourth full-space root. The intervening root at 0.778522 Eh has
residue 2.71e−5.

**Truncation control.** The smallest singular value of the occupied
QRO overlap with ORCA exceeds 0.999999999. With `TCutPNO`, `TCutPairs`,
`TCutMKN`, `TCutDO`, `TCutCMO` and `TCutCPAO` all set to 1e−12,
ORCA still optimizes 6597 of 8062 canonical amplitudes and reports an
UMP2 truncation term of 0.0015498501 Eh. The second alpha IP differs
by 0.004596 Eh. Setting only `TCutPNO` to zero increases the count
to 8061 and removes the printed truncation term. The largest difference
for the six matched energies drops below 1.8e−4 Eh. An independent
ORCA RI-IP-EOM-CCSD control with `UseQROs true` differs by at most
7.6e−5 Eh. The positive threshold case retains substantial truncation
even with a very small numeric cutoff.

**Evidence for a frozen-core Dyson export offset.** ORCA labels these
Dyson orbitals as second order. The following comparison is internal
to ORCA. Using `orca_2mkl`, project the exported Dyson columns onto
the localized MOs from `test.loc` using the AO overlap. For the first
alpha root the coefficients in localized order are

| Calculation | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Frozen nitrogen 1s | 0.835368 | 0.257349 | −0.256354 | 0.000118 | 0 |
| All electrons | 0.000695 | 0.836070 | 0.257369 | −0.256373 | 0.000115 |

For the six alpha and beta lines, the absolute normalized AO overlaps
between the frozen and all-electron exports range from 0.000425 to
0.670962. Interpreting the frozen rows as active coefficients and
reinserting a zero at the 1s position raises every overlap above
0.9999968. The adjusted directions also overlap both Electrolites
Dyson directions by at least 0.99827. This suggests a one-position
offset in the ORCA 7.0.0 DLPNO frozen-core export, consistent with the
[conventional control](M3_UEOM_DYSON.md). The diagnostic is confined to
the benchmark. Original coefficients and overlaps are retained. It
does not establish equivalence of the two Dyson approximations or
explain energy differences.

### Reproduction

Run from the checkout with it on `PYTHONPATH`. GPU checks require a CUDA
worker. The optional ORCA controls need a configured ORCA 7 installation
and a writable scratch directory. Each invocation creates a fresh
subdirectory. Omit `--orca` for the independent host calculations alone.

```sh
python -m pytest -q tests/test_local_eom.py tests/test_local_ueom.py tests/test_ueom_dyson.py
python -m pytest -sq tests/test_local_eom_gpu.py
python benchmarks/local_eom.py --orca "$ORCA_PATH/orca" --scratch "$TMPDIR" --out "$TMPDIR/rhf.json"
python benchmarks/local_ueom.py --orca "$ORCA_PATH/orca" --scratch "$TMPDIR" --out "$TMPDIR/uhf.json"
```
