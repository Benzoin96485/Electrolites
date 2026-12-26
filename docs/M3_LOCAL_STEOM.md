# Local STEOM and back-transformed PNO excitation energies

[local_steom](../electrolites/local_steom.py) solves the two charged
problems of [STEOM and IH-FSMR](M3_STEOM.md) in separate
[local excitation spaces](M3_LOCAL_EOM.md). The alternative `bt=True`
uses all charged configurations with the same back-transformed DLPNO
amplitudes. [bt_eom](../electrolites/bt_eom.py) solves the full EE problem
at those amplitudes. Both modules support real closed-shell RHF references
and singlet and triplet excitations.

For a DLPNO reference, [pair STEOM and IH-FSMR](M3_LOCAL_STEOM_PAIR.md)
provide the same fixed-amplitude projection with compressed IP/EA
operators, matrix-free neutral actions and streamed singlet densities.
[Pair EE-EOM-CCSD](M3_LOCAL_EE_PAIR.md) applies the connected EE
Jacobian and its transpose directly to singlet and triplet pair
domains, including full residual checks and adaptive enlargement.

In the expanded implementation below, the reduced Krylov vectors and
eigensystem in local STEOM can be much smaller. The sigma kernels still
act in the full space, using dense ground-state amplitudes, canonical
intermediates and full-size work vectors. The second transformation uses
all singles and forms a matrix with \((ov)^2\) elements. The EE and
charged calculations in bt mode retain the canonical cost of every
iteration. None of these paths gives the sparse scaling of a direct
DLPNO implementation.

## Examples

```python
from pyscf import gto, scf
from pyscf.cc.dfccsd import DFCCSD
from electrolites import local_eom as le, local_steom as local, bt_eom
from electrolites.dlpno.reference_cpu import CPUDLPNO

mol = gto.M(atom='O 0 0 0; H .015 -.757 .587; H 0 .757 .587',
            basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-13)
c = DFCCSD(mf, frozen=1)
c.with_df.auxbasis = 'def2-svp-ri'
c.run(conv_tol=1e-12, conv_tol_normt=1e-10)
opt = dict(average='both', othresh=.005, vthresh=.005)
m = local.prepare(c, 4, cutoff=1e-5, target=.005, add=3, **opt)
for history in (m.ip, m.ea):
    for step in history.steps:
        print(step.size, step.full_size, step.full_residual, step.subspace_overlap)
s = m.solve(4)
print(s.energies, s.active_character, m.properties(s).oscillator)
print(m.solve(4, triplet=True).energies)
print(m.solve(4, method='ih-fsmr').energies)

d = CPUDLPNO(mf, triples=None, auxbasis='def2-svp-ri',
             ORCA_COMPAT=True, T_CUT_PNO=1e-5)
d.kernel()
reference = le.back_transform(d, missing='mp2')
for bt in (False, True):
    m = local.prepare(reference, 4, bt=bt, **opt)
    print(m.total_energies(m.solve(4)))
ee = bt_eom.kernel(reference, 4, properties='fixed_t')
print(ee.energies, ee.absorption.f, ee.absorption.singles_residual)
print(bt_eom.kernel(reference, 4, triplet=True).energies)
```

Use `backend='gpu'` in `le.back_transform` for GPU contractions.
Orbital projection, the iterative eigensolver, and the EE transition
contractions use the host. The STEOM singles build and its dressed
moments use the reference backend. Energies are in hartree. The
reference used for total energies is the energy of the T amplitudes
entering the calculation, excluding additive local-correlation or
triples corrections. Do not add these energies to a corrected DLPNO
total by default.

## Local second transformation

For each sector \(s\), let \(P_s\) embed its local doubles and complete
one-body space into the active canonical coordinates. Solve

\[
P_s^T J_s(T)P_s x_k=\omega_k x_k,\qquad r_k=P_s x_k.
\]

For converged CCSD use localized T2 density domains with the requested
cutoff. For a reconstructed reference use its strong-pair PNOs for IP
and diagonal-pair PNOs for EA. Supply `spaces=(ip, ea)` to change either
domain independently. Full-rank rotations leave the result invariant.
For CVS the IP domain must preserve the selected core projector. The
default rotation with `core` is the identity. Core selection also
restricts the active holes and the final neutral problem as in the
canonical solver.

The trial guesses are active hole and particle orbitals. A block
Davidson follows the Ritz vectors with largest overlap with each active
span. It uses the full diagonal resolvent compressed into the reduced
space. A small dense solve is available through `charged_solver='dense'`.
With a fixed dense space one can choose an alternative set of poles
by zero-based energy index, for example `charged_indices={'EA': [0,1,9,13]}`.
This choice is specific to a given space. It cannot be combined with
adaptive rank changes. Near-degenerate, complex or ill-conditioned
solutions require care. The code rejects selected complex dense roots,
large projected residuals and singular active overlaps. No state label
is guaranteed to persist across a crossing.

Every followed root must converge in the projected equations, including
ones later excluded by the singles test. For adaptive refinement,
`target` bounds \(\|J_s r_k-\omega_k r_k\|_2\) for all followed
normalized right vectors in the full or CVS space. A failed target
raises an exception. Enlarge each pair block by the leading missing
virtual directions of the residuals, using both particle legs in EA.
The recorded singular values of the active overlap and the principal
cosines between successive lifted spans help detect a change of roots.
This is a charged residual criterion. It gives no variational bound on
the neutral spectrum or on errors due to T.

The lifted \(r_1,r_2\) enter the same intermediate normalization and
normal-ordered exponential as canonical STEOM. The default
`min_singles=.8` and `exclusion='project'` remove a rejected direction
from the active span. With `exclusion='omit'` all roots enter the inverse
of the active overlap, then only retained amplitudes enter S. The
distinction matters even for a discarded pole. Use `simple_strengths`
for the normalized-singles estimate. `densities` and `properties` for
STEOM singlets use the same approximate ground left vector and optional
left doubles as the [canonical method](M3_STEOM.md).

## Neutral EE and the left action at fixed T

For single and double excitation operators \(R\), the right Jacobian
acts as \([\bar H,R]|\Phi\rangle\) projected on singles and doubles,
with \(\bar H=e^{-T}He^T\). The triplet problem uses only physical
antisymmetric particle-pair coordinates. The diagonal of its mixed-spin
antisymmetric block is dropped during diagonalization and restored as
zero for PySCF interoperability.

A reconstructed T generally has nonzero CC singles residual
\(Z_i^a=\langle\Phi_i^a|\bar H|\Phi\rangle\).
Replacing the commutator by \((\bar H-E)R\) would add a disconnected
doubles term \(R_i^a Z_j^b+R_j^b Z_i^a\). The conventional ground
Lambda iteration uses that stationarity assumption. To recover the
adjoint of the implemented right EE Jacobian, subtract from its linear
singles action

\[
  \Delta_i^a=\sum_{jb}(2L_{ij}^{ab}-L_{ij}^{ba}) Z_j^b .
\]

The metric for two singlet vectors \(L,R\) is
\(2L_1\cdot R_1 + L_2\cdot(2R_2-R_2^{a\leftrightarrow b})\).
For `properties='fixed_t'` the code pairs left and right roots in this
metric and solves \(J^\dagger\Lambda=-\eta\), where \(\eta\) is the
CC energy derivative in Lambda coordinates. Both linear solves use
the corrected operator. This is a fixed-T approximation and omits
response of the local domains and all additive corrections.
The charged [Dyson calculations](M3_LOCAL_EOM.md) instead use the
projected ground bra of \(\bar H-E\). These two conventions coincide
when the ground singles residual vanishes.

The spin-summed ordered transition densities in active MOs are
\(\langle\Phi|(1+\Lambda)\bar E_{qp}(r_0+R)|\Phi\rangle\) and
\(\langle\Phi|L\bar E_{qp}|\Phi\rangle\), with
\(r_0=-\langle\Lambda,R\rangle\). Polarization of the CCSD one-body
density at \(T\pm R\) gives its exact directional derivative. The
remaining terms account for the opposite ordering and for \(r_0\).
Length strengths use the signed left-right product. This calculation
is available for singlets only.

## Numerical checks

[The archive](../benchmarks/data/local_steom_orca7.json) uses distorted
water in def2-SVP with exact RHF and def2-SVP/C correlation fitting.
O 1s is frozen except in the all-electron controls. The default example
uses four singlets and four triplets for the averaged CIS space with
both occupation thresholds at 0.005. It selects three IP and two EA roots.

For these states the first four singlet deviations from full DF-CCSD
STEOM, and the first four EE singlet deviations from full DF-CCSD EE,
are shown as maxima in µEh. Here all other ground-state cutoffs are
zero. BT uses complete charged domains.

| Ground PNO cutoff | IP dimension | EA dimension | Local STEOM | BT STEOM | BT EE |
|---:|---:|---:|---:|---:|---:|
| 1e-5 | 188 | 981 | 1671.9 | 1092.7 | 1127.5 |
| 1e-6 | 266 | 1389 | 1690.1 | 140.7 | 162.6 |
| 1e-7 | 296 | 1463 | 158.4 | 13.8 | 16.6 |
| 0 | 308 | 1463 | <0.1 | <0.1 | <0.1 |

Local errors can increase between two cutoffs. Holding a converged
DF-CCSD T fixed and starting at a T2 density cutoff of 1e-5 gives
a separate test of the charged-space error. With `add=3` and
`target=.005` the IP dimension grows 164 → 212 → 260 → 304 and the
EA dimension grows 343 → 595 → 919 → 1315 → 1463. The largest full IP
residual falls from 0.0655 to 0.000746 Eh. The EA residual falls from
0.1103 to below 1e-9 Eh. The maximum singlet and triplet energy errors
are 2.10 and 2.35 µEh respectively.

Independent tests build all 256 spin-orbital Fock states of a distorted
H4 molecule. They evaluate the projected charged commutators, the
normal-ordered exponential, both neutral Hamiltonians, the EE
commutator, its left eigenvectors, the Lambda equation, and both ordered
transition densities element by element. Repeating with \(0.8T\) checks
a deliberately nonstationary reference. In a separate H2O/STO-3G test
at \(0.8T\), the largest absolute mismatch in the dense singlet adjoint
identity was \(1.95\times10^{-4}\) before the residual correction and
\(2.85\times10^{-14}\) after it.

The A100 tests use a real truncated GPU DLPNO calculation followed by
the CPU and GPU reconstructions. For three roots each, STEOM and
IH-FSMR excitation energies agree within 4.4e-13 Eh for both spins
and both charged-space choices. The largest EE energy difference is
1.85e-11 Eh and the largest EE strength difference is 9e-12.

## ORCA 7.0.0 checks and discrepancies

The archive has 48 original input variants. The benchmark regenerates
each input and requires the observed completion or failure mode when
reading prior runs. `DL` denotes STEOM-DLPNO-CCSD, `BT` denotes
bt-PNO-STEOM-CCSD, and `EE` denotes bt-PNO-EOM-CCSD. Unless varied,
the local inputs have seven PNO and domain thresholds of 1e-12,
`DLPNOLINEAR true` and `NEWDOMAINS true`. The direct charged calculation
reports MO exchange. The bt cases report COSX. These are different
integral and orbital protocols.

* With four roots and 0.005 occupation thresholds, the largest singlet
  and triplet deviations are respectively 40.3 and 28.8 µEh for DL,
  22.3 and 20.8 µEh for BT. The corresponding maximum differences in
  simple length strengths are 6.0e-5 and 2.8e-5. Explicit BT frontier
  counts (3,2) give energy differences below 20.4 µEh.
* With only two roots in the CIS average, our occupied density selects
  one hole. Both ORCA runs print three IP roots. The second triplet
  differs by 439 and 414 µEh for DL and BT. This comparison has different
  model spaces. The three-root and four-root comparisons agree within
  41 µEh for every singlet and triplet at these thresholds.
* Full-space BT EE singlets differ from ORCA BT by at most 74.6 µEh
  with frozen core and 75.2 µEh with all electrons. Turning off
  `DoCOSXEOM` and `DoAOX3e` and setting `TrafoType trafo_ri` still
  prints COSX and leaves all four printed energies unchanged. ORCA
  canonical RI gives agreement within 5.9 µEh. Conventional exact
  integral controls agree within 0.52 µEh. There is no basis here
  for assigning all remaining error to a single contraction.
* In EE, the default ORCA linearized ground left vector and approximate
  excited left vectors are different from the explicit fixed-T solve.
  With frozen core the strength of the fourth state is 0.077843952
  (ORCA BT) versus 0.08062766. On conventional canonical amplitudes
  the maximum strength difference from ORCA with `DoLeft true` and
  `DoTDM true` drops to 3.62e-5, and to 2.82e-5 for all electrons.
  Both matching BT inputs end normally without a length spectrum.
  Both canonical RI inputs with those flags abort because ORCA reports
  that RI and AO-basis K(C) cannot be combined. These four inputs do
  not supply exact fitted transition moments.

### A fourth EA root reported as excluded

With `OThresh=VThresh=0.001` four EA directions enter the model.
Full diagonalization of the 1463-dimensional DF-CCSD EA matrix locates
two nearby candidates carrying the fourth canonical virtual orbital.
The table uses **one-based** pole numbers. The neutral comparison changes
only the choice and exclusion of the fourth EA pole. The first three
are poles 1, 2 and 10.

| Pole | EA (Eh) | Singles weight | Absolute fourth 1p coefficient | S1 with pole (Eh) | S1 under `omit` (Eh) |
|---:|---:|---:|---:|---:|---:|
| 12 | 0.782669403 | 49.51% | 0.8268 | 0.302353 | 0.300290 |
| 14 | 0.815963718 | 53.30% | 0.8007 | 0.297189 | 0.300382 |

ORCA direct local results with the same four active particle directions
show a dependence on the charged solve even though the output states
that the high-doubles root is excluded.

| Input | EA4 (Eh) | S1 (Eh) | T1 (Eh) | Printed disposition |
|---|---:|---:|---:|---|
| DL, rootwise | 0.783690 | 0.303050 | 0.283164 | early stop, excluded |
| DL, block | 0.801081 | 0.305278 | 0.277536 | early stop, excluded |
| DL, `EASThrs 0` rootwise | 0.815964 | 0.297208 | 0.269766 | converged, retained |
| DL, `EASThrs 0` block | 0.815964 | 0.297208 | 0.269766 | converged, retained |
| BT, rootwise | 0.782129 | 0.300286 | 0.278089 | early stop, excluded |
| BT, block | 0.815532 | 0.300375 | 0.278201 | converged, excluded |

The two default direct DL runs print `Faking convergence` for EA4,
then a warning about exclusion. The first three IP and EA energies
move by at most 1 µEh between these runs. S1 changes by 2228 µEh.
Reducing the block Davidson threshold from 1e-8 to 1e-10 has no effect
at the printed S1 precision. Setting both `TCutPNO` and
`TCutPNOSingles` to zero leaves the rootwise discrepancy. With only
`VThresh` raised to 0.005, both approaches have two active EA roots
and identical printed S1 (0.300192 Eh). With `EASThrs 0`, both reach
pole 14. Explicitly retaining that pole reproduces all eight DL singlet
and triplet energies within 45.4 µEh. For BT, omitting poles 12 and 14
respectively reproduces both sets within 47.7 µEh.

These controls implicate the handling of the low-singles charged mode
in the direct path. They do not establish how ORCA normalizes an
unconverged vector internally. In particular, neither converged
`omit` control explains the direct default numbers. We require a
converged projected root before constructing S and report the charged
residuals and rejection mask.

## Reproduction and sources

```bash
python -m pytest -q tests/test_local_steom.py tests/test_bt_eom.py tests/test_steom.py
python -m pytest -q tests/test_local_steom_gpu.py
python -m benchmarks.local_steom
python -m benchmarks.local_steom --orca "$ORCA_PATH/orca" --scratch "$SCRATCH" --out /tmp/local-steom.json
```

The last command starts fresh jobs in a unique scratch folder. Retain
the raw logs there. The archive stores only small numeric records and
status flags. The executable comparison prints the deviation for each
control and tests the full-rank limits. Inputs with very close poles
can be sensitive to the numerical environment.

The scope follows ORCA 7 manual sections 5.10–5.14 and the published work on
[back-transformed PNO](https://doi.org/10.1063/1.4958734) and
[bt-STEOM](https://doi.org/10.1021/acs.jctc.7b00802).
The closed-shell [IP](https://doi.org/10.1063/1.5029470) and
[EA](https://doi.org/10.1063/1.5089637) papers motivate the local
spaces. The projection and residual-controlled enlargement here have
their own definitions. Direct sparse PNO dressing, open-shell STEOM,
analytic derivatives, triple excitations, and fitted reproductions
of the ORCA defaults are outside this implementation.
