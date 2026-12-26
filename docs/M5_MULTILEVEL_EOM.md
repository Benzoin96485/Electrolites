# Fragment thresholds for local IP and EA

[The multilevel module](../electrolites/multilevel_eom.py) builds
[charged-state spaces](M3_LOCAL_EOM.md) from
[fragmented DLPNO-CCSD references](M2_MULTILEVEL_DLPNO.md). It supports
closed-shell RHF and spin-resolved QRO or ROHF references. The threshold
assignment reaches both the reference and the projected Jacobian.
The [RHF](M3_LOCAL_EOM_RI.md) and [unrestricted](M3_LOCAL_UEOM_RI.md)
direct RI actions support CPU and GPU. The optional constrained reference
and the domain construction run on the host.

The model is defined below. ORCA 7
[MDCI §3.12.12](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html)
motivates the layer choices. Different localizers, screening, virtual densities,
weak-pair completions and reference equations can all change the result.

## Choose a partition before running CCSD

```python
from pyscf import gto, scf
from electrolites.dlpno.reference_cpu import CPUDLPNO
from electrolites import local_eom, multilevel_eom as ml

mol = gto.M(atom="""O 0 0 0
H 0 0 .96
H .93 0 -.24
O 0 0 2.9
H .8 .4 3.3
H -.8 .4 3.3""", basis='def2-svp')
groups = [[0, 1, 2], [3, 4, 5]]
mf = scf.RHF(mol).run(conv_tol=1e-12)
for sector in ('IP', 'EA'):
    estimate = ml.koopmans(mf, sector, groups)
    print(estimate.indices[:3], estimate.energies[:3], estimate.populations[:3])

rules = {(0, 0): 'normal', (0, 1): 'loose', (1, 1): 'loose'}
d = CPUDLPNO(mf, triples=None, auxbasis='def2-svp-ri', pno='normal',
             fragments=groups, pair_levels=rules, E_CONVERGENCE=1e-10,
             R_CONVERGENCE=1e-9)
d.kernel()
model = ml.from_dlpno(d)
print(model.lmo_fragments, model.populations, model.pair_cutoffs, model.pno_cutoffs)
ip = model.problem('IP')
s = model.local_space('IP')
r = ip.solve_local(s, 4, check_full=True, max_space=60, max_cycle=200, tol=1e-7)
print(s.size, model.dimensions(s), r.energies, model.character(r))
print(r.projected_residual, r.full_residual)
report = model.residuals(ip, r)
print(report.peak, report.full)
extra = model.enlarge(ip, r, labels=[(0, 1)], add=2)
print(model.dimensions(extra))
wider = model.local_space('IP', cutoffs={(0, 1): 1e-7})
t = ip.solve_local(wider, 4, check_full=True, max_space=60, max_cycle=200, tol=1e-7)
print(local_eom.track(r, t))

ea = model.problem('EA')
s = model.local_space('EA', cutoffs={0: 1e-12, 1: 1e-12/0.333})
r = ea.solve_local(s, 4, check_full=True, max_space=60, max_cycle=200, tol=1e-7)
print(r.energies, r.full_residual, model.character(r))
```

Atom, fragment and orbital labels start at zero. For an unrestricted
SCF estimate or an open-shell space select `spin='alpha'` or
`spin='beta'`. An open-shell ground calculation can use `CPUUDLPNO`
with `reference='qro'` on a converged UHF. The public `DLPNO_CCSD_T`
driver with `triples=None` also supplies a reference. Use
`model.problem(sector, backend='gpu')` for reduced actions on device.
HFLD and pure MP2 inputs have different amplitude constraints and are
excluded. Retain the whole-system determinant in every layer.

Koopmans estimates use \(-\epsilon_i\) for a hole and
\(+\epsilon_a\) for an added electron. EOM energies use \(E(N\pm1)-E(N)\)
in hartree. The electron affinity has the opposite sign to the reported
attachment energy. Positive values in this small basis give no evidence
for a bound anion.

For a canonical SCF orbital or the right EOM singles combination \(c\),
the diagnostic for fragment \(A\) is

\[
p_A(c) = \frac{\sum_{\mu\in A} c_\mu (Sc)_\mu}{c^\mathsf{T} S c}.
\]

These signed gross Mulliken populations sum to one and can lie outside
\([0,1]\). `character` accepts full or reduced roots, returning one row
per root. Negligible singles norm gives NaN. The diagnostic estimates
the location of the 1h or 1p component. Dyson strengths and correlated
charge differences are distinct observables. Inspect the full group
of near-degenerate orbitals and the participating roots before choosing
a low-cost environment. The UHF estimates precede construction of QROs.

## Assignment and control of the retained space

The ground solver uses one occupied localization. LMO \(i\) goes to
the fragment \(f_i\) with the largest signed population. The model
copies that assignment and the actual resolved base cuts for each
unordered fragment pair, including any customized values. Preset
names are descriptive. Multipliers for diagonal pairs, cores or
singly occupied orbitals and the trace and energy tests are applied
by the ground solver. `dimensions(space)` counts double coordinates
in the upper triangle of the two hole fragments for IP. For EA the
only hole labels a diagonal entry. Singles stay complete in the
active MO basis in both sectors.

* With no overrides, IP uses the actual strong-pair PNOs. Weak and
  eliminated labels have zero EOM doubles. EA uses diagonal-pair
  frames on each particle leg. Like-spin EA doubles use the exterior
  square of the frame. The UHF IP particle uses the spectator spin.
* `cutoffs` supplies occupation thresholds for the indicated IP
  pairs or EA hole fragments. A scalar `cutoff` applies to all
  unspecified blocks. Without it the remaining frames are inherited.
  The override rebuilds domains before diagonalization and can add
  virtuals and previously empty weak labels. Reversed duplicate IP
  keys are an error.
* The default density for an override comes from full active-space
  RI-MP2 doubles in the semicanonical basis, rotated to the input LMOs.
  This supplies virtual directions even outside the ground PAO and PNO
  spaces. These amplitudes guide the basis only. The alternative
  `density='reference'` uses the actual fixed \(T_2\) and may have no
  weight in omitted directions. The [natural-space definitions](M3_LOCAL_EOM.md)
  are shared with canonical local EOM. `min_rank` defaults to one
  with tied occupations retained together. Choose zero to permit an
  empty density domain. A zero occupation cutoff retains all virtuals
  including null directions. The scalar zero recovers the full charged
  sector at fixed \(T\), except for explicitly excluded HF blocks.
* For a tighter diagonal cut in the **ground** calculation set, for
  example, `T_CUT_PNO_DIAG_SCALE=1e-12/3.33e-7` in `CPUDLPNO`.
  This gives a nominal Normal diagonal cutoff of \(10^{-12}\) and a
  Loose cutoff of \(3.003\times10^{-12}\). An EOM-only override keeps
  the existing ground amplitudes. The two operations give different
  bases and different spectra.

The threshold scan changes a nonsymmetric eigenproblem. Always inspect
both residuals, request spare roots and track states by left and right
overlap. A small projected residual alone gives no error bound on an
omitted component. The generic `refine_local` can reopen empty domains.
For a fixed HF exclusion use a sequence of `model.local_space` or
`model.enlarge` calls. `reference.full_space` intentionally removes all EOM restrictions
for a back-transformed comparison at the same \(T\).

### Which label needs more virtuals?

Given reduced roots from the same local RI problem, `model.residuals`
streams the complete images in the occupied LMO basis. For root
\(k\), side \(s\) and unordered fragment label \(A,B\), let
\(z=Jx-\omega_k x\) on the right and \(z=J^\mathsf{T}x-\omega_k x\)
on the left. The doubles diagnostic is

\[
\rho_{ksAB} =
\frac{\sqrt{\sum_{p\in(A,B)}\|z_p\|_2^2}}{\|x\|_2},
\]

with ordered spatial IP pairs or packed spin determinants counted
once per EOM coordinate. EA uses \(A=B\). Summing the squares over
the upper triangle and adding the squared singles norm recovers
each side's squared relative residual. `report.full` takes the larger
side per root. `report.peak` takes the maximum over sides and roots
for each pair of fragments.

`model.enlarge` uses left and right residual directions to add virtuals
to selected IP pairs or EA holes. Supply `labels=[(0, 1)]` for cross IP
domains or `labels=[1]` for EA holes in fragment 1. Without labels
every allowed domain participates. HF exclusions remain in force,
even when the residual on them is large. A large peak on a forbidden
block is a reason to revisit the layer assignment and its reference.

## Explicit constrained HF environment

The default `from_dlpno(d)` freezes reconstructed amplitudes and reuses
the supplied CCSD domains. Only an explicit `hf_pairs` argument invokes
the [constrained solve](../electrolites/_local_eom_reference.py). For
instance, start from Normal intrafragment and Loose cross-fragment
levels and set `hf_pairs=[(1, 1)]` for a model with no internal
correlation on the second fragment. The input ground solver stays
unchanged. This option defines a separate projected-CCSD model.

Let \(x\) be the variable local amplitudes, \(P\) the occupied LMO
rotations and virtual PNO embeddings, and \(T_w\) the fixed weak-pair
completion. Solve

\[
 T = T_w + P x,\qquad
 0=P^\mathsf{T}R(T),\qquad
 R(T)=D\big[\mathrm{update}(T)-T\big],
\]

where `update` is the unshifted fitted CCSD or UCCSD Jacobi step.
\(D_{ia}=F_{ii}-F_{aa}\) and \(D_{ijab}=D_{ia}+D_{jb}\) use the
active MO Fock diagonals. Removing the denominators **before**
projection is necessary because \(D\) and \(PP^\mathsf{T}\) need
not commute. A localized diagonal gap preconditions the iteration
with DIIS. The solver reports Euclidean norms before and after
projection. Both orders of like-spin pairs contribute to the reported
norm and coordinate count. Reverse symmetry and like-spin particle
antisymmetry are enforced on reconstruction.

All surviving strong \(T_2\) blocks and allowed diagonal-domain
\(T_1\) entries vary. Other non-HF doubles retain the `missing='mp2'`
or `missing='zero'` completion. Excluded doubles vanish even in weak
labels. Excluding \((A,A)\) also zeroes singles on \(A\). The projected
EOM spaces omit the same pair blocks in IP and diagonal hole blocks
in EA. HF collisions with explicit occupation overrides are rejected.
The reference energy is \(E_\mathrm{HF}+E_\mathrm{corr}(T)\). Neither
a weak-pair energy ledger nor an additive PNO correction is transferred
to this constrained model. The host provider stays flagged as
noncanonical. If requested, `dyson='fixed_t'` retains the separate
fixed-\(T\) Lambda approximation.

The model requires a conventional reconstructed \(T_2\) and the HF
iteration uses ordinary fitted CCSD intermediates. Fragment reduction
saves charged-state coordinates and projected work. The reference
solve still carries dense occupied–virtual costs. No separate layer
MP2 treatment in the excited states is defined here.
