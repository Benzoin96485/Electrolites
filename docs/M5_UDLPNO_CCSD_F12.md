# High-spin DLPNO-CCSD(2)F12 energies

[UDLPNOCCSDF12](../electrolites/udlpno_f12.py) evaluates the spin-pair
correction on a **finished** high-spin DLPNO-CCSD calculation. It supports
real molecular ROHF and the common quasi-restricted orbitals (QROs)
obtained from UHF. The input supplies the localized occupied orbitals,
retained strong pairs, pair-specific natural orbitals (PNOs), CC
amplitudes and auxiliary fitting basis.

```python
from pyscf import gto, scf
from electrolites.dlpno.reference_cpu import CPUUDLPNO
from electrolites.udlpno_f12 import UDLPNOCCSDF12

mol = gto.M(atom="N 0 0 0; H .03 .81 .61; H .1 -.85 .52",
            spin=1, basis="6-31g", verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1e-12)
cc = CPUUDLPNO(mf, reference="rohf", triples=None, auxbasis="cc-pvdz-ri",
               pno="tight")
cc.kernel()
f = UDLPNOCCSDF12(cc, cabs="6-31g**", approximation="D").run()
print(f.e_ref, f.e_dlpno, f.e_t, f.e_f12, f.e_cabs, f.e_tot)
```

These small basis sets illustrate the interface. For a matched
cc-pVDZ-F12 calculation use `cabs="cc-pvdz-f12-optri"` and `gamma=.9`,
with the correlation fitting set supplied to the CC parent. The
[benchmark](../benchmarks/udlpno_f12.py) includes the exact orbital
basis of the numerical comparisons. For QROs use a converged UHF
object with `reference="qro"` and choose the
[QRO block convention](HFLD_QRO.md) on the parent.

The same correction accepts a finished GPU
`electrolites.dlpno.uhf.UDLPNO` or `DLPNO_CCSD_T` wrapper. The CPU route
works without CuPy. The GPU route uses CuPy for the pair matrix
products, local metrics, projected Fock matrices and ladder. The global
CABS, RI Fock matrices, AO integrals, occupied transforms and CABS
singles use host routines. The integral backend must be `dense`.
The program retains global three-index tensors. `max_memory` in MB
sets block targets and cannot cap the total footprint. For a given
spatial frame the different spin orientations share one Coulomb
ladder block.

`kernel()` returns `e_corr = e_dlpno + e_t + e_f12` in hartree, with
`e_dlpno` the original corrected CCSD correlation. `e_tot` adds `e_ref`
and `e_cabs`. For QROs `e_ref` is the energy of the common-orbital
determinant, which can differ from the UHF input energy. A parent
triples correction enters once and is unchanged. There is no F12
triples scaling or feedback into the CC equations. Frozen-core
selection belongs to the parent. The global CABS singles include
core orbitals. A failed correction clears its energy and pair results.

## Equations and scope

The primary open-shell source is
[Kumar, Neese and Valeev, JCP 153, 094105 (2020)](https://doi.org/10.1063/5.0012753).
We checked the [author manuscript](https://arxiv.org/pdf/2008.03237),
especially Eqs. (15)–(23), the following spin expansion and the
sections on orbital domains and pair screening. The canonical check
uses [Zhang and Valeev (2012)](https://doi.org/10.1021/ct3005547),
[their supporting information](https://doi.org/10.1021/ct3005547.s001)
and [Zhang's dissertation, Chapter 4](https://vtechworks.lib.vt.edu/server/api/core/bitstreams/0b557cdd-9865-4547-8336-cd4e2ae9a2db/content#page=55).
Both same-spin channels use the CC-dressed expression, as explained
in the [canonical spin implementation](M5_UCCSD_F12.md).
[Pavošević et al. (2016)](https://doi.org/10.1063/1.4945444),
Eqs. (18)–(22), and the [closed-shell implementation](M5_DLPNO_CCSD_F12.md)
supply the local Fock transformation and C/D intermediates. Kumar
used D. We also offer C by evaluating the corresponding spin-resolved
[RI expression](M5_MP2_F12.md).

### Pair spaces

The F12 list includes strong CC pairs with
$\mathrm{DOI}_{ij}>30\,T_\mathrm{CutDOij}$. A diagonal singly occupied
orbital (SOMO) has no physical pair with itself. In the local
occupied and CABS atom domains the cutoff is $T_\mathrm{CutDO}/10$.
The atom list uses all PAOs on atoms passing the occupied–PAO overlap
test. The occupied test includes frozen orbitals. The SOMOs share the
union of their extended domains. All SOMOs enter every pair's orbital
basis (OBS). The fitting domain is the parent pair's fine auxiliary set.

| Spatial block | Alpha | Beta |
| --- | --- | --- |
| Selected frozen orbitals and active doubly occupied orbitals (DOMOs) | occupied | occupied |
| All SOMOs | occupied | **virtual** |
| Retained external PNOs | virtual | virtual |
| Complementary auxiliary basis (CABS) | complementary | complementary |

The CABS is orthogonal to all occupied spatial orbitals and the
retained PNOs. The complement can include discarded external
virtuals. Let $P$ denote the pair OBS projector, $O_s$ the occupied
projector of spin $s$ in this frame and $Z$ the CABS projector.
The strong-orthogonality operation on a product matrix is

$$
 Q_{st} w = w-PwP-O_s w Z-Z w O_t .
$$

Alpha and beta occupy different prefixes of one common spatial
frame. The parent solves in separately rotated spin virtual spaces.
Each doubles block is transformed back to the corresponding rows
and columns in this shared frame. A beta virtual row can be a SOMO.
Each singles vector is transformed from its own diagonal space
*before* contraction with a different pair. For the
[one-SOMO NEV parent](DLPNO_NEV_DOUBLET.md), a wider diagonal singles
space does not enlarge the double-excitation projector.

The default parent builds its PNOs from local MP2. The explicit
`cc_convention="nev_doublet"` uses that parent’s one-SOMO NEV-PNO
construction. The post-CC correction does not construct the
multi-SOMO NEVPT2 guesses and prescreening sequence of the paper.
The full-domain and truncated controls below distinguish these
choices. We do not implement AO sparsification of the F12 kernels,
arbitrary spin-dependent spatial orbitals, fragment rules, HFLD,
sparse-integral parents, ECPs, spin-dependent external potentials
or F12 gradients here.

### Spin and amplitude normalization

Each physical occupied spin pair occurs once. For distinct DOMOs the
two orientations $i_\alpha j_\beta$ and $j_\alpha i_\beta$ are
independent. A DOMO–SOMO pair contributes one alpha–alpha and one
alpha–beta term. Two distinct SOMOs have only an alpha–alpha term.

Let $r=|ij\rangle$ in the fixed product order $s,t$ and $f$ denote
the fitted geminal. The unprojected pair functions are

$$
 w_{\alpha\beta}=f(3r+r^T)/8,\qquad
 w_{ss}=f(r-r^T)/(4\sqrt{2}).
$$

The transposed *spatial* product of an opposite-spin pair remains in
the same alpha–beta frame. The quadratic opposite-spin weights are
$(9,3,3,1)/64$ on the four explicit orientations. The same-spin
reference has the normalized antisymmetric product. Its stored
doubles already contain both permutations, so their normalized
matrix is $(T-T^T)/(2\sqrt{2})$. No extra spatial multiplicity is
applied. In `f.pairs` each record carries `pair` in occupied spin order
and `spin` equal to `aa`, `ab` or `bb`. The `v` entry includes the
factor of two. `f.domains` is keyed by the sorted spatial pair.

The scalar correction is

$$
 E_\mathrm{F12}=2V+B-X_F+
 E_\mathrm{singles}+E_\mathrm{doubles}+E_\mathrm{coupling}.
$$

For $T_1,T_2$ the standard approximation retains the closed-form
$f/r_{12}$ integrals and subtracts the Coulomb contraction with
$PwP$. The occupied–CABS subtraction remains present in the
reference $V$, $B$ and $X_F$ terms. The doubles coupling is
$2\langle T_2|(F_s\otimes1+1\otimes F_t)Q_{st}w\rangle$.
The correction uses the CC amplitudes themselves. It adds neither
a disconnected $T_1T_1$ product nor an independent MP2 relaxation.

### Which occupied orbitals enter the Fock dressing?

Kumar et al. specify active occupied indices when introducing the
local cluster operator.
With `xf_occupied="active"`, the default, form
$|i_F\rangle=\sum_{k\in A_s} |k\rangle F^s_{ki}$ over all active
occupied orbitals of spin $s$, even outside this pair's local
occupied domain. The analogous transform for $j$ uses spin $t$.
Dress both legs of the ket and evaluate the overlap using the
same $ij$ projector, as in Eq. (23). The two transforms are distinct
even for the same spatial DOMO in an alpha–beta pair.

`xf_occupied="all"` is an explicit diagnostic convention. It adds
frozen occupied **rows** to the two transforms. The geminal pair
list and the correlated amplitudes are unchanged. The change is
exactly $-\Delta X_F$ with $\Delta|i_F\rangle=\sum_{k\in
\mathrm{core}}|k\rangle F^s_{ki}$. It vanishes with no frozen core
or when both core–active Fock blocks vanish. A spatial ROHF or QRO
core need not diagonalize either individual spin Fock matrix.

### Noncanonical CABS singles

For each spin diagonalize the occupied block and the joint
OBS-virtual plus CABS block. D omits exchange in the CABS–CABS block.
For their eigenvalues $\epsilon_i,\epsilon_A$ the correction is
$-\sum_{iA}|b_{iA}|^2/(\epsilon_A-\epsilon_i)$. The source $b$ is
rotated to those eigenvectors after choosing its columns. Three
choices distinguish orbital relaxation already possible in the OBS.

| `singles` | Driving terms and energy |
| --- | --- |
| `"cabs"`, default | Drive only the occupied–CABS block, retaining the joint denominator and virtual–CABS coupling |
| `"full"` | Drive the full occupied–virtual plus occupied–CABS block |
| `"increment"` | Subtract the independent OBS-only response from the full response |

The first choice is our noncanonical convention supported by native
controls. The three agree on a stationary canonical HF determinant.
The results expose `e_cabs_only`, `e_cabs_full`, `e_obs` and the selected
`e_cabs`. The occupied–virtual blocks used elsewhere in the F12
correction remain intact. A missing occupied-to-virtual/CABS gap
raises an error.

For ROHF NH₂ in D, the native CABS term is −0.002223391224 Eh.
The three choices give −0.002223390715, −0.005224859043 and
−0.002254682638 Eh, respectively. An independent Sylvester solve
checks each source. This comparison identifies the projected source
to the accuracy reported here. It cannot establish the details of
ORCA's internal algorithm.

## Independent numerical checks

Run `python -m pytest -q tests/test_udlpno_f12.py tests/test_dlpno_null_pao.py`.
A100 checks skip on hosts without a CUDA device.

* **Complete open-shell limit.** Quartet N (STO-3G plus a d shell with
  exponent 0.8) and octahedral quartet H₆⁺ (six STO-3G H atoms on the
  Cartesian axes, radius 0.71 Å) have stationary ROHF and UHF
  determinants with the same densities. No frozen core is used.
  Independently rotate the occupied DOMO and SOMO frames, solve local
  CCSD and compare against a fresh PySCF DF-UCCSD solve followed by
  [canonical UCCSDF12](M5_UCCSD_F12.md). The 21 and 10 distinct
  spin pairs exercise multiple SOMOs, with alpha–alpha, alpha–beta
  and beta–beta channels present for N. In C and D, the regression
  tolerance on every component and the total is $8\times10^{-9}$
  Eh. For H₆⁺ the two D corrections were −0.0466562514091 and
  −0.0466562514071 Eh. See the [null PAO check](DLPNO_NULL_PAO.md)
  for why an occupied atomic shell needs care.
* **No beta electrons.** A 6-31G quartet H₃ with three alpha electrons
  has three antisymmetric pairs. Its ROHF and QRO calculations agree
  on a D correction of −0.00551557344 Eh. We use the explicit
  four-index product check below here too. PySCF DF-UCCSD in this
  environment fails before solving, when HDF5 rejects an integral
  chunk with a zero beta occupied dimension.
* **Closed-shell limit.** A 6-31G water molecule with one frozen core
  and common localized orbitals gives 28 spin pairs versus 10
  unordered spatial pairs. All energy components including the total
  agreed within $5\times10^{-12}$ Eh with
  [DLPNOF12](M5_DLPNO_CCSD_F12.md) in both C and D.
* **Truncated open-shell products.** For triplet CH₂ and QRO
  doublet NH₂ the test builds full four-index products from AO
  three-center integrals and independent dense metric solves. It
  applies global matrices of the OBS, CABS and spin-occupied
  projectors. It obtains D by dropping terms from C and contracts
  full transformed spin amplitudes. This avoids the production
  pair rotations, closed-term formulas, Fock transformations,
  blocked ladder and D expansion. Every contribution for every pair
  is checked to $3\times10^{-9}$ Eh, for active and all-occupied
  dressings. NH₂ uses NEV-PNOs with more singles than doubles PNOs
  on the diagonal.
* **Restricted domains.** A separated NH₂ + H₂ system at about
  125 Å keeps the SOMO but excludes the distant N core and N CABS
  from the H₂ pair. The combined F12 correction agreed with the sum
  of the isolated calculations to $3\times10^{-12}$ Eh. In the
  distorted H₅ test, the two CABS domains span two and three atoms.
  The equality case at the F12 cutoff is tested separately.
* **Backends.** On an A100, C/D controls for H₅ ROHF, NH₂ ROHF,
  CH₂ QRO and a D control for CH quartet agreed with host results
  to $2.8\times10^{-11}$ Eh in F12 and $1.5\times10^{-10}$ Eh in
  total energy. The GPU wrapper tests additionally compare PNO
  ranks, occupied and CABS domains, and all energies with finite
  thresholds. A fitted-SCF control verifies that zeroing the
  geminal leaves the parent amplitudes, correlation and T0 intact.

## ORCA 7.0.0 comparisons

The [ORCA manual](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html)
describes a perturbative DLPNO-CCSD(T)-F12 correction for open and
closed shells. The [archive](../benchmarks/data/udlpno_f12_orca7.json)
contains 41 runs, 29 with energies and 12 terminated in the F12
stage. It records the exact geometry, charge-zero spin count,
reference keyword, core policy, reported counts and energy terms.
Printed native pair counts and the physical occupied spin pairs
in `f.pairs` have different scopes.

The orbital basis is cc-pVDZ-F12, the CABS is cc-pVDZ-F12-CABS, the
fit is cc-pVTZ/C, and the six-Gaussian exponent parameter is
$0.9\,a_0^{-1}$. Inputs use VeryTightSCF, TightPNO and NoRI for
the reference. For the zero-cut controls the native settings are
`TCutDO 0 TCutMKN 0 TCutDOij 0 TCutPairs 0 TCutPNOSingles 0 TCutPNO 0 STol 1e-11`.
The [benchmark](../benchmarks/udlpno_f12.py) exposes both sides of
the comparison. UHF in the native input corresponds to a QRO parent
with `qro_fock="spin_blocks"` here.

### Frozen-core diagnostic

Signed differences below are Electrolites minus ORCA in **microhartree**.
The unscaled parent CCSD and the CABS term are common to the two Fock
dressings. Only $X_F$ changes. The CH quartet was held out while
identifying the frozen-row contribution.

| D control | ΔCCSD | ΔCABS | ΔF12 active | ΔF12 all | Δtotal all |
| --- | ---: | ---: | ---: | ---: | ---: |
| H₅ doublet ROHF | +0.000003 | −0.001077 | +0.000590 | +0.000590 | −0.000565 |
| H₅ doublet QRO | +0.000683 | +0.000077 | +0.000181 | +0.000181 | +0.000068 |
| CH₂ triplet ROHF | −0.001750 | +0.002841 | +0.758388 | +0.001625 | +0.002509 |
| CH₂ triplet QRO | −0.038861 | +0.002134 | −0.430866 | +0.000634 | +0.004098 |
| NH₂ doublet ROHF | +0.001892 | +0.000509 | +0.366353 | +0.007187 | +0.009290 |
| NH₂ doublet QRO | −0.003104 | +0.000432 | −0.893275 | −0.003774 | −0.003701 |
| CH quartet ROHF | −0.003311 | +0.010225 | +1.571444 | −0.000834 | +0.005679 |

The CH₂ QRO reference itself differs by +0.040046 microhartree.
Examining only the total would hide its cancellation against the
CCSD offset. Replacing D with C on CH₂ and NH₂ changes the
active-dressing residual by at most 0.00061 microhartree. For the
four C cases the all-occupied residual stays within 0.0076
microhartree. Repeating D without a frozen core on CH₂, NH₂ and CH
gives absolute F12 differences no larger than 0.022 microhartree.
These changes, together with the explicit four-index test, support
the all-occupied transformation as a reproducible explanation of
the principal zero-cut discrepancy. They do not determine ORCA's
source code or establish its convention as the unique physical choice.

### Finite thresholds and amplitude spaces

Use the one-SOMO NEV parent with `nev_somo="paper"` and
`TCutPNO = 1e-6`. To control localization, project the native
`.loc` orbitals separately into the converged DOMO and SOMO
subspaces by the polar factor of their overlap. The benchmark checks
the reordered AO metric within $10^{-8}$ and every occupied singular
value within $10^{-7}$ of unity before using that frame. C and N
have a radial s-shell interchange in addition to the usual spherical
component order. No CC amplitudes are imported.

| D control | Singles cutoff | ΔCCSD (µEh) | ΔF12 active (µEh) | ΔF12 all (µEh) |
| --- | ---: | ---: | ---: | ---: |
| H₅ | 1e−6 | +0.237484 | −0.185468 | −0.185468 |
| H₅ | 1e−8 | −4.248900 | +0.205834 | +0.205834 |
| H₅ | 1e−12 | −8.731633 | +0.202105 | +0.202105 |
| NH₂ | 1e−6 | −5.375375 | −11.250620 | −11.693970 |
| NH₂ | 1e−8 | +2.528698 | −6.335468 | −6.778817 |
| NH₂ | 1e−12 | +2.970211 | −6.328830 | −6.772179 |

Across these scans the sums of retained **external doubles ranks
over unordered spatial F12 pairs** stay 53 and 215. ORCA's own
total PNO fields stay 76 and 345. Its optimized amplitude counts
change from 1288 to 1317 and from 14286 to 14354. These counts
have different scopes. In our NH₂ control the three diagonal DOMO
doubles ranks stay (26, 24, 24) while their stored singles ranks
change from (26, 24, 24) to (41, 40, 40) and (43, 43, 43).
The remaining discrepancy at finite thresholds therefore cannot be
assigned to the frozen-core term alone. We retain the independently
tested projector and the parent's own CC model. No empirical term is
added.

For the NH₂ control at `TCutPNOSingles = 1e-8`, adding conventional
T0 leaves the native and local F12 terms separately unchanged. The
T0 values are −0.004970688333 Eh in ORCA and −0.004973655665 Eh
in the host calculation. The latter and its A100 counterpart agree
to $1.5\times10^{-11}$ Eh. The residual in the triples energy is
separate from the F12 approximation.

### Orbital stationarity in quartet CH

For linear CH there is a continuous family of Boys rotations in the
three-dimensional singly occupied space. The axial rotation has zero
curvature. A relative residual test in MINRES could rotate this
direction by more than 0.1 radian in an attempt to cancel a
$10^{-15}$-scale component of the orbital gradient. The original
stationarity guard then correctly rejected the large step.

[The host polishing step](../electrolites/dlpno/reference_cpu.py)
now starts LSMR at zero and requests an absolute residual one tenth of
the orbital gradient tolerance. It checks the actual residual, the
step size and the final orbital gradient. In six repeats with five
initial frames each, for 1, 2 and 4 threads, the number of failures
fell from 12, 10 and 11 to zero in all three groups. The held-out CH
energy comparison above passed separately with all three thread counts.
[The regression](../tests/test_dlpno_local_boys.py) requires a small
correction as well as a stationary result. A stationary point can still
be a saddle, and the degenerate rotation can need extra constraints
in a derivative of a truncated energy.

### Native one-beta failure

In this sample every open-shell-code control with **one total beta
electron** reached the end of Fock construction in the UHF DLPNO F12
stage and then stopped with `BLAS-ERROR` and
`INCOMPATIBLE MATRICES OR VECTORS FOUND`. ORCA returned process
status zero despite the missing normal termination marker. The parser
classifies these as failed calculations and assigns no energy.

The twelve occurrences comprise H₂ UHF, H₃ ROHF/UHF and triplet H₄
ROHF/UHF in C and D, H₃ ROHF with the original TightPNO thresholds
in D, and quartet H₅ ROHF in D. At unchanged geometry the singlet H₄
UHF and doublet H₅ controls with two beta electrons completed.
H₂ RHF also completed. The frozen-core CH quartet has **one active
but two total beta electrons** and completed. The observations rule
out a zero PNO threshold, absence of any frozen core, or a single
active beta alone as sufficient explanations. The dimension at which
the binary fails cannot be inferred from these outputs. The local
ROHF implementation returns −0.002512610967, −0.002955751208 and
−0.002780702904 Eh for the respective D corrections of H₃, triplet
H₄ and quartet H₅.

## Reproduction

From a checkout, compare the stored results or select the A100 path
with `--gpu`.

```sh
python -m benchmarks.udlpno_f12 --kind both h5_rohf h5_uhf ch2_rohf ch2_uhf nh2_rohf nh2_uhf
python -m benchmarks.udlpno_f12 ch_quartet ch_quartet_ae ch2_rohf_ae ch2_uhf_ae nh2_rohf_ae nh2_uhf_ae
python -m benchmarks.udlpno_f12 --gpu h3_rohf h4_rohf h5_quartet
```

For fresh native controls supply the absolute ORCA executable and a
new scratch destination. The executable's sibling `orca_2json`
exports the localized occupied frame for `--align`. A second run
without `--orca` reuses and validates the input, output and exit
code. Each case gets its own subdirectory.

```sh
folder="$SCRATCH/udlpno-f12-aligned"
python -m benchmarks.udlpno_f12 --native-dir "$folder" --orca "$ORCA_PATH/orca" \
    --align --native-only h5_rohf_tied h5_rohf_cut h5_rohf_large \
    nh2_rohf_tied nh2_rohf_cut nh2_rohf_large nh2_rohf_t0
python -m benchmarks.udlpno_f12 --native-dir "$folder" --align --model nev_doublet \
    h5_rohf_tied h5_rohf_cut h5_rohf_large nh2_rohf_tied nh2_rohf_cut nh2_rohf_large nh2_rohf_t0 \
    --output "$SCRATCH/udlpno-f12.json"
python -m benchmarks.udlpno_f12 --native-dir "$SCRATCH/udlpno-f12-boundary" \
    --orca "$ORCA_PATH/orca" --native-only --kind both h2_rhf h2_uhf h3_rohf h3_uhf \
    h3_rohf_preset h4_rohf h4_uhf h4_singlet h5_quartet h5_rohf ch_quartet
```

## Diagnosing a stationary DIIS history

A rotated H₆⁺ quartet once failed to converge in the 50 iterations allowed
for the **parent** solver. Its octahedral radius was 0.71 Å. Five complete
replays and 480 additional orbital starts at that radius did not reproduce
the failure. There was no recorded iteration history for that original
case, so its cause remains unassigned.

There is a reproducible failure at other radii. If the newest residual has
the largest norm, removing it leaves exactly the subspace which generated
the current amplitudes. The next extrapolation returns the same point.
The CCSD energy becomes stationary while the residual can still be large.
Both host and device DIIS now retire the oldest entry in this case. They
retain the largest-error rule in all other cases. This changes the path of
the iteration and leaves the energy and residual tests intact. Device,
pinned memory and scratch restarts follow the same rule, including the
policy for writing large vectors to disk. Reducing the history below the
saved length restarts the extrapolation from the saved amplitudes.

[Replay the old and new rules](../benchmarks/dlpno_diis.py) with STO-3G,
cc-pVDZ-RI, untruncated spaces, ROHF, one BLAS thread, PySCF 2.13 and
a seeded orthogonal rotation of each occupied block. The magnitudes below
are absolute differences from canonical DF-UCCSD on the same determinant.

| Radius (Å) | Seed | Vectors | Previous steps | Revised steps | Difference (Eh) |
|---:|---:|---:|---:|---:|---:|
| 1.080 | 220 | 8 | >50 | 21 | 3.80e−12 |
| 1.267 | 220 | 8 | >50 | 26 | 3.52e−12 |
| 1.003 | 240 | 8 | >50 | 21 | 3.99e−12 |
| 1.212 | 240 | 8 | >50 | 22 | 2.01e−12 |
| 1.212 | 230 | 4 | >50 | 11 | 2.01e−12 |
| 0.710 | 220 | 8 | 17 | 17 | 1.11e−11 |

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.dlpno_diis --replay
for i in 0 1 2 3 4 5; do
    python -m benchmarks.dlpno_diis --replay --series "$i"
done
python -m pytest tests/test_dlpno_diis.py
```

The six series include 78 radii from 0.420 to 1.267 Å and two repeated
0.710 Å controls each. All 480 solves converged in at most 26 steps for
the revised rule. The remaining 475 controls had identical step counts
with both rules. The maximum absolute energy error across all 480 was
1.13e−10 Eh. Rotation phases and the failing subset can depend on the
eigensolver. A separate two-dimensional linear fixed-point test exercises
the history update independently of orbital phases.

A slowly converging system can still need a better preconditioner.
[Cu(H₂O)₂]²⁺ from the [metal controls](DLPNO_OPEN_GRADIENT.md#coupled-singles-in-the-cu-doublet)
still failed to meet the diagonal-update thresholds in 115 steps with
either 6 or 24 vectors. Use the independently checked coupled-singles
option for that case.
