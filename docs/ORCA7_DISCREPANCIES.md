# ORCA 7.0.0 discrepancies and reproduction notes

The strongest evidence here comes from comparing two outputs of the
same ORCA run, testing a symmetry or evaluating a sum with an independent
closed form. All conclusions below refer to the tested inputs and
ORCA 7.0.0. The internal causes and the behavior of other releases are
unknown. The benchmarks retain the original observations alongside any
alternative interpretation.

## RAS state averaging with complete spin blocks on Ni²⁺

With 16 electrons in nine orbitals, at most one hole in the first
four, and equal weights within each spin, requesting 30 triplets and
35 singlets caused ORCA 7.0.0 to skip both CI solves during part of
the orbital optimization. Recomputing the restricted CI at the end
changed the energy by −0.80026332 Eh and left an orbital gradient
norm of 0.06038822 Eh/rad. The job terminated normally.

[Fixed-orbital calculations and five root-count controls](M4_AILFT_CAHF.md)
identify a complete-space average in the skipped blocks. Requesting
31 and 36 roots led to the same retained 30 and 35 states, no skipped
blocks, and a final norm of 1.45e−7 Eh/rad. The change in trace at
fixed orbitals is large. Subsequent optimization of the restricted
average lowers its energy by only 0.15507 mEh. These controls apply
to this RAS-CASSCF input and executable.

## PBE-QIDH optimization and the two RIJK paths

For H₂O with the PBE-QIDH preset and def2-SVP, the two native RIJK
optimization paths give first-hydrogen z slopes from single-point
energies of 0.0089810153 and 0.0089809836 Eh/bohr. Their analytic
values are 0.0090070121 and 0.0089723102 Eh/bohr. The difference
persists with unrounded fractions and on NH₂.

[Independent variations at the exported orbitals](M3_OODH_ORCA.md)
resolve the terms involving the occupied–virtual Fock block and the
XC kernel. A closed-shell UKS control separates their contributions.
The largest full derivative is 2.20e−4 Eh/rad per spin even after
matching PBE constants and increasing the grids. Deleting selected
terms leaves about 1e−7 Eh/rad. The comparison also documents an
input error in an earlier test with unequal LDA and GGA settings.
The corrected cases use both correlation coefficients.

## High-spin RIJK-OO-MP2 gradients and backend selection

For triplet O₂ at 1.197 Å, `ROHF RIJK-OO-MP2 def2/JK NoFrozenCore`
with def2-SVP and def2-SVP/C gives a first-atom z gradient of
0.055489719 Eh/bohr. Native five-point energy differences at 0.004
and 0.002 bohr give 0.056723493 and 0.056723497 Eh/bohr. With a frozen
core the discrepancy remains 0.001216 Eh/bohr. [Five native scans and
ten exported orbital checks](M3_OOMP2_ROHF.md#stationarity-and-nuclear-slopes)
separate the orbital response from the overlap multiplier. Recomputing
the reported energies at those orbitals gives errors below 4e−10 Eh.
A change to the overlap term reproduces every reported Cartesian
component within 5.8e−9 Eh/bohr. Differentiating the actual orbital
path instead reproduces both energy stencils within 7.8e−9 Eh/bohr.

The dedicated `RIJK-MP2` and `RIJK-OO-MP2` routes gave identical
energies with and without regularizers in [72 comparisons](M3_OOMP2_ROHF.md#backend-and-singles-controls).
In closed-shell water `RI-MP2 RIJK` and `RIJK-MP2` agree without damping.
At κ = 0.0001 the former changes by 0.202747 Eh and the latter does
not change to the printed digits. The manual distinguishes the backends.
This test concerns observed handling of the option in ORCA 7.0.0.
Regularized gradients are explicitly outside the manual's stated scope.

## CIM-CCSD and CIM-CCSD(T) gradients

In the [62 He₂ controls](M5_CIM_CC_GRAD_ORCA.md) a change of
`CIMTHRESH` from 2.51 to 2.49 splits one system into two in the
native single-point output. Each subsystem contains only two electrons.
The printed triples correction vanishes. With `ENGRAD` the total
energy and all six gradient components remain identical with CIM off,
with one domain and with two domains. Native displaced energies
and a tight orbital response agree within 2.11e−10 Eh/bohr for
the first two settings. For the split setting they disagree by
5.4851e−5 (CCSD) and 5.3611e−5 (CCSD(T)) Eh/bohr.

The [internal numerical driver](M5_CIM_CC_GRAD_ORCA.md#built-in-numerical-gradients)
also gives the unsplit slope within 3.4e−11 Eh/bohr using the same
0.005 bohr step, even with 2.49 specified. This comparison uses
only ORCA energies. The different modules and missing subsystem
output suggest that the partition was bypassed for both gradient
routes. An analytic derivative error alone would leave the numerical
driver unexplained.

## CIM with RI-MP2 gradients

For He₂ and the water dimer, changing only `CIMTHRESH` changes the
single-point energy and splits one cluster into two. With `ENGRAD`
the full gradient array and the printed total energy stay identical to
ordinary RI-MP2 for both thresholds. All 36 jobs terminate normally.
The split single-point energies differ from the corresponding gradient
jobs by 0.50 μEh and 21.66 mEh, respectively. The extrapolated
single-point derivatives differ by +2.73×10⁻⁵ and −1.59×10⁻⁵ Eh/bohr.
Both signed displacements at both step sizes preserve the cluster count.

The tested commands appear to select the conventional RI-MP2 gradient.
These runs do not establish how other methods handle `ENGRAD`. Use the
[inputs, archived data and finite differences](M5_CIM_GRAD.md#orca-700-engrad-dispatch)
to separate a change of model from a derivative error.

## All-alpha DLPNO systems

[HeH²⁺, H₂⁺, triplet H₂ and quartet H₃](DLPNO_ALL_ALPHA.md#orca-700-zero-beta-boundary)
converged at the ROHF stage. In each case the native DLPNO run then
requested columns 0 through −1 in `TMatrix::CopyBlock` during core
localization, and MDCI failed before the F12 correction. The shell
status was zero in all four cases. A one-electron reference has no
physical electron pair, while the two- and three-electron examples
have nonzero same-spin correlation. The all-alpha tests independently
check the one-body eigenproblem and the many-electron Hamiltonian.

## High-spin DLPNO-CCSD(2)F12

In the [41 native controls](M5_UDLPNO_CCSD_F12.md#native-one-beta-failure)
the open-shell driver stopped with `INCOMPATIBLE MATRICES OR VECTORS FOUND`
on all 12 inputs with one total beta electron. Process exit status was
zero. The benchmark requires the normal termination marker and never
reports an F12 energy from those files. At fixed geometry the UHF singlet
H₄ and doublet H₅ controls with two beta electrons completed. So did
frozen-core quartet CH with one active and two total beta electrons.
The failing internal dimension is unknown.

A separate [frozen-core comparison](M5_UDLPNO_CCSD_F12.md#frozen-core-diagnostic)
on quartet CH changes the D correction error from +1.571444 to −0.000834
microhartree by including frozen rows only in the Fock dressing. This
choice can be tested with `xf_occupied="all"`. The default sums over
active occupied rows. Even the alternative leaves finite-domain errors
of several microhartree on NH₂.

## Rotation of the input in native VPT2

[Three pairs of input decks](M3_WATSON.md#dependence-on-input-orientation)
differ only by a rigid rotation, within 2e−12 Å. Their equilibrium
rotational constants are identical. ORCA's NHClF A-reduction ΔK changes
from 7.255589e−7 to 2.139092e−5 cm⁻¹. For NH₂D the largest changes in
B₀ and the fundamentals are 0.02174 and 1.286 cm⁻¹ respectively.
A rotated H₂O control gives identical results. Independent force fields
recomputed in both frames for all three molecules give changes below
1.1e−15, 2.6e−10 and 3.9e−5 cm⁻¹ respectively in ΔK, B₀ and the
deperturbed fundamentals.

The archived geometries show appreciable off-diagonal inertia in the
native working frame. Using the three diagonal entries as principal
moments reproduces the reported tensor. Even when off-diagonal inertia
is negligible there is a [separate reduction diagnostic](M3_WATSON.md#rotational-constants-in-the-reduction)
for the intermediate b-axis shift. These numerical reconstructions are
confined to the benchmark. Neither identifies an internal code path.

## Reusing VPT2 displacements after a step change

[Eight water calculations](M3_VPT2_RESTART.md#orca-700-displacement-step-control)
finished normally, and a second set reproduced every entry. Fresh
RHF/def2-SVP force fields at steps 0.05 and 0.10 differed in their
fundamentals by at most 0.111 cm⁻¹. Keeping the central Hessian alone
reproduced the fresh result. Keeping just one old displaced Hessian
(`calc_D003.hess`) as well changed the middle band from 3981.765 to
2425.304 cm⁻¹. The positive displacement of mode 2 was 0.05 and
the negative displacement was −0.10.

Projecting the actual displaced Hessians and using the requested
denominator $0.10^2$ reproduced the native semidiagonal quartics to
$6.83\times10^{-6}$ cm⁻¹. With both mode-2 Hessians from the old
calculation, $\phi_{2222}$ was exactly one quarter of its previous
value to printed precision. Reusing files at the same step reproduced
the original force field. Use a fresh directory after a sampling
change. Electrolites checks the model and step before reusing samples.

## Mixed-level near-IR intensities

[Displaced GFN2-xTB controls](M3_NEARIR_XTB.md#evidence-from-orca-700)
cover 20 H₂O and H₂CO spectra and 49 modified Hessians. In H₂CO the
10 + 11 transition at 6307.76 cm⁻¹ is odd under exchange of the
hydrogens. Its even Cartesian component must vanish. At `Delq=0.1`
the native result is +0.025 e bohr for that component and 66.15 km/mol
for the band. Differencing dipoles rounded to three decimals on one
diagonal reproduces it. Keeping eight decimals and all four corners
gives a component below 3e−13 e bohr and an intensity of 1.02025 km/mol.
The latter changes by less than 0.002 km/mol on reducing the step by
a factor of four. The inputs and printed outputs support a loss of
precision and a stencil effect. They do not reveal the internal data path.

A separate partner selection test brackets the native overtone cutoff
between signed gaps of 438.948 and 438.950 cm⁻¹. A fixed frequency
ratio misclassifies 14 of the 49 cases. The diagnostic reproduction
keeps the empirical cutoff separate from the production resonance check.

## Two conventions for CCSD solvation

[100 native cases and independent derivative checks](M3_CC_PCM.md)
distinguish the half-field PTES equations in the ORCA 7 manual from
full-field PTES in Caricato (2011). The half-field model reproduces
all four tight native setting 2 energies within 4e−10 Eh. Using the
paper's full feedback lowers the H₂O all-electron energy by 4.852 µEh
relative to the native result. The same abbreviation refers to two
definitions. The small common derivative offset also occurs in PTE
and has no established cause.

## Spin-orbit levels with a spectator shell

The 17-electron s+p+d one-hole model has time-reversal symmetry. Yet
`orca_lft` splits a Kramers pair by 0.500000 eV in a spherical field
and 0.297990 eV in an anisotropic one. Removing the uncoupled filled s
shell restores all 16 predicted p+d levels. A separate one-shell p⁵
test gives a 40.817076 eV interval at three distinct input constants,
while the d⁹ interval scales as expected. [All 25 controls and analytic
levels](M4_AILFT_THREE_SOC.md) distinguish the two observations from
fitting, phase and energy-zero conventions. Neither observation determines
the cause inside the utility.

## One-electron κ orbital optimization

For UHF H₂⁺ and H₃²⁺ at κ = 0.55, `OO-RI-MP2` reports zero doubles
correlation but raises the reference energy by 1.09 and 0.54 µEh.
The native density traces are 0.9999557 and 0.9999804. Four control
settings on each system retain one electron. [The single-electron test
and independent replay](M3_OOMP2_REGULARIZATION.md) retain all 60
inputs including explicit gradient refusals. An order-dependent
same-spin contraction reproduces both traces and the larger systems.
This diagnostic violates particle conservation and stays in the benchmark.

## ROHF regularization and the zero open-shell limit

[Four orientations](M3_REGMP2_ROHF.md#rigid-rotations-at-zero-field)
of triplet O₂ with two frozen core orbitals give native total energy
ranges of 262.295 and 228.415 µEh at κ = 0.81 and 1.1. The κ = 100
control spans 0.000097 µEh. Only the same-spin components show changes
of this scale. The exchange diagnostic tested on UHF also explains
the discrepancy with a transverse field on O₂ to 1.5e−10 Eh. The
zero-field degeneracies leave the semicanonical spin axes undetermined
in the spatial orbital export.

For [singlet water](M3_REGMP2_ROHF.md#singlet-water-control), 12 ROHF
MP2 inputs stop at `TMatrix::CopyBlock` with an empty 5–4 column range
in `GUESS`. Removing MP2 gives the same stop. Four RHF controls finish.
The [archive](../benchmarks/data/regmp2_rohf.json) distinguishes these
failures from numerical discrepancies.

## Two model differences with independent controls

* For high-spin H₂···H and tilted H₃, a rectangular opposite-spin
  amplitude has a zero right singular direction at the initial step.
  Discarding it changes the coupled energy even at a cutoff of 1e−14.
  At `TCutPNO=0`, native RI and local MP2 energies coincide to the
  printed precision. [Independent projection and field controls](DLPNO_FRAGMENT_FIELD.md#why-a-tiny-positive-pno-cutoff-can-differ-from-zero)
  separate this effect from changes in SCF convergence.
* On LiH, the [CAS-srDFT integral controls](M4_CAS_SRDFT_ROOTS.md#which-orca-integral-switches-agree)
  distinguish changing the transformed long-range integral from changing
  the reference Coulomb fit. A diagnostic with full-range fitting
  coefficients and operator-specific contractions matches the relative
  energy shifts for `NoRI` and `RIJONX` within 1.57e−10 Eh. This tests
  relative shifts only. The analytic derivatives use a stationary
  fit for each operator.

## CASSCF nuclear pair output

In [twelve H₃⁺ controls](M6_CASSCF_RAMSEY.md#orca-700-comparison), the
five RHF requests each give all three isotropic couplings, with absolute
differences up to 1.45e−5 Hz. For CAS(2,2), ORCA 7.0.0 rejects `ssall`,
`ssfc`, `sssd` and `sspso` at input validation. With `ssdso`, the total
energy agrees within 2e−12 Eh and the job lists three pairs and terminates
normally, but neither the coupling table nor the pair values in the
property file appear. Adding shielding to the request leaves that outcome
unchanged. The comparison script checks both outputs. These runs give no
CASSCF DSO values to compare, including no evidence of zero DSO.

## Correlation potential in CI-ctPBE

For LiH, the two CI-ctPBE roots differ from ORCA 7.0.0 by −2671.73
and +2555.51 µEh. The corresponding differences in energy slopes
are +813.28 and −834.49 µEh/bohr. Rounding PBE and PW92 constants
alone changes the energies by only about 4 µEh.

The [controlled comparisons](M4_CI_CT_MCPDFT.md#which-potential-changes-the-comparison)
separate three possible changes to the linearized operator. Removing the
correlation part of the two-body operator alone increases the largest
energy difference to 5097 µEh. Suppressing the derivative with respect
to the pair ratio $R=4\Pi/n^2$ at fixed density and density-gradient
invariant also removes the chain-rule contribution to the density
potential. Only that intervention together with the printed coefficients
reduces both differences below 0.017 µEh and both slope differences
below 0.005 µEh/bohr. The same changes transfer to the ten levels in
the table below without fitting a coefficient.

Six nonnegative ensemble mixtures independently recover the three
singlet eigenvalues from derivatives of the ordinary nonlinear
functional to within 37 nEh. This supports keeping the full derivative.
The evidence identifies a possible missing term in the tested CI
potentials. It does not establish the executable's internal formula
or apply to the nonlinear ct energy, CI-ctLDA or other ORCA releases.
The [archive](../benchmarks/data/ct_mcpdft_ci_orca7.json) and
[reproduction commands](M4_CI_CT_MCPDFT.md#scope-and-reproduction)
include the alternative calculations.

## Sign of the doublet auxiliary pair denominator

[Five systems and 18 inputs](DLPNO_SOMO_SIGN.md) distinguish two
interpretations of the diagonal singly occupied pair in Eq. (104)
of [Saitow et al.](https://doi.org/10.1063/1.4981521). The printed
fractions of retained density for this pair and its singles agree
within 5.7e−13 with the removal-energy sign. The direct Fock-energy
sign gives differences up to 1.134e−4. The former prediction also
holds for Li···He and He···NH₂, chosen after the original comparison.
The physical occupied pairs share the same untruncated spin energies
under either choice. These data identify the effective denominator for
the measured fractions. They cannot establish how ORCA computes it or
which convention gives a better total energy.

## Open-shell DLPNO-CCSD with a positive PNO cutoff

For NH₂, planar CH₃ and O₂ (def2-SVP, all electrons), ORCA 7.0.0 stays 84 to 181 µEh below
canonical RI-CCSD when `TCutPNO` is reduced to 1e-11. Only exactly zero gives the canonical energy. The pair
density of a doubly and a singly occupied orbital omits the antisymmetric amplitudes, and the
UMP2 correction for the lost directions is larger than the loss in CCSD. The keyword `TScaleTCutPNO_SomoDomo 0`,
which the manual does not describe, removes the deviation. The energy printed as `E(CORR)(weak-pairs)`
contains this correction also when no pair is weak. In the same runs the (T) energy with zero cutoffs
differs from canonical RI-(T) by 2 to 9 µEh, for O₂ by 82 µEh, for an unknown reason.
See [M5_OPEN_DLPNO_AUDIT.md](M5_OPEN_DLPNO_AUDIT.md).

## AutoDeltaSCF pairs and repeated roots

For CO (HF, def2-SVP) ORCA 7.0.0 purifies two of the four π→π* states with a triplet of another configuration.
The squared overlap of that triplet with the spin-flipped mixed determinant is 0.24, against 0.99 for the
triplet found here, and the printed energy is 9.253 instead of 8.475 eV. With the ROHF scheme for
H₂CO it returns the state of 7→8 (2.974 eV) again for 6→8 and 5→8. No external value was
available for these two states. See [M3_AUTO_DELTA_SCF.md](M3_AUTO_DELTA_SCF.md).

## Saddle order in generalized mode following

ORCA 7.0.0 does not check the order of the solution. For H₂O 3→5 (HF, def2-SVP) the target was 1 and the result has
order 2. In ten HF jobs with a constrained start and no given order its estimate was too low every time. In
six it was 0 and the program stopped with an error. Some converged results have gradients up to 1e-4
with a tolerance of 2e-6. Printed Hessian eigenvalues are half of the second derivative. Give the order
in the input and examine the result. See [M3_DSCF_SADDLE_POINTS.md](M3_DSCF_SADDLE_POINTS.md).

## The MP2 guess printed during DLPNO-CCSD

In [24 water-dimer controls](DLPNO_MP2_GUESS_AUDIT.md) the
`Initial total L-MP2 energy` and the final `E(L-MP2) including corrections`
can differ by 627.412 µEh. At `TCutPairs` values of 37, 40 and 55 µEh
the difference is −75.975, −39.463 and 0 µEh respectively. The
converged strong and weak CCSD energies and the two dispersion
components are unchanged in these three runs.

The sum of specific weak-pair projections reconstructs the difference
within 0.149 nEh over the full series. The [per-pair records](../benchmarks/data/dlpno_guess_orca7.json)
locate a discrepancy in the intermediate MP2 summary. They supply no
basis for changing the converged CCSD, LED or HFLD energies.


## Empty fragment pair sets in DLPNO-MP2 gradients

In four ORCA 7.0.0 gradient calculations all fragment pairs were assigned
to the HF layer. The native output reports zero included pairs and zero
correlation for both (H₂)₃ and H₂O···H₂···He. It then reports a missing
`test.TLMP2_0.tmp.proc0` file during density construction and produces no
`.engrad`, even though the process returns zero. Both wildcard and explicit
pair lists give this result. The corresponding single points agree with
RHF, whose gradient is the zero-correlation limit. Leaving just one
fragment self-pair correlated restores gradients for both systems.

[Inputs and reproduction](DLPNO_FRAGMENT_GRADIENT.md#empty-pair-list-in-the-native-gradient)
include a check for normal termination and a nonempty gradient file.
For nonempty pair sets, the controls separate [response tolerances](DLPNO_FRAGMENT_GRADIENT.md#residual-from-the-response-solve)
from [population and density conventions](DLPNO_FRAGMENT_GRADIENT.md#separating-the-conventions).
Neither numerical effect explains an absent gradient file.

## NICS probes and the C-PCM cavity

For benzene with one H ghost at the center the ORCA 7.0.0 calculation
retains 698 surface points. A second ghost 1 Å out of plane gives 711.
Keeping both ghosts and their basis functions, reducing their
`AtomRadii` values to 0.01 restores 698. The largest difference
between ORCA and a coordinate-only probe for the **nuclear** shielding
components falls from 0.13419 to 0.00275 ppm with PBE0 and from
0.12253 to 0.00139 ppm with CAM-B3LYP. Changing only the small radii
from 0.01 to 0.0001 changes each shielding part by less than
0.000002 ppm. The zero-based atom indices are 12 and 13.

This control isolates the influence of probe spheres on the reaction
field. The default ghost and a probe without a sphere specify different
cavities. No implementation defect is inferred. See the
[inputs, tensors and reproduction steps](M3_NMR_CPCM.md#the-cavity-changes-when-nics-probes-have-radii)
and the [archive](../benchmarks/data/nmr_pcm_orca7.json).


## CAM-B3LYP magnetizability in C-PCM

The [magnetizability controls](M3_MAGNETIZABILITY.md#independent-finite-fields-and-native-results)
extend the vacuum translation test to C-PCM water. Compare the same
H₂O₂ geometry before and after a translation by (2, −3, 1.5) bohr.
All eight ORCA 7.0.0 jobs terminate normally. The two positions give
the same surface count, 302 at 110 points per sphere or 1323 at 590.
Isotropic orbital magnetizabilities are in atomic units.

| Method | Points per sphere | ORCA original | ORCA translated | Electrolites at both positions |
|---|---:|---:|---:|---:|
| PBE0 | 110 | −3.677168 | −3.677168 | −3.677169 |
| PBE0 | 590 | −3.677337 | −3.677337 | −3.677338 |
| CAM-B3LYP | 110 | −4.075156 | −6.106969 | −3.667207 |
| CAM-B3LYP | 590 | −4.075511 | −6.107380 | −3.667378 |

The CAM-B3LYP change of about 2.03 persists with a finer surface.
Electrolites changes by less than 4e-8 on the host. With the converged
density, charges and orbital response held fixed, replacing only the
explicit exchange curvature by full unscaled exchange reproduces the four
ORCA CAM-B3LYP tensors to 3.12e-5 per element. The replacement increases
the PBE0 maximum error from 1.36e-6 to 3.07. This is evidence for an
exchange scaling issue in these runs. It does not establish the internal
code path. An independent complex SCF with fully updated charges supports
the range-separated curvature in a four-hydrogen test.

```bash
python -m benchmarks.magnetizability_pcm --diagnose h2o2_pbe0 h2o2_pbe0_shift h2o2_camb3lyp h2o2_camb3lyp_shift
```

## Nuclear spin-rotation and rotational g in C-PCM

In [12 solution controls](M3_SPINROT_PCM.md#orca-700-controls) the
printed ORCA spin-rotation convention is $M=-C$. After sign conversion
the nuclear terms agree to 0.000493 kHz. For HO₂ UHF the largest
electronic discrepancy falls from 153.57 to 0.000504 kHz if the
shielding indices are exchanged before the contraction with inverse
inertia. Isotropic results alone would miss this. The independent
[finite angular velocity tests](M3_SPINROT_PCM.md#finite-angular-velocities)
support contracting the field index, keeping the nuclear moment first.
They agree within 7.12e−5 kHz and err by over 0.01 kHz in every case
after the index exchange.

The rotational $g$ reconstructed from ORCA's raw quadrupole and
magnetizability inherits the CAM-B3LYP translation dependence above.
Translating H₂O₂ changes $g_{zz}$ from 0.890359 to 2.935704 with a
quadrupole change below 1.18e−11 a.u. The maximum PBE0 change in $g$
is 2.78e−8. The [reproduction instructions](M3_SPINROT_PCM.md#reproduction)
distinguish the reconstructed tensor from direct native output.

## CIM threshold and pair energies in ORCA 7.0.0

The [CIM controls](M5_CIM.md#the-parameter-in-the-executable) record
44 RI-MP2 and 13 CC or DLPNO calculations with their inputs.
The [manual, section 3.12.9](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html#cluster-in-molecules-cim)
describes a differential-overlap cutoff of 0.001. The executable prints
5.500000 by default. At He₂ separations of 2.5, 3, 4.5 and 6 Å,
moving `CIMTHRESH` from 0.01 below the separation to 0.01 above it
consistently changes the subsystem count from two to one. This supports
a distance in Å for this specific path. It leaves the precise molecular
domain and virtual-space rules undetermined.

With `CIMTHRESH 0.001`, the RI-MP2 correlation energies of six waters and
octane differ by 11.131 and 65.804 mEh from full RI-MP2. In ORCA, omitting
the block restores the full-system energies in both cases to 1e−10 Eh.
The two [explicit domain choices](M5_CIM.md#two-explicit-domain-definitions)
in Electrolites keep the numerical distance and DOI arguments separate.

In six [CIM-DLPNO-MP2 controls](M5_CIM.md#cc-and-dlpno-on-two-waters)
the executable exited with status 2 and reported a missing subsystem file
and pair-energy matrix. Ordinary DLPNO-MP2 and both CIM-RI-MP2 and
CIM-DLPNO-CCSD(T) ran normally. These observations are specific to the
tested installation. The archive flags unsuccessful runs explicitly.

## Distant pairs in high-spin DLPNO-CCSD, HFLD and LED

The [40 spectator and 24 fragment calculations](DLPNO_DISTANT_AUDIT.md)
compare water and ammonia at 10 and 14 Å with the same pair removed
from the dipole prescreen by setting `TCutDOij=0`. A remote H atom at
+45, −45 or +80 Å changes the ORCA high-spin dipole term to 4.000002
or 3.999967 times its closed-shell value. With and without the atom,
the difference of the two screening shifts in the **total** energy
equals three times the bare dipole term to within 3e−12 Eh. A He
spectator leaves this difference near zero. Counting orientations alone
cannot explain the ratio. The origin of the extra weight is uncertain.

There is also evidence of omitted spatial pairs at the fragment level.
At 14 Å the RHF HFLD prescreen reports −0.061290 µEh but the final
dispersion is zero. Disabling the prescreen recovers −0.061943 µEh.
At 10 Å the corresponding CCSD weak LED dispersion is zero versus
−0.461290 µEh after disabling it. The [separate ledgers](DLPNO_DISTANT_AUDIT.md#separated-fragments)
retain the original results. They distinguish spatial dipole estimates
from strong-pair particle assignments. All six older HFLD controls
have empty distant lists, so this mechanism cannot explain their
strong-pair discrepancies.

## Step-size dependence in the NH₂ vibrational g tensor

In a symmetric NH₂ geometry the zero-point correction to the body-fixed
`g_yx` vanishes by reflection. With a fixed cubic field and ORCA 7.0.0
`Ori CenterOfSpinDens`, decreasing `PropDisp` from 0.1000 to 0.0125
raised the correction from 8.86114 to 74.74124 ppm. Changing only the
origin to `CenterOfNucCharge` kept it below 0.000027 ppm at all four
steps. These numbers come from unrounded displaced property files.

Taking the elementwise absolute value of the spin-density AO matrix in
an independent origin calculation reproduces the four corrections to
0.0007 ppm. An odd matrix element crossing zero then gives a term
proportional to the absolute displacement. Its second difference divided
by the squared step grows inversely with step size. Signed spin moments
remove that behavior. This is evidence for an origin artifact in this
example. It does not identify the internal ORCA algorithm. See the
[56-matrix reconstruction, controls and input generator](M3_VIBRATIONAL_AVERAGE.md#nh₂-g-tensor-and-magnetic-origin).
For `AvgProp Gtensor` the tested UHF run also needed explicit
`%eprnmr gtensor true end` to save the equilibrium property.

## Restricted and unrestricted CCSD(2)F12 for a closed shell

The native ORCA 7.0.0 Ne/cc-pVTZ-F12 reference has zero reported spin
contamination and the same HF energy on both paths. Conventional CCSD
correlations differ by only 1e−9 Eh, yet the fixed-amplitude F12/C
corrections are −0.024662149252 Eh on RHF and −0.025845329407 Eh on UHF.
The UHF minus RHF difference is −0.001183180155 Eh.

For twelve closed-shell comparisons (three systems, two bases and two
approximations), the difference agrees within 3e−9 Eh with an independent
opposite-spin quadratic contraction. Across twenty UHF comparisons, this
diagnostic predicts ORCA minus Electrolites to 1.53e−8 Eh. Adding the
same-spin counterpart leaves much larger errors for molecules and Ne.
This pattern indicates a difference in the fixed-amplitude models. The
outputs alone do not reveal the cause. The production energy preserves
the RHF limit. See the [inputs, term definition and spin-exchange
controls](M5_UCCSD_F12.md#native-orca-700-evidence).

## Doublet HFLD when a pair loses all PNOs

For the [water–OH and displaced OH controls](HFLD_NEV.md#zero-rank-and-all-weak-controls),
the signed weak-pair differences at occupation cutoffs of 7e−7, 1e−6
and 3.33e−7 (displaced) are −12.361967, −26.858861 and −6.914519 µEh.
An independent sum of the full projected atomic orbital UMP2 energies
of the empty pairs gives −12.361957, −26.858847 and −6.914534 µEh.
At 1e−6 the same difference survives removing the other screening
thresholds. The first native pass reports a loss of 26.8589 µEh while
the second shows zero. The counts of retained pairs also change.

In another control no CC pairs survive a 0.1 Eh pair-energy cutoff,
although none of the projected spaces is empty. The native result
prints zero dispersion. Electrolites retains the available UMP2
energy of −1771.123912 µEh. Both controls are consistent with losing
weak terms at the edge of the retained space. Neither identifies the
internal reason. The opt-in model preserves the complete weak term in
energies, atom shares and the interaction density.

## What enters the LED dispersion cube

The [native cube and density controls](M3_ADLD_DID.md) use the same systems
with and without triples. For both H₂O···H₂O and H₂O···OH the ORCA
7.0.0 TightPNO CCSD and CCSD(T) dispersion cubes are byte-identical
on 60³ points. Atomic dispersion energies do change. Scaling each
atomic contribution using the two atomic correlation energies reproduces
the changed values within 5.5e−20 Eh. In six calculations the overlap
trace of the exported `ded21` density agrees with the strong-pair
dispersion to 7e−18 Eh, even when the weak ledger is nonzero.

This evidence supports a different definition for the cube and the
atomic table. Use `weak=False` for the strong-only comparison and
`adld.local(driver, triples='scaled')` for atomic scaling. The default
density also distributes the weak ledger. The [spin-block QRO
control](HFLD_QRO.md) reduces the small-cutoff H₂O···OH relative
grid norm error from 3.02e−3 to 3.67e−5 on the reconstructed grid.
It leaves a 0.0615 TightPNO difference. The latter is unresolved.
The comparison does not establish an error in the native quantities.

## FIC-DDCI3 density requests in AutoCI

Four [CH₂ control inputs](M5_FIC_DDCI3.md#orca-density-discrepancy)
separate CI convergence from density availability in ORCA 7.0.0.
The FIC-DDCI3 energy calculation ends normally after 17 iterations.
Requesting an unrelaxed density, with or without natural orbitals,
reaches the same iteration count and then reports an unimplemented
1-RDM. Both processes return zero and omit the normal termination marker.
Changing the CI type to FIC-MRCI produces a readable density.

The benchmark requires normal termination for energies and checks the
two expected errors separately. Six DDCI3 state energies agree within
1.0e−10 Eh. Independent determinant and finite-field tests check the
DDCI3 density, since the failed outputs contain no usable reference.

## Vanishing PNO thresholds in doublet hyperfine calculations

In [NH₂ and planar CH₃ controls](DLPNO_HFC_ORCA7.md#additional-native-controls)
lowering the ORCA 7.0.0 PNO threshold from 1e−11 to 1e−14 leaves the
initial pair-energy deficit at 819.5087 and 577.9328 µEh. With
`TScalePNO_Core 0` these become 806.0526 and 563.7009 µEh. Restoring a
core pair space in an independent projection predicts 806.0509 and
563.7016 µEh. The projected model still misses the final energies
by −61.55 and −5.53 µEh after an MP2 correction. Its contact terms
also differ. The initial projection explains only part of the
final discrepancy. The [property driver](M5_DLPNO_HFC.md) implements
ordinary pair spaces and has no special HFC1 or HFC2 settings.

## Translating a COSMO-RS solute

In [two ORCA 7.0.0 controls](M6_COSMORS.md#controlled-differences),
translating the solute by (8, 6, −4) Å changed its computed solvation
free energy in water by −0.013933 kcal/mol for acetone and +0.004006
kcal/mol for methanol. The gas and conductor energies were stable within
1e−10 Eh. The area-weighted normal sum predicted the volume change before
the translated runs. Replacing only the volume in the original surface
file reproduced the shifted free energies to within 9.54e−7 kcal/mol.
The default volume integral here uses coordinates relative to the atomic
centroid. The file and laboratory-origin conventions remain available.

A separate acetone discrepancy with independently generated surfaces
dropped from 0.00930 to 0.0000122 kcal/mol on tightening the SCF in the
native single points. Refining only the grid gave 0.00929 kcal/mol.
This sensitivity does not account for the whole methanol discrepancy.
The same report also separates the ring count in the generated benzene
and THF inputs from its energetic contribution.

## Class A denominators in CASPT2-K

Re-solve CASCI on the inactive and active orbitals from 11 ORCA 7.0.0
checkpoints. For the 12 states, both packed coefficient spectra agree to
5.05e−7, and classes B through H agree within 6.3e−10 Eh on the diagonal.
For N₂ at 1.12 Å the class A one-body lower bound is +1.038466 Eh, while
the reported ITUV minimum is −756.4397 Eh. Ten reported values fall below
the [conditional bound](M5_CASPT2K.md#a-conditional-bound-on-class-a).
At 2.2 Å the N₂ coupled correction differs by −0.01865 Eh.

The bound assumes identical fitted operators, offsets, retained metric
and unshifted denominators. Agreement of the spectra alone cannot establish
these assumptions. The [checkpoint replay](../benchmarks/caspt2k_reference.py),
ordinary CASPT2 controls and determinant sums motivate keeping the
symmetrized Eq. 19 implementation.

### Active orbital order in the ITUV contraction

The [fixed-space permutation experiment](M5_CASPT2K_ITUV.md#native-permutation-experiment)
holds the CAS(4,4) orbitals fixed up to signs and permutations. In
ORCA 7.0.0 all 24 orderings give the same printed CAS energy and the same
ordinary CASPT2 correction. The CASPT2-K coupled correction spans
0.00744929 Eh for a distorted CH₂ triplet and 0.000085999 Eh for a
distorted CH₄ singlet. ORCA 6.1.1 reproduces the two endpoint orderings
in both methods within 2.2e−13 Eh. General orbital rotations could
change the regularization, but a signed permutation preserves the
packed-coordinate norm. Electrolites retains that invariance.

A [diagnostic contraction](M5_CASPT2K_ITUV.md#a-diagnostic-contraction)
changes the three-operator residual from the fitted attachment operator
to the removal operator, then copies the lower triangle in the input
(u,t,v) order. This generates an order dependence before projection.
The choice was fixed on the earlier checkpoints. It reproduces the
coupled corrections of the 48 new CASPT2-K permutations within
7.1e−9 Eh. It also replays the original twelve states within 4.56e−8 Eh.
This numerical evidence identifies a way to reproduce the outputs.
The native implementation is unknown. The production solver retains
the single attachment operator verified by direct determinant sums.

## Magnetic tensors in RI-MP2 and double-hybrid calculations

Three controls on ORCA 7.0.0 give different signatures.

- For [RI-MP2 at a common origin](M3_MP2_MAGNETIC.md#common-magnetic-origin-in-orca-700),
  the printed `STot` adds `SPSO` and `SDSO` in their stored orientations.
  On six NH₂ and H₂CO inputs the largest discrepancy drops from 27.30
  to 0.00049 ppm when only `SDSO` is transposed. Independent mixed energy
  derivatives and direct quadrature support the `[B,m]` orientation used
  here. A transpose leaves the isotropic trace unchanged.
- [GIAO shielding in double hybrids](M3_MP2_MAGNETIC_DH.md#translation-of-giao-shielding)
  changes by 0.190783 ppm after translating H₂CO with B2PLYP. The analytic
  response changes by 0.0000087 ppm. Halving the explicit derivative of
  the XC response gives 0.190817 ppm. This diagnostic explains several
  GGA results but leaves a residual for Pr²SCAN50. The implementation
  retains the full derivative selected by finite fields and translation.
- For [orbital HFC on NH₂](M3_MP2_MAGNETIC_DH.md#dependence-of-orbital-hfc-on-the-property-list),
  the nitrogen RSX-QIDH projection changes from 0.3360 to 0.3102 MHz on
  adding other magnetic properties. Four range-separated hybrids show
  this effect. The two global hybrids are stable. The archived axes and
  site permutations distinguish this from a rotation of the tensor.

These are observations on the archived inputs. The comparisons do not
identify which internal ORCA routine is responsible.

## Atom order and frame dependence in Brueckner triples

In the [water controls](M5_PCCSD.md#bccdt-and-invariance-to-atom-order-and-orientation)
a permutation of the two hydrogen lines changes the ORCA triples
correction from −0.031376706 to −0.023638322 Eh. The uncorrected
BCCD energy remains −76.237278711 Eh. Changing the ordering and
coordinate frame spans 0.032870835 Eh in the ORCA correction while
ordinary CCSD(T) gives −0.003078119 Eh throughout. The implemented
Brueckner correction is invariant within 1e−14 Eh. The two UHF
trials stop after printing the BCCD results with a BLAS dimension
error. The 53-input archive preserves these failures. Its tests
do not identify the internal contraction responsible.

## Parameter dependence of pCCSD for two electrons

In the [third-parameter scan](M5_PCCSD.md#third-parameter-and-the-cubic-singles-term)
the two-electron cancellation in H₂ makes the published result
independent of γ. The ORCA 7.0.0 value at −1 differs by 2.864e−5 Eh.
A diagnostic that also rescales the cubic singles term reproduces
the six H₂ and six LiH energies within 7e−10 Eh. Electrolites keeps
the published equations. These tests explicitly align the lithium
polarization exponent before comparing the amplitudes.

## Direct RPA gradients and dipoles on two quadrature grids

The [water grid comparison](M3_RPA_PCM.md#scf-and-response-grids) varies
the ORCA SCF and Z-vector quadratures independently. For vacuum PBE,
the analytic dipole along z exceeds the finite-field derivative by
1.64e−6 a.u. Raising only the Z-vector grid to `Z_GridXC 7` and
`Z_IntAccXC 8` leaves the energy unchanged and reduces this difference
to −6.66e−9. The same comparison in C-PCM and SMD gives residuals
below 3e−9 a.u.

For TPSS_W1 in SMD, the first hydrogen z gradient differs from the
slope of ORCA's own total energy by −1.48e−5 Eh/bohr. With both
grids tightened the difference is +8.44e−9. The oxygen check is also
sensitive to the step size of the CDS derivative. All six systems
with tighter settings agree with independent full gradients within
8.3e−8 Eh/bohr. The 30 original centers and 178 grid controls
support a quadrature explanation for these runs.

## Three-shell CI in the ligand-field utility

In four [Ni²⁺ 1s2p3d scans](M4_AILFT_THREE.md#orca-700-forward-ci-and-the-dd-monopole)
the printed `F0dd` changes while every printed CI energy stays fixed. In
the isolated monopole test, 1 eV should change the relative energies of
d⁸ and d¹⁰ by 17 eV. Other monopoles and all three transfer parameters
have observable effects. In the same executable the corresponding two-shell
2p3d test at 1 eV shifts the 55 roots by 28–36 eV.

Suppressing just this term in a diagnostic replay matches the 1,232
three-shell energies within 1.36e−9 eV. Electrolites retains the full term.
These ORCA jobs stopped at the later dipole step. This comparison only
covers the printed CI levels and leaves the internal cause open.

## Pressure and excited states

ORCA 7.0.0 rejected 36/36 TDA or full TD inputs with `%moist`
(including four using only C-PCM within MOIST). It also rejected 16/16
simple pressure keyword inputs and 12/12 with `LRCPCM 0`. These cover
single points and `EnGrad`. All failures identify `moist_input.cpp` line
1235, exit 55. All 14 corresponding SCF controls, 12 vacuum TD controls
and 12 ordinary `CPCM(water)` TD controls completed. This is a
driver limit. It supplies no reference for a high-pressure vertical
transition. See the [independent energy checks](M3_PRESSURE_TD.md#validation).

At HF/def2-SVP on the distorted water geometry the default
`CPCM(water)` run changes from optical response in a single point
to equilibrium in a gradient. The first excitation changes by
−0.001263114 Eh in TDA and −0.001368048 Eh in TDHF. With explicit
`LRCPCM 1` and the same `CPCMEq` in both inputs, all five roots
agree within 2e-8 Eh for either setting.

### Vacuum gradient convergence

For the same geometry, `ExtremeSCF NoSOSCF NoFrozenCore NoSym`,
compare the first-state analytical total gradient to 72 independent
single points of this executable (nine coordinates, ±0.0002 and
±0.0001 Å, two drivers, Richardson extrapolation). The table gives
maximum Cartesian errors in Eh/bohr. The first row uses the default
Z-vector settings. Every other row uses `Z_Tol 1e-12`.

| ETol | RTol | TDA | TDHF |
| ---: | ---: | ---: | ---: |
| 1e-11 | 1e-9 | 1.055e-6 | 8.30e-8 |
| 1e-11 | 1e-9 | 1.080e-6 | 1.09e-7 |
| 1e-11 | 1e-16 | 1.080e-6 | 5.42e-9 |
| 1e-16 | 1e-9 | 1.080e-6 | 1.09e-7 |
| 1e-14 | 1e-16 | 5.10e-8 | 5.42e-9 |

With only a density-independent pV term, subtracting the cavity gradient
from [pressure_td](M3_PRESSURE_TD.md) agrees with the same native energy
differences within 5e-9 Eh/bohr. For TDA, reconstruct A independently
using PySCF and `orca_2json` orbitals, then read the five vectors in
`calc.cis`. The first residual norm ‖Ax−ωx‖ is 1.383e-6 in the first
row and 1.005e-7 in the last. In the first row the largest **squared**
norm is 1.558e-11, consistent with the printed “Maximum residual norm”
of 1.6e-11. Thus a small reported value alone can be misleading when
selecting tolerances for derivatives. No identical residual convention
is assumed for TDHF. The results support sensitivity to convergence
and give no evidence here for a wrong derivative formula. Setting
both thresholds to 1e-16 led to explicit TDA nonconvergence even
though the process exited with status zero.

Reproduce with `ORCA_PATH` pointing at the 7.0.0 installation and a
new scratch directory. Omit `--execute` to audit existing outputs.

```sh
python -m benchmarks.pressure_td_orca "$SCRATCH/new-td-pressure" --execute --write records.json
```

The [driver](../benchmarks/pressure_td_orca.py) regenerates exact decks
and checks their hashes, terminations, state labels and orbital layout
against the [216 compact records](../benchmarks/data/pressure_td_orca7.json).

## Solvent energy shifts after disabling LR-C-PCM

The [ORCA 7 manual, section 5.7.7](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html#including-solvation-effects-via-lr-cpcm-theory)
describes `LRCPCM 0` as disabling C-PCM at the TD-DFT stage. In
7.0.0 this switch suppressed the LR kernel in conventional H₂S
TDA and TD-DFT, yet both methods still applied a difference-density
correction to their excitation energies.

The [reproduction inputs and output checks](M6_STDA.md#orca-700-solvent-controls)
use PBE0/def2-SVP, conventional integrals, 110 surface directions per
atom and static dielectric 80.151. With `LRCPCM 0` the unshifted first
roots stayed at 0.262570944428 and 0.261849814332 Eh. The five response
vectors in each sector stayed fixed. Raising the refractive index from
1 to 1.3328 changed the reported first excitation from 7.144919 to
6.921133 eV in TDA and from 7.125296 to 6.876330 eV in TD-DFT.
`CPCMEq true` changed the corresponding values to 6.639271 and
6.562752 eV. The printed shift label changed from fast to slow.

`python -m benchmarks.stda_solvent --shifts` evaluates the surface
polarization energy of the unrelaxed difference density. The maximum
error against 20 fast and 10 slow shifts from the property files is
2.27e−12 Eh. We interpret this as a limitation of the wording of the
switch. No additional shift appeared in the matched simplified runs.
The `stda` orbital option does not add one.

## Unequal occupied starts in unrestricted doubles

The [NH₂ window scan](M3_TD_WINDOWS.md#validation) holds the UHF
reference, virtual bounds and occupied upper bounds fixed. Changing the
two zero-based lower occupied bounds independently from 0 to 3 gives
16 successful DCorr 0 jobs. With DCorr 4 all four equal-start cases
finish and all twelve unequal-start cases stop at
`Doing v(i,a)*T(i,a) terms (RI)`. The printed windows match the input.
Changing four other bounds in a separate 32-job test gives the same
split by starting indices. The three primary unequal-start cases
also stop there, including B2PLYP TDA and full TDDFT.

The [reference records](../benchmarks/data/td_windows_orca7.json)
identify the missing values explicitly. For the nine primary roots
with no ORCA doubles output, explicit determinant matrix elements give
the same four components as the RI implementation within 2e−16 Eh across the two runs.
This verifies the selected equations independently. The aborted ORCA
runs provide no numerical value to compare and do not establish
whether the index restriction is intentional.

## Open-shell full response with DoTrans

In ORCA 7.0.0, `DoTrans All` and `DoTrans true` with `IRoot 1`
failed in 24 of 24 full-response jobs on NH₂ and CH₂ (UHF, PBE or
PBE0, def2-SVP). All reached the RPA transition-density step. The
error at `orca_cis/cis_uv.cpp` line 705 restricts the requested
excited-to-excited transition densities to RHF. The CIS module
reported error termination and the parent returned status zero.
For each of the six references, the same five energies appeared
to printed precision with or without `DoTrans` and with or without
the additional optical expansion. All 12 full-response jobs without
`DoTrans` and 12 TDA jobs with `DoTrans All` completed normally.
Only TDA supplied excited-to-excited intensities in this comparison.

See the [58 input and grid checks](M3_UTD_ESA.md) and
[archived records](../benchmarks/data/utd_esa_orca7.json).
Check module completion and the requested table before consuming an
intensity. A printed energy or a zero process status is insufficient.
The unrestricted quadratic intensities are checked independently.

## Higher triplet gradients in full TDHF and TDDFT

For asymmetric water in vacuum, ORCA gives −0.073204652 Eh/bohr for
the T₂ oxygen y gradient. Its own two-step extrapolated energy derivative
is −0.087580656. A [separate RHF integral reconstruction](M3_TRIPLET_VACUUM_REFERENCE.md)
gives −0.087580640. The same discrepancy occurs in H₂S and survives adding
LR-C-PCM. The vacuum comparison eliminates the cavity as a necessary cause.
Tracking the occupied and virtual subspaces across displacements keeps
the states distinct. The first triplet and TDA controls agree on the
tested water axis within 2.82e−7 Eh/bohr.

The [archived displacements and hypothesis tests](M3_TRIPLET_CPCM_ORCA.md)
include a prediction for T₄ made from the amplitudes of an earlier T₂
calculation. In a full-response record the excitation energy occurs twice,
once each for X+Y and X−Y. Substituting the energy at one-based index
`ceil(k/2)` for that of state `k` in the overlap derivative predicts the
observed signed errors for the T₄ vectors in water (vacuum and C-PCM)
and H₂S (vacuum) to within 2.73e−7 Eh/bohr. Using the previous state
instead leaves 0.00789 to 0.0221 Eh/bohr. For water PBE0/C-PCM the two
tested y components agree with the repeated-energy prediction within
5.81e−6 Eh/bohr. The results support a numerical hypothesis for these
inputs. Which quantity the program uses internally remains unknown.

Run `python -m benchmarks.triplet_cpcm_orca` and
`python -m benchmarks.triplet_vacuum_reference --full` from the source
tree. [Electrolites gradients](M3_TRIPLET_CPCM.md) use the energy of
the requested state throughout. An independent control in the same guide
isolates the response of a spin-cancelled transition charge in
GPU4PySCF 1.8.1.

## EOM-CCSD singlet roots and paired optical strengths

On H₄²⁺ the EE singles and doubles span the entire excited problem.
For 6-31G, changing only the requested AUTOCI root count from one to
two or three adds one or two zero energies ahead of 16.865661 eV.
The full-CI energies start at 16.865663, 23.393205 and 27.098303 eV.
Both sides report convergence, with reference amplitudes up to 4.19×10⁵⁹.
A separate neutral H₄ launch returned status zero after the program
reported a diagonalization failure. Inspect the amplitudes and the
program termination as well as the exit status.

The [OPS documentation](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/ops.html#notes)
limits EOM-CCSD to length electric dipoles. The extra tables printed
on request show two distinct effects on this example. AUTOCI gives
zero velocity and CD even for optically bright lines. With exact left
states, MDCI gives the correct velocity CD but the full-wavelength
left-right table divided by full CI is 0.499965–0.500034 over six
lines in two bases. Separate left and right tables, a mirror geometry,
CIS and numerical integration localize the factor to the paired
output in this test. See the [evidence](M3_EOM_OPS.md#orca-700-diagnostics)
and [19 input and output records](../benchmarks/data/eom_ops_orca7.json).
Electrolites retains the independently checked product normalization.

## Left and right ADC(2) rotatory strengths

The [ORCA OPS notes](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/ops.html#notes)
limit the documented ADC2 output to length dipoles. On H₂O₂/cc-pVDZ
with explicit velocity and full semiclassical requests, ORCA 7.0.0
produces both tables. On the first line, the velocity and unexpanded
rotatory strengths in units of 10⁻⁴⁰ cgs are −17.86341 and −17.86369
for RIGHT, −19.85461 and −19.85491 for LEFT, and **−18.83587 and
−9.50036** for LEFT-RIGHT. Reflection reverses the signs. Increasing
the root count from three to six leaves the mixed pair at −18.83776
and −9.50129. Even with `DoLeft true` the program labels the left
states approximate.

The [same-input CIS check and five ORCA runs](M3_ADC_OPS.md#orca-700-comparison)
isolate the large long-wavelength difference to the mixed ADC table
among these controls. Its origin is unknown. Electrolites uses a
Hermitian intermediate-state representation for ADC(2). Its results
do not establish the values of individual EOM-like left or right moments.

## UKS double-hybrid excited-state derivatives and radial grids

For the third full TD root of NH₂ with WB2PLYP, hold the ORCA 7.0.0
response grid at 99,469 points and change only the SCF radial accuracy
from `IntAcc 7` to 8 to 9. Against the same level-5 analytic derivative
the signed discrepancy in the permanent z dipole changes from
+6.32e-5 to +1.54e-3 to −8.34e-4 ea₀. At 8 the hybrid excitation
contributes +1.60e-3 and the doubles correction +1.02e-5 ea₀.
The deviation is nonmonotone and dominated by the parent excitation.
Independently reoptimized field displacements in Electrolites agree
with its analytic value within 5.54e-9 ea₀.
This comparison demonstrates sensitivity to quadrature and solver
settings in numerical slopes. It cannot isolate a defect in either
program's doubles equations. See the [step, radial and solver
controls](M3_UDH_TD_GRAD.md#largest-lc-difference).

## Doubles shifts and the second-order velocity table

In [59 pairs of native calculations](M3_DH_TD_STRENGTH.md#paired-orca-700-spectra)
covering 322 roots, the change in the ORCA 7.0.0 dipole oscillator
strengths is consistent with changing the energy while keeping the
parent moments fixed. The maximum residual was 9.22e-10 across the two
gauges. Root reordering occurs in 18 pairs, so the comparison tracks
the original state number.

The column headed “Origin Independent, Velocity” in the *second-order*
tables has a separate issue. In planar formaldehyde, for the third
singlet, shifting the origin along z by 0.6 Å changed the corrected
value from 0.00973265766829 to 0.00973280221915. Either pure transverse
shift of the same size changed it by less than 4e-13. Dipole and plane
wave columns remained stable. The Electrolites second-order velocity
value was 0.00973269790860 throughout. The [24 origin and rotation
controls](M3_DH_TD_STRENGTH.md#second-order-velocity-table) include
an empirical fit to the signed increments and a separate test set.
The internal cause remains open. Production moments use the tensor
contractions without an axis-specific term.

## CIS(D) energy slopes and the parent eigenvector threshold

In the [water and formaldehyde controls](M3_CIS_D_GRAD.md#why-the-davidson-settings-matter),
finite differences of ORCA 7.0.0 energies at `RTol 1e-10` and
`ETol 1e-12` differ from the matched analytic derivatives by up
to 1.07e−4 Eh/bohr and 1.07e−3 e bohr. Tightening both tolerances
to 1e−16 and 1e−15 reduces these maxima to 7.50e−8 and 7.34e−7.
At one formaldehyde center, the reconstructed residual norm of
9.984e−6 has square 9.968e−11, consistent with the reported
1.00e−10. Reusing the exported orbitals and CIS vectors recovers
432 corrected excitations within 6.55e−11 Eh. Replacing only the
CIS vectors by the exact eigenvectors explains the large change
in slopes. Check the measured residual as well as the actual stopping
criterion before using a doubles-corrected energy as a derivative
reference.

## ADC(2) targeting of core orbitals

The [ORCA 7 ADC manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
limits core targeting. On H₂O/cc-pVDZ the undocumented use of
`DoCore true DoCVS true CoreOrb[0]=0,0` in a 7.0.0 ADC2 calculation
yielded repeated valence pairs at 10.699 and 12.807 eV. Adding
`FollowCIS true` led to an SVD compression error in
`mdci_rhf_adc.cpp` line 2166, with return code zero. In the
documented STEOM-CCSD control the first core state is at 538.642 eV
and its main excitation removes an electron from orbital 0. See
the [decks, termination checks and STEOM warnings](M3_ADC_CORE_VALENCE.md#orca-700-targeting-diagnostic).
These unsupported ADC2 inputs cannot validate CVS spectra.

With `DoTriplet true` and the same three selectors, the four ADC2
electric lines still carry singlet labels. All have strengths above
0.07. Their leading holes start at orbital 3. STEOM-CCSD with a
triplet block gives 537.987 eV, $\langle S^2\rangle=2$ and orbital
0 as the leading hole. A separate triplet CVS-ADC(2) calculation
gives 537.177800 eV with agreement to adcc within $10^{-9}$ eV.
[Five original jobs and the spin diagnostics](M3_RADC_TRIPLET_CVS.md#orca-700-core-and-spin-targeting)
separate an unsupported request from a comparison of matching methods.

## ADC(2) slopes at the NH₃ double degeneracy

For the [six-singlet comparison](M3_ADC_DEGENERATE.md#six-singlet-nh₃-comparison-with-orca-700)
the maximum discrepancy in either of the two first-order slopes,
using excitation or total energies, is 1.15e-6 Eh/bohr versus
ORCA 7.0.0 and 1.58e-10 versus adcc. The independently reconstructed
[ordered-product diagnostic](M1_ADC_RI_CONTROL.md#ordered-product-test)
reduces the first discrepancy below 9.67e-8. The result is consistent
with the same sensitivity as in the nondegenerate RI controls.
The production matrix remains Hermitian.

## Triplet targeting and missing low roots in ADC(2)

The [ORCA 7 STEOM documentation](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/steom.html)
defines `DoTriplet` in that context. The [ADC2 section](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
does not establish the same option for ADC2. Our
[45-deck audit](../benchmarks/radc_triplet_orca.py) finds that ORCA
7.0.0 accepts `%mdci DoTriplet true` for closed-shell ADC2. The
observed absorption lines were all labelled `0-1A -> n-1A`, including
with `DoLeft true`. For the matching STEOM controls on water and
formaldehyde the same switch adds a triplet block with $⟨S^2⟩=2$.
Water probes of `DoSinglet false`, `Triplets true` and `Mult 3` in
that ADC2 block stopped in parsing (exit code 11).

For H₂/cc-pVDZ the first ADC2 gap with the flag was 0.514996 Eh,
with length oscillator strength 0.555405468. The independent adcc
singlet is 0.51499446 Eh. The first spin-projected triplet is
0.38878372 Eh and electric-dipole forbidden. For water the corresponding
numbers are 0.307088 Eh, 0.029557665, 0.30708717 Eh and 0.28258028 Eh.
The [projected triplets](M3_RADC_TRIPLET.md) agreed with adcc across
28 cc-pVDZ/RI roots within 3.06e-15 Eh on common integrals.

Formaldehyde also shows a root-window effect in the native ADC2 output.
In hartree, with the same geometry and integral settings throughout,

| `NRoots` | Default | `DoTriplet true` |
| ---: | --- | --- |
| 2 | 0.148410, 0.344366 | 0.148410, 0.356225 |
| 3 | 0.148410, 0.344366, 0.356225 | 0.148410, 0.290306, 0.356225 |
| 4, 6, 8, 10, 12 (first four) | 0.148410, 0.290306, 0.344366, 0.356225 | same four |

Using the fitted PySCF integrals, adcc finds singlets at 0.14840969,
0.29030623, 0.34436400 and 0.35619026 Eh. An independent Schur inertia
calculation counts 0, 1, 2, 3 and 4 singlets below 0.10, 0.20, 0.30,
0.35 and 0.36 Eh. The first triplets are 0.12800242, 0.22546058 and
0.27375085 Eh. These controls support missed low **singlets** in the
short native windows. The precise initialization of ORCA's iterative
solve is unknown. The data do not establish a documented ADC2 triplet
option or explain every last-digit difference between integral fits.

The [native outputs reduced to numbers and input hashes](../benchmarks/data/radc_triplet_orca7.json)
and [spin controls](../benchmarks/data/radc_triplet_adcc.json) are
reproducible with the commands in the [method note](M3_RADC_TRIPLET.md).

## ADC(2) energies and charged-state completion

For RHF water, cc-pVDZ and cc-pVDZ/C, see the [inputs, solver
variants and independent controls](M1_ADC_DF.md#orca-700-comparison).
ORCA 7.0.0 completes the neutral ADC(2) calculation. The third
all-electron singlet is 0.384973 Eh at tight settings, compared with
0.384963537 Eh for the fitted GPU calculation. This discrepancy exceeds
the six-decimal print rounding and persists with four changes to the
solver. The property file gives 0.384973046899 Eh. Two independent
Hermitian CPU implementations agree to 3.9e−14 Eh on 18 roots spanning
six auxiliary bases. The [ordered product test](M1_ADC_RI_CONTROL.md)
predicts all six sets of ORCA energies within 4.44e−9 Eh and another
eight geometries within 1.88e−8 Eh after matching the Li orbital basis.
Replacing the average of two denominators in one singles contribution by
its row-side term also reproduces four two-electron double/single
amplitude ratios within 5.64e−7. This evidence distinguishes a matrix
from its transpose but cannot identify an internal implementation.
Electrolites keeps the Hermitian ADC(2) equations.

For He with three primitive s functions and exact product fits, all
18 two-root probes report a BLAS dimension error in MDCI with **status
zero**. One-root runs complete. See the [input and status
audit](../benchmarks/adc_ri_orca.py) for the solver controls.

Eight IP-ADC2 and EA-ADC2 jobs printed converged right-hand roots and
then terminated in MDCI with exit code 11. The [reproduction
script](../benchmarks/adc_df_orca.py) reports completion separately from
printed roots. These jobs do not validate energies or properties.
The comparison uses the intermediate-state representation for our
moments. The [ORCA manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
describes EOM-like transition moments.

## EOM-CCSD(2) root convergence on water

At a fixed strict SCF tolerance, the RHF ionization energy calculation
with three roots gave a total state energy differing from the independent
solution by 6.76e−7 Eh. The difference fell to 2.27e−8 Eh with
`CheckEachRoot false` and 7.32e−10 Eh after requesting six roots with the same switch.
The IP optimization actually used five roots, limited by the occupied space.
The [150 native calculations](M3_EOM_CCSD2_GRAD.md#orca-700-convergence-controls)
include signed slopes from three displacement sizes. With both controls
the largest difference between energy slopes and analytic derivatives
in the EE, IP and EA sectors was 2.81e−9 Eh/bohr. A separate request for
`DTol 1e-14` generated a warning resetting the tolerance and reproduced
the looser results. This measures sensitivity to convergence settings
for one system. It does not establish an error in the EOM equations.

## Splitting two spatially degenerate NH₃ roots in RHF EOM-CCSD(2)

The [24 displaced energies](M3_EOM_CCSD2_DEGENERATE.md#orca-700-displacement-check)
resolve two roots in each of EE, IP and EA using separate ORCA runs for each
state. Match opposite displacement signs by branch before taking differences.
The largest extrapolated slope difference is −7.91e−7 Eh/bohr for EA.
Taking the same difference of the ORCA and independent right-eigenvalue
offsets accounts for −7.912e−7 Eh/bohr. Using the independent eigenvalues
leaves less than 6e−10 Eh/bohr in every branch. The single-point offsets
do not distinguish solver tolerances from integral or method differences.

## Electron attachment to N₂ in RHF EOM-CCSD(2)

A difference in root numbering is distinguishable from an error in a
computed eigenvalue. The [N₂ controls](M3_EOM_CCSD2_LEFT.md#nitrogen-root-assignment)
use STO-3G, two frozen occupied orbitals and stable RHF references at
1.00 and 1.05 Å. With six or ten roots requested ORCA reports three.
The third energies, 1.067378 and 1.032017 Eh, agree with the **fifteenth**
eigenvalues of the full 48-dimensional problem to within 4.2e−7 Eh.
Their one-particle weights also match. The weights of states 3–14
are below 1e−26. A search restricted to the one-particle sector can
miss this subspace even with excellent residuals on the returned states.
The exact choice of trial vectors or selection criteria in ORCA is unknown.

The earlier Electrolites right-only routine returned the fifth eigenvalue
as the third in the same tests. Both modes now include independent trials
in the satellite sector. Use `python -m benchmarks.eom_ccsd2_left_nitrogen`
to check requested root counts, residuals and rotations within degenerate
orbital spaces against the explicit matrix.

## Core PNO-ROCIS

**Assessment.** The printed PNO populations in ORCA 7.0.0 and the
scale in the paper differ by a factor of 500 under the definitions
below. This affects the meaning of a numerical cutoff. The difference
in retained rank on CuF₂ can be reproduced by changing the orientation
of the orbitals. Neither observation identifies an internal code defect.

### Population scale and selection

[Maganas, DeBeer and Neese, J. Phys. Chem. A 122, 1215–1227 (2018)](https://doi.org/10.1021/acs.jpca.7b10880)
give $a_\mathrm{core}=10^3$ on p. 1217. In Eqs. 9–11 one amplitude
is scaled and the other is unscaled. For real symmetric amplitudes
the factor multiplying $\sum_i T^{ii}(T^{ii})^\mathsf{T}$ is
$2a_\mathrm{core}/N_\mathrm{core}$. Separate four-index AO-to-MO
transforms give the following largest eigenvalues for ROHF/def2-SVP.
The raw column precedes both scaling and averaging.

| Control | Cores | Raw | Paper | $4/N_\mathrm{core}$ | ORCA print |
|---|---:|---:|---:|---:|---:|
| `pilot/nh2-0-0` | 1 | 8.797096e−6 | 1.759419e−2 | 3.518838e−5 | 3.519e−5 |
| `pilot/ph2-0-0` | 5 | 3.974755e−5 | 1.589902e−2 | 3.179804e−5 | 3.180e−5 |

Thus `scale=2` reproduces the observed normalization. This estimates
an effective scale from the output. Other normalizations inside the
executable could give the same numbers. With all other choices fixed,
`scale=1000, cutoff=5.e-9` retains the same space as
`scale=2, cutoff=1.e-11`. In 41 decks with `DoPNO true` and no
`TCutPNO`, ORCA reported $10^{-16}$ in all 41. Specify the cutoff
explicitly. The [manual, §5.8.2](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/rocis.html)
discusses $10^{-11}$ for practical calculations.

In `survey/hco-0` and `survey/hco-1`, `XASElems` 0 and 1 select the
C and O 1s energies (−11.350146 and −20.608838 Hartree). HCO lists
C, O and H in that order. The cases `hco-8` and `hco-n` (omitted)
also print the O energy, the donor in that window. Use zero-based
atom indices. Electrolites rejects missing or out-of-range selections.
In `survey/nh2-short-7`, `OrbWin = 0,0,0,10` still yields an ORCA
preselection window of 5–23. Electrolites first limits the input
virtual span, which would give 5–10.

### Fock choices

For ROKS, keep the reference spin-average diagonal on the absorber.
On `survey/nh2-pbe-0` changing just the virtual denominators from KS
to the diagonal of the unscaled HF Fock on the **same** KS orbitals
reduced the maximum relative population discrepancy from 0.05213 to
0.000321. Recanonicalizing this retained space with KS or HF gave
maximum gap differences of $9.12\times10^{-4}$ and $2.69\times10^{-6}$
Hartree, respectively. On `survey/ch2-b3-0` the corresponding
population errors were 0.04979 and 0.000437, and the gap differences
were $4.95\times10^{-4}$ and $2.41\times10^{-7}$ Hartree. These
controls use a level-4 PySCF grid. Replacing the HF diagonal by its
eigenvalues would rotate the input virtual orbitals before building
the density. The [DFT/ROCIS diagonal](#high-spin-dftrocis) depends
on the orbital convention even at full rank.

### Orbital orientation and threshold crossings

All three independent rank mismatches are CuF₂/def2-SVP at
$10^{-11}$ (`edgeset/cuf2-K-11`, `edgeset/cuf2-L-11` and
`basis1/cuf2-hf-11`). The diagonal-pair sum omits cross pairs and
can change under rotations within degenerate closed shells. To test
this, take the orthogonal polar factor of the overlap with the
exported reference within each indicated block. The rotation leaves
the PySCF determinant density unchanged. The table uses the K window.
The single-pair rows give the range over three separate SCF solves.
The partner shell retains its arbitrary degenerate orientation.

| Orbitals aligned | 28th population | Rank | Max gap difference, Hartree |
|---|---:|---:|---:|
| Virtuals only | 9.981398e−12 | 27 | 1.006e−3 |
| Cu 2p pair, MOs 3 and 4 | (1.0173–1.1504)e−11 | 28 | 1.216e−6 |
| Cu 3p pair, MOs 9 and 10 | (1.0038–1.1436)e−11 | 28 | 1.216e−6 |
| All doubly occupied | 1.042065e−11 | 28 | 1.216e−6 |
| Imported reference | 1.042065e−11 | 28 | 3.184e−7 |
| ORCA print | 1.042e−11 | 28 | — |

For `survey/no2-2`, aligning the two O cores alone reduces the maximum
gap difference from $8.62\times10^{-4}$ to $5.23\times10^{-5}$ Hartree.
Importing all orbitals brings it below $4\times10^{-8}$ Hartree. For
symmetric N₂⁺, `survey/n2-0` and `survey/n2-1` report different energies
(−16.193281 and −16.190843 Hartree) and largest populations
($1.818\times10^{-5}$ and $1.910\times10^{-5}$). Choosing canonical
MO 0 and 1, respectively, reproduces the observations. This does
not establish a unique atom assignment. Use explicit MOs for replay
or choose the [projected local cores](M3_ROCIS_PNO.md) deliberately.

The [replay](../benchmarks/rocis_pno_replay.py) uses 13 exported SCF
orbital sets, with the [same basis conversion](../benchmarks/rocis_dft_replay.py)
as the DFT controls. All 13 ranks match. The largest discrepancies
over S and S+1 are $3.30\times10^{-7}$ Hartree in gaps and 0.000451
relative in printed populations. The maximum orbital residual is
$3.58\times10^{-6}$ with a diagnostic limit of $10^{-5}$. The default
stationarity check remains $10^{-6}$. Ten isolated Cu²⁺ controls
lacked a converged independent reference. Two Cu²⁺ imports check
the post-SCF path only. A symmetry-constrained alternative differs
by about 0.0203 Hartree for the L window even without PNOs.

[The benchmark inventory and truncation tests](M3_ROCIS_PNO.md#validation)
separate these comparisons from the error relative to the full space.

## Virtual rotation in DFT/ROCIS

**Observation.** ORCA 7.0.0 can shift DFT/ROCIS peaks on enabling
`DoPNO` even when it retains **every** virtual orbital. For
`sweep1/nh2-b3-{full,0}` in the [input and result archive](../benchmarks/data/rocis_pno_orca7.json),
the only input additions are `DoPNO true` and `XASElems 0`. Both runs
give the same B3LYP/def2-SVP ROKS energy of −55.7954146503281 Hartree,
the same doublet and quartet dimensions (40 and 19), and use the same
high-spin coefficients (0.18, 0.20, 0.40). The PNO run reports
recanonicalization, a cutoff of $10^{-16}$ and 19 virtuals before and
after selection. The fifth excited doublet gap changes from 14.41286058
to 14.42466133 Hartree, a shift of 0.321115 eV. In the matching ROHF
pair the gap stays at 15.33471759 Hartree.

The following are maximum absolute changes over the first eight
reference-spin gaps in each pair. The column headed *Rebuilt* uses
independent PySCF references with the HF virtual Fock on the KS
orbitals. The last column restricts the original DFT/ROCIS matrix
to exactly the same rotated subspace. All shifts are in eV.

| B3LYP control in `sweep1` | Virtuals retained | ORCA | Rebuilt | Projected |
|---|---:|---:|---:|---:|
| BH₂ | 20/20 | 0.465714 | 0.465714 | <1e-11 |
| CH₂ | 19/19 | 0.312761 | 0.312761 | <1e-11 |
| H₂O⁺ | 19/19 | 0.485646 | 0.485644 | <1e-11 |
| HCO, one donor | 25/25 | 0.374737 | 0.374736 | <1e-11 |
| HCO, two donors | 25/25 | 0.374737 | 0.374736 | <1e-11 |
| NH₂ | 19/19 | 0.321115 | 0.321113 | <1e-11 |
| PH₂ | 19/19 | 0.165907 | 0.165906 | <1e-11 |

Six matching ROHF controls retain all virtuals and have zero change
at the printed precision. ROHF H₂O⁺ drops one of 19 virtuals even at
$10^{-16}$. Explicit projection explains its 1.48451 eV change.
Check the observed rank before interpreting a small cutoff as full rank.

**Interpretation.** Extracting a diagonal and rotating a matrix do
not generally commute. The unequal scaling of diagonal and off-diagonal
terms makes rebuilding on recanonicalized virtuals a different operator
even at full rank. The independent reconstruction accounts for the
shifts without any lost virtuals. This supports a model convention as
the cause. It does not establish an eigensolver defect or which choice
predicts experimental peaks better. The default retains the observed
behavior. See [compact projection and state overlaps](M3_ROCIS_PROJECTION.md)
for an opt-in restriction of the parent model and reproduction commands.

### Fixed reference and exported virtuals

The largest disagreement in the independent shift comparison was
0.000624 eV in `basis1/ch2-b3-0`. ORCA printed a last retained
occupation of $1.062\times10^{-16}$ at a cutoff of $10^{-16}$.
Equal ranks do not imply identical subspaces. To isolate this effect,
use ORCA's original SCF orbitals for both calculations, then substitute
the actual recanonicalized virtuals for the recomputed PNOs. The errors
below are now maximum **gap** differences from ORCA, in Hartree, over
eight reference-spin excitations at def2-TZVP. The distance is the
Frobenius norm of the two virtual projectors' difference.

| Control | Rank | Distance | Recomputed PNOs | Exported virtuals |
|---|---:|---:|---:|---:|
| CH₂ B3LYP | 37/38 | 4.33e-4 | 3.81e-5 | 4.32e-8 |
| CH₂ ROHF | 36/38 | 4.93e-4 | 2.36e-5 | 8.63e-9 |
| NH₂ B3LYP | 35/38 | 4.24e-3 | 1.37e-5 | 1.13e-6 |
| NH₂ ROHF | 35/38 | 1.34e-3 | 2.10e-5 | 7.14e-9 |
| HCO B3LYP | 60/60 | 2.65e-14 | 8.36e-6 | 8.36e-6 |

For the four truncated controls, using the exported virtuals removes
most of the disagreement. This test does not identify the numerical
source of the subspace changes. For HCO the residual survives the
substitution and remains unexplained. No orbital or energy correction
from these tests is applied to the default solver.

The [paired export diagnostic](../benchmarks/rocis_projection.py)
uses the two NH₂ `sweep1` controls and eight def2-TZVP `basis1`
controls ending in `-0`. Run `orca_2mkl calc -molden` and
`orca_2mkl calc.rocispno -molden` beside the matching inputs, outputs
and GBW files, then `python -m benchmarks.rocis_projection --orbitals new-inputs`.
Solve for the retained virtual columns in the original MO basis.
Check occupied contamination and orthonormality before polar
orthogonalization. The PNO file can reorder occupied columns and zero
discarded columns. All occupations and occupied orbitals come from the
original reference. The diagnostic allows an orbital residual of
$10^{-5}$ on imported orbitals. The production limit stays at $10^{-6}$.

## Triplet to singlet ROCIS coupling

**Assessment.** In ORCA 7.0.0 high-spin ROCIS, the change in the
squared spin-orbit coupling (SOC) on adding virtual acceptors is
**one third** of the exact value for a triplet reference, and 0.45 to
0.70 of it for three to five open shells. The sum rule uses only printed
ORCA spectra. It occurs with the one-electron operator as well as SOMF,
with identical exported orbitals and zero printed CI residuals. For
triplets the cause is the [sign error in the published spin
function](#published-lower-spin-diagonals). More open shells
show [a second factor](#origin-of-the-missing-coupling). Together the
two reproduce the levels without a fitted parameter.

### A check using only ORCA spectra

The [inputs and observations](../benchmarks/data/rocis_root_scan_orca7.json)
include 64 `identity` runs at fixed triplet VO⁺ and VF₃ geometries.
Use `python -m benchmarks.rocis_root_scan --donors` to reproduce the
numbers without running either electronic structure code. In both
molecules, $s=2S=2$. We selected all three V 2p donors together and
then each donor separately. There are two singly occupied acceptors
and $v$ extra virtuals. Each run uses all roots, `DoGenROCIS false`
and DFT/ROCIS coefficients $(0.18,0.20,0)$ to remove off-diagonal
spin-free couplings. We toggle only `DoLowerMult` within each pair.
For $d$ donors the triplet, quintet and singlet counts are
$1+d(2+5v)$, $dv$ and $d(2+v)$ respectively when all sectors are on.
The quintet sector is empty for $v=0$.

Write $e$ for the spin-free energies, repeating each according to its
multiplicity, and $E$ for the SOC energies. Both lists are in Hartree.
For a diagonal spin-free Hamiltonian plus a spin-vector operator $V$,

$$
Q=\sum_j(E_j-\bar E)^2-\sum_j(e_j-\bar e)^2=\|V\|_F^2 .
$$

Each multiplet has zero spin trace, so both the trace of $V$ and the
mixed term with the spin-free Hamiltonian vanish. Centering removes
arbitrary energy origins. For each list $x$ the error in the centered
sum of squares from rounding to eight decimals is bounded by
$2\epsilon\sum_j|x_j-\bar x|+N\epsilon^2$, where
$\epsilon=5\times10^{-9}$ Hartree. We sum the bounds for every list
in a difference.

Let $B(C)=Q_{\rm with\ singlets}(C)-Q_{\rm without\ singlets}(C)$ for
donor set $C$. Form the eight-run difference

$$
D_v=B(\{1,2,3\})-\sum_{i=1}^3 B(\{i\}).
$$

A rank-one spin operator connects the singlet only to triplets.
Subtracting the individual donors removes all terms that keep the
same hole and all transitions to the reference. For different core holes
$i$ and $j$ a one-body operator must move the hole and preserve the
acceptor. It acts on one spin-$1/2$. In a normalized singlet the
reduced spin density on that site is $I/2$, so a Cartesian spin component
has mean square $1/4$. Summing over **all** target triplets gives
this value by closure. The triplets for a virtual excitation include
all three spin couplings of four singly occupied sites. Both directions
in the Hermitian matrix contribute. Consequently the predicted result for
one normalized singlet per donor and acceptor is

$$
D_v=\frac{2+v}{2}\sum_{\alpha=x,y,z}\sum_{i,j\in 2p}
 |z^\alpha_{ij}|^2=(1+v/2)D_0 ,
$$

where $z$ is the spatial part of the operator multiplying spin.
The ratio removes even the need for the SOC integrals. It assumes the
same one-body operator and one singlet for each fixed occupation
throughout. The one-electron controls avoid density dependence.
All exported Molden files are byte-identical within a molecule.

| Molecule and operator | $D_0$ | $D_1$ | $D_2$ | Predicted $D_2=2D_0$ |
|---|---:|---:|---:|---:|
| VO⁺, one-electron | 0.19824789 | 0.23128910 | 0.26433030 | 0.39649579 |
| VO⁺, SOMF | 0.15048431 | 0.17556482 | 0.20064527 | 0.30096862 |
| VF₃, one-electron | 0.19827564 | — | 0.26436781 | 0.39655128 |

All entries are in Hartree squared. The rounding bound on each
$D_v$ is below $1.70\times10^{-5}$. Even the smallest deviation of
$D_2$ from $2D_0$ exceeds 0.10. The observations fit
$D_v \simeq (1+v/6)D_0$. The factor of three applies to the **increment
in the squared norm**. It supplies no general rescaling for a matrix
element or a spectral intensity.

[Independent projection tests](../tests/test_rocis_root_scan.py)
check the spin sum using synthetic core operators for $s=2,3,4,5$
and compare explicit magnetic components on CH₂. In the eight
fixed-orbital replays, the Electrolites donor differences agree with
the directly contracted $2p$ integrals in the equation above within
$10^{-14}$ Hartree squared. We retain the normalized projection.

### Origin of the missing coupling

The $S-1$ function of $i\to a$ couples to two normalized $S$ functions when the
hole or the electron moves. In one the pair $(i,a)$ is a singlet. The
other is the normalized sum $T$ over $t$ of the functions with an open
shell $t$ recoupled. Relative to the singlet term, the exact squared
coupling to $T$ is $(s+2)/s$. For ORCA we find two changes:

| Change | Amplitude on $T$ relative to exact | Status |
|---|---|---|
| Sign of the third spin component | $(s-2)/(s+2)$ | From the sign error. Vanishes for $s=2$, giving the ratio $1/3$ above |
| Metric of the recoupled functions | $\sqrt{(s+2)/3}$ | Inferred. They overlap by 1/3, and the sum has metric eigenvalue $(s+2)/3$ |

The sign also reverses the terms that move an electron between open shells.
[We compared](../benchmarks/rocis_lower_soc.py) the ratio $D_1/D_0$ with
[64 new ORCA runs](../benchmarks/data/rocis_lower_soc_orca7.json) and the
VO⁺ data above, all with def2-SVP, B3LYP, the one-electron operator and $c_3=0$:

| Reference | $s$ | Exact | Sign only | Sign and metric | ORCA 7.0.0 | Rounding bound |
|---|---:|---:|---:|---:|---:|---:|
| VO⁺ | 2 | 1.50000 | 1.16667 | 1.16667 | 1.16667 | 0.00016 |
| CrF₃ | 3 | 1.33333 | 1.14510 | 1.15033 | 1.15033 | 0.00006 |
| CrF₂ | 4 | 1.25000 | 1.12879 | 1.14394 | 1.14394 | 0.00004 |
| MnF₂ | 5 | 1.20000 | 1.11534 | 1.14074 | 1.14074 | 0.00002 |

We found the metric factor from these ratios. The levels are a
separate test. On the ORCA orbitals with one virtual, the largest level
differences in Hartree are

| Reference | Levels | Exact couplings | Sign only | Sign and metric | Both without $S-1$ |
|---|---:|---:|---:|---:|---:|
| VO⁺ | 90 | 0.0496 | 0.000014 | 0.000014 | 0.000014 |
| CrF₃ | 202 | 0.0461 | 0.0063 | 0.000061 | 0.000010 |
| CrF₂ | 386 | 0.0306 | 0.0153 | 0.00020 | 0.000037 |
| MnF₂ | 660 | 0.0166 | 0.0209 | 0.00048 | 0.00048 |

The last column shows the difference that remains without any $S-1$
states. The metric is not ignored everywhere. The
coupling of the $S+1$ functions to the same $T$ agrees with the exact
strength within the rounding bounds for all four references. We cannot
tell from the output why only $S-1$ is affected.

Electrolites keeps the exact couplings. For a comparison with ORCA
7.0.0, restrict the acceptors to the singly occupied orbitals or leave
out $S-1$.

### Separating root selection and spin coupling

[Root scans](M3_ROCIS_ROOTS.md) reject direct comparisons with unequal
spin spaces. In 25 earlier cases and `spectrum/mno-b3lyp-2-13` the
requested cutoff bisects a spin-free group in Electrolites. For the
latter, 12 reference-spin excitations expand to 13. The resulting
151 mixed states cannot be compared one by one with 146 ORCA states.

In the six full `spectrum` spaces with virtuals, `sectors` controls
remove either or both neighboring spin sectors. With $S$ alone or with
$S,S+1$, the squared SOC norms agree within the ORCA rounding bounds.
Adding $S-1$ produces differences of 0.100 to 0.382 Hartree squared.
The [missing coupling](#origin-of-the-missing-coupling) accounts for such differences.
The ten full `metal` controls with singly occupied acceptors alone
also agree within the rounding bounds. Equality of norms is a
necessary check and does not imply identical spectra.

For CrF₃ with two virtuals and all 346 levels, the largest level
difference is 0.04295 Hartree. At $c_3=0$ the printed CI residuals
vanish, yet the discrepancy is 0.04605 with $S-1$ and 0.00000921
without it. In the nine `tighter` pairs we changed only the ORCA
ROCIS energy tolerance from $10^{-10}$ to $10^{-16}$. Eight lower
blocks then reach 200 iterations with residuals between
$3.7\times10^{-6}$ and $9.92\times10^{-4}$ despite normal termination.
All nine pairs print identical spin-free and SOC energies to eight
decimals. Tightening this threshold alone did not resolve the discrepancy.

These observations concern the specified spin and orbital windows.
They leave the [spin-free lower-block differences](#contracted-lower-spin-rocis),
including virtual diagonal and iteration effects, as separate issues.

## Contracted lower-spin ROCIS

**Scope.** The [contracted model](M3_ROCIS_LOWER.md) uses one
normalized $S-1$ spin flip per closed donor and acceptor. This matches
the dimensions of the ORCA 7.0.0 high-spin driver in the tested windows.
It is distinct from the [larger ROHF spaces](#lower-spin-and-a-core-hole).
For the 2p to 3d excitation on Fe³⁺ or Mn²⁺ the contracted quartet
dimension is 15. The full core space still has 150 quartets.

[Inputs and reference tables](../benchmarks/data/rocis_lower_orca7.json)
cover 566 ROKS runs and 4,741 lower-spin roots, counting repeats.
[Replay](../benchmarks/rocis_lower.py) uses the ORCA orbitals, checked
against the AO metric, in an independent PySCF level-4 grid calculation
with def2-SVP. The largest orbital gradient in the replay was below
$5.8\times10^{-5}$ Hartree. All differences below are in Hartree unless
otherwise indicated. We subtract the lowest reference-spin CI root
in both implementations. The SOC comparison also subtracts each
spectrum's lowest mixed level.

### Complete spin groups

The `edges` series used a common request for as many roots as the
lower block has. The reference-spin block includes the ground state,
which can leave out a member of a degenerate group. We exclude 25 of
69 SOC comparisons for split multiplets, retaining their spin-free data.
The `full` series increases `NRoots` to the reference-spin dimension.
All 69 cases now include complete groups. The two series share
geometries and parameters.

| Complete series | Inputs | Lower roots | Largest gap error | SOC levels | Largest level error |
|---|---:|---:|---:|---:|---:|
| K and L edges, singly occupied acceptors only | 57 | 491 | 0.000003561 | 4,036 | 0.000003560 |
| K edge with two virtuals added | 12 | 56 | 0.029210 | 1,156 | 0.029209 |

The first row covers CH₂, N, NH⁺, P, P⁺, S, Mn²⁺ and Fe³⁺ with
semilocal and global hybrids. Within that row the largest error in
population-weighted oscillator strengths summed over unresolved final
levels was $1.58\times10^{-8}$. On `full/fe-b3-L-d` and
`full/mn-b3-L-d` the orbital convention is important. Different rotations
of the 2p and 3d subspaces can change a diagonal parameterization.
Agreement on the same orbitals gives a check of the CI and spin
interaction separately from that choice.

With virtuals the largest grouped strength difference is 0.04035
(`full/n-b3-V-d`), even though the total strength differs by less
than $6.3\times10^{-8}$ over all 12 cases. Integrated strength alone
cannot validate the line positions or the distribution of intensity.

### Diagonal controls

Setting $c_3=0$ isolates the diagonal. The `isol` and `more` series
include asymmetric hydrogen clusters with two through eight open
orbitals. Their 93 diagonal cases (750 roots) agree within
$4.73\times10^{-6}$. The 66 light-element diagonal cases of `sweep`
(573 roots) agree within $8.35\times10^{-6}$. Keep the other 36
diagonal cases (390 roots with Cr, Mn or Fe) separate.

For example, in `sweep/mn-b3-0-0-z` and `sweep/mn-b3-1-0-z` the
largest lower gap differences are 0.00153650 and 0.00153655. With
either donor, changing $(c_1,c_2,c_3)$ from $(0,0,0)$ to $(1,0,0)$
or $(0,1,0)$ changes this maximum by less than $10^{-8}$. The first
lower root agrees within $9\times10^{-8}$. The larger difference
survives orbital import, precedes any $c_3$ coupling and is localized
to part of the spectrum. The underlying one-particle or diagonal
convention still needs investigation.

In the first donor run the outlier is the virtual orbital 18 (zero
based). Keeping the exported orbitals and changing only the PySCF grid
level from 2 to 6 gives maximum absolute differences of 0.00008031,
0.00128999, 0.00153650, 0.00038941 and 0.00134795. The agreement on
the coarsest grid is accidental. To separate radial and angular
sensitivity, take the same replay, disable grid pruning and use
`mf.grids.atom_grid = (n, 110)`. Set `mf.grids.radi_method` to
`pyscf.dft.radi.treutler_ahlrichs` or `pyscf.dft.radi.gauss_chebyshev`
before evaluating the energy and spin Focks on a fresh reference.

| Radial points | Treutler–Ahlrichs, gap difference for 0→18 | Gauss–Chebyshev, same gap |
|---:|---:|---:|
| 100 | 0.00050230 | 0.00190088 |
| 150 | 0.00042744 | 0.00120772 |
| 300 | 0.00088788 | 0.00082193 |
| 600 | 0.00099787 | 0.00076290 |
| 1,200 | 0.00104408 | 0.00094167 |

In a scan with 100, 150, 200, 300, 400, 600, 800 and 1,200 radial
points, changing the angular size from 110 to 302 changes this gap
by less than $2.4\times10^{-11}$. The first lower root stays within
$8.2\times10^{-8}$ of ORCA. In contrast, the alpha KS matrix element
for orbital 18 ranges from −0.25180342 to −0.25036742. The angular
scan and stable occupied-shell gap localize much of the sensitivity
to radial integration of a virtual spin Fock element. They do not
identify a converged limiting value or establish an ORCA error.

### Dependence on the iteration cap

In the asymmetric four-hydrogen case `detail/h4-b3-0-0-d` the lower
dimension is six. The `iters` controls change only `MaxIter` in
`%rocis`. The common B3LYP SCF energy is −2.1449787581924.
The requested energy and residual tolerances are $10^{-10}$ and
$10^{-8}$. All of these jobs print normal termination.

| MaxIter | First ORCA singlet gap | Last printed maximum residual |
|---:|---:|---:|
| 199 | 0.27057142 | 0.002791734683 |
| 200 | 0.26576606 | 0.003115025430 |
| 201 | 0.25767110 | 0.002696566436 |
| 300 | 0.27022928 | 0.002861852213 |

At 200 iterations the last iteration printed is 199, followed by
storage of the current CI vectors. The 199 and 201 runs differ by
0.01290032 Hartree (0.351 eV). The printed residual is a block maximum
and need not be the final residual of the first state. The sensitivity
of the reported gap itself shows that normal termination is insufficient
evidence of CI convergence here. The dense projected operator gives
0.2835646309 in all four replays.

The [independent spin and FCI check](../tests/test_rocis_lower.py)
tests the projected Slater–Condon couplings used here. It does not
establish that all ORCA discrepancies are solver errors. With the
couplings enabled, even a window restricted to singly occupied
acceptors can differ for an asymmetric reference. The
[cause](#lower-spin-dftrocis-couplings) is a nonsymmetric ORCA matrix. The two-singlet
`isol/h4-b3-0-0-d` case differs by 0.02824 and prints a maximum
residual of 0.003116. The largest gap difference across the entire
sweep is 0.139886 in `detail/h4-pbe0-0-0-o`, a coupling control
with $(0,0,1)$. We keep these cases as diagnostics.

## Lower spin with open-shell donors

[42 ROHF inputs](../benchmarks/data/rocis_lower_open_orca7.json) with
CH₂, N, C and hydrogen clusters put singly occupied orbitals among the
donors and request all roots. 13 runs ended abnormally, including all
ten with hydrogen clusters. The others give this picture.

- **GS driver, open acceptors only.** The dimensions equal `'singles'`
  and the roots agree within $9.3\times10^{-8}$ Hartree for windows with
  zero to three closed donors, $s=2,3$ and the $s=4$ open window. The C
  window with the 1s donor has a last residual of 0.0084 and differs by
  $9.3\times10^{-5}$.
- **GS driver with a virtual.** The gaps differ by 0.07 to 0.30 Hartree.
  In N with window `2,4,2,5` the printed residual is zero, and only the
  virtual roots differ, 1.006 against 0.901 Hartree. Our matrix equals
  the [FCI Hamiltonian](../tests/test_rocis_lower_open.py) between the
  projected states.
- **HS driver.** The dimension is $(d+s)(s+v)$, one more than the number
  of independent $S-1$ states. The extra root lies at zero in the open
  windows. There the other gaps are our gaps times $s/[4(s-1)]$: 1/2,
  3/8 and 1/3 for $s=2,3,4$, within $10^{-7}$ Hartree. In
  CH₂ with one closed donor, `2,4,3,4`, the open-shell roots keep the
  factor while the closed-donor roots agree unscaled within
  $4\times10^{-8}$. The factor and the zero root suggest unnormalized or
  redundant open flips. We do not reproduce either.

So HS lower-spin energies with open donors should not be used as a
reference. The GS windows without virtuals support our spaces. Run
`python -m benchmarks.rocis_lower_open --orca` for all entries.

**ROKS.** [63 B3LYP, BLYP and BHLYP inputs](../benchmarks/data/rocis_lower_roks_orca7.json)
for H₄, H₅ and H₆ with $s=2,3,4$ vary $c_1,c_2,c_3$. ORCA always adds
the open-to-open flips, which we omit on ROKS. In the 21 windows with
all open donors and one virtual, each of our open-to-virtual roots
has an ORCA root within $1.4\times10^{-6}$ Hartree, including $c_3\ne0$.
With the closed donor added, 14 of the 15 runs with $c_3=0$ agree
within $4.9\times10^{-6}$. In the other, `h4-k-b3-1_0_0`, ORCA lists 8
of 9 roots and our lowest one has no partner. For $c_3\ne0$ the two spaces
couple differently and the roots differ by up to 0.064 Hartree, which
is not a test of either matrix.

## Published lower-spin diagonals

The supplementary equations of
[Roemelt et al.](https://doi.org/10.1063/1.4804607) give $S-1$ diagonals
for closed to open, open to virtual and closed to virtual excitations.
We compared each with the coefficient controls above and with the
[projected HF matrix](../tests/test_rocis_lower_open.py), which must
follow for full exchange and $c_1=c_2=1$. The notation is that of the
[contracted model](M3_ROCIS_LOWER.md#operator).

- **Closed to open.** The printed equation has no counterpart of
  $(s-1)L_i/s$. HF requires it and ORCA includes it, with weight one
  instead of the hybrid fraction $x$. Some printed summation indices
  also need correction.
- **Open to virtual.** ORCA and HF agree with the equation when the
  last double sum excludes the donor from both indices.
- **Closed to virtual.** ORCA's weight $g=2(s-3+4/s)/[s(s+1)]$ on
  $c_2(L_i+L_a)$ follows from the printed terms with the normalization
  in the main text. HF gives $2/s$, three times as much for $s=2$. The
  difference is the sign error below. The equation also scales
  $-L_i/[s(s+1)]$ by $x$ and has no such term for the virtual. ORCA uses
  weight one for the donor and $2(O_a-C_a)/[s(s+1)]$ for the virtual,
  which is the HF counterpart.

**The paper has a sign error in Eq. (2).** Its closed-to-virtual spin
function for $S-1$ is a sum of three components,
$S^-_{ai}|0\rangle$, $\sum_t S^-_{tt}S^z_{ai}|0\rangle$ and
$\sum_{t\ne u}S^-_{tt}S^-_{uu}S^+_{ai}|0\rangle$, with coefficients
of sign $+,-,+$. With the operators defined there, $S^+$ annihilates the sum only for
$+,-,-$. The printed function is a mixture of spins for every $s$. The magnitudes are
correct if $S^z_{ai}$ is read as $a^\dagger_{a\alpha}a_{i\alpha}-a^\dagger_{a\beta}a_{i\beta}$.
A [test](../tests/test_rocis_lower_virtual.py) applies the operators to determinants for
$s=2$ to 5. In the matrix elements the sign only enters products
with one third component, which are $2A_6A_7$ in the supplement and
$A_2A_7$ between open and virtual acceptors. Reversing it gives the HF
diagonal exactly. ORCA has the error in all of these elements.

It lowers closed-to-virtual states by $8(s-1)c_2(L_i+L_a)/[s^2(s+1)]$.
Electrolites uses the correct sign. `lower_exchange='published'` restores
the published diagonal. The [effect on the fitted coefficients](M3_ROCIS_LOWER.md#coefficients-after-the-correction)
is negligible. The conclusions of the paper on 2p to 3d spectra rest mostly on
open acceptors, which the error reaches only through couplings.

## Lower-spin DFT/ROCIS couplings

The [earlier controls](#dependence-on-the-iteration-cap) left the $S-1$
roots with $c_3\ne0$ unexplained. We can now write down the whole ORCA
7.0.0 matrix for closed donors, with $J=(ij|ta)$ and $F^\beta$ the HF beta Fock
matrix on the ROKS orbitals:

| Element | Projected HF, times $c_3$ | ORCA 7.0.0, times $c_3$ |
|---|---|---|
| $i\to t$, $i\to u$ | $H_{tu}$ | $H_{tu}\pm[(tt\vert tu)-(uu\vert tu)]/[s(s-1)]$ |
| $i\to a$, $j\to b$ | weight $2/s$ on $\delta_{ij}L_{ab}+\delta_{ab}L_{ij}$ from the couplings | weight $2(s-3+4/s)/[s(s+1)]$ |
| $\langle i\to t\vert H\vert j\to a\rangle$ | $\sqrt{(s+1)/s}\,[\delta_{ij}F^\beta_{ta}-J]$ | $\sqrt{(s+1)/s}\,\{(1-\frac2s)\delta_{ij}F^\beta_{ta}-[1-\frac{4}{s(s+1)}]J\}$ |
| $\langle j\to a\vert H\vert i\to t\rangle$ | the same | $\sqrt{(s+1)/s}\,(1-\frac2s)[\delta_{ij}F^\beta_{ta}-J]$ |

- The first row results if one of two open-shell sums is counted twice.
- The factor $1-4/[s(s+1)]$ is exactly what the wrong sign of the third
  component gives, from a separate evaluation of each spin component.
- The factor $1-2/s$ was identified from fits for $s=2,3,4$ and then
  predicted $s=5$. We have no derivation of it.

**The ORCA matrix is not symmetric.** ORCA diagonalizes one triangle of
the projected matrix and rotates the space to the Ritz vectors in each
iteration, starting from the eigenvectors of a symmetric estimate. Our
[model](../benchmarks/rocis_lower_virtual.py) of that loop has no adjustable parameter:

- [52 windows](../benchmarks/data/rocis_lower_virtual_orca7.json) of
  hydrogen clusters cover $s=2$ to 5, up to two donors and 12 states. The
  energies of the first ten iterations agree within $1.0\times10^{-5}$
  Hartree in 50 of them and within $2.2\times10^{-4}$ in two PBE
  windows. The printed residuals, which are squared norms, agree within
  $1.4\times10^{-5}$. Ours with the published diagonal differs by up to 0.16 Hartree.
- If the matrix has complex eigenvalues the energies never settle. In a
  two-state PBE window the same root moves between 0.128 and 0.208 Hartree
  with `MaxIter` from 1 to 6. The job terminates normally.
- If all eigenvalues are real the energies converge, but to those of the
  nonsymmetric matrix. Such jobs print `CONVERGENCE OF ENERGIES REACHED`
  with a finite residual.
- Six LiHₙ windows agree less well, by $3\times10^{-5}$ to
  $6\times10^{-4}$ Hartree. Their SCF energies match within
  $4\times10^{-6}$. We did not trace this and left them out of the table.

Do not use ORCA $S-1$ DFT/ROCIS roots as a reference unless the printed
residual vanishes, and even then not with virtual acceptors. In the
symmetric atoms and CH₂ above the antisymmetric part vanishes, which is
why their K and L edges agree. Run `python -m benchmarks.rocis_lower_virtual`
for all windows.

## High-spin DFT/ROCIS

**Assessment.** Two controlled differences concern ORCA 7.0.0 itself.
First, switching on DFT/ROCIS changes the high-spin (HS) spectrum while
the general-spin (GS) calculation can print identical results for
different coefficients. Second, the HS scalar off-diagonals agree more
closely with a full-exchange HF Fock build on ROKS orbitals than with
the KS Fock elements in [Eq. 5.86 of the manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/rocis.html).
This establishes the behavior of these inputs. It does not establish
which matrix is physically preferable or the underlying implementation
cause. [Electrolites](M3_ROCIS_DFT.md) makes the HS convention explicit.

### Coefficient response

The [683 inputs and extracted results](../benchmarks/data/rocis_dft_orca7.json)
include 34 H₃/STO-3G pilot failures. The processes returned 0 but
printed `INCOMPATIBLE MATRICES OR VECTORS FOUND` and never reached
normal termination. Require the final marker and complete root table.
Of the other 649 inputs, 522 use explicit high-spin ROKS, HS and
`DoDFTCIS true`. The other 127 probe driver, reference or method
selection. All comparisons use gaps relative to the lowest CI root of
the reference spin, in Hartree.

In `micro/nh2-{0,1}-pbe-*`, both drivers start from the same PBE ROKS
energy of −55.7530179325 Hartree with def2-SVP, DefGrid3, no RI,
no COSX and `OrbWin = 3,4,4,5`. Only the specified switch or
coefficient triple changes. The first doublet gap is

| Setting | HS, `DoGenROCIS false` | GS, `DoGenROCIS true` |
|---|---:|---:|
| `DoDFTCIS false` | .08653709 | .08653709 |
| (.18,.20,.40) | .10466101 | .08653709 |
| (0,0,0) | .00784401 | .08653709 |
| (1,0,0) | .54868127 | .08653709 |
| (0,1,0) | .03843222 | .08653709 |
| (0,0,1) | .00785308 | .08653709 |
| (1,1,1) | .51539350 | .08653709 |
| (.61,.37,.23) | .35018557 | .08653709 |

The entire printed GS energy and length-strength tables are identical
across the eight settings for each of NH₂, CH₂ and H₃ separately.
All eight HS tables differ for each molecule. Even the GS default
run prints `The DFT/ROCIS corrected E0`. Seeing that line alone cannot
confirm the scaling was used in the eigenproblem. In NH₂ the HS default
has negligible reference weight. A root crossing can change the first
gap and prevents direct inference of a diagonal element from this table.

### Isolating the scalar coupling

The `scalar` cases leave only two `ia` singles and an uncoupled
reference. Keep $c_1=c_2=0$ and change $c_3$ from 0 to 1. If the
two excited-state spacings are $d_0,d_1$, the magnitude of the
coupling is $\sqrt{d_1^2-d_0^2}/2$. This removes the diagonal terms
without relying on different programs to reproduce the same KS gaps.
For `scalar/h3c-pbe-a-{z,o}` the roots change from
(.36244484, .75146769) to (.36218886, .75172366). The table compares
this measurement with two independent evaluations of
$|\delta_{ij}F^C_{ab}-\delta_{ab}F^C_{ji}-(ij|ab)+2(ia|jb)|$.
Only the spin-averaged Fock changes. The ERIs and KS orbitals are
held fixed. `a` varies the particle and `i` varies the hole.

| Molecule, functional, varied index | Inferred from ORCA | KS | HF on KS orbitals |
|---|---:|---:|---:|
| H₃ PBE a | .00998227 | .00596129 | .00998231 |
| H₃ B3LYP a | .00947123 | .00575722 | .00947129 |
| H₃ PBE0 a | .00818876 | .00530506 | .00818884 |
| BH₂ PBE i | .00161003 | .00206443 | .00160972 |
| BH₂ B3LYP i | .00177987 | .00206474 | .00178000 |
| BH₂ PBE0 i | .00167573 | .00202895 | .00167563 |

These are the six pairs with inferred coupling above .001 Hartree.
The inversion is ill-conditioned near zero at the printed precision.
The [comparison script](../benchmarks/rocis_dft_orca.py) includes all
21 pairs. The test distinguishes magnitudes only.

### Independent references and fixed orbitals

The 504 spin-free cases outside `spinset` cover coefficient sweeps,
class switches, multiple donor and acceptor windows, and up to four
singly occupied orbitals. The maximum absolute errors were
$8.68\times10^{-6}$ Hartree over 3,605 same-spin gaps and
$8.68\times10^{-6}$ Hartree over 764 higher-spin gaps. Five NH
controls have a degenerate initial state. Only their eigenvalues were
compared. Among the other 499 cases, 98 have reference weight below
one half, including stress tests with extreme coefficients.

For the 3,526 final-state groups, the largest length-strength error was
$7.43\times10^{-5}$. The grouping requires consecutive gaps of at most
$10^{-8}$ Hartree in **both** calculations. For example, roots 15 and
16 of `large/h5-b3-j` both print .47916292 Hartree. The largest
individual difference of 4.244 falls to $1.98\times10^{-5}$ after
summing over degenerate final states in that input. The four large
individual outliers are all H₅ or H₆ at (1,0,0).

The 18 `spinset` inputs add 2,274 SOC levels using exact SOMF,
10 K populations, $S$ and $S+1$ at PBE, B3LYP and PBE0. Use
B3LYP5 in PySCF. The comparison uses all reported levels. For
linear CuF₂ an unconstrained calculation can select a different
state. The B3LYP run gave an SCF energy .00140 Hartree lower than
ORCA and a maximum SOC gap error of .0438 Hartree. Selecting a real
component of the $d_\pi$ hole in $D_{2h}$ (`B2g` occupied by two
alpha and one beta electron in total) reduced the gap error to
.0000150 Hartree. The unconstrained PBE run did not converge.
Mn²⁺/PBE required a different starting density in our independent
runs. The benchmark uses an atomic guess and .3 Hartree level shift.

| Comparison | Inputs | Maximum SOC gap error (Hartree) |
|---|---:|---:|
| Independent NH₂, PH₂ and state-selected CuF₂ | 9 | .00002592 |
| All independent references, including Fe³⁺, Mn²⁺ and Zn⁺ | 18 | .013661 |
| Fixed ORCA orbitals, PySCF Fock and integrals | 18 | .00017436 |
| Reoptimized Fe³⁺ and Mn²⁺, before orbital alignment | 6 | .013318 |
| Same determinants after alignment | 6 | .00014499 |

Fixed-orbital replay is a diagnostic. It imports converged ORCA
orbitals, checks the PySCF overlap, corrects the $|m|=3$ real f
phases and measures stationarity on the PySCF quadrature. The
largest residual was .000167 Hartree, within the explicit .0003
diagnostic tolerance. The independent runs use the normal .000001
tolerance. In the last two rows PySCF reconverges from the imported
density. The orthogonal polar factor aligns each occupation class to
the exported columns. The spin densities change by less than
$2\times10^{-15}$ per element and both orbital residuals stay below
$8\times10^{-10}$. The Hamiltonian partitions Coulomb and exchange
terms according to configurations. Rotating spatial orbitals can
change this partition and which orbitals are selected at a cutoff.
An eigenvalue comparison without controlling these choices can
overstate a difference between implementations.

SOC strengths remain sensitive. For fixed Mn²⁺/B3LYP orbitals the
largest difference is .009858 when both sets of adjacent levels are
grouped at $10^{-6}$ Hartree. It falls to .00000561 at $10^{-4}$
Hartree. The total strengths are .59830175 and .59829572. The finer
comparison remains in the results. In CuF₂/PBE0 the .00024232
difference persists even at .001 Hartree, with totals .12398983
and .12407080. This cannot be explained entirely by redistribution
among the closest levels. Its cause remains open. See also the
[ROHF driver comparison](#rocis-spin-orbit-coupling-and-l-edge-absorption).

### Reproducing the controls

```bash
python -m benchmarks.rocis_dft_orca --write controls
# Run ORCA 7.0.0 in each directory, saving calc.out and calc.err.
python -m benchmarks.rocis_dft_orca --read controls > observed.json
OMP_NUM_THREADS=1 python -m benchmarks.rocis_dft_orca --audit --workers 4
# In each spinset directory run orca_2mkl calc -molden.
OMP_NUM_THREADS=2 python -m benchmarks.rocis_dft_replay controls --workers 4
```

The [replay](../benchmarks/rocis_dft_replay.py) is specific to these
def2-SVP decks. The orientation within nearly degenerate spaces can
depend on numerical libraries and thread count. The measurements above
are implementation controls, without an experimental energy calibration.

## ROCIS RIXS

**Assessment.** In these ORCA 7.0.0 runs the spin-free scattering
files have zero transition products even for a single bright path.
The SOC files give a negative direct component at some grid points
when processed with the matching `orca_mapspc`. These observations
conflict with the [documented equations](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/rocis.html)
in §5.8.4. The files alone cannot isolate all contributions from
generation, serialization and plotting. We use the [resonant
expression](M3_ROCIS_RIXS.md#intensity-convention) and compare the
underlying transitions and levels separately.

### Reproduce the controls

The [120 decks and extracted observations](../benchmarks/data/rocis_rixs_orca7.json)
use ROHF/def2-SVP, two occupied ranges, one acceptor range and
conventional integrals. Per case, run `orca calc.inp >calc.out 2>calc.err`
in the corresponding directory. Preserve the `calc.inel.rocis.rixs`
and `calc.inel.rocis.rixssoc` files. Use the commands below to generate
the decks in a fresh tree, extract after running and audit the stored data.

```sh
python -m benchmarks.rocis_rixs_orca --write controls
# Run each case with ORCA 7.0.0 before the next command.
python -m benchmarks.rocis_rixs_orca --read controls > observed.json
python -m benchmarks.rocis_rixs
```

For the plots, copy each scattering file to a separate directory under
`maps/CASE/rixs` or `maps/CASE/rixssoc`. Use the same ORCA installation
and an empty directory without auxiliary plotting parameters. For
`pilot/nh2-18-0-1` the commands inside the respective directories are

```sh
orca_mapspc calc.inel.rocis.rixs RIXS -x0402 -x1421 -x2-1 -x335 -w0.4 -g0.4
orca_mapspc calc.inel.rocis.rixssoc RIXS -x0402 -x1421 -x2-1 -x335 -w0.4 -g0.4
```

Run `python -m benchmarks.rocis_rixs --maps maps pilot/nh2-18-0-1`
from the repository. Replace the case and the bounds on the two
incident flags as listed below. All maps are 128 by 128 with −1 to
35 eV loss. The table counts negative values in `*.direct_rixs.dat`
for SOC. The last column compares the total SOC maps after dividing
each by its own maximum, using the largest absolute grid difference.

| Case | Incident eV | Negative points | Minimum direct | Shape difference |
|---|---:|---:|---:|---:|
| `pilot/nh2-18-0-1` | 402–421 | 1,029 | −2.04825 | 0.3391 |
| `pilot/h2op-17-0-1` | 534–538 | 3,131 | −10.01225 | 0.3346 |
| `pilot/nh2-10-0-1` | 402–422 | 769 | −3.61955 | 0.3359 |
| `batch/nh2-001306-011` | 402–423 | 1,237 | −3.76840 | 0.3181 |
| `batch/ph2-2457010-011` | 130–146 | 2,419 | −0.00124 | 0.3543 |
| `batch/ch2-001206-011` | 280–312 | 1,750 | −0.03520 | 0.3308 |

### Root series

The [root series](M3_ROCIS_ROOTS.md#orca-root-series) repeats NH₂, CH₂
and PH₂ controls at 16 values of `NRoots` with core states. Every
spin-free `calc.inel.rocis.rixs` file again contains only zero
transition products, from 15 to 225 paths per run. The SOC files contain
nonzero fields. The one-photon tables reproduce the Electrolites
truncation effect within $5\times10^{-5}$ in relative integrated
difference. The observation therefore does not depend on the root count.

### Width ranges in orca_mapspc

**Assessment.** The KHD expression in §5.8.4 has widths $\Gamma_V$ and
$\Gamma_F$ for each intermediate and final state. ORCA 7.0.0 gives them
only in `orca_mapspc`: constants (`-w`, `-g`), $k\sqrt E$ (`-kw`, `-kg`)
or energy ranges in `paras.inp`. A range sets the width of every pole
at a grid point that falls inside it. It does not follow the core-hole
character of a state. Electrolites assigns each [level its own width](M3_ROCIS_RIXS.md#core-hole-widths)
and does not reproduce the grid ranges.

The PH₂ `NRoots 31` SOC file of the [root series](M3_ROCIS_ROOTS.md#orca-root-series)
was plotted on 501 incident points over 133–135.5 eV and 111 loss
points over −1 to 10 eV with Lorentzian widths. Two incident ranges
with 0.2 and 0.8 eV make the loss-integrated incident profile jump
at the boundary, by 2.9% of its maximum in one 0.005 eV step at
134.2 eV and by 9.3% at 134.0 eV when the boundary moves. Equal
widths in both ranges reproduce the constant map exactly. The ranged
map equals two constant-width maps joined at the boundary, with the
first range including its upper end. The largest difference is zero
for the total and direct maps on the incident axis. On the loss axis
at 6 eV it is $1.1\times10^{-15}$ of the peak for the total and
$1.6\times10^{-12}$ for the direct map.
Joining with the boundary in the second range leaves 2.9% and 9.3% on
the incident axis. Per-state widths would give continuous maps. The
`-kw` and `-kg` forms were not tested. `python -m
benchmarks.rocis_rixs_widths --orca-splice RANGED LOW HIGH BOUND AXIS`
repeats the comparison for three `*_total_rixs.dat` files.

### Single intermediate state and elastic switch

In `pilot/h2op-17-0-1` the spin-free file contains one intermediate
state (16) and 15 final states. The absorption table gives
$\langle 16|D_x|0\rangle=0.06438$ at 536.360763 eV. The emission
table gives $\langle 1|D_z|16\rangle=0.05736$ at 534.083677 eV.
The product has magnitude 0.00369284 atomic units at a loss of
2.277086 eV. There is no second amplitude to cancel it. Yet every
component on the record for this pair is zero. The spin-free total
map is identically zero, as are the other five spin-free maps.
All 12,516 intermediate rows over 116 spin-free files contain only
zeros after the state index. All 71,920 corresponding rows over 58
SOC files have at least one nonzero field.

The 96 `batch` inputs form 48 pairs differing only by `DoElastic`.
All 48 pairs of spin-free files and 24 pairs of SOC files are
byte-identical between settings. The headers and pair indices exclude
the initial manifold in both settings. For instance, NH₂ with
`OrbWin = 0,0,1,3,0,6` and 21 roots gives 15 spin-free pairs and
60 SOC pairs either way. Including the ground manifold would give
16 and 64. The emission table does include transitions to the ground
state. These results suggest a problem in passing the requested
elastic pairs to the scattering files.

### Negative SOC direct term

At 404.0945 eV incident energy and 2.4016 eV loss in the first case,
`orca_mapspc` reports total 3.88662651, direct −2.04825198 and
interference 5.93487849. Closure holds to $6\times10^{-12}$ across
all six maps. A signed interference is allowed. The direct expression
is a sum of squared norms times nonnegative Lorentzians for positive
photon energies, so it cannot be negative. Grouping exactly degenerate
intermediate states before squaring also preserves this inequality.
This check is independent of the absolute scale and of relative
eigenvector phases. The total shapes also differ appreciably. Their
cause remains unresolved. We do not use the plotted maps to calibrate
intensities or widths.

### Independent reconstruction and driver differences

The [benchmark](../benchmarks/rocis_rixs.py) reconstructs spin-free
maps from the signed absorption and emission tables alone. It samples
all printed intermediate energies, adjacent midpoints and all printed
final losses with full widths 0.4 eV. The comparison uses the maximum
absolute difference divided by the reconstructed peak for each map.
The 116 usable inputs include repeated decks with different switches.
Across 2,588 spin-free roots the maximum gap difference is
$2.15\times10^{-6}$ Hartree or less. For the 58 HS runs
(`DoGenROCIS false`), the largest total and direct errors are both
below 0.107%. The other 58 GS runs reach 1.506% and 1.505%
respectively. Table rounding to five decimal places affects weak
dipoles. Keep the two driver comparisons separate.

Two discrepancies at individual transitions can be isolated before broadening.
`determinant_line` embeds each pair of spin-free roots in PySCF full
CI strings and forms the transition density directly. This checks
the dipole contraction independently within the same projected space.

| Paired inputs ending in `011` (HS) and `111` (GS) | Transition | HS oscillator strength | GS oscillator strength | Determinant result |
|---|---|---:|---:|---:|
| `batch/nh2-001406-` | $0\to20$ | 0.001600408 | 0.001375599 | 0.001600409 |
| `batch/bh2-001205-` | $12\to6$ | 0.002427307 | 0.002105860 | 0.002427313 |

The two drivers agree on the printed transition energies of
420.000315 and 184.566434 eV respectively. In NH₂ the emission
strength $20\to4$ is also identical. In BH₂ the absorption moments
into root 12 have identical norms at printed precision. This
isolates a difference on the incoming leg in NH₂ and the outgoing
leg in BH₂. Both are consistent with the earlier
[GS dipole discrepancy](#absorption-from-the-mixed-ground-state).
Across five small windows an explicit spin lowering and full CI
transition-density check gives maximum errors below
$4.5\times10^{-15}$ for mixed dipoles and $3.3\times10^{-19}$
Hartree for SOC matrix elements.

### SOC selection and missing states

The 58 SOC files cover 2,736 levels. The largest energy difference
is below $6.71\times10^{-6}$ Hartree. For 54 files the intermediate
and final sets agree with the projected core-hole criterion. In the
four SH SOC runs (`batch/sh-245709-`), the spin-free split of 9 and
9 becomes 20 intermediates and 16 inelastic levels. ORCA includes
levels 18 and 19 near 25.296 eV as intermediates. The spin-free
state at 25.288 eV has dominant $5\to9$ and $5\to8\to9$
contributions outside the 2p donor range 2–4. The projected 2p hole
weights in the two SOC levels are $5.35\times10^{-7}$. The next
pair is near 165.325 eV with weights above 0.99999. We keep levels
18 and 19 among the final states and flag this selection difference.

All four `pilot/ch2-24-` inputs stop short of the first core state.
Two spin-free runs warn and terminate normally without scattering
files. Both SOC runs warn, print zero pairs and terminate with a
ROCIS error (exit 11). The 37-root `batch/ch2-001206-` controls
supply the missing band. Electrolites rejects an empty band.

## ROCIS spin-orbit coupling and L-edge absorption

**Assessment.** We see an apparent loss of atomic degeneracy in some
ORCA 7.0.0 Fe³⁺ spectra. The effect grows with the selected roots and
occurs in both drivers. We also find differences between the two
drivers in the population-weighted strengths. Agreement depends on
the system and window. We retain the [projected SOC operator and full
mixed-state dipole](M3_ROCIS_SOC.md). The lower-spin spaces need a
separate comparison even when the same core window is requested.

### Reproduction and selection

Use the [220 inputs and extracted tables](../benchmarks/data/rocis_soc_orca7.json).
HS and GS specify `DoGenROCIS false` and `true` respectively. Both
use high-spin ROHF and def2-SVP. The `%rocis` block contains `rel` with
`DoSOC true` and a temperature in kelvin. The `%rel` block sets
`SOCFlags 1,4,3,0` and `SOCMaxCenter 4` for exact SOMF, or
`SOCFlags 1,0,0,0` for nuclear SOC alone. The parser verifies the
printed operator flags, temperature, level count and transitions.

```sh
python -m benchmarks.rocis_soc_orca --write controls
python -m benchmarks.rocis_soc follow/fe-full22-gs window/cuf2-9-hs
python -m benchmarks.rocis_soc > audit.jsonl
```

The first command writes fresh subdirectories. To regenerate the
fixture, run ORCA 7.0.0 on `calc.inp` in each directory, capturing
`calc.out` and `calc.err`, then run
`python -m benchmarks.rocis_soc_orca --read controls`. The comparison
commands use the saved data without an ORCA installation.

All 220 ORCA runs terminated normally, with 12,763 printed SOC levels.
The two drivers, operator choices and root sweeps repeat systems.
The main comparison covers 182 inputs and 9,044 levels. Of these,
138 core inputs account for 7,864 levels. Six other comparisons
(1,121 levels) use different lower-spin spaces. We kept 32 exclusions
in the records.

* In 18 cases the requested count split a degenerate spin-free group.
  Two H₄ controls placed a singlet below the triplet reference.
* The eight atomic Cu²⁺ and Ti³⁺ inputs did not give both converged
  and matched SCF references. The filter requires convergence and
  agreement to $10^{-7}$ Hartree.
* Four initial AlF⁺ windows in `core` used MOs 2–4 and included a 2s
  donor. The corrected `metals/alf-*` controls use MOs 3–5.

The PySCF replay uses SCF tolerances of $10^{-12}$ Hartree in energy
and $10^{-9}$ in the orbital gradient. A tighter energy threshold
of $10^{-13}$ gave intermittent nonconvergence on CuF₂. The final
one- and three-thread runs agree on all selections. The largest
orbital gradient component in the main set was below $4\times10^{-10}$.
The [independent determinant checks](../benchmarks/rocis_soc.py) use
the returned CSF coefficients, avoiding the arbitrary phase of a
second diagonalization. Six small calculations gave maximum SOC,
dipole and mixed eigenvalue differences below $2\times10^{-19}$
Hartree, $2\times10^{-15}$ atomic units and $1.1\times10^{-14}$
Hartree respectively.

### Atomic limits and the Fe sextet

All differences here are absolute in Hartree. We compare sorted
levels relative to the lowest level of each SOC calculation. The
largest difference over the main set was $1.70\times10^{-5}$. With
only a singly occupied s acceptor, the 16 Na, Mg⁺, Al²⁺ and Zn⁺ inputs
give 128 levels within $6.64\times10^{-8}$. Both drivers also pass the
[$2p^5s^2$ analytic splitting test](M3_ROCIS_SOC.md#core-spinors-and-hole-character)
at that precision. With only 3d acceptors and the reference spin,
the eight Fe³⁺ and Mn²⁺ inputs `metals/{fe,mn}-d{8,16}-{hs,gs}`
give 576 levels within $7.3\times10^{-9}$.

Adding all virtual acceptors to the free-ion Fe³⁺ sextet gives
1,342 reference-spin CSFs. A filled core, a high-spin half-filled
3d shell, a full 2p donor shell and complete angular multiplets
should preserve rotational symmetry. SOC can split different total
angular momenta. Components of the same total angular momentum
remain degenerate in the absence of a field. We group the projected
levels by adjacent gaps below $10^{-8}$ and inspect the range of
the same sorted indices in the ORCA output. This is a diagnostic
of splitting and does not assign a particular $J$ from energy alone.

| Fe³⁺ run, both drivers | First–last SOC index, zero-based | Projected width | ORCA HS width | ORCA GS width |
|---|---:|---:|---:|---:|
| `follow/fe-full16` | 88–95 | <2e−12 | 1.0e−8 | 3.0e−8 |
| `follow/fe-full22` | 120–127 | <2e−12 | 2.057e−5 | 2.798e−5 |
| `metals/fe-full` | 178–185 | <2e−12 | 1.452e−5 | 2.243e−5 |
| `follow/fe-1e` | 202–209 | <2e−12 | 1.603e−5 | 2.483e−5 |

Only the reference spin is present in the first two rows. The last
two rows include 22 higher-spin roots as well as 22 reference-spin
roots. Only the last uses nuclear SOC alone. For `follow/fe-full22-gs`
the eight printed energies run from 27.61589974 to 27.61592772.
The spin-free gaps agree to $2.5\times10^{-8}$. The last printed
Davidson residual is $1.51\times10^{-8}$. The width persists without
higher-spin states or two-electron SOC. This points to sensitivity
in the state-interaction calculation or its input vectors. Energy
agreement alone does not establish convergence of those vectors.
We cannot distinguish an integral, root selection or eigenvector
accuracy issue inside the executable.

### Which strengths change

For the saved comparisons sum the printed population-weighted
electric dipole strengths over the initial levels and over adjacent
final levels within $10^{-6}$ Hartree in ORCA. Exclude transitions
internal to the initial set. The energy comparison is independent
of this grouping. The largest strength difference was 0.02339639.
In `valence/h3-higher-{hs,gs}` the group at 0.40554370 Hartree has
strength 0.255174596 in HS and 0.231778154 in GS. The difference is
already present [before SOC](#absorption-from-the-mixed-ground-state).
Projection agrees with HS here within $5\times10^{-7}$.

The following totals provide the opposite check. Each pair has
equal spin-free totals to the printed precision.

| Case | Spin-free total | SOC HS | SOC GS | Projected SOC |
|---|---:|---:|---:|---:|
| `window/cuf2-9` | .154944878 | .155185834 | .154996068 | .154996069 |
| `follow/cuf2-1e` | .157949294 | .158246161 | .158012467 | .158012465 |
| `core/zn-exact` | .003418497 | .003442100 | .003424457 | .003424454 |

In `window/cuf2-9` the largest grouped difference is 0.00066835
for HS and below $2.3\times10^{-8}$ for GS. Both level comparisons
are within $1.15\times10^{-6}$ Hartree. A unitary rotation inside a
degenerate set cannot change the summed intensity. The SOC energy
factor and mixing of the initial state can change a total relative
to the spin-free calculation. We therefore compare the complete
operators and retain both observations without imposing a correction.

### Lower spin and a core hole

With a single 2p hole and no virtual particle beyond the 3d shell,
Fe³⁺ and Mn²⁺ have 16 sextet CSFs including the reference. For
quartets the ORCA HS and GS dimensions in `metals/*-low-*` are 15
and 60. Electrolites includes all allowed occupations of the five
open orbitals. At $M=3/2$ there are 165 determinants, of which 15
belong to the excited sextets. The remaining dimension is 150.
The [rotation test](../tests/test_rocis_soc.py) changes the 2p
and 3d bases independently. It checks the mixed spectrum and the
trace of each hole projector within degenerate groups.

At 16 requested quartets the projected cutoff splits a multiplet.
The additional `follow/*-low21-gs` and `follow/*-low60-gs` cases
use complete groups in the projected space. Differences reach about
0.15 Hartree in the Fe³⁺ SOC spectrum with 60 quartets. The
spin-free spaces already differ. These results and the two CH₂
all-spin comparisons are diagnostics only.

## Spin-adapted ROCIS

**Assessment.** Two ORCA 7.0.0 drivers agree closely with direct
projection for the tested reference-spin and higher-spin excitation
energies. Three separate issues affect the interpretation of their
output. The printed reference energy has an offset, the two drivers
can disagree on transition strengths and the lower-spin energies
require additional checks. The scalar limit also provides an independent
ORCA control for the [ROHF CIS discrepancy](#high-spin-rohf-cis-and-rpa).

Here HS and GS mean `DoGenROCIS false` and `true` respectively in
[ORCA's ROCIS module](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/rocis.html).
Both use a high-spin ROHF determinant in these tests. All energies
below are in Hartree unless specified otherwise. See the
[method and reproduction commands](M3_ROCIS.md#validation-and-reproduction),
[input decks and printed values](../benchmarks/data/rocis_orca7.json)
and [comparison code](../benchmarks/rocis.py).

### Scope of the comparisons

Of 210 inputs, 196 terminated normally. Twelve H₃/H₄ STO-3G runs in
`pilot` and `classes1` reported incompatible matrices or vectors.
Both nitrogen STO-3G runs requesting all multiplicities in `pilot`
failed with no virtual orbitals available. Thirteen of these 14
failures returned a zero process status. We check the termination
banner and retain the failures in the fixture.

Four full-window B and Be controls had degenerate initial states.
We excluded their individual spectra. Another 22 inputs gave no
excited root of the reference spin. Across the other 170 runs the
largest discrepancy in 726 reference-spin gaps was $8.33\times10^{-7}$.
For 256 higher-spin gaps it was $4.85\times10^{-7}$. These totals
include repeated controls. In the 14 paired def2-SVP systems in
`mainset`, the 70 reference-spin gaps per driver agreed with projection
within $2.1\times10^{-7}$. The HS length strengths in that set agreed
within $8.31\times10^{-7}$, summing over degenerate groups. These bounds
depend on the controls. In `minimalset/h5-ia-hs` the strength differences
reached $9.04\times10^{-5}$ in length and $5.70\times10^{-5}$ in velocity.

### Which energy to compare

For all 196 normal outputs we empirically find

$$
 E_{\rm corrected}-E_{\rm SCF}
 \simeq -\tfrac14\sum_{u,v\ {\rm singly\ occupied}}(uv|vu)
$$

including $u=v$, within $3.58\times10^{-7}$ using independently
converged orbitals. For `pilot/ch2-hs` the printed SCF energy,
`ROCIS corrected E0` and `FINAL SINGLE POINT ENERGY` were
−38.43011564438216, −38.80090490 and −38.807805521878. The projected
CI lowering was −0.00690061533. Subtracting the **corrected** energy
from the final energy reproduces the CI lowering within
$1.76\times10^{-8}$ across the 170 comparisons. Electrolites adds the
projected shift to the physical ROHF energy. The empirical offset
cancels in the gaps. Its origin and intended use remain unknown.

### Two ways to request scalar singles

Set `Do_isa false` and `Do_ista false` in HS. This leaves the
reference and the spin-scalar `is`, `sa` and `ia` singles. Stationarity
decouples the reference. In 16 controls the excited block of the
projected matrix agrees element by element with `rohf_cis.matrices`
within $2\times10^{-10}$. ORCA prints identical SCF energies in the
[ordinary CIS controls](../benchmarks/data/rohf_cis_orca7.json)
and these ROCIS runs, with one additional dimension for the reference
in ROCIS. Across 92 gaps (`classes1/{ch2,nh2}-scalar` and `scalarset`),
the maximum difference from projected scalar singles is
$4.62\times10^{-7}$ for ROCIS. Every pair of ORCA runs differs by
more than $10^{-6}$ in at least one root. The largest difference is
0.02265282 in the third excitation of CH₂/STO-3G, where ROCIS gives
0.50758795 and ordinary TDA gives 0.48493513. This supports the
projected coupling in the ordinary CIS comparison below. It tests
the TDA matrix only.

### Absorption from the mixed ground state

In `limitsset/h3-vel-{hs,gs}` the 11.035405 eV transition has length
strengths 0.255174595 (HS) and 0.231778156 (GS). The velocity strengths
are both 0.212258275. Translating all nuclei by (2.5, 1.3, −1.7) Å in
`sweep1/h3-shift-{hs,gs}` leaves the issue in place. Dropping the
MO-diagonal contribution in `mainset/h3-gs` reduces the largest length
error from 0.02340 to 0.000279 but does not explain it fully.
Velocity strengths can differ too. The third transition in
`limitsset/ch2-vel-{hs,gs}` has values 0.018326906 and 0.018864872.

The smaller `minimalset/h3c-ia-{hs,gs}` example isolates three CSFs.
The reference has occupations (2,1,0). The scalar excitation and its
orthogonal spin coupling both have (1,1,1). Write $g,x$ for the real
initial and final CI vectors. Orthogonality fixes the diagonal term
of the position matrix element and only the scalar CSF connects to
the reference by a one-body spin-free operator. This gives

$$
 \mathbf r_{gx}=\sqrt{2}(g_0 x_{ia}+g_{ia} x_0)\mathbf r_{02}
       +g_0 x_0(\mathbf r_{00}-\mathbf r_{22}).
$$

The [three-state test](../tests/test_rocis.py) verifies the formula
against the transition density within $10^{-12}$ atomic units. The
two reconstructed strengths are 0.05112974 and 0.73126052. HS gives
0.051130551 and 0.731259820. GS gives 0.052580394 and 0.729907418 at
the same printed gaps. This points to a problem with GS transition
strengths for these inputs. The precise internal term is unresolved.

### Lower spin in an open-orbital window

The original HS and GS lower-spin spaces generally have different
dimensions. Even for CH₂/STO-3G the all-orbital dimensions are 20 and
25. To isolate a test, restrict both sides of `OrbWin` to the $s$
singly occupied MOs. With $M=S-1$ the entire CAS($s$,$s$) consists
of the projected lower-spin sector plus one zero-gap component of the
reference multiplet. Independent PySCF CASCI eigenvalues agree within
$10^{-10}$ for CH₂, NH, N, LiH, Be, B and BeH. The GS gaps agree within
$9.21\times10^{-8}$ in these seven `limitsset/*-open-gs` controls.

| System in STO-3G | GS gaps | HS gaps |
|---|---|---|
| CH₂ | 0.05266864, 0.11501152, 0.25106335 | 0.02633432, 0.05750576, 0.12553167 |
| NH | 0.08223704, 0.08223704, 0.16447407 | 0.04111852, 0.04111852, 0.08223704 |

The HS values here are half the GS values within rounding. For two
singly occupied orbitals $u,v$ the unmixed open-shell singlet and
triplet differ by $2(uv|vu)$ from exchange alone. Evaluating this
integral on the two NH open orbitals gives 0.08223703694. The
complete CAS test also includes both doubly occupied configurations.
These controls favor GS in this limit. A global factor of two would
fail for more general windows.

### Lower spin with external orbitals

In `sweep1/ch2-*-gs` only `NRoots` changes. The projected lowest singlet
gap in the 25-CSF singles space is 0.05889975717. ORCA used
`ETol 1.e-10` and `RTol 1.e-8` throughout.

| NRoots | First GS singlet gap | Last printed maximum residual |
|---:|---:|---:|
| 3 | 0.04920885 | 0.00044208 |
| 4 | 0.05873345 | 0.00045638 |
| 5 | 0.05915184 | 0.00045161 |
| 6 | 0.05910116 | 0.00549562 |
| 10 | 0.05910114 | 0.03633524 |
| 12 | 0.05910114 | 0.03633523 |

The driver reports convergence of energies. The last residual printed
can precede the final iteration and is a maximum over the block.
It cannot establish the final residual for an individual state. The
change of the lowest gap with root count is itself a reproducibility
issue. In `mainset/n-gs` the two lower-spin dimensions are both 164,
yet the lowest gaps are 0.02975428 (GS) and 0.11851735 (projection).
The last printed maximum residual is 0.00561870.

Equal dimensions alone cannot establish equal Hamiltonians. The
[spatial singles truncation](M3_ROCIS.md#orbital-and-spin-spaces)
can itself depend on the open-orbital basis. We report the differences
as diagnostics and provide `lower_space='complete'` to check that
dependence. Neither changing this space nor rescaling the energies
is justified as a general correction to the ORCA results.

## Selected canonical orbitals in TDA and full TD gradients

[The orbital-window checks](M3_TD_WINDOW_GRAD.md#orca-700-cross-check)
cover 313 ORCA 7.0.0 jobs. Five core-triplet calculations terminated
normally and printed a gradient after Davidson reached its iteration
limit. They are excluded. The replacement six-root series converged.

For bent HCN with `OrbWin[0] = 2,5,8,12`, the printed TDHF triplet
gradient differs from reoptimized ORCA energies by up to
0.0159116 Eh/bohr. The printed dipole differs from independent field
slopes by up to 0.0489561 e bohr. The canonical rotation response gives
agreement with these energy derivatives to 4.32e−8 and 7.05e−8,
respectively. The water RHF control including every orbital pair agrees
within 2.68e−9 Eh/bohr on the tested axis.

The exported HF densities locate the largest change in their
occupied–virtual block. A [source-term hypothesis](M3_TD_WINDOW_GRAD.md#a-test-of-the-rhf-orbital-equation)
from water predicts four independent HCN gradient discrepancies to
1.40e−8 Eh/bohr without adjusting parameters. This is evidence about
the outputs. It does not establish how the program implements that
term, and the same simple expression is insufficient for hybrid DFT.

## High-spin ROHF CIS and RPA

**Assessment.** The ORCA 7.0.0 Linux AVX2 results for the tested
high-spin determinants appear to place one coupling in the wrong block
for spin-scalar orbital response. Interchanging only that coupling between
$A$ and $B$ reproduces the printed spectra. It also violates independent
determinant projections and imaginary orbital curvatures. We therefore
retain the [projected equations](M3_ROHF_CIS.md) in Electrolites. The
experiments identify the numerical difference. They cannot establish
the source-code cause or rule out an undocumented alternative model.
The [ORCA manual §5.7.3.1](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html#restricted-open-shell-hartree-fock-references)
describes the orbital-rotation space and the CIS and full RPA options.
The [scalar limit of ROCIS](#two-ways-to-request-scalar-singles)
now gives a second ORCA implementation of the CIS problem with
the same SCF energies. It supports the projected TDA matrix.

### Where the difference appears

Write $i,u,a$ for a doubly occupied, singly occupied and empty orbital.
The directions $i\to u$ and $u\to a$ act on beta and alpha electrons
respectively. They have unit norm. Slater–Condon rules give a Coulomb
coupling $J=(ui|au)$ between the two single excitations in $A$.
They share neither a hole nor a particle of the same spin. In $B$ the
two orders of applying the spin-free generators also give a single
$i\to a$ excitation, once with each spin and opposite signs. Consequently

$$
 A_{iu,ua}=J,\qquad
 B_{iu,ua}=J+\tfrac12(F^\beta-F^\alpha)_{ai},\qquad
 (F^\beta-F^\alpha)_{ai}=\sum_{x\in S}(ax|xi)
$$

with $S$ the set of singly occupied orbitals. At stationarity
$(F^\alpha+F^\beta)_{ai}=0$. For **one** open orbital this predicts
$A=J$ and $B=3J/2$ at this entry, with no adjustable coefficient.

Three distorted H₃ doublets and a triplet H₄ in STO-3G have only three
or five rotations. All roots and all coefficients were printed with
`TPrint 1e-12`. We recovered the matrices directly from the ORCA output.
With states along rows, $\Omega$ the diagonal matrix of printed excitation
energies, $P=X+Y$ and $Q=X-Y$, the reconstructions are

$$
 A_{\rm CIS}=X^T\Omega X,\qquad
 A+B=Q^T\Omega Q,\qquad A-B=P^T\Omega P.
$$

The table uses magnitudes in Hartree to remove arbitrary orbital signs.
For H₄ it shows the first of the two shared-orbital entries. H₄ tests
the full spin-Fock difference, since the single-open-orbital ratio no
longer applies.

| Case | Projected A | Projected B | ORCA CIS A | ORCA RPA A | ORCA RPA B |
|---|---:|---:|---:|---:|---:|
| tiny/h3 | .005021336 | .007532004 | .007531992 | .007531998 | .005021334 |
| tiny/h3b | .001721038 | .002581558 | .002581560 | .002581562 | .001721066 |
| tiny/h3c | .035472355 | .053208532 | .053208498 | .053208508 | .035472334 |
| tiny/h4 | .005443338 | .016270778 | .016270679 | .016270676 | .005443303 |

Across the four complete inversions, all other entry magnitudes agree
within $2.64\times10^{-7}$ Hartree. In `tiny/h3c` the discrepancy in
a single entry is 0.017736 Hartree. The largest CIS root difference
in this three-dimensional example is 0.017711 Hartree.

### Two independent tests

1. The [benchmark](../benchmarks/rohf_cis.py) constructs the normalized
   spin-summed singles as vectors in the full determinant space. It acts
   with the Hamiltonian on each vector and on the reference. Across all
   seven STO-3G systems the largest absolute errors of the production
   matrices were $1.69\times10^{-14}$ and $1.24\times10^{-11}$ Hartree
   for $A$ and $B$. Each vector retained the reference eigenvalue of
   $\hat S^2$.
2. The same seven systems were tested by recomputing the determinant
   energy with complex unitary rotations and explicit Coulomb and
   exchange integrals. Half the second derivative along each axis and
   each pairwise sum gives the full mixed curvature by polarization.
   Richardson extrapolation at 0.008 and 0.004 gave maximum errors of
   $1.65\times10^{-9}$ Hartree for real rotations and
   $1.73\times10^{-9}$ for imaginary rotations. A real rotation sees
   only $A+B$ and cannot distinguish the two placements. Interchanging
   the entries changes $A-B$ and misses the imaginary curvature by up
   to 0.05849 Hartree in NH₂. Li/STO-3G is a null control for the term.

### Spectra and exclusions

The initial 48 jobs used conventional integrals, `NoFrozenCore`,
`VeryTightSCF`, `ETol 1.e-11` and `RTol 1.e-9`. We compared 22 CIS and
20 RPA spectra with matched references, using 122 and 109 positive
frequencies respectively. Ground energies agree within
$1.56\times10^{-9}$ Hartree. We used the printed six-decimal eV columns
and 27.211386245988 eV per Hartree. The comparison is by energy order,
with oscillator strengths summed within consecutive degenerate groups
(gap at most $10^{-6}$ Hartree). The following are **maximum absolute**
differences. A reordering of bright and dark states can make a strength
difference large.

| Calculation against ORCA | Energy (Hartree) | Length strength | Velocity strength |
|---|---:|---:|---:|
| Projected CIS | .0318811 | .149286 | .110808 |
| Projected RPA | .0228955 | .718059 | .458705 |
| Diagnostic interchange, CIS | 6.39e-7 | 2.46e-6 | 4.73e-6 |
| Diagnostic interchange, RPA | 6.64e-7 | 2.47e-6 | 4.80e-6 |

The largest energy differences occur in He₂⁺/def2-SVP. The same
diagnostic was used for every molecule, with no energy shifts or
parameter fitting. It appears only in the benchmark.

* **OH** defaults to a group of three electrons in two orbitals in
  these ORCA runs (occupation 1.5, dimension 76). We excluded these two
  spectra. Following the [ROHF options](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/hftype.html#rohf-options),
  `ROHF_Case HighSpin` with `ROHF_NEl[1] 1` produces four doubly
  occupied orbitals and one singly occupied orbital, dimension 74.
  In this matched RPA calculation we retained ORCA's 0.000021 eV line in
  the data and compared its next five roots. The smallest eigenvalue
  of $A+B$ is $4.42\times10^{-12}$ Hartree and our solver removes the
  null rotation.
* **H₂⁺** has zero doubly occupied orbitals. Both ORCA jobs terminated
  in CIS with `TMatrix::CopyBlock: Invalid subblock requested` and an
  upper column bound of −1. The single-electron identity $B=0$ and
  the exact one-body excitation gaps provide a separate check.
* **O₂ RPA** failed during subspace rebuilding. The projected minima
  of $A+B$ and $A-B$ are −0.014899 and −0.003900 Hartree. This reference
  is unstable and the solver raises.
* **H₄/def2-SVP RPA** exhausted the Davidson iterations. The projected
  blocks have minima above 0.26 Hartree. A separate CIS/RPA pair with
  `ETol 1.e-7` and `RTol 1.e-6` converged. The diagnostic RPA root
  differences were below $1.15\times10^{-7}$ Hartree. These two reruns
  are separate from the initial statistics.

### Orbital windows

For the tested ROHF inputs, ORCA echoed `OrbWin` but printed complete
shell ranges. In NH₂ and triplet CH₂ with def2-SVP, `OrbWin[0] = 1,-1,-1,-1`
would remove the first donor in an inclusive MO window. Keeping only
the open donors or requesting only doubly occupied to empty excitations
offers stronger tests. The following dimensions count scalar rotations.

| Window | NH₂ requested | NH₂ printed | CH₂ requested | CH₂ printed |
|---|---:|---:|---:|---:|
| Full | 99 | 99 | 101 | 101 |
| Remove first donor | 79 | 99 | 80 | 101 |
| Only open donors | 19 | 99 | 38 | 101 |
| Doubly occupied to empty | 76 | 99 | 57 | 101 |

All 24 supplementary ROHF runs reproduced every printed energy and both
strengths of the corresponding full-space six-root calculation. These
include omitting `NoFrozenCore`, setting both operator windows explicitly,
and using only the first operator. Six RHF water controls at the
`base/h2op` geometry showed that the same first-donor restriction
reduces the dimension from 95 to 76 in CIS and RPA. This is evidence
of a limitation of the tested ROHF path. The [general orbital-window
instructions](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
do not establish how every ROHF occupation group should be handled.
Check the printed ranges before assuming that a core was frozen.
Electrolites applies the requested window directly to the pair list.

### Reproduction

The [fixture](../benchmarks/data/rohf_cis_orca7.json) includes exact
decks, dimensions, energies, strengths, failure labels and the complete
small-system vectors. The [extractor](../benchmarks/rohf_cis_orca.py)
also generates the 30 window probes. From the repository root use

```bash
python -m benchmarks.rohf_cis tiny/h3c tiny/h4
python -m benchmarks.rohf_cis > audit.jsonl
python -m benchmarks.rohf_cis_orca --write controls
```

Run ORCA 7.0.0 on `calc.inp` inside each of the 80 job directories,
saving stdout in `calc.out`. Check the termination message even for
zero process exit status. The following commands extract the 50 paired
calculation outputs and report the supplementary window checks.

```bash
python -m benchmarks.rohf_cis_orca --read controls > results.json
python -m benchmarks.rohf_cis_orca --ranges controls > ranges.json
```

## Dipole derivatives in excited-state frequency jobs

**Scope.** In the ORCA 7.0.0 Linux AVX2 HF/def2-SVP cases below,
the `$dipole_derivatives` block and the associated IR intensities
follow the **ground** state even when the frequency calculation selects
a CIS state. This is an observed output limitation. The
[Hessian](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html#excited-state-hessian)
and [vibrations](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vibrations.html)
sections do not establish a guarantee for the selected-state dipole
derivative in these jobs.

At separate stationary geometries of LiH S₁ and S₄ the stretch
intensities in `Freq` **and** `NumFreq` are 252.07 and 255.51 km/mol.
Their dipole derivatives agree with SCF controls at the same positions.
Three ORCA-only estimates of the H-z dipole derivative from relaxed
dipoles, field-dependent gradients and mixed total energy differences
give −0.654500 and −0.074770 instead. These correspond to 474.46 and
6.19 km/mol with the masses in `calc.hess`. `KeepDens` and `UPop`
controls leave the discrepancy in place. The `NumFreq` stretches,
840.59 and 838.87 cm⁻¹, agree with the independent analytic curvatures.

The [75 new calculations and existing 75 field probes](M3_TDA_IR.md#orca-700-dipole-derivatives)
also check all 27 Cartesian components in water S₁, S₂ and T₁.
Halving the numerical step takes the `NumFreq` dipole derivatives
closer to the **same** ground-state block for all three roots. The
selected-state field derivatives differ from it by up to 6.88 atomic
units. Use explicitly selected relaxed dipoles or gradients under fields
to check IR intensities independently of a Hessian comparison.

### Full TDHF with numerical frequencies

The [102-job full TDHF check](M3_TD_HESSIAN.md#orca-700-controls)
uses two stationary LiH geometries and three states of water, all
with def2-SVP and no orbital truncation. In ORCA 7.0.0, extrapolating
the two `NumFreq` steps reproduces the analytic Hessians to
8.39 × 10⁻⁸ Eh/bohr². Yet the numerical dipole derivatives at
0.001 bohr differ from the ground-state `Freq` derivatives by at most
1.27 × 10⁻⁷ a.u. The largest discrepancy against the selected excited
state is 7.02 a.u.

For LiH S₁ and S₄, the printed IR intensities are 254.40 and
255.37 km/mol. Independently requested relaxed dipoles at displaced
geometries, selected-state forces under electric fields and mixed
energy differences all support 414.90 and 5.52 km/mol using the same
masses. This identifies a specific output inconsistency. The internal
source of the numerical frequency dipole block is unknown.

### Spin-conserving open-shell TDHF and TDA

The [212-job open-shell check](M3_UTD_HESSIAN.md#orca-700-checks)
uses UHF/def2-SVP NH₂ root 1 and CH₂ root 2. The full and TDA
`NumFreq` Hessians extrapolate to within 1.50e-5 Eh/bohr² of
independent analytic derivatives. The N_y diagonal for NH₂ TDA
is 0.07700707 in `Freq`, 0.59846621 in `NumFreq` at 0.001 bohr,
0.59846576 from four separate gradients and 0.59846572 here.

For both molecules, both theories and both steps, all entries of
the numerical dipole derivative matrix equal the corresponding
ground-state `NumFreq` entries. For CH₂ full TDHF the C_y derivative
of μ_y is −0.056024 in that block. Independent ORCA dipoles,
field-dependent forces and mixed energies give +9.999218,
+9.999235 and +9.999228, respectively, against +9.999223 here.
Across 196 energy and gradient jobs the smallest tracked overlap
is 0.999133. This evidence concerns the tested frequency outputs.
The internal cause remains undetermined.

## Singlet CIS and TDA Hessians

The [extended set of 104 ORCA jobs](M3_TDA_HESSIAN_XC.md#orca-700-controls)
also covers CAM-B3LYP, ωB97X, TPSS, TPSSh and M11. For H₂O/def2-SVP,
the analytic singlet O-y curvature differs from the derivative of ORCA's
own gradients by 0.026–0.279 Eh/bohr² with DefGrid3. Changing the step
from 0.004 to 0.001 bohr changes that derivative by less than 2.4e−5.
After matching the grids the M11 values are 0.700933 and 0.420310,
respectively. Root fingerprints and central energies agree. This issue
persists with the tested range separation and kinetic-energy-density
terms. The triplet controls used numerical differentiation.

**Assessment.** In the ORCA 7.0.0 Linux AVX2 build, analytic `Freq`
gave inconsistent singlet curvatures for the cases below. The evidence
supports a defect in the tested analytic path. Independent ORCA gradient
and energy differences agree with each other much more closely than
with `Freq`. The results do not identify the responsible term in ORCA.
For these cases we recommend checking frequencies with `NumFreq` and
verifying root identity and step convergence. The
[ORCA 7 manual §5.7.18](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html#excited-state-hessian)
describes the analytic singlet calculation and numerical fallback for
triplets. All four triplet `Freq` controls printed the fallback warning
and ran `ORCA NUMERICAL FREQUENCIES`. We exclude them from the defect
assessment.

### A test at two stationary points

Use LiH, RHF/CIS, def2-SVP, no frozen core, no RI, no COSX and six
roots. The two [independently located minima](M3_EXCITED_IC.md) have
Li at the origin and H on the positive z axis. For each geometry the
ORCA `Freq` and `NumFreq` total energies agree within $3\times10^{-12}$
Hartree. The excited-state gradient norms are $2.13\times10^{-8}$ and
$7.4\times10^{-9}$ Hartree/bohr. The following values come directly
from the ORCA Hessians and frequency outputs. The numerical step is
0.002 bohr.

| State | Distance (bohr) | Analytic Hzz | Numerical Hzz | Analytic cm⁻¹ | Numerical cm⁻¹ |
|---|---:|---:|---:|---:|---:|
| S₁ | 3.55653244535 | 0.016398918 | 0.023536065 | 701.66 | 840.59 |
| S₄ | 3.62055809177 | 0.016932328 | 0.023439416 | 712.98 | 838.87 |

Hzz is the H atom's axial Cartesian diagonal in Hartree/bohr² before
mass weighting. A mismatch in this element already exists before normal
mode projection. It persists at both minima, where a torque from an
off-equilibrium gradient cannot account for it. The two ORCA frequencies
differ by 138.93 and 125.89 cm⁻¹ respectively. The
[Electrolites analytic calculation](M3_TDA_HESSIAN.md) gives curvatures
0.023536018 and 0.023439371 Hartree/bohr². Frequency comparisons between
programs also depend on isotope masses.

### Differentiating ORCA's own single points

At fixed geometry use four roots and independently run `EnGrad` at zero
and both signs of 0.001, 0.002, 0.004 and 0.008 bohr along coordinate
$q$. Read the same excited-state energy and gradient component from
each `.engrad` file. The two estimates are
$[E(h)-2E(0)+E(-h)]/h^2$ and $[g_q(h)-g_q(-h)]/(2h)$.
All three columns below use ORCA alone and the same basis, root,
integration grid and tightened SCF settings. Units are Hartree/bohr².
The two difference columns use $h=0.002$ bohr.

| Molecule, model, root | Coordinate | Analytic | From energies | From gradients |
|---|---|---:|---:|---:|
| LiH, HF, S₁ at 1.60 Å | H z | 0.049030 | 0.058240 | 0.058240 |
| H₂O, HF, S₁ | O y | 0.045824 | 0.136944 | 0.136945 |
| H₂O, HF, S₂ | O y | 1.273798 | 1.171717 | 1.171712 |
| H₂CO, HF, S₁ | C z | 1.073203 | 1.095403 | 1.095404 |
| H₂O, LDA/VWN5, S₁ | O y | 0.487507 | 0.377259 | 0.377218 |
| H₂O, PBE, S₁ | O y | 0.518450 | 0.383641 | 0.383635 |
| H₂O, PBE0, S₁ | O y | 0.395254 | 0.303544 | 0.303531 |

The difference changes sign between the first two water singlets.
A common factor or a shift of the entire electronic energy scale cannot
explain the observations. For water S₁ at HF the gradient differences
at increasing steps are 0.1369370, 0.1369450, 0.1369768 and 0.1371042.
The two smallest steps extrapolate to 0.1369344. For comparison, the
analytic Electrolites diagonal is 0.1369357. The energy differences
lose digits at small steps. In DFT the finite grid also affects the
comparison, but a similar mismatch is present for HF without XC.

### Changes of settings and orientation

The [stored inputs and matrices](../benchmarks/data/tda_hessian_orca7.json)
include four HF singlet controls with `NumFreq`, a cyclic permutation
of the Cartesian axes, a translation by (3, −1, 2) Å, reversed atom
order, eight requested roots, the default orbital window, the default
CP-TDDFT tolerance and a simplified TD input. We transformed rows and
columns back to the original coordinate and atom order. The simplified
input keeps tight SCF settings and removes the custom response thresholds.

* For both water singlets, changing axes, translating the molecule
  and reversing the atom order each changed the analytic matrix by less
  than $4\times10^{-9}$ Hartree/bohr². Increasing the number of roots
  changed it by less than $1.2\times10^{-6}$. Removing the explicit
  orbital window left all four HF results unchanged at file precision.
* The simplified TD input still gave water O y curvatures of 0.053811
  and 1.280883. The choice of response tolerance can move a result
  appreciably. On formaldehyde even a translation changed a component
  by 0.00383 Hartree/bohr². The analytic discrepancy there reaches
  0.108 Hartree/bohr².
* With the tightened SCF settings, ORCA `NumFreq` at 0.002 bohr and
  the independent analytic [TDA Hessian](M3_TDA_HESSIAN.md) agree
  within $9.4\times10^{-6}$ Hartree/bohr² over all four HF matrices.
  In the original `VeryTightSCF` calculations, decreasing the numerical
  step from 0.002 to 0.001 bohr changed some entries by up to 0.00402
  Hartree/bohr² across HF and DFT. The separate tightened calculations
  help distinguish this noise from the larger analytic discrepancy.

### A single singlet configuration

[Two-orbital controls](M3_CIS_SINGLE_CHANNEL.md) reproduce a discrepancy
with just one occupied and one virtual orbital. For HeH⁺ at 2.6 bohr
the raw axial `Freq` entry is **+0.02479525** Eh/bohr². ORCA energy
and gradient differences at ±0.002 bohr give **−0.04598575** and
**−0.04598576**, respectively. Independent primitive integrals and
implicit differentiation of the single RHF rotation give −0.04598645.
H₂ with identical s primitives agrees. Changing the exponent on just
one H suffices to produce a mismatch.

With both nuclei and basis functions held fixed, moving point charges
also reproduces a discrepancy. On twelve models the [orbital response
test](M3_CIS_SINGLE_CHANNEL.md#what-happens-with-the-basis-held-fixed)
accounts for the residual of the Q–Q Cartesian block to 8.27 × 10⁻¹²
Eh/bohr². The ground-state controls agree. The relation does not
explain all nuclear derivatives or establish the internal cause.

### Sensitivity to additional inline charges

The [multiorbital controls](M3_CIS_CHARGE_CONTROL.md) compare 756
curvature entries from nine geometries on S₁ and S₂. A generalization
of the two-orbital relation to full occupied and virtual blocks fails
on all 18 states. A revised expression including amplitude response
still fails on the 6-31G tests. Neither expression is used for energies
or derivatives.

In [LiH with two probes](M3_CIS_CHARGE_CONTROL.md#a-spectator-ring-with-zero-electronic-potential-in-this-basis),
six additional inline charges of alternating sign form a regular
hexagon about the molecular axis. In this s,p basis their contributions
cancel for every AO pair. At charge magnitude 10⁻⁷ the largest residual
AO potential element is 2.09e−18 Eh. After subtracting the known
classical curvature, the original Q2-z diagonal changes by +1.6732e−4
on S₁ and the Q1-x diagonal by +1.9765e−4 Eh/bohr² on S₂ in `Freq`.
Assigning zero to the six added charges restores the initial values
to 1e−14. The last printed CP-TDA iteration index changes from 2 to 1
for the nonzero charges.

The same subtraction applied to central differences of ORCA gradients
leaves the **entire** original 6×6 blocks invariant to 1.15e−9 Eh/bohr².
The minimum state overlap exceeds 0.99999979. The comparison uses
96 additional displaced `EnGrad` runs for the small ring charges and
a second geometry with two rings. These observations show sensitivity
to extra perturbations with no electronic effect in this basis.
The iteration index is a correlation. It does not establish the cause.

### Compensated motion of a nucleus and two probes

[124 new CIS jobs](M3_CIS_MOVING_BASIS.md) isolate paths with
vanishing first derivatives of the two canonical RHF orbital energies
and a chosen occupied–virtual rotation. In equal-exponent HeH⁺
with two inline charges the singlet `Freq` curvature along the
compensated direction is −0.1028543626 Eh/bohr². A scalar energy model
gives −0.1026310384, agreeing with ORCA gradient differences to
8.57e−11. A fixed-basis null direction in the same system has a
`Freq` discrepancy below 3.32e−12. This rules out explaining the
moving-basis differences solely by the rotation and gap-derivative
product. The molecular checks also include H₂CO, LiH and H₂O.

### Reproduce the Hessian comparisons

Run the [ORCA-only replay](../benchmarks/tda_hessian_orca.py) from the
project root. It prints all 28 pairs of independent differences. The
optional directory argument writes the 140 original input decks under a
new path. Each folder contains its own `calc.inp`. Run the executable
in that folder, with no prior orbital files, and check for normal
termination and the analytic or numerical banner. Compare the `$hessian`
block in `calc.hess`, the final excited energy and the corresponding
`calc.engrad` entries. The recorded `axis` is zero based in flattened
atom-major Cartesian order.

```sh
python -m benchmarks.tda_hessian_orca
python -m benchmarks.tda_hessian_orca --write /path/to/new/tda-controls
```

### Singlet Hessians with LR-CPCM

The inconsistency persists in ORCA 7.0.0 with a water continuum. The
[solvent controls](../benchmarks/data/tda_cpcm_orca7.json) use the same
distorted water geometry, basis, orbital window, four roots and tight
thresholds as the vacuum tests. Set `LRCPCM 1` and explicitly specify
`CPCMEq` in every job, including single points, to compare derivatives
of one energy definition. The [ORCA manual on LR-CPCM](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html#including-solvation-effects-via-lr-cpcm-theory)
explains the choice. All outputs confirmed the requested regime. The
solvent printout gives ε = 80.1510 and refractive index 1.3328.

The following **ORCA-only** test sets `%cpcm num_leb 110 end`.
All central and displaced single points retained 238 surface points.
Entries are the O y diagonal in Hartree/bohr². Both independent
differences use ±0.002 bohr. The numerical frequency job used the same
increment. The triplet rows serve as spin controls using only single points.

| Method and root | CPCMEq | Freq | NumFreq | From energies | From gradients |
|---|---|---:|---:|---:|---:|
| HF S₁ | false | 0.034091 | 0.216878 | 0.216873 | 0.216878 |
| HF S₁ | true | 0.056559 | 0.231410 | 0.231406 | 0.231410 |
| HF S₂ | false | 1.132564 | 1.044339 | 1.044340 | 1.044339 |
| HF S₂ | true | 1.113461 | 1.024701 | 1.024702 | 1.024701 |
| HF T₁ | false | — | — | 0.159473 | 0.159477 |
| HF T₁ | true | — | — | 0.159473 | 0.159477 |
| PBE0 S₁ | false | 0.353943 | 0.348537 | 0.348608 | 0.348582 |
| PBE0 S₁ | true | 0.368109 | 0.360247 | 0.360319 | 0.360293 |

For non-equilibrium HF S₁ we repeated the test with the default
charge density and five finer [Gaussian charge grids](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html).
Point counts are in the order negative displacement, center, positive
displacement. The last column subtracts the analytic value from the
gradient difference.

| Points per sphere | Retained points | Freq | From energies | From gradients | Difference |
|---|---|---:|---:|---:|---:|
| default | 315 / 315 / 313 | 0.034055 | 0.216882 | 0.216883 | 0.182828 |
| 110 | 238 / 238 / 238 | 0.034091 | 0.216873 | 0.216878 | 0.182787 |
| 194 | 393 / 393 / 391 | 0.032477 | 0.215511 | 0.215511 | 0.183035 |
| 302 | 571 / 571 / 571 | 0.033328 | 0.216596 | 0.216598 | 0.183270 |
| 434 | 795 / 795 / 795 | 0.034276 | 0.217451 | 0.217456 | 0.183180 |
| 590 | 1046 / 1046 / 1046 | 0.033997 | 0.217203 | 0.217212 | 0.183215 |
| 770 | 1345 / 1343 / 1343 | 0.032937 | 0.216122 | 0.216128 | 0.183191 |

The difference survives changes of resolution and remains large even
when the point count is unchanged. For fixed 110, the HF S₁ gradient
differences are 0.216871, 0.216878 and 0.216904 at steps 0.001, 0.002
and 0.004 bohr. The S₂ deviation has the opposite sign. The smaller
PBE0 deviation in this coordinate does not ensure agreement of the full
tensor. Its largest analytic versus numerical discrepancy is 0.0644
Hartree/bohr² in the non-equilibrium run. These observations reinforce
the concern about the analytic singlet path. They cannot isolate a
specific solvent term since vacuum results already disagree.

As a root check, the leading printed configurations for the 92 S₁,
36 S₂ and 28 T₁ jobs were respectively 4a → 5a, 4a → 6a and 4a → 5a
throughout. The smallest leading weight was 0.944118. The gap to
another printed root in the same spin sector was at least 0.011138
Hartree. These checks give no indication of a root switch. They are
weaker than wavefunction overlaps because the orbital labels alone
cannot prove that the underlying orbitals retain their character.

A [new 20-job replay](M3_TDA_POINT_HESSIAN.md#checking-the-orca-singlet-hessians)
also checks the occupied and virtual orbitals and CIS vectors directly
for non-equilibrium HF at 110 directions. The same-state absolute
overlaps with the center exceed 0.99961 and the opposite-state values
stay below 0.00699. Independent ORCA gradients at ±0.002 bohr reproduce
the **whole** O y columns of `NumFreq` within 3.48 × 10⁻⁶ Hartree/bohr².
The largest signed `Freq` minus `NumFreq` entries are −0.182787 for S₁
and +0.088225 for S₂, both on the O y diagonal. Removing the TD block
reduces the maximum absolute difference for the SCF state to 2.08 × 10⁻⁶.
These checks make a root switch or a general issue with the Cartesian
matrix convention unlikely.

For context, the [Electrolites calculation](M3_TDA_CPCM.md) at 110 gives
0.216624 for non-equilibrium HF S₁. The two programs use the same
nominal radii and dielectric parameters but retain different point
counts. The within-ORCA discrepancy requires no cross-program comparison.

Run `python -m benchmarks.tda_cpcm_orca` for all 53 comparisons. Add
`--write /path/to/new/cpcm-controls` to write all 156 inputs and
follow the frequency and single-point checks above. The JSON file
retains the energies, gradients, point counts and both types of Hessian
where calculated. The refinement series has analytic Hessians and
independent single points only. Run
`python -m benchmarks.tda_cpcm_orca --audit /path/to/completed/cpcm-controls`
with `calc.out` beside each input to verify the input set and print
the leading configurations and gaps. For triplets, count the requested
root within the triplet block of the output.

## ESD circular spectra with Herzberg–Teller terms

**Assessment.** The tests support two defects in these calculations.
The circular HT spectrum has the shape of a dispersion signal. In
circular fluorescence (CPF) the scalar rate also behaves as though the
term linear in the moment derivatives has the opposite sign. The
[Electrolites driver](M3_CHIROPTICAL.md) retains the signed transition
sum. Its benchmark reports the raw discrepancy and tests the alternative
line shape separately.

### A control that removes electronic-structure disagreement

We ran HSOH at RHF/TDA, def2-SVP, four roots, 0 K. Both surfaces have
the same Cartesian Hessian. Use an imposed 40000 cm⁻¹ gap, zero displacement,
parallel modes and purely Gaussian broadening with σ = 40 cm⁻¹. These
are deliberately constructed surfaces. All moments, including
the displaced values at ±0.01, come from the individual ORCA output.
The [check](../benchmarks/esd_ht.py) uses no PySCF electronic calculation,
optimized amplitudes, shifts or time propagation.

For a linear moment, only the vacuum and one-quantum final states have
nonzero matrix elements when the minima coincide. The vacuum gives the
constant Franck–Condon (FC) term. For mode j, the transition coordinate
matrix element is 1/√2, so the HT rotatory strength is
Im(d′ⱼ · m′ⱼ*)/2. Each such line has one signed coefficient and one center
at the gap plus the mode frequency for absorption or minus it for emission.
This follows directly from the transition sum in the
[ORCA ESD manual, §5.6.8](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/esd.html).
A complex electronic phase may affect a numerical derivative. It cannot
turn the Gaussian for an individual final state into an odd function.

For detuning u let z = u/(√2 σ). We evaluated both the normalized Gaussian
exp(−z²)/(√(2π) σ) and the odd function −√2 Dawson(z)/(π σ). The second
function is the dispersive quadrature of the same half-sided transform.
Both use **identical coefficients and photon factors**. The comparison
includes all six modes, so tails from neighboring lines are included.
The following errors are maximum pointwise differences divided by the
absolute peak of the ORCA **HT component**. The reference is twice the
1,048,576-point output minus the 524,288-point output on the same photon
grid. The two uncombined grids are also retained.

| Channel at coincident minima | Gaussian sum | Dispersion test |
| --- | ---: | ---: |
| Ordinary absorption | 0.00404% | 130.55% |
| Ordinary fluorescence | 0.00419% | 135.26% |
| Circular dichroism (ECD) | 201.75% | 0.05946% |
| Circular fluorescence (CPF) | 207.41% | 0.06640% |
| Circular phosphorescence (CPP), level 1 | 204.07% | 0.00152% |
| CPP, level 2 | 184.58% | 0.01688% |
| CPP, level 3 | 204.28% | 0.00599% |

In every row the Gaussian FC error is below 0.0002%. The discrepancy
is selective for the circular derivative contribution. A common intensity
scale, a handedness reversal or a finite electronic basis cannot explain
the change in the line shape.

### An internal rate check

For the first CPP level, integrate the printed total power spectrum divided
by photon wavenumber across the full file. In ORCA's emission units the
photon energy conversion cancels. The ordinary fluorescence run checks
that conversion on the same grid.

| Output in s⁻¹ | Coarse | Fine | Two-grid estimate | Independent Gaussian sum |
| --- | ---: | ---: | ---: | ---: |
| CPP 1, printed rate | 0.243474 | 0.243153 | 0.242832 | 0.242837 |
| CPP 1, integrated spectrum | −0.094983 | −0.095021 | −0.095058 | 0.242837 |
| Fluorescence, printed rate | 5182874 | 5177056 | 5171238 | 5171233 |
| Fluorescence, integrated spectrum | 5182873.63 | 5177056.07 | 5171239.62 | 5171233 |

The disagreement in sign survives doubling the time grid. A signed
photon rate can be negative. The issue is that the two representations
of the **same** rate give opposite signs. The Gaussian lines are well
inside the window. The closed-form integration of each line uses
the third moment ν³ + 3νσ². Dispersive tails make a window integral
sensitive to the endpoints.

### Reversing just one displacement

We moved the excited minimum along the 1122.208 cm⁻¹ ground mode by
k = ±0.45 in dimensionless units. For emission, the population of line
n is Poisson with mean k²/2. Dividing its linear coordinate matrix
element by its FC overlap gives k/2 + n/k for a moment expanded at
the ground minimum. Reversing k changes the interference between
the intercept and slope. It leaves the constant and slope-squared
contributions unchanged. The other modes still contribute one-quantum
sidebands. The sum includes n from 0 to 13.

| Signed displacement | Channel | ORCA rate, two grids (s⁻¹) | Transition sum (s⁻¹) | Reverse linear term (s⁻¹) |
| ---: | --- | ---: | ---: | ---: |
| +0.45 | FLUOR | 5893920 | 5893960 | 4424930 |
| −0.45 | FLUOR | 4424970 | 4424930 | 5893960 |
| +0.45 | CPF | 45163.1 | 28978.2 | 45162.2 |
| −0.45 | CPF | 28978.6 | 45162.2 | 28978.2 |

The FLUOR and CPF inputs use the same geometries and electric moments.
Their printed K vectors for +0.45 are −0.45 and +0.45 respectively.
Different coordinate definitions are permissible if all derivatives
are transformed consistently. A mode phase change must reverse both
the projection and the slope, preserving the result. Here only CPF
requires the reversed linear term. Combining that sign with the
dispersion test reproduces both displaced CPF HT spectra within
0.011% of peak. The sign and the line shape are independent findings.

### Implications for the original seven spectra

On the original, displaced, finite-temperature cases, the maximum
raw full-spectrum discrepancy is 165.6% of peak and the signed rate
discrepancy reaches 415.2%. Replaying the printed moments with the
**same physical transition sum** as the independent CPU calculation
reduces the maximum spectral difference to 0.008% for the four singlet
profiles with supplied Hessians. For the three CPP levels the maximum
is 1.084% using raw displaced phases and 0.536% after aligning each
pair of printed moments to the reference pair. A rate difference up
to 1.59% remains. The electronic calculation uses actual state
overlaps. Moment alignment is a sensitivity test and can be ill-defined
for a dark state. The smaller differences still need investigation.

Three additional automatic vertical-gradient ECD outputs for HSOH and
the two peroxide orientations give the same first magnetic component
−10−10i followed by two zeros. This looks like an unset value. The
[comparison](../benchmarks/chiroptical.py) rejects it. Paired ECD
controls use the corresponding ORCA CPF magnetic moment as an explicit
input. Treat those controls as conditional.

### Reproduction

The [fixture](../benchmarks/data/esd_ht_orca7.json) includes exact input
decks and Hessians, printed moment pairs, spectral samples on both grids
and rates integrated before subsampling. The first block runs offline.
The plot requires Matplotlib. The last command runs the independent
electronic calculations and retains the original comparison.

```bash
python -m benchmarks.esd_ht
python -m benchmarks.esd_ht --plot /tmp/esd-ht.png
python -m pytest -q tests/test_esd_ht.py
python -m benchmarks.chiroptical --compare-moments aligned
```

For a fresh run set `ORCA` to the absolute executable path and `D` to
an empty directory. Each geometry is run on two time grids. The
second extraction below retains every photon sample.

```bash
python -m benchmarks.esd_ht --write-inputs "$D"
for d in "$D"/{null,shift}/*; do
    (cd "$d" && "$ORCA" calc.inp >calc.out) || exit 1
done
python -m benchmarks.esd_ht --extract "$D" --full-grid --data "$D/full.json"
python -m benchmarks.esd_ht --data "$D/full.json"
```

## Earlier ORCA observations

Run `python -m benchmarks.orca7_checks` to recalculate the following
six checks from the unmodified reference data. The
[script](../benchmarks/orca7_checks.py) needs only Python and NumPy.
The numerical observations are reproducible without an ORCA installation.

| Evidence from ORCA 7.0.0 | Interpretation and independent check |
| --- | --- |
| [H₂S triplet TDHF gradient](M3_TRIPLET_GRAD.md). The analytic S y derivative is −0.135535992 Eh/bohr. Central differences of ORCA energies at 0.0002 and 0.0001 bohr both give −0.139827855. | The discrepancy is 0.004292 Eh/bohr and persists with tighter SCF. Electrolites gives −0.139827849. Use the energy differences for this component. |
| [NH₂ static hyperpolarizability](M3_MULTIPOLE_RESPONSE.md). LibXC TPSS and TPSSh give βzzz of −9.25 million and −52.81 million a.u. Permuting indices changes components by 85298 and 241726. | Static energy derivatives should be symmetric. ORCA finite-field dipoles give −29.26395 and −27.85720, with permutation errors below 0.00286. The analytic values are unreliable for these inputs. |
| [Water O 1s second-order velocity table](M3_OPS.md). Changing the origin changes the third RHF TDA entry from 0.05716219881 to 0.05717239684. | The table is labeled origin independent. The gap and ordinary velocity strength are unchanged. Full plane-wave strengths agree between codes within 4 × 10⁻¹⁰ on this line. |
| [Open-shell transient dipoles](M3_UXAS.md). For NH₂ UHF roots 2 → 4, translating the origin changes the length strength from 0.00011230 to 0.23525414. | Orthogonality cancels a constant shift of the position operator. The velocity and plane-wave strengths are invariant. Four molecules show the effect. The documented spin-block overlap model explains the trend empirically. |
| [Transient absorption with ECPs](M3_ECP_TRANSIENT.md#open-shell-transient-length-strengths). Moving the electric origin changes TeO 2 → 4 from 0.151993212 to 0.447048324. | The velocity strength is unchanged. The empirical spin overlap term predicts the native length results within 10⁻⁷ for 60 IO and TeO pairs. The orthogonal singles contraction remains invariant. |
| [Frozen-core IP-EOM Dyson export](M3_UEOM_DYSON.md). For NH₂ the printed alpha hole indices are 3, 4, 4. The largest exported MO components are 2, 3, 3. Beta shows the same one-position offset. | With all electrons, indices agree. Restoring a zero core row raises the frozen-core overlaps above 0.9985. This suggests an export indexing issue. The test does not validate pole strengths. |
| [H₂ fluorescence](M3_VIBRONIC.md). Of 18 rigid translations, ten gave 1.876299 × 10⁹ and eight gave 4.579361 × 10⁹ s⁻¹. | The product of the dipole and derivative changes sign between groups. Translation leaves the stretch physics unchanged. Independent dipole norms and transition-density tracking support the higher group after grid extrapolation. |

An additional [frozen-core EOM gradient trial](M3_EOM_GRAD.md) for
water gave −0.083842011 Eh/bohr analytically and +0.13915504 by energy
differences. That unsupported setup is excluded from the scored reference
set. It is documented separately from the six fixture checks.

## Differences that need other explanations

* [Hirshfeld populations](M3_POPULATION.md) depend on the pro-atom
  profiles. Changing the Cu configuration alone reduced a 0.193 e
  discrepancy to 0.0144 e. For KBr the remaining 0.000215 e difference
  is comparable to ORCA's own integrated electron-count error. For
  [EOM populations](M3_EOM_POPULATION.md) the printed Hirshfeld table
  matches the exported SCF density within 0.00000249 e. Comparing it
  with the relaxed excited density would introduce a 0.382 e difference
  on water.
* [HFLD and LED](M3_HFLD_PAIR_DOMAINS.md) depend on localization
  and discrete pair selection. Identical Ne···He inputs gave one strong
  pair four times and zero once. Tighter virtual localization brings
  three He-cluster LD differences below 9 nEh. For the water dimer
  a residual 27.22 nEh persists even after tightening. Its cause is open.
* [Internal conversion](M3_NONRADIATIVE.md) with a fixed gap can differ
  by over 30-fold when the two water stretches exchange order. With
  full mode mixing the ammonia controls agree within 0.0001%. Keep the
  original and mode-matched cases separate.
* [Raman](M3_RRAMAN.md) HOF errors fall from 34.05% to 0.60% on
  increasing the time grid from 32768 to 2097152. The separate unequal-
  frequency water USEJ discrepancy needs further analysis. Projected
  transformations also have a Jacobian convention.
* [VCD intensities](M3_VCD.md) show an empirical scale ratio of
  0.9938223 on 21 RHF lines. Its cause remains open. No such factor is
  applied to the physical results. The [additional 101 lines](M3_VCD_RESPONSE.md)
  preserve all signs, including changes of kinetic-energy model. The raw
  maximum normalized strength difference with a common Hessian is 0.625%
  or less. Check which tau model the program actually prints. ORCA 7.0.0
  defaulted to the ad-hoc model in these VCD jobs and gave the same six
  TPSS peroxide lines with explicit GI. On the radical cation, asking for
  Dobson changed the 949.825 cm⁻¹ strength from −915.31 to −1023.18.
  The same report gives the grid sweep, including two unsupported angular
  orders which stopped at startup with exit status zero.

## ASA executable controls

The `orca_asa` binary shipped in the ORCA 7.0.0 Linux AVX2 distribution
prints a legacy support warning. The following runs used that binary
with one CPU thread. The process return codes were recorded separately
from the output files. The [ASA comparison](M3_ASA.md) uses only
completed simulations.

* **Single Gaussian fit.** The `gauss` input from
  [the benchmark](../benchmarks/data/asa_orca7.json) generates
  361 points at 15800–23000 cm⁻¹ from one band at 18500 cm⁻¹,
  σ = 360 cm⁻¹ and μ = 0.85 a.u. Fitting that data from 18565,
  324 and 0.765 with `AbsFit`, Simplex, Ext and `MWADRelTol 1e-5`
  reaches the convergence report, then exits with SIGSEGV while
  evaluating absorption at the experimental points. Disabling weight
  adjustment or freeing only the energy gives the same failure.
  Adding a fixed, zero-dipole second band at 22200 cm⁻¹ with σ = 335
  gives a normal exit even though it contributes no absorption.
  This suggests that the number of state rows matters. The location of
  the underlying fault is unknown. The original one-band problem is
  well defined and the independent fit recovers the energy and width.
* **Zero homogeneous damping in a Raman scan.** At γ = 0 and σ = 160
  cm⁻¹ the one- and two-mode IMDHO inputs exit with SIGSEGV on the
  first Raman state. Both finish in absorption-only mode and both
  finish with γ = 80 cm⁻¹. The convolution of squared resonant poles
  can be singular in this limit. The actionable failure is an unhandled
  input condition. Electrolites rejects zero damping on this path.

The separate `ORCA7-ESD-HT-ASA.zip` archive contains the complete
decks, experimental point files, logs and subprocess status records
under `verified/fits_std/gauss`, `verified/change` and `verified/checks`.
The original ESD calculations are under `null`, `shift` and `auto`.
Run `sha256sum --check SHA256SUMS` from the extracted directory.

## ASA interference and frequency changes

The single-threaded Linux AVX2 `orca_asa` distributed with ORCA 7.0.0
prints a legacy support warning. Of the [40 input decks](../benchmarks/data/asa_surfaces_orca7.json),
33 completed. We used 17 for fits, three for symmetry and linewidth
controls, and 13 to investigate interference with Gaussian broadening.
The seven failures have separate status records.

### Negative total resonance Raman intensities

The `split` IMDHO input has two parallel x dipoles of 0.85 a.u. at
18500 and 18600 cm⁻¹ with Lorentzian half widths of 140 cm⁻¹.
For modes at 740 and 1220 cm⁻¹ the displacement vectors are
$(0.70,1.10)$ and $(-0.70,-1.10)$. Only the **second** electronic gap
has a Gaussian width. This removes any dependence on assumptions about
correlation between fluctuating gaps.

The following values come directly from the two output tables for
fundamentals, overtones and combinations. Each row counts all negative
samples across five profiles from 15800 to 23000 cm⁻¹. `CAR 0.8`
rescales the block by a positive factor. The minimum in `split` and
`split-fine` is in the **total** 1220 cm⁻¹ fundamental (`asa.o1.dat`).

| Deck | σ₂ (cm⁻¹) | Points per line | Negative values | Minimum | Block peak | Minimum / peak |
|---|---:|---:|---:|---:|---:|---:|
| `split-zero` | 0 | 241 | 0 | 0.001515 | 13246.544854 | +0.000011% |
| `split-mid` | 80 | 241 | 20 | −37.671101 | 12587.808605 | −0.2993% |
| `split` | 160 | 241 | 56 | −628.473897 | 11616.680571 | −5.4101% |
| `split-fine` | 160 | 961 | 223 | −652.161065 | 11664.126343 | −5.5912% |

Reducing the spacing from 30 to 7.5 cm⁻¹ resolves a deeper minimum
at 18635 cm⁻¹ instead of 18650 cm⁻¹. Restricting both grids to the
common points and normalizing each subset by its peak gives a maximum
difference below $9\times10^{-11}$. Moving the second state to
18700 cm⁻¹ and widening it to 240 cm⁻¹ (`split-wide`) still gives
19 negative samples. Exchanging the states in a separate control
(`diffparallel` and `diffswap`) leaves the printed profiles identical.

For one fixed amplitude $a$ and one fluctuating amplitude $b$, the
intensity for parallel dipoles, up to positive factors, is

$$
 \mathbb E|a+b|^2=|a|^2+\mathbb E|b|^2
                  +2\operatorname{Re}(a^*\mathbb E[b])\geq 0 .
$$

The interference term alone can have either sign. A diagnostic
calculation that uses $b(0)$ at the unshifted gap in the cross term
while retaining $\mathbb E|b|^2$ on the diagonal breaks the inequality.
For two fluctuating gaps the same test leaves both amplitudes in
the cross term at their unshifted values.

A limiting case makes the effect larger. In `cancel` the states are
degenerate and the two fundamental amplitudes cancel exactly.
A common energy shift preserves cancellation. Independent shifts
leave a nonnegative variance. With both Gaussian widths set to
160 cm⁻¹ (`broadcancel`), the executable gives 126 negative samples,
reaching −3505.576888 at 18500 cm⁻¹, or −37.85% of the block peak.
The diagnostic expression for a fundamental becomes
$2(\mathbb E|a|^2-|a(0)|^2)$, which can be negative near resonance.

Using the input parameters without fitting, the [diagnostic calculation](../benchmarks/asa_surfaces.py)
reproduces all 13 broadened interference cases to within 0.01361%
of each block peak. Averaging the full intensity with independent shifts
differs from the executable by 13.48–74.61% of peak across those cases.
For example, at the minimum of `split-fine` the full average gives
+2898.81 using the same `CAR` convention, where ASA gives −652.16.
An [independent sum over vibrational levels](../benchmarks/asa_poles.py)
reproduces both the diagnostic and the full average within
$2.4\times10^{-13}$ of their respective peaks. The data
suggest that the cross terms bypass Gaussian broadening. We cannot
confirm the internal implementation from output alone.
[Electrolites](M3_ASA_SURFACES.md#static-gap-fluctuations) averages the
full intensity and retains the signed interference as a separate output.

### IMDHOFA with a Raman scan

The five `-rr` inputs (`soft`, `fa`, `equal`, `both` and `bothv` with
`RamanOrder 2`) and the two `-rr1` inputs (`fa` and `equal` with
`RamanOrder 1`) write absorption, then exit with status 1 on the first
Raman state. The message is `TMatrix<T> Invalid range in SetCol`
(`orca_tools/qcmat1.cpp`, line 1931). Even `equal` with identical ground
and excited frequencies fails on this path. The corresponding
absorption-only runs complete. The [ASA manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/asageneral.html)
describes IMDHOFA for absorption and fluorescence. These tests establish
a limitation of the tested executable. They do not establish support
for Raman scans with this model. We exclude partial spectra and check
the unequal-frequency Raman calculation against the independent sums.

Run the comparisons below from the repository root. The
[reproduction instructions](M3_ASA_SURFACES.md#fitting-and-checks) also
cover regenerating the data with an external executable. The separate
`ORCA7-ASA-surfaces.zip` archive includes the original logs, exit codes,
profiles and `SHA256SUMS`.

```bash
python -m benchmarks.asa_surfaces --case split-zero --case split --case split-fine --case broadcancel
python -m benchmarks.asa_surfaces --case equal --case equal-rr --case equal-rr1
```

## Thermal ASA and projected ESD surfaces

### IMDHOT Raman requests

The [ORCA 7 ASA manual, §5.17.2.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/asageneral.html)
describes `Model IMDHOT` and `TK` for thermal absorption and emission.
The [ESD manual, §5.6.6](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/esd.html)
limits its resonance Raman calculation to 0 K. We tested whether
the ASA executable could provide an external thermal Raman reference.

The [32 decks](../benchmarks/data/asa_modes_orca7.json) ran on one CPU
thread with the ORCA 7.0.0 Linux AVX2 `orca_asa` binary. Three families
share a 15800–23000 cm⁻¹ scan with 241 points and `CAR 0.8` for Raman.

| Family | Frequencies (cm⁻¹) | Electronic states | Lorentzian half widths | Gaussian widths |
|---|---|---:|---|---|
| `one` | 390 | 1 | 140 | 0 |
| `two` | 390, 880 | 1 | 140 | 0 |
| `twin` | 390, 880 | 2, orthogonal dipoles | 140, 180 | 60, 140 |

* All three `IMDHO` controls at 0 K complete with `RamanOrder 2`.
  All 17 `IMDHOT` absorption-only controls complete.
* At 10, 300 and 700 K each of the three families exits with status 1
  for `IMDHOT` and `RamanOrder 2`. Lowering the order to 1 at 300 K
  gives the same failure in all three. In each of these 12 runs the
  executable writes an absorption file byte-identical to that of
  the successful absorption-only counterpart.
* Each failure occurs at the first Raman state with `TMatrix<T> Invalid
  range in SetCol` in `orca_tools/qcmat1.cpp`, line 1931. At 10 K the
  occupation ratio of the first excited 390 cm⁻¹ oscillator to its
  vacuum is below $5\times10^{-25}$. The failure therefore persists even
  when thermal occupation is negligible.

These results locate a limitation in the tested executable. The message
also occurs with [IMDHOFA](#asa-interference-and-frequency-changes).
It does not establish that the two failures have the same cause or that
thermal Raman scans are documented for ASA. We excluded the incomplete
runs from all fits. The [independent checks](M3_ASA_MODES.md#validation)
use direct oscillator integrals and detailed balance.

The separate `ORCA7-ASA-modes.zip` contains the 32 original inputs,
logs, output files, exit codes and `SHA256SUMS`. Run `sha256sum --check
SHA256SUMS` after extraction. Reproduce the comparison from the repository
root with the following commands.

```bash
python -m benchmarks.asa_surfaces --data benchmarks/data/asa_modes_orca7.json \
    --case one-0-2 --case one-300-0 --case one-300-1 --case one-300-2
python -m benchmarks.asa_thermal
```

### Projected mode matrices and absolute intensities

The [water ESD Raman controls](M3_RRAMAN.md#numerical-limits-and-independent-checks)
and [absorption controls](M3_VIBRONIC.md) use substituted excited
surfaces to test mode mixing. Projection into two vibrational subspaces
can give a nonorthogonal $J$ in $Q_g=JQ_e+K$. Put $D=|\det J|$.
The ground and excited integration measures then obey $dQ_g=D\,dQ_e$.
With each oscillator normalized in its original coordinates, integrating
their product in $dQ_g$ multiplies the unitary overlap by $\sqrt D$.
Integrating in $dQ_e$ multiplies it by $1/\sqrt D$. A Condon absorption
intensity contains two overlaps, a Raman intensity four. Thus the two
conventions predict factors $D$ and $1/D$ for absorption and $D^2$ and
$1/D^2$ for Raman. They coincide for an orthogonal transformation.

The [replay](../benchmarks/asa_thermal.py) uses the printed frequencies,
displacements, transition moments and matrices without fitting. Entries
are maximum absolute deviations as percentages of reference peaks.
For absorption the first column of errors uses the fine ORCA grid. The
last three columns use the [two-grid extrapolation](M3_VIBRONIC.md)
to separate the time discretization error. For Raman all columns use
the same raw reference, normalized by the peak at each incident energy.

| Surface | Quantity | D | Raw, unitary | Unitary | Ground measure | Excited measure |
|---|---|---:|---:|---:|---:|---:|
| `flat` | Absorption, 650 K | 0.99985534 | 0.016590% | 0.014487% | 0.028951% | 0.000771% |
| `flat` | Raman, 0 K | 0.99985534 | 0.029458% | 0.029458% | 0.058379% | 0.002414% |
| `mixj` | Absorption, 0 K | 0.99332419 | 0.672971% | 0.667555% | 1.330680% | 0.000396% |
| `mixj` | Raman, 0 K | 0.99332419 | 1.330351% | 1.330351% | 2.643350% | 0.003449% |

The direction and size of both discrepancies are consistent with
integration in the excited coordinates. This observation concerns the
two projected matrices and the forward processes above. It does not
establish the internal formula or resolve the reverse fluorescence case.
Electrolites retains the unitary convention, which preserves complete
oscillator strength sums under an invertible coordinate change. The
diagnostic factors are confined to the benchmark.

## Linear dipoles in ESD Raman spectra

**Assessment.** ORCA 7.0.0 ESD(RR) gives a symmetric-tensor activity
in the zero-displacement controls. This is an observable convention.
A separate discrepancy survives for collinear moments, where the
antisymmetric part vanishes. On the displaced surfaces tested, the
second-order spectrum behaves as if both single-derivative contributions
came from the incident transition. This is evidence of a likely error
in those HT amplitudes. The executable is a black box. This conclusion
does not identify the internal cause or apply to `orca_asa` fits.

### Holding the surfaces fixed

The [data](../benchmarks/data/asa_ht_orca7.json) contain 30 pairs of
ORCA inputs with 65,536 and 262,144 time points. Each successful member
uses 0 K, Lorentzian damping of 600 cm⁻¹, three or four incident
frequencies and two Raman orders. The HT decks set `DoHT true`,
`FastDer false`, `DelQ 0.01` and zero `RRTcutDer` and `RRTcutJ`.
The [replay](../benchmarks/asa_ht_orca.py) uses the printed dipoles,
derivatives, frequencies, 0–0 gaps and displacements without optimizing
them. Some controls prescribe `TDip` or substitute Hessians to isolate
one variable. Their intensities are diagnostic.

Of the 30 pairs, 29 finished on both grids, including three
constant-dipole controls. H₂ along x (`hz`) failed on both grids
during the VG displacement with `BLAS_InvertMatrix` and LAPACK code
6. Both invocations returned zero and neither produced a spectrum.
The extraction checks normal termination, ESD completion and spectral
samples separately. H₂ along z (`hx`) completed. This is insufficient
to infer the mathematical cause of the singular inversion.

Each order is sampled at the nearest bins to every harmonic line and
±5 cm⁻¹ from its center. We use the [ESD output convention](M3_RRAMAN.md)
including the factor $(2\pi)^{-2}$ and the 10 cm⁻¹ FWHM output kernel.
Errors below are maximum absolute differences divided by the ORCA
**total** peak on the sampled grid for each laser, then maximized over
lasers. The two orders use the same denominator. A small reference
peak can give an error above 100%. No gain is fitted.

### A tensor convention that can be checked without displacement

In `hh` and `zz` the same H₂ Hessian supplies both surfaces, $k=0$
and $J=1$. The printed derivative is along z. Use a reference dipole
of 0.15 a.u. along x or z. Write $R_v$ for a resonant denominator
inverted at intermediate level $v$. Only $v=0,1$ are accessible from
the ground vacuum. The fundamental has amplitudes $a=m D R_0/\sqrt2$
and $b=m D R_1/\sqrt2$ on the two different dipole insertions.
Parallel moments give $12|a+b|^2$. For perpendicular moments the
[symmetric activity](M3_ASA_HT.md#ordered-scattering-amplitudes) is
$12(7/16)|a+b|^2$. The full angular observable would also contain
$12(5/16)|a-b|^2$. The overtone only contains the double derivative
$D^2 R_1/\sqrt2$.

On both grids the recorded first-order spectra have a perpendicular
to parallel ratio of **7/16** to within 3 parts per million. The
second-order ratio is one. Water with identical Hessians (`xz`, `xx`)
gives the same ratios. Doubling the parallel reference moment (`xx2`)
multiplies the first order by four and leaves the second unchanged.
Swapping the water axes in the displaced controls (`transverse` and
`rot`, `y` and `ry`) changes the largest sampled deviation by less than
0.006% of the global peak. These controls support a symmetric observable
as in [ESD Eq. 5.64](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/esd.html).
They give no evidence for an axis-order defect.

### Which dipole carries the derivative

Use the excited minimum as expansion point and set
$L=D^T(x-k)$. Expansion of the resonant numerator in
[ESD Eq. 5.66](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/esd.html)
gives four ordered terms for each initial and final level,

$$
 F=\langle f|mGm|i\rangle,\quad
 I=\langle f|mGL|i\rangle,\quad
 O=\langle f|LGm|i\rangle,\quad
 H=\langle f|LGL|i\rangle .
$$

Here $m$ is the reference vector and the tensor indices are suppressed.
$G$ is the excited-state resolvent. The sum is $F+I+O+H$.
Even for one Cartesian direction $I$ and $O$ can differ because
$x$ and $G$ need not commute. Independent wavefunction quadrature
and sums over intermediate levels reproduce the
[time-domain model](M3_ASA_HT.md) within $10^{-13}$ of peak in 25
HT cases. The large displacement in HOF exceeds the small-basis
cutoff for this check. The independent sums use 48 levels for one
active mode, 24 per mode for two and total excitation through 19 for
three. The two diagnostic columns below replace **only** $I+O$ by
$2I$ or $2O$ before the symmetric activity is formed.

| Case | Fundamental | Order two, coarse | Order two, fine | $2I$, coarse | $2I$, fine | $2O$, fine |
|---|---:|---:|---:|---:|---:|---:|
| H₂, `h2` | 0.0940% | 29.416% | 28.201% | 1.267% | 0.3166% | 59.502% |
| H₂, `m-1` | 0.0670% | 52.218% | 52.156% | 0.175% | 0.0439% | 85.179% |
| H₂, `m2` | 0.4405% | 179.844% | 181.162% | 1.617% | 0.4070% | 708.960% |
| H₂O, TDA | 0.0317% | 29.908% | 29.947% | 0.079% | 0.0231% | 54.590% |
| H₂O, TDHF | 0.0332% | 27.633% | 27.672% | 0.075% | 0.0214% | 50.884% |
| H₂O, PBE0 | 0.0289% | 29.647% | 29.674% | 0.079% | 0.0207% | 54.146% |
| H₂O, `transverse` | 0.0309% | 42.797% | 42.818% | 0.057% | 0.0200% | 52.400% |

For H₂, `m-3` through `m3` set the z component to ±0.15, ±0.30
and ±0.45 a.u. The $2I$ order-two error stays below 0.87% on the
fine grid across all six. The *same* change spoils the fundamental,
giving a 23.93% error in TDA water. In the nearly dark controls
(`dark` and `h-dark`, magnitude $10^{-5}$) the two single-derivative
terms are small and the original order-two error is below 0.14%.
Thus a common scale factor, a uniform change of derivative sign or
the angular convention alone would not explain the pattern.

For the projected water surface `mixj`, transform the printed
mass-weighted derivative with $J^{-T}$ before converting it to
dimensionless ground coordinates. The fundamental error falls from
10.918% to 1.331%. Applying the [excited integration measure](#projected-mode-matrices-and-absolute-intensities)
then gives 0.00345%. With this measure the order-two error is
19.639% for $I+O$, 0.00314% for $2I$ and 36.985% for $2O$.
The coordinate conversion and normalization explain the fundamental
and leave the order-two anomaly visible. Electrolites keeps unitary
normalization and both physical dipole insertions.

### Reproduction

```bash
python -m benchmarks.asa_ht_orca
python -m pytest -q tests/test_asa_ht.py
```

The separate `ORCA7-ASA-HT.zip` archive contains the decks, Hessians,
logs, return codes, 200 sets of verbatim spectral samples, hashes of
the full spectra and a file manifest. After extraction into a fresh
directory, `python -m benchmarks.asa_ht_orca --extract "$D" --data "$D/rebuilt.json"`
regenerates the fixture. The absorption checks reuse the
[existing paired ESD spectra](M3_VIBRONIC.md).

## Correlated, relativistic and response methods

Each row summarizes a comparison whose inputs, controls and numbers are in
the linked document. Unless stated, the internal cause in ORCA is unknown.

| Method | Observation | Control |
| --- | --- | --- |
| [Orbital-optimized RI-MP2](M3_OOMP2.md#comparison-with-orca-700) | The optimized energies are 5e-8 to 1.4e-6 Eh above ours. One group of terms in the orbital gradient has the weight ½ (`OO-RI-MP2`) or 0 (`RIJK-OO-MP2`). Analytic gradients differ by up to 3e-4 Eh/Bohr. | Changing only this weight reproduces the ORCA numbers. Finite differences of ORCA energies agree with our dipoles and gradient. |
| [UHF κ-MP2](M3_OOMP2.md#comparison-with-orca-700) | Closed-shell water differs by 2.4e-4 Eh between UHF and RHF. Four O₂ orientations at κ = 0.81 span 681.60 µEh. | [A same-spin exchange diagnostic](M3_REGMP2_RESPONSE.md#same-spin-κ-exchange) matches 100 total energies within 1.30e−9 Eh. Varying a rigid orientation affects the printed same-spin terms. |
| [`RI-MP2 RIJK` gradients](M3_MP2_RI_RAMAN.md#native-gradient-diagnostics) | In water, O z differs from two ORCA energy slopes by 3.17e−5 Eh/bohr at zero field. | Replacing just the explicit derivative of fitted exchange by the exact one reproduces all nine reported components within 1.5e−11, including frozen-core and spin-scaled cases. The [field derivative](M3_MP2_IR.md#validation) follows the same exchange convention within 9.34e−9. |
| [Unrestricted RI-JK MP2 and SCS](M3_UMP2_HESSIAN.md#orca-700-and-the-ri-jk-gradient) | In NH₂ the projected gradient differs from energy slopes by 5.00e−6 Eh/bohr. Its derivative differs from the fitted curvature by 3.63e−5 Eh/bohr² at two steps. | The four-center exchange derivative reproduces 14 gradient projections to 1.34e−10 Eh/bohr and slopes to 4.98e−9 Eh/bohr². The fitted derivatives match native energy slopes to 1.65e−9 Eh/bohr. |
| [TeH₂⁺ SCS-RI-MP2 with RI-JK](M3_MP2_ECP_NUCLEAR.md#orca-700-controls) | The projected gradient differs from the energy slope by 1.05e−5 Eh/bohr even with an effective core. | A four-center explicit exchange derivative explains all seven projected gradients to 7.31e−11 Eh/bohr and their slopes to 1.36e−9 Eh/bohr². |
| [`RI-MP2 RIJK` numerical Hessian](M3_MP2_RI_VCD.md#orca-700-coverage-and-numerical-hessian) | Halving the H₂O₂ displacement changes the maximum frequency difference from 0.296 to 0.298 cm⁻¹. | The same exchange derivative substitution reproduces the native Hessian to 2.56e−9 Eh/bohr². Before symmetrizing, the gradient derivative differs from its transpose by over 1e−5 Eh/bohr² at both steps. |
| [GIAO magnetizability with fitting](M3_MP2_LONDON_MAGNETIZABILITY.md#orca-700-diagnostic) | The SCF tensor differs from the derivative of the fitted energy by up to 2.35e−4 a.u. across H₂O, NH₃ and CO. | Exact bare two-electron second derivatives and a four-center induced exchange in the overlap term reproduce all nine printed tensors within 2.22e−10. Independent complex energy differences support the consistent fit. |
| [`RIJK-MP2` in a field](M3_MP2_RI_RAMAN.md#native-gradient-diagnostics) | Identical energies to `RI-MP2 RIJK` in 14 calculations. The zero-field gradient agrees with the slope but O z differs by 0.00253 Eh/bohr in a field. | Dropping just the explicit electronic and nuclear field terms reproduces the field gradient within 1.5e−11. The full derivatives match both numerical energy slopes within 8.94e−10. |
| [UHF AUTOCI with `Conv`](M5_CC_FAMILY.md#orca-700) | Stored integrals change the MP3 energy by −0.058 Eh for closed-shell H₂O and −0.036 Eh for NH₂. | RHF and UHF must agree. Without `Conv` they do. |
| [CEPA/1 with correlated core](M5_CC_FAMILY.md#orca-700) | Core and valence orbitals are localized separately in some spin blocks and together in others. | Repeating the choice reproduces ORCA within 1e-8 Eh. |
| [B2PLYP polarizability](M3_MP2_POLARIZABILITY.md#orca-700) | With the default response grid the tensor differs from finite fields of ORCA's own dipoles by 3.6e-4 a.u. | The same finite fields differ from ours by 4.7e-5. |
| [EDA-NOCV](M3_EDA_NOCV.md#orca-700) | "Orbital Energy" is the Simpson quadrature, so the terms miss the interaction energy by up to 1.7e-4 Eh. | We report the exact term and the residual separately. |
| [CAM-B3LYP magnetizability](M3_MAGNETIZABILITY.md#comparison-with-orca-7) | The isotropic value changes from −4.012 to −5.980 a.u. when the molecule is translated. | With PBE0 it changes by 2e-7. Full-range exchange with coefficient 1 in one term reproduces both ORCA values. |
| [Spin-rotation tensor](M3_MAGNETIZABILITY.md#comparison-with-orca-7) | The electronic part contracts the inverse inertia tensor with the nuclear index of the shielding, unlike the nuclear part. | The transposed shielding reproduces the printed digits. A finite-field current distinguishes the orders. |
| [RI-MP2 spin-rotation](M3_MP2_ROTATION.md#orca-700-diagnostic) | Five RI-MP2 cases on water agree within 0.000498 ppm for shielding. Electronic spin-rotation elements differ by up to 13.904 kHz. | Transposing shielding before the inverse inertia reproduces the native values within 0.000491 kHz. Independent mixed energy derivatives support the field-index contraction, including a 4.04 kHz separation for a projected RI-JK result. |
| [Two-electron EOM-CCSD](M3_EOM_OPS.md#orca-700-diagnostics) | AUTOCI gives extra zero roots for 6-31G. The MDCI full circular left-right table gives half the exact values to four decimal places in the ratio. | Compare full CI, explicit current integration and CIS. Treat the extra optical tables outside the documented scope as diagnostic. |
| [MP2 shielding and NICS](M3_MP2_SHIELDING.md#orca-700-diagnostic) | Nine common-origin controls show up to 7.95 ppm difference. Transposing only the diamagnetic tensor reduces it below 1.8×10⁻⁷ ppm. Eight London cases agree directly. | Independent mixed field and moment energies favor consistent field-first ordering. The isotropic part cannot diagnose this difference. |
| [ECP transition current](M3_ECP_CURRENT.md) | Forty RHF TDA and TDHF transitions match the canonical velocity strength within 5.46e−6. The nonlocal operator differs from the native values by up to 0.02350. | Direct integration of both paths and a finite-basis commutator identity check the extra term. This identifies an operator convention in the tested spectra. |
| [IO O 1s windows](M3_ECP_TRANSIENT.md#missing-io-root) | Five requested UHF roots miss a line near 564.009 eV in TDA and 564.008 eV in full TDHF. The IO TDA export also aborts when reshaping 47 coefficients to 23 slots. | Six, eight, twelve and sixteen requested roots recover it. Independently projected full A and B agree with the dense action within 10⁻¹⁰ Eh. Use the printed spectrum for the export control. |
| [QD-NEVPT2 hyperfine](M5_CAS_MAGNETIC.md#h₂cn-hyperfine-control) | H₂CN has a reproducible carbon discrepancy of 0.10 MHz. | Invariant to swapping H, reorienting and changing the field step. Equivalent representations of the scalar Hamiltonian agree here. A deliberately inconsistent operator rotation is a diagnostic only. |
| [Zero-field susceptibility](M5_CAS_MAGNETIC.md#h₂cn-susceptibility-control) | The spread of H₂CN χT across four orientations or orders drops from 6.97e−4 to 6.73e−8 cm³ K/mol. | Increasing the field step from 100 to 10000 G is consistent with less cancellation in a second derivative. The hyperfine discrepancy remains. |
| [Coupled NMR spectra](M3_NMR_SPECTRUM.md#orca-700) | In 34 resolved AB controls ORCA prints four equal intensities. | Halving the transverse coupling reproduces positions within 0.00484 ppm. The isotropic two-spin solution predicts stronger inner peaks. The implementation inside ORCA is unknown. |
| [FC–SD cross term](M3_NMR.md#orca-700) | ORCA prints −½ times our tensor in 18 vacuum cases. [18 equilibrium C-PCM controls](M3_NMR_CPCM.md#nuclear-spin-coupling) retain this scale within rounding and quadrature differences. | A finite FC+SD field and quadrature confirm ours. Isotropic couplings agree. |
| [MP2 indirect spin coupling](M3_MP2_SSC.md#orca-700-diagnostic) | Six completed MP2 or RI-MP2 jobs print the same five coupling terms as the corresponding RHF calculation in all 810 comparisons. | Independent energy derivatives for water give nonzero correlation corrections, including −0.883159019 for the projected PSO term in 10¹⁹ T²/J. The printed cross term follows the same −½ convention as SCF. |
| [Contact couplings](M3_NMR.md#orca-700) | `IntAcc 7.5` leaves errors of about 1% for range-separated hybrids. | They vanish with `IntAcc 11`. |
| [GOSTSHYP amplitudes](M3_PRESSURE.md#validation) | Water at 1 GPa with small radii has five negative contributions. ORCA 7 retains these, whereas the author manuscript excludes them. | Matching by surface point gives a maximum energy difference of 4.96e−14 Eh with retention. Both conventions pass independent displacement checks. |
| [Nonlocal electrostatics](M3_MOIST.md#nonlocal-sphere-controls) | On Na⁺ at 1202 points, the relaxed NLE model energies differ by 3.42 μEh. | Discretization and replacing a point charge with a distributed source partly cancel. The analytic sphere alone cannot discriminate between solvers. |
| [NLE on a moving water contour](M3_ISODENSITY_HESSIAN.md) | At dielectric constants 78.355 and 1.776356 the default potential-only source differs from ORCA by 8.02 μEh. Direct differentiation in the screened layer difference alone leaves 0.110 μEh at fixed density. | [Including the reaction flux](M3_NLE_SOURCE.md) with `nle_source="mixed"` reduces the converged HF energy difference to 9.45e−11 Eh for water. Across eight HF controls the largest gradient error is 9.22e−9 Eh/bohr. This supports a finite-grid discretization difference. PBE0 comparisons use the solvent increment to separate the vacuum offset. |
| [RPA](M3_RPA.md#comparison-with-orca-700) | The relaxed Kohn–Sham dipole differs by up to 3e-6 a.u. from the field derivative of ORCA's energy. `FrozenCore` has no effect. | Field derivatives of ORCA energies agree with ours. |
| [ZORA](M6_DKH_ZORA.md) | The default grid shifts HBr by 3.3 mEh. The field-gradient operator was not identified. | `IntAcc 8` and `12` agree with each other and with ours within 2e-9 Eh. |
| [MC-RPA](M4_MCRPA.md#comparison-with-orca-700) | With `NRoots 6` the lowest bright C₂H₄ root is missing from the converged list. | `NRoots 8` or another preconditioner returns it at our energy. |
| [Center of spin density](M6_CC_MAGNETIC.md#why-the-g-tensor-origin-matters) | Rotating CN by π leaves the ORCA 7.0.0 origin 0.756034 bohr from its expected location. | An elementwise absolute spin density in the AO basis fits 24 reported origins within 5.5e−7 bohr. The signed first moment transforms correctly and is retained. |
| [CCSD J and contact terms](M6_CC_MAGNETIC.md#what-the-orca-coupling-output-covers) | For N₂ and water `ssall` prints full SCF terms but AUTOCI reports only the same FC result as `ssfc`. | The other CCSD contributions have independent field and FCI controls. For [CN hyperfine](M6_CC_MAGNETIC.md#hyperfine-conversion-in-cn), using the printed conversion factor leaves 0.000047 MHz. |
| [Broken-symmetry DLPNO-MP2](M5_DLPNO_UMP2.md#why-broken-symmetry-p-benzyne-can-differ) | For p-benzyne, NormalPNO energies differ by 10.06 µEh at matched Mulliken settings. | The same occupied space supports two Boys minima, each with positive curvature. Aligning their localized orbitals reduces the gap to 0.0711 µEh. This is evidence of localization sensitivity. |
| [RIJCOSX final integration](M6_COSX_ORCA7.md) | Toggling `UseFinalGridX` changes the energy while all 270 printed gradient components remain unchanged at 27 geometries. | Differencing the energy change at the smallest step gives +897, −338 and +46 µEh/bohr for H₂O, NH₂ and H₂CO. We converge the final grid for gradients and expose the fixed-density reevaluation separately. |
| [HF-3c force balance](M6_COMPOSITE_3C.md#missing-balance-in-the-hf-3c-gradient) | The axial components in the Be–Ne gradient sum to −0.0016784 Eh/bohr. | Derivatives of ORCA energies sum to less than 2e−9. Isolated gCP tests point to a missing partner term when a virtual count vanishes. For [Rn–He](M6_MINIX_ECP.md#rnhe-gradient-balance), the standalone gCP gradient on Rn is zero. The He component alone reproduces the full imbalance of −3.02748e−6 Eh/bohr. |
| [Conventional HF Raman](M6_3C_RAMAN.md#orca-700-conventional-hf-raman-termination) | Three water runs in conventional mode stop at `ILIST4` without a spectrum. HF-3c selects this mode by default here. | Direct mode gives the same energies and completes all three spectra. All six runs return zero. The separate [AgH derivative comparison](M6_3C_RAMAN.md#agh-grid-test) is sensitive to response grids. |
| [HF-3c Rn–He force constants](M6_MINIX_HESSIAN.md) | Differentiating ORCA EnGrad gives a nonzero row sum of −2.78908e−6 Eh/bohr² for Rn z. Displacing He reverses the sign. | Adding only the derivative of the missing Rn gCP gradient leaves less than 1.8e−9 at 0.004 bohr. The archive keeps the original EnGrad values. |
| [SmartSCF MO-DIIS/BFGS](M1_SMARTSCF_KDIIS.md#orca-700-explicit-mo-diisbfgs-stall) | Six `SmartSCF(MODIIS-BFGS)` jobs label iteration zero BFGS and stall after a Camp–King step. | Water repeats the same energy and gradient 96 times. Changing only `SmartBDIIS false` restores convergence on all six cases. Different stationary states remain possible. |
| [Lean2AH return to SOSCF](M1_SMARTSCF_LEAN.md#orca-700-fails-on-returning-from-ah-to-soscf) | After returning from AH, seven tight inputs report a fatal `dgetrf` error with info −4. | Changing only `NoSOSCF` allows all seven to finish. Independent UHF curvatures show that convergence alone misses saddles, including two negative modes in quintet FeO. |
| [B3LYP-3c on CsF](M6_COMPOSITE_3C_GRIDS.md) | With matched basis exponents, the archived SCF offset is 116 µEh and the grid integrates 17.99594 of 18 electrons. | Changing only the radial grid to Gauss–Chebyshev gives 18.000004 electrons and a 3.2 µEh offset. Using a product angular grid as well leaves 0.033 µEh. The offset depends on quadrature. |
| [Nearly equal exponents](M6_COMPOSITE_3C.md#nearly-equal-slater-exponents) | The gCP gradient differs from the energy derivative by up to 6.27e−5 Eh/bohr. | An equal-exponent derivative below a gap of 0.1 reproduces the pattern. The full overlap derivative agrees with the energy slopes within 6.85e−9. |
| [def2-mSVP](M6_COMPOSITE_3C.md#basis-and-grid-comparisons) | ORCA 7.0.0 prints d exponents 0.8 on B and 0.5 on F. | The paper specifies 0.5 and 0.8. Substituting the printed shells reduces the PBEh-3c BF₃ + He + Ne energy discrepancy from 5.52e−3 to 2.50e−6 Eh. |
| [VPT2 deperturbation](M3_VPT2.md#orca-700-comparisons-beyond-the-zero-point-energy) | Formaldehyde x constants agree within 5e−6 cm⁻¹ at 10 cm⁻¹. At 200 cm⁻¹ the differences reach 3.35 and 5.01 cm⁻¹ across two bases. | Flipping the regular partner sign in a diagnostic reproduces all 42 entries to print precision. Direct matrix elements support retaining its usual sign. |
| [Overtones and combination bands](M3_VPT2.md#orca-700-comparisons-beyond-the-zero-point-energy) | The full perturbative dipole formula and the reported ORCA two-quantum moments differ. | A diagnostic with two-mode cubic constants and mixed phases reproduces 42 norms to 5e−7 e bohr. It does not establish internal conventions. Linear HCN is outside ORCA's documented range. |
| [AC0 excited roots](M5_CAS_MAGNETIC.md#ac0-excitation-classes-and-coupling-constant-slopes) | Four roots with no positive active modes have zero `V0_ia` in ORCA. | Independent zero-coupling slopes retain nonzero contributions. A spectral cutoff reproduces a further H₂CN root but gives an ERPA residual of 0.0474. |
| [Selected FIC-NEVPT2](M4_SCI_AUDIT.md#orca-700-controls) | Holding the water reference fixed and lowering `NThresh` from 1e−7 to 9e−8 increases the reported TUAB exclusions from 48 to 80. | Spin-paired normalization matches the observed ranks at 20 thresholds ≥1e−7 across five systems. The reversal below that boundary is unexplained. |
| [Strong contraction](M4_SCI_AUDIT.md#strong-contraction) | On the inferred 33-configuration water reference the SC correction differs by 1.22e−4 Eh. | ORCA with `CASCI_Approx true` agrees with the dense PySCF reduction here. The explicit residuals matter for a non-eigenstate reference. |
| [AC0](M4_AC0.md#orca-700) | V0_ia is zero for a triplet with two electrons in two orbitals. The N₂ energy with RI depends on the CASSCF threshold. | The slope of the full connection gives −6.9e-3 Eh. ORCA without RI agrees with ours for N₂. |
| [Polar surface](M1_POLAR_SURFACE.md#comparison-with-orca-700) | Hydrogens count as attached only in a narrow distance range. | Scans of O–H and N–H distances. |
| [ROHF variants](M1_ROHF_VARIANTS.md) | `ROHF_Mode 2` energies are 0.9 to 5.6 mEh too high. SAHF for s¹pᴺ uses the molecular spin. | Applying the occupations twice reproduces the first within 2e-8 Eh, the second is reproduced within 1e-10 Eh. |
| [ctPBE state energies](M4_CT_MCPDFT_GRADIENTS.md#sensitivity-to-published-constants) | Standard ctPBE energies differ by up to 26.5 μEh. | Using the printed PBE and PW92 constants on identical densities and grids gives residuals below 0.7 μEh. This supports a precision difference. The internal parameters remain unknown. |
| [CI-ctPBE and CI-ctPBE0](M4_CI_CT_MCPDFT.md#which-potential-changes-the-comparison) | Up to 13.252 mEh for ten N₂, O₂ and ethylene levels. | Suppressing the correlation derivative with respect to the pair ratio throughout both potentials, together with the printed coefficients, leaves at most 0.777 µEh. See the [independent check](#correlation-potential-in-ci-ctpbe). |
| [Short-range PBE](M4_CAS_SRDFT.md) | Energies differ from ours by about 0.02 mEh. | Probably the rounded b = 0.21951 printed in the original articles. We use the PBE constants. |
| [IH-FSMR](M3_STEOM.md) | Frozen-core N₂ is about 1 mEh too low. | Our values are those printed by Meissner. Origin in ORCA unknown. |
| [CSF-ROHF and ROHF gradients](M1_CSF_ROHF.md) | Seven of 20 analytic gradients are off by 4e-4 to 4e-3 Eh/Bohr. High-spin ROHF is affected too. | Finite differences of ORCA energies and `NumGrad` agree with ours. Omitting off-diagonal Fock elements within a shell from the energy-weighted density reproduces the ORCA numbers. |
| [TRAH](M1_TRAH_SCF.md) | For FeO and CoF₂ the solver stopped at saddle points. | Our Hessian of the ORCA orbitals has a negative eigenvalue. Lower minima exist. |
| [Scaled ZORA](M6_DKH_ZORA.md#scalezora-in-orca-700) | In eight pairs of ORCA 7.0.0 single points the `ScaleZORA` switch left all 200 exported GBW orbital energies unchanged. | Ca¹⁹⁺ has a 1.082 Eh correction from the scalar norm and agrees with the Dirac energy after scaling to 1.2e−5 Eh. Changing the speed of light in the same input block shifts the Ar level. The tested output alone does not reveal the internal cause. |
| [ZORA model potential](M6_DKH_ZORA.md) | HBr total energies differ by 0.19 Eh, the proton affinity by 0.007 eV. | ORCA uses other, unpublished densities. The exchange factor of about 1.32 is inferred. |
| [Two-shell AILFT](M4_AILFT_SHELLS.md) | F⁰ and F⁴ of the d shell are fixed at values of a single Slater function. | Free ions show 194 to 493 cm⁻¹ RMS there and an exact fit here. With its constraints we agree within 3e-6 Eh. |
| [ESAILFT](M4_AILFT_SHELLS.md) | V²⁺ ⁴P–⁴F: ORCA 12011, ours 12594, exact 12672 cm⁻¹. Its ⁴F level splits by 362 cm⁻¹. | ORCA uses a diagonal outer space. The bias correction is printed with a plus sign, our derivation gives minus. |
| [Decomposition of J](M3_EXCHANGE_ANALYSIS.md) | For [HFH]⁻ with PBE the frozen-core energy equals the fully relaxed one, so the kinetic term is −6032 instead of −5044 cm⁻¹. | An independent angle scan confirms the constrained minimum. Releasing the constraint lowers our energy by 15.743 mEh. Six HF cases agree within 9e-10 Eh. |
| [Decomposition of J, Mn(IV) dimer](M3_EXCHANGE_ANALYSIS.md) | The spin polarization term is −225.7 instead of 38.0 cm⁻¹ with B3LYP. | ORCA's constrained energy equals its relaxed energy within 2e-10 Eh, consistent with a loss of the frozen-orbital constraint. The internal cause is unknown. The other terms agree within 0.05 cm⁻¹. |
| [AQCC coefficient](M5_FIC_MRCI.md#aqcc-coefficient-in-the-orca-manual) | The parentheses printed after Eq. (3.163) of the ORCA 7 manual shift CH₂ by about 1.1 mEh. | Using the Saitow coefficient with the correlated electron count recovers the ORCA 7 energy to 2.4e−10 Eh in both all-electron and frozen-core tests. The difference is confined to the manual. |
| [CoH₂ and MnH₂ Stevens factors](M3_ANISO.md) | ORCA 7 prints squared conversion factors of 3.75 for rank 5, order ±3 and 107.25 for rank 7, order ±7 when present. | The orthogonal tensor expansion reproduces the Hamiltonian. Ladder matrices and finite differences give 8.75 and 53.625. The printed coefficients follow the printed factors. |
| [Fe Kβ initial populations](M4_CAS_XRAY_VALIDATION.md) | Two choices of initial hole populations shift the spectrum centroid by 3.392102 eV. | Reweighting the ORCA lines reproduces the shift to 9.58e−7 eV. This is a population convention. Numerical inconsistencies in a separate SI table cannot identify a solver error. |

The same work found errors in reference codes: missing long-range exchange
in the restricted `gen_response(hermi=2)` of GPU4PySCF 1.8.1, mixing of
doubly occupied or empty active orbitals with inactive ones in the orbital
canonicalization of PySCF SC-NEVPT2, and a missing Coulomb response in the
unrestricted couplings of pyscf-properties. The linked documents and tests
give the controls.

## GFN0-xTB solvent gradients

**Assessment.** On the test below, an energy derivative disagrees with
the gradient printed by the external xtb 6.8.0 used by ORCA 7.0.0. The
standalone program returns the same gradient. This localizes the observation
to the shared external path. It does not establish a defect in ORCA's
native GFN1 or GFN2 implementation or identify a particular missing term.

Water (Å), `! GFN0-xTB ALPB(water) EnGrad` and `%xtb Accuracy 0.01 end`:

```text
* xyz 0 1
O 0 0 0
H .961 0 .015
H -.251 .927 -.06
*
```

Displace the first H along x, keeping the other eight coordinates fixed.
The columns give the reported gradient $g$ and $(E(+h)-E(-h))/(2h)-g$
in Eh/Bohr. Repeat without a solvent and with `DDCOSMO(water)`. This
keyword invokes the legacy `--cosmo`, which xtb documents as nonvariational.

| method | g | h = 0.004 Bohr | 0.002 | 0.001 |
|---|---:|---:|---:|---:|
| GFN0 gas | −0.002484826 | −5.43e-6 | −1.36e-6 | −3.39e-7 |
| GFN0 ALPB | −0.010935451 | +3.7040e-3 | +3.7083e-3 | +3.7094e-3 |
| GFN0 COSMO | −0.003508080 | −2.8070e-4 | −2.7658e-4 | −2.7555e-4 |
| GFN2 gas | +0.000826034 | −5.22e-6 | −1.30e-6 | −3.29e-7 |
| GFN2 ALPB | −0.002035880 | −5.23e-6 | −1.30e-6 | −3.25e-7 |
| GFN2 COSMO | −0.001498184 | −5.21e-6 | −1.24e-6 | −2.36e-7 |

Halving the step reduces the gas and GFN2/ALPB residuals about fourfold,
as expected for a centered derivative. The two GFN0 solvent residuals
persist. The GFN0 ALPB output also identifies the solvent parameters as
GFN-FF. The [external interface](M6_XTB.md) therefore offers explicit energy
differences for GFN0 in solution and legacy COSMO. The reported gradients
remain in the [numerical records](../benchmarks/data/xtb_orca7.json),
alongside all displaced energies and the standalone `xtb_h1_x` controls.
Recreate them with [the driver](../benchmarks/xtb_orca.py) and replay
`tests/test_xtb.py::test_reference_displaced_gradient` without either executable.

The [native GFN0 ALPB solver](M6_GFN0_ALPB.md) includes both direct
and charge-response terms. For the same water component its analytic
derivative is −0.007225730833 Eh/Bohr. An independent five-point
difference of external energies gives −0.007225731249. Across 173
successful molecular controls the explicit P16 term, its response
through the band energy and half the analogous hydrogen-bond response
account for the external gradient defect within 7.01e−11 Eh/Bohr.
Ten independent external energy derivatives agree with the native
gradients within 6.50e−9 Eh/Bohr. The isolated-ion energy convention
also differs. A direct charge solution may be stationary with negative
curvature, as for H₂ in water (−0.0786533 Eh/e²). Check
`charge_stability()` separately from the derivative test.

At GFN level 0, ORCA 7.0.0 forwards `DDCOSMO(water)` to
`otool_xtb --cosmo WATER`. The [version 6.8.0 dispatch and solvent
controls](M6_GFN0_COSMO.md) identify this as a P16 Born model with
different solvent tables. The corresponding native GFN0 option is
`model="xtb-cosmo"`. On the water component the printed gradient
is −0.003508079921 Eh/Bohr, the native derivative −0.003783288843
and a five-point external energy derivative −0.003783288333.
The explicit and charge-response terms of P16 account for the
gradient difference within 7.02e−11 Eh/Bohr in 191 molecules.
This evidence concerns level 0, with a different implementation
from GFN1/2 or the domain-decomposition COSMO method in ddX.

## CSF-ROPT2 internal roots and zero closed shells

[The fixed-orbital comparison](M5_CSF_ROPT2.md#checks-and-orca-700-evidence)
includes HCN with spin path `+-++`. Two triplets have reference weights
0.465176 and 0.453064. At `CISDThresh` 0.40 or 0.45 ORCA 7.0.0 selects
the latter, with a correction of +0.03984799646 Eh. At 0.46 it returns
−0.05209727350 Eh, the maximum-weight root. A separate CASCI spectrum
identifies both roots. The external contributions differ by at most
4.2e-12 Eh. Electrolites applies the manual's maximum-weight criterion
at all three thresholds.

Two H₃ tests with no doubly occupied orbital aborted in `TMatrix::CopyBlock`
before producing a PT result, despite an exit status of zero. See the
[27 controls](../benchmarks/data/csf_ropt2_orca7.json) and
[replay instructions](M5_CSF_ROPT2.md#regenerating-the-comparison).

### Internal CEPA(0) under an exchange of singly occupied orbitals

In two open-shell singlets, exchanging the two singly occupied orbitals
leaves the reference invariant up to a phase. ORCA 7.0.0 changes the
`DoCEPA` correction by 66.12 μEh in LiH and 34.07 μEh in H₄ after the
exchange and tight reoptimization. The unshifted projected linear
equations change by less than 0.00076 μEh with those same orbitals.
The eight external classes agree within 5.81e−11 Eh under the exchange.

For 27 one- or two-dimensional blocks a direct quadratic form using the
stored lower LDLᵀ factors reproduces the printed internal corrections
within 1.61e−12 Eh. This is a numerical signature. The underlying code
path and the ordering of larger blocks are unknown. Electrolites solves
the projected linear equations. See [derivation and replay](M5_CSF_CEPA0.md).

### Displaced CSF-ROPT2 references

The [137 gradient controls](M5_CSF_ROPT2_GRADIENT.md) separate two
effects. In HNO the O y derivative shifts from −0.0057526652 to
+0.0029223734 Eh/bohr on adding only `ConvCheckMode 0` to VeryTightSCF.
The maximum displaced orbital gradient drops from 3.15e−4 to
9.55e−8 Eh. Check convergence at every displacement.

In CH a transverse displacement can move to a different CSF. Both
sides of a 0.005 bohr step do so. Even though they match each
other after rotation, their `DoCEPA` corrections give a spurious
derivative near −0.118 Eh/bohr. A fixed ordering for the resulting
seven-dimensional complement reproduces 12 transverse and 16 angular
corrections using the stored factors, within 7.14e−13 Eh. At constant
bond length the SCF spread is below 1e−12 Eh, versus 1.18e−3 Eh in
`DoCEPA`. A change of initial orbital signs reverted during SCF.
The same complement ordering failed on three other systems. See the
[azimuth and sign tests](M5_CSF_ROPT2_GRADIENT.md#a-transverse-displacement-can-change-the-csf-in-ch)
for the limits on inferring a specific implementation.

### A CISD root change can dominate a numerical derivative

For [HCN with competing internal roots](M5_CSF_ROPT2_ROOTS.md),
changing only `CISDThresh` from 0.400 to 0.464 preserves the
ORCA 7.0.0 energy at the center. It changes the reported C z
derivative from +0.133774100 to −9.113015998 Eh/bohr. Only the
positive displacement changes from root 4 to root 0. Twice halving
the step approximately doubles the magnitude each time. At 0.000625
bohr both sides again follow root 4. The derivative recovers a
finite value near +0.13377. Independent diagonalizations recover
smooth branches at fixed indices. At 0.464300 both programs change
state under the change from exact to fitted integrals. This last
effect is common selection sensitivity. Check the weight and overlap
at each displacement, including components inferred by translation.

## RHF IP/EA Dyson orbital exports

Among [16 ORCA 7.0.0 direct IP runs](M3_LOCAL_EOM_PAIR_DYSON.md#frozen-core-direct-ip-failure)
on water and HF, freezing a core orbital and enabling `DoDyson`
together leads to a BLAS dimension error in four cases. All three
energies are unchanged from the paired calculation without Dyson
orbitals. ORCA returns process status 0 but reports an MDCI error
and writes no Dyson file. The other twelve jobs end normally.

In a [separate twelve-input comparison](M3_LOCAL_EOM_PAIR_DYSON.md#an-extra-reference-mo-in-successful-exports),
two export tools agree within 5e−13 on the AO coefficients in 33 root
files. For symmetric water the mirror parities of the changed column
in the frozen RI second IP and EA roots are −0.331154 and +0.337056.
Subtracting the original HOMO or LUMO restores +1 and −1 and gives
direction overlaps of 0.999607 and 0.999979. Direct all-electron IP
also needs a change of occupied frame in this diagnostic. The intended
normalization and storage convention remain open. None of these
adjustments is applied to computed Dyson amplitudes.

## UHF DLPNO IP-EOM Dyson orbitals with frozen core

For NH₂/def2-SVP, compare the same three alpha and three beta Dyson exports
from ORCA 7.0.0 with all electrons or a frozen N 1s. Project them onto
ORCA's own localized orbitals, including the frozen orbital. The normalized
direction overlaps are 0.000425–0.670962. Inserting a zero for the frozen
core before the active coefficients raises all six to at least 0.9999968.
The [projections and controls](M3_LOCAL_EOM.md#nh₂def2-svp-ip-and-orca-700)
support an indexing offset in this export. The adjustment is a diagnostic
on the saved data only.

An independent change in energies tracks the PNO cutoff. At `TCutPNO=1e-12`,
6597 of 8062 amplitudes are optimized. At zero, 8061 remain and the
reported UMP2 truncation correction vanishes. Energy comparisons must
distinguish these spaces. The water EA test in the same report illustrates
how changing the number of requested roots can change the selected states.

## Analytic DFT and RI-RPA@ADFT

In ten ORCA 7.0.0 calculations the RI-RPA reference energy exceeds
four-center HF evaluated at the same exported orbitals by the printed
ADFT Coulomb energy to within 3.69 × 10⁻¹⁰ Eh. On water this term is
46.531196744 Eh. In five displacement tests the analytic ORCA gradients
also disagree with central differences of the reported ORCA energies.
Differencing `E − J` instead gives the independent RI-RPA derivatives
within 3.2 × 10⁻⁷ Eh/bohr. This is a diagnostic for those data.
The calculation in Electrolites evaluates its own HF reference directly.

[The separate tests](M6_ADFT.md#observed-orca-700-differences) include
the unscaled X-alpha control, element-dependent exchange potentials,
a nine-field check of the third derivative, and instructions to replay
[the numerical archive](../benchmarks/data/adft_orca7.json).

In the [static Raman controls](M6_ADFT_RAMAN.md#numerical-frequencies-and-cp-scf-sensitivity)
the H₂ transverse polarizability derivative changes from 4.35730004
to 4.35113853 bohr² when ORCA's `Z_Tol` is set to $10^{-10}$.
The analytic value is 4.35114015. This is consistent with sensitivity
to the response convergence criterion.

The [static first hyperpolarizability](M6_ADFT_RAMAN.md#finite-fields-and-a-separate-static-hyperpolarizability-discrepancy)
shows different behavior. At this tighter tolerance ORCA gives −46.256786
a.u. for NH₂ βzzz. Its own energy and polarizability differences give
−45.866290 and −45.866293 a.u., and the analytic result is −45.866301.
In six systems all 162 Cartesian polarizability differences match the
analytic tensor within $1.51\times10^{-5}$ a.u. Direct ORCA output
for the three permutations of βxyy differs by as much as 0.006171
a.u. on H₂O⁺ and 0.004969 on NH₂. Smooth static energy derivatives
should commute. The origin of the discrepancy remains undetermined.

In a separate [TD-ADFT calculation](M6_ADFT_EXCITATION.md), matching
the occupied window brings 400 excitation energies within 4.37 × 10⁻¹⁰
Eh over 100 geometries. All four ground-state gradients agree with
ORCA's own fourth-order differences within 6.55 × 10⁻¹⁰ Eh/bohr.
All 20 excited-state checks disagree by 0.152–0.355 Eh/bohr. For
H₂O⁺, the second atom's z component is −0.42113957 Eh/bohr and the
finite difference is −0.06708888 Eh/bohr. The smallest separation
from the next root is 0.06331 Eh. The discrepancy persists with a
full occupied space and with TDA. The reported excited-state total
includes the excitation energy. The evidence excludes a simple
extra ground-state Coulomb term for these derivatives.
The [independent analytical derivatives](M6_ADFT_EXCITATION.md#analytical-derivative-validation-and-omission-control)
agree with the same ORCA energy differences within 6.56 × 10⁻⁹
Eh/bohr. Omitting three explicit fitted-exchange terms in postprocessing
reduces the largest Cartesian discrepancies per state to 0.000382–0.0225
Eh/bohr. This comparison still leaves a residual.

## External MRCC launch and integral export

[Replaying 22 missing-program controls](M6_MRCC.md#orca-700-interface-diagnostics)
shows status zero, normal termination and a final energy of 0 Eh even
though the MRCC process failed to launch (`res=32512`). The files
already written by ORCA allow two independent checks.

- The control record for the manual's `CCSD(T)_L` keyword matches
  the `CISD` control in all 21 fields on H₄/STO-3G.
- Contracting `fort.55` back to the occupied determinant reproduces
  all-electron RHF to 7.2 × 10⁻¹⁴ Eh. Freezing one orbital gives
  −0.393658572029 Eh on H₂O/STO-3G and −4.200612635193 Eh on
  HF/cc-pVDZ **relative to RHF**. The core and one-electron terms
  agree. Applying an extra unit offset to the first pair of indices
  in the all-electron ERIs explains all 120 and 5227 signed in-range
  comparisons respectively. The remaining indices cannot be recovered
  by this comparison.

[The numerical records](../benchmarks/data/mrcc_orca7.npz) concern ORCA's
external interface. No external correlated energy is inferred from them.

## Skala grid sensitivity and helper compatibility

For H₂O/def2-SVP with ORCA 7.0.0 DefGrid2, the H1 x gradient differs
from centered energy differences by 2.13, 4.32 and 8.66 × 10⁻⁴ Eh/bohr
at 0.004, 0.002 and 0.001 bohr. The negative and positive displacements
retain 12,749 and 12,748 points. Setting `WeightCut 0` gives 12,781
points on both sides and reduces the three errors below 6.4 × 10⁻⁶.
[The 56 controls](M6_SKALA.md#orca-700-controls) localize a discontinuity
to the interval where the count changes. DefGrid3 does not improve
consistently. The evidence concerns the sampled quadrature, with no
general conclusion about the derivative formula.

The same report records the tested AVX2 helper's failure with standalone
CPU LibTorch 2.14.1 and successful convergence with 2.12.0 on identical
input. Reject energies from failed `otool_skala` calls even when a final
energy line is present.

## Skala displaced SCFs in numerical frequencies

[Eight frequency jobs and twelve independent gradients](M6_SKALA_ORCA_HESSIAN.md)
isolate a separate effect on H₂O and NH₂. With ORCA 7.0.0, DefGrid2 and
0.002 bohr displacements, restarting the negative H(1)x points from
saved orbitals stops after three cycles. The density changes still
exceed the printed 1e−7 threshold under the default energy-based test.
The H(1)xx dipole derivatives differ from those of independent EnGrad
jobs by −0.01707348 and −0.01414102 e. Changing only the convergence
check to `%scf ConvCheckMode 0 end` reduces the differences to
+7.681e−6 and −2.134e−5 e. Reprojecting the archived tensors matches
ORCA within 0.0003 cm⁻¹ and 0.000005 km/mol. These controls indicate
SCF path sensitivity. They give no evidence for a projection error.

[Eight further Skala jobs](M6_SKALA_CUBIC.md#orca-700-requests) cover
the same two molecules. Four Hyperpol requests stopped before the SCF
with exit status 25. Four Freq or NumFreq Raman jobs converged the SCF,
then failed an exchange-kernel check in PROPINT with process status zero.
The latter produced no normal termination marker, Hessian or Raman table.
The [replay](../benchmarks/skala_orca_cubic.py) checks these conditions.
Neither group supplies a reference value for third derivatives. The
independent Skala calculations also show angular grid sensitivity for
the high-frequency NH₂ Raman activity through grid level 6.

## MR-EOM singles and SXD amplitudes

[The stage comparisons](M5_MR_EOM.md#validation-and-limitations) include
41 completed runs and six failures at the first iterative T residual
of H₃ and H₄. ORCA reports incompatible BLAS dimensions in these
one-virtual examples. CCPT completes on the same references.
[Active perturbative singles](M5_MR_EOM.md#a-perturbative-singles-convention)
also require distinguishing an EKT expression in the paper from the
additional contribution observed in ORCA 7.0.0.

Across three H₅ geometries, using the reported SXD amplitudes in the
independent final transformation reduces discrepancies of 72–337 μEh
to less than 0.32 μEh. At the shared T† input, an independent
1,024-state calculation reproduces the residual to 2 × 10⁻¹¹ Eh.
[The sign enumeration and rounding bounds](M5_MR_EOM.md#distinguishing-the-h5-sxd-residual-from-final-diagonalization)
exclude both effects alone as explanations. An additional approximation
or different equation convention remains possible.

For CAS(1,1), [subtracting a quadratic SXD term](M5_MR_EOM_SXD.md)
brings the largest error in 60 additional final energies below
2 × 10⁻¹⁰ Eh. All 770 printed amplitude magnitudes agree within
rounding. The CCPT comparison with unchanged amplitudes isolates a
contribution to the Hamiltonian itself. The direct Fock calculation
agrees with the unmodified KM equations and independently recovers
this residual at the alternative solution. The compatible convention
is optional. These results alone do not establish a defect in ORCA.

The [12-orbital state-averaged H₆ control](M5_MR_EOM.md#larger-unselected-spaces)
gives T-CC roots within 4.1 × 10⁻¹⁰ Eh. With an initial SXD norm
squared of 0.026552268 in both calculations, the first residuals
are 0.023501698 in ORCA and 0.023870362 with the KM default. The final
SXD-CC root difference reaches 515.307 μEh. For SXD-CCPT
the 16 printed amplitude magnitudes and CAS roots agree to print
precision while the third root in the enlarged space differs by
77.315 μEh.

An [independently enumerated subset of the quadratic
contractions](M5_MR_EOM_WICK.md#which-term-changed) accounts for both
differences. Removing it recovers the initial CC residual, the
iterative spectrum within 1.19 nEh and the CCPT spectrum within 0.6 nEh.
At U, averaging the active exchange block across the transformation
reduces a further 74.879 μEh difference to 0.49 nEh at CCPT. The
amplitudes at U are unchanged by that average. These are empirical
options. The public origin of the subtraction remains unresolved.

In [twelve more single-virtual references](M5_MR_EOM_WICK.md#the-single-virtual-control-and-numerical-convergence)
both iterative SXD and U stop at the first T residual with incompatible
BLAS dimensions. Activating SingularPT in SXD preserves all twelve
failures. Enlarging the basis of one H to give two virtuals removes
all these BLAS errors, though several iterations then fail to converge.
The [H₈ continuation](M5_MR_EOM_WICK.md) investigates an independent
root-existence issue. It cannot explain a BLAS failure.

The [mixed-double check](M5_MR_EOM.md#mixed-doubles-and-the-order-of-the-occupied-indices)
on three H₅ examples distinguishes two readings of the supplement.
It addresses the perturbative inputs. In a separate
[LiH orbital selection test](M5_MR_EOM.md#selection-controls)
the ORCA 30% cutoff keeps only one member of a degenerate π pair.
Keeping either component by hand reproduces the printed roots to
3 × 10⁻¹⁰ Eh. Electrolites retains the entire group at that boundary.
The two selection conventions give different correlated spaces.

## MR-EOM CAS-only spin blocks and the orbital range

**Assessment.** Explicitly suppressing all final excitations can
give an inconsistent CI spectrum in ORCA 7.0.0. The [class and
orbital-index controls](M5_MR_EOM_CLASSES.md#orca-700-cas-only-range-anomaly)
isolate the effect at T-CCPT, before SXD. Ordinary default spaces
are outside this observation.

* For H₅ CAS(1,1), allow 2h with no virtual particle. Three active
  electrons would need to fit in one orbital. Both inputs have one
  CSF. The energy changes from +1.580068748249 to −2.596206640261 Eh.
  The first agrees with the vacuum scalar plus the active one-body
  diagonal. The second agrees with the full Slater–Condon expression.
* In H₂O CAS(2,2), only the **triplet** gains 1h. The three-CSF
  singlet ground energy changes by 69.203894606 Eh. Its internal
  range changes from 4–3 to 0–3. The CASSCF orbitals, printed T
  amplitudes and T energy are unchanged.
* Reversing the input atoms changes H₆ CAS(4,4) by 0.036994023 Eh
  and NH₂ CAS(3,3) by 0.026525372 Eh. After restoring the AO order,
  the orbitals agree up to signs within 1e−12. Both changes fall
  below 1e−9 Eh with 1h in the higher spin block.

`python -m benchmarks.mr_eom_index` replays 35 completed pairs and
records three failed pairs separately. Dropping correlated inactive
occupations and shifting one index per integral pair reproduces all
140 anomalous roots within 5.54e−10 Eh. This identifies a numerically
equivalent contraction without claiming knowledge of the implementation.
The solver retains the inactive contributions and is invariant to the
phase test. It reproduces all 140 control roots within 5.22e−10 Eh.

## NDDO parameters, derivatives and overlap continuity

The [MNDO, AM1 and PM3 controls](M6_NDDO.md#validation-and-observed-differences)
compare ORCA 7.0.0 with OpenMOPAC 23.2.6. Three sources of disagreement
can be isolated experimentally.

* Explicitly changing the first Sb Gaussian coefficient in PM3 from
  −3.002028 to +3.002028 changes the SbH₃ nuclear repulsion in ORCA by
  0.023843658232 Eh. The latter choice reproduces OpenMOPAC. This is a
  parameter convention. The controls do not rank chemical accuracy.
* For 15 gradients a frozen-density central difference at ±0.01 bohr
  matches the ORCA printout to 7.69 × 10⁻⁸ Eh/bohr. With relaxation at
  ±0.0001 bohr, the derivative instead matches Electrolites to
  1.07 × 10⁻⁸. The two limits can differ by 1.04 × 10⁻⁴ Eh/bohr.
* The [GeH₄ breathing scan](M6_NDDO.md#a-discontinuity-in-hydride-overlaps)
  shows a discontinuity near a Slater integral expansion boundary.
  Shrinking the central step from 10⁻³ to 10⁻⁶ bohr reverses the sign
  (+0.20521 to −1.15706 Eh/bohr) in ORCA. Independent quadrature with a
  converged exponential gives a smooth derivative. A change of Taylor
  order in OpenMOPAC reproduces the jump to the available overlap
  precision. ORCA's internal implementation remains unknown.

[Archive](../benchmarks/data/nddo.json) · [Reproduction](../benchmarks/nddo.py) ·
[Regression tests](../tests/test_nddo.py)

## Local STEOM and a nominally excluded EA mode

The [water EA4 controls](M3_LOCAL_STEOM.md#a-fourth-ea-root-reported-as-excluded)
report an excluded fourth particle mode in direct local STEOM for both
rootwise and block solves. The first three IP and EA energies agree to
1 µEh, yet S1 moves by 2228 µEh. Tightening the residual test or removing
pair cutoffs fails to explain it. Removing the mode with `VThresh 0.005`
restores agreement, as does retaining it with `EASThrs 0`. In the latter
case the two solvers converge to EA4 = 0.815964 Eh. A dense charged
diagonalization and an explicit selection of pole 14 reproduce eight
neutral energies within 45.4 µEh. This implicates treatment of the
low-singles component and leaves its internal normalization unresolved.
A change of active space can change the physical model. It should not be
treated as a universal fix.

[Inputs and numerical evidence](../benchmarks/data/local_steom_orca7.json)
and [replay driver](../benchmarks/local_steom.py).

## Open-shell electron attachment and unreliable convergence flags

In the [NH₂ β attachment test](M3_LOCAL_EOM.md#nh₂def2-svp-ea-and-orca-700)
with five bt-PNO roots and `TCutPNO 0`, increasing `MaxIter` to 250
yields a normal exit at iteration 213. Two independent directories give
the same five warnings about forced convergence on the last step. The
last residual is 113.648984909284 for `DTol 1e-8`. The spectrum includes
−1.596883 Eh, a repeated 0.202902 Eh and 8.681926 Eh. With `EASThrs 0`
ORCA reports nonconvergence. These outputs establish a conflict between
the stopping message and the numerical residual. They cannot serve as
converged reference energies.

In 14 three-root pairs, enabling `DoDyson` preserves the printed EA
energies and then aborts in the second-order Dyson stage. Runs with and
without a frozen core are affected. The [archive](../benchmarks/data/local_uea_orca7.json)
retains the diagnostics. [Its parser](../benchmarks/local_uea.py) rejects
failed and warning-affected cases as numerical references.

## NDO spectroscopic forces, electron counts and CIS roots

On 14 [CNDO/S, INDO/S and ZINDO/S components](M6_NDO.md#reported-spectroscopic-gradients)
the gradient and the central difference of the program's own energy have
opposite signs. For ZINDO/S H₂ at 0.74 Å they are +0.61067485 and
−0.09933739 Eh/bohr, respectively, using a 0.001 bohr displacement.
The analytic derivative is −0.09933710 Eh/bohr. A separate closed-form
test varies bond length, charge, resonance and Coulomb parameters. All 72
reported energies agree within $5\times10^{-13}$ Eh. Reproducing all
72 printed gradients at this precision requires a different scale in
the two-centre Coulomb denominator and a 0.01 bohr central quotient.
See the [three-step controls and formulas](M6_NDO.md#reported-spectroscopic-gradients).
Even a consistent derivative of this spectroscopic model should not be
used for geometry optimization.

The [24 Y and Zr controls](M6_NDO.md#electron-count-on-y-and-zr)
print one fewer valence electron per neutral atom than the integer
valence implied by a krypton core. Explicit parameter 29 corrects both
the electron count and the nuclear repulsion. Adjusting only the
fractional d-shell population does not correct either quantity.

Some [ethylene, formaldehyde and ZrH₄ CIS calculations](M6_NDO.md#cis-root-sets)
omit low roots that reappear on requesting more states. The largest
ZrH₄ shift is 0.891980 eV. For semiempirical MP2, the
[39 LEANSCF terminations](M6_NDO.md#mp2-program-termination) on this
installation occur during printing. Adding only
`%output Print[P_Loewdin] 0 end` lets [all 39
finish](M6_NDO_MP2_GRAD.md#orca-700-printing-controls).

[Main archive](../benchmarks/data/ndo.json) · [4d controls](../benchmarks/data/ndo_periodic.json) ·
[Parameter controls](../benchmarks/data/ndo_custom.json) · [Replay](../benchmarks/ndo.py)

## Valence MP2 gradients

In [42 full-space ORCA 7.0.0 comparisons](M6_NDO_MP2_GRAD.md#orca-700-engrad-discrepancy)
on H₂, water and NH₂ across fourteen Hamiltonians, the direct MP2
`EnGrad` result differs from a four-point derivative of the same
program's energy by 0.00565 to 1.147 Eh/bohr. Electrolites agrees
with the energy derivative to 1.03e−7 Eh/bohr, or 1.52e−7 with
nine further orbital windows. The 147 native derivative checks on
CPU and A100 agree within 1.37e−9 Eh/bohr.

Substituting derivatives of auxiliary Gaussian integrals into the
valence problem reproduces 336 direct components to 3.00e−7 Eh/bohr.
For [H₂ at 0.75 Å](M6_NDO_MP2_GRAD.md#independent-on-site-shift),
changing both on-site terms from −7 to −20 eV leaves the energy
slope invariant to 6e−13 Eh/bohr. The direct gradient changes by
−0.319122275082 (CNDO/2) and −0.319463112445 (ZNDDO/1) Eh/bohr.
The printed Gaussian overlap predicts both changes within 3e−12.
This identifies a consistent differential model for the discrepancy.
The internal implementation has not been established.

## ZNDDO stationary states, spectra and spin diagnostics

For [linear ZnH₂ at 1.51 Å](M6_ZNDDO.md#inverted-occupations-and-insufficient-scf-convergence),
the `VeryTightSCF` ZNDDO/1 solution has an inverted gap of −0.009299 Eh.
A direct symmetric occupied–virtual rotation confirms negative curvature
of −1.336953 Eh/rad². With `ConvCheckMode 0` ORCA finds a state
0.356935315 Eh lower. A reported stationary solution needs a separate
occupation and stability check.

For [doublet OH](M6_ZNDDO.md#cis-and-spin-diagnostics), the four ZNDDO/1
CIS spin expectations include −0.665466 and all lie below 0.75. This is
incompatible with $\langle S^2\rangle=M_S(M_S+1)+\|S_+\Psi\|^2$.
An explicit determinant expansion agrees with the native spin calculation
to $10^{-13}$, while the excitation energies agree with ORCA to
$4\times10^{-7}$ Eh. For FeCl₂, increasing the requested root count
from 16 to 40 changes the lowest four roots. A full 122-root comparison
and dense CIS confirm the lower set.

[Observed outputs and inputs](../benchmarks/data/znddo.json) ·
[Replay](../benchmarks/znddo.py) · [Independent checks](../tests/test_znddo.py)

## EA-EOM satellite, COSX grid and particle ladder

The [water exchange controls](M3_LOCAL_EOM_RI.md#exchange-grid-and-ri-ladder-controls)
give a physical explanation for a 1.168 mEh difference in an EA satellite.
In ORCA 7.0.0 the RI-MO benchmark is 0.653659 Eh. Using COSX for K(R)
on 712 points gives 0.652491 Eh. At 49,240 points it is 0.653356 Eh.
The 0.865 mEh grid effect repeats with conventional integrals. In an
independent operator test, replacing only the bare particle ladder of the
fitted Jacobian by conventional integrals accounts for 0.303 mEh. Both
choices should be matched before attributing a shift to truncating or
back-transforming a pair space. This example provides no evidence of an
ORCA implementation error.

[Exchange-grid inputs and results](../benchmarks/data/local_eom_cosx_orca7.json)
and [independent test](../benchmarks/local_eom_cosx.py).

## DLPNO-NEVPT2 and screening with four zero cutoffs

In NH₂, CH₂ and NH₃ hydrogen complexes, zeroing the PNO, DOI,
pair-overlap and fitting thresholds still allows A, B and E pairs to be
skipped. ORCA's local and RI-FIC totals differ by up to 4.41 µEh.
[Directed dipole estimates and separate contractions](M5_DLPNO_NEVPT2.md#screening-and-domain-controls-on-hydrogen-complexes)
reproduce the reported tails and class energies. When only one E direction
survives, the exchange contribution still enters its energy. With the
tested diagonal domain extension, PAO floor and Mulliken partitioning,
36 runs agree in total correlation energy and individual classes within
$6\times10^{-12}$ Eh. This resolves the difference on those inputs
through additional screening conventions. The separate three
`TCutPre` parsing failures give no energies.

[Hydrogen complexes and threshold scans](../benchmarks/data/dlpno_nevpt2_domains_orca7.json)
and [replay](../benchmarks/dlpno_nevpt2_domains.py).

### One correlated inactive orbital and the core threshold keyword

Seven ORCA 7.0.0 DLPNO calculations on H₄, CH₂, NH₃ and N₂ with exactly
one correlated doubly occupied inactive orbital terminate in `Vijab`
with a missing-column error in `qcdomain.cpp`. All four matching RI-FIC
calculations succeeded, as did local controls with two or three correlated
inactive orbitals. Six further parser probes rejected both `TCutPNO_Core`
(manual §3.18.3) and `TCutPNOCore` in `CASSCF::PTSettings`.
See [matched controls, core scaling and inputs](M5_DLPNO_NEVPT2.md#orca-700-termination-with-a-single-correlated-inactive-orbital).

A separate difference up to 0.216 μEh in N₂⋯He is accounted for by
active CI and density prescreening. The [matched local and RI-FIC
comparison](M5_DLPNO_NEVPT2.md#separating-ci-and-density-prescreening-errors)
does not implicate the PNO truncation or an error in ORCA.

### Local class H in separated fragments

For [CH₂ and water at 9.5 Å](M5_DLPNO_NEVPT2_H.md), the iterated H
term in ORCA 7.0.0 is −0.326192303874 Eh. With a global auxiliary
space and no PNO truncation, a positive-definite ordered-pair problem
gives a lower bound of −0.254953544324 Eh for any projected minimum.
The dipole correction is separate. The computed value falls below that
bound by 71.24 mEh. Reversing the fragment order changes the result by
7.77 mEh. Disabling either H pair screening or the PAO restriction
eliminates the large discrepancy.

For [26 waters and CH₂](M5_DLPNO_NEVPT2_H.md#local-terms-at-81-atoms),
the CPU and GPU full RI-FIC energies agree with ORCA within 3.4 nEh.
The default local H projection in ORCA falls 0.4614 Eh below the
bound for the measured local source error. At zero pair threshold
the large excursion disappears. A smaller −35.462582 μEh difference
tracks the initial energy sum of 3,351 pairs retaining no PNOs,
−35.462157 μEh. This energy also enters the PNO tail. The checks
distinguish the two effects and leave their internal cause open.
Electrolites checks PAO coverage and counts the tail once.

In [four all-electron iron controls](M5_DLPNO_NEVPT2_METALS.md#frozen-semicore-and-all-electron-results)
the H discrepancy also agrees with the signed sum over zero-rank
pairs to within 0.1 nEh. It vanishes at `TCutPNO 0`. A separate
[FeO screening difference](M5_DLPNO_NEVPT2_METALS.md#flat-boys-directions-in-feo)
was traced to a flat Boys direction in Electrolites. Refining the
localization to a maximum restores the ORCA negative curvature and
the same B selection.

The [2,063 H iterations from the separation series](M5_DLPNO_NEVPT2_H.md#observations-throughout-the-h-iterations)
distinguish the two effects in the original 79 jobs. For the nine
controls with empty keys and full PAO coverage the same additive offset
is present at every step to 2.82e−11 Eh. All 39 controls that need
diagonal PAO additions already have a different maximum residual
before the first update. The 31 remaining controls agree throughout
to 3.70e−11 Eh.

## DLPNO-NEVPT2 atom order with partial core freezing

The [core-selection archive](M5_DLPNO_NEVPT2_CORE.md#partial-freezing-in-orca-700)
contains 142 successful ORCA 7.0.0 runs on synthetic CH₂ plus X systems.
Move X from the last line to the first without changing the geometry or
options. At `FrozenCore -10` the local second-order energy changes by
−1.34260 mEh for Zn, −2.10120 mEh for Br and +4.35983 mEh for Kr.
I with `FrozenCore -2` gives +2.21469 mEh. These inputs freeze ten or
two electrons, respectively. The corresponding FIC changes are below
6.1e−12 Eh and local changes for full or chemical-core correlation are
below 1e−10 Eh. Matched occupied subspaces survive the AO permutation.

Setting `TCutDOij`, `TCutDO`, `TCutMKN` and `TCutPNO` to zero leaves
a +4.44182 mEh Kr change. Preselection and Fock cutoffs remain active.
In Zn, keeping different members of the printed six-orbital localized
core reproduces both partial-freeze energies within 0.15 μEh. An
order-dependent choice of retained orbitals is plausible. The internal
coefficient matrix would be needed to confirm the mechanism.

[Independent multiple-start Boys checks](M5_DLPNO_NEVPT2_CORE.md#separating-multiple-boys-extrema-from-the-core-choice)
separate this effect from smaller differences due to local extrema.
Choosing by localization objective reduces the Electrolites permutation
difference to at most 4.94e−12 Eh across 13 pairs.

## DLPNO-NEVPT2 with selected roots and a shared inactive basis

In [85 completed ORCA 7.0.0 controls](M5_DLPNO_NEVPT2_STATES.md#selecting-states-and-reading-energies)
the final energy equals the sum over the selected states with their
original weights. Selecting only a zero-weight state of CH₂ yields a
final value of zero even though its corrected energy is −38.874261455990 Eh.
Use the per-state block and original root index for comparisons.

[Reversing the selection order](M5_DLPNO_NEVPT2_STATES.md#reversing-only-the-selected-roots)
changes the local energy of NH₂ doublet 2 by −16.462 μEh. The canonical
RI-FIC value stays unchanged. Reusing the first selected state's
localized inactive basis reproduces the shift, even in complete external
domains. Fixing the frozen span removes the shift to 1e−10 Eh in that
limit. The corresponding truncated ORCA calculation without frozen
orbitals changes by −0.267 μEh. These controls implicate the choice of
frozen orbitals. They do not identify the internal implementation.
The default here chooses each state's inactive space independently.

The [separate H₂CO E-class difference](M5_DLPNO_NEVPT2_STATES.md#an-independent-e-discrepancy-for-correlated-cores)
of 3.74–3.85 μEh in all-electron calculations is sensitive to the
multipole cutoff. Doubling it restores the E contribution but shifts a
different state's B contribution by about 1 μEh. We retain the default.

## Local NEVPT2 screening under active-orbital sign changes

The [rotation and translation controls](M5_DLPNO_NEVPT2_SCREENING.md#observations-in-the-orca-output)
separate this H₂CO effect from a frozen-core choice. Across 24 axis
orientations ORCA 7.0.0 changes the numbers of omitted E and B orders
for singlets 0 and 2 from (4,6) to (2,8). The CASSCF energies differ
by less than 5.1e−11 Eh. Translations and atom permutations leave both
counts unchanged. The E energy moves by −3.8543 μEh and B by +1.0201 μEh.
For CH₄ the B contribution moves by −0.4219 μEh.

At [fixed geometry](M5_DLPNO_NEVPT2_SCREENING.md#independent-tests-and-interpretation),
changing the active MO signs and CI representation together leaves the
physical state unchanged. Feeding positive dipole magnitudes into a
signed active-space projection reproduces all three jumps within
4e−12 Eh. It also reproduces the printed B and E counts across 128
local roots. A separate determinant contraction explains which estimates
cross 1 μEh. This is evidence for a phase-sensitive screening convention.
ORCA prints aggregate counts and tails, so the exact internal rule is
undetermined. The default screen, the angular bound and complete RI-FIC
preserve all eight contributions in the fixed-geometry controls.

## DMRG density termination and the two inactive holes

In the [18 BLOCK controls](M4_DMRG_DENSITY.md#block-and-the-full-density)
for H₄, H₅ and H₆ the energy and first-order cases finished normally.
All nine full-density cases stopped with status 11 after `Incorizing
ADC`. The minimal pair changes only the requested density. Removing
the request for natural orbitals does not prevent the stop. The matched
CSFCI calculations completed. The observations establish an input
dependence, without identifying a cause.

[Two additional CSFCI examples](M4_DMRG_DENSITY.md#a-two-hole-diagnostic)
on H₇ and H₈ reproduce a different discrepancy in full FIC densities.
The ordered MPS and spin-string densities agree within 1e−14. Swapping
only the two class E hole labels reduces the largest dipole difference
against ORCA from 4.11e−4 to 7.68e−9 e bohr. The first-order and QD
reference tests require no such change. The swapped expression is
confined to the diagnostic.

## FIC-NEVPT2 unrelaxed density depends on the integral transformation

In [47 complete-space RI comparisons](M5_DLPNO_NEVPT2_DENSITY.md#matched-state-selections-with-ri-integral-transformation)
the ORCA 7.0.0 second-order energy agrees within 1.74e−11 Eh.
The first-order density also agrees, but the squared first-order norm
differs by more than 1e−8 for 38 states. Doubling the class B amplitudes
with two distinct inactive holes in the canonical basis reproduces all
47 unrelaxed density matrices within 5.04e−9. For the third N₂⋯He
singlet this predicts a norm excess of 0.00766154618, compared with
0.00766154579 observed.

[Sixteen controls](M5_DLPNO_NEVPT2_DENSITY.md#a-separate-switch-experiment)
separate the JK algorithm from the integral transformation. Conventional
transformation instead requires exchanging the two inactive hole indices
in class E to reproduce the output. On CH₂ and NH₂, eight explicit
determinant checks recover the unchanged spin densities within 4.22e−15.
Each matching modification increases the projected Dyall residual from
at most 2.15e−17 Eh to 0.00920–0.0567 Eh. This points to an inconsistency
in the unrelaxed density or its intermediates. The controls cannot
identify its implementation in ORCA. Both changes are confined to the
diagnostic benchmark.

## Orbital and direct terms in DKH hyperfine response

**Scope.** The [one-electron DKH audit](M6_DKH_HFC.md#orca-700-controls)
uses `aorb` with `SOCFlags 1,0,0,0`, UHF and no one-centre
approximation. Of [86 ORCA 7.0.0 inputs](../benchmarks/data/dkh_hfc_orca7.json),
82 completed. Four axial F–H⁹⁺ responses failed at iteration 127.
The evidence below uses converged tensors.

* Tightening the CP tolerance to 10⁻¹² matters even at first order.
  The two ORCA perturbation orders SOC0 and NucOrb then agree within
  2.71 × 10⁻⁶ MHz over 32 pairs at the specified artificial prefactors.
  At PC1 the exported SOC0 density contracted with the independent
  nucleus-orbit operator reproduces nine raw tensors within
  1.29 × 10⁻¹⁴ bohr⁻³.
* With DKH2 and PC2, the three `A(DIA)` projections in each of nine
  molecular cases agree with half the explicit mixed derivative of
  Sandhoefer et al. [Eq. A5](https://doi.org/10.1063/1.4792362)
  to the precision printed. The full derivative also follows from
  independent signed differences of the negative-energy sum.
* On PH₂ the maximum Cartesian discrepancy using the exported SOC0 and
  spin densities is 0.0057881 bohr⁻³. Halving the explicit derivative
  leaves 6.9241 × 10⁻⁵ bohr⁻³. The reverse contraction using the exported
  NucOrb density and the independently derived SOC matrix leaves
  6.5758 × 10⁻⁹ bohr⁻³ with the same half term.
* In seven converged single-p-shell pairs, reversing the second-order
  NOC correction in the PC2/PC1 orbital ratio reproduces `A(ORB)` within
  9.07 × 10⁻⁵ MHz at `PPP=10000`. The unrounded response densities give
  a separate check. At exponent 6 the SOC0 PC2/PC1 ratio agrees to
  3.87 × 10⁻¹⁴, whereas the NucOrb spin response gives 1.00012466999307
  against 0.99987533000693. Reversing the NOC correction predicts
  1.00012466999307. This change leaves appreciable residuals
  for PH₂ and PHF. The sign test has limited scope.

These data isolate a direct-term normalization difference and a separate
NOC discrepancy. The origin inside ORCA is unknown. Electrolites keeps
the parent Hamiltonian derivatives. Run `python -m benchmarks.dkh_hfc_orca`
for the stored comparisons and see the [reproduction steps](M6_DKH_HFC.md#reproduction)
for both response density exports.

### Separating the NOC and SOC0 effects

The [radial and speed controls](M6_DKH_NOC_AUDIT.md) cover 48
converged calculations at four speeds of light. With momenta in
ascending order, copy the upper triangle of the odd electric block
to the lower and negate the resulting NOC correction. With half the
mixed term, the largest fixed SOC0 density error across the nine
molecular PC2 matrices falls to 1.04e−14 bohr⁻³. The reverse route
requires a separate SOC factor $(0.00729735253327\,c)^2$ and agrees
within 1.06e−14 bohr⁻³. The exported SOC0 density already includes it.

On [72 additional displacements](M6_DKH_HFC_GRAD.md#displaced-orca-700-controls)
the same prescription reproduces the observed matrices to 8.55e−15
bohr⁻³ and the five-point derivatives to 8.95e−13 bohr⁻⁴ using the
exported densities. The independent negative-energy state sum on the
tight radial control gives a maximum NOC error of 2.79e−12 bohr⁻³ for
the parent formula and 5.22e−2 bohr⁻³ for the upper-triangle rule.
The latter remains a diagnostic. These observations constrain the
observed contractions and leave ORCA's internal implementation unknown.

## DKH hyperfine spin-dipole term for two radial functions

The [one-electron controls](M6_MAGNETIC_PC.md#tracing-the-dkh-spin-dipole-difference)
remove the molecular SCF and two-electron terms. With a single radial
p function the DKH values agree. With Gaussian exponents 120 and 19
bohr⁻² on Ga³⁰⁺ the DKH2 parallel spin-dipole term is 766.04524829 bohr⁻³
from the field derivative and 764.98979901 bohr⁻³ in ORCA 7.0.0.
Interchanging the two radial indices of the spin-dipole block **before**
transformation gives 764.98979901 bohr⁻³. X2C agrees with the original
order on the same basis. The energy and isotropic term agree for both
methods. This rules out a common scale factor on these controls.

The implementation follows the ket derivative in the published
one-electron Hamiltonian, checked with independent four-component
finite fields. The index interchange is only a diagnostic. The [check of the cited paper](M6_MAGNETIC_PC_SANDHOEFER.md#checking-the-paper)
examines Table I and both appendices. It gives no basis for applying
a different index order to only one part of the tensor.

### Rotating the molecule changes printed relativistic HFC elements

In the [independent one-electron rotation test](M6_MAGNETIC_PC_SANDHOEFER.md#a-rotation-check-independent-of-electrolites),
a cyclic permutation of the axes maps the original zx component to yz.
On CLi₃¹⁴⁺ ORCA 7.0.0 DKH2 reports −0.6036763531 and −0.6036697604
bohr⁻³ for that same component, respectively. The discrepancy equals
65,927 output units at the selected print precision. Both orientations
give 138.225792531869 Eh. A second proper rotation and two other
relativistic methods confirm discrepancies in the printed spin tensor.
The nonrelativistic control obeys the expected rotation within rounding.
The result is limited to these inputs and the `aiso, adip` output.
The internal cause is undetermined. Replay with
`python -m benchmarks.magnetic_pc` and
`python -m benchmarks.magnetic_pc_sandhoefer`.

The [neutral-molecule check](M6_MAGNETIC_PC_ORIENTATIONS.md) compares
112 new ORCA 7.0.0 outputs. On PHF, exchanging x and y and negating all
coordinates changes the equivalent xy element of the symmetric X2C
order-2 matrix from 37442.8589 to 37442.6055 MHz with `PPP=1000000`.
Across six permutations the largest off-diagonal span is 2.53e−7 bohr⁻³,
against 4.51e−9 for NR. The traceless eigenvalues also change. Using
the two ordered components inferred from the six ORCA matrices predicts
a seventh, tilted matrix to 6.65e−9 bohr⁻³. Simply rotating the symmetric
mean leaves 1.02e−7. For FeF₃ DKH2 the off-diagonal span is 1.24e−8
bohr⁻³ but the six-frame mean still differs from the direct symmetric
Pauli result by 1.23e−4 bohr⁻³. An axis-dependent choice of elements
alone cannot explain the DKH difference. The benchmark tests both
effects separately and the production tensor retains all nine entries.

### The spin-dipolar difference persists in nuclear derivatives

The [displacement test](M6_MAGNETIC_PC_GRAD.md#verification)
uses the preceding component selection rules without readjustment on
[64 additional ORCA 7.0.0 calculations](../benchmarks/data/magnetic_pc_grad_orca7.json).
On CLi₃¹⁴⁺ the maximum DKH2 symmetric traceless difference for the
specified direction is 0.007425, 0.007466 and 0.007469 bohr⁻⁴ at
successively halved steps. Extrapolating the two finest five-point
formulas gives 0.007469 bohr⁻⁴, against 1.19e−7 for the isotropic part.
The independent Pauli derivative agrees with the analytic full tensor
within 2.1e−9 bohr⁻⁴. Using the AO-transposed spin-dipole term together
with the earlier triangular selection reproduces the printed derivative
to 1.42e−7 bohr⁻⁴. The X2C discrepancy of 3.90e−5 bohr⁻⁴ is explained to
5.5e−8 by triangular selection alone. These are finite differences of
printed static tensors. No ORCA analytic HFC gradient is assumed.

A [many-electron control on sextet FeF₃](M6_ELECTRIC_PC_GRAD.md#independent-orca-700-comparisons)
uses [30 further displacements](../benchmarks/data/electric_pc_grad_orca7.json).
The two sets of UHF solutions agree within 2.25e−9 Eh in energy and
4.60e−7 in ⟨S²⟩. Removing the common 10⁶ MHz bohr³ prefactor leaves
a DKH2 symmetric spin-dipole slope difference of 8.31e−5 bohr⁻⁴ for
both point and Gaussian nuclei. With the previously inferred selection
the entire tensor agrees to 6.15e−8 bohr⁻⁴. Meanwhile the EFG and
contact slopes agree within 2.4e−7 bohr⁻⁴ for all five models.
Both X2C HFC conventions are within numerical noise for this direction.
An earlier FeF²⁺ series failed the SCF state check and was excluded.
The [numerical controls](M6_ELECTRIC_PC_GRAD.md#precision-of-the-scalar-core-and-orbital-equations)
also document a separate roundoff problem in the Electrolites scalar
core reconstruction, corrected before comparing these derivatives.

## Water PBE0 SmartSCF after rejected Newton steps

In the ORCA 7.0.0 DefGrid3 RKS calculation, two rejected NR proposals
precede a final reported energy 1.212014e−3 Eh above the AH result.
Starting conventional SCF with the NR orbitals reduces the gap to
9.80e−8 Eh at the first evaluation and recovers the AH solution.
The independent [integral and orbital checks](M1_SMARTSCF.md#orca-700-comparison-and-reproducible-rks-discrepancy)
use the exported occupied orbitals. Their one-electron terms reproduce
both runs within 6e−10 Eh. The Coulomb plus exact exchange difference
is 7.71e−10 Eh for AH and 1.5602e−3 Eh for NR, independent of the
XC quadrature. Two grids and two finite steps confirm a downhill
orbital rotation for NR. This is evidence of an inconsistency between
the reported energy and saved orbitals in this example. Its internal
cause is undetermined. Replay the 28 controls and derivative checks
with `python -m benchmarks.smartscf_orca`.

## Seventh-order FIC-NEVPT output carries a fifth-order label

The ORCA 7.0.0 CH₂/STO-3G singlet CAS(2,2) run with
`CIType FIC-NEVPTX(SD)` and `NEVPTOrder 7` prints `FIC-NEVPT5(SD)`
and uses a `FIC-NEVPT5.SD.nat` suffix. The printed increments include
orders six and seven. The [same-orbital comparison](M5_FIC_NEVPT_PROPERTIES.md#order-seven-labelling-in-the-orca-output)
finds a maximum AO density error of 1.66e−11 at order seven and
1.11e−2 at order five. Energy, dipole and reference weight also
select order seven. For this input the discrepancy concerns the label.
Check the requested order and the last energy increment before using
the file name to identify a density. The replay command is
`python -m benchmarks.fic_nevpt_properties`.

## Reading shifted FIC-NEVPT2 denominator warnings

[Ninety-two ORCA 7.0.0 controls](M5_DLPNO_NEVPT2_DENOMINATORS.md) include
high reference roots with 24 negative denominators. For BeH₂ the class A
warning changes from −0.00191604478125 Eh at zero shift to −10.43960645312077
Eh at an imaginary shift of 0.2 Eh. The latter is consistent with the
effective denominator of the Hylleraas energy. Its expression
$(d^2+\eta^2)^2/[d(d^2+2\eta^2)]$ predicts the printed values across the
shifted controls within $7.1\times10^{-12}$ Eh. Use the raw signed diagonal
to assess a near-zero gap. The calculation does not establish which
internal quantity ORCA passes to its warning routine.

With `MaxWarnings 1`, CH₄ prints six D entries but only one C entry.
Positive small gaps can also go unreported under `TSmallDenom`.
The independent checks therefore count each signed class directly.
The archived local DLPNO calculations did not change energy when the
imaginary shift was changed. The shift comparison applies to canonical FIC.

## DLPNO-NEVPT2 reports a total correction at the iteration limit

ORCA 7.0.0 terminates normally and prints an E₂ in [three quintet
CAS(6,5) cases](M5_DLPNO_NEVPT2_DIIS.md#iteration-limit-evidence-in-orca-700)
where local iterations exhaust the PT limit above tolerance. For FeH₂
and FeF₂ with `PTSettings MaxIter` of 1 and 3, none of the 51 traces
carry a convergence mark. Their last H residuals are 7.1e−3 and
9.3e−4 Eh. Repeating with 100 updates changes E₂ by 1.748 and
0.148 mEh. In FeO with one DIIS vector, four traces lack a mark at
30 steps and the difference is 2.775 nEh. The CASSCF limit stays at
100 and all three references converge. For these inputs, check the
individual local residuals before using the reported energy.
Electrolites raises on an exhausted iteration limit and retains the
trace for inspection.

## DLPNO-NEVPT2 isotope dependence and a separate He abort

In [CH₂ and water at 7 Å](M5_DLPNO_NEVPT2_D.md#what-changes-in-orca-at-fixed-nuclei),
changing just the carbon mass to 13.003355 u changes the ORCA 7.0.0
correlation energy from −0.295187083037 to −0.295187069351 Eh. Changing
just oxygen to 17.99916 u gives −0.295187106243 Eh. The CASSCF energy
and the numbers of screened terms are unchanged. Only the A and D
corrections move. This small dependence on the choice of mass occurs
without a finite nuclear mass correction. The optional Electrolites
D model uses neutral transition densities. Its mass independence
does not extend to the A compatibility model.

With [one isolated He atom](M5_DLPNO_NEVPT2_D.md#four-atoms-and-an-isolated-h-hole)
7 Å along z from carbon, ORCA skips two H pairs and stops at
`qcdomain.cpp:1972`. Setting `TCutDOij 0` restores six pairs and gives
−0.078817634111 Eh, within $2.4\times10^{-12}$ Eh of the independent local
calculation. The cause inside ORCA remains open.

## Semiempirical CIS excited-state gradients

Across [104 isolated positive roots](M6_NDO_CIS_GRAD.md#orca-700-cis-engrad-discrepancy)
for 14 Hamiltonians, the printed component and the program's own
excited-state energy difference at $10^{-4}$ bohr differ by at least
0.0007449 and up to 1.6931 Eh/bohr. The native analytic gradient agrees
with a four-point same-state derivative of native energies within
$6\times10^{-9}$ Eh/bohr, including truncated orbital windows.

A [closed-form H₂ control](M6_NDO_CIS_GRAD.md#closed-form-h₂-control)
has only one excited configuration in each spin sector. Its total energy
is independent of the resonance parameter. Changing it from 11.8 to 16 eV
in ZNDDO/1 leaves all three ORCA singlet energies unchanged to 12 decimal
places, while the reported gradient changes from +0.298853254018 to
+0.229552790042 Eh/bohr. The central energy derivative is −0.12310532.
An independent [Gaussian AO derivative substitution](M6_NDO_CIS_GRAD.md#independent-derivative-substitution-test)
reproduces 42 such reported gradients within $3.54\times10^{-7}$
Eh/bohr. This supports a mismatch of energy and derivative models.
The exact internal source remains unconfirmed.

[Gradient and displacement archive](../benchmarks/data/ndo_cis_grad.json) ·
[Reproduction](../benchmarks/ndo_cis_grad.py) · [Tests](../tests/test_ndo_cis_grad.py)

## Native GFN1 and GFN2 parameter export

Setting `WriteXTBParam true` alone changes the calculated electronic
state or energy for 16 of 22 molecule and method combinations. For
[AuF with native GFN2](M6_GFN_PARAMETERS.md#a-minimal-control) the
reported energy moves from −8.577870345810 to −6.368159787063 Eh.
Even an explicit `ReadXTBParam false` leaves the shift intact. Reading
the raw JSON in a fresh process reproduces the shifted value.

Where the declared shell order is d,s,p the exported `refocc`,
`lgam`, `shpoly` and (GFN2 only) `kcn` follow s,p,d. Reordering just
those arrays in a copy and reading that copy restores the default
energies, gradients, orbital energies, occupations and Mulliken
populations for all 22 combinations at output precision. Other arrays
already match the declared order. This identifies a sufficient repair
for these files. The internal point at which writing affects the energy
is unknown. The [conversion](M6_GFN_PARAMETERS.md) is for fresh
ORCA 7.0.0 exports only.

[134-run archive](../benchmarks/data/gfn_parameters.json) ·
[Reproduction](../benchmarks/gfn_parameters.py) · [Tests](../tests/test_gfn_parameters.py)

## Native xTB fractional-occupation populations

With `XTBFOD true` the section headed `MULLIKEN ATOMIC CHARGES`
can use the fractional-occupation density. For neutral H₂O at 300 K,
GFN2 prints 6, 1 and 1 in this column, a sum of 8. The corresponding
ground-state charges sum to zero. Across [36 controls](../benchmarks/data/gfn_fod.json)
the column sums give the number of valence electrons minus the printed
FOD trace. Atom by atom the expected values are the valence reference
occupations minus the FOD density contracted with the AO overlap.
The [tests](../tests/test_gfn.py) check both totals and individual
atoms. This affects interpretation of a heading. Enabling FOD leaves
the energies at the same temperature unchanged in the paired controls.

The [independent GFN1 and GFN2 controls](M6_GFN.md#two-controls-that-distinguish-implementation-choices)
also separate a 4sp/5sp Gaussian convention from two finite-temperature
stationary states of OH. In both cases an explicit choice recovers the
ORCA value. These tests give no indication of an ORCA energy error.

## Native GFN2 on doublet CuH₂

With strict SCF checks, the ORCA 7.0.0 default mixer reported convergence
in 44 cycles with the occupied orbital 6 above empty orbital 8 by 0.460803
Eh. The first H z derivative was −0.091911 Eh/bohr. Six central differences
of ORCA's own tight energies were between −3.01601 and −3.01425 Eh/bohr.
Changing only `UseXTBMixer false` gave convergence in 271 cycles, lowered
the energy by 2.140708 Eh and brought all six differences within
5e−7 Eh/bohr of the reported −0.027152 Eh/bohr derivative.

The printed orbitals give consistent energy, charges and Fock matrix
only in the latter test. The [60 calculations and independent orbital
reconstruction](M6_GFN_CUH2.md) include atom order and axis controls.
The inconsistency is reproducible in the gas phase. Its source in the
executable is unknown.

The [thermal stability tests](M6_GFN_STABILITY.md) find two negative
curvatures at the differentiable solution. Both an extra KDIIS keyword
and a separate 45° rotation with the mixer off yield a lower ORCA state
within 3e−9 Eh of the native minimum. The 467.303 μEh saddle-to-minimum
gap is much smaller than the mixer discrepancy. In atomic O a rotated
guess also recovers a lower energy at 300 K. At 432 and 433 K the
relative ordering of split and equal occupations reverses, as predicted
by a separate oxygen 2p calculation. These are state-selection effects.

## Native ALPB startup on small molecules

[256 matched minimal inputs](M6_GFN_ALPB.md#small-systems-and-orca-700-startup)
vary only the method and gas/water switch per geometry. All nine tested
atoms with valence electrons stop during ALPB startup for all four
GFN1/2 and spGFN1/2 models in ORCA 7.0.0. All 13 diatomics stop under
GFN1 and spGFN1 in water. GFN2 and spGFN2 diatomics and all tested
systems with three or more atoms return ALPB energies. A separate set
repeats the spGFN1 CuH⁺ failure in 25 solvents. Both the native and
tblite solvers here evaluate these systems. The archive separates
startup failures, zero-valence rejections and post-SCF failures.

## Multi-level IP-EOM fragment assignments in the manual

The example in `3.12.12 (printed p. 419) specifies NormalPNO and
LoosePNO for the same pair `{1 1}`, leaving `{1 2}` implicit.
[ORCA 7.0.0 controls](M5_MULTILEVEL_EOM.md#orca-700-and-the-manuals-ip-example)
on a water dimer give Normal on both pairs for either ordering of
the duplicate rules. Omitting the duplicate leaves all three IP
roots unchanged. Explicit Loose on the contact changes the number
of included pairs from 17 to 10 and the third IP from 0.527914
to 0.530788 Eh. The distinction matters for reproducing the example.
The actual settings used for the hydrated thymine table are unknown.

In the same controls `MP2FragInter` changed the ground correlation
energy but left the first three IP and EA roots unchanged at printed
precision. We retain the manual's limitation on MP2 layers in EOM.

## Conventional AUTOCI single points on water

[Stored-integral controls and reproduction](M5_MP5.md#orca-stored-integral-controls)
compare 12 UHF calculations. Adding `Conv` to all-electron
H₂O/6-31G changes the third-order increment from −0.001458015071 to
−0.047280198263 Eh in AUTOCI-MP3. AUTOCI-MP5 aborts at
`Cont.GetLocMatrix` in `mdci_alcomp_util.cpp`, line 8102. Both
observations recur with cc-pVDZ. For 6-31G, requesting either a relaxed
density or a gradient while keeping `Conv` recovers the direct increments.
An independent 1,656,369-determinant recurrence supports the direct
values. This isolates a conventional single-point path. Other uses
of conventional integrals need separate controls.

## Beta attachment in UHF EA-EOM-CCSD

The frozen-core [NH₂/cc-pVDZ test](M3_EOM_CHARGED_GRAD.md#nh₂-beta-attachment-discrepancy)
gives 0.050923252 Eh in ORCA MDCI and 0.050893903 Eh here. The
ground energies agree to 2e−9 Eh and both states have 94.01% singles.
Tightening root selection or releasing the core preserves the discrepancy.
Projecting the similarity-transformed Hamiltonian on 2,110 EA rows
using 996,475 determinant coefficients gives a residual of 2.99e−11 Eh
for the Electrolites state. The nitrogen z derivative from the same
projection at four displaced geometries agrees with the analytic gradient
within 4.81e−10 Eh/bohr. The derivative of the ORCA energies differs
by 1.84e−5 Eh/bohr. The checks support the projected solution for this
state and leave the source of the difference open.

## SGS-DFT velocity strengths and RIXS photon factors

For the 1,500 spin–orbit lines with multipole decompositions in
[the X-ray benchmark](M3_SGSDFT.md#phase-and-rotation-controls), subtract
the magnetic dipole and quadrupole contributions from the combined
velocity-gauge total. The remainder should equal the electric dipole
strength in the separate velocity table of the **same** calculation.
ORCA 7.0.0 gives a deficit greater than 1e−6 for 641 lines. No line
has a positive discrepancy that large. All 581 spin-free lines and
the SOC length control agree to 5.1e−10.

After a cyclic rotation of SH, the `2-a -> 0-a` velocity strength stays
4.435e−6, while the ratio recovered from the combined table changes
from 0.05461 to 1.00001. Squaring only the real part of the leading
spinor product predicts these ratios within 0.0003 for all six frames.
This is one possible explanation. The table identity itself does not
depend on the phases, the interpretation of the printed vectors or an
independent choice of orbitals. No phase-dependent correction is used.

The [map comparison](M3_SGSDFT.md#gaussian-map-controls) uses the
unmodified H₂S⁺ `.rixs` and `.rixssoc` lists. On the two loss and two
emission grids, the maximum normalized errors against `orca_mapspc` are
below 2.5e−8 with an incident times cubed scattered photon factor. Reversing
the powers as printed in the [SGS-DFT manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/xes.html)
gives errors of 0.0041 to 0.0080. These checks determine the shape of
the direct Gaussian plots, leaving the absolute intensity scale open.

## HOBr TDHF root selection before spin–orbit coupling

**Reproduced in ORCA 7.0.0.** Use the `hobr-hf-rpa-exact` input in
[the projected SOC controls](../benchmarks/data/soc_response_orca7.json)
with `NRoots` set to 3, 4, 5, 6, 8 or 12 in separate clean directories.
RHF/def2-SVP, no RI, no frozen orbitals, `MaxDim 25`, `RTol 1.e-9` and
the molecular coordinates are identical. Every run terminates normally
at the same RHF energy (−2647.4151585301606 Eh). The table concerns
spin-free **singlets** before the SOC matrix is built.

| Requested | ORCA fourth root, Eh | ORCA fifth root, Eh | Largest singlet residual |
|---:|---:|---:|---:|
| 3 | — | — | 3.16e−10 |
| 4 | 0.3606054982 | — | 1.24e−10 |
| 5 | 0.3539638777 | 0.3606054982 | 3.92e−10 |
| 6 | 0.3539638777 | 0.3606054982 | 5.62e−10 |
| 8 | 0.3539638776 | 0.3606054982 | 1.02e−10 |
| 12 | 0.3539638776 | 0.3606054982 | 9.65e−10 |

`python -m benchmarks.soc_hobr_roots` compares the [recorded values](../benchmarks/data/soc_hobr_roots.json)
against a full TDHF solve from MO integrals and applies the independent
direct AO response to the resulting X and Y vectors. The maximum AO
residual is 1.45e−11. Every reported energy has a distinct dense match
within 5.2e−9 Eh. The four-root run returns dense states 1, 2, 3 and 5.
A small residual checks the states found but cannot establish that all
lower roots were found. The internal cause is unknown.

For the four-root SOC matrix comparison only, the benchmark projects
onto these same four singlets. The production dense solver retains the
lower fourth root. Re-extract from `root3/calc.out` through `root12/calc.out`
for the six counts above using `--extract DIRECTORY`.

## Quadrupole strengths and coherent scattering with SOC

* Rebuilding [76 Ti⁴⁺ and Cu²⁺ velocity strengths](M4_CAS_XRAY_E2.md#soc-velocity-quadrupole-discrepancy)
  with the real parts alone reproduces the ORCA column within 5.98e−12.
  Keeping the imaginary parts changes some entries by up to 2.86e−6.
  The full complex norm is invariant to state phases and its sums
  survive rotations within the active space. The length column agrees
  with that norm to 5.11e−12. Electrolites uses the full norm in both
  forms.
* On two [MnO₄⁻ electric dipole RIXS grids](M4_CAS_XRAY_E2.md#two-photon-legs)
  the SOC file repeats the real xx component in the imaginary slot.
  Restoring xx from the rank-one condition gives individual pathway
  strengths within 1.92e−8 of peak. The L-edge map then agrees to
  2.17e−7 of peak. For the Kα map the remaining difference is 3.27%.
* A [separate check of the two dipole factors](M4_CAS_XRAY_RIXS.md)
  uses the SOC absorption vector in the property file of the same
  ORCA run. Conjugating this factor after recovering xx reduces the
  Mn Kα error below 6.2e−8 across five active-orbital rotations
  including the identity. The printed singlet coefficients provide
  an independent check. In Ti L-edge and NH₂ K-edge spectra the
  relative imaginary parts of the time-reversal Gram matrices
  fall from 0.32 and 0.048 to below 5.1e−11. The eight-energy
  level comparisons improve from 15.30% and 0.580% to below 3.7e−8
  and 2.1e−10 of peak. This supports a missing conjugation in the
  exported products. The check covers E1 scattering only.
* The [`orca_mapspc` tests](M4_CAS_XRAY_MAPSPC.md) use the same
  ten original files, ten copies and ten synthetic controls. The
  last field of each product agrees with $\mathrm{Re}\sum_{ab} A_{ab}^2$
  after recovering xx. Of 204,480 fields, 94,388 are negative.
  Replacing only this scalar by $\sum_{ab}|A_{ab}|^2$ removes all
  3,261 negative direct grid values with no change in the totals.
  On both Lorentzian axes the output can be reproduced within 1e−10
  of peak using the modulus of each resonant denominator and an
  extra Gaussian factor on the loss axis. Two real equal-amplitude
  paths discriminate this rule from the complex denominator even
  when xx vanishes. Electrolites retains complex denominators.

## Single-ion magnetic relaxation

The [archived driver controls](M3_MAGRELAX.md#orca-700-evidence) separate
three issues in `orca_magrelax`.

* For a spin doublet with zero orbital moment at 1 T, the separation
  is 0.467406 cm⁻¹. The spin matrices have eigenvalues ±½ and
  the free-electron Zeeman term predicts 0.934812 cm⁻¹. Orbital-only,
  reversed-field and axis controls localize the factor of two to the
  tested spin contribution.
* Three native inputs fail a Hermiticity check on `Lx`. Averaging the
  angular momentum arrays with their adjoints changes elements by less
  than 7e−17 and lets the driver finish. The CH₂ triplet has a separate
  spin algebra inconsistency detailed in the [matrix checks](M3_MAGRELAX.md#native-matrix-consistency).
* Swapping two modes together with their couplings changes a two-phonon
  gap rate at 61 K from 71,275 to 64,150 s⁻¹ on a 400-interval grid.
  At 100,000 intervals the results differ by 1.29 s⁻¹. The
  [signed midpoint control](M3_MAGRELAX.md#mode-order-and-the-infrared-cutoff)
  reproduces the ordering dependence. The default symmetric quadrature
  gives about 72,600 s⁻¹ in both orders at 400 panels.

## Heavy-atom Hirshfeld populations

* **PbO⁺.** Activating `Stab` changes the ORCA UHF energy from
  −266.3038220472 to −266.3241332223 Eh after finding a stability eigenvalue
  of −0.019915. PySCF independently follows a negative mode to the same
  lower state. The 0.06255 e Pb charge difference between initial
  calculations is explained by [different stationary points](M3_HIRSHFELD_HEAVY.md#scf-stability-of-pbo).
* **BaF, SrF and LaO.** Increasing `IntAcc` reduces the
  [molecular electron deficit](M3_HIRSHFELD_HEAVY.md#diffuse-spin-and-missing-density).
  In BaF at 7.5 the 0.002533 e deficit accounts for almost the entire Ba
  charge difference at common orbitals.
* **HgCl₂.** At four grid settings the total charge is correct to
  1e−6 e but the Hg charge spans 0.00333 e. Integrating all four densities
  on one grid changes that charge by less than 4e−11 e.
  [Independent one-electron probes](M3_HIRSHFELD_HEAVY.md#outer-tail-sensitivity)
  find negative radial ratios in some tails. They provide a possible
  mechanism for grid sensitivity. The treatment of near cancellation
  inside the executable is unknown.

## Atomic electric response with effective cores

The [ORCA 7.0.0 grid checks](M3_ATOMIC_RESPONSE_ECP.md#native-grid-controls)
separate two effects. On RbH the largest discrepancy between the
`PolarAtom` sum and the molecular tensor falls from 0.00652 to 3.91×10⁻⁷ a.u.
as `IntAcc` rises from 6.5 to 64 without pruning. On HI and TeH₂⁺
two grids agree on the molecular response to 1.61×10⁻⁹ a.u. while single
atomic entries change by over 0.0015 a.u.

[Localized two-electron probes](M3_ATOMIC_RESPONSE_ECP.md#sign-of-the-tail)
have a nonnegative local isotropic response. Several distant I and Te
entries are negative. Their ratios to H reproduce independent single-electron
Hirshfeld measurements to 2.40×10⁻⁹ for the three negative entries.
This supports signed outer tails as one source of sensitivity. It does
not uniquely attribute the molecular partition differences. Electrolites
uses nonnegative fractions and reports the sensitivity separately.

## Double-hybrid EDA-NOCV

[Matched RI calculations](M3_EDA_DH.md#orca-method-and-grid-controls)
on two H₂ fragments give an MP2 interaction of −0.0005407548 Eh with
either spelling of the ωB2GP-PLYP keyword. The printed factor is 1.
Explicit `ScalMP2C 0.36` gives −0.0001946717 Eh, with unchanged KS terms
and a matching 0.36 ratio in the MP2 deformation density. The documented
coefficient 0.36 is used here. The same controls isolate a separate B95
response failure and show how grid refinement changes the interaction.

[Open-shell controls](M3_EDA_DH.md#two-orca-issues-with-unrestricted-references)
expose two other issues. Four `BSSE False` calculations exit with status
zero after a BLAS error and have no normal termination marker. On
NH₂···H₂ with counterpoise, the UHF Fock trace is linear along a
straight density path. Its midpoint matches ORCA. The printed Simpson
and Boole orbital terms differ from the direct integrals by 20.2891 and
9.4683 µEh, proportional to the endpoint weights. The effect persists
without any MP2 correction.

## Hyperfine nuclear derivatives in NH₂

The [18 ORCA property calculations](M3_EFG_HFC_GRAD.md#orca-700)
compare derivatives of the static hyperfine and electric field gradient
tensors to direct analytic response. The ¹⁴N and ¹H hyperfine prefactors
differ by 2.085 and 2.708 ppm between the two programs. After matching
prefactors at the two smaller UHF displacement steps the largest FC
and SD discrepancies are 3.94e−6 and 4.66e−7 MHz/bohr. For PBE0,
increasing just ORCA's quadrature reduces the largest SD discrepancy
from 4.06e−4 to 2.05e−4 MHz/bohr and the EFG discrepancy from 5.22e−6 to
2.69e−6 a.u./bohr. The [raw data](../benchmarks/data/efg_hfc_grad_orca7.json)
keep both prefactors. These tests show sensitivity to integration and
units. They do not identify an ORCA defect.

## Signs of ⁵⁷Fe splittings and sensitivity to the Coulomb fit

For high-spin [FeCl₄]²⁻ the [rotation and stability controls](M3_MOSSBAUER.md#high-spin-feii-and-the-sign-of-the-splitting)
give −3.567161 and +3.616647 mm/s for two orientations in ORCA.
The first wavefunction has a stability eigenvalue of −0.001761. After
restart the eigenvalue is +0.002582 and the splitting +3.616427 mm/s.
A separate electronic Hessian test and five-step trust-region solution
confirm the change of SCF state. Two stable solutions have close powder
splittings but different angular intensities. Rotation alone does not
test the EFG operator unless the state is held fixed.

For ferrate, [changing the auxiliary basis](M3_MOSSBAUER.md#auxiliary-basis-and-unit-conventions)
also changes the contact density. Applying the same slope would move
the isomer shift by 0.17554 mm/s. Check the fit and grid against those
used for the calibration before comparing predictions.

In a [128-job decomposition of the RI-J error](M3_MOSSBAUER_TRANSFER.md#which-part-of-the-coulomb-fit-affects-the-fe-nucleus)
for eight aqueous compounds at BP86 and TPSS with CP(PPP) on iron,
releasing just the Fe s contraction in def2/J reduces the maximum contact
error from 0.48319 to 0.00211 bohr⁻³. The original primary basis is
unchanged. Evaluating the operator independently on all exported
orbitals reproduces the ORCA densities within 4.90e−10 bohr⁻³. This
identifies an auxiliary basis limitation in this setting. The published
calibration's detailed numerical settings remain unknown.

For the [eight solvated chloride controls](M3_MOSSBAUER_WATER.md#four-functionals-and-two-fe-bases),
seven ORCA jobs found and left a saddle. The remaining BP86/TZVP
job reached positive curvature directly. In that job the apparent
sign discrepancy arises on the Electrolites side. The independent
initial solutions give −2.78594 mm/s. Minimizing with the internal
stability check lowers the energy by 176.303 μEh and yields +2.84165
mm/s, close to ORCA's +2.84852 mm/s. On all eight pairs the final
contact differences are below 0.00025 bohr⁻³.

The [mirror test](M3_MOSSBAUER_WATER.md#two-nearby-orbital-solutions)
also finds two lower solutions separated by 1.01–1.47 μEh. Enforcing
exact reflection symmetry on the geometry reduces all eight CPU energy
differences below 1.2e−11 Eh. A tilted beam still distinguishes the
two EFG orientations. These cases give evidence for different orbital
states. They provide no evidence of an ORCA EFG defect.

Repeating both B3LYP5 branches with matched seeds on the A100 gives a
maximum CPU–GPU splitting difference of 2.06e−6 mm/s. In a [displacement
test](M3_MOSSBAUER_WATER.md#derivatives-at-a-mirror-crossing), choosing
the lower of the two branches independently at either end produces
an apparent derivative of the oriented spectrum that doubles with
each step halving. A within-branch derivative remains finite on both
sides. Use a consistent state when testing analytic response.

## AUTOCI convergence for NH₂ and water at CCSDTQ

The [iteration and residual audit](M5_CCSDTQ.md#an-orca-700-convergence-diagnostic)
covers UHF/6-31G with ORCA 7.0.0. In ten saved DIIS records, the
reported maximum residual matches a quadruple with a repeated same-spin
virtual index. Such an excitation vanishes by antisymmetry. In NH₂ at
iteration 68 the maximum falls from 8.739e−6 to 1.924e−9 after projecting
the inspected triples and quadruples. This projection cannot certify all
the equations or locate the origin of the drift.

For NH₂ with `STol 1e-8` the first 32 iterations match the stricter
`1e-10` run at printed precision. The former terminates normally there,
within 1.2e−10 Eh of the independent packed-amplitude energy. The strict
run was interrupted and excluded. Water reaches the stricter threshold
in 43 iterations. The diagnostic concerns the stopping criterion, with
no evidence here of an error in the converged energy.

## MBIS stopping criteria, local solutions and electronic states

[Zero-field tests](M3_MBIS_ECP.md#symmetry-and-premature-termination-in-orca-700)
on N₂, Cl₂ and I₂⁻ show that atomic charges can converge before widths,
populations and moments. At the 1e−8 charge threshold, ORCA 7.0.0
reports 11.994712 electrons in the outer iodine shell after three
iterations. Averaging opposite fields of 1e−4 with the 1e−12 charge
threshold gives 6.701844. Independent zero-field minimization gives
6.701842. At fixed grid, changing only the [charge threshold](M3_MBIS_ECP.md#same-grid-threshold-tests)
moves Ba and La charges by up to 0.048 e in selected HF controls.

[Different minima](M3_MBIS_ECP.md#distinct-local-minima) can also give
different charges with converged iterations. In all-electron AuH the
neutral-start charge is 1.131208 e, near ORCA's 1.131388 e. A finite
split lowers the objective by 0.039234 and gives 1.032463 e, confirmed
by a separate BFGS fit. This choice is exposed as `mbis_restart`.

Check the molecular state first. In [PBE0 LaO](M3_MBIS_ECP.md#electronic-state-in-pbe0-lao)
the default PySCF guess gives an unstable solution. Restarting it
changes the MBIS charge by 0.07656 e. The stable solution agrees within
4e−6 e with the same partition of ORCA's orbitals.
The [HgCl₂ grid scan](M3_MBIS_ECP.md#dft-grid-effect-in-hgcl₂) shows
a different effect. PBE and PBE0 reproduce the Hirshfeld shift seen
for HF, while the MBIS charges stay within 4e−7 e over the same grids.

## RHF CVS-IP and the order of the occupied orbitals

The [independent projection study](M3_CVS_IP_PROJECTION.md) tests
the 3.622e−5 Eh discrepancy for H₂O/cc-pVDZ. An extra coupling from
retained two-hole/one-particle columns $(j,k,a)$ to valence single-hole
rows $i$ when $\max(j,k)>i$ reproduces the observed changes. The
[30 solver histories](../benchmarks/data/cvs_ip_projection_orca7.json)
include 18 CVS and 12 unprojected calculations. Over their 332 iterations
the largest difference in Ritz energies is 7.56e−9 Eh. Six held-out core
edges on CO, H₂CO and CH₃F account for 98 of those steps.

Swapping two occupied labels on the same water Jacobian changes
the strict CVS energy by less than 1e−12 Eh. The model with the extra
block changes by −3.545e−5 Eh. A separate water bend exchanges two
valence orbitals. The change in ORCA's difference from strict CVS is
−2.376374e−7 Eh, compared with −2.376376e−7 for the model using the
printed stopping criterion. Two further systems, NH₃ and CH₄, have
degenerate occupied orbitals. Their intermediate trajectories depend
on the chosen axes. The diagnostics support an order-sensitive
contribution in the tested outputs. They cannot establish the internal
implementation. Electrolites retains the invariant two-sided projection
for both energies and derivatives.

## AUTOCI EOM-EE energy and gradient can refer to different roots

In the [NH₃ displacement experiment](M3_EOM_DEGENERATE.md#orca-7-comparison-and-output-caveat),
all eight ORCA 7.0.0 RHF/STO-3G AUTOCI EOM-CCSD `EnGrad` calculations for
`IRoot` 2 or 3 returned state 1 energy in three places, the `.engrad` energy,
the output footer and `FinalEnergy` in `.property.txt`. They agree with the
state 1 total to within 5e−10 Eh. The selected state differs by
0.0542–0.0552 Eh. Differentiating these energies on either branch yields
+0.0581956267 Eh/bohr. An independent state 1 calculation gives
+0.0581956264. The gradients extrapolate to distinct slopes of −0.05295827
and +0.15548177 Eh/bohr. The full limiting gradients agree with the
corresponding subspace derivatives within 9.38e−9 Eh/bohr.

For these jobs an optimizer reading both fields of `.engrad` would mix
electronic states. The [replay](../benchmarks/eom_degenerate_orca.py)
checks `Current IROOT`, left and right energies and the selected gradient.
It reads the total energy from the requested right-hand root in the EE
table. The [archive](../benchmarks/data/eom_degenerate_orca7.json)
also contains the IP and EA controls.

## LR-C-PCM gradients and populations depend on the solute potential

For optical CH₂ PBE0 TDA/def2-SVP in water, ORCA 7.0.0 roots 2 and
3 lie 0.002183 Eh apart. The leading weight for root 2 is 0.643166,
versus 0.620737 with native PySCF surface integrals. The largest
relaxed Mulliken difference is 0.034 e. Before orbital relaxation
the difference is already 0.0382 e.

[Matched-surface controls](M3_UTD_CPCM.md#isolating-the-solute-potential)
change only the solute–surface potential. The surface charge interaction,
switching factors and sphere radii stay fixed. For CH₂ optical UHF full
response at 220 matched points, the point limit reduces the surface
potential discrepancy from 1.13e−3 to 2.23e−9 a.u. and the gradient
difference from 3.65e−4 to 2.99e−8 Eh/bohr. On the independent water
TDHF S₁ archive the gradient difference falls from 3.15e−5 to 6.15e−9
Eh/bohr. PBE0 retains sensitivity to the XC quadrature. For the
sensitive CH₂ state, the level-5 Mulliken difference drops from
0.0314 to 8.25e−5 e at 110 angular points.

[Separate energy differences](M3_UTD_CPCM.md#checking-each-energy-independently)
confirm the ORCA gradient components to 3.46e−6 Eh/bohr in four controls,
and the two Electrolites potential conventions to 1.43e−9. These results
support a model and grid effect. They give no reason to replace the
default Gaussian potential or to classify the difference as an ORCA
gradient error.

The [point solute potential](M3_TD_POINT_POTENTIAL.md) is now an
explicit choice before SCF. It does not improve every observable.
For the same CH₂ PBE0 TDA root at level 3, the total excited-state energy
discrepancy increases from 1.80e−6 to 5.38e−6 Eh while the gradient
discrepancy decreases from 1.82e−3 to 1.30e−4 Eh/bohr.

## DMSO refractive index in SMD

ORCA 7.0.0 reports `Soln=1.4170` and `Soln25=1.4773` for DMSO.
The [Minnesota table, p. 4](https://comp.chem.umn.edu/solvation/mnsddb.pdf#page=4)
lists 1.4783 for both. With only `%cpcm soln 1.4783 end` added to
otherwise identical ORCA inputs, the total energy changes by
−84.79562 µEh for water, −76.23868 µEh for formate and −28.13270 µEh
for methyl iodide. Each shift follows the CDS energy within 2e−12 Eh.
Radii, point counts and the dielectric contribution remain the same.
Both EEQ and CEH give the same shifts for water and formate.

The [inputs, controls and replay](M6_DRACO.md#dmso-descriptor) indicate
a likely solvent descriptor discrepancy. They do not identify the
origin of the data. A separate CH₃I error in our initial interface
was caused by passing the ECP charge 25 to an element-indexed CDS
routine. Restoring iodine's atomic number 53 in that call resolved
the residual in four solvents. The model's electronic Hamiltonian
retains the ECP and the independent descriptor table is unchanged.

## C-PCM single-ion Born energy and the two Gregersen–York tables

**Assessment.** ORCA 7.0.0 has a measurable finite-grid bias in a
single-center dielectric energy. The coefficients printed in
[Gregersen and York, JPCB 109, 536 (2005), Table 1](https://doi.org/10.1021/jp0469968)
predict the sign and size at all eleven tested grids. The later
[JCP 122, 194110 (2005), Table II](https://doi.org/10.1063/1.1899146)
gives different coefficients even after rounding at 590 and 770.
The data establish the numerical effect. They do not establish a
coding error or the provenance of the external implementation.

**Evidence.** [Twelve RHF Li⁺ calculations](../benchmarks/data/cpcm_born_orca7.json)
use two compact `s` functions and a single sphere. The printed potential
agrees with $1/R$ to $4.2\,10^{-10}$ a.u. and the vacuum energy
recovered after subtracting the reaction energy is stable to
$9\,10^{-13}$ Eh. With $f=1-1/80.151$ and the printed radius
$R=4.127161876$ bohr, the Born energy is $-f/(2R)$. At 770 points
ORCA reports −0.11964453155410 Eh, more negative than the analytic
result by $7.41\,10^{-6}$ Eh. An independent Gaussian surface solve
predicts the relative deviations over all grids within $1.18\,10^{-10}$
using the earlier constants. With the later constants the unit-sphere
relative errors stay below $4.10\,10^{-13}$. The surface files of
a different system, [aqueous FeF₃](../benchmarks/data/cpcm_widths_orca7.json),
independently recover the earlier table from printed radii, weights
and widths.

**Scope.** The later coefficients remain the default. The two
[point-solute drivers](M3_CPCM_WIDTHS.md) allow independent choices
of widths and surface screening. On optical full TDHF for CH₂ with
590 directions the concurrent change reduces the gradient difference
from $2.37\,10^{-6}$ to $1.92\,10^{-8}$ Eh/bohr. Changing only the
threshold matches the point count but leaves the first error at
the displayed precision. The improvement is not universal. For the
PBE0 TDA second root at 302 directions and KS level 5, the Mulliken
error increases from $7.16\,10^{-5}$ to $7.57\,10^{-5}$ e. See the
[reproduction commands](M3_CPCM_WIDTHS.md#reproduction).

## C-PCM versus magnetic components in aqueous FeF₃

[Twenty-four water displacements](M6_SCALAR_POINT_POTENTIAL.md#fef₃-in-water-against-orca-700)
allow the two effects to be tested separately. At 110 angular points per
sphere a point solute potential with the same Gaussian surface interaction
reduces the largest energy difference across NR, DKH2 with point or
finite nuclei, and X2C from 5.76e−5 to 1.24e−8 Eh. The static Fe EFG
difference drops from 5.33e−5 to 1.16e−8 a.u.

The DKH2 symmetric spin-dipole slope still differs by 8.48e−5 bohr⁻⁴.
Applying the [printed-component diagnostic](M6_MAGNETIC_PC_SANDHOEFER.md)
from vacuum to both sets of solvated DKH2 densities reduces the largest
difference in all six symmetric entries to 1.09e−7 bohr⁻⁴. NR and X2C
direct spin-dipole differences on this system are below 1.21e−8 bohr⁻⁴.
This transfers a previous diagnostic to another system and environment.
The rotation test in vacuum is the stronger evidence of a problem with
the printed magnetic components. The production tensor stays unchanged.

## Unrestricted RPA vectors in orca_2json

In the [36 export trials](M3_VELOCITY_RESPONSE.md#orca-700-unrestricted-rpa-export),
the default `orca_2json s.gbw` in ORCA 7.0.0 failed with exit status 92
for six of six converged NH₂ RPA runs when `s.cis` was present. The
converter reported 22 elements for a 5 × 2 target or 175 elements for
a 5 × 19 target. In both cases the count matches both spin sectors
combined and the target fits only the alpha sector. Six closed-shell
controls succeeded. All twelve exports succeeded when copying only
`s.gbw` to a fresh directory or requesting only MO coefficients and
overlap. These alternatives recover the orbitals. For oscillator strengths
the benchmark reads the two absorption tables directly from `s.property.txt`.

A [second series](M3_UTD_HESSIAN.md#orca-700-checks) also finds
the problem in unrestricted TDA. Of 112 default converter runs,
both ground states succeeded and 110 excited-state cases produced
the corresponding shape error. CH₂ has 95 alpha and 63 beta
amplitudes per block. The reported mismatch is 158 against 95.
The restricted export configuration and separate reading of the
two spin blocks allow the state identity to be checked independently.

## Frequency-dependent electric response and quadrature

Two numerical differences could be separated from the exporter failure.

* [NH₂/PBE](M3_VELOCITY_RESPONSE.md#separating-pbe-parameters-from-quadrature).
  At ω = 0.04 the modified-velocity xx response reconstructed from all
  RPA transitions differs by −0.00083899 a.u. at fixed dense grids.
  Matching `XMuePBE` and `CBetaPBE` reduces the difference to +0.00004557.
  Those settings reproduce ORCA's own Libxc calculation within 1e−9.
  Varying just the exchange parameter μ explains most of the change.
* [LiF atomic response](M3_ATOMIC_RESPONSE.md#dynamic-response-and-the-lif-integration-grid).
  In ORCA the two atomic zz terms exceed the molecular result by 0.006992
  and 0.007541 a.u. at 0.08 and 0.08i. Increasing `IntAcc` from 6.5 to
  64 reduces these differences to 0.000214 and 0.000225. The molecular
  values vary by less than 2e−8 a.u. The integrated electron count
  improves throughout. This supports a quadrature explanation and
  provides no reason to rescale the atomic contributions.

## DRACO numerical Hessian and translational reconstruction

For H₂O, HF/def2-SVP with DRACO C-PCM, ORCA 7.0.0 rejected analytic
`Freq`. The numerical Hessian provides an independent comparison.
The step size and the reconstruction of the last center both affect
this check. At 0.005 bohr, `NumFreq` reported 12 displacements.
A central stencil using 18 separately generated `EnGrad` points gave
a maximum difference of $4.25\times10^{-5}$ Eh/bohr² from the saved
ORCA matrix. Replacing the last atom's derivatives by translational
balance **before** symmetrizing brought that down to $1.50\times10^{-7}$.
With `TransInvar false` we still observed 12 displacements at 0.005
and 0.00125 bohr, and a change below $3.1\times10^{-11}$ Eh/bohr².

The evidence supports this reconstruction for these inputs. It leaves
open how the program implements the option in other drivers. The
[seven numerical jobs, 54 independent gradients and step study](M6_DRACO_HESSIAN.md#orca-700-controls)
give a way to separate the displacement convention from an error in
the analytic second derivatives.

## Open-shell TDA residuals and CIS export in ORCA 7.0.0

The [methylene controls](M3_SOC_MULTIPLETS.md#native-orca-700-controls)
include 17 input decks, a compact archive and a four-index reconstruction
of the response matrix using the orbitals and signed vectors from each
run. All measurements here use the six-root jobs detailed there.

* For triplet-reference SF-CIS, SF-PBE0/TDA and UHF-CIS, the default and
  tightened FN-2001 runs print a maximum residual matching the largest
  **squared** Euclidean residual to 4.97e−13. For example, the default
  SF-CIS value is 4.2257e−8, while the largest Euclidean norm is
  2.05564e−4 Eh and the largest absolute component is 1.26204e−4 Eh.
  Compare like units when setting convergence thresholds. The display
  alone cannot establish the internal stopping test.
* [Table 5.11 in the ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
  lists `NormType`. This SF-CIS input accepts none of the three listed
  choices in `%tddft`. The parser stops at `NORMTYPE` in each case,
  and also for `Maximum` in `%cis`. Removing the line restores the run.
* After each unrestricted job converges, `orca_2json calc.gbw` exits
  with status 92 at `qcmat1.cpp` line 1139. A clean directory containing
  the identical GBW alone succeeds. Restoring just `calc.cis` reproduces
  the failure. The first CI vector has 105 spin-flip entries or 158
  spin-conserving entries. Both are incompatible with the attempted
  5 × 19 alpha block. The singlet RHF-CIS control succeeds in all three
  directories. The [archive and hashes](M3_SOC_MULTIPLETS.md#export-with-and-without-the-cis-file)
  isolate the CI-vector reader. The isolated GBW supplies orbitals only.

The native `DoSOC` input checks on a triplet reference are a separate
limitation. No ORCA spin-mixed spectrum was inferred from a rejected
input. The SOC and dipole controls use explicit determinants.

## SINGLE_ANISO crystal axes and finite-field susceptibility

In [two ABCC pairs](M3_ANISO_ABCC_ORCA.md), H₂O⁺ and an isolated CoCl₄²⁻
ion at its experimental triclinic geometry, ORCA 7.0.0 exited 0 with the
normal termination banner on both sides. The utility completed only
without ABCC. With ABCC the Linux AVX2 build raised SIGSEGV after the
Cartesian magnetic axes and a standalone replay returned 139.
The electronic data were byte-identical within each pair. The
[crystal-axis checks](M3_ANISO_CRYSTAL_AXES.md) compare the available
Cartesian g and D tables and independently verify the cell conversion.
No native comparison of the fractional sites was possible.

[XFIE controls](M3_ANISO_XFIE.md#what-orca-700-prints) identify the
reported diagonal entries as longitudinal measurements along three
separate Cartesian bias directions. For CoH₂ at 5 K and 3 T, rotating
the geometry by 45° changes the native differential χT from 0.395021
to 0.730199 cm³ K/mol. Independent powder integration gives 0.713859
for both to six decimals. The manual specifies the differential and
ratio observables and leaves the orientation rule open. With zJ = 0,
three-axis averages reproduce both columns within 2e−7 relative across
21 rows. The [finite zJ diagnostic](M3_ANISO_XFIE.md#intermolecular-feedback-diagnostic)
finds different spin-feedback behavior in the zero- and finite-field
columns. For TINT requests of 3, 5 and 7 temperatures, headings say
4, 6 and 8 respectively and the tables have the requested row counts.

## SINGLE_ANISO experimental temperatures and fields

[Six CoH₂ inputs](M3_ANISO_DATA.md#input-and-output-diagnostics) with
NCUT 40 were run through both ORCA 7.0.0 and its standalone
`otool_single_aniso`. Both routes gave the same response and deviation
tables. TEXP and HEXP override TINT and HINT as documented. The actual
nonuniform grids are used despite the equal-spacing description.
The printed deviations match the root mean square errors, computed
separately for χT, χ and each magnetization isotherm.

- The [manual's TEXP example](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/single_aniso.html)
  includes 0 K. With nonzero observed χT there, the calculated row
  uses 0.000100 K and both the experimental χ and `ST.DEV.CHI` read
  `Infinity`. Both executions exit 0 and print completion markers.
- HEXP maps 0 T to 0.000100 T in the moment and deviation calculation,
  but preserves 0.00001 T. A requested −0.35 T is present in the generated
  input and evaluated at +0.35 T. The [data API](M3_ANISO_DATA.md)
  uses positive temperatures and signed fields, including exact zero.
  Its weighted joint fit is a separate method.

## SINGLE_ANISO Zeeman cutoffs and XFIE

The [cutoff controls](M3_ANISO_ZEEMAN.md#state-counts-and-priority) pair
12 complete ORCA 7.0.0 runs with the standalone utility. Magnetization
tables and initial and final state counts match between the two routes.
The CoH₂ electronic data are identical across these inputs.

- The manual's ERAT 0.5 example describes half the states. CoH₂ and
  CoCl₄²⁻ retain 28 of 40. The observed cutoff follows a fraction of
  the energy span. Unspecified ENCU for CoH₂ at up to 11.7 K and 5.6 T
  matches explicit 15,25 (two states). The documented 100,100 selects
  ten. The NCUT > ENCU > ERAT priority is confirmed.
- NCUT 1 can split a Kramers pair and yield a negative powder moment at
  positive field. At +0.125 T and 4.5 K, CoH₂ gives −1.31556 μB with
  one state and +0.19227 μB with both. Electrolites expands split pairs.
- [Adding XFIE 3 to NCUT 2](M3_ANISO_ZEEMAN.md#interaction-with-xfie)
  leaves the initial count at two but changes the magnetization count
  to 40. The table agrees with NCUT 40 while its label still describes
  an approximate correction. ERAT 0.5 and the unspecified cutoff show
  the same effect. Compare using the final count.

The [virtual-state diagnostic](M3_ANISO_ZEEMAN.md#virtual-state-diagnostic)
reproduces the separated-block controls within 9.02e−7 μB on matched
angular grids. The [thermal correction and full-space checks](M3_ANISO_ZEEMAN.md#physical-accuracy-and-numerical-agreement)
show that the virtual approximation can miss 0.0203 μB at 300 K with
two retained CoH₂ states. These tests use one ensemble with zJ = 0.

## SINGLE_ANISO ZEEM assignment syntax and first field

The [six original and corrected directions](M3_ANISO_ZEEM_SPECTRUM.md#orca-700-parser-control)
differ only in the equals signs. The manual syntax `ZEEM[0] 1.0, 0.0, 0.0`
stops with invalid assignment and exit 3. `ZEEM[0]= 1.0, 0.0, 0.0`
works for all six lines. On CoH₂ the requested initial field of zero
becomes 0.0001 T. All 17 successful driver tables match the standalone
tables byte for byte. The [two-system replay](M3_ANISO_ZEEM_SPECTRUM.md#native-tables-and-independent-checks)
checks 4,750 sorted levels within 4.48e−5 cm⁻¹ at the written fields.
Branch labels, slopes and dipole strengths have separate analytic tests.

## SINGLE_ANISO MVEC zero direction, projection columns and TORQ angles

The [manual MVEC example and one-number repair](M3_ANISO_TORQUE.md#orca-700-input-and-termination-control)
show a failure hidden by the driver's exit 0 and normal termination
banner. The first direction is zero. The standalone tool exits 128.
Replacing the first z projection by one or deleting the first column
restores the output. Check for the SINGLE_ANISO success marker and tables.

[All tested TORQ scans](M3_ANISO_TORQUE.md#orientation-and-projection-controls)
label the range 0–180° but print 0–360° inclusive. TORQ 13 and 55 give
14 and 56 rows. The YZ, XZ and XY directions start at angles 0°, 32.625°
and 25° respectively. MVEC components agree with the projection terms
$n_i M_i$ to 5.12×10⁻⁶ μB. Reading them as $M_i$ misses up to 3.8041 μB.
The [CoH₂ and CoCl₄²⁻ checks](M3_ANISO_TORQUE.md#replay-and-independent-checks)
cover 10,080 torque components at zJ = 0. The NCUT 2 comparison uses a
separate virtual-state correction. Equilibrium curvature is checked by
free-energy derivatives.

## POLY_ANISO local expectation values and input handling

For [CoH₂ paired with CoCl₄²⁻](M3_POLY_ANISO_LOCAL.md#native-expectation-values-and-a-finite-probe),
the zero-field eigenvectors reproduce the population table. They give
a first-state site 1 moment of +0.00000262 μB along z, whereas the
expectation table gives +4.41275 μB. A 0.01 T field along the lowest
pair's principal magnetic axis reproduces the latter. Across 16 controls
all magnetic components agree within 5.51×10⁻⁶ μB. Independent native
energy derivatives confirm the summed projections. The site label
uses $M=-L-2S$, while the printed columns agree with $-L-g_e S$.
These observations apply to the [tested pairs and probes](M3_POLY_ANISO_LOCAL.md#independent-native-perturbations).

The [mixed-site NNEQ and LIN9 inputs](M3_POLY_ANISO_LOCAL.md#input-controls-and-reproduction)
give independent parser controls. Appending zero D and E/D to the
three g values repairs the mixed-site input. Two LIN9 examples exit 2
with a Fortran format error. The corresponding diagonal LIN3 succeeds.

## POLY_ANISO basis of the first-order coupling table

The first-order table labels the spin components by the main magnetic
axes. [Changing one SOC state phase](M3_POLY_ANISO_EXCHANGE.md#orca-700-basis-controls)
leaves the two printed principal g frames and the zero-field energies
unchanged, but moves the printed isotropic term from 2.601440 to
2.926693 cm⁻¹. A rotation within the same degenerate doublet gives
−1.295121 cm⁻¹. The seven doublet comparisons follow the raw-basis
Pauli rotation within 6.29×10⁻¹² cm⁻¹, using the native tables alone.
All 18 controls terminated successfully. The spectra are invariant
under these basis changes to print precision. The issue concerns the
coordinate interpretation of the decomposition in these runs.

## ADC(2) Lanczos exit status with a small search space

In [15 RHF ADC(2) input controls](M3_ADC_LANCZOS.md), water and
formaldehyde with `DoLanczos true` and `NDav 3` both reached 150
iterations. The final residuals were 2.70815e−6 and 1.79157e−4, above
the printed 1e−8 limit. MDCI reported an error in both runs but the
driver returned status zero. The corresponding Davidson calculations
and both default-space Lanczos calculations converged. One converged
exactly at the iteration limit. Require the termination message and
residual check before using the spectrum. Neither exit code nor
iteration count alone is conclusive.

## POLY_ANISO equivalent sites and dipolar couplings

In [an analytic two-site control](M3_POLY_ANISO_SYMMETRY.md#inversion-and-the-field)
changing only the second `SYMM` matrix from identity to the manual's
inversion changes a singlet ground state into a triplet. Field spectra
also follow a reversal of one local moment. Analytic and CoH₂ pairs at
identical positions give opposite Lines and dipolar matrices when
inversion is replaced by explicit coordinates. This distinction affects
improper operations. The 30 proper or unsymmetrized controls agree
with ordinary axial moments and the observed row-vector convention.

[Coordinate and spectrum checks](M3_POLY_ANISO_SYMMETRY.md#which-dipoles-enter-the-spectrum)
show all-pair dipoles in 36 `COOR` runs including sparse `PAIR` and
`LIN3` lists. The [second manual example](M3_POLY_ANISO_SYMMETRY.md#inputs-and-reproduction)
gives a reflection for a stated half-turn. Its mixed-site input and a
separate reversed-pair control exit 0 with explicit stop diagnostics.

## SCF hyperfine isotope selection and site indicators

In the [single-atom isotope test](M3_ANISO_HYPERFINE_EPR.md#orca-700-isotope-controls),
`ist=2` sets the H mass number to two. Both the printed HFC header and
the property file retain spin ½, the proton prefactor and Aiso of
1201.2843 MHz. Explicit `III=1.0, PPP=81.9033932688` gives spin 1
and 184.4045 MHz in the same basis. The NH and NH₂ controls also
retain the ¹⁴N spin and quadrupole moment on changing the label to
¹⁵N. Check the spin, `PPP` and `QQQ` independently. Explicit mass,
spin and prefactor controls recover every A element by rescaling
within 4.27×10⁻¹⁴ MHz. Other isotope-dependent properties were not tested.

[Orbital-only controls](M3_ANISO_HYPERFINE_EPR.md#orbital-contribution-and-response-convergence)
give `orb=NO` in SOC0 and `orb=YES` in NucOrb, both with nonzero
contributions. Isolated tensors reproduce full minus switched-off
results within 9.61×10⁻¹⁵ MHz. Also, one rotated triplet NH response
reaches SOC iteration 127 without the CP-SCF convergence marker yet
produces property tables and reports normal termination.

## SINGLE_ANISO magnetic Stevens coefficients through rank eleven

[Ten CoH₂ and CoCl₄²⁻ multiplet calculations](M3_ANISO_GIANT_SPIN.md#native-single_aniso-controls)
extend the earlier rank-five and rank-seven checks. For rank eleven
at orders ±4, ±5 and ±6, ORCA 7.0.0 printed squared conversion factors
9009, 321.75 and 911.625. The primitive extended Stevens operators
require 18018, 160.875 and 1823.25. Correcting these three pairs and
the two lower-rank pairs recovers all magnetic matrices within
3×10⁻¹² μB. The zero-field conversions agree.

For CoH₂ with ten states the largest field energy error from using the
printed Stevens tables was 4.572 cm⁻¹. The ITO reconstruction agreed
within 5.06×10⁻⁶ cm⁻¹ and the native ZEEM energies within 3.10×10⁻⁵ cm⁻¹
of electronic diagonalization in the same ten states. Use the ITO table
or the original operators for spectra with high magnetic ranks.

## POLY_ANISO empirical rhombicity input

The [12-line test and 52 archived runs](M3_ANISO_TUNNELING.md#poly_aniso-empirical-center-control)
show that the B-site parameters printed as D and E/D are handled
inconsistently by ORCA 7.0.0. Write the fifth number as r. Energies
follow E = D r, including the sign resolved by separate x and y scans.
Acceptance in these tests instead follows the numerical comparison
|r/D| ≤ 1/3. For D = −0.2 cm⁻¹, r = 0.067 stops. For D = −2 cm⁻¹,
r = 0.4 passes. Both exit 0. Check the normal ending and the requested
spectrum. Substituting E for the fifth entry can change the model.
A separate test scaling D and field together at fixed r verifies
the quadratic Fe₈ spectrum at a scale accepted by the utility.

## SINGLE_ANISO and POLY_ANISO UBAR pair labels

[The spin-3/2 input and 18 native checks](M3_MAGRELAX_PATHWAYS.md#native-ubar-labels)
show that ORCA 7.0.0 numbers the Zeeman columns from the innermost pair
and the matrix elements from the outermost. For a 2p-state multiplet
map pair i to p + 1 − i. Doublets are unaffected. The opposite-moment
table prints X, Y, Y. Its third component agrees with the vanishing
longitudinal element. After mapping, all 240 triplets agree in magnitude
within 8×10⁻⁸ μB. The separate population reversal calculation extends
the qualitative UBAR model and requires rates from a specified bath.

## MAGRELAX two-phonon terminology

The [eight scaling controls](M3_MAGRELAX_QUADRATIC.md#native-magrelax-control)
show that the ORCA 7.0.0 column `Raman-I-only` uses two linear
interactions. Scaling the two necessary vertices by a and b changes
this rate by a²b². Section 5.31 calls that process Raman II and
states that it omits the quadratic interaction called Raman I there.
Electrolites identifies the terms by the vertices and supports their
coherent sum as a separate extension. The native inputs only validate
the two-linear-vertex contribution.

## SINGLE_ANISO and POLY_ANISO field reversal with ZJPR

[Two replays of three drivers and fourteen standalone cases](M3_ANISO_WEISS.md#native-field-reversal)
isolate a change of the longitudinal `MVEC` total on reversing the
applied direction. At 5 K and 0.1 T with `ZJPR` +0.14 cm⁻¹ the CoH₂
+z and −z totals are 0.4254506 and 0.3630436 μB. Changing the coupling
sign exchanges the values. At zero coupling both give 0.3917900 μB.
Even two isotropic doublets at 0.5 K and 0.05 T give 0.149064,
0.167734 and 0.144434 μB on three powder grids. A direction-weighted
feedback reproduces the converged data numerically. Electrolites keeps
the physical tensor fixed. [Two stronger couplings](M3_ANISO_WEISS.md#strong-coupling-and-convergence)
also exhibit iteration warnings with exit 0 and the success marker.

## MP2 numerical frequencies and the scope of AnFreq

For H₂O₂ with cc-pVDZ, the largest difference from the analytic MP2
frequency drops from 2.115 to 0.00393 cm⁻¹ on tightening the SCF and
relaxed-density convergence and decreasing the central step eightfold.
The [one-variable controls and convergence history](M3_MP2_VCD.md#orca-700-scope-and-sensitivity)
support numerical error. The MP2 AnFreq requests with and without VCD
both exit 25 in 7.0.0. The RHF VCD control succeeds. Only the nuclear
and electric parts were compared against conventional MP2 in ORCA.

## MP2 polarizability and the Raman keyword

In 7.0.0 three conventional frozen-core MP2 polarizability requests on
H₂O return status zero after an explicit error in MP2 response. One
also writes `calc.engrad`. All lack the normal termination marker and
relaxed polarizability. The frozen-core limitation is [documented](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/electric.html).
A process status or an existing gradient file alone cannot validate the job.

A separate all-electron test requests `NumFreq Raman` with explicit
`%elprop Polar true`. On water and peroxide, at each of two displacements,
ORCA first warns that it is disabling analytical frequencies. It then
rejects an analytical MP2 third derivative, recommends `NumFreq` and
exits 25. Reversing the two keywords on water also fails. An RHF control
succeeds. Removing just `Raman` from the four input files retains the
numerical Hessian, polarizability derivatives and full Raman spectrum.
The [reconstruction and step checks](M3_MP2_RAMAN.md#orca-700) support
the resulting spectra. The discrepancy concerns the selection of the
calculation and failure signaling for those inputs.

## FeCl₄⁻ UHF populations and two sources of a 2×10⁻⁶ e discrepancy

The [stationarity controls](M1_POPULATION_NTO_FOD.md#separating-a-convergence-effect-from-printed-precision)
repeat the old 6.1.1 HF comparison with 7.0.0. At the same VeryTightSCF
setting the printed Fe Mulliken charge of 1.108998 e rounds up from
1.108997839661 e. Comparing against an independently stationary charge of
1.108995945128 e, the 2×10⁻⁶ e test fails only on the six-decimal value.
ExtremeSCF reduces the native orbital gradient from 2.92×10⁻⁶ to
9.98×10⁻¹⁰ and gives 1.108995958000 e. CuCl₂ is a control for the same
protocol. This supports a combination of SCF stopping and output rounding.
The AO population formula remains unchanged.

## CHELPG exclusions and dipole constraints

The [population manual, section 5.1.8](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/population.html)
notes the limited BW radii. With a He spectator and a single-primitive
basis on each site, the 100 probes from K to Og all gave precisely the
same 58,492 grid indices as excluding He alone. A point 0.10731827 Å
from the second center was accepted in each case. This bounds any
effective second radius from above for this test. It cannot distinguish a
very small radius from no exclusion. [The probes](../benchmarks/chelpg_radii.py)
cover both options and all 118 elements. The default `COSMO` selection
agreed with the CPCM radius table, including sites at which the MOIST
COSMO radii differ.

A separate check uses only `calc.property.txt` from the [molecular
inputs](../benchmarks/chelpg_orca.py). With `Dipole true`, multiply the full
precision CHELPG charges by the printed Cartesian coordinates in bohr
and subtract the SCF total dipole. For neutral molecules the dipole is
origin independent up to the small charge-sum errors shown here.

| Input | Sum of native charges (e) | Largest native moment residual (au) |
|---|---:|---:|
| water-dip | −1.67e−16 | 1.75e−13 |
| oh-dip | 5.70e−10 | 1.15e−7 |
| hi-dip | −2.31e−8 | 5.21e−8 |
| nacl-dip | 1.54e−8 | 3.37e−8 |

For OH, 1.15e−7 divided by the 0.97 Å z separation in bohr corresponds
to about 6.3e−8 e. This accounts for the scale of the largest charge
difference with a nullspace fit at a matched electronic state.
The native linear molecule equations are redundant. These observations
do not identify a particular solver or internal tolerance. A different
effect on OH without dipole constraints is traced to degenerate π
occupations in the [state comparison](M3_CHELPG.md).

### LiF dipole constraints

In ORCA 7.0.0, an identical neutral LiF bond can either give charges
or terminate in LEANSCF with `Error in LINEQ_Gauss_Jordan` (exit 6).
One failing [RESP](M3_RESP.md) input is

```text
! RHF def2-SVP ExtremeSCF NoRI NoCOSX NoSym NoAutoStart RESP
%chelpg dipole True resppenalty quadratic end
*xyz 0 1
Li 0 0 0
F 0.1 0.17 1.543
*
```

[Generator and checker](../benchmarks/resp_linear.py) and
[extracted records](../benchmarks/data/resp_linear.json) cover four
orientations and translations of zero or (0.371, −0.52, 0.314) Å. Let
L be the norm of the vector in the input. The other three bond vectors
are L times (0,0,1), (3/5,0,4/5) and (1,−2,2)/3. Two independent runs
of the 48 inputs gave identical extracted records. Every SCF converged,
the energy span was 4.13 × 10⁻¹³ Eh or less and the potential files exist.

| Method | No dipole constraint | With dipole constraint | Failed orientations with constraint |
|---|---:|---:|---|
| CHELPG | 8/8 | 6/8 | Both oblique placements |
| Quadratic RESP | 8/8 | 5/8 | Both placements of the input vector and the unshifted oblique |
| Hyperbolic RESP | 8/8 | 5/8 | Both placements of the input vector and the unshifted oblique |

The charge and three moment rows have rank two for two distinct sites.
For `R = R_F − R_Li` in bohr, neutrality gives `μ = −q_Li R`. The
independent SCF moment yields `q_Li = −R·μ/(R·R) = 0.831253291079 e`.
There is no remaining fitting freedom. All 16 successful constrained jobs
agree within 1.53 × 10⁻⁸ e. A change in cubic grid sampling therefore
cannot explain the failed constrained solves. The pattern is consistent
with sensitivity to redundant equations. The exact internal pivot or
threshold is unknown. The nullspace solve checks consistency before
dropping dependent directions.

## Native GFN gradients in a uniform electric field

In ORCA 7.0.0, native GFN1 and GFN2 energies and dipoles respond to the
specified field. At a fixed field origin the printed `EnGrad` vectors do
not differentiate those energies. These tests use the native driver.
The external xTB interface rejects the field on the same water controls.

For each row below we displaced the first atom by ±0.0008 and ±0.0016 bohr
along $y$, held $F_y$ and the origin fixed and differentiated four native
free energies. All columns after the field are $y$ gradients in Eh/bohr.

| Molecule and calculation | $F_y$ (au) | Native energy differences | Native `EnGrad` | Library | Explicit field term omitted |
| --- | ---: | ---: | ---: | ---: | ---: |
| H₂O, GFN1 | .001 | −.0050044910 | −.0062604206 | −.0050044909 | −.0062604206 |
| H₂O, GFN2 | .001 | −.0046580444 | −.0058056350 | −.0046580444 | −.0058056349 |
| H₂O, GFN2/ALPB | .001 | −.0013250793 | −.0025985232 | −.0013251308 | −.0025985232 |
| HCOO⁻, GFN2/CPCM | .001 | −.0296046752 | −.0310997610 | −.0296046757 | −.0310997624 |

The [archived data](../benchmarks/data/gfn_electric_orca7.json) also
cover a second mixer, NH₄⁺/IEFPCM, OH/SLIC and hot spin-polarized FeCl₂.
Across eight independent scans the largest library error is 5.16×10⁻⁸.
The native gradient differs from the energy derivative by 0.000214 to
0.001496. The fixed-origin translation law supplies a second test. With
charge $Q$, translating the molecule by $a$ changes its energy by
$-Q F\cdot a$. All 52 charged controls give zero net native gradient to
1.1×10⁻¹². The library gives $-Q F$ within 8×10⁻¹⁶.

### Separating the explicit term

Keep the field-polarized density $D$ and energy-weighted density $W$,
including the Pulay contribution $-W:S'$. The explicit field contribution
to the gradient on atom $A$ is

$$
g_A^{\rm ext} =
  \sum_j F_j D : \partial_A\big[r_j+(c_j-o_j)S\big] - Z_A^{\rm val} F .
$$

Here $r$ uses the local AO integral origin $c$, $o$ is the requested
field origin and the derivative moves both AO centers at fixed $c$.
$Z_A^{\rm val}$ is the shell reference population summed over the atom.
The shift multiplying the overlap is essential even when the field is
constant. Re-evaluating the rest of the Lagrangian with the field
operator removed at the **same** $D,W$ agrees with direct subtraction
to 3.1×10⁻¹⁶.

[The diagnostic](../benchmarks/gfn_field_forces.py) uses 43 series,
three axes and four field steps, plus four origin repeats. For each of
the 520 calculations take the largest absolute Cartesian difference
from native `EnGrad`. These are the ranges in Eh/bohr.

| Comparison | Minimum | Maximum |
| --- | ---: | ---: |
| Full derivative | 4.42×10⁻⁵ | 3.65×10⁻³ |
| Self-consistent zero-field derivative | 7.06×10⁻⁶ | 6.65×10⁻³ |
| Remove just $-q_A F$ with the net atomic charges | 4.71×10⁻⁶ | 3.72×10⁻³ |
| Remove $g_A^{\rm ext}$ | 8.45×10⁻¹¹ | 3.77×10⁻⁸ |

This strongly supports omission of the explicit field derivative in
the tested output. We cannot identify the responsible code in ORCA.
The library retains the full derivative. Its subtraction is confined to
this experiment. For three negative-$z$ CuH⁺ fields the matched stationary
solutions have two negative curvature directions. These points test branch
agreement only. None of the eight displaced-energy tests uses CuH⁺.

Run `python -m benchmarks.gfn_field_forces --scans` for the energy
comparisons and omit `--scans` for the complete experiment. Each line
reports one JSON record. `--device cuda` selects the GPU. Independent
workers may partition the series with `--shard INDEX COUNT`, starting at
zero. [Generation instructions and a separate ALPB response
comparison](M6_GFN_ELECTRIC.md) give the original input settings.

## Native GFN quadrupole response at elevated temperature

The [quadratic-field study](M6_GFN_QFIELD.md#independent-checks)
compares direct `PolarQuadQuad` output with derivatives of the same
native GFN2 calculation's moments and free energy. At 300 K, gas-phase
water gives agreement within 3.50×10⁻⁷ au for the tightened direct
tensor. At 12000 K for water and 5000 K for FeCl₂ the native tensors
have negative diagonal entries while the independently differenced
negative energy curvatures are positive. Maximum absolute deviations
from the library response are 175 and 1.15×10⁵ au. Tightening the
native response thresholds leaves this discrepancy, with printed
residuals of 3.27×10⁻¹² and 1.04×10⁻¹¹. The energy and moment
stencils agree with the library to 1.74×10⁻⁶ au for hot water
and 1.14×10⁻³ au for hot FeCl₂. A small linear-solve residual
alone cannot establish that the differentiated thermodynamic
quantity is the same. The internal cause remains open.

With `QField` present the program explicitly switches to numerical
gradients. All eight mixed-field controls agree with analytic gradients
to 1.0×10⁻⁷ Eh/bohr. These runs exercise a different path from the
uniform-field `EnGrad` experiment above. Run
`python -m benchmarks.gfn_qfield_orca` to replay the 844 records.

## Geometry optimization and the final gradient

For all 30 [isolated-fragment optimizations](M3_EDA_PREPARATION.md)
with `VeryTightOpt` in ORCA 7.0.0 the coordinates and energy in the last
`calc.engrad` refer to the final geometry. The gradient belongs to the
preceding one. In `calc.property.txt` the last `SCF_Nuc_Gradient` has a
geometry index one below the final `Geometry` block. Its components
match `calc.engrad` to 1.01e−12 Eh/bohr. New `EnGrad` calculations at
the printed final coordinates reproduce the energy to 1.06e−9 Eh.
The gradient differences reach 2.63e−5 Eh/bohr. Fresh calculations
at the preceding geometry differ from the file by at most 1.39e−6.

For the x coordinate of the second H in `water_dimer-hf-0` the file
gives +2.6606651e−5 Eh/bohr. The preceding geometry gives +2.6705899e−5
at `ExtremeSCF`. The final one gives +3.47961e−7 at `VeryTightSCF`
and +3.03456e−7 at `ExtremeSCF`. The four-point derivative of independent
`ExtremeSCF` energies at the final geometry, with steps ±0.0008 and
±0.0016 bohr, is +3.03026e−7 Eh/bohr. This also rules out a sign or unit
conversion explaining the larger value.

Use a new gradient calculation for the final geometry or read each
indexed gradient with its own geometry. This check concerns the saved
file and these converged runs. It does not establish a failure of the
optimization criteria or of the standalone gradient.

## Open-shell EDA orbital energy and spin at the endpoint

The [native Fock reconstruction](M3_EDA_CHANNELS.md#spin-at-the-final-quadrature-point)
on Mn²⁺–OH₂ and Gd³⁺–OH₂ explains the weight dependence also seen for
[NH₂···H₂](#double-hybrid-eda-nocv). At HF the midpoint rule closes the
interaction. Simpson and Boole must be equally exact on a linear density
path, yet the summed components fall short by 262–1244 µEh for the metal
examples. Changing only the beta operator at the final quadrature point
to the exported alpha Fock predicts all eight differences within 0.0073 µEh.
The reverse substitution leaves at least 108 µEh. The printed alpha pair
energies stay fixed and the beta pair shifts match this model within the
two-decimal reporting precision. The HF and B2PLYP NH₂ tests reproduce the
opposite sign. A closed-shell Cu⁺ control suppresses the effect.

This is evidence for an incorrect spin assignment in the numerical
result. The internal cause cannot be determined from the output alone.
Retain the printed values for comparison and use separate spin matrices
at both endpoints. Do not fit a shift to either family of compounds.

## Fixed external charges in native GFN1

With the [water and two-site input](M6_GFN_POINT_CHARGES.md#native-gfn1-discrepancy),
the ORCA 7.0.0 native GFN1 energy is −5.768690631326 Eh both
with and without the external charges. Moving the first site along
x gives a zero central energy difference. The corresponding gradient
in `.pcgrad` is −0.003145210843 Eh/bohr. Independent xTB 6.8.0 with
the same site hardness gives −5.780083882469 Eh, and its own stencil
agrees with its gradient of −0.003920093563 Eh/bohr.

Across 44 controls the explicit radial derivative with the **unperturbed**
shell populations reproduces the changes in the native nuclear gradients
within 5.7e−10 Eh/bohr and the site gradients within 1.5e−10 Eh/bohr.
This includes the alternate mixer, ALPB and spin-polarized GFN1.
The native energy and gradients cannot represent a single differentiable
energy on this scan. This conclusion does not extend to the native GFN2
or external-driver controls. The self-consistent implementation uses the
same field in the variational energy, Fock matrix and gradients.

## Counterpoise grids and molecular orientation

The [fixed-density replays](M3_EDA_GHOST_GRID.md) on four complexes reproduce
the native electrostatics within 0.0091 µEh. The earlier 11–16 µEh differences
for Zn and Cu arise mainly in our ligand SCF. Keeping the full angular rule
on the ghost center brings both below 0.057 µEh on CPU and A100.

The Li tricarbonyl test gives a separate signature. With the original metal
density held fixed, the exported ligand density changes the grid-7 cross
energy by up to 2.115 µEh under rigid rotations. One lower Lebedev rule at
the ghost predicts nine measurements with RMS error 0.168 µEh versus
4.449 µEh with the nominal rule everywhere. At 4334 points on the Li ghost
an independent three-orientation check spans only 0.000220 µEh. The data
support an effective angular reduction at this center. They do not identify
which internal setting accounts for it. Angular grid 8 in these tests
produces a startup error with status zero, so a normal termination check
is essential.

## OOCCD(T) and NCPF

The OOCCD(T) triples of ORCA 7.0.0 depend on atom order and orientation. For frozen-core H₂O in cc-pVDZ
they range from −3.397 to −4.918 mEh, while OOCCD and CCSD(T) do not change. The cause is unknown.

RHF NCPF differs by up to 2.7e-6 Eh. Doubling the singles–singles elements that Eq. (3.139) of the manual sets
to zero reproduces all 21 ORCA energies to 1.6e-8 Eh. UHF NCPF/1 and /3 differ by up to 1.8e-6 Eh without an
explanation. See [M5_COUPLED_PAIR.md](M5_COUPLED_PAIR.md).

## Active space of STEOM-DLPNO-CCSD in solution

ORCA 7.0.0 adds the static linear solvent response to the CIS step that selects the active orbitals. Adding
it here reproduces its 24 CIS energies within 0.6 µEh and its active-space sizes. We use the fixed ground-state
field, so STEOM energies differ by up to 1.3 mEh. Of this, 0.66 mEh (formaldehyde) and 0.30 mEh (water) stay
unexplained. The water energies of ORCA also change by 0.22 mEh with the order of the atoms. See
[M3_LOCAL_EXCITED_PCM.md](M3_LOCAL_EXCITED_PCM.md).

## Fock matrix of solvated references on the GPU

This error was ours. The GPU code for CCSD(T), EOM-CCSD and the DLPNO back-transformation omitted the
reaction field from the Fock matrix of a solvated GPU reference. Orbital energies of water were wrong by 29 mEh, and
(T) by 0.8 µEh. `ccsd_t._fock_mo` now includes the field. Recompute solvated GPU results of these methods
from earlier versions. `cc_pcm`, `steom_pcm` and `dlpno_pcm` were not affected.

## Gas-phase gradient of a solvated DLPNO solver

This error was ours. The gas-phase DLPNO gradient accepted a solver from `dlpno_pcm` and omitted the solvent
response, 0.021 Eh/bohr for H₂O. It now raises an error and refers to `dlpno_pcm_grad`.

## ROCIS on general CSF references

All space dimensions of ORCA 7.0.0 agree in 41 runs. Our matrices agree with full CI within 1e-10 Eh. ORCA counts
one exchange term of the singly-occupied-to-virtual diagonal twice, up to 0.29 Eh. Adding it here reproduces
seven runs with this class alone to 1e-8 Eh. Its S±1 blocks are shifted by the energy between the CSF and the high-spin
determinant. Smaller differences up to 6e-3 Eh and length strengths up to 0.037 are open. The published
space also depends on rotations inside a shell. See [M3_ROCIS_GENERAL.md](M3_ROCIS_GENERAL.md).

## COSX26 and COS-BUPO/J

The ORCA 7.0.0 manual calls COSX26 the same approximation as COSX. In 18 RHF runs its energy is 0.18 to 1.33 µEh higher.
The cause is not documented. For COS-BUPO/J only error sizes can be compared, because the J grids are not published.
ORCA's error for alkanes grows linearly with the chain, 2.0 mEh for C₂₀H₄₂. The equation printed in the manual does not
behave so on our grids. The cause is open. See [M6_COSJ.md](M6_COSJ.md).

## Spin-orbit ROCIS on general CSF references

ORCA 7.0.0 shifts its S±1 blocks by 0.045 to 0.111 Eh in the runs tested. In our matrix the same shift changes the L-edge spectrum
of SiH₂ by 10 % and that of VF⁺ by 84 %. With the shift, most runs with the one-electron operator agree within 1e-8 Eh.
Differences up to 1.2e-5 Eh remain with the two-electron mean field when closed-to-virtual states are present. S−1 roots with
open-to-open transfers differ by 0.11 Eh without SOC. Both are open. See [M3_ROCIS_GENERAL_SOC.md](M3_ROCIS_GENERAL_SOC.md).

## MCD of ROCIS states

The high-spin ROCIS driver of ORCA 7.0.0 (`DoGenROCIS false`) omits the orbital Zeeman term. In a field of 20 T its two L₃ lines of the Na atom
are 12.40 cm⁻¹ apart, which means g = 0.664. The Landé factor of ²P₃/₂ is 4/3, and the general-spin driver gives 24.90 cm⁻¹.
We keep L + g_e S. A spin-only operator reproduces the high-spin driver. With the general-spin driver the plane-wave MCD
agrees within 4e-6 of the peak, except for the two-electron mean field with closed-to-virtual states (2e-3) and GeH₂ `+-` with
these states (9e-3). Both are open. See [M3_ROCIS_MCD.md](M3_ROCIS_MCD.md).

## RIXS of ROCIS states with SOC

In the SOC scattering file of ORCA 7.0.0 the imaginary part of the xx product copies the real part, and the last column sums
Re² − Im², so it can be negative. The products also keep a phase of the intermediate level, which must cancel in
⟨f|D|V⟩⟨V|D|i⟩. A missing complex conjugation of one factor would give this. Whether `orca_mapspc` corrects for it was not tested.
See also [Negative SOC direct term](#negative-soc-direct-term). The direct maps of the original driver agree with ours within 8e-7
of the peak. The general-spin driver has other dipoles, which changes its maps by 1 to 5 %, and by 38 % for CH. The cause
is open. See [M3_ROCIS_GENERAL_RIXS.md](M3_ROCIS_GENERAL_RIXS.md).
