# Core and valence spectra from UHF and UKS

[G06](Electrolites_Next_Development_Plan.md) covers spin-conserving
K-edge windows and absorption between CIS/TDA states. The interface
follows the orbital and state numbering in the [ORCA 7 manual, sections
5.7.15 and 5.7.16](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html).
For unrestricted transient spectra, use the length strengths returned
by the library with care when comparing to ORCA 7.0.0. Moving the
electric origin changes some of the ORCA values substantially. The
[origin controls](#transient-length-strengths) below give examples.

## Nitrogen K edge of NH₂

```python
from pyscf import gto, scf
from electrolites import ops, xas

mol = gto.M(atom='N 0 0 0; H .03 .81 .605; H -.05 -.84 .637',
            basis='def2-svp', spin=1, verbose=0)
mf = scf.UHF(mol).run(conv_tol=1e-11, conv_tol_grad=1e-8)
td = mf.TDA().set(nstates=5, conv_tol=1e-9)
core = xas.analyze(td, ((0, 0, -1, -1), (0, 0, -1, -1)),
                   transient='all', multipoles=True, semiclassical=True)
print(core['orbwin'], core['energy_ev'], core['s2'])
print(core['spin_weight'], core['transient']['f_velocity'])

# The core calculation leaves the original TD object available.
td.set(max_cycle=200, lindep=1e-20).run()
valence = ops.analyze(td)
excited = ops.transient(td, initial=2, multipoles=True)
print(valence['energy_ev'], excited['final'])
```

The N 1s window resolves to `(0, 0, 5, 23)` for alpha and
`(0, 0, 4, 23)` for beta. Its first excitation is at 402.86297 eV.
The example uses a fixed geometry and no empirical energy shift.
See [the restricted example](M3_XAS.md) for the common indexing and
Gaussian broadening options.

## Choosing windows and interpreting results

- Pass a fresh TDA, TDHF or full X,Y TDDFT object to `xas.analyze`.
  Each of the two windows gives the first and last donor, followed
  by the first and last virtual. MO indices start at zero and include
  both endpoints. A value of `-1` in the last three positions means
  that spin's HOMO, LUMO or last MO. The two windows can have different
  numbers of occupied and virtual orbitals. Check their character first.
- Optional `xasloc=((0, 1), (0, 1))` localizes two core MOs per spin
  independently before selecting donors. Each shell must yield distinct
  sites with Mulliken populations of at least 0.95. Inspect `core_atoms`
  and `core_population` in alpha, beta order. Within each spin, localized
  cores are ordered by atom index. The default `core_fock='projected'`
  preserves the complete occupied Fock block. For direct ORCA 7.0.0
  comparisons `'orbital'` uses canonical energies at the original indices.
  See [the two Fock conventions](M3_TRANSIENT.md#why-the-default-projects-the-fock-matrix).
- For converged all-orbital states, `ops.analyze` and `ops.transient`
  check the supplied amplitudes and eigenvector residuals. For CIS/TDA,
  `initial` or the `transient` option on `xas.analyze` accepts one
  **one-based** excited root or `'all'`. Only upward transitions in
  the same response space with gaps above 1e-8 hartree are included.
  `initial` and `final` retain the original labels after sorting by gap.
  For **all-orbital full X,Y** roots, see
  [spin-conserving quadratic response](M3_UTD_ESA.md) for
  `ops.transient(td, initial, method='quadratic')` and pole diagnostics.
- `multipoles=True` includes the [one-photon expansion](M3_OPS.md),
  `R_length` and `R_velocity` in atomic units, and corresponding `_cgs`
  arrays in 10⁻⁴⁰ esu² cm². The length rotatory strength can depend on
  the origin in a finite basis. `semiclassical=True` adds absorption
  from the transverse plane wave. These options work for transitions
  from the reference and between CIS/TDA states.
- `reference_s2` is ⟨S²⟩ of the determinant. For CIS/TDA, `s2` gives
  the expectation for each normalized singles state using the complete
  opposite-spin occupied space and both spin amplitudes. No excited-state
  ⟨S²⟩ is assigned to full TDHF/TDDFT. Spin contamination can vary between
  adjacent states, so rounded multiplicities never filter the lines.

## Coupled response and transition densities

The [window projection](../electrolites/_frozen_td.py) embeds the
active amplitudes in the full spin spaces, applies the coupled response
operator once per batch and projects both outputs back. This keeps the
full SCF density and the alpha–beta response blocks. The packed order
is Xα, Xβ, Yα, Yβ. The [unrestricted solver](../electrolites/_utd.py)
enforces the joint metric Σσ (Xσ Xσᵀ − Yσ Yσᵀ) = I with roots in rows.
A stable full response requires positive definite A−B and positive
squared frequencies. The solver checks both equations and re-applies
the projected operator to check the returned roots.

For absorption from the reference, add the spin moments before
squaring. Use X+Y for electric length operators and X−Y for derivative
operators. The two `donor_weight` arrays contain squared X+Y projections
normalized jointly over both spins. `spin_weight` sums over donors in
each spin and has two columns whose row sum is one. These projections
do not replace the physical normalization of the transition moments.

For distinct orthonormal CIS/TDA roots I and J, write X and Z for
their occupied-by-virtual amplitudes in a spin block. Contract X with
Z Oᵀᵥᵥ − Oᵀₒₒ Z and sum over both spins. The reference expectation
cancels because the total overlap vanishes. Each entry of `spin_overlap`
is the signed inner product of X and Z within one spin. The two
entries can be individually large and must cancel. All transition
vectors and signed overlaps share the arbitrary root phases.

## Transient length strengths

Changing the electric origin alone from zero to (0.7, −0.9, 0.6) Å
leaves the energy and the oscillator strength of an orthogonal pair
unchanged. The following are dimensionless length oscillator strengths
from the matched ORCA 7.0.0 runs and the direct CIS/TDA contraction.

| System and method | Roots | ORCA at zero | ORCA displaced | Electrolites at either origin |
|---|---|---:|---:|---:|
| NH₂ UHF | 2 → 4 | 0.00011230 | 0.23525414 | 0.00003533 |
| CH₂ UHF | 3 → 5 | 0.01395184 | 1.03154381 | 0.00005671 |
| HCO PBE0 | 2 → 3 | 0.00017405 | 0.11227444 | 0.00000179 |
| H₂O₂⁺ UHF | 2 → 3 | 0.00097484 | 0.36832867 | 0.00000132 |

In all four controls the ORCA velocity and full plane-wave strengths
are unchanged to printed precision. The ORCA length difference is
present even for the same orbitals, state labels and gaps.

An empirical comparison in [the benchmark](../benchmarks/uxas.py)
takes the signed overlaps sα and sβ and forms Dσ by summing the
diagonal position moments of all MOs **below the first selected
virtual** of spin σ. With a LUMO start Dα − Dβ is the position moment
of the spin density. Skipped virtuals also enter this sum when the
window starts higher. Adding (sα − sβ)(Dα − Dβ) to the CIS dipole
predicts the ORCA origin dependence. Four further truncated windows
on NH₂, CH₂ and HCO test this prediction. The benchmark reports
`diagnostic_*` discrepancies separately and preserves the original
`transient_*` discrepancies. This observation describes these outputs
of ORCA 7.0.0. It does not establish the program's internal algorithm.
The public [spectroscopy functions](../electrolites/ops.py) always
return the orthogonal-state contraction.

## Validation

The [matched inputs and results](../benchmarks/data/uxas_orca7.json)
contain 80 ORCA 7.0.0 calculations with def2-SVP and no frozen core, RI
or COSX. They cover NH₂, triplet CH₂, HCO, H₂CN, NO₂, C₂H₄⁺, H₂O₂⁺
and TiOCl₂⁻. The set has 38 UHF, nine PBE and 33 PBE0 calculations.
These counts include origin, geometry, quadrature and root-count controls.
The CPU and A100 runs each solved 59 TDA and 21 full response cases,
then repeated all 24 localized cases with the projected Fock block.
The 412 reference transitions and 544 excited-state transitions include
209 and 339 full plane-wave strengths, respectively.

The table gives maximum absolute differences across both devices against
the external results with the orbital-energy convention. No energy
alignment or strength rescaling was applied. The diagnostic row is
excluded from the physical results.

| Quantity | From the reference | Between excited states |
|---|---:|---:|
| Energy (hartree) | 1.66e-5 | 1.44e-5 |
| Length oscillator strength | 8.73e-5 | 1.032 |
| Velocity oscillator strength | 8.51e-5 | 8.09e-5 |
| Full plane-wave strength | 8.36e-5 | 8.09e-5 |
| Length rotatory strength (10⁻⁴⁰ cgs) | 0.00446 | 11.90 |
| Velocity rotatory strength (10⁻⁴⁰ cgs) | 0.00467 | 0.0165 |
| Length oscillator strength with empirical diagnostic | — | 7.00e-5 |

The largest transient length discrepancy is the displaced CH₂ run.
Even with the default ORCA origin, the maximum is 0.04915 for HCO.
TDA ⟨S²⟩ agrees within 3.52e-5, and localized assignments agree
with printed site populations within 5e-7. These numerical checks do
not validate absolute experimental K-edge energies.

### Sensitivity to root count and quadrature

For the UHF H₂O₂⁺ window with both localized donors the fifth and
sixth excitations are only 0.00846 eV apart. Requesting five, six
and eight ORCA roots gives maximum length strength discrepancies
of 8.73e-5, 4.26e-7 and 1.14e-9, respectively, for the **first five**
lines. Twelve and twenty roots reproduce the eight-root comparison.
The fixture keeps the five- and eight-root inputs. Electrolites
diagonalizes the complete active matrix before selecting roots.

For the NH₂ PBE0 window with skipped virtuals, the maximum velocity
strength discrepancy between excited states is 1.18e-5 at PySCF grid
level 5. Levels 6 through 9 give 6.75e-6 to 1.10e-5. The three additional
NH₂ inputs use an unpruned (150, 974) PySCF grid and vary ORCA settings
following the [SOC controls](M2_SOC_TD.md). On CPU the discrepancies are
2.04e-6 when only the ORCA quadrature changes, 1.53e-7 when only its PBE
constants change and 2.23e-7 with both changes. The last comparison gives
2.86e-7 on GPU. All other PySCF inputs use level 5 for DFT.

### Independent checks

- [CPU tests](../tests/test_uxas.py) expand the unrestricted singles
  of a three-electron trimer in the complete determinant basis. Independent
  one- and two-body densities reproduce the four ground-state and six
  excited-state transition moments within 1e-11 and ⟨S²⟩ within 2e-12.
  Other checks use explicit PySCF A and B matrices for unequal HCO windows,
  the restricted bright and dark limits, and invariance under complete
  occupied-shell rotations.
- [GPU tests](../tests/test_uxas_gpu.py) exercise coupled windows and
  native converged TDA and full TDHF states. Across the benchmark the
  maximum projected residual is 8.03e-13 hartree. Independent CPU and
  GPU excitation energies differ by at most 1.24e-8 hartree.
- The independent PBE0 H₂O₂⁺ eight-root calculations exceed a 2e-7
  CPU/GPU check for two transient length strengths. For 1 → 5 and
  1 → 6 the maximum difference is 2.45e-7. Their sum differs by
  5.83e-10. Restarting each SCF independently from its own density
  with energy and gradient thresholds of 1e-12 and 1e-9, integral
  screening at 1e-15 and `conv_check=False` reduces the maximum
  difference to 1.18e-8. Reusing the CPU orbitals on GPU gives
  5.68e-12. A separate attempt at a 1e-10 gradient threshold failed
  to converge on CPU. Compare individual lines as well as sums near
  small splittings.

## Cost and scope

A single A100-SXM4-40GB with four host threads gave the following
measurements. Each case ran in a fresh process. Both evaluations use
the same SCF and include the windows, multipoles and excited-state
transitions. NH₂ also requests the full plane wave. GPU memory was
sampled every 0.2 s, giving a lower bound on the peak.

| UHF or PBE0 TDA | AOs | SCF (s) | First (s) | Repeat (s) | Sampled GPU peak (MiB) |
|---|---:|---:|---:|---:|---:|
| NH₂ UHF | 24 | 3.11 | 2.27 | 0.18 | 2,400 |
| TiOCl₂⁻ PBE0 | 81 | 9.65 | 8.37 | 7.04 | 2,878 |

Use a real nonrelativistic all-electron molecule in vacuum, spherical
AOs, conventional SCF integrals and integer occupations, with occupied
and virtual orbitals in both spin channels. No additional frozen or
symmetry masks are supported. For pure UKS full response, instantiate
`tdscf.uks.TDDFT(mf)` from the corresponding backend to obtain the X,Y
operator for window projections. The reduced Casida operator,
spin flips, spin–orbit edges and windowed quadratic response are
outside this implementation. [MCD](M3_MCD.md) uses restricted TD roots or a CAS
interaction. The dense window solve stores matrices quadratic in the
sum of active occupied–virtual pairs. Keep windows compact.

```bash
python -m benchmarks.uxas --projected
python -m benchmarks.uxas --gpu --projected
python -m benchmarks.uxas --gpu --repeats 2 nh2-uhf-tda-core tiocl2-pbe0-tda-core
python -m pytest -q tests/test_uxas.py
python -m pytest -q tests/test_uxas_gpu.py
```

The GPU benchmark enables Electrolites `fastj`, `fastk` and `fastjk`.
The GPU regression used the same patches. AO integral generation,
including Fourier integrals, and core localization use the host.
Response, diagonalization and orbital contractions use the SCF device.
