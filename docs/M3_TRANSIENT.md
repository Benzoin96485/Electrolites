# Localized core windows and excited-state absorption

[G06](Electrolites_Next_Development_Plan.md) supports site selection
within a core shell and transitions between CIS/TDA excited states.
The two operations are independent. The corresponding ORCA controls
are `XASLoc`, `OrbWin`, `DoTrans` and `IRoot` in the
[ORCA 7 manual, sections 5.7.15 and 5.7.16](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html).
The examples here use restricted references. See [UHF and UKS
spectra](M3_UXAS.md) for separate spin windows, spin diagnostics and
the origin dependence observed in ORCA 7.0.0 transient length strengths.

## Example with two equivalent oxygen sites

```python
import numpy as np
from pyscf import gto, scf
from electrolites import ops, xas

mol = gto.M(atom='O 0 .735 0; O 0 -.735 0; H .73 .97 .60; H -.73 -.97 .60',
            basis='def2-svp')
mf = scf.RHF(mol).run(conv_tol=1e-11, conv_tol_grad=1e-8)
td = mf.TDA().set(nstates=5, singlet=True, conv_tol=1e-9)

# Select the first O 1s after localizing both. Retain all virtuals.
core = xas.analyze(td, (0, 0, -1, -1), xasloc=(0, 1), transient=1)
print(core['core_atoms'], core['energy_ev'])
print(core['transient']['final'], core['transient']['energy_ev'])

# The original TD object is still fresh. Solve a separate valence problem.
td.set(lindep=1e-18, max_cycle=150).run()
lines = ops.transient(td, initial=2, multipoles=True, semiclassical=True)
grid = np.linspace(0, lines['energy_ev'].max()+3, 2001)
spectrum = ops.spectrum(lines, grid, model='semiclassical', fwhm_ev=.3)
```

The first core excitation is at 546.41176 eV with the default Fock
projection. The first excited-state absorption within that window is
at 6.36755 eV. The latter is the energy difference between the second
and first core-excited states. Both sets of sticks refer to the same
geometry. There is no energy alignment to experiment.

## Localized donors

[`xas.analyze`](../electrolites/xas.py) accepts a fresh restricted
singlet TDA, TDHF or full X,Y TDDFT object. The [orbital window](M3_XAS.md)
and `xasloc=(first, last)` are **zero-based and inclusive**. Verify
the core character of the chosen canonical MOs before using this option.

The specified shell must contain at least two occupied MOs and all
requested donors. Jacobi rotations maximize the sum of squared atomic
Mulliken populations (Pipek–Mezey). Each localized orbital must have
a distinct dominant atom with population at least 0.95. The population
is a Mulliken weight and can slightly exceed one. Localized orbitals
occupy slots `first` through `last` in ascending atom order. In the
example, changing the donor range to `(1, 1)` selects the second O.
Use `(0, 1)` to include both in the response. There is no automatic
multiplication by the number of sites.

The small localization problem runs on CPU. The [window solver](../electrolites/_frozen_td.py)
lifts each trial vector into the canonical pair space using the selected
columns of the rotation U, applies the original SCF response, and projects
back with Uᵀ. Full response uses this map for both X and Y. The SCF
density and the XC kernel retain every occupied orbital. The eigensolve
and moment contractions use the SCF device. The AO integrals and Fourier
transforms run on CPU as described in [one-photon absorption](M3_OPS.md).

| Option | Occupied Fock block used in the response |
|---|---|
| `core_fock='projected'` (default) | Uᵀ diag(ε) U restricted to selected donors, including off-diagonal elements |
| `core_fock='orbital'` | Diagonal canonical energies at the original MO indices, for reproducing the ORCA 7.0.0 controls |

The result includes the full shell's `core_atoms`, `core_population`,
`core_rotation`, `projected_fock` and `canonical_energy` for both choices.
Energies are in hartree. `donor_weight` refers to the selected localized
slots. Orbital signs are arbitrary. Compare off-diagonal Fock elements
only after matching the localized orbital phases by overlap.

### Why the default projects the Fock matrix

In the following RHF TDA controls the two sites are geometrically
equivalent. Each entry is the largest energy difference in eV between
corresponding roots from two single-site calculations. The `orbital`
column reproduces the observed splitting. This supports a numerical
convention for comparisons without assuming how ORCA is implemented.

| Equivalent donors | ORCA 7.0.0 | `orbital` | `projected` on CPU and GPU |
|---|---:|---:|---:|
| H₂O₂ O 1s | 0.00486633 | 0.00486633 | < 2e-11 |
| CH₂Cl₂ Cl 1s | 0.00095036 | 0.00095036 | < 3e-11 |
| Symmetric TiOCl₂ Cl 1s | 0.00082459 | 0.00082459 | < 2e-11 |
| N₂ N 1s | 0.09013384 | 0.09013385 | < 1e-11 |

In TDA the shift between the two single-donor conventions is constant
across the final states of a given donor. The projected choice also
preserves the canonical result when the whole shell is included. A
single localized donor restricts the hole space and can change the
spectrum. This procedure leaves the SCF reference unrelaxed.

## Transitions from excited states

Pass `initial=1` or `initial='all'` to [`ops.transient`](../electrolites/ops.py)
for existing, converged, all-orbital CIS/TDA states. For full TDHF or
TDDFT roots, see [restricted](M3_TD_ESA.md) or
[unrestricted](M3_UTD_ESA.md) quadratic response.
Use `transient=1` or `transient='all'` in `xas.analyze` for a window.
The latter returns the same fields in `result['transient']`. The all-orbital entry point
accepts one set of singlets or one set of triplets on a closed-shell
reference. The core-window route uses singlets.

- **Root indices are one-based**. `initial` and `final` retain input
  labels. Lines are sorted by positive energy difference. A single
  initial root yields only its upward transitions. The `'all'` choice
  takes each upward pair once. Gaps up to 1e-8 Eh are listed in
  `skipped_pairs` to avoid division by a nearly zero frequency.
  A selection without any higher state raises an error.
- `energy` and `energy_ev` give gaps. `root_energy` and `root_residual`
  refer to the original solutions. `dipole`, `velocity`, `f_length`
  and `f_velocity` refer to the lines. Use `ops.spectrum` on one
  initial state's lines for a state-specific spectrum. Broadening all
  pairs together sums their intensities without population weights.
- `multipoles=True` enables the same squared and signed second-order
  terms as in [OPS](M3_OPS.md) and adds `R_length` and `R_velocity`
  in atomic units plus their `_cgs` counterparts in 10⁻⁴⁰ cgs.
  `semiclassical=True` computes the unexpanded transverse plane wave.

For spin-adapted singles C = √2 X, the one-body transition matrix element
between two different roots I and J is the contraction of Cᴵ with
Cᴶ Oᵀᵥᵥ − Oᵀₒₒ Cᴶ. The transpose on the hole term matters for the
velocity and magnetic operators. Orthogonality cancels the reference
expectation value. The plane-wave calculation uses the corresponding
AO transition density and the energy difference between the roots.

These are excited-state absorption lines within a common response
space. A time-dependent pump–probe signal would additionally require
populations, stimulated emission and ground-state bleach. Transitions
between separately solved windows, quadratic response in a core window
and spin-orbit mixing are outside this interface.

## Validation

The [ORCA 7.0.0 reference set](../benchmarks/data/transient_orca7.json)
has 59 all-electron def2-SVP calculations with conventional RHF, PBE
or PBE0. It contains 45 localized windows (25 TDA and 20 full response),
two other core windows and 12 all-orbital controls. The localized
windows cover two- and three-site selections, a partial virtual window,
a water trimer, and both asymmetric and symmetric TiOCl₂. The
[benchmark](../benchmarks/transient.py) uses the printed electric origins,
PySCF grid level 5 for DFT, and the `orbital` convention to compare with
ORCA. `--projected` adds the default solution for every localized case.

We retained five roots per input except for the two N₂ inputs. The fifth
and sixth N₂ roots form a degenerate pair. Six- and eight-root calculations
confirmed this, so we retain six per input. For the full-response peroxide
O 1s runs, five-root RHF and PBE0 solves stalled. Requesting seven RHF
and eight PBE0 roots resolved both sites at unchanged tolerances.
The reference set totals 297 excited states. Of the 38 transient inputs,
31 request all pairs and seven select an initial root. The 340 upward
lines give 326 comparisons after summing intensities between degenerate
manifolds. Individual vectors within those manifolds depend on the
chosen basis.

Each value is the maximum absolute difference. The ORCA column uses
the worse of the two backends. The CPU/GPU column uses the same inputs
and `orbital` convention where applicable.

| Quantity | vs ORCA 7.0.0 | CPU vs GPU |
|---|---:|---:|
| Excitation energy (Eh) | 6.69e-6 | 7.41e-9 |
| Ground-state absorption, length / velocity | 1.79e-6 / 1.21e-5 | 4.06e-9 / 1.51e-9 |
| Excited-state gap (Eh) | 2.13e-7 | 2.70e-9 |
| Transient strength, length / velocity | 1.68e-6 / 1.61e-5 | 3.68e-9 / 8.63e-8 |
| Transient full plane wave (60 lines) | 3.53e-6 | 8.63e-8 |
| Transient rotatory strength, velocity (10⁻⁴⁰ cgs) | 6.35e-3 | 8.56e-6 |

The largest transient velocity discrepancy is for water PBE0 TDA,
roots 3 → 4, where ORCA gives 0.40127971 and the CPU gives 0.40126370.
The 60 matched full plane-wave corrections relative to each code's own
velocity dipole differ by at most 8.53e-11. The largest absolute difference
in transient length rotatory strength is 2.50e-3 in 10⁻⁴⁰ cgs. The
localized atom assignments agree in all cases. Maximum deviation in
dominant population is 4.93e-7 against six-decimal ORCA output.

[CPU tests](../tests/test_transient.py) independently project the
full RHF A and B matrices for peroxide using symmetry-adapted oxygen
combinations. They also construct singlet and triplet determinants for
four hydrogens. Contraction with the explicit transition density checks
the position, derivative and angular momentum to 1e-11. Real-space
current integration with a separate angular grid checks plane-wave
strengths to 1e-9. [GPU tests](../tests/test_transient_gpu.py) cover
both Fock options, off-diagonal matrix elements after phase matching,
and the two spin sectors.

## Timings and reproduction

Each row used a fresh process on Perlmutter with one A100 (40 GiB)
and four CPU threads. One SCF calculation was followed by two `orbital`
and two `projected` solves. All four solves included localization,
five roots, multipoles and ten transient lines. Only the peroxide case
included full plane waves. Wall time includes startup and all solves.
GPU memory is a sampled lower bound at 0.2 s intervals and includes
allocator reservations. Host memory is the observed high-water mark.

| TDA window | SCF (s) | First / repeat `orbital` (s) | First / repeat `projected` (s) | Wall (s) | GPU (MiB) | Host (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| H₂O₂ O 1s, RHF | 4.62 | 2.64 / 0.163 | 0.159 / 0.160 | 19.26 | 2400 | 1270 |
| TiOCl₂ Cl 1s, PBE0 | 6.27 | 2.85 / 1.83 | 1.77 / 1.83 | 18.54 | 2870 | 1366 |

```bash
python -m pytest -q tests/test_transient.py tests/test_transient_gpu.py
python -m benchmarks.transient --projected
python -m benchmarks.transient --projected --gpu
python -m benchmarks.dlpno_resource_monitor --interval .2 --output memory.json -- \
    python -m benchmarks.transient --gpu --projected --repeats 2 tiocl2-pbe0-tda-loc1
```
