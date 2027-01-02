# K-edge pre-edge absorption with explicit orbital windows

[G06](Electrolites_Next_Development_Plan.md) computes singlet excitation
energies, electric dipole moments and oscillator strengths for a selected
set of occupied and virtual orbitals. Both TDA and full TDHF/TDDFT are
available. The orbital convention follows the [ORCA 7 manual, §5.7.15](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html).
The [implementation](../electrolites/xas.py) starts from canonical orbitals of
a real, all-electron, nonrelativistic RHF or RKS molecule in vacuum, a
spherical basis and conventional, unfitted SCF integrals.
For magnetic dipole, electric quadrupole, second-order and full
plane-wave strengths, see [one-photon absorption](M3_OPS.md).
For UHF and UKS, use [separate alpha and beta windows](M3_UXAS.md).
For [scalar ECPs on other atoms](M3_ECP_TRANSIENT.md) set `ecp_path`
and choose a donor retained in the calculation.
The examples and numerical controls below use restricted singlets.

## Oxygen 1s example

```python
import numpy as np
from pyscf import dft, gto, tdscf
from electrolites import xas

mol = gto.M(atom='O 0 0 0; H .05 .76 .60; H 0 -.81 .56', basis='def2-svp')
mf = dft.RKS(mol, xc='pbe0')
mf.grids.level = 5
mf.small_rho_cutoff = 0
mf.run(conv_tol=1e-11, conv_tol_grad=1e-8)
td = tdscf.rks.TDDFT(mf).set(nstates=5, singlet=True, conv_tol=1e-9)
r = xas.analyze(td, (0, 0, -1, -1))
print(r['orbwin'], r['energy_ev'], r['f_length'], r['f_velocity'])
grid = np.linspace(r['energy_ev'].min()-3, r['energy_ev'].max()+3, 2001)
intensity = xas.spectrum(r, grid, fwhm_ev=.8, gauge='length')
```

Use `mf.TDA()` for TDA and `mf.TDHF()` for full HF response. For GPU runs,
create the SCF with `.to_gpu()` before setting the grids and use
`from gpu4pyscf import tdscf`. The measurements below also use
`electrolites.patch('fastj', 'fastk', 'fastjk')`. For a pure functional
supply the full X,Y class explicitly. The reduced Casida class uses a
different operator and is rejected.

The four window entries give the first and last occupied MO followed by
the first and last virtual MO. Indices are **zero-based and inclusive**.
In positions two through four, −1 requests the HOMO, LUMO or last
virtual, respectively. The first donor must be explicit. Verify its
identity in the SCF solution. The same element can occupy different MO
indices in different molecules. For the formaldehyde control, O 1s and
C 1s have indices 0 and 1. Its window `(0, 1, 9, 16)` retains both
donors and eight virtuals, skipping the LUMO (index 8).

## Response and observables

The [shared window solver](../electrolites/_frozen_td.py) keeps the full
SCF density, including in the XC kernel. The CPU uses PySCF's frozen
orbital mask. On GPU each trial vector is embedded with zeros outside
the selected rectangle, the full response is applied and its output
is restricted to that rectangle. Both X and Y use the same projection.
The resulting matrix is diagonalized on the SCF device. AO position
and derivative integrals are evaluated on the CPU. MO transformations
and amplitude contractions use the SCF device. The results are host
arrays and the original TD object is unchanged.

Using PySCF's restricted normalization 2(XᵀX − YᵀY) = 1, the length
moment contracts 2(X+Y) with the position integrals. The imaginary
velocity moment contracts 2(X−Y) with the negative bra derivative
of the overlap, as in PySCF's `transition_velocity_dipole`. Individual
root phases are arbitrary.

| Output | Convention |
|---|---|
| `energy`, `energy_ev` | Unshifted energies in hartree and eV |
| `dipole`, `velocity` | Three Cartesian components per state, atomic units |
| `f_length`, `f_velocity` | Dimensionless strengths 2ω‖d‖²/3 and 2‖v‖²/(3ω) |
| `donor_weight` | Squared X+Y components summed over virtuals and normalized to one per state |
| `orbwin`, `origin` | Resolved MO indices and dipole origin in bohr, defaulting to the center of nuclear charge |
| `backend`, `solver`, `tda`, `root_residual` | SCF device, solver, approximation flag and maximum absolute projected residual per state |

`spectrum` returns the oscillator-strength density per eV. Each Gaussian
has a full-line area equal to its stick strength. `shift_ev` defaults
to zero and offsets the plotted energies only. A positive shift moves
peaks to higher energy. Neither gauge uses a fitted calibration here.

## Scope and solver choice

The projected pair count is the number of donors times the number of
selected virtuals. The dense solve has quadratic storage and cubic
diagonalization cost in that count. A diagnostic on water RHF TDA
requested the lowest five solutions from a GPU iteration seeded by
orbital gaps. It recovered roots **1, 2, 3, 4 and 6** of the 19-pair
matrix, with maximum residual below 3e-14. This motivated dense
diagonalization for XAS on both devices. Convergence and residuals
alone cannot establish that every lower root was found. The public
frozen-core doubles solver retains its existing solver choices.

Pass a fresh singlet TD object without previous frozen or symmetry
selection. Invalid windows, missing roots, unstable dense solutions,
incorrect metric or residuals above `root_tol` (default 1e-6) fail
explicitly. The default is electric dipole absorption. For metal
pre-edges, check the higher moments with `multipoles=True` and the
finite-wavelength result with `semiclassical=True`. See
[localized donors and excited-state absorption](M3_TRANSIENT.md)
for the `xasloc`, `core_fock` and `transient` options. L-edge spin-orbit
effects and the continuum remain open.
Agreement with matched ORCA inputs does not establish agreement with
experiment or the completeness of a spectrum from five roots.

## Numerical checks

The [ORCA 7.0.0 data](../benchmarks/data/xas_orca7.json) store the
inputs, five lowest singlets, oscillator strengths and transition vectors
in both gauges. The 26 inputs cover H₂O O 1s, H₂CO O 1s and C 1s,
the restricted two-donor H₂CO window above and TiOCl₂ Ti 1s. Each
uses def2-SVP and conventional SCF without COSX. All five windows
include RHF and PBE0. The three single-donor nonmetal windows also
include PBE. Each combination has both TDA and full response. The
[benchmark](../benchmarks/xas.py) uses PySCF grid level 5 for DFT.

The reference excitation energies use `totalEnergy` minus `e0` from
`$CIS_Energies` in the ORCA property file. We checked the printed MO
ranges, multiplicities, excitation energies and consistency of the
absorption tables with both oscillator-strength formulas. The original
five-root full TDHF and PBE0 TDDFT water runs stalled. Requesting
seven roots and retaining five resolved both at the same thresholds.
Separate three-root solutions agreed with the overlapping roots to
4e-13 Eh and 6e-14 in strength.

| Reference | Sticks | Max energy error (Eh) | Max f length error | Max f velocity error |
|---|---:|---:|---:|---:|
| ORCA RHF | 50 | 7.15e-9 | 5.57e-9 | 6.20e-9 |
| ORCA PBE | 30 | 3.68e-6 | 6.17e-8 | 2.18e-8 |
| ORCA PBE0 | 50 | 9.23e-6 | 5.90e-7 | 5.57e-7 |
| CPU vs GPU | 130 | 7.45e-9 | 7.42e-9 | 7.03e-9 |

The ORCA rows report the worse of the two backends for each quantity.
With a free overall sign on each transition vector, the maximum
Cartesian discrepancies are 1.01e-6 a.u. in length and 1.95e-5 a.u.
in velocity. The maximum projected residual is 2.21e-13 Eh.

[Independent CPU tests](../tests/test_xas.py) construct the full
RHF singlet A and B matrices with PySCF, select
six occupied–virtual pairs, diagonalize the nonsymmetric block problem
and embed the resulting amplitudes back into the full space. Energies,
Cartesian transition vectors up to phase and both oscillator strengths
agree to 1e-10. The tests also check origin shifts, the areas and
half-height widths of broadened peaks, invalid selections and input
preservation. [GPU tests](../tests/test_xas_gpu.py) check both response
forms, partial virtual windows and the five water roots.

## Timings and reproduction

Each row uses a fresh process on Perlmutter with one 40 GiB A100 and
four CPU threads. Each process runs SCF once and solves the same
window twice. The XAS stage includes solving, checking and forming
moments. Wall time includes startup and both solves. The host column
reports the observed process high-water mark. GPU memory includes
allocator reservations and is a sampled lower bound at 0.2 s intervals.

| Window | SCF (s) | First XAS (s) | Repeat (s) | Wall (s) | GPU (MiB) | Host (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| H₂O RHF TDA, 19 pairs | 2.11 | 0.78 | 0.033 | 6.87 | 2396 | 1183 |
| TiOCl₂ PBE0 TDDFT, 49 pairs | 5.82 | 2.70 | 1.71 | 13.91 | 2870 | 1372 |

```bash
python -m pytest -q tests/test_xas.py tests/test_xas_gpu.py
python -m benchmarks.xas
python -m benchmarks.xas --gpu
python -m benchmarks.dlpno_resource_monitor --interval .2 --output memory.json -- \
    python -m benchmarks.xas --gpu --repeats 2 tiocl2-ti-pbe0-td
```
