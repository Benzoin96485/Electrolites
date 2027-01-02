# One-photon absorption beyond the electric dipole

[G06 and G08](Electrolites_Next_Development_Plan.md) share a transition
moment implementation for core and valence singlets and
[spin-conserving UHF/UKS roots](M3_UXAS.md). For weak pre-edge
lines, compare the velocity dipole with the full plane-wave strength.
For example, the first Ti 1s excitation in the TiOCl₂ PBE0 TDDFT control
has strengths 3.5142e-7 (velocity dipole), 3.1326e-6 (second order in
velocity form) and 3.1255e-6 (full plane wave). The last is 8.9 times
the first. This comparison uses one orbital window and basis.
For correlated EE-ADC(2) and CVS-EE-ADC(2) roots, see
[absorption and ECD from the ADC transition density](M3_ADC_OPS.md).
For [CIS(D) and double hybrids](M3_DH_TD_STRENGTH.md) the same optical
operators use the parent transition density at two excitation energies.

Set `semiclassical=True` to obtain both absorption and
[finite-wavelength natural circular dichroism](M3_OPS_ECD.md).
This includes transitions between excited states.

## Water example

```python
import numpy as np
from pyscf import gto, scf
from electrolites import ops, xas

mol = gto.M(atom='O 0 0 0; H .05 .76 .60; H 0 -.81 .56', basis='def2-svp')
mf = scf.RHF(mol).run(conv_tol=1e-11, conv_tol_grad=1e-8)
td = mf.TDA().set(nstates=5, singlet=True, conv_tol=1e-9)
core = xas.analyze(td, (0, 0, -1, -1), origin='mass',
                   multipoles=True, semiclassical=True)
val = ops.analyze(td.set(lindep=1e-18, max_cycle=150).run(), semiclassical=True)
print(core['f_velocity'], core['f_second_velocity'], core['f_semiclassical'])
grid = np.linspace(core['energy_ev'].min()-3, core['energy_ev'].max()+3, 2001)
s = ops.spectrum(core, grid, model='semiclassical', fwhm_ev=.8)
```

- [`xas.analyze`](M3_XAS.md) takes a fresh response object and solves a
  specified orbital window. It defaults to dipoles only and `origin='charge'`.
- [`ops.analyze`](../electrolites/ops.py) takes existing converged
  all-orbital roots. It defaults to `multipoles=True` and `origin='mass'`.
  The example tightens the linear dependence cutoff for the iterative
  valence calculation. Both routes check normalization and the eigenvector
  residual (default `root_tol=1e-6`).
- `origin` also accepts a Cartesian point in bohr. The two flags
  `multipoles` and `semiclassical` are independent. The latter defaults to
  false on both routes.
- `ops.spectrum` and `xas.spectrum` are the same normalized Gaussian
  broadening routine. Width, grid and optional plotting shift are in eV.
  The area of each line over the full real axis equals its oscillator
  strength. Signed second-order results are retained.

| `model` | Result keys | Content |
|---|---|---|
| `dipole` (default) | `f_length`, `f_velocity` | Electric dipole |
| `combined` | `f_combined_length`, `f_combined_velocity` | Dipole plus magnetic dipole and electric quadrupole squares |
| `second` | `f_second_length`, `f_second_velocity` | Combined plus both signed interference terms |
| `adjusted` | `f_adjusted` | Combined length strength minimized over origins for each root |
| `semiclassical` | `f_semiclassical` | Unexpanded transverse plane wave |
| Circular difference | `df_semiclassical`, `R_semiclassical`, `R_semiclassical_cgs` | Left minus right and the corresponding rotatory strengths |

`gauge='length'` or `'velocity'` selects the column for the first three
models. The last two have a single definition and ignore that selector.

## Operators and origin dependence

Use atomic units, excitation energy ω, fine structure constant α and
F = α²ω. The implementation uses the restricted normalization
2(XᵀX − YᵀY) = 1. Write d, Q and O for moments of r, rr and rrr
contracted with 2(X+Y). Write v, A and B for the antisymmetric AO
parts of ∇, rᵢ∂ⱼ and rᵢrⱼ∂ₖ contracted with 2(X−Y). Let
ℓ = (A₂₃ − A₃₂, A₃₁ − A₁₃, A₁₂ − A₂₁), uₖ = Σᵢ Bᵢᵢₖ and
tₖ = Σᵢ Bᵢₖᵢ. A superscript ⁰ removes one third of the trace times
the identity. The norms below sum all Cartesian components.

| Returned contribution | Strength |
|---|---|
| `f_magnetic` | F ‖ℓ‖² / 6 |
| `f_quadrupole_length` | F ω² ‖Q⁰‖² / 20 |
| `f_quadrupole_velocity` | F ‖(A + Aᵀ)⁰‖² / 20 |
| `f_do`, `f_dm` | −2F ω² d·(Σᵢ Oᵢᵢₖ) / 45 and 2F ω d·(t − u) / 9 |
| `f_po`, `f_pm` | −2F v·(u + 2t) / 45 and 2F v·(t − u) / 9 |

The last two rows are interference of the dipole with the electric
octupole and magnetic quadrupole. For the role of these terms in
cancelling origin dependence see [Bernadotte, Atkins and Jacob,
equations 88–93 and section 3](https://arxiv.org/pdf/1209.2225).
Only the complete velocity expansion has exact cancellation through
second order in a finite basis. The length form mixes length and
derivative moments and can change under an origin shift.

The adjusted model solves a separate linear least-squares problem for
each transition. A displacement s replaces ℓ by ℓ − s × v and Q by
Q − sdᵀ − dsᵀ. The minimum of the sum of the two squared contributions
in length form gives `adjusted_origin`, `f_adjusted_magnetic` and
`f_adjusted_quadrupole`. The minimum-norm displacement resolves rank
deficiency. When both dipoles vanish the displacement is zero.

For complex transition moments, the Cartesian contraction of two amplitudes
is the real part of the Hermitian inner product. Each diagonal term is
a sum of absolute squares. The origin remains real. Stacking the real and
imaginary parts in the least-squares problem gives the minimum-norm real
displacement, including when only the target is complex. Independent phases
of the roots therefore leave all strengths and adjusted origins unchanged.
The regression in `tests/test_ops.py` also isolates the case of a purely
real design matrix with a complex, partly unremovable magnetic moment.
The public SCF reference restrictions above still apply.

## Full plane waves and scope

At wave vector k = αω n, integration by parts gives
FT(∇φᵢ × ∇φⱼ) = i k × FT(φᵢ ∇φⱼ). PySCF's `GTO_ft_pxp` evaluates the
left side. The squared norm after contraction with 2(X−Y), divided by
ω‖k‖², sums both transverse polarizations. A normalized Lebedev grid
averages over n. Check convergence with `angular_points` (default 110)
when the wavelength is short compared with the molecule. Translating
the origin adds only a phase, so this calculation has no origin parameter
internally.

At long wavelengths the real part of the Fourier AO pair vanishes
as k². Subtracting the individual Gaussian derivative products directly
can then corrupt the circular difference even when their total absorption
is accurate. For k below a step h, the code interpolates Re(FT)/k² and
Im(FT)/k as even functions of k. It uses a cubic in k² with samples at
0, h, 2h and 3h. The zero limits follow from the first spatial moment
of the AO gradient and the AO gradient itself. Each real AO component
is interpolated before applying any complex density. The step is at
most 0.0005 bohr⁻¹ and shrinks for extended or diffuse bases. At h the
interpolant matches the direct Fourier integral. An intercentre Gaussian
test exercises both sides of the switch, the two opposite directions
and complex densities. This also affects
[excited-state circular strengths](M3_ADC_ESA.md#long-wavelength-check).

For conventional scalar ECP roots, [nonlocal current moments](M3_ECP_CURRENT.md)
are available through second order with an explicit `ecp_path`.
[Finite-wavevector absorption](M3_ECP_WAVE.md) adds the full path
integral with a separate projector grid.
Both routes support real, all-electron, nonrelativistic RHF/RKS singlets
and spin-conserving UHF/UKS roots. Use TDA or full X,Y TDHF/TDDFT
in vacuum with spherical functions and
conventional SCF integrals. These routes require the full operator.
For excited-state absorption, `ops.transient` can use converged X,Y
amplitudes returned by a Casida solver because it rebuilds the operator.
AO integrals, including the Fourier transform, run on CPU. Orbital and
transition-density contractions run on the SCF device. The angular batch
targets 64 MiB for the complex AO tensor, with a minimum of one direction.
Results are host arrays. These strengths describe spin-free absorption.
With `multipoles=True` both routes also return `R_length` and `R_velocity`
in atomic units and the corresponding `_cgs` arrays in 10⁻⁴⁰ esu² cm².
See [localized cores and transient spectra](M3_TRANSIENT.md) for
site selection and excited-state CIS/TDA intensities,
the [restricted](M3_TD_ESA.md) and [unrestricted](M3_UTD_ESA.md)
quadratic response guides for full X,Y state-to-state spectra, and
[ECD](M1_ADC_PROPERTIES_ECD.md) for the restricted rotatory strength conventions.
See [finite-field MCD and magnetic response](M3_MCD.md) for restricted
TD and CAS spin-orbit models. Spin-orbit core windows remain open.

## Numerical checks

The [45 ORCA 7.0.0 inputs and results](../benchmarks/data/ops_orca7.json)
include the [26 core controls](M3_XAS.md), three rigidly rotated molecules,
12 changes of origin and four all-orbital valence cases. All use def2-SVP
and the first five singlets. The 33 inputs other than origin variants
also request full semiclassical absorption. The inputs follow
[ORCA 7, One Photon Spectroscopy](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/ops.html)
with `DecomposeFosc true`, `DCorr 0` and, where applicable,
`DoFullSemiclassical true`. The [benchmark](../benchmarks/ops.py)
uses the printed origins in bohr to six decimals, PySCF DFT grid level 5
and 110 angular points. It uses dense diagonalization for both core and
valence comparisons. The reference magnetic and quadrupole columns have
been divided by 10⁶. Each entry below is a maximum absolute difference
over the indicated transitions. ORCA comparisons use the worse backend.

| Quantity | Sticks | vs ORCA 7.0.0 | CPU vs GPU |
|---|---:|---:|---:|
| Energy (Eh) | 225 | 9.23e-6 | 7.48e-9 |
| Magnetic dipole square | 225 | 1.52e-9 | 4.82e-11 |
| Electric quadrupole square, length / velocity | 225 | 3.87e-9 / 1.63e-9 | 4.40e-11 / 3.29e-11 |
| Adjusted magnetic / quadrupole squares | 225 | 9.34e-11 / 6.50e-11 | 1.08e-13 / 5.87e-14 |
| Combined length / velocity | 225 | 3.79e-6 / 3.04e-6 | 7.43e-9 / 7.06e-9 |
| Adjusted total | 225 | 3.79e-6 | 7.41e-9 |
| Second order, length / velocity | 225 | 3.99e-6 / 1.91e-5 | 7.41e-9 / 7.03e-9 |
| Full semiclassical | 165 | 3.04e-6 | 7.03e-9 |

The largest full-strength discrepancy occurs in the H₂CO RHF valence
TDHF calculation. Subtracting each code's velocity dipole from its full
result isolates the finite-wavelength correction. This correction differs
by at most 1.55e-9 over all 165 matched transitions.

### A discrepancy in the second-order tables

For the third O 1s singlet of water in RHF TDA, only the electric origin
changes. The ORCA 7.0.0 column headed “Origin Independent, Velocity”
changes by 1.02e-5 between the zero and displaced origins. The ordinary
velocity dipole is unchanged at 0.05719596294 in ORCA.

| Origin | ORCA 7.0.0 second order | Electrolites second order in velocity form |
|---|---:|---:|
| Zero | 0.05716219881 | 0.05715338854 |
| Center of mass | 0.05716330201 | 0.05715338854 |
| Center of nuclear charge | 0.05716417044 | 0.05715338854 |
| (0.7, −0.9, 0.6) Å | 0.05717239684 | 0.05715338854 |

For this line the independent full plane-wave results are 0.05715340755
in ORCA and 0.05715340791 here. The observed table discrepancy concerns
these runs and version. Its internal cause is unknown. A separate
[origin and rotation study](M3_DH_TD_STRENGTH.md#second-order-velocity-table)
measures the discrepancy in the interference terms on these 225 lines.
Across both backends, the adjusted, second-order velocity and full
strengths change
by at most 4.71e-14 under the tested origin shifts and 3.76e-12 under
the rigid rotations.

[Independent tests](../tests/test_ops.py) check the analytic Gaussian
s → p Fourier factor and its second-order expansion to 1e-12 and retain
a dipole-forbidden s → d line. A separate water TDHF test integrates
the real-space transition current on a molecular grid and averages over
6 × 12 directions with a transverse projector. Both the full velocity
result and its second-order expansion agree within 1e-9. This check
uses neither the Fourier AO kernel nor the multipole integrals.

## Cost and reproduction

Each process used four CPU threads and one Perlmutter A100 (40 GiB).
After SCF, each process solved the same five roots successively with
110, 110, 50 and 302 directions. The first solve includes the plane-wave
time in the next column. Wall time includes startup, SCF and all four
solves. Host memory is the observed high-water mark. GPU memory includes
allocator reservations and is a sampled lower bound at 0.2 s intervals.

| Window | SCF (s) | First solve + properties (s) | Plane wave portion (s) | Repeat (s) | Wall (s) | GPU (MiB) | Host (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| H₂O RHF TDA | 3.93 | 1.74 | 0.119 | 0.055 | 17.59 | 2398 | 1282 |
| TiOCl₂ PBE0 TDDFT | 6.00 | 3.13 | 0.372 | 2.01 | 19.14 | 2870 | 1718 |

For these two cases, full strengths at 110 and 302 directions differ
by less than 6e-15. The commands below run the tests, all comparisons,
and a two-solve memory check at fixed angular resolution.

```bash
python -m pytest -q tests/test_ops.py tests/test_ops_gpu.py
python -m benchmarks.ops
python -m benchmarks.ops --gpu
python -m benchmarks.ops --gpu --angular-points 302 water-o-rhf-tda tiocl2-ti-pbe0-td
python -m benchmarks.dlpno_resource_monitor --interval .2 --output memory.json -- \
    python -m benchmarks.ops --gpu --repeats 2 tiocl2-ti-pbe0-td
```
