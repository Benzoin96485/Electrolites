# Selected core ionizations with complete spin-resolved windows

[Charged ADC(2)](M3_ADC_CHARGED.md) supports core-valence separation
(CVS) for ionization. The CPU and CUDA paths accept a common occupied
prefix or a set of original occupied orbitals. With UHF the two sets
can have different indices **and different sizes**. Use this path
for a checked low-energy window near an edge, including weak satellites.
Inspect the selected holes and shake-up contributions with the
[charged spin configuration tables](M3_ADC_ION_CONFIGURATIONS.md).

```python
import numpy as np
from pyscf import gto, scf
from pyscf.data.nist import HARTREE2EV
from electrolites import adc_charged as ions

mol = gto.M(atom="C 0 0 0; O 0 0 1.13", basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
r = ions.solve(mf, "ip", 3, core_orbitals=[1], max_roots=16)
u = ions.solve(mf.to_uhf(), "ip", 3, core_orbitals=([1], [1]), max_roots=16)
print(r.window_sizes, u.window_sizes)   # (3, 5) and (3, 14)
print(u.rank_check["spin_observed"])
print(r.pole_groups[-1].pole_strength, u.pole_groups[-1].pole_strength)
e = u.E[0] * HARTREE2EV
grid = np.linspace(e - 1, e + 1, 401)
spin_alpha = u.spectrum(grid, .3, spin="alpha")
spin_beta = u.spectrum(grid, .3, spin="beta")
np.testing.assert_allclose(spin_alpha + spin_beta, r.spectrum(grid, .3), atol=1.e-9)
```

This minimal-basis example tests the projection and the ranks. For these
orbitals the oxygen 1s is MO 0 and the carbon 1s is MO 1. `ncvs=2`
retains both edges. Selecting only MO 1 keeps the oxygen 1s among
the correlated spectators. Freezing MO 0 removes its correlation and
defines a third model. Inspect orbital characters before selecting a
different system. Energies are $E_k(N-1)-E_0(N)$ in hartree.

The first carbon satellite in this example has four spatial doublets.
UHF includes both spin projections of these doublets and additional
configurations outside the spin-adapted space. The 12-root UHF group
and four-root spatial group give the same two AO Dyson residues and
total weight $1.27568\times10^{-5}$. The distribution of this weight
over individual degenerate eigenvectors is arbitrary. The default
`max_roots=11` for a three-root request is insufficient for this UHF
case. The rank check reports 14 instead of 11 and rejects that window.
Raising the cap to 16 allows completion in a single retry.

## Model and configuration counts

Supply either `ncvs=k` or `core_orbitals`, with **zero-based original
indices before freezing**. Every selected MO must be occupied, active
and unique within its spin. UHF requires a nonempty list per spin.
With neither selector the solver uses the full valence calculation.
Core selection is restricted to the IP sector.

The default retains every configuration with at least one selected
hole and correlates the selected core orbitals. See
[de Moura and Sokolov, §§2.2–3, Fig. 2](https://arxiv.org/pdf/2112.00505#page=3).
Two independent switches explore changes to this approximation.

| Option | Effect |
|---|---|
| `include_double_core=False` | Require exactly one selected hole in each 2h1p configuration. |
| `correlate_core=False` | Exclude the selected holes from perturbative ground amplitudes. The Hamiltonian coupling to them and the external Dyson indices remain active. |

These defaults differ from [neutral CVS excitation](M3_ADC_EE.md).
`frozen` removes other occupied or virtual orbitals altogether.
`auxbasis` selects the correlation fit independently of the SCF fit.

Let $i,j$ be the active occupied counts, $a,b$ the active virtual counts,
and $c,d$ the selected counts in alpha and beta. Write $h=1$ when
two selected holes are allowed and $h=0$ otherwise. The numbers of
retained hole pairs in UHF are

```math
A=c(i-c)+h\binom{c}{2},\qquad B=d(j-d)+h\binom{d}{2},
\qquad C=c(j-d)+d(i-c)+hcd .
```

The two physical dimensions are $c+aA+bC$ and $d+bB+aC$. In RHF the
dimension is $c+a[2c(i-c)+hc^2]$ with spatial counts. The implementation
compares these sizes to the explicit row selections. `configuration_indices`
holds the permitted rows in the **full active** vector layout.
The published eigenvectors `U` are zero on omitted rows.

In orthonormal coordinates let $Q$ embed the retained configurations.
Diagonalize $Q^T M Q$, restore $Qy$ for the transition moment, and
check the residual in the projected space. The spatial implementation
includes the restricted $2I-P_{ij}$ metric in this transformation.
UHF uses the original order of antisymmetrically packed pairs, with
no change of sign when nonconsecutive holes are selected. The independent
Schur calculation enumerates hole pairs directly and compares the two
spin ranks as well as their sum. See the [window and Dyson moment
conventions](M3_ADC_CHARGED.md#solving-and-checking-the-window).

`one_hole_weights()` gives squared 1h coefficients by selected orbital
and root, or a pair of arrays in UHF. These coefficients diagnose
wavefunction character. The Lorentzian envelope `spectrum(grid_ev,
fwhm_ev)` uses the full ISR pole strengths. On UHF, `spin="alpha"`
or `spin="beta"` selects the removed spin. The infinite-range area is
the pole sum in that channel. Only poles in the completed window
contribute. The sudden-approximation envelope omits continuum matrix
elements and instrumental response.

## Ion gradients and tracking

Use [RHF](M3_RADC_GRAD.md) or [UHF](M3_UADC_GRAD.md) analytic
derivatives with a higher buffer root for an isolated state.
`reference="solver"` matches the ground amplitudes.
`reference="all-active"` restores the excluded core pairs in the MP2
reference alone, keeping explicitly frozen orbitals excluded. Only
the initial and final total energy surfaces shift. The vertical
ionization energy and its gradient are unchanged.

The [ion scanner](M3_ADC_ION_VIBRATION.md) accepts the same explicit
selections and two switches on both backends. It follows an isolated
root in a fixed window. In the following small NH₂ projection test the
selected valence holes have intentionally unequal spin lists.

```python
from pyscf import gto, scf
from electrolites.adc_ion_vibration import Scanner

mol = gto.M(atom="N 0 0 0; H 0 .76 -.5; H .1 -.8 -.45",
            basis="sto-3g", spin=1, verbose=0)
scan = Scanner(scf.UHF(mol), "cvs-ip", nroots=3, backend="cpu",
               frozen=((0, 6), (0, 1)), core_orbitals=((1, 3), (3,)),
               correlate_core=False, include_double_core=False,
               min_weight=.15, verify_count=True)
energy, gradient = scan(mol)
print(scan.result.channel, scan.result.response.omega)
```

Changing a selection or a switch requires a new scanner. A weak satellite
can have almost the same normalized Dyson overlap as a main line.
The scanner rejects ambiguous assignments. Choose a physically justified
weight floor when tracking a main line and inspect the discarded states.

## Independent controls

```bash
python -m benchmarks.adc_cvs_ip_window --tiny
python -m benchmarks.adc_cvs_ip_window --prefix
python -m benchmarks.adc_cvs_ip_window --derivatives
python -m benchmarks.adc_cvs_ip_window --cfour /path/to/basis-pages
```

Add `--gpu` to each command to use CUDA. The
[controls](../benchmarks/adc_cvs_ip_window.py) include the following
independent constructions.

- Explicit spin-orbital secular and transition matrices from conventional
  or independently fitted AO integrals. A spin-raising null space selects
  spatial doublets for RHF. The 16 water and NH₂ cases cover 356 roots,
  all four switch combinations, nonprefix selections, frozen virtuals
  and different SCF and correlation fits.
- Native PySCF cc/cv/vc packing for 336 roots across water, NH₂,
  triplet CH₂ and CO. The repeated water pair is obtained by a generalized
  symmetric diagonalization of the native PySCF matrix with its own
  physical metric.
- A four-point directional difference at a step of 0.0002 bohr,
  independently reoptimizing HF and diagonalizing the spin determinants
  at each displaced geometry. The 16 cases check the masked or full
  reference, vertical IP and final total gradient separately.

Maximum absolute differences from those references were as follows.
The energy and derivative comparisons include both spin channels.

| Quantity | CPU | A100 |
|---|---:|---:|
| Determinant energies, Eh | 4.00e−15 | 1.05e−14 |
| Determinant group pole strengths | 2.83e−14 | 2.98e−14 |
| Native packed energies, Eh | 6.04e−14 | 4.62e−14 |
| Native packed group pole strengths | 1.63e−13 | 4.37e−13 |
| Directional derivative of the vertical IP, Eh/bohr | 2.75e−9 | 2.74e−9 |
| Directional derivative of the ionic total energy, Eh/bohr | 2.94e−9 | 2.93e−9 |

The optional K-edge calculation compares against
[de Moura and Sokolov, Table 1](https://arxiv.org/pdf/2112.00505#page=6)
([journal article](https://doi.org/10.1039/D1CP05476G)), using
[Liu et al., Table S1](https://doi.org/10.1021/acs.jctc.8b01160.s001)
geometries in bohr and spin-free X2C one-electron SCF. Use the local
[CFOUR basis pages](M1_UADC_CVS.md) for cc-pCVTZ-X2C on the heavy atoms
and cc-pVTZ-X2C on H. The charged calculation uses conventional integrals,
the default correlated-core model and a prefix count. These are vertical
energies. The analytic gradient controls above use nonrelativistic HF.
The table below reports both CPU and A100 results to the digits shown.
A shared-device run was initially stopped at a transient 36 GiB. The
[tiled Hermite implementation](M1_ERI_HERMITE.md) reduced the largest
per-process sample to 1036 MiB. Across the four edges the unrestricted
device results agreed with the CPU spatial roots to 2.85e−14 Eh and
with their summed weights to 3.47e−14. The corresponding residue matrices
agreed to 9.25e−14.

| K edge | `ncvs` | Published SR-ADC(2), eV | Computed, eV | Spin-summed weight |
|---|---:|---:|---:|---:|
| HF, F | 1 | 691.99 | 691.991312 | 1.563388 |
| H₂O, O | 1 | 538.68 | 538.684088 | 1.545133 |
| CO, O | 1 | 540.95 | 540.949731 | 1.513193 |
| CO, C | 2 | 298.58 | 298.575055 | 1.648784 |

[ORCA 7 §5.5.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
limits its ADC2 module to closed-shell calculations and excludes core
targeting. The CVS-IP and UHF results here are independent extensions.
