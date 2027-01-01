# Resonant EE-ADC(2) RIXS with spin-orbit state interaction

[`adc_soc_rixs`](../electrolites/adc_soc_rixs.py) connects a neutral
CVS intermediate window to a valence window with the electric dipole
operator. Each contains singlets and all three magnetic components
of every triplet. Spin-orbit coupling (SOC) in the intermediate states
can open scattering into triplet final states even when the initial
state is a pure singlet. This mechanism is discussed for L edges by
[Ament et al., p. 46](https://arxiv.org/pdf/1009.3630#page=46).

## A spin-flip line in Ar

In this small parity test the only active occupied orbitals are 2p
and 3s. The lowest virtual orbital is s-like. Its MO index and the
frozen list below apply specifically to this basis and atom. Requesting
one core root per spin expands to the complete threefold 2p shell.
The widths are illustrative full widths at half maximum in eV.

```python
import numpy as np
from pyscf import gto, scf
from pyscf.data.nist import HARTREE2EV
from electrolites import adc_rixs, adc_soc_rixs

mol = gto.M(atom='Ar 0 0 0', basis='6-31g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=2.e-10)
result = adc_soc_rixs.run(
    mf, nvalence=1, ncore=1, core_orbitals=(2, 3, 4),
    frozen=(0, 1, 6, 7, 8, 10, 11, 12), somf_device='cpu')
bright = [g[0] for g in result['core_groups']
          if np.linalg.norm(result['absorption'][list(g)]) > 1.e-7]
incident = result['core_energy'][bright]*HARTREE2EV
print(incident)
tensor = adc_rixs.amplitudes(result, incident, gamma_ev=.4)['tensor']
print((abs(tensor[:, :, 1, 0])**2).sum(axis=1))
scan = adc_rixs.spectrum(
    result, incident, np.linspace(38., 44., 301), gamma_ev=.4, fwhm_ev=.2,
    polarization=([1., 0., 0.], [0., 1., 0.]))
print(scan['total'].max(axis=1), scan['units'])
```

The two bright poles are at 261.24420 and 263.16147 eV. For this
space, both give a summed squared $yx$ scattering amplitude of
0.02086541 in atomic units. The two map maxima differ
($9.78882\times10^{-7}$ and $1.01186\times10^{-6}$ in
$a_0^2/(\mathrm{sr}\,\mathrm{eV})$) because photon phase space
changes with incident energy. The restricted orbital space and
small basis make this a symmetry control. See
[the Ar absorption study](M3_ADC_CVS_SOC.md) for basis dependence.

## Building and reusing the windows

Use canonical real closed-shell RHF orbitals and the same ADC
correlation fit for all four solves. `frozen` takes the common
spectators and virtual exclusions, in the original spatial MO
numbering. Select the additional core orbitals with `ncvs` for a
prefix or `core_orbitals` for explicit indices. The two sets must be
disjoint, leaving occupied and virtual orbitals for valence excitations.

* `nvalence` and `ncore` request the numbers of spatial singlet roots.
  `valence_triplets` and `core_triplets` default to those counts
  independently. [`adc_ee.solve`](../electrolites/adc_ee.py) counts
  roots by default and expands cut spatial groups. Check convergence
  with respect to all four windows. `verify_count=False` disables
  the rank audit. A detected incomplete group is still rejected.
* Valence solves freeze the union of the common exclusions and the
  selected core orbitals. CVS solves freeze the common exclusions
  and impose `correlate_core=False`. This gives the same MP2
  reference. `include_double_core=True` also admits CVS doubles
  with two holes in the selection. Every selected core excitation
  must lie above the entire valence window, including after SOC.
* For four previously computed solutions use
  `adc_soc_rixs.transitions(valence_s, valence_t, core_s, core_t)`.
  Call `data.mix(...)` repeatedly to change the operator or
  `data.interact(z)` to supply three real antisymmetric AO matrices
  in hartree, including the relativistic prefactor. The operator
  applied is $i\,\mathbf z\cdot\mathbf s$. For a single calculation
  `adc_soc_rixs.analyze` takes the same four arguments and mixes
  immediately.
* The spin pairs pass [the ordered SOC checks](M3_ADC_SOC.md).
  The two cross-window pairs pass [the common-space checks](M3_ADC_CORE_VALENCE.md)
  for identical orbitals up to real signs, frozen masks, MP amplitudes,
  fits, and backends. The HF and MP2 energy contributions and restored
  AO reference densities must agree.

`method='exact'` uses all centres in the Breit–Pauli molecular
spin-orbit mean-field operator. A single density enters both blocks.
Use `mean_field='scf'` (default), `'mp2'` or `'average'`. The average
includes the reference once and each spatial excited parent once.
For `method='1e'` use the default mean-field argument. The separate
SOMF fits `'ri'`, `'ri1x'` and `'rijk'` follow
[the same integral policy](M3_ADC_SOC.md#operator-and-spin-conventions).
`'rijk'` needs an exchange-capable `somf_auxbasis`. The ADC fit
`auxbasis` is independent of the SOMF fit and any HF fit.

`gpu=True` selects device ADC and ISR contractions. The GPU SOMF
path supports exact two-electron terms, including exact exchange
for `'ri'`. Nuclear integrals, auxiliary fits, the two reduced
Hermitian eigensolves and the rectangular dipole rotation use the
host. The complex paths and spectral map use `device='auto'` by
default, following the ADC backend, with host results.

## Projection and the common energy zero

Let $P_v$ contain the reference and selected valence parents, and
$P_c$ contain only the excited CVS parents. The two Hamiltonians
are

$$
 H_b=\operatorname{diag}(\omega_b)+\lambda P_b H_{\rm SO}P_b,
 \qquad H_b U_b=U_b E_b,\qquad b\in\{v,c\}.
$$

The spin-free excitation energies $\omega_b$ share one MP2 zero.
Only $\omega_v$ includes a zero for the reference. The intermediate
projection omits the reference **before diagonalization**. This
finite model neglects $P_v H_{\rm SO}P_c$ and all states outside
the selected windows. The [CVS absorption calculation](M3_ADC_CVS_SOC.md)
has a different projection because it mixes the reference directly
with the core states. Subtracting the two separately computed
absorption ground energies would change the RIXS denominators.

`soc_scale` is $\lambda$, a nonnegative multiplier with default 1.
`reference_energy` is the common HF plus MP2 energy in hartree.
`valence_hamiltonian`, `core_hamiltonian` and the corresponding
`*_spin_free` and `*_levels` arrays retain its zero. The lowest mixed valence state must be
unique. Its eigenvalue $e_0$ is `ground_shift`. Both `core_energy`
and `valence_energy` use this same shift,

$$
 \Delta_c=E_c-e_0,\qquad \Delta_f=E_{v,f}-e_0,\quad f>0.
$$

Energies are in hartree. `*_groups` are zero-based tuples indexing
the corresponding excitation array. Adjacent gaps within
`degeneracy_tol` (default $10^{-8}$ hartree) form one group with
its centroid energy repeated. `*_triplet_weight` gives the trace
of the triplet projector on that group divided by group size,
repeated for each member. These quantities are invariant under
unitary changes of basis inside a group. Individual mixed columns
depend on the eigensolver's choice of phases and degenerate basis.

## From spin-free densities to a coherent amplitude

The rows of `data.dipoles[xyz, v, c]` follow `valence_labels`
and the columns follow `core_labels`. Each label is a local
$(\text{spatial parent},S,M)$ triple. Triplet components are ordered
$+1,0,-1$. For each Cartesian component the scalar operator has
the rectangular form

$$
 D=\begin{pmatrix}
 D_{0S} & 0 \\
 D_{SS} & 0 \\
 0 & D_{TT}\otimes I_3
 \end{pmatrix},\qquad
 B=U_v^\dagger D U_c .
$$

Both spin-conserving paths use the [selected-hole contraction](M3_ADC_RIXS.md#selected-hole-contraction)
in the same orbital and parent frames as the SOC matrices.
$D_{TT}$ comes from the projected $M=0$ triplets. The reference
row and the full set of valence rows all participate in the
rotation. In particular `absorption[c, xyz]` is $B_{0c}^*$ and
`emission[f, c, xyz]` is $B_{f+1,c}$ for a zero-based final
excitation index. The conjugation is essential for complex
intermediate states.

[`adc_rixs.amplitudes`](../electrolites/adc_rixs.py) evaluates the
resonant term of [Faber and Coriani, Eq. 1](https://backend.orbit.dtu.dk/ws/portalfiles/portal/163229397/rixs_Faber_Coriani.pdf#page=4).
In atomic units,

$$
 A^f_{\rho\lambda}(x)=
 \sum_c \frac{B^\rho_{fc}(B^\lambda_{0c})^*}
 {\Delta_c-x-i\Gamma_c/2}.
$$

Here $f=0$ denotes the elastic channel, requested with
`elastic=True` and returned as `final = -1`. Both the incident
grid and widths are passed in eV. A fixed polarization channel is
$\epsilon_{\rm out}^\dagger A^f\epsilon_{\rm in}$. Sum amplitudes
within each degenerate intermediate group and sum intensities over
unresolved final states. Widths must be constant within a group.
`adc_rixs.spectrum` returns coherent, direct and interference maps
with the external photon factor $x{x'}^3/c^4$ and a normalized
Lorentzian per eV. See [Dick, Eqs. 82–83](https://arxiv.org/pdf/2204.05309#page=12)
and [the polarization and unit conventions](M3_ADC_RIXS.md#photon-cross-sections).

The approximation is a resonant E1 sum over finite neutral
EE-ADC(2) windows. It omits antiresonant terms, propagation outside
those windows, explicit two-electron SOC beyond the mean field,
open-shell references, nuclear motion and a lifetime model.
`soc_scale=0` recovers the spin-free singlet scattering map and
dark triplet channels.

## Independent controls

[The benchmark](../benchmarks/adc_soc_rixs.py) has four modes.
Append `--gpu` to each command for the device calculation.

```sh
python -m benchmarks.adc_soc_rixs
python -m benchmarks.adc_soc_rixs --adcc
python -m benchmarks.adc_soc_rixs --argon
python -m benchmarks.adc_soc_rixs --molecule
```

* The first mode builds the dense ADC Hamiltonian and explicit
  intermediate-state corrections on occupation bit strings, with
  the same core-frozen MP amplitudes for both sectors. It separately
  diagonalizes the zero-hole and CVS subspaces. Spin ladders give
  every magnetic component. The only spatial frame alignment is by
  ground transition densities at $M=0$. Explicit Pauli matrices and
  all-centre four-index integrals give independent SOC blocks. Cases
  include water with an O 1s selection, water with two selected
  orbitals, frozen spectators and double core holes, and Ar.
* `--adcc` uses adcc 0.17 to solve the valence and CVS singlets,
  triplets and independent $M=-1$ spin-flip sectors. The
  [common-space transfer](../benchmarks/adc_core_valence.py)
  uses adcc vectors and MP data. Native transition densities and
  `state2state_transition_dm` provide the signed dipoles and spin
  blocks. Explicit spin-one matrices recouple the latter. The
  benchmark assembles the projected SOC matrices and RIXS response
  independently from these data. Each fitted control uses a dense
  four-index interaction reconstructed from independent three-centre
  integrals. No native adcc SOC-RIXS driver is assumed.
* Both checks solve
  $(H_c-e_0-x-i\Gamma/2)X_\lambda=D_\lambda^\dagger u_0$
  directly. They compare $D_\rho X_\lambda$ with the entire
  complex output tensor rotated back to the valence parent frame,
  including elastic scattering. A separate comparison projects out
  the elastic channel and uses the inelastic peak for normalization.
  Only one common phase is fixed by
  $u_0$ across all grid points, final states and Cartesian pairs.
  A second linear solve in the valence manifold generates the
  spectrum from the negative imaginary part of the final resolvent.
  This tests both energy zeros, complex analyzer conjugation and
  broadening without using the spectral expansion. See
  [Lee, Zhai and Chan, Eqs. 9–15](https://arxiv.org/pdf/2305.08184#page=4)
  for the two correction vectors and shared $E_0$. Their first
  resolvent differs in overall sign from the amplitude convention
  above. The comparison here uses the ADC projection and the photon
  normalization of `adc_rixs`.
* `--argon` switches the available valence hole between 3s and
  3p. The odd $3p^{-1}s$ final manifold is forbidden by two E1
  operators acting on an even ground state. The even $3s^{-1}s$
  singlet gives an isotropic tensor. The triplet tensor is
  antisymmetric and vanishes at zero SOC. With SOC the core groups
  have multiplicities 5, 3, 1 and 3. Only the two $J=1$ groups
  are bright. Their spin-flip residues cancel when the denominators
  are made equal.

[CPU tests](../tests/test_adc_soc_rixs.py) also rotate the real
parent spaces and complex mixed eigenspaces, enforce equal widths
and exercise independent root counts and density fits. They rotate
and reflect water with its complex polarization analyzer while
varying MO signs independently in all four solves. An artificial
100-fold SOC stress test in water shifts the initial level by
about $-0.00260$ hartree and checks the full complex response.
[GPU tests](../tests/test_adc_soc_rixs_gpu.py) compare Cartesian
coherences after tracing over degenerate final components and guard
against CPU fallback in the ADC solves and exact SOMF contraction.

## Sulfur 2p window study

`--molecule` uses the [same H₂S geometry and orbital selection](M3_ADC_CVS_SOC.md)
as the neutral absorption study. Keep four valence roots per spin
and enlarge the core window from three to six to nine spatial roots
per spin. The RHF reference uses cc-pVDZ, the ADC correlation fit
uses cc-pVDZ-RI and the two blocks use the same HF-density SOMF.
No energy shift is fitted. The illustrative intermediate and final
full widths are 0.4 and 0.2 eV.

The unpolarized map sums over emitted directions and polarizations
and averages over molecular orientations. It excludes the elastic
channel. The scan covers 167–172 eV incident energy and 4–15 eV loss,
both in 0.05 eV steps. `scan_area` and `interference_area` integrate
the corresponding loss profiles at 168.9 eV by the trapezoid rule.
For every scan, `--save-maps DIR` optionally writes the grids,
widths, total, direct and interference arrays to a NumPy archive.
File names distinguish the backend, number of core roots and SOC
setting.

`triplet_fraction` is a diagnostic for the same incident energy.
Weight the unbroadened final-state intensities, including their
emitted-energy cubed factors, by the mean triplet weights within
each final group and divide by the total unbroadened intensity.
This diagnostic covers all selected final states and depends on the
choice of spin-free projector. The observable is the coherent map.

The CPU results below give the lowest intermediate energy in eV
and the two integrated areas in $a_0^2$. The triplet column reports
the diagnostic above. Each root count applies separately to the
singlet and triplet parents.

| Core roots | SOC scale | Lowest pole | Total area | Interference area | Triplet fraction |
|---:|---:|---:|---:|---:|---:|
| 3 | 0 | 169.033619 | 1.76010e−8 | −1.09013e−10 | 0 |
| 6 | 0 | 169.033619 | 4.18301e−8 | −3.71901e−9 | 0 |
| 9 | 0 | 169.033619 | 4.18293e−8 | −3.72058e−9 | 0 |
| 3 | 1 | 168.732950 | 7.50552e−8 | −1.03929e−8 | 0.519582 |
| 6 | 1 | 168.724605 | 1.30797e−7 | +1.56992e−9 | 0.369546 |
| 9 | 1 | 168.724602 | 1.30694e−7 | +1.64534e−9 | 0.369043 |

With SOC, enlarging the core window from three to six shifts the
first pole by only 0.00834 eV, yet the area grows by 74% and the
interference changes sign. The map maximum moves from (170.00, 8.30)
to (169.40, 10.45) eV in incident and loss coordinates. Going from
six to nine roots changes the area by 0.079% and leaves the peak
on the same grid point. The interference area still changes by 4.8%.
These comparisons probe the intermediate window at a fixed valence
cutoff, basis and lifetime. A converged first pole alone provides
little information about the accuracy of a scattering map.

## Numerical checks

Across the six pairs of CPU and A100 maps, the maximum absolute
difference over total, direct and interference divided by the peak
of the corresponding CPU total was below 1.56e−9. The SOC ground
shift was −0.00011459 eV in all three coupled calculations.

The independent controls gave the following maximum absolute
errors. Tensor and map errors are relative to the corresponding
reference peak. Each row covers both CPU and A100 calculations.

| Reference | Cases per backend | Spin-free energy (hartree) | Signed dipole (a.u.) | Complex tensor | Photon map |
|---|---:|---:|---:|---:|---:|
| Occupation determinants | 6 | 1.48e−13 | 4.62e−14 | 1.06e−12 | 7.01e−12 |
| adcc 0.17.0 | 4 | 5.05e−13 | 6.23e−11 | 3.46e−10 | 1.24e−9 |

The inelastic-only tensor obeyed the same bounds after separate
normalization. In Ar the odd-parity amplitude stayed below 1e−15
in atomic units. The sum of the triplet residues vanished to within
1e−17. Both tests retain an elastic amplitude above 0.1.
