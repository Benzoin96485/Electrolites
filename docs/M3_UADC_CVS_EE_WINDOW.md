# Checked spin-conserving UHF core excitations

Use [`adc_ee.solve`](M3_ADC_EE.md) with a UHF reference for a neutral
core spectrum with an independent count of the excitation energies.
It accepts different alpha and beta core selections. CPU and CUDA
produce the same public eigenvector layout and spin transition blocks.
Use [CVS-EE vibrations](M3_ADC_CVS_VIBRATION.md) to follow such a
window and differentiate its energies and transition strengths.
This example computes the first four nitrogen K-edge poles of NH₂.

```python
from pyscf import gto, scf
from pyscf.data.nist import HARTREE2EV
from electrolites import adc_ee, adc_configurations, adc_ops

mol = gto.M(atom="N 0 0 0; H 0 .76 -.5; H .1 -.8 -.45",
            basis="cc-pvdz", spin=1, verbose=0)
mf = scf.UHF(mol).run(conv_tol=1.e-12)
a = adc_ee.solve(mf, 4, ncvs=1, auxbasis="cc-pvdz-ri")
print(a.E * HARTREE2EV, a.P)
print(a.dimension, a.window_sizes, a.next_energy)
print(a.rank_check["observed"])
alpha, beta = a.single_weights()
print(alpha.sum(axis=0), beta.sum(axis=0))
print(adc_configurations.analyze(a, (0,))[0].channels)
lines = adc_ops.analyze(a, multipoles=False)
```

| Integral choice for ADC | 1, eV | 2, eV | 3, eV | 4, eV |
|---|---:|---:|---:|---:|
| Conventional | 397.732875 | 406.664523 | 407.675973 | 408.276891 |
| cc-pVDZ-RI | 397.732751 | 406.659267 | 407.665651 | 408.272903 |

These are numerical controls for a fixed geometry and basis. They do
not estimate the error relative to a measured edge. The ground and
excited states preserve spin projection. The UHF calculation can have
[spin contamination in both states](https://arxiv.org/pdf/2403.06241#page=3).
Use [`uadc_spin.analyze`](M3_UADC_SPIN.md) to obtain spin-square
matrices and their invariant principal values in a complete window.
For pure singlets or triplets at a closed-shell reference use the
[restricted CVS windows](M3_ADC_CVS_SOC.md).

## Basis and controls

- `ncvs=k` selects occupied orbitals 0 through $k-1$ in **each** spin.
  Alternatively pass `core_orbitals=((0, 2), (1,))`. Both lists must
  be nonempty, with distinct occupied indices in the original SCF
  order. A count and explicit lists are mutually exclusive.
- `frozen` is a common count or two lists of original occupied or
  virtual indices. A selected core cannot be frozen. Each spin needs
  active occupied and virtual orbitals. Label continuity along a
  geometry scan is the caller's responsibility. [Tracking](M3_UADC_TRACKING.md)
  checks the overlap of the physical core spaces.
- By default `correlate_core=False` omits the selected holes from the
  reference amplitudes. `include_double_core=False` retains exactly one
  selected hole per excitation. These switches are independent. Enabling
  both with every active hole selected recovers the full neutral
  spin-conserving valence calculation. The [CVS analysis of Herbst and
  Fransson](https://arxiv.org/pdf/2005.05848#page=2) discusses the
  influence of single and double core excitations. The two controls
  here specify the precise projected model being solved.
- The [GPU XAS interface](M1_UADC_XAS.md) uses the same active ordering
  and physical projection. For a checked window, pass `gpu=True` to
  `adc_ee.solve`. Use `auxbasis` to choose the ADC fit independently
  of the UHF fit. PySCF and CUDA retain their working arrays. The
  public `E`, `P`, `U`, `X` and per-hole single weights are host arrays.

With active occupied counts $i,j$, virtual counts $a,b$, selected
counts $c,d$ and $h$ equal to one when double-core holes are allowed,
the numbers of retained hole pairs are

$$
 A=c(i-c)+h\binom c2,\qquad
 B=d(j-d)+h\binom d2,\qquad
 C=c(j-d)+d(i-c)+hcd .
$$

The dimension is $ca+db+A\binom a2+Cab+B\binom b2$. The NH₂ example
has 3,953 configurations. The two singles blocks precede the like-spin,
mixed-spin and other like-spin doubles blocks in alpha, alpha-beta,
beta order. Both like-spin pairs use lower-triangle packing. For
each operation we embed a trial column at `configuration_indices`,
apply the full ADC matrix, then gather just the retained rows. The
projected residual is measured in this same subspace. Published
vectors have zero omitted rows. [Configuration analysis](M3_ADC_CONFIGURATIONS.md)
also reports signed single-state amplitudes and projector weights for
complete multiplets.

## Roots and consumers

Both backends support automatic selection of dense or iterative
diagonalization, [CIS-guided Davidson](M3_ADC_CIS_UPDATE.md),
[block Lanczos](M3_ADC_LANCZOS.md) and [sequential locking](M3_ADC_ROOTWISE.md).
Each attempt solves for up to two extra roots, limited by the physical
dimension. [CIS targeting](M3_ADC_CIS_HOMING.md) uses the selected
alpha singles followed by the selected beta singles. The omitted-weight
bound uses the projected physical dimension, including dark doubles.

The [Schur count](M1_UADC_COUNT.md) checks cumulative ranks on both
sides of each resolved group. It uses the two core masks, the two
hole-pair policies and the fitted or conventional integrals of the
actual calculation. A missed root or a truncated group triggers a larger
window up to `max_roots`. The accepted prefix includes all members of
the last requested group. `window_sizes` records each attempt. The
reported `next_energy` is the next computed Ritz value. Rank checks
certify the returned prefix at the chosen margin. With
`verify_count=False` the requested size is returned without this
certificate. A later direct `kernel` call clears the previous audit.

For [gradients](M3_UADC_GRAD.md) a checked neutral core calculation
can use the first guard as a buffer, even with one reported root. The
last upper count bound must cover `degeneracy_tol`. Otherwise include
a higher root explicitly. The derivative still checks the projected
residual and spin amplitudes.

To compute [valence-to-core transitions](M3_ADC_CORE_VALENCE.md) or
[resonant RIXS](M3_ADC_RIXS.md), keep `correlate_core=False`, freeze
the selected core holes in the separate valence calculation, and
preserve the same reference, spectator and virtual masks, integral
choice and backend. For a common damping width the
[full CVS resolvent](M3_UADC_CVS_RESOLVENT.md) can instead include
all intermediate poles.

## ORCA 7.0.0 reference dispatch

The [ORCA 7 manual, §5.5.4.2](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
limits the ADC2 module to closed shells and describes no targeted
core selector. The [eight dispatch controls](../benchmarks/data/uadc_cvs_ee_window_orca7.json)
request four ordinary ADC2 roots in cc-pVDZ with cc-pVDZ/C and TightSCF.

| Input | SCF reference | Decks | ADC roots per deck |
|---|---|---:|---:|
| NH₂ doublet and CH₂ triplet, automatic or explicit UHF | UHF | 4 | 0 |
| NH₂⁻ and CH₂ singlets, explicit UHF | UHF | 2 | 0 |
| Same singlets, explicit RHF | RHF | 2 | 4 |

All eight processes exited with status zero and a normal termination
marker. All six UHF runs disabled `UseCISUpdate` and printed a converged
coupled-cluster iteration and a total energy labeled MDCI(SD). There
was no ADC header, root or result table. Only the two RHF runs gave
ADC excitation energies. The archive excludes every UHF ground-state
scalar from the excitation data. These decks establish the dispatch
observed in this version. The local spin-conserving CVS implementation
is an extension, validated independently below.

## Numerical controls

```sh
python -m benchmarks.uadc_cvs_ee_window_orca --audit
python -m benchmarks.uadc_cvs_ee_window_orca --run NEW_DIRECTORY --orca /path/to/orca
python -m benchmarks.uadc_cvs_ee_window_orca --read NEW_DIRECTORY --save new.json
python -m benchmarks.uadc_cvs_ee_window --tiny
python -m benchmarks.uadc_cvs_ee_window --adcc
python -m benchmarks.uadc_cvs_ee_window --closed
python -m benchmarks.uadc_cvs_ee_window --homing
python -m benchmarks.uadc_cvs_ee_window --gradient
python -m benchmarks.uadc_cvs_ee_window --mixed
```

Append `--gpu` to any of the final six commands for CUDA. The default
external control uses [adcc 0.17.0's CVS matrix](https://github.com/adc-connect/adcc/blob/v0.17.0/adcc/adc_pp/matrix.py#L297-L314)
and [transition operator](https://github.com/adc-connect/adcc/blob/v0.17.0/adcc/adc_pp/transition_dm.py#L56-L75).
It compares the first four of five roots at identical UHF orbitals
for NH₂ in STO-3G and cc-pVDZ and CH₂ in STO-3G. Each runs with
conventional ERIs and a separate AO fit passed to the adcc provider.
The comparison fits a single orthogonal rotation per spectral group
using both spin blocks of the AO transition matrices.

The host controls also run the six external cases with
`--solver davidson`, `--solver lanczos`, `--solver rootwise` and
`adc_ee.Rootwise(method="lanczos")` passed to the Python function
`benchmarks.uadc_cvs_ee_window.external`. Across all five solution
paths the maximum errors are 8.89e−14 Eh in excitation energy,
6.69e−12 in oscillator strength and 4.35e−10 in a spin transition
matrix element.

Four additional limits exercise different parts of the projection.

1. A spherical helium control has one 1s orbital, a p shell and no
   spectator holes. With double-core holes omitted and no reference
   correlation, the six-dimensional singles block has three dark
   triplet levels at $\epsilon_p-\epsilon_s-(ss|pp)$ and three singlet
   levels higher by $2(sp|sp)$. Asking for one root requires attempts
   of sizes 1 and 3. The unverified call reports a cut group. A maximum
   of two roots cannot pass. A separate NH₂ test deliberately drops a
   converged low root to exercise recovery of an interior omission.
2. The four lowest closed-shell water poles agree with the sorted
   union of singlet and triplet roots. Selecting all active holes with
   both switches enabled also recovers the unprojected UHF spectrum
   and the same low-energy projector. The tracking tests permute MOs
   and change their phases independently for the two spins.
3. For an asymmetric choice of holes, an independent AO TDA matrix
   and a full enumeration of assignments verify the CIS overlap
   scores, the upper bounds on unseen weights and the optimal match.
   A separate test reoptimizes UHF after a nuclear displacement,
   an electric field and a spin-dependent AO perturbation. The eight
   determinant controls agree with the CPU derivatives to 1.10e−8
   in the tested directions.
4. In eight mixed valence/core runs, 48 pairs of states give ordered
   transition moments and emission residues from explicit determinants.
   The checks contract all core poles with complex polarization vectors.
   Each final state has a single sign across poles, spins, polarizations
   and frequencies. The comparison includes the elastic line and uses
   both SI constants conventions described in [RIXS](M3_ADC_RIXS.md).

Largest absolute differences in the default solver controls on CPU
and NVIDIA A100 (CUDA) are shown below. Each entry compares with its
own reference. The response tensor uses a common sign per final state.

| Reference and observable | CPU | CUDA |
|---|---:|---:|
| 836 determinant roots, energy (Eh) | 6.76e−14 | 1.39e−13 |
| Same roots, signed coefficient | 5.90e−12 | 8.26e−12 |
| Same roots, AO transition density element | 3.46e−13 | 5.21e−13 |
| Six adcc controls, energy (Eh) | 6.04e−14 | 3.98e−13 |
| Six adcc controls, spin transition density element | 4.35e−10 | 2.97e−10 |
| Eight reoptimized controls, nuclear derivative (Eh/bohr) | 6.61e−9 | 6.52e−9 |
| Eight mixed RIXS controls, tensor element (a.u.) | 2.08e−11 | 8.01e−11 |
