# Neutral core–valence transitions with EE-ADC(2)

Use [`adc_ops.core_valence`](../electrolites/adc_ops.py) to predict
absorption by a prepared valence excitation, or electric-dipole
fluorescence from a prepared core excitation. Both states have the same
electron count as the HF reference. A typical emission line fills an
oxygen 1s hole from a valence orbital while retaining an excited
spectator electron. Select charged-hole XES or coherent scattering
models separately when the experiment prepares an ion or requires
interference between intermediate states. Here the initial populations
are incoherent. The result excludes ionization, ground-state decay,
Auger widths, orbital relaxation for a localized core hole and RIXS.
Use [`adc_rixs`](M3_ADC_RIXS.md) with the same two solvers for
coherent scattering through the selected core states.

For a prepared triplet on a closed-shell RHF reference use the
[matched triplet solvers](M3_RADC_TRIPLET_CVS.md). Both sides must
use the same spin sector. The triplet CPU solver also supplies
ground transition blocks, densities and derivatives.

## Water example

The O 1s orbital has original MO index 0. Freeze it in the valence solve
and select it in `core_states`. The two root lists each start at 0.
Thus `initial=0` means the **first excited valence state** for
absorption and the **first core-excited state** for emission.

```python
import numpy as np
from pyscf import gto, scf
from pyscf.adc import radc
from electrolites import adc_ops

mol = gto.M(atom='O 0 0 0; H 0 .757 .586; H 0 -.757 .586',
            basis='6-31+G*', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
a = radc.RADC(mf, frozen=[0])
a.compute_properties = True
a.method_type, a.approx_trans_moments = 'ee', False
a.conv_tol, a.tol_residual = 1.e-12, 1.e-7
a.max_cycle, a.max_space = 150, 80
a.kernel(nroots=4)
b = adc_ops.core_states(a, (0,), nroots=4)
x = adc_ops.core_valence(a, b, initial=0, return_density=True)
y = adc_ops.core_valence(a, b, initial=0, direction='emission')
print(x['final'], x['energy_ev'], x['f_length'])
print(y['final'], y['energy_ev'], y['rate_length_s'])
grid = np.linspace(510., 550., 4001)
rate = adc_ops.xes_spectrum(y, grid, fwhm_ev=.5)
np.testing.assert_allclose(rate.sum()*(grid[1]-grid[0]), y['rate_length_s'].sum())
```

On one GPU use `from electrolites import adc_gpu as radc` in place
of the PySCF ADC import. With a UHF reference use PySCF `uadc.UADC`
or Electrolites `uadc_gpu.UADC`, with e.g. `frozen=([0], [0])` and
`core_orbitals=((0,), (0,))`. Occupied orbitals must come first in
each spin channel. Select at least one occupied MO per channel. Both solvers support
conventional and density-fitted correlation. Apply `.density_fit(...)`
on the valence parent before its kernel. Use full EE moments. The
[reference restrictions](M3_ADC_OPS.md) for real, canonical RHF
singlets and spin-conserving UHF apply. UHF roots can have spin
contamination.

`core_states` uses the same backend and reference as the supplied
valence parent. On the CPU, `b.E` and `b.U` are the energy vector in
hartree and full active columns of a projected solve for mixed lines
and resonant scattering. For singlet and UHF roots an
[independent count](M3_ADC_CORE_WINDOW.md) checks the requested number
and the next group. If `b.truncated_multiplet` is true, increase
`nroots` before choosing the last root. This check covers the core
solve only. To check valence ranks as well, use
`a = adc_ee.solve(mf, 4, frozen=[0])` from
[`electrolites.adc_ee`](M3_ADC_EE.md) in the example.
On the GPU, `b` is a regular [restricted](M1_RADC_CVS.md) or
[unrestricted](M1_UADC_XAS.md) `CVSEE` solver. A compatible native GPU
solver constructed independently works as well. For RHF singlets
or triplets on either backend, [`adc_ee.solve`](M3_ADC_CVS_SOC.md)
also supplies a compatible core parent. Use the same spectators and
fit, keep the selected holes active and leave `correlate_core=False`.
For ground-state
absorption use [`analyze`](M3_ADC_OPS.md). For excited states within
one solve use [`transient`](M3_ADC_ESA.md).

## Line conventions

- For the two neutral excitation energies $E_v$ and $E_c$, the photon
  energy is $\omega=E_c-E_v>10^{-8}$ hartree in either direction.
  `energy` is in hartree and `energy_ev` in eV. `valence_energy` and
  `core_energy` keep both original root lists in hartree. Lines are
  sorted by photon energy. Use `initial` and `final` to recover labels.
- Set `valence_indices` and `core_indices` to limit the two lists.
  `initial='all'` emits their Cartesian product. A repeated eigenvalue
  on either side requires its entire group and `group_degenerate=True`.
  Consecutive roots within `degeneracy_tol` (default $10^{-8}$ hartree)
  form a group. Always request a buffer root above the last group of
  interest. Only known window cuts can be rejected. `initial_groups`
  and `final_groups` preserve the full labels, with the first member
  as representative. Lines use group-mean energies, averages over the
  initial group and sums over the final group. There is no averaging of
  signed amplitudes.
- For isolated levels, `return_density=True` adds host AO matrices
  `transition_density[line]` and `spin_transition_density[spin,line]`.
  The matrix convention is $\langle i|O|j\rangle=\mathrm{Tr}(O D_{ij})$
  with the **initial** root on the bra. Reversing direction transposes
  each spin block, preserves electric dipoles and reverses the real
  derivative moments. A change of eigenvector sign affects all signed
  moments of a line together.
- `f_length` and `f_velocity` are nonnegative isotropic magnitudes.
  `polarized` uses the corresponding tensors. For absorption,
  `multipoles=True` adds [ECD and higher moments](M3_ADC_OPS.md),
  and `semiclassical=True` adds full plane-wave strengths. Both
  default to false. Emission is limited to the electric dipole.
- The [Einstein relation for E1 lines](https://physics.nist.gov/Pubs/AtSpec/node17.html)
  gives $A_{cv}=2\alpha^3\omega^2 f_{cv}$ in atomic units, using
  the positive emission magnitude already averaged over the upper
  group. Equivalently $g_v f_{vc}=g_c f_{cv}$ for group sizes $g$.
  `rate_length_au` and `rate_velocity_au` use this formula.
  `rate_length_s` and `rate_velocity_s` multiply by $E_h/\hbar$ for
  rates in s⁻¹. These are partial line rates.
- `xes_spectrum` returns a Gaussian rate density in s⁻¹ eV⁻¹.
  For several initial groups pass normalized `populations` indexed
  by **all original core roots**, zero outside the selected initial
  groups and equal within a group. For a single group its total
  population defaults to one. `shift_ev` moves the Gaussian centers
  for plotting and leaves rates unchanged. `adc_ops.spectrum` instead
  broadens the dimensionless strength magnitudes.

## Matched projections

[List et al., supporting information S1–S2, Eq. 8](https://www.rsc.org/suppdata/d0/sc/d0sc00840k/d0sc00840k1.pdf#page=3)
embed CVS amplitudes in a common ISR space. They discuss the small
overlap that can arise with unprojected valence states. Here both
projections are disjoint. We require the selected cores frozen in
valence and `correlate_core=False` in CVS. All other frozen orbitals,
active virtuals, geometry, orbital ordering, canonical energies and
correlation fit must agree. One may flip individual real MO signs.
Products of those signs transform each valence excitation and the
ground amplitudes into the CVS basis. The code verifies that the MP1
doubles and MP2 singles agree after insertion of zero core rows.
A separately optimized core-hole reference is incompatible.

If a configuration has $h$ selected holes, the valence projector keeps
$h=0$ and the CVS projector keeps $h=1$. Set `include_double_core=True`
to include $h=2$ as well. All particles retain their original order.
The signs of the two ordered roots give the signs of the mixed matrix
elements. In the common spin-orbital basis, the embedded vectors satisfy

$$
M_\lambda=P_\lambda M P_\lambda,\qquad
P_vP_c=0,\qquad
D_{ij,qp}=\mathbf{u}_i^\dagger\,\widetilde{(a_p^\dagger a_q)}\,
\mathbf{u}_j .
$$

Here $M$ uses frozen-core ground amplitudes. The operator is the
[second-order ISR operator](M3_ADC_ESA.md) with its order-specific
ground subtraction. The singles/singles, singles/doubles and
doubles/doubles blocks are retained through orders 2, 1 and 0
respectively, following [Schirmer and Trofimov, Eqs. 24–27 and
Appendix A](https://files.isu.ru/ru/about/others/lab_kvant_himii/docs/ISR.pdf#page=4).
This is strict ADC(2). Neither projection is relaxed against its
complement. Energies have no empirical shift.

The CPU [projection](../electrolites/_adc_core_valence.py) applies the
PySCF EE secular matrix with MP1 doubles embedded from the valence solve.
The mixed property operator also needs the embedded second-order
singles. It has no need for the four-virtual ladder of the
ground-to-excited transition amplitudes. The CPU core transform skips
this block. Restricted columns obey simultaneous pair symmetry and
the doubles metric $1-P_{ab}/2$. Unrestricted like-spin pairs retain
strictly lower triangular indices. The host solver uses orthonormal
projected coordinates, dense diagonalization through dimension 512
and restarted Davidson above that size. It checks the Gram matrix
to $10^{-8}$ and independently reapplies the projected action to
verify residuals below $10^{-9}$ hartree. The full unprojected
residual need not vanish.

In PySCF 2.13.0 a packed `ovvv` block can have equal first and last
dimensions when $n_o=n_v(n_v+1)/2$. In that case the standard
unpacker can expand the occupied axis. The [private host EE
matvec](../electrolites/_uadc_ee.py) binds an explicit last-axis
unpacker locally. A conventional external valence amplitude calculation
can independently encounter this ambiguity before `core_states` is
called, for example with six active beta holes and three alpha virtuals
in H₂O₂⁺/STO-3G. Use `adc_ee.solve(mf, 3, frozen=2)` for this valence
calculation. It binds the last-axis unpacker locally in the amplitude
equation. The fitted and CUDA paths use other integral layouts.

On CUDA, existing native CVS drivers build the full ground transition
moments as well. Core and valence vectors are matched in their storage
locations, host for restricted and device for unrestricted. The large
ISR contractions run on the GPU in float64. The host retains root
labels, optical outputs and any requested densities. Memory includes
the full active EE vectors even when CVS keeps very few configurations.

## Independent checks

The [benchmark](../benchmarks/adc_core_valence.py) runs on CPU without
a CUDA import using `--cpu-only`. Omit that option for both backends.
The optional `--adcc` and `--window` runs need adcc 0.17.0.

```sh
python -m benchmarks.adc_core_valence --cpu-only
python -m benchmarks.adc_core_valence
python -m benchmarks.adc_core_valence --adcc
python -m benchmarks.adc_core_valence --window
python -m pytest -q tests/test_adc_core_valence.py tests/test_adc_core_valence_gpu.py
```

1. The [determinant control](../benchmarks/uadc_xas.py) constructs a
   Slater–Condon matrix, counts core occupations on bit determinants,
   diagonalizes the two disjoint submatrices and explicitly retains
   triples in the ordered one-body operator. The restricted spin
   basis is the singlet null space of $S_+$. The test cases include
   neutral RHF and ionized UHF peroxide, fitted and conventional
   integrals and both choices of the double-core sector. Each
   transition preserves the reference electron count.
2. The external control uses adcc's `adc2` with frozen core, `cvs_adc2`
   and [`transfer_cvs_to_full`](https://github.com/adc-connect/adcc/blob/v0.17.0/adcc/projection.py).
   It inserts adcc's frozen-core MP amplitudes, MP density and valence
   vectors by matching its orbital labels, then calls its unmodified
   [state-to-state operator](https://github.com/adc-connect/adcc/blob/v0.17.0/adcc/adc_pp/state2state_transition_dm.py).
   This tests both independent solvers and the common-space operator.
   The mapping of valence and ground data is benchmark code. The adcc
   comparison uses a contiguous core prefix and excludes double-core
   configurations. Peroxide uses one orbital in each UHF channel and
   two in RHF. Water uses only the oxygen 1s orbital.
3. Separate tests check spin traces, independent orbital signs, frozen
   virtuals, asymmetric core selection, real-space integrals of the
   current, reverse densities, SI Einstein rates and population-weighted
   spectra. Rotating the two LiH $\Pi$ manifolds independently leaves
   the strengths invariant. A partial group on either side is rejected.
4. With the residual interaction set to zero at fixed water orbitals,
   a $4\to5$ singlet connects to $0\to5$ by a single orbital product.
   The ordered spin sum equals $-\mathbf{C}_4\mathbf{C}_0^T$ up to
   state signs, with half from each spin. The transition to $0\to6$
   vanishes because both the hole and spectator would have to change.

The following bounds cover the peroxide STO-3G controls. Each signed
matrix and operator uses one common phase per line. The energy error is
in hartree. The AO error is the largest absolute spin-summed element
error. The last column bounds both isotropic E1 gauges.

| Independent reference | Backend | Pairs | Gap error | AO error | Strength error |
|---|---|---:|---:|---:|---:|
| Determinants | CPU | 72 | 1.3e-10 | 3.0e-9 | 1.2e-10 |
| Determinants | A100 | 72 | 7.9e-14 | 5.1e-11 | 1.7e-14 |
| adcc | CPU | 18 | 3.6e-14 | 2.4e-9 | 6.2e-11 |
| adcc | A100 | 18 | 6.4e-14 | 2.4e-9 | 6.2e-11 |

Core excitation energy errors in the determinant check are below
$4\times10^{-14}$ hartree. The larger CPU gap error occurs in the
valence calculation with native PySCF fitting and a $10^{-7}$
residual tolerance.

The water example uses a C₂ᵥ geometry in ångström and the 6-31+G*
basis. We assign irreducible representations from the singles weights.
For excitation from the lowest $^1B_1$ valence root, the $A_1$ line is
bright. The $B_2$ line has product symmetry $A_2$ and is dipole dark,
as in [List et al., Fig. S1](https://www.rsc.org/suppdata/d0/sc/d0sc00840k/d0sc00840k1.pdf#page=4).
Their core calculation uses ADC(2)-x, so only the selection rule is
compared. The very small plane-wave intensity of the second line is
allowed beyond the electric dipole approximation.

| Final core root | Core energy (eV) | Photon (eV) | $f_r$ | $f_v$ | Plane wave |
|---|---:|---:|---:|---:|---:|
| 0 ($A_1$) | 537.760954 | 529.720999 | 0.05073325 | 0.04580275 | 0.04576640 |
| 1 ($B_2$) | 540.122592 | 532.082636 | $<10^{-18}$ | $<10^{-18}$ | $2.54\times10^{-11}$ |

The reverse $A_1\to B_1$ rate is $6.17727\times10^{11}$ s⁻¹ in
length gauge. Absorption and emission sort independently, so this
line is first in `x` and last in `y` in the example.

### Checking which roots converged

The `--adcc` comparison also covers 16 lines in neutral water/6-31+G*
and 24 lines in doublet H₂O⁺/cc-pVDZ on each backend. The maximum
absolute errors against the external calculation over these lines
were $7.8\times10^{-13}$ hartree for gaps, $9.7\times10^{-10}$ for
AO densities and $2.9\times10^{-11}$ for either oscillator strength.
The cation uses six valence roots. The choice of window matters.

For the cation, `--window` uses a separate ARPACK diagonalization of
the 6,292-dimensional frozen-core **valence** problem. The reference
uses the 136 PySCF singles columns, Hermiticity and the diagonal
strict ADC(2) doubles block. Reapplying the original matrix action
to the lowest twelve eigenvectors gave a maximum residual of
$9.77\times10^{-14}$. The fourth physical eigenvector has weight
0.9145 in the fifth-lowest diagonal coordinate. The fifth eigenvector
has weight 0.7552 in the fourth-lowest coordinate.

| Solver and requested valence roots | Zero-based positions in the reference | Fourth reported energy (hartree) | Fourth ground-state $f_r$ |
|---|---|---:|---:|
| PySCF 2.13.0 with benchmark refinement, 4 | 0, 1, 2, 4 | 0.5628018542 | 0.08697181 |
| adcc 0.17.0, 4 | 0, 1, 2, 4 | 0.5628018542 | 0.08697181 |
| Electrolites UADC on A100, 4 | 0, 1, 2, 3 | 0.5487747211 | 0.02536241 |
| All three, 5 or 6 | 0 through 4 or 5 | 0.5487747211 | 0.02536241 |

The first two four-root calculations agree with each other and omit
the same lower state. This changes every mixed gap involving the
misassigned line by 0.01402713 hartree. The core energies agree to
within $6\times10^{-13}$ hartree. A small residual verifies an
eigenpair without guaranteeing its rank. Increase the requested
root count and check orbital character before assigning peaks.
`core_valence` preserves the supplied eigenstates and their labels.

## ORCA 7.0.0 targeting diagnostic

[ORCA manual 5.5.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
describes closed-shell ADC2 with density fitting and EOM-like moments
and explicitly excludes targeting specific core orbitals. The core
excitation example in [section 5.16.3](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/eomcore.html#core-excitation)
uses STEOM-CCSD. The [diagnostic](../benchmarks/adc_core_valence_orca.py)
applies these flags experimentally to ADC2 and EOM-CCSD and uses
STEOM-CCSD as a positive control. These are unsupported probes outside
the documented STEOM recipe. An accepted input does not establish
which states were obtained.

```sh
python -m benchmarks.adc_core_valence_orca --run water-core --orca /absolute/path/to/orca
python -m benchmarks.adc_core_valence_orca --read water-core
```

The first command creates a new directory and retains each input,
output and process status. The second verifies the input, reports
SHA-256 hashes, reads the labeled final root section and compares the
ordinary valence results. `completed` describes execution and table
completeness only. Inspect energies, leading amplitudes and warnings
before interpreting any line.

The water geometry above was rerun in cc-pVDZ with four roots,
conventional RHF, cc-pVDZ/C and no symmetry. The all-electron
baseline and probes used `NoFrozenCore`. In the table, **target**
means `DoCore true DoCVS true CoreOrb[0]=0,0` in `%mdci`.

| Method and option | Observed result |
|---|---|
| ADC2 with `FrozenCore` | 8.068670, 10.129019, 10.700443, 12.808097 eV |
| ADC2, all electrons | 8.069054, 10.129496, 10.698840, 12.806523 eV |
| ADC2 with `DoCVS true` alone or `DoTrans all` alone | Same low valence lines. The transition tables contain 48 ground-to-excited rows and zero excited-to-excited rows. |
| ADC2 with **target**, with or without `DoSimpleDens false` | RHS roots 10.699, 12.807, 12.807, 10.699 eV. Largest printed singles $3\to5$, $3\to6$, $3\to6$, $3\to5$. |
| ADC2 with **target** and `FollowCIS true`, with or without `DoSimpleDens false` | `mdci_rhf_adc.cpp` line 2166 reports `Error, in SVD compression` and MDCI error termination. Both process exit codes are 0. Neither run supplies a valid spectrum. |
| EOM-CCSD with **target**, `FollowCIS true DoSimpleDens false` | Four 0.000000 hartree roots despite normal termination. Excluded. |
| STEOM-CCSD with **target**, `FollowCIS true DoSimpleDens false` | 538.642, 540.729, 551.966, 553.312 eV. First canonical excitation $0\to5$, amplitude 0.977659. The fourth root has an active-space warning at 88.78% active character. |

In the separate CPU control using cc-pVDZ-RI and an explicit Coulomb
metric solve, the maximum absolute valence differences were 0.0003481 eV
with O 1s frozen and 0.0003495 eV with all electrons. Frozen-core
valence plus the matched CVS projection gives a **core excitation**
of 537.841378 eV and a **valence-to-core gap** of 529.772720 eV.
STEOM-CCSD tests accessibility of the oxygen edge with its documented
settings. None of these ORCA rows is a matched mixed ADC(2) strength
or rate. The probes do not establish a failure in a supported ADC2
core calculation.


## CPU and A100 timings

The measurements below predate the CPU core rank check. The current
CPU call includes at least one additional Schur sweep.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.adc_core_valence --time --basis sto-3g cc-pvdz cc-pvtz
```

Perlmutter with PySCF 2.13.0 and CuPy 14.0.1. One AMD EPYC 7763
host thread or one 40 GB A100, RHF H₂O₂, conventional
post-HF integrals, two oxygen 1s orbitals frozen in the valence model,
four roots per manifold. The first two timings are single calls, starting
after SCF. The line timing is the median of three synchronized calls
after one warm-up, with all 16 pairs, both E1 gauges and host spin
densities. Each timing is wall time in seconds, CPU / GPU.

| Basis | AO | Valence solve | `core_states` | `core_valence` |
|---|---:|---:|---:|---:|
| STO-3G | 12 | 0.266 / 1.177 | 0.038 / 0.209 | 0.0193 / 0.2130 |
| cc-pVDZ | 38 | 1.221 / 1.359 | 0.945 / 1.295 | 0.2489 / 0.2345 |
| cc-pVTZ | 88 | 14.888 / 5.973 | 18.800 / 6.035 | 3.9698 / 0.3188 |

These numbers describe public calls. CPU valence validation rebuilds
integrals to check residuals, while GPU solvers retain convergence data.
The CPU valence benchmark refines the native PySCF eigenvectors.
The GPU core solver also produces ground-state transition moments.
The small case favors CPU, the intermediate case is close for the
lines, and the large case favors GPU. The CPU core-only transform
avoids one $79^4$-element double-precision block in the largest case,
about 297 MiB. Across all 48 pairs the maximum absolute CPU/GPU
differences were $3.22\times10^{-12}$ hartree in photon energies,
$2.64\times10^{-11}$ in either dipole strength and
$2.17\times10^{-10}$ in phase-aligned spin-summed AO elements.
