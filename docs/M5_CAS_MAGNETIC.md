# Correlated CAS magnetism

`electrolites.cas_magnetic.CASReference` shares CASCI roots, orbitals and
a spin-orbit mean field across correlation models (roadmap H13). Its
`interaction` method returns the [QDPT interaction](M2_CAS_QDPT.md) used
for magnetization, susceptibility, zero-field splitting, g, hyperfine
couplings, spin-spin coupling, MCD and `aniso`.

## Definition

For each spin $`S`$ take a real symmetric scalar Hamiltonian in a common
orthonormal CASCI basis. Diagonalize it once and apply the rotation to every
spin projection.

```math
\sum_J H^{S}_{IJ} C^{S}_{JK} = C^{S}_{IK} E^{S}_K,\qquad
|\tilde K S M\rangle = \sum_I |I S M\rangle C^{S}_{IK}.
```

Add the spin-orbit operator in the rotated basis.

```math
\langle \tilde K S M|H|\tilde L S' M'\rangle =
\delta_{KL}\delta_{SS'}\delta_{MM'} E^S_K
 + \langle \tilde K S M|H_{SO}|\tilde L S' M'\rangle .
```

Angular momentum, electric dipole, hyperfine and spin-spin matrices must all
use these states. Equivalently, one can move the spin-orbit eigenvectors
back to the original roots and use all operators in that basis. This equality
is checked independently below. Keeping the common CASCI spin-orbit mean
field makes this an energy and state-mixing approximation. Perturbative
first-order wave functions do not directly enter property matrices.
Uncontracted MRCI is a separate case with transition densities from the
correlated wave functions over all orbitals.

[Lang and Neese, JCP 150, 104104 (2019)](https://doi.org/10.1063/1.5085203),
Eqs. (7)–(10), give the scalar plus first-order spin-operator construction
for DCD-CAS(2), including the back-transformation after a bias correction.
Here its change-of-basis algebra is also used for other scalar models. The
[ORCA 7 NEVPT2 manual, section 3.18](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/NEVPT2.html)
describes `QD_VanVleck` and the use of revised CI vectors for subsequent
properties. The individual energy engines keep their own definitions.

## Choosing a model

| Model argument | Scalar model | Correlation backend |
|---|---|---|
| `cas` | Unshifted CASCI | Reference only |
| `sc-nevpt2` | Diagonal SC | CPU or GPU |
| `fic-nevpt2` | Diagonal FIC | CPU or GPU |
| `fic-nevpt3`, `fic-nevpt4` | Diagonal FIC through order 3 or 4(SD) | CPU or GPU, exact integrals |
| `caspt2` | Diagonal CASPT2 | GPU |
| `ac0`, `ac0d`, `nevpts` | Diagonal [adiabatic connection](M4_AC0.md) | CPU or GPU |
| `fic-mrci`, `fic-cepa0`, `fic-acpf`, `fic-aqcc` | Diagonal [FIC-CI](M5_FIC_MRCI.md) | CPU or GPU, exact integrals |
| `mrpt2` | Diagonal uncontracted MP2 with projected Fock operator | CPU or GPU |
| `qd-nevpt2` | Van Vleck with `contraction='sc'` (default) or `'fic'` | CPU or GPU |
| `ms-caspt2` | Symmetrized MS Hamiltonian | GPU |
| `xms-caspt2`, `xdw-caspt2`, `rms-caspt2` | Symmetrized after rotation, then transformed back | GPU |
| `dcd-cas2` | [Dressed matrix](M5_DCDCAS.md) over all roots of each spin | CPU |
| `mrci` | [Uncontracted MRCI](M5_MRCI.md) states | CPU or GPU |
| `{S: array}` | Total energies or a real symmetric total Hamiltonian in the original roots, in Eh | User data |

Only the named models in `MODELS` are enabled. CASPT2-K, MS-CASPT2-K and
MRPT2-RE remain outside this release pending source review. The interface
rejects these names, `h0` overrides and attempts to replace the common roots
or integrals. The backend argument selects the correlation engine.
`CASReference(..., backend='gpu')` selects the GPU CASCI and changes the
default correlation backend. `somf_device` is a separate option. DCD-CAS(2)
runs on the host even with a GPU reference and rejects an explicit GPU
correlation request. The interaction diagonalization and magnetic
postprocessing use NumPy.

For small active spaces the host SC, FIC and QD-NEVPT2 paths use NumPy
and PySCF without requiring CuPy. The default all-electron exact
state-specific SC path uses `qdpt` and accepts `pt2_single_cutoff`.
Setting `nfrozen > 0`, choosing the average Fock operator or using a
density-fitted reference switches SC to the shared FIC/SC engine.
That engine has its own metric threshold `sc_thresh` and does not
implement the same singles cutoff. The underlying `QDNEVPT2` solver
defaults to GPU for compatibility. `CASReference` passes its chosen
backend explicitly.

## Example

```python
from pyscf import gto, scf
from electrolites.cas_magnetic import CASReference
from electrolites.kramers import kramers_tensors

mol = gto.M(atom='C 0 0 0; N .02 .05 1.25; H .95 .1 -.56; H -.9 .3 -.58',
            basis='def2-svp', spin=3, verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1e-11)
ref = CASReference(mf, 3, 3, {1.5: 1, .5: 3})
sc = ref.interaction('sc-nevpt2')
print(sc.levels_cm, sc.powder_moment(4., 7.))
r = ref.interaction('qd-nevpt2', nfrozen=2, backend='cpu')
print(r.metadata['rotation'][.5], r.metadata['effective_hamiltonian'][.5])
print(r.magnetic_response(300.).susceptibility_cm3_mol)
k = kramers_tensors(r, first=0, atoms=[1])
print(k.g.values, k.hyperfine[1].values)
```

- Supply a complete, real, S-orthonormal spatial MO matrix, including
  virtuals. Use `mo_coeff=mc.mo_coeff` to select converged CASSCF orbitals.
  `nfrozen` counts doubly occupied inactive orbitals starting at zero.
- `fock='average'` uses a single active density with equal weights across spin
  sectors and equal weights within each sector for SC, FIC, QD-NEVPT2,
  CASPT2 and MS-CASPT2. It is independent of SOMF density weights. XMS
  averages over one spin at a time. XDW requires finite `zeta >= 0` in
  Eh⁻². RMS uses the multistate engine's infinite-`zeta` limit with equal
  weights in numerically degenerate blocks. `msmr=True` is available for
  XMS only. MS-MR with a nonzero IPEA shift follows the local
  [state-averaged convention](MRPT2_PLAN.md) and has no ORCA counterpart
  in this benchmark. The driver conservatively rejects a PCG solve
  that reaches the last allowed cycle.
- For DCD-CAS(2) the requested lowest dressed roots can include contributions
  from outside the requested CASCI subset. The Hamiltonian in metadata is
  over the complete DCD solver's own CASCI basis. Its column phases can
  differ from those of `ref.cas`. `corrected={S: n}` applies the bias correction
  to just the lowest `n` roots of the indicated spins. The remaining levels
  enter the returned full matrix at their dressed energies.
- `davidson=True` adds the Davidson correction to `fic-mrci`. The `correction`
  argument is forwarded for uncontracted `mrci`. Coupled-pair variants of
  uncontracted MRCI accept only one root per spin because their same-spin
  roots need not be orthogonal. `with_spin_spin` requires active-space CI
  vectors and excludes uncontracted MRCI.
- Include complete symmetry multiplets. Contracted spaces can depend on the
  direction chosen in a degenerate subspace. For a CASCI-based matrix,
  `degeneracy_error_cm` reports the largest splitting of an originally
  degenerate block before any averaging. The default gap tolerance is
  10⁻⁷ Eh and a splitting above 0.1 cm⁻¹ triggers a warning. For diagonal
  models `average_degenerate=True` averages the corrections in each such
  block. The mean may itself depend on the input roots. The diagnostic
  is omitted for DCD-CAS(2) and uncontracted MRCI.
- Missing polarization outside the active space can affect hyperfine
  couplings even if experiments or another program agree on energy gaps.
  X2C references are rejected. The checks below used light all-electron
  elements and do not establish ECP accuracy.

### Numerical degeneracy in RMS-CASPT2

[Battaglia and Lindh, JCTC 16, 1555 (2020)](https://doi.org/10.1021/acs.jctc.9b01129),
[author version, pp. 5–7](https://arxiv.org/pdf/1911.04996), Eqs. (15)
and (21)–(28), rotate model states with the state-averaged Fock operator
and define normalized weights proportional to exp(−ζ Δ²). At fixed
nonzero gaps the off-diagonal weights vanish for ζ → ∞. Exactly zero
gaps leave equal factors in this exponential. The following conventions
for that numerical limit are specific to this implementation.

1. Group sorted Fock eigenvalues into disjoint blocks spanning at most
   10⁻⁹ Eh. Within each degenerate block diagonalize the projected,
   centered CAS Hamiltonian. This separates physically distinct terms
   that share a Fock eigenvalue.
2. If both operators are degenerate, select a reproducible orientation
   by projecting determinants into the block in order of decreasing
   residual norm. A relative tie within 10⁻⁸ in squared norm is broken
   by the first determinant index. This fixes a basis for the
   state-specific contracted spaces at fixed orbitals.
3. Compute weights by equal averaging in disjoint blocks of the rotated
   reference energies, again with a maximum span of 10⁻⁹ Eh. The cutoff
   is independent of the warning option `degeneracy_tol`. Finite-ζ XDW,
   XMS, and the final correlated eigenvalues have no such averaging.

In the 6-31G carbon example a 7.11×10⁻¹⁵ Eh difference among three ³P
roots gave two equal weights for two states and one unit weight for
the other. This split the J=2 multiplet by 377.995 cm⁻¹. Correcting the
weights alone can leave spurious ¹D/¹S mixing, with ¹D spreads as
large as 1004 cm⁻¹. Resolving both operators gave a ³P spread below
2×10⁻⁵ cm⁻¹ and a residual ¹D spread of 5.898 cm⁻¹. The latter illustrates
the residual dependence of single-state contraction on the choice of
states. The code reports this splitting instead of forcing degenerate
final levels.

On an A100, run the following from the checkout. Each process checks
the original roots and two independent orthogonal transformations of
the real ³P and ¹D roots. Add `--controls` for the former exact-equality
and weights-only diagnostics. The former is sensitive to rounding and
can also give a small spread in a particular run.

```bash
for n in 1 2 3 4 8
do
    OMP_NUM_THREADS=$n MKL_NUM_THREADS=$n OPENBLAS_NUM_THREADS=$n \
        python -m benchmarks.cas_magnetic_rms
done
```

## Independent checks

```bash
python -m pytest -q tests/test_cas_magnetic.py tests/test_qd_nevpt2_host.py
python -m benchmarks.cas_magnetic cpu --coverage
python -m benchmarks.cas_magnetic gpu --coverage
```

The test suite uses explicit determinant-space first-order functions on
NH₂, STO-3G, CAS(3,3) to check both diagonal FIC-NEVPT2 and off-diagonal
QD-NEVPT2/FIC matrix elements within 10⁻⁸ Eh. In the same radical the
common-Fock diagonal of QD and MS agrees with separately computed SC and
CASPT2 energies within 10⁻⁸ Eh and differs from the state-specific result.
The host transition test constructs every string through three
spin-summed excitation operators using explicit fermionic creation and
annihilation in the determinant basis. Both SC and FIC tests compare
the full unsymmetrized matrix with a one-virtual-at-a-time H block
contraction, including a frozen core and exact or fitted integrals.
Their tolerances are 10⁻¹¹ Eh between host implementations and 10⁻⁹ Eh
between host and device.
Additional checks cover the following cases.

| Test | Criterion |
|---|---|
| Existing CASCI, SC, DCD-CAS(2), MRCI drivers | 10⁻¹⁰ Eh |
| QD, MS, XMS, XDW and DCD in two representations at 0 T and (3,−4,6) T | 10⁻⁶ cm⁻¹ in levels, 10⁻⁸ in the unscaled spin part of AAᵀ |
| B atom with all orbitals active | CASCI limit to 10⁻⁸ Eh |
| CASPT2, MS, XMS and XDW shifts of 1000 and 2000 Eh | Ratio of energy changes within 5% of 2 |
| Carbon ³P₂, 6-31G, CAS(2,3) | Five magnetic projections within 0.001 of `(1+g_e)M_J/2`, 0.005 for MRCI |
| Mixed degenerate roots in carbon | CAS, DCD and MRCI levels within 0.001 cm⁻¹, XMS/MS-MR within 0.01 cm⁻¹ |
| OH ²Π doublets, 6-31G | Parallel and perpendicular g within 10⁻⁶ of the axial limit |
| NH₂, moment from both 0.002 and 0.001 T free-energy differences | 10⁻⁶ μB |

The atomic and OH tests exclude high-order FIC-NEVPT and FIC-CI. The
`--coverage` benchmark includes these models on a smaller NH₂ CAS(3,3)
reference with one quartet and two doublets. One core orbital is frozen
except in CAS and SC. The same ROHF orbitals and host CASCI roots are used
to isolate the correlation backends. It checks Kramers pairing and prints
one energy per doublet together with the maximum absolute transition-density
element. The exact-integral and density-fitted checks have separate rows.

In the A100 run (PySCF 2.13.0, CuPy 14.0.1) all 21 exact and 15 fitted
routes ran, including the host reference and DCD rows. The host run
covered 16 exact and 10 fitted routes. Across the common rows the maximum
absolute differences in energies were 7.11×10⁻¹⁵ and 2.14×10⁻¹⁴ Eh for
exact and fitted integrals respectively. These tiny FIC-CI jobs took
13.8–14.4 s per model on one host thread and 49.5–64.7 s on the GPU.
The timing includes setup and applies only to this example.

## ORCA 7.0.0 comparisons

Run `python -m benchmarks.cas_magnetic cpu` or
`python -m benchmarks.cas_magnetic gpu` to compare against the checked-in
archive. `benchmarks/data/qdpt_orca7.json` provides the ROHF core and active
orbitals. The benchmark completes their orthonormal virtual basis and uses
def2-TZVP with all electrons correlated. The one-iteration CASSCF inputs
in `benchmarks/data/cas_magnetic_orca7.json` hold the orbitals fixed. CH₂
has CAS(2,2) with three singlets and one triplet, H₂CN CAS(3,3) with three
doublets and one quartet.

The table gives maximum absolute differences on the two molecules. The
GPU run used an A100-SXM4-80GB. The CPU comparison covered SC, FIC,
QD and AC0.
D is for CH₂. The comparison of ggᵀ excludes the mass and gauge terms and
the comparison of absolute A principal values excludes the printed gauge
contribution. The moment uses 4 K and 0, 3.5 and 7 T. Susceptibility uses
zero field at 100 and 300 K.

| Model | Energy / Eh | Levels / cm⁻¹ | D / cm⁻¹ | ggᵀ | A / MHz | Moment / μB | χT / cm³ K mol⁻¹ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SC-NEVPT2, `pt2_single_cutoff=1e-6` | 2.3e-10 | 3.8e-5 | 4.1e-7 | 1.3e-6 | 5.3e-5 | 1.4e-6 | 1.0e-4 |
| FIC-NEVPT2 | 2.3e-10 | 4.0e-5 | 4.6e-7 | 1.9e-6 | 7.8e-5 | 1.4e-6 | 5.2e-5 |
| QD-NEVPT2 | 2.0e-7 | 4.4e-2 | 3.5e-7 | 2.2e-6 | 0.10 | 1.2e-6 | 9.4e-5 |
| CASPT2 | 1.1e-9 | 4.2e-4 | 4.8e-7 | 2.6e-6 | 8.7e-5 | 9.8e-7 | 7.1e-5 |
| AC0 | 2.7e-2 | 6.0e3 | 3.5e-3 | 1.6e-5 | 4.8e-4 | 3.4e-6 | 6.7e-5 |

The scalar QD driver has no Sr/Si screening equivalent to the SC cutoff
used in this comparison. Turning that SC cutoff off changes the largest
SC errors to 2.02×10⁻⁷ Eh on CH₂ and 1.64×10⁻⁸ Eh on H₂CN, close to the
corresponding QD errors of 2.0×10⁻⁷ and 1.6×10⁻⁸ Eh. This is evidence
for a screening contribution, without isolating the QD off-diagonals.

### AC0 excitation classes and coupling-constant slopes

The archive includes all eight AC0 classes for each spin-free state.
Their sums agree with the printed correlation energies within 2×10⁻¹² Eh.
Run `python -m benchmarks.cas_magnetic_ac0 --slopes` from the checkout
to compare classes and compute independent numerical slopes. Omitting
`--slopes` skips the dense response calculation, whose peak resident
memory was 2.27 GiB with four host threads.

Four states have no retained positive active ERPA excitation. On these
inputs ORCA 7.0.0 prints zero for `V0_ia`. In
[the AC0 decomposition](M4_AC0.md), `ia,tu` vanishes in this limit.
The other component `it,ua` couples active electron addition and removal
and survives. All seven other classes agree within 6.3×10⁻¹² Eh.
Roots below are zero-based within each spin sector.

| Molecule | S | Root | `it,ua` / Eh | Total W′(0)/2 / Eh | Largest slope error / Eh |
|---|---:|---:|---:|---:|---:|
| CH₂ | 1 | 0 | −0.010651013664 | −0.13161545 | 1.06e-12 |
| CH₂ | 0 | 1 | −0.010913250816 | −0.13956962 | 3.76e-13 |
| CH₂ | 0 | 2 | −0.002380290754 | −0.15403265 | 1.56e-12 |
| H₂CN | 3/2 | 0 | −0.027242574795 | −0.30121610 | 5.78e-13 |

`ac0.CouplingIntegrand` evaluates the dense orbital response at finite
coupling without using the eight class formulas. We computed
q(h) = [W(h) − W(−h)]/(4h) at h = 0.01, 0.005 and 0.0025. The last
column compares both extrapolations [4q(h/2) − q(h)]/3 with the full
analytic AC0 sum. For CH₂ singlet root 2 the single active pair has a
negative excitation of −0.08850 Eh. We removed this pair from the
dense response to test the same positive-mode subspace. This check
cannot validate the discarded excitation. The other three states
used the full orbital space with null metric directions removed.
These tests support retaining `it,ua` for these four states.

The CH₂ ground singlet and the first two H₂CN doublets agree in all
classes within 7.2×10⁻¹² Eh. H₂CN doublet root 2 presents a different
problem. The active A₊ matrix has eigenvalues (−0.20588, 0.13949,
0.36025) Eh. The differences from ORCA in `V1_i`, `Vm1_a` and `V0_ia`
are −3.12×10⁻⁵, −5.84×10⁻⁴ and −7.38×10⁻⁴ Eh, respectively.
An auxiliary calculation takes the positive spectral part of A₊ before
the matrix square root. This reproduces every printed class within
6.8×10⁻¹² Eh. Check the resulting modes against the original equations
using the largest absolute element of A₊x − ωy and A₋y − ωx.

| Solver | Retained frequencies / Eh | Maximum residual |
|---|---|---:|
| Direct | 0.31310753 | 8.33e-17 |
| Clipped A₊ | 0.16301552, 0.31544582 | 4.74e-2 |

This control is confined to the benchmark. It suggests one explanation
for the printed numbers without establishing ORCA's internal algorithm.
Two unstable modes still limit the physical interpretation of this
excited-state result. Agreement of the magnetic moments alone provides
little information about AC0 excitation energies on these examples.

### Reproducing the raw comparisons

Run from the checkout with an absolute path to the ORCA 7.0.0 executable
in `ORCA` and a new scratch directory. The 100 G run generates all ten
archived inputs plus six frame controls. Other steps generate only the
H₂CN SC and QD runs for all four frames.

```bash
set -eu
for step in 100 1000 10000
do
    root="$SCRATCH/magnet-$step"
    python -m benchmarks.cas_magnetic --inputs "$root" --field-step "$step"
    for mol in "$root"/*
    do
        (cd "$mol" && "$ORCA" rohf.inp > rohf.out)
        for run in "$mol"/*/
        do
            key=$(basename "$run")
            (cd "$run" && "$ORCA" "$key.inp" > "$key.out")
        done
    done
    python -m benchmarks.cas_magnetic --verify "$root" --field-step "$step"
done
```

The verifier selects the **last** QDPT section in each output. In a QD
job this is the Van Vleck section, following the CASCI and diagonal SC
sections. Hyperfine data come from the first tensor per atom, before its
effective-Hamiltonian reprint. The verifier also reads the `.mag` and
`.sus` files. In a fresh set of the ten original runs the printed
correlation energies, SOC levels, D, A and ggᵀ were unchanged from the
archive. Differences below 5×10⁻⁷ in magnetization and χT match rounding
to six decimals.

### H₂CN hyperfine control

The original geometry, swapping the two H atoms, cycling (x,y,z) to
(y,z,x), and rotating by 90° about z give the same printed absolute A
principal values at all three field steps. For carbon the QD values
including the gauge term are (34.2476, 10.2903, 3.6813) MHz. The largest
component error in the transformed ggᵀ is 5.2×10⁻⁶ or less. A change of
coordinates or the ordering of the two H atoms therefore does not explain
the 0.10 MHz A discrepancy.

The carbon middle-axis orbital term changes from −0.0548 MHz in the
diagonal SC section to +0.0519 MHz in the QD section. Its contact term
remains near 9.230 MHz. The benchmark uses four operator controls.

1. Evaluate the properties in the rotated states used for spin-orbit coupling.
2. Transform the spin-orbit eigenvectors back to the original CASCI basis
   and evaluate all operators there.
3. Omit the back-transformation while keeping the CASCI operators.
4. In control 3 also reverse the sign of the ground doublet block of
   the eigenvectors.

The absolute carbon principal values with the gauge term removed are

| Construction | Small / MHz | Middle / MHz | Large / MHz |
|---|---:|---:|---:|
| Rotated operators | 3.64556 | 10.18560 | 34.20220 |
| Back-transformed vectors | 3.64556 | 10.18560 | 34.20220 |
| Omitted rotation | 3.65458 | 10.18490 | 34.27282 |
| Omitted rotation and trial phase | 3.68121 | 10.28947 | 34.24788 |
| ORCA, A(Tot) minus A(DIA) | 3.6812 | 10.2895 | 34.2479 |

The first two controls agree within 4.3×10⁻¹⁴ MHz across both nuclei
in the full A matrices and give contact singular values near 9.203 MHz
for carbon. The last two omit a required basis transformation and give
contact singular values near 9.230 MHz. Adding the trial phase reduces
the largest absolute-principal-value residual for C and N together from
0.104 MHz in the consistent calculation to 7.8×10⁻⁵ MHz.

This result is consistent with a mismatch of state bases in the HFC
step of this particular ORCA calculation. A root's overall phase is
arbitrary, and `mixed_basis` deliberately violates phase covariance.
The controls cannot establish what the ORCA executable does internally.
Neither of the two inconsistent controls enters the production result.

### H₂CN susceptibility control

The same QD calculations show an independent dependence on the magnetic
field step. The four frames above have identical printed QDPT levels.
The 300 K spread in zero-field χT shrinks roughly a hundredfold whenever
the five-point field step increases tenfold.

| `MAGFieldStep` / G | Minimum χT | Maximum χT | Spread / cm³ K mol⁻¹ |
|---|---:|---:|---:|
| 100 | 0.3764897141 | 0.3771871854 | 6.97e-4 |
| 1000 | 0.3769562881 | 0.3769628687 | 6.58e-6 |
| 10000 | 0.3769609962 | 0.3769610635 | 6.73e-8 |

This scaling is consistent with cancellation in a second derivative.
The analytic response gives 0.376957153 cm³ K mol⁻¹ at 300 K. The
remaining difference from the 10000 G result is about 4×10⁻⁶ in those
units. Increasing the field step also changes the 4 K moment by up to
9.2×10⁻⁵ μB on these decks, so the last row is a diagnostic only. The
A values above do not follow the step dependence of χT.
