# GPU density fitting for molecular ADC(2) (G12)

Use `.density_fit()` on [RADC](M1_ADC_PROPERTIES_ECD.md) or
[UADC](M1_UADC_GPU.md) for EE, IP or EA. [Restricted CVS-IP and CVS-EE](M1_RADC_CVS.md)
and unrestricted [CVS-IP](M1_UADC_CVS.md) and [CVS-EE](M1_UADC_XAS.md)
inherit the same option.
Fitting changes the two-electron integrals used for correlation.
The supplied Hartree–Fock orbitals, orbital energies and SCF energy
are held fixed.

## Choosing the two auxiliary bases

```python
from pyscf import gto, scf
from electrolites.adc_gpu import UADC
from electrolites.uadc_cvs import CVSIP
from electrolites.uadc_xas import CVSEE

mol = gto.M(atom="N 0 0 0; H 0 .76 -.5; H .1 -.8 -.45",
            spin=1, basis="cc-pvdz", verbose=0)
mf = scf.UHF(mol).density_fit("cc-pvdz-jkfit").run(conv_tol=1e-12)

valence = UADC(mf, method_type="ip", frozen=1, compute_properties=True)
valence.density_fit("cc-pvdz-ri")
energy, vectors, poles, (xa, xb) = valence.kernel(nroots=3)
dyson_a, dyson_b = valence.compute_dyson_mo()
print(valence.e_corr, energy, poles)

xps = CVSIP(mf, ncvs=1).density_fit()
xas = CVSEE(mf, ncvs=1).density_fit()
ionization = xps.kernel(nroots=2)
excitation = xas.kernel(nroots=2)
```

| Reference | Solver without `.density_fit()` | Solver with `.density_fit()` |
|---|---|---|
| RHF or UHF | Exact SCF, conventional ADC | Exact SCF, fitted ADC |
| DF-RHF or DF-UHF | Fitted SCF, conventional ADC | Fitted SCF, separate ADC fit |

- The solver method configures the same object and clears any previous
  solution. Supply a PySCF auxiliary basis specification or omit it for
  `pyscf.df.make_auxbasis(mol, mp2fit=True)`. The resolved choice is
  `solver.with_df.auxbasis`. The SCF fit is never inherited. The SCF
  may come from PySCF or GPU4PySCF.
- Use `compute_properties=True` for valence properties. Fitted EE moments
  default to full second order, including the doubles correction.
  IP and EA include the second-order singles correction by default.
  `approx_trans_moments=True` explicitly omits these corrections.
  Eigenenergies are independent of this choice. State densities and
  [UADC populations](M3_UADC_POPULATION.md) require full moments.
- For IP or EA, `compute_dyson_mo()` projects each root's amplitudes
  onto the AO basis. It returns two spin blocks for UADC and one
  spatial block for RADC. With overlap $S$ and column $d=CX$, the AO norm
  $d^T S d$ equals the active MO norm $X^T X$ for each block.
- Frozen occupied and virtual indices, spin normalization and root order
  are the same as for conventional integrals. The CVS selector acts on
  the excited-state space. Solvers with a `correlate_core` switch apply
  it to the fitted ground amplitudes. Select core orbitals in the
  original RHF or UHF indexing and leave those orbitals active.

## Equations

Following [Banerjee and Sokolov, §III C, Eqs. (38)–(41)](https://arxiv.org/pdf/2012.06714#page=5),
let $T^s_{pq,P}$ be the three-center Coulomb integral for two orbitals of
spin $s$ and an auxiliary function $P$. For the Coulomb metric $J$,

```math
J_{PQ}=(P|Q),\qquad T^s_{pq,P}=(p_s q_s|P),\qquad
(p_s q_s|r_t u_t)_{\rm RI}
= T^s_{pq} J^{-1} (T^t_{ru})^T
= \sum_Q B^s_{pq,Q} B^t_{ru,Q}.
```

For $J=LL^T$, $B=T L^{-T}$. The shared [GPU RI implementation](../electrolites/dfmp2_grad.py)
uses Cholesky and, on factorization failure, the eigenvectors above
GPU4PySCF's `LINEAR_DEP_THR`, scaled by the inverse square roots of the
retained eigenvalues. The ADC log reports the auxiliary dimension and
retained rank. All spin blocks share the same metric.

The ADC(2) equations use this product throughout, from the MP1 doubles
through the effective Hamiltonian and transition operators. The
full EE virtual ladder is

```math
W^{st}_{ijab}=\sum_{efQ} t^{st}_{ijef} B^s_{ae,Q} B^t_{bf,Q}.
```

For unrestricted equal spins the antisymmetry of $t$ makes the
sum over all $e,f$ equivalent to summing
$t_{ijef}[(ae|bf)-(af|be)]$ over $e>f$. Spatial and opposite-spin
amplitudes use the full sum. The fitted kernels distinguish these
cases even when the two virtual dimensions happen to coincide.

For each IP/EA vector the spin-resolved strength is the squared norm
of $X=TY$, summed over both spins. RADC uses twice the squared norm
of the spatial amplitudes. For EE, the spin dipole contributions add
before squaring in the length-gauge oscillator strength.
See [Banerjee and Sokolov, Eqs. (15)–(17)](https://arxiv.org/pdf/2012.06714#page=3)
and [Stahl and Sokolov, Eqs. (6)–(9)](https://arxiv.org/pdf/2403.06241#page=2).

## Device and memory limits

[The ADC adapter](../electrolites/_adc_df.py) uses the
[DF-UCCSD integral builder](../electrolites/dfuccsd.py) and the existing
private PySCF 2.13 equation namespaces. GPU4PySCF builds the metric and
three-center integrals on the device. MO transformations, metric solves,
integral products, amplitudes and sigma contractions use double-precision
device arrays. The CPU sets up basis and SCF metadata, evaluates one-electron
overlap and dipoles, schedules work and receives the requested results.
Valence RADC diagonalizes the small projected Davidson matrix on the CPU.
UADC and restricted CVS diagonalize their projected matrices on the GPU.

- The builder stores the active pair factors and forms the needed
  `oooo`, `ovoo`, `ovvo` and `oovv` spin blocks by matrix products.
  IP without full moments skips virtual–virtual factors and `oovv`.
- Three-virtual blocks are regenerated by occupied rows. Full EE
  moments contract virtual slabs of `vvvv` with first-order doubles.
  A small case can fit in one slab. No four-virtual integral array
  persists in the solver. This saves storage at the cost of repeated
  integral products during EE and EA iterations.
- One GPU must accommodate the dense metric and MO transform buffers,
  resident blocks, at least one slab, amplitudes and the eigensolver
  workspace. The occupied–occupied and occupied–virtual products can
  still require fourth-order storage. There is no disk spill or
  conventional-integral fallback on fit or memory failure.
- Scope is canonical, real molecular HF and full Coulomb interactions,
  within the installed GPU three-center kernel's orbital and auxiliary
  angular-momentum limits. Prebuilt DF objects and supplied fitted ERIs
  are rejected. This option does not add ROHF, spin-flip, periodic,
  ADC(2)-x or ADC(3).

## Reproduction

```bash
python -m benchmarks.adc_df --cpu-only
python -m benchmarks.adc_df --fit-shifts
python -m benchmarks.adc_df
python -m pytest -q tests/test_adc_df.py tests/test_adc_df_gpu.py
python -m pytest -q tests/test_uadc*.py tests/test_adc_population*.py
python tests/test_adc_gpu.py
python tests/test_dfuccsd.py quick
```

[The independent control](../benchmarks/adc_df.py) evaluates the full
AO three-center tensor with libcint, solves the dense metric with SciPy
and reconstructs the fitted AO four-index tensor. For the small spin
tests, [Slater–Condon determinants](../benchmarks/uadc_xas.py) give EE
energies, transition densities and state-density differences.
[Explicit spin-orbital sums](../benchmarks/uadc_cvs.py) give IP.
For EA, particle–hole exchange in the normal-ordered Hamiltonian reverses
the orbital energies and interchanges occupied and virtual spaces. Swapping
two creation operators past two annihilation operators preserves the sign
of the real two-body interaction. Applying the IP construction in this
dual space and restoring occupied-first Dyson rows gives the EA control.
Eigenvector signs are aligned jointly across the two spin channels.

## Numerical checks

The test environment used one A100 40 GB, PySCF 2.13.0, GPU4PySCF
1.8.1 and CuPy 14.0.1. The correlation basis was cc-pVDZ-RI unless
specified otherwise. All comparisons below use three roots per sector.
The benchmark also reports timings for individual calls, including
first-use overhead, without assuming a speedup.

### Independent controls

- **CPU** — frozen-core NH₂ and triplet CH₂ in STO-3G. For CH₂ the
  frozen indices are `([0], [0, 1, 6])`, giving different spin spaces.
  Across EE, IP and EA the independent control and PySCF's own DF-ADC
  agreed within 1.2e−16 Eh for MP2, 9.0e−15 Eh for roots, 5.6e−10
  for strengths and 2.1e−8 for transition or Dyson matrix elements.
- **GPU** — the NH₂ valence calculation froze the 1s orbital. CVS
  selected that orbital for both spins, using the default ground-state
  conventions for [IP](M1_UADC_CVS.md) and [EE](M1_UADC_XAS.md).
  Across the five sectors, the largest MP2 difference was 7.0e−15 Eh.
  The maximum error in an EE difference density element was 9.7e−14.

| NH₂ / STO-3G | First energy (Eh) | First strength | Max energy error (Eh) | Max transition or Dyson element error |
|---|---:|---:|---:|---:|
| IP | 0.315967489 | 0.972362705 | 1.16e−14 | 5.35e−15 |
| EA | 0.273679145 | 0.970965988 | 8.78e−15 | 2.45e−14 |
| EE | 0.062569108 | 0.002865746 | 1.18e−14 | 5.30e−14 |
| CVS-IP | 15.095236582 | 0.899308425 | 1.25e−14 | 7.46e−14 |
| CVS-EE | 14.626762172 | 0.051777963 | 3.56e−15 | 6.77e−14 |

### Larger systems

For cc-pVDZ, the independent CPU fit supplies a dense AO tensor to
PySCF's **conventional** ADC implementation. The HF reference is copied
and its SCF density-fitting wrapper removed before inserting the tensor.
The CPU solver refines its Ritz vectors and applies its matrix to each
GPU solution. Each row shows maxima across EE, IP and EA. The strength
column covers both oscillator strengths and spectroscopic factors.

| Reference | Frozen cores | MP2 error (Eh) | Root error (Eh) | Strength error | CPU residual norm |
|---|---:|---:|---:|---:|---:|
| H₂O RHF | 0 | 2.88e−14 | 2.86e−12 | 1.05e−11 | 5.78e−10 |
| NH₂ UHF | 1 | 4.00e−14 | 7.88e−14 | 4.65e−12 | 6.34e−10 |
| Triplet CH₂ DF-UHF, cc-pVDZ-JKFIT | 1 | 2.71e−14 | 4.60e−14 | 7.71e−12 | 5.87e−10 |
| HCO UHF | 2 | 4.11e−15 | 5.07e−14 | 1.70e−11 | 6.62e−10 |

The largest EE problem here, HCO, has 27,530 configurations. Over all
three UHF systems the maximum element errors were 9.44e−10 for the MO
transition or Dyson amplitudes and 1.30e−9 for state AO densities.

[CPU tests](../tests/test_adc_df.py) also recover the exact four-center
integrals of two uncontracted same-center s Gaussians using three auxiliary
exponent sums. For this auxiliary space, [device tests](../tests/test_adc_df_gpu.py)
recover conventional He energies and strengths for IP, EA and EE within
1e−11 Eh and 1e−10, respectively. They compare each
ordered integral block, force single-row slabs, check rank reduction with
a duplicated auxiliary function, exercise both transition orders, and
disable conventional and CPU integral routes during fitted solves. They
also check the AO Dyson norms for both spin treatments,
the [ambiguous packed OVvv axes](M1_UADC_GPU.md) and the one-occupied,
one-virtual H₂ limit including spin multiplicity. The shared integral code
also passed the DF-UCCSD(T) quick regression, including frozen-core FeCl₄⁻.

### Effect of the auxiliary basis

`--fit-shifts` holds the RHF/cc-pVDZ water orbitals fixed and compares
CPU ADC(2) with fitted and conventional ERIs. This isolates the error
introduced by the auxiliary basis. The table gives absolute maxima over
the first three roots in Eh. Fitting errors depend on the system and
observable.

| Auxiliary basis | MP2 | IP | EA | EE |
|---|---:|---:|---:|---:|
| cc-pVDZ-RI | 1.93e−5 | 1.57e−5 | 9.30e−5 | 6.98e−4 |
| cc-pVTZ-RI | 1.69e−5 | 5.40e−6 | 9.61e−6 | 9.83e−5 |

### ORCA 7.0.0 comparison

[The ORCA manual, §5.5.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
describes closed-shell ADC2 with EOM-like transition moments. The ISR
property checks above use independent controls and PySCF. To repeat the
ORCA energy comparison, give [the probe](../benchmarks/adc_df_orca.py)
a fresh scratch directory and an absolute executable path.

```bash
python -m benchmarks.adc_df_orca --run "$SCRATCH/adc-water" --orca /path/to/orca
python -m benchmarks.adc_df_orca --read "$SCRATCH/adc-water"
```

The all-electron RHF/cc-pVDZ water run used conventional SCF, cc-pVDZ/C
for correlation, three roots and tightened thresholds (`tight` deck).
Both calculations gave −76.223036394 Eh at the printed precision for
the second-order corrected reference. ORCA completed the EE calculation
and printed 0.307088, 0.383169 and 0.384973 Eh. The GPU fit gave
0.307087172, 0.383169032 and 0.384963537 Eh. The largest difference,
9.46e−6 Eh, exceeds the rounding of the printed roots. The first three
printed ORCA energies were unchanged when separately substituting
`NRoots 10` or adding `DoLanczos true`, `DoRootwise true` or
`UseCISUpdate false` in the `tight` EE deck. The high-precision
[ordered product diagnostic](M1_ADC_RI_CONTROL.md) predicts the
9.5111e−6 Eh shift within 7e−10 Eh for root 3. The independent
Hermitian calculation is retained. See the two-electron control for
the right-hand amplitude test and the limits of this inference.

All eight IP-ADC2 and EA-ADC2 probes (`simple` with default core
treatment, `default` all-electron, `tight` including `DoDyson false`,
and `right` with `DoTDM false DoLeft false`) printed converged RHS
iterations, then terminated with an MDCI error and exit status 11.
The table preserves the printed `tight` roots solely for diagnosis.
No charged-state accuracy claim relies on these failed runs.

| Sector | ORCA printed RHS (Eh) | GPU, completed (Eh) |
|---|---|---|
| IP | 0.407788, 0.478041, 0.689696 | 0.407787590, 0.478041533, 0.689696435 |
| EA | 0.173175, 0.243613, 0.760371 | 0.173174557, 0.243612950, 0.760371027 |
