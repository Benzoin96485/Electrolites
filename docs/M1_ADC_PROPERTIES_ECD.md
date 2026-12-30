# M1-7: ADC(2) transition properties and basic ECD

This item completes the M1 first queue in the
[development plan](Electrolites_Next_Development_Plan.md), covering rows G12
(ADC(2) transition moments) and G08 (basic ECD).
For EE-ADC(2) singlets with full transition moments, see also
[state densities and natural orbitals](M3_EOM_POPULATION.md).
For both spin references, [ADC optical spectra](M3_ADC_OPS.md) cover
velocity-gauge absorption, ECD and full plane waves in EE and CVS-EE.
The [spin-adapted low-root solver](M1_RADC_LOWEST.md) supersedes the
earlier valence Davidson used for historical timings here. It also
provides an independent count of levels below a chosen energy.
For closed-shell core ionization or absorption, use the
[spin-adapted CVS-IP and CVS-EE solvers](M1_RADC_CVS.md).

| feature | what it adds |
|---|---|
| `adc` (extended) | `adc_gpu.RADC(mf, method_type, compute_properties=True, approx_trans_moments=None)`. EE gives oscillator strengths and MO transition densities; IP/EA give spectroscopic factors and amplitudes. GPU4PySCF/Electrolites previously switched `compute_properties` off. |
| `ecd` | `ecd.rotatory_strengths(td, origin='charge')`. Rotatory strengths of RHF/RKS TDA/TDDFT singlet states in the length and velocity gauges, with oscillator strengths in both gauges and an explicit gauge origin. `ecd.spectrum` gives a Gaussian-broadened Δε(E). |

```python
import electrolites
electrolites.enable('adc', 'ecd')
from electrolites import adc_gpu, ecd

e, v, f, tdm = adc_gpu.RADC(mf, method_type='ee', compute_properties=True).kernel(5)
e, v, p, x = adc_gpu.RADC(mf, method_type='ip', compute_properties=True).kernel(5)

td = mf.TDA().set(nstates=12, conv_tol=1e-9, lindep=1e-20).run()
r = ecd.rotatory_strengths(td, origin='mass')   # 'charge' (default), 'mass' or a point
r['R_length_cgs'], r['R_velocity_cgs']          # 1e-40 esu^2 cm^2
```

## ADC(2) transition properties

For [density-fitted ADC(2)](M1_ADC_DF.md), append
`.density_fit(auxbasis)` before `.kernel(...)`. This applies to
restricted and [unrestricted](M1_UADC_GPU.md) references.

The properties are PySCF's (`radc_ee/ip/ea.get_properties`), evaluated on
the device after the GPU Davidson, from the same intermediate-state
representation (ISR) moments:

- **EE**: `P` holds the length-gauge oscillator strengths of the singlets,
  `P_n = 4/3 E_n |Σ_pq r_qp T_pq|²`, and `X` the MO transition densities
  `T_pq`.
- **IP/EA**: `P` holds the spectroscopic factors `2 Σ_p |X_pn|²`, summed over
  the two spin components of the spin-adapted root. So `0 < P ≤ 2`, and the
  pole strength is `P/2` (1 for a Koopmans ionisation). `X` holds the
  amplitudes.
- **Moment order.** `approx_trans_moments=False` gives the full
  second-order ISR moments. For EE these include the second-order doubles
  `t2_2`, which need the (vv|vv) ladder over the MP1 amplitudes: one
  `8 v⁴`-byte device block for conventional integrals, built with `fastmp2`.
  `True` drops second-order amplitudes (PySCF's approximation). With
  conventional EE integrals the default `None` uses full moments when
  the block fits in 40 % of free device memory, and warns when it falls
  back. Fitted EE builds the ladder in slabs. IP/EA moments need only
  `t1_2`. Both use full moments by default. Energies are independent of
  this choice.

### Validation

`python tests/test_adc_ecd.py adc` on an A100-80GB, against PySCF's host
`RADC` from the same SCF orbitals. Both sides use `conv_tol=1e-12`,
`tol_residual=1e-9` and `max_cycle=200`. Each case checks four things:

- **(0)** the GPU eigenpairs solve PySCF's host ADC(2) matrix, measured as
  the residual |M_host x − E x|;
- **(a)** the property step alone: PySCF's host `get_properties` (host
  amplitudes and integrals) applied to the GPU eigenvectors reproduces the
  GPU `P`;
- **(b)** end to end: energies and `P` against the host ADC(2) run;
- **(c)** internal consistency: EE `f` rebuilt from the returned
  transition densities, and IP/EA `P = 2|X|²` with `0 < P/2 ≤ 1`.

| system (basis) | kind | (0) \|M_host x − E x\| | (a) P vs host get_properties | (b) dE (Eh) | (b) dP | GPU / host (s) |
|---|---|---|---|---|---|---|
| water (cc-pVDZ) | EE full / approx | 3.8e-10 | 1.4e-14 / 2.8e-14 | 2.9e-9 | 3.8e-9 / 3.7e-9 | 1.1 / 0.2 |
| water | IP | 3.3e-12 | 2.7e-15 | 2.1e-9 | 6.5e-9 | 0.5 / 0.0 |
| water | EA | 6.1e-11 | 1.6e-14 | 4.1e-9 | 1.9e-8 | 0.5 / 0.1 |
| glycine (def2-SVP) | EE full / approx | 4.0e-10 | 1.2e-13 / 9.0e-15 | 8.6e-10 | 6.3e-9 / 4.3e-9 | 2.5 / 66.2 |
| glycine | IP | 3.6e-11 | 1.8e-14 | 9.8e-10 | 7.1e-9 | 0.7 / 1.4 |
| glycine | EA | 1.2e-10 | 1.1e-14 | 1.3e-9 | 1.5e-8 | 0.8 / 6.1 |

The (c) checks hold to ≤ 2e-15. The full and approximate EE moments
differ by up to 1.6e-3 (water) and 1.4e-2 (glycine) in f, so
`approx_trans_moments=True` is not a numerical shortcut: it changes f at
the 1e-2 level. The test tolerances are dE < 1e-8 Eh and dP < 5e-8.

Larger cases, GPU only:

| system | kind | result | time (s) |
|---|---|---|---|
| alanine dipeptide (def2-SVP) | EE, full moments | E 5.646, 5.705, 7.082, 7.224 eV; f 0.0005, 0.0025, 0.1103, 0.2969 | 28.4 |
| alanine dipeptide | IP | E 8.166, 8.465, 8.727, 9.079 eV; P 1.723, 1.750, 1.728, 1.756 | 1.4 |
| ferrocene (def2-SVP, closed-shell TM) | IP | 3.027 (×2), 8.391 (×2), 8.622 (×2) eV; P/2 0.752, 0.877, 0.857 | 8.7 |

HF-based ADC(2) puts the ferrocene Fe 3d ionisations far too low
(3.03 eV, pole strength 0.75; the experimental first IP is about 6.9 eV).
Second-order propagators overshoot the orbital relaxation of 3d
ionisations, which the reduced pole strengths reflect. This is a property
of the method, not a numerical problem.

These measurements use restricted references. See [GPU UADC(2)](M1_UADC_GPU.md)
for open-shell validation.

## ECD

Conventions (atomic units, `μ = −r`, `m = −L/2`):

- `d_n = <0|r|n>`, from `X + Y`.
- `v_n = <0|∇|n>`, from `X − Y`.
- `l_n = Im <0|L|n>` about the origin O, from `X − Y`.
- Length gauge: `R_n = −½ d_n·l_n`. It is origin dependent in a finite
  basis.
- Velocity gauge: `R_n = −½ (v_n/ω_n)·l_n`. It is origin independent in
  any basis.
- 1 a.u. = 471.44 × 10⁻⁴⁰ esu² cm².
- Signs and units match ORCA 6.1.1 (`%tddft docd true`).

Origin choices:

- `'charge'` (default) is the centre of nuclear charge, as PySCF's
  `transition_magnetic_dipole` uses.
- `'mass'` is ORCA's centre of mass, with average atomic masses.

The moments come from GPU4PySCF's `_contract_multipole` (device
contractions of the AO integrals with the amplitudes). The rotatory
strengths of a 12-state TDA on alanine dipeptide take 0.01 s.

### Validation

`python tests/test_adc_ecd.py ecd` on an A100-80GB, def2-SVP, CIS = TDA-HF
with `conv_tol=1e-9`, `lindep=1e-20`. Every case checks:

- R (length and velocity) against the same formulas on the host, from
  PySCF's host moment integrals (≤ 6e-16 a.u.);
- f (length and velocity) against `td.oscillator_strength` (≤ 6e-17);
- velocity-gauge R unchanged under a 3.7 bohr origin shift (≤ 5e-16
  a.u.), while the length-gauge R moves (up to 0.11 a.u.);
- the SCF energy and the centre of mass against ORCA (≤ 4e-9 Eh,
  ≤ 5e-7 bohr).

| system | states | vs exact CIS (host full diagonalisation) | vs ORCA 6.1.1 CIS (`NoFrozenCore`, `nroots 12`) | TD / ECD time (s) |
|---|---|---|---|---|
| (R)-methyloxirane | 12 | dE 5.1e-13 Eh, df 4.9e-11, dR 4.5e-11 a.u. | dE 1.3e-6 eV, df 1.2e-6, dR 1.1e-3 (max \|R\| 63.9) | 17.7 / 0.01 |
| alanine dipeptide | 12 | – | dE 2.5e-6 eV, df 6.1e-7, dR 8.8e-4 (max \|R\| 92.6) | 37.3 / 0.01 |
| D5 ferrocene (twisted 12°) | 12 | dE 2.6e-13 Eh, df 6.0e-12, dR 2.4e-10 a.u. | dE 1.6e-6 eV; f and R info only (below) | 90.2 / 0.01 |
| alanine dipeptide, TDDFT B3LYP | 8 | – | – | 10.6 / 0.01 |

R is in 10⁻⁴⁰ esu² cm² for the ORCA columns. The ORCA tolerances are
dE < 5e-6 eV, df < 1e-6 + 1e-5·f_max and dR < 2e-3 + 5e-5·|R|_max.
ORCA prints 6 decimals in eV and about 1e-3 in R, so these are its
printing and convergence limits, not ours.

**Ferrocene.** The exact CIS (full diagonalisation of the A matrix on the
host) agrees with this code to 2.4e-10 a.u. in R. ORCA's f and R for the
same states differ from the exact values by up to 1.4e-5 and 0.088 × 10⁻⁴⁰
cgs, after summing the five degenerate pairs (the 12° twist keeps D5
symmetry, so the e-type pairs are degenerate and only their sums are
defined). ORCA's ferrocene f and R are therefore reported, not tested.
The ferrocene excitation energies agree with ORCA to 1.6e-6 eV.

For the B3LYP TDDFT run, R (10⁻⁴⁰ cgs) is length −2.26, 7.03, 1.48, −2.39,
0.61, 1.28, −67.37, 8.73 and velocity −3.39, 14.47, −0.27, −2.14, −1.70,
1.58, −63.40, 8.88. The two gauges would agree only in a complete basis,
and for hybrid TDDFT the nonlocal exchange also breaks the hypervirial
relation between them.

### Pitfalls found on the way

- **ORCA 6 freezes the core in CIS/TDDFT by default** (`Orbitals 4...15 to
  16...85` for methyloxirane). This shifts the excitation energies by
  about 1e-4 eV. Compare with `! NoFrozenCore`.
- **ORCA's higher roots.** With `nroots 6`, ORCA's roots 3–6 are converged
  only to about 1e-3 in f, and R is off by up to 0.08 × 10⁻⁴⁰ cgs against
  the exact CIS, even though the excitation energies agree to 1e-6 eV.
  `nroots 12` (comparing the first ones) brings R to about 1e-3.
- **The ADC Davidson stalled at |r| ≈ 1e-8.** Its orthogonaliser dropped
  any correction whose norm after projection was below 1e-7. That norm
  scales with the residual, so near convergence every correction was
  dropped. Glycine EE then ran all 50 cycles, with the residuals of the
  lowest roots stuck between 1e-8 and 1e-7. It now normalises before the
  test, so 1e-7 measures linear dependence. PySCF's host `davidson_nosym1` has the same kind of floor:
  it drops corrections with |r|² < `lindep` = 1e-14. With its default
  `max_cycle=50`, glycine EE root 4 stops at |r| = 4.8e-6 on the host.
  The ADC matrix is not symmetric in PySCF's spin-adapted basis, so that
  leaves an 8e-8 Eh error in the host energy. This, not the GPU, was the
  earlier 8e-8 Eh GPU–host gap. The two matrices agree to 9e-12 on a
  random vector.
- **GPU4PySCF's TD Davidson** drops correction vectors with
  `|x|² < lindep` (default 1e-12), which floors the residual near 1e-6.
  Methyloxirane CIS (6 states) with `conv_tol=1e-7` runs all 100 cycles in
  385 s without converging. With `lindep=1e-20` and `conv_tol=1e-9` it
  converges in 21 iterations (14 s). The ECD tests set both.

## Limits

- `ecd.rotatory_strengths` covers closed-shell RHF/RKS TDA/TDDFT singlets only. It does not
  cover open-shell or spin-flip states, ADC/EOM states, GIAO/London
  orbitals, the magnetic-quadrupole (full semiclassical) intensities, or
  ECP molecules (the velocity and magnetic operators need the `[r, V_ECP]`
  commutator).
- ADC properties are ADC(2) only (ADC(2)-x and ADC(3) are not enabled on
  the GPU). The vvvv block bounds the full EE moments; at 40 % of an 80 GB
  card that is about 250 virtual orbitals.
