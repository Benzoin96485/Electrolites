# M0 capability probe

Status of the backend entry points named in the
[development plan](Electrolites_Next_Development_Plan.md), M0 and the first
item of the M1 implementation queue. Each entry point is called on a small
input (water/def2-SVP closed shell, OH/def2-SVP doublet). Every call gets one
of three labels:

- **gpu**: ran and returned without a host fallback.
- **cpu**: ran, but crossed a GPU4PySCF or Electrolites `to_cpu()`. The
  detail lists the classes that were moved to the host.
- **raises**: refused, with the exception message.

Energy, gradient, Hessian and property support are separate rows. A working
energy does not imply a working derivative.

```bash
python benchmarks/capability_probe_m0.py --md probe.md --json probe.json
python benchmarks/capability_probe_m0.py --sections properties,correlated --trace
```

`--trace` prints the stack of each host fallback. The probe wraps every
`to_cpu` defined on a GPU4PySCF or Electrolites class, so it also catches
fallbacks buried inside other calls.

Run used for this page: A100-SXM4-80GB, GPU4PySCF 1.8.1, PySCF 2.13.0,
35 Electrolites features enabled. The baseline is 198 probes: 165 gpu,
6 cpu, 27 raises. Total probe time is about 150 s. The 2026-12-11 baseline
predates the M1 modules. The rows those modules change are marked **M1**
below, and the probe now calls the new entry points.

## SCF references × fitting × solvent × derivative order

RHF, UHF, ROHF, RKS, UKS and ROKS were each run direct and with density
fitting, in gas phase and in C-PCM (ε = 78.36). For every combination the
probe ran the energy, the analytic gradient and the analytic Hessian.

| reference | energy | gradient | Hessian |
|---|---|---|---|
| RHF, UHF, RKS, UKS | gpu (all 4 fitting/solvent combinations) | gpu | gpu |
| ROHF, ROKS | gpu | gpu | **raises** (all 4 combinations) |

The ROHF/ROKS Hessian raises on purpose. GPU4PySCF 1.8.1 applies the
closed-shell Hessian to an ROHF wavefunction and returns a wrong matrix, so
Electrolites refuses the call instead. Use a UHF/UKS Hessian for open shells
([OPENSHELL_HESSIAN.md](OPENSHELL_HESSIAN.md)).

## Functional classes (RKS and UKS)

| class (functional) | energy | gradient | Hessian | TDA gradient | polarizability | NMR shielding |
|---|---|---|---|---|---|---|
| GGA (PBE) | gpu | gpu | gpu | gpu | gpu | gpu |
| hybrid (B3LYP) | gpu | gpu | gpu | gpu | gpu | gpu |
| meta-GGA (TPSS, r2SCAN) | gpu | gpu | gpu | gpu | gpu | **raises** (RKS and UKS) |
| RSH (ωB97X) | gpu | gpu | gpu | gpu | gpu | **raises** (RKS and UKS) |
| RSH + VV10 (ωB97M-V) | gpu | gpu | gpu | gpu | gpu | **raises** (RKS and UKS) |

For RKS, the polarizability and NMR rows go through GPU4PySCF. For UKS they go
through Electrolites. The meta-GGA and RSH NMR gaps belong to plan item I05.

## Excited states and analysis

| probe | status |
|---|---|
| RKS/UKS TDA and TDDFT energies | gpu |
| RKS triplet TDA energy and gradient | gpu |
| RKS TDA NACs, ground-excited and excited-excited | gpu |
| UKS spin-flip TDA (multicollinear) | gpu |
| RKS TDA transition magnetic dipole | gpu |
| ROKS TDA/TDDFT | **raises** (neither GPU4PySCF nor PySCF has an ROKS TD; use UKS) |
| RKS/UKS TDA `get_nto`, `analyze` | **cpu** (GPU4PySCF calls `to_cpu`) → **M1**: `nto_gpu.get_nto` / `transition_dm` stay on the device |
| RKS/UKS `mf.analyze` | **cpu** (GPU4PySCF calls `to_cpu`) → **M1**: `population.analyze` |
| RHF ADC(2) EE with properties | **cpu** (PySCF ADC on the host; M1 item 7) → **M1**: `adc_gpu.RADC(compute_properties=True)` computes the properties on the device; the row stays **cpu** because `RADC` holds a host copy of the mean field |

## Properties

| probe | status |
|---|---|
| RKS/UKS `mulliken_pop`, UKS `mulliken_spin_pop`, RKS `pop` (meta-Löwdin) | **M1**: GPU (these slots are `NotImplemented` in GPU4PySCF 1.8.1) |
| Löwdin and Mayer populations and bond orders, FOD | **M1**: GPU (`population`, `fod`) |
| dipole moment, `spin_square`, RHF/UHF stability | gpu |
| RKS/UKS hyperpolarizability, IR and Raman intensities, RKS spin-spin coupling | gpu |
| UKS EFG and FC+SD hyperfine | **raises** in the baseline (no GPU object) → **M1**: `efg_hfc.efg` / `efg_hfc.hfc` |
| UHF broken-symmetry exchange | not probed in the baseline → **M1**: `broken_symmetry` |
| UNO / UCO / QRO, AVAS | not public in the baseline → **M1**: `active_space` |
| UKS g-tensor, ZFS, magnetizability | **raises** (no GPU object; host pyscf-properties only) |

## Hamiltonians

| probe | energy | gradient | Hessian |
|---|---|---|---|
| sfX2C1e (RKS) | gpu | gpu | not probed |
| ECP (I, def2) | gpu | gpu | gpu |
| SMD (RKS) | gpu | gpu | not probed |
| finite nucleus (Gaussian model, `nucmod`) | **raises** | n/a | n/a |

GPU4PySCF builds the core Hamiltonian with `assert not mol.nucmod`
(`gpu4pyscf/scf/hf.py:get_hcore`), so any finite-nucleus molecule fails
at SCF start. The host PySCF energy works. The point-charge nuclear
attraction would have to be replaced by `-Z erf(sqrt(zeta) r)/r` in the
energy, the gradient and the Hessian together. Swapping it in the energy
alone would give inconsistent derivatives. This stays open as plan item B02,
milestones M2 and M3.

## Correlation

| probe | status |
|---|---|
| DF-UMP2 energy | gpu |
| DF-UMP2 gradient | **raises** (GPU DF-MP2 gradient is restricted only) → **M2**: gpu (`dfmp2_grad` on UHF, [M2_DFUMP2_GRAD.md](M2_DFUMP2_GRAD.md)) |
| ROHF-MP2 (RMP2) energy and gradient | **absent** (GPU4PySCF's ROHF has no MP2 and no gradient) → **M2**: gpu (`dfromp2.DFROMP2`, [M2_ROMP2_GRAD.md](M2_ROMP2_GRAD.md)) |
| standalone DLPNO-MP2 | **raises** in the baseline → **M1**: `dlpno_mp2.DLPNO_MP2`, with an RHF energy and gradient and an ROHF/QRO energy |
| UCCSD on a UHF reference | **raises** (GPU CCSD is RHF only; the host UCCSD is named in the message) |

## Re-run after the M1 first queue

The same probe, run on 2026-12-11 after M1 items 2–7 landed on
`feat/roadmap-m1`, now has 207 probes (41 features enabled): **172 gpu,
11 cpu, 24 raises**. The baseline was 198 probes: 165, 6 and 27.

| status | M1 rows |
|---|---|
| gpu | UKS EFG and FC+SD hyperfine, UHF broken-symmetry J, UNO/UCO/QRO, AVAS on QROs, `nto_gpu.get_nto` + `transition_dm` (RKS and UKS TDDFT), `population.analyze` (Löwdin + Mayer), FOD, ECD rotatory strengths, UKS ΔSCF IMOM |
| cpu (by the probe's rule) | standalone DLPNO-MP2 (RHF energy, RHF gradient, ROHF energy, UHF→QRO energy), RHF ADC(2) EE with properties, RHF ADC(2) IP with spectroscopic factors |
| still cpu | GPU4PySCF's own `td.get_nto`, `td.analyze` and `mf.analyze`, which call `to_cpu`. The device replacements are the `nto_gpu` and `population` rows. |

The DLPNO-MP2 and ADC rows count as **cpu** only because their drivers keep
a host copy of the mean field: `DLPNO_CCSD_T` and the gradient helpers call
`mf.to_cpu()` for host bookkeeping, and `adc_gpu.RADC` holds a PySCF mean
field for the PySCF-side ADC object. The DLPNO stages, the ADC Davidson and
the ADC transition properties run on the device. The remaining `raises`
rows are the open gaps recorded above:

- ROHF/ROKS Hessians;
- mGGA and range-separated NMR;
- ROKS TD;
- g-tensor, ZFS and magnetizability;
- the finite nucleus (B02);
- the DF-UMP2 gradient (closed in M2: the `corr` section re-run on
  2026-12-11 reports it as gpu);
- UCCSD.

## Numerical references for the M1 items

Each M1 item has a test script under `tests/`. Each script checks against
an independent CPU implementation (PySCF or pyscf-properties, about 1e-8 or
better) and against ORCA 6.1.1 at its printed precision. ORCA inputs and
outputs are kept under `$PSCRATCH/roadmap_m1/`, not in the repository. Only
the parsed values are embedded in the tests.

| item | test | CPU reference | ORCA reference |
|---|---|---|---|
| populations, NTO, FOD | `tests/test_population.py` | PySCF Mulliken/meta-Löwdin/`get_nto`; host Löwdin/Mayer | Mulliken, Löwdin, Mayer, FOD |
| UNO/UCO/QRO, AVAS, tracking | `tests/test_active_space.py` | PySCF `make_natural_orbitals`, AVAS, `spin_square`; DLPNO host QRO | UCO overlaps |
| DLPNO-MP2 | `tests/test_dlpno_mp2.py` | PySCF DF-RMP2; semicanonical ROMP2 from PySCF UCCSD first-order amplitudes | n/a |
| EFG, hyperfine, BS | `tests/test_efg_hfc.py` | pyscf-properties `efg`, `hfc` | `%eprnmr` aiso/adip/fgrad; `BrokenSym` J1–J3 |
| ΔSCF | `tests/test_delta_scf.py` | PySCF `scf.addons.mom_occ` (IMOM) | `DeltaSCF` (water, CuCl2) |
| ADC(2) properties, ECD | `tests/test_adc_ecd.py` | PySCF `RADC` properties; exact CIS by full diagonalisation | CIS `docd` (methyloxirane, alanine dipeptide, D5 ferrocene) |
