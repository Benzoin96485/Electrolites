# Excited-state populations with a scalar ECP

The [full-space gradient driver](M3_TD_ECP_GRAD.md) uses these relaxed
densities for explicit scalar ECP nuclear derivatives.

[Excited-state populations](M3_EXCITED_POPULATION.md) use the explicit
electrons and the effective charges of the Hamiltonian. At fixed geometry
the scalar core potential is independent of an applied one-electron field.
It enters the orbitals, orbital energies and amplitudes. The variation
with the density involves the electron repulsion and, where present,
the XC kernel. The existing orbital adjoint can therefore be used for
these probes, including the response of the KS kernel.

```python
from pyscf import gto, scf
from electrolites import excited_population as ep

mol = gto.M(atom='Rb .15 .12 -.23; H -.16 .3 2.13',
            basis='def2-svp', ecp={'Rb': 'def2-svp'}, verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
td = mf.TDA().run(nstates=4, conv_tol=1e-9)
p = ep.analyze(td, 1, methods=('mulliken', 'lowdin', 'hirshfeld'),
               level=5, relaxed=True, proatoms='valence_hf')
print(mol.atom_charges(), p['hirshfeld']['charges'])
print(p['hirshfeld']['orbital_response_charges'])
```

Rb has 9 explicit electrons in its neutral pro-atom with this 28-electron
core. The example gives Hirshfeld charges of +0.14722 and −0.14722 e.
For any partition, `charges[A] = Z_eff[A] - N[A]`. A positive
`delta_charges[A]` indicates electron loss. The spin populations use
alpha minus beta. A frozen orbital in the TD excitation space still
contributes to the occupied ground-state density. Eliminated ECP core
electrons never enter it.

Hirshfeld uses the same fractions for all matrices, including the ground,
transition and orbital response terms. `proatoms='auto'` selects the
[ORCA 7 profiles](M3_ATOMIC_RESPONSE_ECP.md) for these ECP systems.
`valence_hf` requests independent spherical HF atoms with the supplied
core model. `spherical_hf` requires an all-electron basis. Default ECP
grids here use Gauss–Chebyshev radial points at the requested level.
An explicit `grids` object takes precedence. The default all-electron
sampling is unchanged.

## Scope

Use real molecular RHF/RKS singlets or Mₛ = 0 triplets, or spin-conserving
UHF/UKS roots, in vacuum. TDA and full response use a one-based state
index. Relaxation requires a converged, isolated root, conventional
integrals and spherical AOs. The same restrictions on third-order XC
derivatives as in the [all-electron response](M3_EXCITED_POPULATION.md)
apply. This path excludes spin-orbit ECPs, X2C, pseudopotential cells,
embedding and solvation. It supplies no missing core density or ECP
nuclear derivatives. Correlated excited-state models use separate
response equations.

## ORCA 7.0.0 controls

The [archive](../benchmarks/data/excited_population_ecp_orca7.npz)
contains eight default def2-SVP calculations and two Hg precision
controls. RbH, TeH₂ and HgH₂ use RHF. TeH₂⁺ uses UHF. The Rb, Te and Hg
core potentials replace 28, 28 and 60 electrons respectively.
Both TDA and full TDHF request four roots, the gradient of root 1,
`UPop true`, all occupied and virtual orbitals, `NoRI` and `NoCOSX`.
The gradient run supplies the relaxed density. CPU calculations solve
the full singles matrices independently. ORCA's `ConvCheckMode 0`
accepted final energy changes below 5e-13 Eh before every printed
threshold was met. The archive retains the actual SCF checks. The
largest orbital gradient was 7.25e-9, the largest density change
9.27e-9 and the largest final TD residual 6.5e-11.

The [extractor](../benchmarks/excited_population_ecp.py) checks the
input, convergence, true and effective charges and the basis permutation
and phases against the AO overlap. It matches the first unrelaxed
`cis[p/r]ur.singlet.iroot0` and relaxed `cis[p/r]re.singlet.iroot1`
densities against the printed Mulliken and Löwdin tables. Here `p`
denotes the total density and `r` the spin difference for UHF. The
dipole check reconstructs the electric origin from the nuclear term and
uses the net charge to translate the TeH₂⁺ moment. The comparison of
Hirshfeld populations applies each model on one common level-5 grid to
both sets of AO densities. It does not assume a printed excited-state
Hirshfeld table.

Maximum absolute differences over all ten cases and both pro-atom models
are given below. Charge and spin columns count electrons.

| Quantity | Fixed orbitals | Relaxed |
|---|---:|---:|
| Spin-resolved AO density | 5.94e-8 | 5.80e-8 |
| Mulliken charge | 2.28e-8 | 1.86e-8 |
| Mulliken spin | 5.57e-9 | 1.22e-8 |
| Löwdin charge | 2.07e-8 | 1.02e-8 |
| Löwdin spin | 5.54e-9 | 8.78e-9 |
| Hirshfeld charge | 1.85e-8 | 1.37e-8 |
| Hirshfeld spin | 4.68e-9 | 7.02e-9 |

The maximum excitation-energy difference is 5.09e-10 Eh and the largest
Cartesian difference in the total relaxed dipole is 2.11e-7 e bohr.

### HgH₂ energy precision

In the default HgH₂ calculation the RHF energy difference is +6.07917e-8 Eh
(PySCF 2.13 minus ORCA 7.0.0). At the common ORCA ground-state density,
the nuclear, one-electron and two-electron differences in Eh are
+3.55e-15, +6.14e-8 and −3.65e-10. This isolates the one-electron term.
Two further runs supply ORCA with a `NewECP` block generated from the
PySCF Hg table. Rounding means seven digits after the decimal point for
both exponents and coefficients. The geometry and AO basis are unchanged.

| PySCF potential | ORCA potential | RHF PySCF (Eh) | RHF ORCA (Eh) |
|---|---|---:|---:|
| Default | Default | −153.60196023684287 | −153.60196029763458 |
| Default | Full PySCF precision | −153.60196023684287 | −153.60196023684770 |
| Rounded | Rounded | −153.60196029762966 | −153.60196029763458 |

The two explicit comparisons agree within 5e-12 Eh. The default ORCA
calculation is consistent with the seven-decimal control here. These
results support a parameter precision difference in this example. They
do not indicate an error in the electronic response or establish a
rounding convention for other elements. Production potentials are
unchanged.

## Independent checks

[Local fields](../tests/test_excited_population_ecp.py) probe a compact
asymmetric NH₂ model with a synthetic two-electron N core. This is a
numerical check on six or seven explicit electrons. It assigns no
chemical meaning to the core. The N-site operator is obtained by
integrating AO products against fixed Hirshfeld fractions on a level-1
grid. Equal fields on both spins probe `N[N]`. Opposite fields on the
open-shell model probe its N-site spin. The tests solve SCF and TD at
±2e-4 and ±1e-4, require normalized transition overlaps above 0.99
and use a fourth-order central derivative of the total state energy.
The largest difference from the relaxed population is 1.61e-10. Checks
include RHF, PBE, PBE0, TPSS, triplets and a frozen UKS window. The
synthetic open-shell HF trial lacked stable positive roots, so the
unrestricted HF comparison uses TeH₂⁺.

[Device tests](../tests/test_excited_population_ecp_gpu.py) use identical
host orbitals and X,Y amplitudes on CPU and A100. They recompute the
adjoint, AO densities and all three partitions on the target backend.

```bash
python -m benchmarks.excited_population_ecp
python -m benchmarks.excited_population_ecp --gpu
python -m benchmarks.excited_population_ecp --run-orca "$SCRATCH/epop" --write "$SCRATCH/epop.npz"
```

Set `ORCA_PATH` to the directory containing `orca` and `orca_2json` for
the regeneration command. Use a new directory per run.
