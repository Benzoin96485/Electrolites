# DCD-CAS(2)

`electrolites.dcdcas` implements the second-order dynamic-correlation-dressed
CASCI, DCD-CAS(2). The method perturbs first and diagonalizes afterwards. The
CI coefficients inside the active space can therefore change under dynamic
correlation. All CASCI roots of one spin are dressed together, so the result
does not depend on a number of states chosen for the perturbation step.

## Definition

The equations are those of the ORCA 7 manual, section 3.24. For the CASCI
states $`I, J`$ of total spin $`S`$

```math
H^{DCD}_{IJ} = \langle I|H|J\rangle
 - \sum_{K\in FOIS} \frac{\langle I|H|\tilde K\rangle\langle \tilde K|H|J\rangle}{E_K - E_0^S}.
```

- The first-order interacting space (FOIS) is **uncontracted**. It holds every
  configuration with up to two core holes and two virtual electrons that
  couples to the CASCI space.
- $`\tilde K`$ and $`E_K`$ diagonalize the Dyall Hamiltonian
  $`\sum_i \epsilon_i E_{ii} + \sum_a \epsilon_a E_{aa} + H_{act}`$ in the FOIS.
  The orbital energies come from the Fock matrix of one common density,
  by default that of the state-averaged CASSCF.
- $`E_0^S`$ is the lowest CASCI energy of spin $`S`$.
- For $`ij \to ab`$ the difference-dedicated form replaces the sum by the
  constant $`-\delta_{IJ} E_{MP2}`$ (default). `difference_dedicated=False`
  uses the equation above for this class too.
- The bias correction expands the denominators around the energy of root $`I`$,
  $`\Delta_I = \langle\Psi_I|H|\Psi_I\rangle - E_0^S`$:

```math
\Delta E_I = -\sum_{k=1}^{n} \Delta_I^k \sum_K
 \frac{|\langle\Psi_I|H|\tilde K\rangle|^2}{(E_K - E_0^S)^{k+1}},
```

  with $`n = 1`$ by default (`order`). The common $`E_{MP2}`$ has no bias. The
  manual gives $`n = 1`$ only. The second order was inferred from the Taylor
  series and agrees with ORCA (below).

The Dyall Hamiltonian separates into external and active parts. The code
diagonalizes $`H_{act}`$ in each active sector with −2 to +2 electrons and sums
over the poles. No density matrix above the CI vectors is formed and no
metric is inverted.

## Usage

```python
from pyscf import gto, scf, mcscf
from electrolites.dcdcas import dcdcas2

mol = gto.M(atom='Li 0 0 0; F 0 0 4.0', basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run()
mc = mcscf.CASSCF(mf, 2, 2).state_average_([.5, .5]).run()  # choose the active orbitals
res = dcdcas2(mc, spins=[0., 1.])
b = res.blocks[0.]
b.e_dressed, b.e_tot       # without and with the bias correction
b.coeff                    # DCD states in the CASCI states
occ, orbitals = res.natural_orbitals(0., root=0)
```

`dm_active` sets the density of the Fock matrix. It is required for a CASCI
with several roots and no state averaging. `nfrozen` freezes core orbitals.
`density_fit` takes a PySCF DF object, the default uses exact integrals.
`classes` holds the contribution of each excitation class.

`make_rdm1` and `natural_orbitals` use the **zeroth-order** density of the
remixed CAS state. This is not a derivative of the energy and contains no
first-order density.

The active space is an input. Natural occupations of exactly 2 or 0, as in
atomic triplets, never remove an orbital.

### Spin-orbit coupling

```python
from electrolites import somf
act = res.mo_coeff[:, res.ncore:res.ncore + res.ncas]
z = somf.somf_integrals(mol, dm_ao)          # dm_ao: state-averaged density
so = res.spin_orbit(act.T @ z @ act)          # qdpt.Interaction
so.levels_cm
```

With all roots of the chosen spins this is
$`C E C^T + V_{SOC}`$ of the manual. The bias correction becomes large for high
roots. `corrected={S: n}` applies it to the lowest `n` roots only. ORCA does
this for the requested `nroots`.

## Validation

`tests/test_dcdcas.py` and `benchmarks/dcdcas.py`:

| Check | Result |
|---|---|
| Dressed matrix and energies (orders 1 and 2) against a full determinant-space construction, CAS(2,2), (4,3), (3,3) | below 1e-11 Eh |
| Element (0,0) against FIC-NEVPT2, two active electrons | equal, 1e-9 Eh |
| Same, CAS(4,3) triplet and CAS(3,3) doublet | 1.7e-7 and 5e-8 Eh below FIC-NEVPT2, as the Hylleraas principle requires |
| No external orbitals | FCI for all 36 states of H4, 1e-9 Eh |
| Distant He atom | adds its MP2 energy to every root, 1e-8 Eh |
| Random rotations inside core, active and virtual spaces, degenerate ³P and ¹D roots | 1e-10 Eh |
| ORCA 7.0.0 dressed and corrected energies: CH2 (orders 1 and 2, frozen core, not difference-dedicated), O atom, LiF at six distances | at most 6e-10 Eh |
| ORCA 7.0.0 spin-orbit levels, 65 states of CH2 and 28 of O | 1e-4 cm⁻¹ |
| ORCA 7.0.0 Mulliken charges of the five CH2 states | 5e-7 |

The comparison uses the orbitals of ORCA. For CH2 a separate PySCF
CASSCF can converge to another solution, 5e-3 Eh lower in the average energy.

LiF, CAS(2,2) with F 2p$`\sigma`$ and Li 2s, def2-SVP, two states. The weight is
that of the lowest CASSCF root in the lowest DCD root:

| R / bohr | weight | corrected gap / Eh |
|---:|---:|---:|
| 6.0 | 0.890 | 0.0673 |
| 7.0 | 0.824 | 0.0399 |
| 8.0 | 0.931 | 0.0312 |
| 10.0 | 0.998 | 0.0454 |
| 14.0 | 1.000 | 0.0736 |

The ground state changes from ionic to covalent smoothly near 8 bohr.

## Limits

- Closed-form energies only: no gradient and no first-order density.
- Direct spin-spin coupling, finite magnetic fields and hyperfine tensors of the
  ORCA module are not connected. The returned `qdpt.Interaction` offers its own
  g and zero-field-splitting analysis, untested for these states.
- Cost and memory grow steeply with the CASCI dimension. Ethylene/def2-TZVP on 8
  threads takes 8 s for 175 and 104 s for 490 singlet states. `max_det` stops
  larger cases. CPU only.
- A denominator below 1e-3 Eh raises an error and one below 0.1 Eh gives a
  warning. No level shift is offered.
- ECP and X2C references pass through `mc.get_hcore()` but were not compared
  with ORCA. The density-fitted path was checked with a complete decomposition
  of the integrals, not against RI-DCD-CAS(2) of ORCA.

## Sources

- ORCA 7.0 manual, section 3.24.
- S. Pathak, L. Lang, F. Neese, J. Chem. Phys. 147, 234109 (2017),
  [10.1063/1.5017942](https://doi.org/10.1063/1.5017942).
- L. Lang, F. Neese, J. Chem. Phys. 150, 104104 (2019),
  [10.1063/1.5085203](https://doi.org/10.1063/1.5085203).

The two articles were not read. The equations are taken from the manual.
