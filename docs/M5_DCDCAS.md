# DCD-CAS(2)

`electrolites.dcdcas` implements the second-order dynamic-correlation-dressed
CASCI, DCD-CAS(2). The method perturbs first and diagonalizes afterwards. The
CI coefficients inside the active space can therefore change under dynamic
correlation. All CASCI roots of one spin are dressed together, so the result
does not depend on a number of states chosen for the perturbation step.

## Definition

The equations are those of Pathak, Lang and Neese (2017) and of the ORCA 7
manual, section 3.24. For the CASCI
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
  article gives the full series (Eq. 22) and uses $`n = 1`$ (Eq. 24). ORCA agrees
  for $`n = 2`$ too (below).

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

### Nuclear gradients and relaxed derivatives

`electrolites.dcdcas_grad.response(mc, root=1)` differentiates the second
dressed root including its bias correction and CASSCF orbital and CI
response. The default `root=0` selects the lowest dressed root. For
a fitted CASSCF pass `density_fit=mc.with_df` to include the response
of the auxiliary basis and Coulomb metric.
See [analytic gradients](M5_DCDCAS_GRADIENTS.md) for
the reference requirements, exact and fitted CPU and GPU paths, and
finite-difference checks against ORCA 7 and explicit determinants.

### Spin-dependent properties

```python
from electrolites.kramers import kramers_tensors

so = res.spin_orbit()                    # SOC, a qdpt.Interaction
both = so.with_spin_spin()               # adds direct spin-spin coupling
both.levels_cm
both.zfs(parent=0).tensor_cm             # D tensor, isolated multiplet, S >= 1
both.powder_moment(4., 7., order=9)      # mu_B at 4 K and 7 T

k = kramers_tensors(so, first=0, atoms=[0, 1])               # odd electron number
k.g.values, k.g.parts_diagonal
k.hyperfine[0].values, k.hyperfine[0].parts_diagonal         # MHz
```

With all roots of the chosen spins the Hamiltonian is
$`C E C^T + V`$ over the whole CASCI space. $`V`$ is the SOMF spin-orbit
operator, the dipolar spin-spin operator or both. $`V`$ enters in first order
only, not in the denominators of the dressing. `spin_orbit` builds the SOMF
from the reference density. A matrix `z_act` can be given instead. Spin-only
results follow from a zero `z_act`.

The bias correction becomes large for high roots. `corrected={S: n}` applies it
to the lowest `n` roots only. ORCA does this for the requested `nroots`.

- **Spin-spin coupling** acts between states of equal multiplicity, as in ORCA.
  `coupling='full'` adds the other blocks.
- **D tensor**: symmetric orthonormalization of the lowest $`2S+1`$ states
  projected on the spin-free multiplet (des Cloizeaux), then a fit to
  $`\mathbf{S D S}`$.
- **g and hyperfine matrices** of a Kramers pair $`P`$ with the Pauli matrices
  $`\sigma_k`$ of the pair:

```math
g_{lk} = \mathrm{tr}[P^\dagger (L_l + g_e S_l) P \sigma_k], \qquad
A_{lk} = \mathrm{tr}[P^\dagger F_l P \sigma_k],
```

  for $`H = \mu_B \mathbf{B g S} + \mathbf{I A S}`$. $`F_l`$ is the sum of the
  nucleus-orbit, spin-dipolar and Fermi-contact operators times
  $`\alpha^2 g_N \beta_N`$. The pair is arbitrary up to a unitary rotation. It
  multiplies the matrices from the right by a proper rotation.
- **Signs**: $`g = U\,\mathrm{diag}\,V^T`$ with proper $`U`$ and $`V`$, so the
  three values carry the sign of the determinant. Only this product has a
  meaning. Two values can change sign together by the choice of the pair.
  `parts_diagonal` transforms each term with the same $`U`$ and $`V`$.

`kramers_tensors` accepts any `qdpt.Interaction`, also from `qdpt.casci`. The
gauge origin of $`g`$ is the center of nuclear charge unless `origin` is given.

`gauge='nuclear'`, or one effective charge per atom, adds the part `'gauge'` to $`A`$.
Its operator is, for nucleus $`K`$ and spin direction $`m`$,

```math
F^{gauge}_{l} = \alpha^2 g_N\beta_N \frac{g_e}{2}\,\frac{\alpha^2}{2}\sum_i\sum_{B\ne K} Z_B
\frac{\delta_{lm}\,\mathbf r_{iB}\cdot\mathbf r_{iK} - r_{iB,l}\,r_{iK,m}}{r_{iB}^3\,r_{iK}^3}\,s_{i,m}.
```

Definition, gauge tests and the omitted term $`B=K`$ are in
[M3_EPR_RESPONSE.md](M3_EPR_RESPONSE.md). Only the active orbitals contribute
to this one-electron spin term. `gauge_2e=True` uses bare charges and adds
`'gauge_2e'` from the ordered Breit–Pauli electron pairs, including exchange
with doubly occupied orbitals. See [the two-electron derivation and
checks](M5_KRAMERS_GAUGE.md) for the transition 2-RDM, grid and CPU/GPU options.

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

### Published values

Pathak et al., all in def2-TZVP. The article calls the four variants DCD, bc-DCD, D3CD and
bc-D3CD: "bc" is the bias correction, "D3" the difference-dedicated form. The default
here, and in ORCA, is bc-D3CD.

| LiF, CAS(2,2), two-state average | DCD | bc-DCD | D3CD | bc-D3CD |
|---|---:|---:|---:|---:|
| distance of the smallest gap, published (Å) | 5.65 | 5.80 | 5.70 | 5.85 |
| same, here, grid of 0.05 Å | 5.65 | 5.80 | 5.70 to 5.75 | 5.85 |
| gap, published (eV) | 0.20 | 0.12 | 0.18 | 0.13 |
| gap, here | 0.1995 | 0.1196 | 0.1820 | 0.1302 |

Size-consistency errors of a ground state (µEh, absolute values, all electrons):

| Dimer at 100 Å | DCD | bc-DCD | D3CD | bc-D3CD |
|---|---:|---:|---:|---:|
| Li₂ at 1.0 Å, CAS(2,2), here | 3.947 | 0.251 | 2.489 | 0.325 |
| published, row Be | 3.945 | 0.253 | 2.487 | 0.327 |
| Be, CAS(2,4), here | 0.143 | 0.012 | 0.056 | 0.011 |
| published, row Li₂ | 0.143 | 0.012 | 0.057 | 0.009 |

All eight numbers agree, but with the two rows exchanged. The labels in the printed
table are therefore probably interchanged.

H–He–H singlet-triplet splitting (cm⁻¹): the printed article gives no geometry. With
H–He = 1.625 Å full CI gives −524.4 (published −524.1). With state-averaged orbitals
the dressed values are −509.49, −509.55, −509.53 and −509.54 (published −509.4,
−509.5, −509.5, −509.5). The copper complexes and the
excitation energies in the supplement were not computed.

`tests/test_kramers.py` uses second-quantized operators in the full Fock space
of CAS(3,3) NH2, with SOC scaled by 400 so that doublets and quartets mix:

| Check | Result |
|---|---|
| Field levels, $`gg^T`$, $`AA^T`$, $`Ag^T`$, sign of det(g), two doublets | relative 1e-7 |
| Splitting under a combined Zeeman and nuclear perturbation, steps 2e-6 and 1e-6 | below 1e-6 |
| Spin-dipolar and contact integrals against second derivatives of the nuclear attraction, steps 0.01 and 0.005 bohr | 2e-5 |
| Nucleus-orbit integrals against quadrature | 1e-5 |
| Rotation of the pair, no SOC ($`g_e`$ and the spin density) | 1e-8 |

ORCA 7.0.0, first-order bias correction:

| Quantity | Largest difference |
|---|---|
| NH2, CAS(5,5), 246 spin-orbit levels | 1.4e-4 cm⁻¹ |
| NH2, $`gg^T`$ by parts, two doublets | 2e-6 |
| NH2, $`Ag^T/2`$ by parts, ground doublet, all nuclei | 5e-5 MHz |
| Same, gauge correction with effective charges, largest element 5.4e-3 MHz | 9e-6 MHz (six decimals printed) |
| CH2 (3B1), D tensor with SOC, SSC and both | 4e-7 cm⁻¹ |
| CH2, lowest five levels | 3e-6 cm⁻¹ |
| CH2, powder magnetization at 4 K, 0.5 to 7 T | 2e-6 $`\mu_B`$ |

Three points need care in a comparison:

- ORCA takes the orbital Zeeman operator at the **coordinate origin**. Moving NH2, CAS(3,2), by
  (3, −2, 1) bohr changes the largest g of ORCA from 2.00864 to 2.00896. The
  agreement above needs `origin=(0, 0, 0)`.
- ORCA adds a gauge correction to A. It is not in the 2019 article. It is reproduced with
  the effective charges of Koseki et al. (4.55 for N) in place of 7. With 7 the H values
  differ by a factor of about 1.5. ORCA's SCF module uses 7. The matrix is
  reproduced after exchange of its two axes: the off-diagonal elements 0.0022 and
  0.0028 MHz of one H atom are interchanged. The order here is Eq. 17 of
  Lang et al. (2020), and the long-distance test in M3 fails for the other one. This
  is a difference of at most 6e-4 MHz in NH2.
- With two Kramers pairs ORCA prints the A matrices of pair 0 again under
  pair 1, digit by digit. For the excited doublet of NH2 this gives 81.2, 43.2
  and 37.3 MHz for N. The code gives 260.6, 164.6 and 161.1 MHz, which has no
  ORCA counterpart. Excited doublets are checked by the Fock-space test.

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

- The method is only nearly size consistent, see the published values above.
- Analytic nuclear gradients cover isolated dressed roots of one spin
  after stationary CASSCF. The energy object's remixed density remains
  the zeroth-order density.
- Hyperfine operators are nonrelativistic: no picture change and no nuclei with an
  ECP. The optional hyperfine gauge correction omits the singular self term
  of the probe nucleus. The g matrix has no spin-orbit gauge correction and
  depends on the origin.
- Spin-spin integrals are exact, ORCA uses an auxiliary basis. The GPU route of
  `with_spin_spin` was not run for these states.
- The finite-field input of ORCA could not be compared. Several forms of
  `DCD_MagneticFields` were rejected or read as zero field. The magnetization
  table tests the same Hamiltonian.
- Cost and memory grow steeply with the CASCI dimension. Ethylene/def2-TZVP on 8
  threads takes 8 s for 175 and 104 s for 490 singlet states. `max_det` stops
  larger cases. The energy solver uses the CPU on both derivative paths.
- A denominator below 1e-3 Eh raises an error and one below 0.1 Eh gives a
  warning. No level shift is offered.
- ECP and X2C references pass through `mc.get_hcore()` but were not compared
  with ORCA. The fitted path was checked with a complete decomposition
  of the integrals and against [ORCA 7 RI-DCD-CAS(2) scans](M5_DCDCAS_GRADIENTS.md#density-fitting-and-motion-of-the-auxiliary-basis)
  for the two lowest singlets of LiH/6-31G with def2/JK.

## Sources

- ORCA 7.0 manual, section 3.24.
- S. Pathak, L. Lang, F. Neese, J. Chem. Phys. 147, 234109 (2017),
  [10.1063/1.5017942](https://doi.org/10.1063/1.5017942).
- L. Lang, F. Neese, J. Chem. Phys. 150, 104104 (2019),
  [10.1063/1.5085203](https://doi.org/10.1063/1.5085203).
- L. Lang, E. Ravera, G. Parigi, C. Luchinat, F. Neese, J. Phys. Chem. Lett. 11, 8735 (2020),
  [10.1021/acs.jpclett.0c02462](https://doi.org/10.1021/acs.jpclett.0c02462): gauge correction.

The dressing was compared with the 2017 article: zeroth-order Hamiltonian, common
$`E_0`$, uncontracted FOIS, constant MP2 term and bias correction agree. The article
treats one spin at a time and does not say which $`E_0`$ belongs to a second spin. The choice
$`E_0^S`$ is that of the manual. The spin-dependent part follows the 2019 article.
