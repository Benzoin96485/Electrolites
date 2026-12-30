# Spin-orbit response of TDHF and TDDFT states

This module extends [SOC-TDA and SOC-TDDFT state interaction](M2_SOC_TD.md)
(roadmap G07, with the open operator part of B03). It provides

- spin-forbidden singlet-triplet moments, strengths and radiative lifetimes
  from first-order response to the SOC operator, without a sum over states,
- state interaction with matrix elements of the full X and Y vectors,
- both for vacuum, equilibrium and nonequilibrium linear-response solvation,
- spin-orbit states of UHF/UKS TDA roots within one multiplicity or
  [across adjacent multiplicities](M3_SOC_MULTIPLETS.md),
- explicit effective charges, RI-JK and seminumerical mean-field SOC,
- two-electron Breit–Pauli response for closed-shell HF in vacuum.

## Usage

```python
from pyscf import gto, scf
from electrolites import soc_response

mol = gto.M(atom='S 0 0 0; H .05 .97 .92; H 0 -.98 .90', basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
roots = []
for singlet in (True, False):
    td = mf.TDHF().set(singlet=singlet, nstates=4, conv_tol=1e-9, lindep=1e-16, max_cycle=200)
    td.kernel()
    roots.append(td)
r = soc_response.moments(roots[1], [1, 2])
print(r.energies, r.strengths().sum(axis=1), r.lifetimes(), r.lifetimes('velocity'))
s = soc_response.mix(*roots)
print(s.levels_cm[1:], s.oscillator_strengths)
```

- `moments(triplets, states)` needs only triplet roots. `length` and
  `velocity` have the axes root, Cartesian sublevel, direction. `coupling`
  holds the real factor of the reference-triplet elements. `admixture` is
  the metric norm of the singlet part per sublevel. A value above
  `max_admixture=0.1` stops the calculation because a singlet is too
  close. Use `mix` there.
- `strengths(gauge)` and `rates(gauge)` give values per sublevel.
  `lifetimes(gauge)` assumes equal populations and refractive index one.
- `mix(singlets, triplets, coupling=...)` returns the `Spectrum` of
  `soc_td`. The choices of `coupling` are explained below.
- `open_shell(td, states)` accepts UHF/UKS TDA roots of the reference spin.
- [`multiplets(mf, states, lower=..., higher=...)`](M3_SOC_MULTIPLETS.md)
  combines highest-weight spin-conserving and spin-flip TDA roots.
- `method`, `auxbasis` and `zeff` select the operator in every function
  and in `soc_td.mix` for the mean-field operators. The full
  `method='breit-pauli'` is specific to `soc_response.moments` and
  `soc_response.mix` with `coupling='response'`, `'residue'` or `'unrelaxed'`.

For KS full response use `pyscf.tdscf.rks.TDDFT(mf)`, which keeps X and Y
also for pure functionals.

## Equations

### First-order moments

For a closed shell with occupied i, j and virtual a, b, write a transition
density as a matrix $\rho$ with blocks $\rho_{ai}=X_{ai}$ and
$\rho_{ia}=Y_{ai}$. The response problem is $L\rho=\omega\rho$ with

$$L\rho=[F,\rho]+[V[\rho],D_0],\qquad \sum_{ai}(X_{ai}^2-Y_{ai}^2)=1 .$$

The operator is $H_{SO}=\sum_k i z_k s_k$ with real antisymmetric spatial
matrices $z_k$. It rotates the reference orbitals by $U$, where

$$(\epsilon_a-\epsilon_i)U_{ai}+h_{ai}+V[[U,D_0]]_{ai}=0,\qquad h=iz_k/2 .$$

The density change is imaginary and antisymmetric. It has no spin density,
so only exact exchange contributes to $V$ and no third functional
derivative appears. The perturbed response operator is

$$L_1\rho=[f,\rho]+[V[[U,\rho]]+[V[\rho],U],D_0],\qquad f=h+V[[U,D_0]],$$

with only the occupied-occupied and virtual-virtual blocks of f. For a
triplet sublevel $\rho_T\sigma_l/\sqrt2$ the product with $\sigma_k$ is a
singlet for $k=l$ and $i\epsilon_{klm}\sigma_m$ otherwise. In the second
case anticommutators of the spatial matrices replace the commutators. The
singlet part of the triplet state and its moment follow from

$$(L_0-\omega_T)\rho^{(1)}=-L_1\rho_T,\qquad
\mu_k=-\sqrt2\,\mathrm{Tr}\left[r\left(\rho^{(1)}+[U,\rho_T]\right)\right].$$

This is the residue of the quadratic response function with a static SOC
perturbation. Ågren, Vahtras and Minaev review this approach in
[Adv. Quantum Chem. 27, 71 (1996)](https://doi.org/10.1016/s0065-3276(08)60251-8).
We derived the working equations above independently of that article and
tested them numerically. For TDA, Y and its equations are dropped.

An imaginary antisymmetric operator couples the reference to a triplet
through X−Y,

$$\langle T_k|H_{SO}|S_0\rangle=\frac{i}{\sqrt2}\sum_{ai}z_{k,ai}(X-Y)_{ai}.$$

The absorption strength is $f_k=\frac23\omega|\mu_k|^2$ and the rate is
$\frac43\alpha^3\omega^3|\mu_k|^2$ in atomic units. The moments do not
depend on the origin, because the perturbed states stay orthogonal.

### Velocity gauge

The commutator with the total Hamiltonian gives

$$\langle 0|r|T\rangle^{(1)}=\frac{1}{\omega}\left(\langle0|\nabla|T\rangle^{(1)}-\langle0|[H_{SO},r]|T\rangle^{(0)}\right).$$

The second term is the spin-orbit part of the velocity operator. We
evaluate its commutator with a resolution of the identity in the AO
basis, which is exact only for a complete basis. Compare both gauges
in larger basis sets to judge a weak line.

### Full two-electron SOC response

`exact` denotes the complete **mean-field** contraction at the ground-state
density. `breit-pauli` uses this field for the orbital rotation and also
differentiates the two-electron SOC field with respect to the transition
density. Add $[G[\rho],D_0]$ to $L_1\rho$ above. For each component of
`int2e_p1vxp1` denote the tensor by $g_{ijkl}$ and contract a general real
transition matrix $d$ without symmetrizing it. The maps in `_bp_field` are

$$
J_{ij}=\sum_{kl} g_{ijkl}d_{lk},\quad R_{kl}=\sum_{ij}g_{ijkl}d_{ji},
\quad K^1_{il}=\sum_{jk}g_{ijkl}d_{jk},\quad K^2_{kj}=\sum_{il}g_{ijkl}d_{li}.
$$

Writing $c=\alpha^2/2$ and omitting the common imaginary unit, spin
reduction gives the following fields with input spin listed first.

$$
\begin{aligned}
G_{TS}&=c[2J+R-3(K^1+K^2)/2],\\
G_{ST}&=c[J+2R-3(K^1+K^2)/2],\\
G_{TT}&=c(K^1-K^2)/2.
\end{aligned}
$$

The last channel carries the Pauli cross product. For the spatial occupied
projector $D_0$, $R[D_0]=0$ and $G_{ST}[D_0]$ equals half the two-electron
part of the spin-summed SOMF operator. Using that simplification on an
excitation would lose both the $R$ term and the distinct exchange orders.
The velocity commutator needs the extra contraction
$\mathrm{Tr}(G_{TS}[\rho_T][r,D_0])$ in the MO basis. This accounts for
the position operator on the other electron. Direct AO integrals and
contractions run on the CPU even when the MO response runs on the GPU.

Only all-electron RHF in vacuum is supported here. `coupling='projected'`
uses a fixed one-electron operator and cannot include this kernel.

### State interaction

`mix` diagonalizes the spin-free energies plus $H_{SO}$ in the basis of
the reference, singlets and triplets.

| `coupling` | Reference to triplet | Between excited states | Requirement |
| --- | --- | --- | --- |
| `response` (default) | X−Y | $L_1$ with static U | HF, LDA, GGA, hybrids |
| `residue` | X−Y | $L_1$ with U at frequency $\omega_m-\omega_n$ | HF in vacuum |
| `unrelaxed` | X−Y | $U=0$, only h in f | as `response` |
| `projected` | unit-norm X+Y | unit-norm X+Y | as `response` |

`dipoles='relaxed'` applies the same expression to the electric dipole and
is the default for HF. DFT would need a third functional derivative and
uses unrelaxed XX+YY dipoles. The frequency-dependent relaxation can hit
spurious poles of quadratic response when $\omega_m-\omega_n$ equals
another excitation energy.

**Weak triplet lines from `mix` depend strongly on these choices.** Use
`moments` for an isolated triplet. Use `mix` for levels, for near
degeneracies and for the redistribution of allowed intensity.

### Open-shell references

For spin S = M > 0 the elements $iG^k_{AB}$ of $\sum_k iz_ks_z$ between
spin-conserving TDA states give the complete matrix within the multiplicity,

$$\langle A M|H_{SO}|B M'\rangle=\frac1S\sum_k iG^k_{AB}(S_k)_{MM'} .$$

This Wigner-Eckart step requires spin eigenfunctions. `open_shell` stops
when ⟨S²⟩ of the reference or a selected root differs from S(S+1) by more
than `s2_tol=0.05`. Select other roots with `states` or use
[ROCIS](M3_ROCIS_SOC.md). For couplings to S±1 use
[`multiplet_space`](M3_SOC_MULTIPLETS.md), which screens the entire
selected subspace in each channel. Full response is
refused because it defines no wavefunction and thus no ⟨S²⟩. The ORCA 7
manual (section 5.7.11) offers no SOC for a UHF/UKS reference.

### Operators

| `method` | Coulomb | Exchange | ORCA 7 `SOCFlags` |
| --- | --- | --- | --- |
| `exact` | exact | exact | 1,4,4,0 |
| `ri` | RI-J | exact | 1,3,4,0 |
| `ri1x` | RI-J | one-center | 1,3,3,0 |
| `rijk` | RI-J | RI-K | 1,3,5,0 |
| `rijcosx` | RI-J | seminumerical | 1,3,6,0 |
| `1e` | none | none | 1,0,0,0 |
| `zeff` | none | none | `SOCType 1` |
| `breit-pauli` | full two-body | full two-body | — |

`rijk` needs an exchange-fitting `auxbasis` such as `def2-universal-jkfit`.
The seminumerical exchange integrates the electron carrying the SOC
operator on an unpruned DFT grid of level 4 without overlap fitting.
`method='zeff'` replaces nuclear charges in the one-electron operator.
Supply all charges explicitly, e.g. `zeff={'H': 1., 'S': 13.6}` for the
H₂S comparison below, or a vector in atom order. There is no default table.

## Validation

### Internal references

- **Finite SOC field.** Independent test code solves the spinor SCF and
  response equations from four-index integrals with $H+\lambda H_{SO}$. For
  T1 of H2S/STO-3G and all three operator components, TDA and TDHF, in
  vacuum, equilibrium and nonequilibrium C-PCM, the products of moments
  agree within 1.1e-10 at λ = 0.5. The products are 6e-6 to 5e-5. The
  deviation falls by a factor of 4 when λ is halved.
- **DFT.** The same test with PySCF's spinor response covers SVWN and
  PBE0, TDA and full response, within 1e-10. The committed test uses the
  collinear kernel and the operator along z. A separate TDA run with the
  multicollinear kernel confirmed the y component. Range-separated hybrids
  run, but have no such test.
- **Full CI.** For bent BeH2/STO-3G we scale the electron interaction by g
  at fixed RHF orbitals. TDHF should be exact through first order in g.
  The relative error of the T1 moment (operator along z) is

| g | TDHF `moments` | TDA `moments` |
| ---: | ---: | ---: |
| 0.40 | 4.9e-2 | 3.4e-2 |
| 0.20 | 1.1e-2 | 5.9e-3 |
| 0.10 | 2.7e-3 | 2.7e-3 |
| 0.05 | 6.6e-4 | 1.5e-3 |

  The TDHF error falls quadratically and the TDA error linearly at small
  g. The S1–T1 and T1–T2 elements of `residue` also converge faster than
  linearly. The sums $\sum|\mu|^2$ over the sublevels of T1 in 1e-8 a.u.,
  with TDHF and all roots in `mix`, are

| g | Full CI | `moments` | `response` | `residue` | `unrelaxed` | `projected` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 2.738 | 2.735 | 2.728 | 2.758 | 2.822 | 2.797 |
| 0.20 | 2.463 | 2.428 | 2.399 | 2.459 | 2.769 | 2.680 |
| 1.00 | 4.549 | 2.442 | 4.119 | 11.91 | 9.319 | 7.048 |

  **At full interaction `moments` gives about half the full CI value** in
  this example, and the other models scatter more widely. We attach no
  meaning to the closeness of `response` there. First-order response is
  consistent with TDHF, but this does not make TDHF accurate.
- The linear solve equals an explicit sum over all TDA singlets within
  1e-10. In TDA `unrelaxed` equals the determinant expressions of `soc_td`.
- Relaxed diagonal dipoles equal field derivatives of the excitation
  energies within 1e-6 a.u.
- Moments are independent of the origin within 1e-12 and turn with the
  molecule. Their sum over sublevels is invariant under rotations of the
  triplet components.
- **Open shell.** The matrix for Li agrees with explicit antisymmetric
  three-electron wavefunctions and spin lowering within 1e-4 relative.
  The remaining spin contamination is of similar size. The 2P term splits
  into two and four levels with an unshifted center of gravity. For Na
  with UHF/def2-SVP the splitting is 19.5 cm⁻¹.

- **GPU.** On one A100, TDHF, PBE0 and nonequilibrium C-PCM for H2S/6-31G
  and `open_shell` for Li repeat the CPU energies within 1e-8 Eh. Larger
  systems and timings were not tested.

### Two-body controls and formaldehyde

`tests/test_soc_response.py` builds dense spinor electron-repulsion tensors
independently. It checks the three spin channels and the velocity
commutator to 1e−14 a.u. and the complete unrelaxed CIS matrix, including
both spin flips, to 1e−13 Eh. Extrapolated finite spinor perturbations of
TDA and TDHF agree with the analytic length moments within 1e−13 bohr.
In H₂S/6-31G the second triplet lies about 0.000217 Eh from the first
singlet in the TDHF test. The largest first-order admixture is 2.67
(2.69 with two-body response). Both devices reject that root at the
default limit of 0.1. Include both partners in `mix`.

Run `python -m benchmarks.soc_formaldehyde` or add `--gpu`. The reference
columns are the SCF entries of Vahtras et al., Tables I–II. We truncate
the Roos ANOs to their A and B sizes and select the lowest root of the
specified symmetry. The dense spin-free solve is on the CPU for both
paths. Energies are in Eh and high-temperature lifetimes in seconds.
The last column is the maximum difference in absolute length components
in 10⁻³ bohr, in the paper's axes.

| Geometry | Paper energy | TDHF | Paper lifetime | SOMF | Full BP | Max moment error |
|---|---:|---:|---:|---:|---:|---:|
| A planar | 0.1265 | 0.12634657 | 0.0129 | 0.01277751 | 0.01296894 | 0.00694 |
| A tilted | 0.0823 | 0.08241384 | 0.0215 | 0.02115394 | 0.02140529 | 0.00646 |
| B planar | 0.1251 | 0.12508144 | 0.0139 | 0.01390525 | 0.01408544 | 0.01234 |
| B tilted | 0.0815 | 0.08163794 | 0.0243 | 0.02401426 | 0.02426945 | 0.00782 |

The planar ³A₂ root lies above a positive root of another symmetry.
For the tilted geometries the lowest squared frequency in the whole
triplet space is negative (−0.01547 and −0.01577 Eh²), although the
selected ³A″ roots are real. The benchmark prints the minimum and checks
the lifted eigenvector residual in the whole space. This is a comparison
to the specified SCF stationary point, with no assertion of stability.

The 0.13–1.34% lifetime differences hide a much larger discrepancy for
weak lines. In A tilted the absolute xx component is 0.001539 vs 0.008
in the table's units. The zz values are 3.342025 and 3.341. Equal
populations average **rates**, so the latter dominates. The spin-free
energy differences, up to 0.000153 Eh, predate any choice of SOC operator.
The precise cause is unresolved. The paper specifies contraction sizes,
but we have no original integral or orbital files. No geometry, nuclear
charge or moment has been fitted to these tables.

### Length and velocity

Lifetimes in µs for T1 and T2 of HOBr with TDHF:

| Basis | Operator | Length | Velocity |
| --- | --- | --- | --- |
| def2-SVP | `1e` | 105.9, 69.7 | 50.7, 26.1 |
| def2-TZVPD | `1e` | 103.1, 66.7 | 109.9, 71.3 |
| def2-QZVPD | `1e` | 102.6, 66.0 | 98.4, 64.0 |
| def2-SVP | `exact` | 134.4, 85.4 | 64.0, 32.5 |
| def2-TZVPD | `exact` | 129.9, 81.6 | 138.6, 87.2 |
| def2-QZVPD | `exact` | 129.2, 80.8 | 123.7, 78.3 |

The gauges differ by more than a factor of two in def2-SVP and by 3% to 5%
in def2-QZVPD. The length values change by less than 6% in this series.

### ORCA 7.0.0

`python -m benchmarks.soc_response` compares 27 calculations on H2S, H2CS
and HOBr in def2-SVP with four singlets and four triplets. ORCA is not
needed. The inputs are in the
[data file](../benchmarks/data/soc_response_orca7.json). The comparison
uses `coupling='projected'`, the model that reproduces the ORCA couplings.

- **Operators.** In TDA all seven operators agree with ORCA within
  0.0076 cm⁻¹ for SOC elements and 0.0058 cm⁻¹ for levels. ORCA prints
  elements to 0.01 cm⁻¹. For comparison we supply H 1.0, C 3.6, O 5.6 and
  S 13.6 from the PySCF example. ORCA does not print its charge for Br. A fit of
  this single number to the printed elements gives 30.1. We use it
  for that comparison only and do not include it as a default.
- **Full response.** H2S with TDHF, H2CS with PBE0 and HOBr with both agree
  within 0.0083 cm⁻¹ for elements. The triplet lines agree within
  3.3e-7 and the levels within 0.016 cm⁻¹.
- **Solvent.** HOBr in C-PCM water with equal radii agrees within
  2.7e-5 Eh, 0.55 cm⁻¹ for elements and 5.9 cm⁻¹ for levels. Our own
  excitation energies change by up to 1.4e-4 Eh between 110, 302 and 590
  points per sphere, so the cavity discretization can explain this. A
  common cavity was not tested.
- **A missed root.** With four roots, TDHF in ORCA returns 0.360605 Eh as
  S4 of HOBr. With 5, 6, 8 or 12 roots it finds an additional singlet at
  0.353964 Eh, as our dense solver does. The projected comparison omits
  this root only for this four-root input. See the [root-count audit](ORCA7_DISCREPANCIES.md#hobr-tdhf-root-selection-before-spinorbit-coupling).
- H2CS has a triplet instability in TDHF. ORCA stops there with an error
  and so does our dense solver.

The printed ORCA strengths of weak triplet lines agree with the projected
model, but not with first-order response. Sums over three sublevels:

| Line | ORCA | `projected` | `response` | `moments`, length | `moments`, velocity |
| --- | ---: | ---: | ---: | ---: | ---: |
| H2S T1, TDHF | 6.36e-6 | 6.36e-6 | 6.00e-6 | 8.94e-6 | 7.80e-6 |
| H2S T2, TDHF | 1.19e-5 | 1.19e-5 | 9.24e-6 | 1.67e-5 | 2.07e-5 |
| H2CS T1, PBE0 | 4.13e-5 | 4.13e-5 | 1.03e-5 | 2.74e-6 | 2.19e-6 |
| HOBr T1, TDHF | 4.86e-4 | 4.87e-4 | 1.05e-5 | 7.24e-5 | 1.52e-4 |

For H2CS, all 360 roots per spin change the projected value only to
4.42e-5, so the root window does not explain the difference. The
finite-field tests identify `moments` as the derivative of the TDHF or
TDDFT model, and the full CI test shows a first-order error of the
projected model. They do not show which value is closer to experiment.

## Limits

- Real closed-shell references for `moments` and `mix`. All-electron
  Breit-Pauli SOC without scalar relativity or picture change. No ECP,
  X2C, frozen orbitals, meta-GGA, VV10 or double-hybrid correction.
- `moments` neglects the zero-field splitting. The averaged lifetime
  assumes fast equilibration at high temperature.
- Solvent enters the reference and the linear-response kernel. There are
  no state-specific, cavity-field or refractive-index factors.
- `open_shell` covers a single multiplicity and has been tested for
  atoms with one open shell. [`multiplets`](M3_SOC_MULTIPLETS.md) covers
  additional spin sectors with a dense TDA solver in vacuum.
- The formaldehyde SCF comparison below the equations covers two geometries
  and two bases. It excludes the CAS results and experimental lifetimes.

## Sources

- SOMF operator: Neese, [J. Chem. Phys. 122, 034107 (2005)](https://doi.org/10.1063/1.1829047).
- Effective charges: Koseki, Schmidt and Gordon,
  [J. Phys. Chem. 96, 10768 (1992)](https://doi.org/10.1021/j100205a033) and
  Koseki et al., [J. Phys. Chem. A 102, 10430 (1998)](https://doi.org/10.1021/jp983453n).
  The primary charge tables have yet to be checked. No internal table is used.
- Vahtras et al., [J. Chem. Phys. 97, 9178 (1992)](https://doi.org/10.1063/1.463344),
  [Eqs. (46)–(48), Sec. IV.A and Tables I–II](https://trygvehelgaker.no/Publications/JChemPhys_097_09178_1992.pdf#page=7).
- ORCA 7 manual, sections 5.7.11 (SOC in TD-DFT), 5.27 (SOC operators) and
  5.6.3 (phosphorescence).
