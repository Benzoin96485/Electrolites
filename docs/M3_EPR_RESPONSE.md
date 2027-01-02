# EPR parameters from unrestricted SCF response

`electrolites.epr_response` covers the SCF parts of roadmap items I01, I02 and I03:

- the g matrix of UHF and UKS references,
- the second-order spin–orbit part of hyperfine tensors and its gauge correction,
- the spin–spin and coupled-perturbed spin–orbit parts of the zero-field splitting.

The state-interaction route is separate, see [M2_CAS_QDPT.md](M2_CAS_QDPT.md).

```python
from pyscf import gto, dft
from electrolites import epr_response as epr

mol = gto.M(atom='N 0 0 0; H 0 .8 .62; H 0 -.8 .62', basis='def2-tzvp', spin=1)
mf = dft.UKS(mol, xc='pbe0').run(conv_tol=1e-11, conv_tol_grad=1e-7)

g = epr.g_tensor(mf, origin='giao')          # or 'charge', 'spin', 'nuclear', (x, y, z)
g.g, g.shift_ppm, g.principal, g.axes, g.contributions
a = epr.hyperfine_soc(mf, atoms=[0])         # A[N, spin, nucleus] in MHz, SOC part only
b = epr.hyperfine_gauge(mf, atoms=[0])       # its diamagnetic gauge correction

triplet = dft.UKS(gto.M(atom='O 0 0 0; O 0 0 1.2', basis='def2-tzvp', spin=2), xc='pbe0')
triplet.run(conv_tol=1e-11, conv_tol_grad=1e-7)
d = epr.zfs(triplet, spin_spin='uno')        # D and E in cm^-1
```

Add `a.A` and `b.A` to the Fermi-contact and spin-dipolar tensors of
[`efg_hfc.hfc`](M1_EFG_HFC_BS.md) for the complete tensor. It accepts both
host and device densities. [Hyperfine EPR](M3_ANISO_HYPERFINE_EPR.md)
uses the complete Cartesian tensors for electron–nuclear transition
frequencies and intensities.

## Definitions

Atomic units, $\mu_B=1/2$, electron charge $-1$. The spin Hamiltonian is

```math
H = \mu_B\,\mathbf B\cdot\mathbf g\cdot\mathbf S
  + \sum_N \mathbf S\cdot\mathbf A_N\cdot\mathbf I_N + \mathbf S\cdot\mathbf D\cdot\mathbf S .
```

The first index of `g` belongs to the field, the first index of `A` to the electron spin.
`principal` holds the square roots of the eigenvalues of $\mathbf{gg}^T$ and `axes` the field
directions.

**Spin–orbit operator.** $H_{SO}=\sum_k (i z_k) s_k$ with the real antisymmetric SOMF matrices of
`electrolites.somf` (Neese 2005),

```math
z = \tfrac{\alpha^2}{2}\left(h + J[P] - \tfrac32 K[P]\right).
```

`soc='spin-resolved'` uses the Breit–Pauli mean field of the determinant itself,
$\pm(h+J[P]) + 2J[P_s] \mp 3K[P_\sigma]$ for the two spins. It has no self-interaction and is
consistent with a change of the gauge, but it is not the operator of most published values.

**g matrix.** With $P_s=P_\alpha-P_\beta$ and $P^{(a)}=\partial P/\partial B_a$,

```math
\begin{aligned}
\Delta g^{mass}_{ab} &= -\frac{\alpha^2 g_e}{2S}\,\delta_{ab}\,\mathrm{Tr}(P_s T),\\
\Delta g^{gauge}_{ab} &= \frac{g_e}{2S}\,\mathrm{Tr}\!\left(P_s\,\frac{\partial z_b}{\partial B_a}\right),
\qquad
\frac{\partial z_b}{\partial B_a} =
\frac{\alpha^2}{4}\sum_N \frac{Z_N}{r_N^3}\left(\delta_{ab}\,\mathbf r_N\!\cdot\!\mathbf r_O
 - r_{N,a}\,r_{O,b}\right) + \text{two-electron part},\\
\Delta g^{SOC}_{ab} &= \frac{g_e}{2S}\,\mathrm{Tr}\!\left(P_s^{(a)}\, i z_b\right).
\end{aligned}
```

The perturbed density solves the magnetic coupled-perturbed equations for $\tfrac12 L_a$. All terms
scale with $g_e/2$, as in ORCA. `g_factor=2.` gives the pure Breit–Pauli prefactors.

- `gauge_2e` applies $\mathbf p\to\mathbf p+\mathbf A$ to the two-electron mean field. It also
  contains the response of the SOMF exchange to the field, $-\tfrac32 K[P_s]$ contracted with the
  total $P^{(a)}$, because the mean field follows the density.
- With London orbitals, single contributions depend on the coordinate frame. Only the total is
  invariant. `gauge_2e=False` breaks this invariance.

**Hyperfine tensor.** One response calculation with the three operators $i z_a s_z$ serves all nuclei.
The result is contracted with $\alpha^2 g_N\,\mathbf l_N/(2m_p r_N^3)$ and scaled by $g_e/2$.

**Gauge correction of the hyperfine tensor** (Lang et al. 2020, Eq. 17). The vector potential of the
nuclear moment, $\alpha^2\mathbf M_K\times\mathbf r_K/r_K^3$, also enters the spin–orbit operator. With
the same factor $g_e/2$,

```math
A^{gauge}_{lk} = \frac{g_e}{2S}\,\frac{\alpha^2 g_K}{2m_p}\,\frac{\alpha^2}{4}\,
\mathrm{Tr}\Big(P_s\sum_{A\ne K} Z_A
\frac{\delta_{kl}\,\mathbf r_A\!\cdot\!\mathbf r_K - r_{A,k}\,r_{K,l}}{r_A^3\,r_K^3}\Big),
```

with $k$ for the nuclear moment and $l$ for the electron spin. The integrals are evaluated on atomic
grids. Notes:

- The PSO × SOC term and this term are each gauge dependent. For a distant nucleus both contain a
  part that falls as $R^{-2}$. Only the sum falls as $R^{-3}$.
- The term $A=K$ is left out. Its operator falls as $r_K^{-4}$, and the integral diverges when there is
  spin density at the nucleus. The article applies the formula to nuclei far from the spin density,
  where the term is zero. ORCA leaves it out too: it prints zero for the B and N atoms. For nuclei inside
  the molecule the correction is therefore not complete, and it is small.
- `charges` replaces the nuclear charges, for use with an effective-charge spin–orbit operator.
  Bare charges are consistent with `soc='1e'` only.
- `gauge_2e=True` adds the two-electron mean field of `soc`, as in the g matrix. The nuclear field
  $Z_A\mathbf r_A/r_A^3$ is replaced by minus the field of the electrons with the exchange weight 3/2, and
  the response of the SOMF exchange to the nuclear moment is included. This part is not in the
  article, which uses effective charges. Use it for nuclei outside the electron density; for others the
  electrons of atom $K$ would enter without the nucleus $K$.
- For CAS/RAS roots, [the Kramers operator](M5_KRAMERS_GAUGE.md) contracts
  the ordered electron pairs with transition 2-RDMs. The determinant limit
  is checked against `soc='spin-resolved'` here, with the two axes exchanged.

**Zero-field splitting.** For each spin block, $D_{KL}$ is a prefactor times the second derivative of
the energy with respect to $h_K s_m$ and $h_L s_{-m}$. Prefactors, perturbed densities and coupled
equations are Eqs. (27)–(38) of Neese (2007), with $h_K$ read as the real antisymmetric matrix $z^K$.
In terms of orbital sums for a functional without exact exchange (his Eqs. 39–44):

| block | excitations | `neese` | `pederson-khanna` |
|---|---|---|---|
| `soc_0` | α→α, β→β | $-1/4S^2$ | $-1/4S^2$ |
| `soc_-1` | α→β | $1/2S(2S-1)$ | $1/4S^2$ |
| `soc_+1` | β→α | $1/2(S+1)(2S+1)$ | $1/4S^2$ |

each times $\sum_{ai} z^K_{ai} z^L_{ai}/(\varepsilon_a-\varepsilon_i)$. Exact exchange couples the
equations. For UHF the global spin rotation is a null vector of the spin-flip equations. Their total
source is orthogonal to it, but the separate α→β and β→α sources are not if the reference is spin
contaminated. The module projects this component out. The sum of both blocks is not affected.
The article does not discuss this case.

The article assigns the reverse spin-flip amplitudes to a higher order in the perturbation. Its
Eqs. (36) and (38) are linear in all amplitudes, so they are of first order in $h_K$ whenever exact
exchange is present, and they belong in the second derivative. Like the article, the module keeps them.

The spin–spin part is Eq. (46) of Neese (2007), with $g_e^2/4$ and the kernel $(r^2\delta_{KL}-3r_Kr_L)/r^5$,

```math
D^{SS}_{KL} = \frac{g_e^2}{4}\,\frac{\alpha^2}{4S(2S-1)}\sum_{\mu\nu\kappa\tau}
\left(P^s_{\mu\nu}P^s_{\kappa\tau}-P^s_{\mu\tau}P^s_{\kappa\nu}\right)(\mu\nu|\kappa\tau)_{KL}.
```

`spin_spin='uno'` takes $P_s$ from the 2S singly occupied natural orbitals, `'direct'` from the
unrestricted densities. The direct form is known to be erratic (Sinnecker and Neese 2006).

## Supported range

- Converged molecular UHF and UKS with LDA, GGA, global and range-separated hybrids. Real orbitals.
- London g uses the same functionals on CPU and GPU, including range-separated
  exchange, with conventional, RI-J and RI-JK references. VV10 is excluded.
- The g and hyperfine responses also support [meta-GGAs](#meta-gga-current)
  with density, gradient and kinetic-energy density. This extension excludes
  nonlocal correlation, Laplacian dependence and negative range separation.
  Zero-field splitting retains the LDA, GGA and hybrid limit.
- For [equilibrium PCM](#solution-orbitals-and-london-phases) the g,
  hyperfine SOC and hyperfine gauge responses require an all-electron
  determinant. This extension excludes spin-flip response.
- Refused: ROHF/ROKS, X2C and external fields for g, ECPs for g and for the hyperfine
  coupling of the ECP nucleus. SOMF needs a spin–orbit ECP elsewhere.
- PySCF returns `HF1e` for one-electron UHF. The core Fock enters both
  the stationarity check and the response, including for RI-J and RI-JK.
  See the [core diagonalization control](M3_NMR.md#one-electron-references).
- This module omits picture-change effects and property gradients.
  For correlated g see [RI-MP2 and double hybrids](M3_MP2_MAGNETIC.md)
  and [coupled-cluster response](../electrolites/cc_magnetic.py).

## Solution orbitals and London phases

Converge a UHF or UKS reference with the solvent attached, as in the
[magnetic PCM example](M3_MAGNETIC_DIELECTRICS.md). On these orbitals:

```python
from electrolites import epr_response as epr
g = epr.g_tensor(mf, origin="giao")
soc = epr.hyperfine_soc(mf, atoms=[0])
gauge = epr.hyperfine_gauge(mf, atoms=[0])
```

Gaussian sampling supports unfrozen C-PCM, COSMO, IEF-PCM and SS(V)PE
with direct, RI-J and RI-JK integrals. A point-solute C-PCM calculation
requires direct SCF. Use a SWIG or ISWIG cavity on the calculation
backend. The continuum contributes a **scalar electrostatic potential**
to the SCF. Spin-orbit and gauge operators use the solute charges and
densities. The model has no magnetic currents or SOC on the cavity.

The magnetic density is imaginary and antisymmetric, so its scalar
surface potential is zero. Under a uniform field in a London basis
the fixed-density Fock derivative includes
$\sum_p q_{s,p} V_p^B$ for the stationary charges $q_s$ and the
phase derivatives of the surface potential matrices $V_p$. This
term vanishes for a common origin or a local magnetic operator in a
fixed basis. The ground-state orbital energies and the Fock matrix
used for the stationarity check retain the PCM contribution in every
case. For meta-GGAs the induced current still enters all magnetic
response equations.

```sh
python -m benchmarks.epr_pcm --step .001
python -m benchmarks.epr_pcm --step .0005
python -m pytest -q tests/test_epr_pcm{,_gpu}.py
```

The [finite-field check](../benchmarks/epr_pcm.py) recomputes the
reaction field at each iteration of a complex UHF calculation with
Cartesian London expansions. Thirteen NH₂/STO-3G cases at $\epsilon=5$
combine four Gaussian models with three SCF interactions and include
one direct point-solute control. At field increments of 0.001 and 0.0005
a.u., the largest discrepancies are 1.64e−14 a.u. for the fixed-density
Fock derivative, 2.76e−9 for the density derivative and 2.79e−6 ppm
for the sum of the one- and two-electron SOC terms. Retaining solution
orbitals but removing the PCM phase from the source increases the SOC
error to 2.83–3.17 ppm.

Five [UKS controls](../tests/test_epr_pcm.py) cover TPSS, CAM-B3LYP,
PBE0, TPSSh and r²SCAN on a (20, 50) grid. Complex SCF with a uniform
field or a local perturbation checks the SOC terms at London and common
origins, the orbital hyperfine tensor and the induced exchange part
of the two-electron gauge correction. The largest differences in the
projected components are 8.56e−5 ppm and 3.35e−9 MHz. The tests also
check translation, the vacuum limit at unit dielectric and preservation
of the stored equilibrium charges.

## Meta-GGA current

`g_tensor`, `hyperfine_soc` and `hyperfine_gauge` use the
[spin-resolved Dobson variable](M3_MP2_MAGNETIC_DH.md)
$\tilde\tau_s=\tau_s-|\mathbf j_s|^2/(2\rho_s)$ with real reference
orbitals. The first derivative of the current with respect to the
imaginary density generates a response potential. In a London basis
the magnetic phases also change the current at fixed AO density.
[The grid code](../electrolites/_london_tau.py) handles both contributions.
The common-origin Zeeman, spin–orbit and local nuclear operators leave
the basis fixed and require only the induced term. In `hyperfine_gauge`
this response enters the exchange correction for `gauge_2e=True` and
`soc="exact"`.

The [XC energy check](../benchmarks/epr_current.py) applies a magnetic
field $b$ and changes the spin density matrices to $P_s+i u D_s$ with
$D_s$ antisymmetric. It evaluates the full complex phases, mechanical
momenta and currents on the UKS grid. Differences at 0.002 and 0.001
a.u. measure $\partial_b\partial_u E_\mathrm{xc}$ and
$\partial_u^2 E_\mathrm{xc}$ independently. The largest absolute
errors for the two derivatives are $1.44\times10^{-9}$ and
$2.02\times10^{-9}$ in atomic units.

The [finite-field tests](../tests/test_epr_current.py) reoptimize
complex orbitals under the field and two different SOC perturbations
at 0.0005 and 0.00025 a.u. The latter perturbations are amplified by
$10^4$ before differentiation. Both checks use the NH₂ doublet in
STO-3G and a small (20, 50) grid for numerical verification.
The six cases cover conventional TPSS and TPSSh, RI-J TPSS, RI-JK
r²SCAN and both fitting choices for a hybrid with 60% exact exchange,
40% TPSS exchange and 70% TPSS correlation. The following errors are
maxima for one perturbation direction and all three output axes.

| Observable | Largest absolute difference |
|---|---:|
| SOC part of London g | 8.42e-5 ppm |
| SOC part of common-origin g | 8.12e-5 ppm |
| Nitrogen SOC hyperfine | 3.17e-9 MHz |
| Induced exchange in its gauge correction | 3.04e-9 MHz |

The tests also check rigid translation, the zero-correlation
limit of the RI-MP2 response, and CPU/A100 agreement.
These comparisons isolate the response equations on the same small
grid. A converged property calculation needs a basis and grid study.

```sh
python -m benchmarks.epr_current --method ri-jk --xc r2scan
python -m pytest -q tests/test_epr_current.py tests/test_epr_current_gpu.py
```

## Fitted London g

```python
from pyscf import gto, scf
from electrolites import epr_response, mp2_magnetic

mol = gto.M(atom="N .1 0 0; H 0 -1.51 1.13; H .19 1.51 1.13",
            unit="bohr", basis="6-31g", spin=1)
mf = scf.UHF(mol).density_fit(auxbasis="weigend", only_dfj=False)
mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
g = epr_response.g_tensor(mf, origin="giao")
scaled = mp2_magnetic.g_tensor(mf, origin="giao", frozen=1,
                               c_os=1.2, c_ss=.4, auxbasis="def2-svp-ri")
```

### Fixed-density diagnostic

Earlier revisions accepted fitted references in `epr_response.g_tensor`
but formed the explicit field derivative with conventional four-centre
integrals. The induced response used the fitted reference. The two
parts then differentiated different Fock operators. This affected London
orbitals. A common origin has no explicit phase derivative of the ERIs.
The corrected [source](../electrolites/nmr.py) forms the derivative
with the SCF fit for J and, where requested, K. RI-J uses direct exchange.
The [London phase on the real auxiliary basis](M3_MP2_MAGNETIC.md#fitted-shielding)
is zero. A correlated calculation uses a separate correlation fit, and
the selected SOMF and gauge operators retain their original definitions.

The [control](../benchmarks/epr_ri.py) reproduces the old explicit
derivative on the same canonical orbitals. A separate complex calculation
expands each London orbital in Cartesian shells and integrates ordinary
Gaussians. It evaluates the Fock matrix at the original AO density,
then reoptimizes the two spin densities. Finally, it perturbs the
spin-orbit operator at fixed zero-field SOMF to check the mixed
energy derivative of the SOC contributions. The latter excludes the
gauge and mass terms. The total shift change in the last column includes
the induced SOMF exchange response.

For the NH₂ doublet and 6-31G with the `weigend` fit, using steps
$5\times10^{-4}$ and $2.5\times10^{-4}$ in atomic units, maximum
absolute differences are

| SCF | Old Fock slope | Corrected slope | Old SOC (ppm) | Corrected SOC (ppm) | Change in total shift (ppm) |
|---|---:|---:|---:|---:|---:|
| RI-J | 6.31e-5 | 4.28e-15 | 0.02036 | 2.44e-5 | 0.02139 |
| RI-JK | 6.22e-5 | 5.17e-15 | 0.14978 | 2.35e-5 | 0.15005 |

The [recorded values](../benchmarks/data/epr_ri.json) also cover STO-3G,
`def2-universal-jkfit` and two fourfold larger steps. Across the eight
fine-step checks the largest discrepancy in the projected frozen-core
scaled RI-MP2 SOC correction is $6.16\times10^{-6}$ ppm. Larger steps
give $1.22\times10^{-3}$ ppm. The data isolate an implementation error
in the former Electrolites path independently of any ORCA convention.

SOC hyperfine response has a fixed AO basis. It perturbs the spin-orbit
operator and contracts the first-order density with the nuclear moment.
It has no explicit phase derivative of J or K. Six additional checks on
NH₂ with UHF, CAM-B3LYP and B2PLYP orbitals and both fitting choices
use independent complex SCF densities and canonical RI-MP2 energy
differences. Both projected SOC hyperfine contributions agree within
$10^{-5}$ MHz absolute and $10^{-6}$ relative tolerance.

### Fitted exchange for antisymmetric densities

An odd response has $D_{pq}=-D_{qp}$ after removing the imaginary
unit. Its Coulomb contraction is zero by pair symmetry. In GPU4PySCF
1.8.1, the RI-JK path through `gen_response(hermi=2)` can double
one triangle of this density and return a spurious Coulomb potential.
For the [antisymmetric-density check](../benchmarks/epr_ri_odd.py)
on NH₂/STO-3G with `weigend`, the CPU maximum response is 0.79311917.
The maximum discrepancy from that response on the A100 was 2.58766103.
In London g, even after correcting the explicit derivative, the
largest absolute CPU/GPU differences in the two-electron gauge
contribution were 51.05, 56.50 and 65.42 ppm for UHF, B2PLYP orbitals
and CAM-B3LYP, respectively.

EPR now applies the exchange-only magnetic response of the fitted
reference, including the long-range term. The same issue can affect
SOC hyperfine and other odd responses without any London basis motion.
The [GPU tests](../tests/test_epr_ri_gpu.py) compare individual g
contributions and the SOC hyperfine tensor with CPU results. To inspect
the installed backend directly, run `python -m benchmarks.epr_ri_odd`.
The native backend residual can change between releases.

```sh
python -m benchmarks.epr_ri --basis 6-31g --fit weigend
python -m benchmarks.epr_ri --basis 6-31g --fit weigend --only
python -m benchmarks.epr_ri --matrix
python -m pytest -q tests/test_epr_ri.py tests/test_epr_ri_gpu.py
```

## Validation

`python -m pytest tests/test_epr_response.py` (about 20 s on 4 threads). With a GPU it also compares
the three properties of UHF, PBE0 and CAM-B3LYP references with the CPU (one small molecule).

| check | result |
|---|---|
| H 1s against the Dirac $g=\tfrac23[1+2\sqrt{1-\alpha^2}]$ | within 0.002 ppm of −35.50 ppm (`1e`, `spin-resolved`) |
| Integrals of all gauge terms, common origin and London, against quadrature (separate check, OH with a random density) | 1e-6 relative or better |
| Orbital Zeeman × SOC against complex GHF/GKS in a finite field, two steps | quadratic error, 0.02 ppm after extrapolation |
| PSO × SOC against GHF/GKS with finite SOC, two steps | quadratic error, below 1e-4 MHz after extrapolation |
| H₂⁺, `1e`: PSO + gauge at R = 6.7, 13.4, 26.8 bohr against $\frac{\alpha^2\gamma}{2R^3}(3\hat R\hat R^T-1)\Delta g$ (article, Eq. 14) | relative error 0.079, 0.019, 0.005; without the gauge term 0.87 at all distances |
| He₂⁺, exact and spin-resolved mean field, R = 26.8 bohr, same check | 0.008 with `gauge_2e`; 0.40 and 0.57 with bare charges |
| Local gauge transformation of the nuclear vector potential, H₂⁺ | changes of both terms cancel to 5e-5 |
| Spin-flip densities against GHF/GKS with $z s_x$ | 1e-4 relative after extrapolation |
| H₂⁺ near the basis limit: two origins and London orbitals | equal within 0.002 ppm |
| Translation with London orbitals, UHF CH₂ | 2e-7 ppm in the total (single terms change by up to 42 ppm) |
| Rotation, UHF CH₂ | 1e-3 ppm, 1e-6 MHz, 1e-6 cm⁻¹ (test limits) |
| Pure functional against explicit orbital sums | 1e-8 cm⁻¹ |
| PBE0 against dense solutions of Eqs. (33)–(38) of Neese (2007) with the prefactors of Eqs. (27)–(29) | 1e-7 cm⁻¹ |
| O₂, def2-TZVPP, against Table I of Neese (2007) | see below |
| Spin–spin term against `spin_spin.integrals` for a triplet | 1e-14 hartree |
| Mass and gauge terms against pyscf-properties, `SSO+SOO` | 1e-5 ppm |

**Size of the gauge error.** CN, PBE, perpendicular shift in ppm, SOMF, uncontracted aug-cc-pVQZ:
−1920.9 with an origin between the nuclei, −1924.2 with the origin displaced by about 3 bohr and
−1919.4 with London orbitals. In def2-SVP with UHF, common origins and London orbitals differ by up
to 90 ppm for NH₂, 150 ppm for H₂CO⁺ and 103 ppm for CN. Use London orbitals in small bases.

**SOMF and self-interaction.** SOMF leaves a spurious gauge term of 11 ppm in the hydrogen atom.
`spin-resolved` gives zero. Both operators differ by 15 ppm for the perpendicular
and 77 ppm for the parallel shift of CN in the calculation above.

**Published values.** Table I of Neese (2007) lists D of O₂. With def2-TZVPP, exact SOMF and an
assumed bond length of 1.2075 Å the module gives, in cm⁻¹:

| | UHF | LSDA | BLYP | B3LYP | BHLYP | BP86 | BP86, Pederson–Khanna |
|---|---|---|---|---|---|---|---|
| D, this module | 2.85 | 3.36 | 3.18 | 3.21 | 3.17 | 3.15 | 2.37 |
| D, article | 2.84 | 3.37 | 3.19 | 3.18 | 3.12 | 3.10 | 2.37 |

The spin–spin part is 0.02 to 0.04 lower and the α→β block 0.02 to 0.08 higher than in the article,
so the totals agree partly by cancellation. The article used a one-center
approximation for the SOMF exchange, and its bond length was not found in the text. The
effect of each was not separated.

## Comparison with ORCA 7.0.0

`python benchmarks/epr_response.py` compares with
[stored results](../benchmarks/data/epr_response_orca7.json): NH₂, H₂CO⁺, CN, TiF₃, CH₂, O₂ and CrF₃
in def2-SVP with exact SOMF integrals and UHF, PBE, PBE0 or ωB97X.

| quantity | largest difference |
|---|---|
| mass, one-electron gauge and SOC terms, light molecules, same origin or London | 0.06 ppm (ORCA prints 0.1 ppm) |
| SOC terms of TiF₃ (−330 000 and +177 000 ppm) | 70 and 38 ppm, 3e-4 relative |
| $A^{SOC}$, light molecules / TiF₃ | 5e-5 / 2.1e-3 MHz |
| D, Neese, spin–spin and SOC blocks, CH₂ and O₂ | 1e-6 cm⁻¹ |
| D, Neese, CrF₃ | total 3.4e-5 cm⁻¹, single blocks 2.3e-4 cm⁻¹ |

For UHF, ORCA's values along the two equivalent in-plane axes of TiF₃ differ by 20 ppm, which limits
the comparison. For PBE and PBE0 the TiF₃ energies differ by 7e-5 to 9e-5 hartree. Different grids are
the likely reason for this and for the larger g differences, but this was not tested.

**Hyperfine gauge correction.** `python benchmarks/epr_response.py gauge` compares NH₂, H₂CO⁺, CN and
TiF₃ with [stored values](../benchmarks/data/hyperfine_gauge_orca7.json). ORCA was run with the
artificial prefactor P = 1e6 MHz bohr³ to print more digits (P is 38.6 for ¹⁴N, 533.6 for ¹H).

| | largest gauge term / MHz | largest difference / MHz |
|---|---:|---:|
| NH₂, UHF | 21.87 | 1.1e-4 |
| H₂CO⁺, UHF | 14.62 | 6e-5 |
| CN, PBE0 | 5.98 | 5e-5 |
| TiF₃, UHF | 9.99 | 4e-4 |

With the real prefactor of ¹H the correction in NH₂ is at most 0.012 MHz. ORCA's SCF module uses the
bare charges for every spin–orbit operator that was tried, also with `hfcgaugecorrection_zeff true`,
its default. The numbers did not change with this keyword. With a screened spin–orbit operator this
combination is not gauge invariant, see the He₂⁺ test. The state-interaction module of ORCA uses
effective charges instead, see [M5_DCDCAS.md](M5_DCDCAS.md).

Differences with a known origin:

1. **Two-electron gauge term.** ORCA replaces it by screened nuclear charges and prints this choice
   (`Zeff (2-electron approx.)`). For H, C, N and O, Koseki's charges reproduce it within 0.05 ppm.
   `gauge_2e` here is the
   exact term with the density response and differs from it by up to about 120 ppm (NH₂, UHF).
   The charges for fluorine and the metals were not compared.
2. **Off-diagonal gauge terms.** With an origin off the axis of CN, ORCA's gauge term appears in
   element (x, z) and its response term in (z, x). They must cancel for a linear molecule in a
   complete basis. Here both are in (z, x), for example −25.0 and +25.4 ppm for UHF with the
   one-electron operator. ORCA's gauge contribution therefore appears transposed. The effect on
   principal values is of second order, and it vanishes for symmetric origins.
3. **Translation with London orbitals.** Moving NH₂ (UHF, def2-SVP) by (2, −1, 3) bohr changes $g_{xx}$ of
   ORCA by +2.4 ppm by default and by −2.6 ppm with `do_giao_soc2el true`. The totals here do not change.
4. **Centre of spin density.** For planar C₂ᵥ NH₂, ORCA prints an origin with a component of
   0.022 bohr along the H–H direction, which symmetry excludes. The first moment of $P_s$ used here has
   none. The [magnetic-origin controls](M6_CC_MAGNETIC.md#why-the-g-tensor-origin-matters)
   reproduce the printed coordinates with the elementwise modulus of the SCF AO spin-density
   matrix. These coordinates fail a rigid rotation test. With the same numerical origin the
   response terms are reproduced.
5. **Pederson–Khanna with exact exchange.** ORCA contracts only the directly driven spin-flip
   amplitudes. This was reproduced for O₂. The module keeps the coupled reverse amplitudes too. This is
   the generalization that Neese (2007) proposes in the text after Eq. (45): Eqs. (27)–(29) with $\pm1/4S^2$. The results agree without exact exchange and differ by up to 0.10 cm⁻¹ in D
   (CrF₃, UHF).

## Not checked

Molecules with more than four atoms, elements beyond chromium, RI-SOMF(1X) values against ORCA,
the UHF projection of the spin-flip sources for strongly contaminated references against a second
program, and comparison with experiment.

## Sources

- F. Neese, J. Chem. Phys. 115, 11080 (2001), [10.1063/1.1419058](https://doi.org/10.1063/1.1419058): g by CP-SCF.
- F. Neese, J. Chem. Phys. 122, 034107 (2005), [10.1063/1.1829047](https://doi.org/10.1063/1.1829047): SOMF.
- F. Neese, J. Chem. Phys. 127, 164112 (2007), [10.1063/1.2772857](https://doi.org/10.1063/1.2772857): CP zero-field splitting.
- M. R. Pederson, S. N. Khanna, Phys. Rev. B 60, 9566 (1999), [10.1103/PhysRevB.60.9566](https://doi.org/10.1103/PhysRevB.60.9566).
- S. Sinnecker, F. Neese, J. Phys. Chem. A 110, 12267 (2006), [10.1021/jp0643303](https://doi.org/10.1021/jp0643303): spin–spin term.
- L. Lang, E. Ravera, G. Parigi, C. Luchinat, F. Neese, J. Phys. Chem. Lett. 11, 8735 (2020),
  [10.1021/acs.jpclett.0c02462](https://doi.org/10.1021/acs.jpclett.0c02462) gives the hyperfine gauge correction.
  [Supporting information](https://doi.org/10.1021/acs.jpclett.0c02462.s001),
  Eqs. S3–S8 give the effective-charge Hamiltonian, minimal coupling and field derivatives.
- S. Koseki, M. W. Schmidt, M. S. Gordon, J. Phys. Chem. 96, 10768 (1992), [10.1021/j100205a033](https://doi.org/10.1021/j100205a033): effective charges.
