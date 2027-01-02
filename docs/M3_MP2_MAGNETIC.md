# D04 · Magnetic response of RI-MP2 and double hybrids

[Implementation](../electrolites/mp2_magnetic.py) · [tests](../tests/test_mp2_magnetic.py) · [ORCA inputs and raw components](../benchmarks/data/mp2_magnetic_orca7.json)

This module differentiates $E_\mathrm{SCF}+c_\mathrm{OS}E_\mathrm{OS}+c_\mathrm{SS}E_\mathrm{SS}$
on real canonical orbitals. Both factors default to one. The orbital preparation,
three-index densities and ground-state Z-vector are shared with the
[static electric polarizability](M3_MP2_POLARIZABILITY.md). See
[double-hybrid response](M3_MP2_MAGNETIC_DH.md) for KS orbitals, the explicit
XC derivative and ORCA 7.0.0 translation and request-order tests.
The [fitted shielding](#fitted-shielding) path supports RI-J and RI-JK
references including open shells. The [one-electron limit](M3_NMR.md#one-electron-references)
of `HF1e` has zero pair energy and returns the SCF shielding and g tensor.
For conventional MP2, a moving local
origin or ring NICS see [closed-shell shielding and NICS](M3_MP2_SHIELDING.md).
The [MP2 EFG derivatives](M3_MP2_EFG.md) include contact density and
quadrupole slopes along Cartesian and mass-normalized coordinates.
[MP2 magnetizability](M3_MP2_MAGNETIZABILITY.md) differentiates the energy
twice with respect to the field. [Conventional MP2 VCD](M3_MP2_VCD.md)
and [RI-MP2 VCD](M3_MP2_RI_VCD.md) use magnetic wavefunction derivatives
and include a separate analytic nuclear Hessian and IR spectrum.

```python
from pyscf import gto, scf
from electrolites import mp2_magnetic as mag

mol = gto.M(atom="N 0 0 0; H 0 -.8 .6; H .1 .8 .6", basis="def2-svp", spin=1)
mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
opts = dict(frozen=1, auxbasis="def2-svp-ri")
sigma = mag.shielding(mf, **opts)
p = mag.relaxed_density(mf, **opts)
v = mag.efg(mf, **opts)
g = mag.g_tensor(mf, mean_field="relaxed", **opts)
a = mag.hyperfine(mf, mean_field="relaxed", **opts)
dia = mag.hyperfine_gauge(mf, **opts)
```

Use `scf.RHF` for closed shells and `.to_gpu()` before `.run()` for a GPU.
A GPU4PySCF DF-MP2 object can supply the reference, auxiliary basis, scaling
and frozen orbitals in place of explicit settings.

| Quantity | Convention |
|---|---|
| `shielding` | Orbital part only, ppm, `[site, field, moment]`. Select zero-based `atoms` or `points` in bohr. `total = dia + para = scf + corr`. |
| `origin` of `shielding` or `g_tensor` | `'giao'` (default) uses London orbitals. For a common origin use three coordinates in bohr, `'nuclear'`, `'charge'` or `'spin'`. Electronic centroids use the signed SCF density. The common-origin value depends on the origin at finite basis size. |
| `relaxed_density` and `efg` | Total AO density for RHF/RKS, separate alpha/beta for UHF/UKS, including the reference. The field gradient includes electrons and the other nuclei, in atomic units. |
| `g_tensor` | `g` is dimensionless, `shift_ppm` and contributions in ppm, `[field, spin]`. |
| `hyperfine` | MHz, `[spin, nuclear moment]`. `A` contains FC and SD. With SOC, `A_total = A + A_orb`. `soc=None` skips the orbital term. `g_factor` scales all contributions. |
| `hyperfine_gauge` | Separate `.A` in MHz. Intersite one-electron term with bare charges by default, for use with one-electron SOC. A caller can supply a consistent effective-charge model. The divergent point-nucleus self term is excluded. |

The EPR functions require an unrestricted reference with positive spin. `soc='exact'`
means the full integrals for the spin-orbit **mean field**. It does not evaluate
a correlated two-particle SOC density. `mean_field='scf'` keeps its source at
the SCF level. `'relaxed'` includes the MP2 density there. In either case the
source follows the field in the g response. The default `gauge_2e=True` combines
the two-electron gauge derivative and the induced exchange of the mean field.
Switching this part off can spoil translation invariance. See the
[EPR operators](M3_EPR_RESPONSE.md) for the conventions. The intersite HFC
gauge term has no two-electron counterpart here and is returned separately.
Open-shell orbital shielding excludes the temperature-dependent spin term.

## Domain and cost

Use an all-electron nonrelativistic molecule in vacuum with a field-free
Hamiltonian and integer RHF/RKS or UHF/UKS occupations. London shielding
and [EPR g tensors](M3_EPR_RESPONSE.md#fitted-london-g) accept conventional,
RI-J and RI-JK SCF references. Density fitting of the MP2 part is independent
of that choice. Frozen **occupied** orbitals may be listed separately per spin.
A frozen/active separation below $10^{-3}$ hartree is rejected before either
Z-vector solve. This boundary differs from degeneracies within a single space,
which are allowed. ROHF, frozen virtuals, the spin-resolved determinant SOC,
ECPs, X2C, solvent and dynamic polarizabilities are outside this scope.

The CPU path uses NumPy and PySCF. GPU references use CuPy, GPU4PySCF RI
transforms, exchange and response solves. The three-centre London derivatives
and some AO operators use host libcint. The intersite integral and final small
tensors are evaluated on the host. Storage includes the spin-pair amplitudes
$O(o^2v^2)$ and several $O(ov\,n_\mathrm{aux})$ arrays. AO integrals are
batched. The amplitudes must fit in memory. Keeping the internal Fock blocks
can cost $O(N^6)$.

## Fitted shielding

[SCF field derivative](../electrolites/_london_df.py) ·
[finite-field checks](../tests/test_ump2_ri_shielding.py) ·
[GPU checks](../tests/test_ump2_ri_shielding_gpu.py)

```python
mf = scf.UHF(mol).density_fit(auxbasis="weigend", only_dfj=True)
mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
s = mag.shielding(mf, atoms=[1, 0], auxbasis="def2-svp-ri", frozen=1,
                  c_os=1.2, c_ss=1/3, magnetization={0: "charge"})
```

`only_dfj=True` fits the Coulomb interaction and keeps exchange exact.
Set it to `False` for a joint SCF fit. The second auxiliary basis in
`shielding` applies to the independent perturbation energy. For GPU4PySCF
RI-J use the [fastdfj patch](README_fastdfj.md) before SCF.

`magnetization` follows the [fixed probe convention](M3_MP2_GAUSSIAN_MOMENTS.md).
Use `"point"` by default, `"charge"` for the nuclear charge distribution or
a positive Gaussian exponent in bohr$^{-2}$. A mapping addresses absolute
atom indices, including for reordered subsets. With `points` its keys are
point indices and `"charge"` is unavailable. The result gives the selected
`magnetization_exponents` in order, zero for point moments. Both
`scf` and `corr` have `_dia` and `_para` components with the same axes.

Write $V$ for the auxiliary Coulomb metric, $B_{ijP}$ for a real
three-centre integral, $X=V^{-1}B^T$ and $iL$ for its orbital phase
derivative. The metric has no magnetic derivative. For a symmetric density
$D$ the explicit imaginary parts, divided by $i$, are

```math
J'_{ij} = \sum_{Pkl} L_{ijP} X_{P,kl}D_{lk},
\quad K' = T-T^T,
\quad T_{il}=\sum_{Pjk} L_{ijP}D_{jk}X_{P,kl}.
```

The second phase in $J'$ cancels by antisymmetry. Evaluate these terms on
the SCF density for the field response and on the relaxed correction for
the derivative of the Z-vector. The induced exchange still uses the
reference's own kernel. An erf exchange fit has its own metric and
three-centre integrals. In RI-J both full and long-range exchange use
direct four-centre derivatives. Phase integrals are batched on the host
with contractions on the selected device. A fitted K retains a packed
$N_\mathrm{aux} N(N+1)/2$ block on the host. For J alone only the
auxiliary charges persist between batches.

```sh
python -m benchmarks.ump2_ri_shielding --method ri-j --width 2.5
python -m benchmarks.ump2_ri_shielding --method ri-jk --c-os 0 --c-ss 1
```

The independent check reoptimizes complex unrestricted orbitals at
opposite moments and two field magnitudes (0.002, 0.001 a.u.). It
expands London phases in Cartesian shells, integrates the point
interaction by parts or a Gaussian vector potential on a real-space grid
and transforms complex four-index integrals with arbitrary MO phases.
For the NH₂ doublet in STO-3G, the 36 combinations of conventional,
RI-J or RI-JK SCF, common or London gauge, point or Gaussian probes,
and frozen-core scaled, all-electron OS or frozen-core SS energies had
maximum projected differences of $7.97\times10^{-7}$ ppm (SCF) and
$5.23\times10^{-8}$ ppm (correlation). Ten additional RKS/UKS tests
include CAM-B3LYP, RSX-QIDH, hybrid TPSS, LDA and B2PLYP orbital
references at specified test weights. Complex energy slopes agree
within $4\times10^{-5}$ ppm for both SCF and correlation.

## Response equations

A magnetic field or a spin–orbit operator is imaginary, so each first-order matrix is $i$ times a real
one. With orbitals $C(1+iu)$ and the first-order overlap $is$,
orthonormality requires $u-u^T=-s$. The Fock matrix in this basis changes by $i\varphi$,

```math
\varphi_{pq}=(\varepsilon_p-\varepsilon_q)u_{pq}-\varepsilon_q s_{pq}+h_{pq}.
```

Here $h$ holds the London derivative of the Fock matrix and the induced
exchange and current terms. The coupled-perturbed SCF
equations are $\varphi_{ai}=0$. We take $u=-s/2$ within the active occupied and within the virtual orbitals and keep
$\varphi_{ij}$ and $\varphi_{ab}$, so degenerate orbitals cause no singularity. Frozen and active orbitals are
separated by $\varphi_{fi}=0$.

The fitted integrals are $B^P_{ai}(\mathbf B)$, where the orbital pair carries the phase and the
auxiliary function does not:

```math
(\mu\nu|P)^{(1)}=\tfrac{i}{2}\left[(\mathbf R_\mu-\mathbf R_\nu)\times(\mu\,\mathbf r\,\nu|P)\right].
```

The RI-MP2 energy of this model does not depend on the gauge origin. With $t^{(1)}=i\tau$,
$b$ for the first-order $B$ and $D=\varepsilon_i+\varepsilon_j-\varepsilon_a-\varepsilon_b$,

```math
D\,\tau_{iajb}=\sum_P(b^P_{ai}B^P_{bj}+B^P_{ai}b^P_{bj})
+\sum_c(\varphi_{ac}t_{icjb}+\varphi_{bc}t_{iajc})-\sum_k(\varphi_{ki}t_{kajb}+\varphi_{kj}t_{iakb}).
```

The first-order density blocks are antisymmetric, for example
$p_{ca}\propto\sum(\tau_{c}\tilde t_{a}-t_{c}\tilde\tau_{a})$. The perturbed Z-vector equation is the
derivative of the unperturbed one,

```math
(\varepsilon_a-\varepsilon_i)p_{ai}+K[p]_{ai}
+[\varphi,P]_{ai}+\tfrac12(m_{ai}+m_{ia})+G[P]^{(1)}_{ai}=0,
```

with the relaxed density $P$, the first-order orbital derivative $m$ of the
MP2 functional and the first-order response potential of $P$ without $p_{ai}$. $G[P]^{(1)}$ includes the London
derivative of Coulomb and exchange integrals and the derivative of the
exchange-correlation kernel applied to $P$. The spin occupancy factor is
absorbed into the response operators here. The shielding is

```math
\sigma=\mathrm{Tr}\,D\,h^{(B,m)}+\mathrm{Tr}\,D^{(B)}h^{(m)},\qquad
D^{(B)}=iC\left(uN-Nu^T+p\right)C^T,
```

where $N$ is the occupation matrix plus $P$. Three such equations serve all nuclei. For g the
same density is contracted with the spin–orbit operator, plus the mass and gauge terms of the
[SCF module](M3_EPR_RESPONSE.md) with the relaxed spin density. For the hyperfine term the spin–orbit operator is the perturbation.

For a common origin $O$, put $u=r-R_K$ and $v=r-O$. The mixed term from
$\tfrac12(p+A_B+A_m)^2$ comes from
$(B\times v)\cdot(m\times u)/(2|u|^3)$. The two tensor indices are fixed by
this scalar product. For a displacement $O\mapsto O+\delta$,
with $f=\int\rho\,u/|u|^3\,dr$,

```math
\sigma^{\rm dia}_{ab}
=\frac{\alpha^2}{2}\int\rho(r)
\frac{(u\cdot v)\delta_{ab}-u_a v_b}{|u|^3}\,dr,\qquad
\Delta\sigma^{\rm dia}_{ab}
=-\frac{\alpha^2}{2}[(f\cdot\delta)\delta_{ab}-f_a\delta_b].
```

The tests evaluate the first identity by quadrature and obtain $f$ by
integration by parts for an independent check of the second. The paramagnetic
correlation term is checked against complex finite-field energies using the
orbital Zeeman and nuclear PSO perturbations in a fixed real AO basis.

## Equation sources

- G. L. Stoychev, [Bonn dissertation, 2022](https://d-nb.info/125677037X/34),
  p. iii and pp. 16–23, Eqs. (2.71)–(2.124). The author identifies the
  [2018 article](https://doi.org/10.1021/acs.jctc.8b00624) as a source
  adapted with permission. Eqs. (2.75), (2.86), (2.100)–(2.103) cover
  spin scaling, Z-density normalization and core rotations. Eqs. (2.107)–(2.122)
  give the shielding, amplitude derivative, both RI factors and perturbed orbital
  stationarity. We use (2.111) within *all* active and virtual blocks and retain
  the internal Fock terms in (2.113), including degenerate shells.
- V. A. Tran, [Bonn dissertation, 2023](https://d-nb.info/1382643365/34),
  pp. 37–41 and 47–50, Eqs. (3.33)–(3.44) and (5.1)–(5.13), for the
  EPR partition and unrestricted RI response underlying the
  [2020 article](https://doi.org/10.1063/5.0013799).
  The code solves directly for the density block $Z/2$ in (5.8). The
  unlike-spin pair contributes to both spins. A like-spin pair uses a
  half-weighted antisymmetrized contraction. The Z-vector uses the SCF
  kernel, so a conventional reference uses full Coulomb and exchange.
  Tran also describes an RIJ-DX option in the implementation discussion.
- S. Burger, F. Lipparini, J. Gauss and S. Stopkowicz,
  [author manuscript](https://arxiv.org/pdf/2106.04658), pp. 2–3,
  Eqs. (1)–(16), for the closed-shell density, perturbed Z-vector and
  shielding. Here the field-independent auxiliary metric implements RI.
  There is no pivoted Cholesky approximation to the four-index integrals.
- L. Lang et al., [J. Phys. Chem. Lett. 11, 8735 (2020)](https://doi.org/10.1021/acs.jpclett.0c02462),
  p. 8739, Eq. (17), and [SI](https://doi.org/10.1021/acs.jpclett.0c02462.s001),
  pp. S2–S3, for the remote HFC term. The density contraction is shared
  with [the CC implementation](M6_CC_MAGNETIC.md).

## Numerical checks

The independent energy code builds explicit complex four-index SCF Fock
matrices and refits three-index integrals on the perturbed canonical
orbitals. It uses no amplitude derivative or Z-vector. Two-step central
differences check the mixed derivatives of shielding, g and orbital HFC.
A three-step derivative of the real spin perturbation checks the remote
gauge contraction, alongside direct three-dimensional AO quadrature.
Other tests cover the one- and two-electron limits, additive spin factors,
a fully frozen beta space, RHF versus UHF, a neon Lamb-term identity,
rotation within a degenerate neon p shell, and translations and rotations
of complete tensors.

The 15 new ORCA 7.0.0 calculations include exact SCF, matching MP2 fitting
sets and `UsePertCanOrbs false`. The table gives largest absolute differences
for the CPU path, for the nine GIAO calculations. The archive stores
unrounded printed matrix entries in the original order.

| System | Basis and treatments | Total shielding (ppm) | Correlation part (ppm) | EFG (a.u.) |
|---|---|---:|---:|---:|
| H₂O | def2-TZVP all electrons and SCS frozen core, aug-cc-pVDZ frozen core | 6.3e−5 | 6.3e−5 | 5.4e−8 |
| H₂CO | def2-SVP all electrons and frozen core, including translation | 5.2e−4 | 2.6e−4 | 3.2e−6 |
| NH₂ | def2-SVP all electrons including translation, def2-TZVP frozen core | 9.4e−5 | 4.6e−5 | 1.3e−7 |

The largest H₂CO correlation contribution is about 230 ppm. The largest
absolute differences in the SCF and correlation energies are 1.3e−10 and
9.3e−9 hartree. Translating by (3, −4, 5) bohr changes the archived total
GIAO shielding by 5.03e−4 ppm for H₂CO and 7.74e−6 ppm for NH₂.

On NH₂, the HFC contributions projected on ORCA axes agree within 3.4e−4
MHz for contact, 2.2e−4 for SD and 4.8e−5 for orbital SOC with the relaxed
mean field. The intersite contribution agrees with `A(DIA)` within 4.7e−5
MHz with bare charges and the relaxed spin density. At H(1) in def2-SVP
the latter gives (0.009707, −0.002553, 0.002308) MHz compared with ORCA's
(0.0097, −0.0026, 0.0023). Using the SCF spin density gives (0.010004,
−0.002855, 0.002077) MHz. Screening the N charge to 4.55 on the relaxed
density gives (0.006342, −0.001753, 0.001466) MHz.

The g mass, one-electron gauge and both SOC terms agree within 0.051 ppm.
ORCA's `gDSO(2el)` is consistent with a screened-charge correction as
in Tran Eq. (3.41), within 0.05 ppm here. The full mean-field
two-electron gauge and exchange response differ from it by about 150 ppm.
The screened-charge comparison is a diagnostic specific to the benchmark.

### Common magnetic origin in ORCA 7.0.0

The other six cases use field-independent orbitals. Both the printed output
and `calc.property.txt` add the reported `SDSO` and `SPSO` directly to
form `STot`. For `[B,m]` the paramagnetic part agrees in that order.
The **diamagnetic part alone** agrees after a transpose. The raw arrays
are retained and the benchmark reports both comparisons.

| Model and common origin | Largest raw total error (ppm) | Error after transposing only SDSO (ppm) |
|---|---:|---:|
| NH₂, spin | 14.53 | 9.5e−5 |
| NH₂, spin, translated | 14.53 | 9.5e−5 |
| NH₂, spin, rotated | 10.76 | 6.5e−5 |
| NH₂, nuclear charge | 7.77 | 9.5e−5 |
| H₂CO, nuclear charge | 27.30 | 4.9e−4 |
| H₂CO, nuclear charge, rotated | 18.38 | 1.0e−4 |

For example, NH₂/def2-SVP, all electrons, `CenterOfSpinDens`, H(1),
gives the following $yz$ and $zy$ entries in ppm.

| Quantity | $yz$ | $zy$ |
|---|---:|---:|
| ORCA `SDSO` | −16.142154 | −1.609589 |
| Analytic diamagnetic contraction | −1.609586 | −16.142141 |
| Direct 100 × 590 per-atom quadrature | −1.609590 | −16.142143 |
| ORCA `SPSO` | 35.331492 | 17.839856 |
| ORCA `STot` | 19.189338 | 16.230267 |

For this site the largest error against the independent quadrature is
9.4e−6 ppm. Moving the common origin by (0.5, −0.3, 0.2) bohr reproduces
the analytic displacement formula above within 7e−14 ppm. Transposing
the paramagnetic tensor would introduce an 18.23 ppm discrepancy in this
case. These tests support inconsistent term ordering in the common-origin
output. Transposition leaves the trace and symmetric part unchanged. This
diagnosis does not extend to the GIAO cases. No change is made to the physical
operators to reproduce the apparent reversal.

For NH₂, `CenterOfSpinDens` prints (0.036300, 0.022505, 0.390794) bohr.
The signed SCF spin centroid differs by up to 0.40 bohr. Contracting the AO
position and overlap matrices against the *elementwise absolute values*
of the SCF spin-density matrix reproduces the printed point within
6.3e−7 bohr, also after translation and a general rotation. Applying the same
operation to the relaxed spin density misses by 0.049 bohr initially. This
componentwise operation is basis-dependent. After the general rotation the
printed point misses the rigidly rotated original by 0.00751 bohr. This is
consistent with the [independent SCF controls](../benchmarks/cc_magnetic_origins.py).
Only the comparison script uses that diagnostic point.

## Reproduction

```sh
python -m pytest -q tests/test_mp2_magnetic.py tests/test_mp2_polar.py tests/test_cc_magnetic_couplings.py
python -m benchmarks.mp2_magnetic
python -m benchmarks.mp2_magnetic --gpu nh2-mp2-ae
python -m benchmarks.mp2_magnetic --write /path/to/new/inputs
# Run ORCA 7.0.0 on calc.inp in each directory and capture calc.out.
python -m benchmarks.mp2_magnetic --extract /path/to/new/inputs --data /path/to/results.json
```

These are small-system checks. They do not establish behavior for heavy
atoms, small-gap references or near-linear dependencies.
