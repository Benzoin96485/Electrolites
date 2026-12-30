# Magnetic properties of CCSD

The magnetic part of the [roadmap](Electrolites_Next_Development_Plan.md) entries E05, I01, I02 and I07.
`electrolites.cc_magnetic` computes GIAO shieldings, EPR g and hyperfine tensors, the spin–spin part of the
zero-field splitting (ZFS) and indirect nuclear spin couplings of CCSD, for RHF and UHF references. The electric
part is in [cc_polarizability](M3_CC_POLARIZABILITY.md).

## Usage

```python
from pyscf import gto, scf
from electrolites import cc_magnetic

mol = gto.M(atom="O 0 0 0; H 0 .76 .59; H 0 -.76 .59", basis="cc-pvdz")
mf = scf.RHF(mol).run(conv_tol=1e-11, conv_tol_grad=1e-8)
st = cc_magnetic.solve(mf)                         # amplitudes, multipliers, densities
r = cc_magnetic.shielding(st)                      # r["total"], r["isotropic"], r["scf"] in ppm

fixed = cc_magnetic.solve(mf, orbitals="unrelaxed")
cc_magnetic.spin_spin(fixed)["J_fc"]               # Hz
j = cc_magnetic.spin_spin(fixed, [(0, 1)], terms=cc_magnetic.J_TERMS)
j["J"]["total"][0]                                # 3 x 3 tensor in Hz
j["K_iso"]["pso"][0]                              # reduced PSO contribution

nh = gto.M(atom="N 0 0 0; H 0 0 1.036", basis="cc-pvdz", spin=2)
st = cc_magnetic.solve(scf.UHF(nh).run(conv_tol=1e-11, conv_tol_grad=1e-8), device="gpu")
cc_magnetic.g_tensor(st).shift_ppm
cc_magnetic.hyperfine(st)[0]["A_total"]            # MHz, also A_iso, A_dip, A_orb
cc_magnetic.zfs_spin_spin(st).D_cm
j = cc_magnetic.spin_spin(st, [(0, 1)], terms=('fc', 'sd'),
                          spin_response='longitudinal', spin_axis=(0, 0, 1))
j["J"]["fc_sd"][0]                               # projected FC–SD cross term
j["K_spin"][0]                                   # 7 × 7 operator response
```

| Item | Supported |
|---|---|
| Methods | CCSD, and CCD with relaxed orbitals |
| Reference | real canonical RHF and UHF with exact integrals. `mf` can also be a GPU4PySCF object |
| Orbitals | `'relaxed'` (default) or `'unrelaxed'` |
| Frozen core | any number of frozen orbitals per spin, with their response |
| Shielding | London orbitals (GIAO), atoms or points, relaxed orbitals |
| g tensor | GIAO (relaxed), or a common origin (both), operators of [epr_response](M3_EPR_RESPONSE.md) |
| Hyperfine | contact, dipolar and second-order spin–orbit terms, separate intersite one-electron gauge term |
| ZFS | first-order spin–spin term from the two-particle density, S ≥ 1 |
| Nuclear coupling | FC (default), DSO, PSO, SD and FC–SD for closed shells. Open-shell SD and FC–SD require [explicit longitudinal response](M6_CC_LONGITUDINAL.md) |
| Device | NumPy, or CuPy with `device='gpu'` |

The implementation excludes CCSD(T), CC2, CC3 and CCSDT, the other methods of `cc_family` (see below), ROHF,
density fitting, ECPs with London orbitals or g, X2C, solvent, the explicit two-electron spin–orbit operator
(`SOC2` of ORCA) and the two-electron hyperfine gauge correction.
For the [spin–orbit part of ZFS](M6_CC_SOC_ZFS.md), pass the CCSD solution
to `cc_soc_zfs.zfs` and check the conditions on the spin multiplet.

## Definition

With F the Fock matrix and $V=\langle pq||rs\rangle$ over spin orbitals, all properties are derivatives of

```math
\mathcal L=E_{HF}+\langle 0|(1+\Lambda)e^{-T}(F+V)_N e^{T}|0\rangle+\sum_{ai}z_{ai}F_{ai}+\sum_{fi}z_{fi}F_{fi}.
```

$f$ is a frozen and $i$ an active occupied orbital. "Unrelaxed" leaves out the last two terms and the response of
the orbitals. First-order properties are

```math
\frac{dE}{dx}=\sum_{pq}h^x_{pq}D_{pq}+\tfrac14\sum_{pqrs}V^x_{pqrs}\Gamma_{pqrs}.
```

The spin densities give the contact and dipolar hyperfine terms. The operator of the ZFS term acts on
two electrons, and

```math
D_{KL}=\frac{g_e^2\alpha^2}{8S(2S-1)}\sum_{\mu\nu\kappa\lambda}
\left(\mu\nu\left|\frac{r^2\delta_{KL}-3r_Kr_L}{r^5}\right|\kappa\lambda\right)q_{\mu\nu,\kappa\lambda},\qquad
q=\langle 2s_{1z}s_{2z}-s_{1x}s_{2x}-s_{1y}s_{2y}\rangle .
```

For a second-order property the density in the field $x$ is contracted with the operator of $y$ (the asymmetric form),

```math
\frac{d^2E}{dx\,dy}=\sum_{pq}h^{xy}_{pq}D_{pq}+\sum_{pq}h^y_{pq}\frac{dD_{pq}}{dx}.
```

Three field directions serve all nuclei of a shielding calculation and the g tensor. Three spin–orbit
components serve all hyperfine tensors. For J the response of each second nucleus is cached by operator.

**Spin-conserving rotations.** The RHF/UHF orbital equations are solved in
the sector $\Delta M_S=0$. All supported one-electron operators are block diagonal
in spin, including the mean-field spin–orbit perturbations used here. The real
and imaginary rotations obey $k_{jb}=-p k_{bj}$ with $p=+1$ or $-1$. The matrix is

```math
H_{ai,bj}=(\epsilon_a-\epsilon_i)\delta_{ab}\delta_{ij}
             +V_{aj ib}+pV_{ab ij},\qquad s_a=s_i,\quad s_b=s_j.
```

A source with off-diagonal spin blocks is rejected. Including those rows in
an unrestricted solve can introduce a near-zero eigenvalue associated with
rotating the spin. For the triplet H₃⁺/6-31G
[test geometry](../tests/test_cc_magnetic_orbitals.py), the real matrix
condition number was $2.69\times10^{10}$ with all rotations and 26.9 in the
allowed sector. The larger number is sensitive to SCF convergence. A dense
check assembles every allowed column from AO Coulomb and exchange derivatives
for both parities, including NH₂ and water with one frozen core orbital.

**Imaginary perturbations.** $\mathcal L$ is analytic in F and V. A magnetic operator $ih$ with $h$ real and antisymmetric
can therefore be replaced by the real matrix $h$. Only the parity under exchange of creation and annihilation
indices differs from an electric perturbation. The response of the orbitals has the opposite parity, and
$\mathcal L$ is replaced by the mean of itself and its complex conjugate, which symmetrizes the densities.

**Complex step.** The amplitude equation is $A\,t^x=-\xi^x$, and $A^T\lambda^x=-(\eta^x+F t^x)$ for the multipliers. The
sources, and the first-order densities and orbital gradients, are directional derivatives of the unperturbed
expressions. The code evaluates these expressions with complex arguments,

```math
f'(x;d)=\mathrm{Im}\,f(x+i\epsilon d)/\epsilon,\qquad \epsilon=10^{-40}.
```

This avoids cancellation in finite differences. The truncation error is quadratic in the step.
One routine for the residual, one for $\partial\mathcal L/\partial t$, one for the
densities and one for the orbital gradient provide everything. The Jacobian products and the linear solver are those of
`cc_polarizability`.

**London orbitals.** The orbitals are orthonormalized symmetrically in the field, $-\tfrac12 S^x$, and then rotated.
F, V and S contain the complete first-order London terms with exact four-index integrals.

**Other cc_family methods.** CCD is CCSD without singles. QCISD, the CEPA methods and CISD are not expectation values
of a transformed Hamiltonian with the operators above. They need their own Λ equations for non-symmetric integrals and are not included.
CCSD(T) needs the derivative of the triples in perturbed orbitals and is not included either.

**Choices.** `mean_field='scf'` (default) builds the spin–orbit mean field from the SCF density,
`'correlated'` from the CCSD density, as ORCA does. With fixed orbitals g depends on the gauge origin. The default there is
the centre of the SCF spin density. The two-electron gauge term includes the response of the mean field
([SCF document](M3_EPR_RESPONSE.md)), which makes the GIAO result independent of the position of the molecule.
CCSD J couplings with relaxed orbitals inherit the triplet instabilities of the RHF reference. Fixed orbitals are the usual choice.

### Indirect spin–spin coupling

The tensor is the mixed second derivative with respect to two nuclear moments. Row $x$ belongs to
the first nucleus $A$, column $y$ to $B$. We strip off the common powers of $\alpha$ and the nuclear
magnetons. For $\mathbf f_A=\mathbf r_A/r_A^3$ with $\mathbf r_A=\mathbf r-\mathbf R_A$, the diamagnetic
operator follows directly from $(\mathbf m_A\times\mathbf f_A)\cdot(\mathbf m_B\times\mathbf f_B)$,

```math
C^{AB}_{xy} = \delta_{xy}\,\mathbf f_A\!\cdot\!\mathbf f_B - f_{B,x}f_{A,y}.
```

DSO contracts this operator with the correlated charge density using the [SCF radial quadrature](../electrolites/nmr.py)
(`nquad=100`). The transposed product matters when the two centres have different environments.
PSO contracts the real antisymmetric factors of the imaginary moment operator and density response.
The sign from $i^2$ cancels the transpose of the antisymmetric operator in the trace. For real triplet
operators a single longitudinal spin direction suffices in a spin singlet. Write $R(X,Y)$ for the
static response of $X$ to $Y$. The spin part is

```math
\sum_z R\left(\delta_{xz}F_A+T_{A,xz},\,\delta_{yz}F_B+T_{B,yz}\right),
\quad F_A=\tfrac{4\pi}{3}\delta(\mathbf r_A),\quad
T_{A,xz}=\frac{3r_{A,x}r_{A,z}-r_A^2\delta_{xz}}{2r_A^5}.
```

Both $F$ and $T$ have opposite signs on the two spin blocks. The factors $1/2$ come from the
electronic spin. The response sign follows from $A t^x=-\xi^x$, or independently the spectral
denominator $E_0-E_n$. For each second nucleus the full tensor requires one contact, six symmetric
dipolar and three orbital perturbations. Selecting both `fc` and `sd` includes both orders of
`fc_sd`. For the sum above this cross term is traceless but can be large off diagonal.
By default `sd` rejects open-shell and spin-broken references. The scalar FC derivative is
taken at the selected $M_S$. Pass `spin_response='longitudinal'` to calculate the seven
spin-conserving operator responses on either reference. The optional `spin_axis` fixes a
common quantization direction for the two perturbations. Omitting it sums the three
Cartesian collinear projections. Neither choice includes transverse spin flips in an
open shell. See [longitudinal couplings](M6_CC_LONGITUDINAL.md) for the distinction
between these projections, units, and independent finite-field checks.
A [separate spin-flip solver](M6_CC_TRANSVERSE.md) treats the transverse
terms with a specified bias or constraint. Its zero-field projected result
is exact only where the CC space is complete.

If $Q$ denotes a contribution before conversion and $u=E_h\alpha^4[m_e/(2m_p)]^2$ in joules,
`J` gives $Q u g_A g_B/h$ in Hz. `K` gives $Q u/\mu_N^2$ in units of $10^{19}$ T²/J.
`J_iso` and `K_iso` give one-third traces. `J_fc` and `K_fc` remain available whenever FC is selected.

### Hyperfine gauge term for a remote nucleus

`cc_magnetic.hyperfine_gauge(st, atoms=[k])` returns the intersite one-electron contribution
in `.A[0]` with axes [electron spin, nuclear moment] in MHz. The same $C^{AK}$ appears in
the derivative of the spin–orbit operator under minimal coupling. The contraction is

```math
A^{\mathrm{gauge}}_{lk}(K)=\frac{g_e}{2S}\frac{\alpha^2 g_K m_e}{2m_p}
\frac{\alpha^2}{4}\sum_{A\ne K} Z_A
\operatorname{Tr}\left[(D_\alpha-D_\beta) C^{AK}_{lk}\right]
\frac{E_h}{h}10^{-6}.
```

The density belongs to the requested orbital treatment. Bare charges correspond to one-electron SOC.
An explicit `charges` array replaces them if the same effective charges are used for SOC externally.
The operator with $A=K$ diverges at a point nucleus with finite spin density. Its omission follows the
remote-nucleus setting of Lang et al. A local value is only an intersite term. This function leaves
`hyperfine(st)` and its `A_total` unchanged. In particular, adding the term to a SOMF result would
still leave out the two-electron gauge and mean-field response. A custom electron `g_factor` in
`hyperfine` scales the FC, SD and orbital contributions together.

## Validation

```bash
python -m pytest -q tests/test_cc_magnetic.py tests/test_cc_magnetic_couplings.py
python -m pytest -q tests/test_cc_magnetic_gpu.py
python -m pytest -q tests/test_cc_magnetic_orbitals.py tests/test_cc_magnetic_longitudinal.py
python -m benchmarks.cc_magnetic --gpu water-j-all n2-j-all nh2-epr-unrelaxed cn-epr-unrelaxed
python -m benchmarks.cc_magnetic_origins --verify
```

The original release audit passed 22 CPU tests and 6 A100 tests. The
[longitudinal extension](M6_CC_LONGITUDINAL.md) adds 11 CPU and 2 A100 tests.
A rigid rotation and
translation of H₂O preserved every J and K contribution after transforming both tensor axes.
Reversing one nuclear g factor reversed J and left K unchanged. The NH₂ intersite hyperfine
gauge tensor transformed with the same rotation.

The main reference uses a complex SCF in a finite field with London orbitals, followed by
PySCF's complex GCCSD iterations on the transformed integrals. It uses no Λ, response or Z-vector equations.
The limits below are those of the tests.

| Check | Limit |
|---|---:|
| Correlation energy against that program (CCSD, CCD, frozen core, RHF, UHF) | 1e-9 Eh |
| Shielding, mixed second derivative of the energy, extrapolated from two steps, H₂O and NH₂ | 2e-4 ppm of 8–15 ppm |
| Field × spin–orbit and nuclear moment × spin–orbit, NH₂, relaxed with frozen core and unrelaxed | 2e-5 relative |
| Fermi contact, H₂O, relaxed and unrelaxed. Exchange of the two nuclei | 1e-5 and 1e-7 relative |
| Relaxed density against the energy with a random operator | 1e-7 |
| Unrelaxed density against PySCF | 1e-7 |
| Spin–spin D: CCSD energy with the two-electron dipolar operator in SCF and CCSD, CH₂, with and without frozen core | 1e-6 cm⁻¹ |
| H₂ singlet: shielding and J against FCI (relaxed and unrelaxed J are equal) | 1e-5 ppm, 1e-6 relative |
| Triplet HeH⁺: A(SOC) and spin–spin D against FCI, g relaxed = unrelaxed | 1e-6 relative, 1e-7 cm⁻¹, 1e-4 ppm |
| Translation by 7 bohr: shielding, g (both mean fields), A | 1e-5 ppm, 1e-3 ppm, 1e-5 MHz |
| UHF against RHF, H₂O | 1e-5 ppm and Hz |
| GPU against CPU, H₂O, NH₂ doublet and quartet, 6-31G (`tests/test_cc_magnetic_gpu.py`) | 1e-6 in every unit |
| All J components, H₂O/STO-3G, GPU4PySCF reference and CuPy response versus CPU, fixed and relaxed (one frozen core) | 1e-7 Hz absolute plus 1e-7 relative |

**Independent tensor checks.** A scalene H₃⁺/6-31G** triangle has two electrons, so CCSD is exact
in this basis. The reference diagonalizes all 435 two-electron Slater determinants, including spin
flips. It uses the Pauli matrices and AO derivatives of $1/r$ for the spin operators, an explicit
spectral sum for every Cartesian component, and direct three-dimensional integration of the
two vector potentials with the FCI density. This bypasses the CC solver, the longitudinal reduction
of the spin response and the radial quadrature. Largest absolute errors over all components for
either orbital treatment in units of $10^{19}$ T²/J were

| DSO | PSO | FC | SD | FC–SD | Total |
|---:|---:|---:|---:|---:|---:|
| 2.0e-8 | 2.1e-10 | 6.1e-9 | 9.8e-11 | 1.5e-9 | 2.7e-8 |

Exchanging the nuclei transposed the tensor within 2.1e-8 in the same units. The FC–SD tensor had
an element of magnitude 10.31 while its isotropic part was below 1e-12. For H₂O/STO-3G, independent
complex GCCSD correlation energies at two field steps reproduced the orbital and spin response
contractions for both a relaxed frozen-core and a fixed all-electron reference.

**Hyperfine gauge check.** For H(1) of NH₂/STO-3G with one frozen orbital per spin the largest
intersite term was 0.00751 MHz. In both orbital treatments, changing the radial rule from 100 to
150 nodes changed the tensor by at most 1.4e-10 MHz. The independent 150 × 590 atomic grid gave
agreement within 1.9e-10 MHz. Applying the real-space matrix as a spin-dependent perturbation in
the CCSD Hamiltonian at steps 2e-4, 1e-4 and 5e-5 reproduced the projected correlation contribution
within 1.5e-10 MHz after extrapolation. This is an operator check in a small basis. It does not
recover a complete on-site interaction.

### ORCA 7.0.0

`python -m benchmarks.cc_magnetic` compares with [22 AUTOCI-CCSD calculations](../benchmarks/data/cc_magnetic_orca7.json),
all electrons correlated because ORCA's second derivatives require it. Correlation energies agree within
2e-9 Eh. Largest absolute differences of all tensor elements or principal values:

| Property | Cases | Difference |
|---|---|---:|
| GIAO shielding, relaxed | H₂O, H₂CO, NH₂ cc-pVDZ, HF, H₂O and NH₃ cc-pVTZ | dia 6e-7, para 2.2e-5 ppm (correlation parts up to 190 ppm) |
| g: mass, one-electron gauge and both spin–orbit terms | NH₂ and NH GIAO relaxed, NH₂ and CN unrelaxed | 0.05 ppm (ORCA prints 0.1 ppm) |
| A(FC), A(SD) | the same | 2.3e-4 MHz except A(FC) of CN at 1.32e-3 MHz |
| A(ORB) | the same | 5e-5 MHz (ORCA prints 1e-4) |
| Spin–spin D | NH cc-pVTZ, O₂ and CH₂ relaxed, CH₂ unrelaxed | 4e-8 cm⁻¹ |
| J(FC), unrelaxed | HF cc-pVTZ, N₂ and H₂O cc-pVDZ | 7.4e-6 Hz |
| J(FC), unrelaxed, [open shells](M6_CC_LONGITUDINAL.md#orca-700) | NH, NH₂ and CH₂ 6-31G | 4.1e-6 Hz |

The 19 original controls and the three additional open-shell FC comparisons
were run on A100s. All 22 archived inputs were regenerated.
Native ORCA 7.0.0 reruns of `water-nmr`, `ch2-ss-relaxed`, both NH₂ EPR cases,
`cn-epr-unrelaxed`, and the four H₂O and N₂ coupling jobs reproduced the nine corresponding
archive records including their extracted numbers. To generate inputs, run
`python -m benchmarks.cc_magnetic --write DIR`. After running ORCA on each `calc.inp`
with output in `calc.out`, use `--extract DIR --data rerun.json`.

#### What the ORCA coupling output covers

The [ORCA 7 manual, §5.22.3.1](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/nmr.html)
specifies FC-only unrelaxed UHF-CCSD, including for closed shells. Two controls replace `ssfc`
by `ssall`. ORCA reports all five pair counts as nonzero. It solves nucleus-orbit response
equations and prints a full SCF table. Only FC appears in the AUTOCI table and
`pairsTotalSSCIso` in the AUTOCI property block equals the `ssfc` value at every printed digit.
The archive extractor checks this scope. Only FC below has a direct ORCA CC comparator.

| System, cc-pVDZ | Pair | ORCA ssall AUTOCI, Hz | CCSD FC, Hz | DSO | PSO | SD | CCSD total, Hz |
|---|---|---:|---:|---:|---:|---:|---:|
| N₂ | 0–1 | −0.811764 | −0.811764 | −0.011449 | −2.093276 | 1.117555 | −1.798934 |
| H₂O | 0–1 | −63.147901 | −63.147902 | −0.175211 | −10.958453 | 0.041961 | −74.239604 |
| H₂O | 0–2 | −62.239056 | −62.239057 | −0.174786 | −10.994830 | 0.096297 | −73.312376 |
| H₂O | 1–2 | −5.969030 | −5.969031 | −6.914282 | 6.973353 | 0.748413 | −5.161547 |

#### Why the g-tensor origin matters

In [§5.23](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/epr.html),
`Ori CenterOfSpinDens` selects a common origin. In NH₂/cc-pVDZ the signed SCF spin-density
centroid is (0.000021, −0.001469, 0.001358) bohr. ORCA prints (0.019389, 0.025568, 0.242115).
In CN the corresponding z coordinates are −2.661814 and 1.204931. The fixed-orbital CCSD spin
centroids are different again, with z coordinates 0.018099 and −0.458420 bohr.

The [30 SCF controls](../benchmarks/data/cc_magnetic_origins_orca7.json) isolate the choice made
before CC response. In the AO conventions of these tests, replacing the signed SCF spin-density
matrix by $W_{ij}=|(P_\alpha-P_\beta)_{ij}|$ reproduces the 24 printed spin origins within
5.6e-7 bohr using

```math
R^{\rm diag}_x = \frac{\operatorname{Tr}(W r_x)}{\operatorname{Tr}(W S)}.
```

This is an empirical explanation of the observed numbers. Elementwise absolute values depend on AO
phases and change under rotations mixing the real spherical harmonics. They have no interpretation
as an integral over the absolute value of the spin density in real space. The signed centroid
transforms as a vector. Its largest covariance error in these controls is 6.5e-10 bohr.
The following table gives the maximum component of the **printed** origin minus the transformed
original origin in absolute value, in bohr. The general rotation multiplies row coordinates on
the right by $[[-20,4,22],[20,-10,20],[10,28,4]]/30$.

| UHF reference | $xyz\to yzx$ | General rotation | Reverse y | Reverse y and z |
|---|---:|---:|---:|---:|
| NH₂/cc-pVDZ | 0.021555 | 0.017278 | 0.050839 | 0.202784 |
| CN/cc-pVDZ | 0.005850 | 0.059850 | 0.000000 | 0.756034 |
| C₂ᵥ NH₂/def2-SVP | 0.000193 | 0.014107 | 0.043850 | 0.216619 |

For example, rotating CN by 180° around x gives a printed z coordinate of −0.448897 bohr
where −1.204931 would follow from vector covariance. SCF energies match within 1.4e-10 Eh.
Reordering nuclei, translating by (3, −2, 5) bohr and changing to DEFGRID3 gave the expected
printed origins. Electronic and nuclear charge centres agreed within printing precision.

The [origin benchmark](../benchmarks/cc_magnetic_origins.py) generates the native decks with
`--write DIR` and collects completed jobs with `--extract DIR`. The [CC comparison](../benchmarks/cc_magnetic.py)
passes the numerical diagnostic origin to `g_tensor` for the common-origin cases. Using the
physical spin centroid instead changes one principal-axis projection of the one-electron SOC
contribution by 105 ppm in NH₂ and 491 ppm in CN. Production `origin='spin'` always retains the
signed centroid.

#### Two-electron gauge term

ORCA prints `Zeff (2-electron approx.)` for its g-tensor DSO correction. Contracting the
[SCF benchmark's screened nuclear charges](../benchmarks/epr_response.py) with the **CC** spin density
reproduces all four sets of principal-axis projections within 0.037 ppm. In fixed-orbital NH₂
these projections are (−25.2, −50.6, −50.1) ppm. The explicit mean-field gauge correction with
the density response gives (6.2, −94.1, −191.9) ppm. The latter remains the default. This difference
comes from the choice of operator. It persists after matching the origin.

#### Hyperfine conversion in CN

The largest FC difference occurs at ¹³C. A simple control removes correlation entirely.
Use the `cn-epr-unrelaxed` UHF/cc-pVDZ geometry and SCF tolerances, omit the AUTOCI and
spin–orbit blocks and request `Nuclei = all C { aiso, adip }`. ORCA prints
$P=134.1903$ MHz bohr³ on the nucleus line and $A_\text{FC}=1184.8426$ MHz.
Here the PySCF isotope and physical constants give $P=134.19058234$ MHz bohr³. With the same
computed spin density of 1.053952302 bohr⁻³, changing only $P$ in
$A_\text{FC}=(8\pi/3)P\rho_s/(2S)$ changes 1184.845161 to 1184.842668 MHz.
At unrelaxed CCSD the corresponding change is 603.038716 to 603.037447 MHz, compared with
603.0374 MHz from ORCA. Across all four EPR cases using the printed isotope prefactors for
¹³C, ¹⁴N and ¹H reduces the largest FC difference to 5.6e-5 MHz. The last digits are limited by
the printed precision of $P$. The benchmark reports both conversions at SCF and CCSD.
Production calculations retain the isotope table and physical constants.

## Cost

All integrals and densities over spin orbitals are kept, also for RHF. With $n$ spin orbitals
about $13n^4$ numbers are needed on the CPU and $19n^4$ on the GPU, and `solve` checks this against `max_memory` or the free device memory.
Time scales as $n^4 n_{occ}^2$ for each iteration. The code is meant for small molecules.
The NH₃/cc-pVTZ example has 144 spin orbitals and an estimated GPU requirement of 65.4 GB.
The 80 GB A100 rerun gave absolute differences of 7.38e-11 Eh for the correlation energy and
1.34e-6 ppm for the paramagnetic shielding. Select individual cases on 40 GB devices.
The starting amplitude iterations, generation of AO
integrals, final tensor assembly and radial quadratures run on the host. CuPy handles the correlated
response equations, orbital relaxation and density construction.

The original timings below are from one run on a shared node. The CPU numbers (16 threads) depend on its load.

| Case, cc-pVTZ | Spin orbitals | Device | `solve` | `shielding` | Peak memory |
|---|---:|---|---:|---:|---:|
| NH (UHF) | 88 | A100 | 1.4 s | 2.7 s | 8.5 GB |
| NH (UHF) | 88 | CPU | 33 s | 105 s | 6.4 GB |
| H₂O | 116 | A100 | 2.6 s | 7.4 s | 27.2 GB |
| H₂O | 116 | CPU | 65 s | 341 s | 19.2 GB |

The large-array regression exercises contiguous and transposed views spanning more than 2 GiB
(from 108 spin orbitals). It checks the workaround in 49178e2 for incorrect view indexing observed
with CuPy 14.0.1. Large or strided arrays use contiguous slabs.

## Not tested

Heavy elements, near-degenerate references, linear dependencies, molecules with more than four atoms,
literature benchmark values and comparison with experiment.

## Sources

The CC implementation differentiates the projected Lagrangian above.
[ORCA 7 §3.13.4](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html)
specifies the CCSD constraints, relaxed and unrelaxed densities and response coverage. The response
framework is described by H. Koch and P. Jørgensen, [J. Chem. Phys. 93, 3333 (1990)](https://doi.org/10.1063/1.458814).

The operator checks use T. Helgaker, M. Jaszuński and M. Pecul,
[Prog. Nucl. Magn. Reson. Spectrosc. 53, 249–268 (2008)](https://doi.org/10.1016/j.pnmrs.2008.02.002),
[author copy](https://trygvehelgaker.no/Publications/ProgNuclMagnResonsSpectrosc_053_00249_2008.pdf),
pp. 251–253, Eqs. (5)–(12) for the four Ramsey contributions and the discussion of orbital
relaxation in CCSD. For hyperfine coupling see L. Lang et al.,
[J. Phys. Chem. Lett. 11, 8735 (2020)](https://doi.org/10.1021/acs.jpclett.0c02462), p. 8739,
Eq. (17) and [supplement](https://doi.org/10.1021/acs.jpclett.0c02462.s001), pp. S2–S3, Eqs. (S3)–(S8).

Additional background references follow. No term-by-term reproduction of these papers is claimed.

- CCSD shieldings: J. Gauss, J. F. Stanton, J. Chem. Phys. 102, 251 (1995), [10.1063/1.469397](https://doi.org/10.1063/1.469397);
  103, 3561 (1995), [10.1063/1.470240](https://doi.org/10.1063/1.470240).
- CC g tensors: J. Gauss, M. Kállay, F. Neese, J. Phys. Chem. A 113, 11541 (2009), [10.1021/jp9028535](https://doi.org/10.1021/jp9028535).
- CC spin–spin couplings: S. A. Perera, M. Nooijen, R. J. Bartlett, J. Chem. Phys. 104, 3290 (1996), [10.1063/1.471092](https://doi.org/10.1063/1.471092).
- Complex step: W. Squire, G. Trapp, SIAM Rev. 40, 110 (1998), [10.1137/S003614459631241X](https://doi.org/10.1137/S003614459631241X).
