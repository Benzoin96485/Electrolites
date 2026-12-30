# Quartic centrifugal distortion

[Roadmap I13](Electrolites_Next_Development_Plan.md). The module
`electrolites.rotor_distortion` computes the equilibrium centrifugal
distortion tensor from **one Cartesian Hessian**. It can also reuse an
existing [VPT2](M3_VPT2.md) or compact
[vibrational averaging](M3_VIBRATIONAL_AVERAGE.md) force field.
The tensor and a permanent dipole give
[low-J rotational lines](M3_ROTOR_LINES.md).

```python
from pyscf import gto, scf
from electrolites import anharmonic as an
from electrolites import rotor_distortion as rd

mol = gto.M(atom="O 0 0 0; H 0 .75 .57; H 0 -.75 .57", basis="def2-svp", verbose=0)
mf = an.relax(scf.RHF(mol).run(conv_tol=1e-12))
t = rd.from_scf(mf)
print(t["rotational"] * an.CM)       # A_e, B_e, C_e in cm^-1
print(t["tau"] * an.CM)              # tau_abcd in cm^-1
rigid, quartic = rd.block(t, 2)       # H02 and H04 in Eh, one M block

# Alternative inputs
# t = rd.tensor(ff)
# t = rd.from_hessian(coords_bohr, masses_amu, hessian_Eh_bohr2)
# print(t["DJ"] * an.CM)              # linear rotor only
```

* `from_scf` checks a converged molecular SCF reference and an equilibrium
  gradient (default maximum internal Cartesian component $10^{-5}$ Eh/bohr).
  The gradient and Hessian use the SCF backend. The remaining small matrices
  are processed on the host. This entry point follows the real all-electron
  HF/KS vacuum setting of `vibrational_average.scf_surfaces`, with analytic
  gradient and Hessian support, no symmetry, external fields or density fitting.
  `mass` can override the most abundant isotopes. The independently tested
  electronic references here are RHF, UHF, LDA/VWN RKS and PBE0 UKS.
  The returned `response_residual` is the largest absolute residual of
  the projected nuclear orbital response equations, in atomic units.
* `from_hessian` accepts a real symmetric Hessian in `(3N,3N)` or
  `(atom,atom,xyz,xyz)` order. The caller establishes stationarity at the
  chosen geometry. Rigid motions are projected out before diagonalisation.
  All retained harmonic energies must exceed 1 cm⁻¹.
* `tensor` uses `coords` in bohr, `mass` in amu, `omega` in hartree and
  `displacement` in bohr per unit dimensionless normal coordinate.
  Mass-weighted orthonormality and the Eckart frame are checked. A supplied
  principal-axis basis is retained up to global inversion to a right-handed
  frame. Rotations of exactly degenerate principal axes can change individual
  components. The operator spectrum and contractions in a common frame
  are invariant.
* Energies and constants in the returned dictionary are in hartree. `axes`
  contains the equilibrium principal axes as columns in increasing order of
  inertia, `moments` gives the principal moments in electron masses times
  bohr squared, `rotational` gives $1/(2I)$, `omega` the input vibrational
  energies and `dB[mode,axis,axis]` the full linear derivatives. `tau`
  has four body-axis indices. Linear molecules use only the two transverse
  axes for these arrays. They also return `DJ`.
* `block(t,j)` gives the rigid matrix and its leading quartic correction at
  integer $J\ge0$ for one laboratory projection $M$. For a nonlinear top
  the basis has $K_a=-J,\ldots,J$ with the body axes $(x,y,z)=(b,c,a)$.
  A linear $l=0$ block has one row and one column. The expansion is for low
  $J$ near equilibrium. The negative quartic term eventually overwhelms
  the positive quadratic energy at high $J$. The finite-temperature
  [rigid-rotor averages](M3_VIBRATIONAL_ROTOR.md) keep their original
  Hamiltonian and weights.
* `watson(t, "A")` and `watson(t, "S")` give five quartic coefficients
  and the accompanying quadratic shifts for resolved asymmetric tops.
  See the [Watson conventions](M3_WATSON.md) and the
  [ORCA 7.0.0 orientation controls](M3_WATSON.md#dependence-on-input-orientation).

## Equations

Piccardo, Bloino and Barone, *Int. J. Quantum Chem.* **115**, 948–982
(2015), [DOI 10.1002/qua.24931](https://doi.org/10.1002/qua.24931),
[pp. 959–960, Eqs. (87) and (94)–(96)](https://pmc-oa-opendata.s3.amazonaws.com/PMC4553754.1/PMC4553754.1.pdf#page=12),
give the quartic Hamiltonian and the linear reduction. This implementation
uses $\hbar=1$ and dimensionless normal coordinates $q_i$ with
$H_{\rm vib}=\sum_i\omega_i(p_i^2+q_i^2)/2$.

In the fixed equilibrium body frame write $r_A$ for the position relative
to the centre of mass, $m_A$ for the mass in electron masses and
$d_{iA}=\partial r_A/\partial q_i$. With $B=I^{-1}/2$,

$$I'_{i,ab}=\sum_A m_A [2\delta_{ab}\,r_A\cdot d_{iA}
 -r_{Aa}d_{iAb}-d_{iAa}r_{Ab}],\qquad B'_i=-2 B I'_i B.$$

The derivative of the full matrix includes the changes of the principal
axes. Differentiating only its eigenvalues would discard the off-diagonal
couplings. Let $X_i=\sum_{ab} B'_{i,ab}J_aJ_b$. The term
$\sum_i q_i X_i$ connects the oscillator vacuum to a single quantum
with matrix element $X_i/\sqrt{2}$. The leading second-order result is

$$H_{04}=-\sum_i\frac{X_i^2}{2\omega_i}
=\frac14\sum_{abcd}\tau_{abcd}J_aJ_bJ_cJ_d,\qquad
\tau_{abcd}=-2\sum_i\frac{B'_{i,ab}B'_{i,cd}}{\omega_i}.$$

The tensor is symmetric inside each pair and between the pairs, and is
negative semidefinite viewed as a matrix in pair indices. The angular
momenta obey $[J_a,J_b]=-iJ_c$ for cyclic body axes. They do not commute,
so the matrix implementation retains the displayed ordering. This term
uses the harmonic field alone. Vibrational corrections to $B_e$ such as
[`rotational_0`](M3_VPT2.md#rotational-constants), sextic terms, electronic
or spin splittings and excited vibrational angular momentum are separate.

For a strictly linear geometry the rotation about the axis is redundant.
The transverse response is isotropic and $D_J=-\tau_{bbbb}/4$. The
$l=0$ correction is $-D_J[J(J+1)]^2$. A nominally linear geometry with
transverse mass-weighted displacement above $10^{-8}\sqrt{I_c}$ is
rejected, as is a mismatch between the expected number of modes and
inertia classification. Rebuild a true line or supply a resolved bent
minimum. For a diatomic $B=1/(2\mu r_e^2)$, so differentiating the
single bond gives the familiar relation $D_J=4B^3/\omega_e^2$.

## Independent controls

The tests solve a constrained Cartesian relaxation of a tetrahedron
with six different harmonic springs. For 24 angular momentum vectors the
mass-weighted translation and rotation constraints are imposed on the
Cartesian Hessian with Lagrange multipliers. The relaxation energy agrees
with $\tau_{abcd}J_aJ_bJ_cJ_d/4$ at relative $2\times10^{-12}$ and absolute
$10^{-22}$ Eh. For quantum $J=1$, finite differences of the inverse inertia
at two steps, Cartesian vector generators and explicit elimination of the
one-quantum subspace reproduce the eigenvalues of $H_{04}$ and
$H_{02}+H_{04}$. Other tests rotate the geometry, permute atoms, rotate
an accidentally degenerate inertia frame and check the rigid limit against
the independent tridiagonal rotor.

A radial oscillator with a linear rotational coupling reproduces the
diatomic block through $J=6$ within $10^{-11}$ cm⁻¹. Inserting tabulated
$B_e,\omega_e$ into the harmonic formula gives the following scale check.
The NIST [CO table](https://webbook.nist.gov/cgi/cbook.cgi?ID=C630080&Mask=1000#Diatomic)
uses a spectroscopic value. The
[N₂ table](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7727379&Mask=1000#Diatomic)
brackets its estimate. The calculation here uses their constants as inputs.

| Ground electronic state | $B_e$ | $\omega_e$ | Harmonic $D_J$ | Tabulated $D_e$ | Relative difference |
|---|---:|---:|---:|---:|---:|
| ¹²C¹⁶O | 1.93128087 | 2169.81358 | 6.120001e−6 | 6.12147e−6 | −0.0240 % |
| ¹⁴N₂ | 1.998241 | 2358.57 | 5.737280e−6 | [5.76e−6] | −0.3944 % |

All four constants in each row are in cm⁻¹.

## Native calculations and off-diagonal check

```sh
python -m pytest -q tests/test_rotor_distortion.py
python -m benchmarks.rotor_distortion
python -m benchmarks.rotor_distortion --scf --driver
python -m benchmarks.rotor_distortion --scf --gpu --driver
python -m benchmarks.rotor_distortion --run work/native --orca /absolute/path/to/orca
python -m benchmarks.rotor_distortion --extract work/native --save work/regenerated.json
```

Four ORCA 7.0.0 jobs terminated normally. Each used `NORI ExtremeSCF
NoAutoStart VPT2` with `AnharmDisp 0.05`, `FermiThreshold 10` and
`PrintLevel 2`. The [archive](../benchmarks/data/rotor_distortion_orca7.json)
includes the exact decks, masses, geometry in the native principal frame,
upper triangle of the Cartesian Hessian and all 81 printed tensor slots.
The script checks the echoed inputs, version and termination before
extraction. The first comparison applies the projected formula to the
native Hessian. The second starts from independent PySCF references on the
[stored geometries](../benchmarks/data/vpt2_orca7.json), with an internal
gradient tolerance of $10^{-3}$ Eh/bohr for the published HCN geometry
and $10^{-5}$ for the other three cases.

| Case | Maximum absolute difference in $\tau$ from ORCA using the native Hessian (cm⁻¹) | Independent CPU SCF (cm⁻¹) |
|---|---:|---:|
| H₂O RHF/def2-SVP | 1.93e−8 | 2.35e−8 |
| NH₂ UHF/def2-SVP | 1.29e−8 | 2.42e−8 |
| H₂CO RHF/def2-SVP | 2.87e−10 | 4.37e−10 |
| HCN RHF/cc-pVDZ, transverse only | 2.42e−12 | 2.46e−12 |

The [ORCA manual, section 5.20](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vpt2.html)
explicitly excludes linear molecules. In the HCN output all 65 slots with
at least one axial index were nonfinite (stored as `null`). Only the 16
transverse entries enter the comparison. The projected native Hessian
gives $D_J=2.40703515\times10^{-6}$ cm⁻¹.

### Orbital response precision

The default Hessian drivers use block Krylov methods. A small or nearly
dependent search direction can be removed before all perturbations reach
the desired precision. With the default CPU driver, the water symmetry
component $\tau_{aaab}$ was $2.24\times10^{-10}$ cm⁻¹. Tightening only
the CPSCF iteration tolerance still left a CPU/device discrepancy of
this size. This matters for a component which should vanish by symmetry.

`from_scf` now uses the same nuclear response as VPT2. It solves the
orbital equations to a working tolerance of $10^{-11}$, refines unresolved
columns, checks the physical residual and passes the solved first-order
orbitals and orbital energies to the backend electronic Hessian contraction.
The largest residual for the four controls was $1.84\times10^{-11}$
on the CPU and $3.19\times10^{-12}$ on an A100.
The optional `--driver` comparison also builds a second Hessian with
the backend defaults on the same reference. It isolates this change
without altering the SCF thresholds or relaxing any comparison tolerance.

| System | Default A100 driver vs ORCA | Checked A100 vs ORCA | Checked A100 vs CPU |
|---|---:|---:|---:|
| H₂O | 4.67e−8 | 2.34e−8 | 1.80e−11 |
| NH₂ | 8.10e−9 | 2.42e−8 | 5.41e−12 |
| H₂CO | 1.84e−9 | 4.37e−10 | 2.86e−13 |
| HCN (transverse) | 1.55e−12 | 2.46e−12 | 2.96e−15 |

These are maximum absolute tensor differences in cm⁻¹. For NH₂ the
default GPU driver happens to be closer to ORCA, but differs from the
default CPU result by $1.59\times10^{-8}$ cm⁻¹. Checking the underlying
response equations improves the CPU and GPU agreement for all four cases.

### KS numerical integration and independent Hessian checks

Use `python -m benchmarks.rotor_distortion_ks --grid-check` for two
STO-3G calculations at the [stored geometries](../benchmarks/rotor_distortion_ks.py).
The gradient test in `from_scf` follows the nuclei when building the
integration grid. The semilocal XC contributions to the Hessian use
the backend fixed-grid derivative. To test what is differentiated,
the benchmark independently rebuilds the internal Hessian by displacing
all three vibrational degrees of freedom and reconverging the SCF for
each gradient. One calculation holds the original quadrature points
and weights fixed. The second rebuilds the grid and includes its
response in each gradient.

For a bent triatomic, let $P$ span the three inverse-mass-weighted
gradients of squared pair distances. Cartesian QR gives $P^TP=1$.
Each displacement $hP_i$ leaves the centre of mass fixed and
satisfies the Eckart conditions. The finite differences projected with
$P^T$ give $K=P^THP$. Hence $PKP^T$ reproduces the Hessian within
the internal displacement space. The two steps are 0.004 and 0.002 bohr.
The table reports maximum differences in $\tau$ in cm⁻¹. The last
three columns extrapolate the Hessian as $(4K_{h/2}-K_h)/3$.

| System | Fixed 3, 0.004 | Fixed 3, 0.002 | Fixed 3 | Moving 3 | Moving 5 |
|---|---:|---:|---:|---:|---:|
| H₂O RKS LDA/VWN | 1.10e−7 | 2.71e−8 | 4.54e−10 | 3.59e−6 | 5.98e−7 |
| NH₂ UKS PBE0 | 7.69e−8 | 1.93e−8 | 1.07e−10 | 1.10e−6 | 8.40e−8 |

Numbers 3 and 5 refer to the PySCF integration level. At a fixed
level the displaced and analytic calculations share the same basis,
equilibrium geometry and isotope masses. Refining the grid decreases
the difference due to grid motion in both examples. The fixed-grid
extrapolations also agree with the analytic harmonic wavenumbers within
$4.7\times10^{-5}$ cm⁻¹.

With `--gpu` at level 3 the benchmark uses the same SCF and response
grid on an A100. The maximum absolute difference from the CPU in $\tau$
was $8.04\times10^{-13}$ cm⁻¹ for H₂O and $1.02\times10^{-12}$ cm⁻¹ for
NH₂. The maximum orbital residual on that device was
$1.12\times10^{-16}$ in atomic units. The production code respects
the grid settings on the supplied reference.

### Why some printed off-diagonal components differ

Even though $I'_{ab}=I'_{ba}$ exactly, the water `.vpt2` inertia
derivatives for mode 2 give −1.246502909239 and −1.246502750753
for the two orders of the first axis pair. The largest difference in
the printed $\tau$ is only $10^{-9}$ cm⁻¹. To isolate the source,
`inertia_check` diagonalises the unprojected, mass-weighted native
Hessian and retains its highest vibrational eigenvectors $L_i$. For
$R$ in Å and masses in amu, write
$T_{i,ab}=\sum_A\sqrt{m_A}L_{i,Aa}R_{Ab}$. In exact Eckart modes
$T_i=T_i^T$ and the inertia derivative with respect to a mass-weighted
coordinate can be written either as
$2\,{\rm tr}(T_i)\mathbf 1-T_i-T_i^T$ or
$2[{\rm tr}(T_i)\mathbf 1-T_i]$. Small residual rotations in the
unprojected modes make these expressions numerically different.

| System | Native maximum asymmetry | Full derivative error | Simplified expression error |
|---|---:|---:|---:|
| H₂O | 1.585e−7 | 7.94e−8 | 2.97e−10 |
| NH₂ | 3.633e−7 | 1.82e−7 | 2.95e−10 |
| H₂CO | 1.377e−6 | 6.89e−7 | 4.86e−10 |

All entries are in $\sqrt{\mathrm u}$ Å after independent mode sign
alignment. This accounts for the printed antisymmetric component to the
precision of the input coordinates and masses. It does not establish the
cause of every residual in $\tau$. Electrolites projects out rigid motions
and evaluates the full symmetric derivative. No fitted factors are used.
