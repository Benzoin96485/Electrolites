# Scalar-relativistic EFG, contact density and ⁵⁷Fe spectrum derivatives

[Roadmap I02 and I08](Electrolites_Next_Development_Plan.md) use the same
nuclear derivatives for electric-field gradients (EFGs), the charge density
sampled by a nucleus and the spin part of a magnetic hyperfine tensor.
These observables share one orbital response, one pass over the nuclear
integral derivatives for decoupling and, for X2C, one positive / negative
energy partition for the adjoint densities. All selected probes reuse them.

## Calling the drivers

```python
import numpy as np
from pyscf import gto, scf
from electrolites import efg_hfc, mossbauer
from electrolites.scalar_rel import scalar_relativistic

mol = gto.M(atom="Fe .1 -.05 .2; F .25 .12 1.96; F 1.57 -.32 -.68; F -1.49 .19 -.70",
            basis="def2-svp", spin=5, nucmod=gto.mole.dyall_nuc_mod, verbose=0)
mf = scalar_relativistic(scf.UHF(mol), "dkh2")
mf.run(conv_tol=1e-11, conv_tol_grad=1e-8)
assert mf.converged
u = np.array([[.37, -.16, .21], [.12, -.08, -.35],
              [-.33, .19, -.11], [.35, .22, .04]])
site, = efg_hfc.efg_grad(mf, atoms=[0], directions=u)
print(site["dV"][0], site["drho0"][0])

spin = [.25, -.6, 1.2]
fe, = mossbauer.gradients(mf, spin=spin, directions=u)
print(fe["d_dEQ_mm_s"][0], fe["d_field_t"][0])
print(fe["d_isomer_shift_mm_s"])   # None without a matching calibration
```

A direction is a displacement in bohr per mode unit. The result has
a leading mode index even for a single input direction. Omit
`directions` for all Cartesian derivatives with leading axes (atom,
xyz), per bohr. `atoms` selects the moving probes in return order.
`efg_hfc.gradients` also returns the [spin derivatives](M6_MAGNETIC_PC_GRAD.md)
for a positive spin polarization. `efg_grad` only computes the charge
observables. Select a different magnetic order or magnetization width
using `hfc_grad` separately. `dV`, `dV_el` and `dV_nuc` are traceless
symmetric EFG tensors in atomic units per coordinate. `drho0` is in
bohr⁻⁴ for a Cartesian derivative.

Real, all-electron molecular RHF/RKS and UHF/UKS in vacuum or with
[equilibrium PCM](M6_SCALAR_PCM_GRAD.md) are supported on PySCF and
GPU4PySCF. Use `mf.to_gpu()` for an already converged
reference or wrap the device mean field before the SCF. Scalar
Hamiltonian and response linear algebra run on the orbital backend.
The derivative AO expansion, libcint calls and per-site records use
host memory. Use complete canonical orbitals, integer occupations and
a differentiable electronic state. The occupancy and the SCF Hamiltonian
are checked before solving. Reset and reconverge after changing a nuclear
model. Direct, [RI-J](M6_SCALAR_PCM_GRAD.md#fitting-only-coulomb)
and RI-JK responses follow the reference SCF. The XC grid follows the
atoms by default.

* Use `nr` for the bare potential with point or Gaussian nuclei, `dkh1`,
  `dkh2` or `x2c` for the corresponding electric picture change.
  One-center decoupling is available for electric derivatives. The
  molecular magnetic operator at nonzero order requires full decoupling.
  ZORA supports the [spin response](M6_MAGNETIC_PC_GRAD.md) only.
* The charge width is fixed. Electrons sample the point nucleus or its
  Gaussian charge distribution. The other nuclei enter as point charges,
  as in [the static EFG](M1_EFG_HFC_BS.md). No derivative of a nuclear
  radius or fitted calibration parameter is included.
* The scalar route excludes frozen solvent, ECPs, external fields,
  two-electron picture change, nonlocal XC and general ROHF response.
  The one-electron vacuum HF case uses the actual occupied spin channel
  and the virtual block of the core Hamiltonian. In PCM use
  `scf.uhf.UHF(mol)` so the reference iterates the solvent.

## Electric adjoints

This is a further differentiation of the finite-basis
[scalar Hamiltonian](M6_DKH_ZORA.md) and [magnetic response](M6_MAGNETIC_PC_GRAD.md).
The electric probe is $G_{ab}=\partial_a\partial_b G$, with $G=1/r$
or its Gaussian convolution. Let $V_g=\langle i|G_{ab}|j\rangle$
and $W_g=\langle\nabla i|G_{ab}|\nabla j\rangle$ over uncontracted AOs.
The two effective densities $\Gamma_V,\Gamma_W$ satisfy

$$
M_{ab}=\Gamma_V:V_g+\Gamma_W:W_g,\qquad
M'_{ab}=\Gamma'_V:V_g+\Gamma'_W:W_g+
         \Gamma_V:V'_g+\Gamma_W:W'_g.
$$

The trace gives $\bar\rho'=-\mathrm{tr}(M')/(4\pi)$ and the electronic
EFG derivative is $-M'+I\,\mathrm{tr}(M')/3$. Add the direct derivative
of the field from the other nuclei. Neither operation requires principal
axes. The total charge density derivative contains the occupied metric
term and occupied–virtual CPHF/CPKS rotations of both spins. The factor
for doubly occupied restricted orbitals is two.

In the orthonormal momentum basis use $D$ for the charge density,
$P=\sqrt{2T}$, $E=c\sqrt{2T+c^2}$, $A=\sqrt{(1+c^2/E)/2}$ and
$B=Ac/(E+c^2)$. Define $\operatorname{sym}(X)=(X+X^T)/2$ and
$\mathcal L(X)=EX+XE$. In DKH2 write

$$
O=BW P^{-1}A-AVPB,\qquad
Z=D\mathcal L^{-1}(O)+\mathcal L^{-1}(DO).
$$

Moving the Sylvester solve onto the density gives

$$
\Gamma_V=ADA-\operatorname{sym}(AZBP),\qquad
\Gamma_W=BDB+\operatorname{sym}(BZAP^{-1}).
$$

DKH1 drops both $Z$ terms. For X2C use the normalized positive space
$K$, the complementary space $N$ and the [adjoint solution
$Z$](M6_MAGNETIC_PC_GRAD.md#how-the-spin-response-is-evaluated) for
the same density. With $F=KDK^T+\operatorname{sym}(N Z K^T)$ the
two electric adjoints are $F_{LL}$ and $P^{-1}F_{SS}P^{-1}$. The
off-diagonal block supplies the spin probe when evaluated on the spin
density. The nuclear derivatives of the two Sylvester inverses include
the changes of their coefficient matrices. The first-order metric
connection is applied both to the density entering the momentum basis
and to the adjoints leaving it. A translating one-center atomic block
has a fixed map. Only its density and the probe integrals vary.

## Differentiating the momentum probe

A spatial derivative of a Cartesian primitive yields two Gaussians on
the same center with powers lowered and raised by one. The derivative
map $T_{ciP}$ from the [SOMF integrals](../electrolites/isc/somf_gpu.py)
also covers spherical AOs. Its projection residual is checked before
the calculation. Differentiating the bra commutes with the momentum
operator, so the moving basis contribution to the contraction at atom
$X$ is

$$
-2\sum_{P\in X}\sum_{ij} T_{ciP}\,\Gamma_{W,ij}\,
       \langle\nabla P|G_{ab}|\nabla j\rangle .
$$

The negative sign converts spatial to center derivatives. Both sides
contribute equally. Mixed derivative-basis / original-basis integrals
use the two bra/ket orders of `int1e_ipipprinvp` and both Cartesian
orders of `int1e_ipprinvpip`. These include the contact distribution.
The center derivative of the moving probe cancels the sum of all basis
translations. Forming it from the other centers avoids cancellation
between large on-site terms. No numerical displacement or differentiated
five-index integral generator is required in the production path.

## Precision of the scalar core and orbital equations

Two conditioning issues are visible already on the sextet FeF₃ example.

1. **Primitive overlap.** The smallest eigenvalue for the uncontracted
   STO-3G example is $4.77\times10^{-7}$. Let $C=P L^{-T} U$ denote the
   transformation to an orthonormal kinetic basis. Here $P$ is a
   permutation, $L$ the Cholesky factor of the permuted overlap and $U$
   the orthogonal eigenvector matrix of the transformed kinetic energy.
   We form $C^{-1}=U^T L^T P^T$. For a full basis we restore the core as

   $$
   H=T+V+C^{-T}\bigl(H_{\rm kin}-\mathrm{diag}(t)-V_{\rm kin}\bigr)C^{-1}.
   $$

   Its derivatives and the adjoint of the electric probe use the same
   separation. Earlier reconstruction of the entire core through the
   primitive metric amplified roundoff in the EFG. On the same six
   displacements the DKH2 maximum static EFG difference from ORCA fell
   from $3.25\times10^{-7}$ to $1.68\times10^{-9}$ a.u. Changing the
   inverse alone left a $3.25\times10^{-7}$ difference. A reduced
   metric still requires projection of the full core and operator.
   Nuclear response of a molecular decoupling requires full rank.

2. **Loss of a response direction.** X2C/cc-pVDZ-DK (85 contracted and
   200 primitive functions) left a maximum unscaled residual of
   $1.15\times10^{-4}$ on CPU and $3.12\times10^{-7}$ on A100 after
   block Krylov refinement. Near-dependent unnormalized search vectors
   can hit the absolute cutoff prematurely. For a finite, real double
   solution that fails the existing check, the solver now retries just
   the failed columns by GMRES with normalized Arnoldi vectors and at
   most `max_cycle` additional steps each. Both the normalized solve and
   the final **unscaled coupled equations** must pass. The latter keep
   the original maximum tolerance $\max(10^{-8},20\,\mathtt{tol})$.
   [A 41-variable test](../tests/test_nuclear_response.py) with unit
   gaps and nearest-neighbor coupling 0.499 reproduces this without
   electronic integrals. Its maximum residual fell from $6.89\times10^{-5}$
   to $4.44\times10^{-16}$ on CPU. An insufficient iteration limit and
   an incorrect fallback solution both raise.

## Independent ORCA 7.0.0 comparisons

The [archive](../benchmarks/data/electric_pc_grad_orca7.json) contains
78 displaced single points. The [generator](../benchmarks/electric_pc_grad.py)
checks the exact input echo, convergence and program termination,
nucleus, multiplicity and tensor dimensions. It cross-checks the raw
EFG and, for Fe, the total HFC against the corresponding property-file
values within text rounding. The code reproduces energies and
$\langle S^2\rangle$ at all displacements before comparing derivatives.
No SCF amplitudes or guess files are shared between programs.

The five-point derivative $D(h)$ uses the four values at $\pm h,\pm2h$.
The `step=0` rows are $(16 D(h)-D(2h))/15$. Listed differences are
maxima in absolute value, over the upper triangle for tensors. These
compare analytic derivatives to differences of printed **static**
properties. The listed directions in bohr are held fixed, without
renormalization.

* CLi₃¹⁴⁺ uses the artificial, one-electron, noncoplanar
  [magnetic control](M6_MAGNETIC_PC_GRAD.md) with $h=0.00125$.
  Eight shifts per model permit three separate step sizes. Across NR,
  DKH1, DKH2 and X2C, including Gaussian DKH2 and X2C, the maximum
  extrapolated EFG and contact slope differences were $1.05\times10^{-8}$
  and $4.69\times10^{-7}$ bohr⁻⁴. The text prints `RHO(0)` to nine
  decimal places. A half-unit uncertainty at each point propagates to
  a worst-case bound of $6.60\times10^{-7}$ bohr⁻⁴ in this extrapolation.
* Neutral FeF₃ uses UHF/STO-3G, spin multiplicity six, no point group
  and $h=0.004$. The centers and direction are as in the example above.
  Six shifts per model give two step sizes. The maximum differences on
  the 30 displaced geometries in the single-thread CPU replay were $2.25\times10^{-9}$ Eh in energy,
  $4.60\times10^{-7}$ in $\langle S^2\rangle$, $2.37\times10^{-9}$ a.u.
  in EFG and $1.84\times10^{-9}$ bohr⁻³ in charge contact density.

| Fe model | EFG slope | Contact slope | Isotropic HFC slope | Symmetric SD slope | Selected HFC slope |
| --- | ---: | ---: | ---: | ---: | ---: |
| NR | 1.83e−8 | 2.37e−8 | 8.73e−8 | 1.86e−8 | 7.42e−8 |
| DKH1 | 5.79e−8 | 2.40e−7 | 2.94e−8 | 1.21e−4 | 3.79e−8 |
| DKH2 | 5.93e−8 | 2.22e−7 | 2.46e−8 | 8.31e−5 | 4.15e−8 |
| X2C | 1.05e−7 | 4.51e−8 | 3.91e−8 | 1.22e−8 | 6.32e−8 |
| DKH2, Gaussian | 4.74e−8 | 8.18e−8 | 1.29e−8 | 8.31e−5 | 6.15e−8 |

HFC entries in bohr⁻⁴ use ORCA's input prefactor
$10^6$ MHz bohr³ divided out of the result, retaining the $1/(2S)$
spin normalization. The last column compares the full reported tensor
with the [empirical component selection](M6_MAGNETIC_PC_SANDHOEFER.md)
at the displaced geometries, including the reversed AO ordering of
the DKH spin-dipole contribution. It uses the rule fixed on the
one-electron control. This reduces the DKH1 and DKH2 differences by three orders of
magnitude at the Fe center of this neutral many-electron system. On this X2C example both
residuals are already at the noise level. It cannot discriminate between
the two X2C conventions. The empirical rule is confined to diagnostics.
The physical driver retains all components including the antisymmetric part.

### Excluded SCF branch

An initial diatomic test used only the first two atoms and rows of the
FeF₃ geometry and direction, charge +2, multiplicity six and the same
DKH2 settings. At $+0.004$ bohr, ORCA found
$E=-1353.511689428276$ Eh, $\langle S^2\rangle=9.541791$. The local
MINAO start gave $-1353.47704946048$ Eh and 8.901729. At $+0.016$
bohr ORCA gave $-1353.51911876$ Eh and 9.746055. These energies and
spins do not establish a common differentiable SCF branch. We discarded
this series for property comparisons. It provides no evidence of an
error in either derivative implementation.


## Spectral response with and without a finite nucleus

The [⁵⁷Fe spectral response](M3_MOSSBAUER_GRAD.md) takes the electronic
slopes through the nuclear spin Hamiltonian, Boltzmann weights,
line strengths and Voigt functions. The spin expectation in the
example remains fixed. We use 8 K, direction $(4,8,-1)/9$, Lorentzian
and Gaussian full widths 0.25 and 0.13 mm/s, and 241 velocities from
−12 to 12 mm/s. A synthetic linear calibration with slope −0.41 and
intercept 0.2 at the central density exercises the shift response.
All displaced densities use this **same** origin and calibration.
These are chain rule controls without an experimental interpretation.
A measured isomer shift requires a fit for the actual Hamiltonian,
nuclear model, orbital and fitting bases, geometry protocol and solvent.

At each displacement a CPU calculation reoptimizes the orbitals from
the central density. The benchmark checks the smallest singular value
of both occupied cross-geometry overlap matrices. The minimum across
all six displacements in each of the two larger-basis calculations
was above 0.9984. The A100 analytic calculation uses the converged
central orbitals transferred to the device. Separately, tests converge
HF and KS references directly on the device.

| Model | Comparison to A100 analytic slope | EFG | Contact | Field (T) | Profile |
| --- | --- | ---: | ---: | ---: | ---: |
| DKH2 Gaussian, def2-SVP | CPU analytic | 1.19e−11 | 4.84e−13 | 1.67e−11 | 5.66e−10 |
| | $D(0.004)$ | 4.00e−7 | 3.14e−10 | 2.18e−7 | 3.78e−6 |
| | $D(0.002)$ | 3.13e−7 | 2.19e−9 | 2.91e−7 | 2.30e−7 |
| | Extrapolation | 3.08e−7 | 2.35e−9 | 3.24e−7 | 2.05e−7 |
| X2C, cc-pVDZ-DK | CPU analytic | 1.62e−10 | 2.15e−11 | 1.21e−9 | 1.50e−7 |
| | $D(0.004)$ | 1.74e−6 | 1.53e−6 | 7.04e−6 | 2.24e−4 |
| | $D(0.002)$ | 4.25e−7 | 3.47e−7 | 1.22e−6 | 1.45e−5 |
| | Extrapolation | 5.69e−7 | 2.68e−7 | 1.78e−6 | 8.42e−7 |

These are maximum absolute differences per mode unit. For X2C the
largest absolute profile derivative is 4.51. Its difference from the
five-point response falls by a factor of 15.4 on halving the step,
consistent with fourth-order truncation. The contact and EFG estimates
are already sensitive to SCF and integral noise. Extrapolation can
increase their individual errors. Tightening the electronic gradient
tolerance and raising the benchmark SCF limit to 300 cycles keeps an
occasionally slow displaced X2C calculation on the same state. A failed
SCF or occupied-space check stops the comparison.

## Reproduction

From the source tree, use PySCF 2.13 and, for `--gpu`, GPU4PySCF 1.8.1.
The electronic checks above used double precision and the configured
ORCA speed of light in both analytic and displaced controls.

```sh
python -m pytest -q tests/test_nuclear_response.py tests/test_electric_pc_grad*.py
python -m benchmarks.electric_pc_grad
python -m benchmarks.electric_pc_grad --gpu --spectra
python -m benchmarks.electric_pc_grad --gpu --spectra-only --case dkh22_gauss --basis def2-svp
python -m benchmarks.electric_pc_grad --gpu --spectra-only --case x2c2 --basis cc-pvdz-dk
```

For a fresh ORCA comparison, use separate scratch paths. Omit `--orca`
to revalidate an existing tree of inputs, outputs and property files.

```sh
job=$(mktemp -d "$SCRATCH/electric.XXXXXXXX")
python -m benchmarks.electric_pc_grad --orca "$ORCA_PATH/orca" \
    --work "$job/displacements" --archive "$job/check.json"
```
