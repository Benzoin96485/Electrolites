# Molecular HSE-3c (A06)

`composite(mol, 'HSE-3c')` runs a screened hybrid RKS or UKS calculation
in def2-mSVP with D3(BJ), ATM and gCP. This implementation follows
[Brandenburg, Caldeweyher and Grimme, PCCP 18, 15519 (2016)](https://doi.org/10.1039/C6CP01697A),
especially the electronic supplement, pp. S3–S6, Eqs. (1)–(3) and Table S1.
It covers ground-state molecular energies and analytic nuclear gradients.
The gas-phase benzene comparison below retains an **unresolved +119 µEh
electronic energy difference** from Table S2.

## Usage

Install the `composite` extra. A host run needs PySCF with custom Libxc
parameter support and `pyscf-dispersion`. The checks here used PySCF 2.13.0,
Libxc 7.0.0 and GPU4PySCF 1.8.1 on an A100.

```python
from pyscf import gto
from electrolites.composite_3c import composite

mol = gto.M(atom='O 0 0 0; H .3 .8 .4; H -.2 -.7 .6', basis='sto-3g')
mf = composite(mol, 'HSE-3c')  # add gpu=True to use GPU4PySCF
mf.grids.level = 3
mf.conv_tol = 1e-10
mf.conv_tol_grad = 1e-7
mf.kernel()
if not mf.converged:
    raise RuntimeError('SCF did not converge')
print(mf.components_3c())             # Eh
print(mf.nuc_grad_method().kernel())  # Eh/bohr
```

- The input basis is replaced in a copy. The basis in the Table S2 example
  is [the existing def2-mSVP](M6_COMPOSITE_3C.md#basis-sets) of
  [PBEh-3c](https://doi.org/10.1063/1.4927476), as specified on p. S4.
  The tables cover H–Rn, with the existing ECP and homologue conventions.
  The B–Ne DZ shells were reoptimized from the atomic definition.
  Other shells and ECPs come from Basis Set Exchange (BSD-3-Clause) or
  PySCF (Apache-2.0), detailed under [sources](M6_COMPOSITE_3C.md#sources).
  No CRYSTAL or ORCA basis tables are redistributed. Li and Be require
  s-dftd3 ≥ 1.6, available with `pyscf-dispersion` 1.7.
- Nonzero `mol.spin` selects UKS. The grid follows the nuclei by default
  in the gradient. Use a tight orbital residual for derivative comparisons.
  Changing the basis or enabling `density_fit` changes the calculation.
  An explicit change of the XC or range parameter is rejected.
- Both the short-range exact exchange and semilocal components run on the
  device with `gpu=True`. Device Libxc must support both HJS components
  and PBE correlation. The geometry corrections always run on the host.
  Periodic inputs and ghost atoms are excluded. No solid-phase lattice
  energy, property or empirical frequency scaling is implemented here.

## Exchange and correlation

Write $X_\omega$ for the HJS semilocal exchange with the kernel
$\operatorname{erfc}(\omega r)/r$. The SCF exchange and correlation use

$$0.42 X^\mathrm{HF}_{0.11} + X_0 - 0.42 X_{0.11}
  + C^\mathrm{PBE}_{\beta=0.03}.$$

There is no long-range exact exchange. Combining the two HJS ranges is
important because the modified PBE exchange, with $\kappa=1.0245$ and
$\mu=10/81$, is a **fit target** for $X_0$ and the fit has a residual
(SI Fig. S1). Both HJS terms use the same 15 fitted coefficients from
Table S1. For the ambiguous denominator in SI Eq. (2) we used the unit
constant in [Henderson, Janesko and Scuseria, JCP 128, 194105 (2008),
Eq. (42)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2812874/),

$$H(s) = \frac{\sum_{i=2}^7 a_i s^i}{1 + \sum_{i=1}^9 b_i s^i}.$$

[Libxc 7.0.0 IDs 525 and 526](https://gitlab.com/libxc/libxc/-/blob/7.0.0/src/gga_x_hjs.c)
share [the same HJS kernel](https://gitlab.com/libxc/libxc/-/blob/7.0.0/maple/gga_exc/gga_x_hjs.mpl).
Using distinct IDs prevents the PySCF parser from summing their prefactors.
All 16 external parameters of each are overwritten including the range,
so neither stock HJS fit is used. PySCF receives the explicit range tuple
$(\omega,c_\mathrm{LR},c_\mathrm{SR}-c_\mathrm{LR})=(0.11,0,0.42)$
on registration. On the GPU these two objects carry their own ranges,
including when the [general XC range repair](M2_DH_MGGA_RSH_GRAD.md)
is loaded. Ordinary composed range-separated functionals keep their
existing treatment. Tests exercise both orders of registration.

The tests normalize the hole from HJS Eqs. (35), (36) and (39) by
quadrature and integrate it against the full and screened kernels per
Eq. (29). They also evaluate the PBE correlation formula with `PW_MOD`.
The semilocal energy agrees within $2\times10^{-10}$ Eh per electron at
nine densities and reduced gradients $0.01\le s\le8$, including the
Libxc safeguard $\zeta=\max(s^2H(s),10^{-10})$. In water and NH₂ the
tests rebuild the electronic energy using full Coulomb ERIs minus
erf ERIs for short-range exchange, within $3\times10^{-9}$ Eh.

## D3 and gCP

D3(BJ) uses $(s_6,s_8,a_1,a_2)=(1,0,0.44110,4.51820)$ with ATM
($s_9=1$, SI p. S6). There is no SRB term.

| gCP level | $\sigma$ | $\eta$ | $\alpha$ | $\beta$ |
|---|---:|---:|---:|---:|
| PBEh-3c reference pairs | 1 | 1.32492 | 0.27649 | 1.95600 |
| Library `hse3c` preset | 1 | 1.32378 | 0.28314 | 1.94527 |
| HSE-3c, Table S1 | 1 | 1.40858 | 0.29083 | 1.95260 |

Both [s-dftd3 1.7.0](https://github.com/dftd3/simple-dftd3/blob/v1.7.0/src/dftd3/gcp/param.f90#L869-L885)
and [standalone gCP 2.3.2](https://github.com/grimme-lab/gcp/blob/v2.3.2/src/gcp.f90#L1505-L1522)
use the same atom factors for PBEh-3c and HSE-3c. They also share
[short-distance damping](https://github.com/dftd3/simple-dftd3/blob/v1.7.0/src/dftd3/gcp.f90#L248-L277).
We obtain each unordered PBEh-3c pair $E_0(R)$ from the library, including
the two directed atom contributions. We replace both radial functions
using $R$ in bohr, $S_0$ for the library overlap at PBEh-3c $\eta$
and $S_1$ for the reference Slater overlap at Table S1 $\eta$,

$$q = \sqrt{S_0/S_1}\,\exp(\alpha_0 R^{\beta_0}-\alpha_1 R^{\beta_1}),
\qquad E_1=qE_0,\qquad E'_1=qE'_0+q'E_0.$$

The derivative includes both exponentials and both logarithmic overlap
derivatives. The library convention probe and the derivative correction
for nearly equal Slater exponents are described in the
[3c overlap checks](M6_COMPOSITE_3C.md#nearly-equal-slater-exponents).
All nonzero pairs are transformed, retaining the library's distance
cutoff. The other three composites retain their existing parameter sets.

### Standalone gCP controls

The optional `--gcp` check exercises the authors' standalone program
with the preset and then its external parameter reader. Only the S1 radial
values change. The lines for the atoms come from that binary at run time.
The `v2.3.2` tag's `old/main.f90` prints a 2.3.0 banner and its
[normal exit](https://github.com/grimme-lab/gcp/blob/v2.3.2/src/gcp.f90#L2653-L2662)
uses Fortran `error stop`. The check requires normal completion text,
external parameter recognition, energy and gradient output.

The [parameter writer](https://github.com/grimme-lab/gcp/blob/v2.3.2/src/gcp.f90#L342-L350)
prints only five decimals for six-decimal atomic values of K–Br. On TiF₄
the standalone S1 energy exceeds this implementation by $1.40\times10^{-7}$
Eh. Changing only that output format to six decimals reduces the difference
to $5.46\times10^{-9}$ Eh. The six-decimal control gives the following
results. Gradients report the largest absolute Cartesian difference.

| Case | gCP here, Eh | Here − standalone S1, Eh | Gradient, Eh/bohr |
|---|---:|---:|---:|
| Benzene | 0.014840066855 | −4.25e−9 | 1.90e−10 |
| Water | 0.001259368849 | +6.49e−10 | 7.49e−10 |
| NH₂ | 0.000503086747 | +1.47e−10 | 1.55e−10 |
| Si–C | 0.000306925641 | +4.13e−11 | **3.89e−6** |
| KF | 0.000807266970 | −4.30e−10 | 1.80e−10 |
| TiF₄ | 0.016164269544 | −5.46e−9 | 1.00e−9 |
| CH₃Br | 0.010718368246 | −4.35e−9 | 1.82e−9 |

Si–C at 1.85 Å has a scaled Slater exponent gap of 0.09846. It enters
the [near-equal derivative branch](https://github.com/grimme-lab/gcp/blob/v2.3.2/src/gcp.f90#L2093-L2104).
The standalone gradient on C along the bond is 0.00007007286 Eh/bohr.
Fourth-order differences of **that program's own** ten-decimal energies
at steps 0.02 and 0.01 bohr give 0.00007395625 and 0.00007395917.
The analytic value here is 0.00007395848 and its independent energy
differences agree within $7\times10^{-12}$ Eh/bohr. The standalone
gradient fails this check by much more than the energy printing precision.
This test concerns the open-source gCP driver. It does not identify an
ORCA HSE-3c implementation.

## Benzene in the gas phase

SI p. S5 gives one carbon and one hydrogen in ångström. Six rotations
by multiples of 60° generate the 12-atom molecule with 102 spherical AOs.
Here are the level 3 host results and the Table S2 gas column.

| Component | Table S2, Eh | Here, Eh | Here − S2, Eh |
|---|---:|---:|---:|
| SCF including nuclei | −231.7435401518 | −231.743424255045 | +1.15897e−4 |
| D3(BJ) with ATM | −0.0068628129 | −0.006862812763 | +1.37e−10 |
| gCP | +0.0148400663 | +0.014840066855 | +5.55e−10 |
| Total | −231.7355628984 | −231.735447000953 | +1.15897e−4 |

Turning off ATM gives −0.006872192964 Eh. Using the library's `hse3c`
preset gives +0.014728953890 Eh for gCP in both tested libraries.
That would shift the total by −111.113 µEh and conceal most of the
electronic difference. The individual entries in Table S2 disambiguate
the parameter choice.

### Electronic controls

The SI mentions the sensitivity to numerical integration and a development
CRYSTAL14 build. Host SCF differences in µEh for grid levels 3, 4, 5
are +115.897, +119.475, +119.469. On the A100 the corresponding values
are +115.897, +119.474, +119.469, followed by +119.452 and +119.441 at
levels 6 and 7. The grid change within this implementation does
not explain the difference. The original development build and its
precise integration choices were unavailable for a matched comparison.

At level 3 the independently printed ORCA 7.0.0 PBEh-3c C and H shells
change this implementation's result by +0.0853 µEh. This control checks
our construction of def2-mSVP. It does not recover the unpublished details
of the example calculation.

`--exchange 3` keeps that grid and the stored-basis RKS density fixed.
It evaluates HJS Eqs. (36)–(44) independently at points above the Libxc
HJS density threshold $5\times10^{-12}$. These energy changes omit
orbital relaxation.

| Change | Eh |
|---|---:|
| Explicit HJS plus PBE correlation − Libxc | −1.42e−13 |
| Remove the $10^{-10}$ floor on $\zeta$ | +7.96e−9 |
| Sum of absolute responses to half the final printed decimal of each HJS coefficient | 3.10e−9 |
| Use PW in place of PW_MOD in the correlation formula | −8.55e−6 |
| Replace full-range HJS by its modified PBE target | +3.95e−2 |

The last-digit check uses independent symmetric perturbations of
$5\times10^{-11}$ to the 15 free coefficients. It estimates linear
sensitivity. Together these controls support the stated equations and
leave the origin of the Table S2 electronic difference open.

The native control `! HSE-3c NoRI NoAutoStart TightSCF` on the water
geometry in [Usage](#usage) stopped at the ORCA 7.0.0 simple input reader with
`UNRECOGNIZED OR DUPLICATED KEYWORD(S)`. `HSE3C` gave the same result.
On benzene, the shipped `otool_gcp m.xyz -l hse3c -grad -v` printed
the level and exited with status zero without a gCP energy. The same
command with `pbeh3c` reported 0.0152811376 Eh and normal termination.
The HSE-3c probes yield no ORCA energy comparison.

## Nuclear gradients and numerical limits

The benchmark reconstructs each displaced molecule and solves the SCF
from scratch. A normalized random direction with seed 3 displaces every
atom of the water example in [Usage](#usage) and of the NH₂ doublet
with N replacing O. The entries below are absolute differences between
central differences of total energies and analytic directional derivatives
in Eh/bohr at grid level 3.

| Reference | 0.002 bohr | 0.001 bohr | 0.0005 bohr |
|---|---:|---:|---:|
| Water RKS, host | 2.50e−7 | 6.36e−8 | 1.71e−8 |
| Water RKS, A100 | 2.52e−7 | 6.58e−8 | 1.92e−8 |
| NH₂ UKS, host | 2.54e−7 | 2.88e−8 | 2.73e−8 |
| NH₂ UKS, A100 | 2.35e−7 | 1.17e−8 | 4.36e−8 |

The largest host/device Cartesian gradient difference is
$1.83\times10^{-8}$ Eh/bohr, and the largest component of the vector
sum over atoms is below $1.2\times10^{-14}$ Eh/bohr. The shortest steps
on NH₂ are sensitive to the residual orbital gradient. The scanner
tests also tighten the orbital threshold to $10^{-8}$ for Richardson
extrapolation on a fixed (60, 194) atom grid with moving centers and
weights. The tests cover rigid motion and atom order of the corrections,
heavy-element mappings, spin limits, separated fragments, device-to-host
conversion and ordinary RSH calculations after registration.

The first derivatives include the grid response. The inherited DFT
Hessian has the [parent grid limitations](M6_COMPOSITE_3C.md#validation)
and uses finite differences for the correction Hessian. At level 3 a
separate spot check of the last H atom's z column on these two geometries
against displaced gradients (0.001 and 0.0005 bohr) gave maximum errors
of $2.12\times10^{-5}$ Eh/bohr² on the host and $1.95\times10^{-5}$
Eh/bohr² on the A100. Converge the grid separately for second derivatives.

## Reproduction

Run in an installed checkout. The benchmark prints JSON records in Eh
and Eh/bohr. Each grid step reuses the last density as its SCF guess.
The benchmark requires an orbital convergence tolerance of $10^{-7}$
with energy thresholds $5\times10^{-12}$ Eh on the host and
$5\times10^{-10}$ Eh on the A100. The stricter host energy setting
occasionally failed to converge within 50 cycles on GPU benzene.
The largest recomputed benzene orbital derivative was below
$1.2\times10^{-8}$ Eh for both backends. The benchmark rejects
unconverged solutions.

```sh
python -m pytest -q tests/test_3c_overlap.py tests/test_composite_3c.py tests/test_hse_3c.py
python -m benchmarks.hse_3c --benzene 3 4 5 --gradient
python -m benchmarks.hse_3c --gpu --gradient --benzene 3 4 5 6 7
python -m benchmarks.hse_3c --exchange 3
```

The optional basis control takes a local ORCA 7.0.0 output with H and
C `PrintBasis` blocks. We used this methane input and
`python -m benchmarks.hse_3c --benzene 3 --printed-basis job.out`.

```text
! PBEh-3c NoRI NoCOSX NoAutoStart TightSCF PrintBasis
* xyz 0 1
C 0 0 0
H .640 .65 .63
H -.64 -.65 .63
H -.64 .65 -.63
H .64 -.65 -.63
*
```

For the optional standalone program comparison, start in an extracted
[standalone gCP v2.3.2](https://github.com/grimme-lab/gcp/releases/tag/v2.3.2)
source tree. The SHA-256 of `src/gcp.f90` used here is
`aa44066d2193c0071938974b78ddc58355a56496b2957ff95cba5afeeddf9475`.
The second build increases only the atomic parameter output precision.

```sh
gfortran -O1 -ffree-line-length-none src/gcp_precision.f90 src/gcp_strings.f90 \
  src/gcp_version.f90 src/gcp.f90 old/main.f90 -o gcp5
sed '348s/F8.5/F9.6/' src/gcp.f90 > gcp6.f90
gfortran -O1 -ffree-line-length-none src/gcp_precision.f90 src/gcp_strings.f90 \
  src/gcp_version.f90 gcp6.f90 old/main.f90 -o gcp6
```

Return to the checkout and run
`python -m benchmarks.hse_3c --gcp /path/to/gcp5` and
`python -m benchmarks.hse_3c --gcp /path/to/gcp6`. All exchange and
correction calculations in the library itself use the installed
dependencies. These comparison executables are optional.
