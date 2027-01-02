# Nuclear derivatives of scalar-relativistic spin hyperfine tensors

Use `efg_hfc.hfc_grad` with a converged scalar Hamiltonian to obtain
the derivative of the [spin contribution](M6_MAGNETIC_PC.md) in MHz/bohr.
The same call accepts a stack of nuclear displacements in bohr per mode
unit. It returns derivatives in MHz per mode unit. No displaced SCFs enter
the calculation. Use [`efg_hfc.gradients`](M6_ELECTRIC_PC_GRAD.md)
to obtain both electric and spin derivatives in one response calculation
with DKH1, DKH2 or X2C.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import efg_hfc
from electrolites.scalar_rel import scalar_relativistic

mol = gto.M(atom="N 0 0 0; H 0 .79 .62; H 0 -.79 .62", spin=1,
            basis="6-31g", verbose=0)
mf = scalar_relativistic(scf.UHF(mol), "dkh2")
mf.run(conv_tol=1e-12, conv_tol_grad=1e-9)
n, = efg_hfc.hfc_grad(mf, [0])
print(n["dA"][1, 2])               # nitrogen tensor, displacement of H1 along z
print(n["dA_iso"].shape)           # (3, 3)
q = np.zeros((mol.natm, 3))
q[1:, 1] = (1., -1.)
mode, = efg_hfc.hfc_grad(mf, [0], directions=q)
np.testing.assert_allclose(mode["dA"][0], n["dA"][1, 1] - n["dA"][2, 1],
                           atol=2e-5, rtol=1e-8)
```

`atoms` selects the probes, keeping their order. It does not restrict
which centers move. Each result has the [usual metadata](M3_EFG_HFC_GRAD.md)
and the effective `picture_change` and `magnetization_zeta`. For each nuclear
coordinate or mode,

$$
 A' = A'_{\rm iso} I + A'_{\rm dip} + A'_{\rm antisym}.
$$

`dA_dip` is symmetric and traceless. `dA_antisym` is generally nonzero,
including for a single electron. `drho_spin` is the derivative of the
**bare** spin density averaged over the magnetization, in bohr$^{-4}$ for
Cartesian displacements. Converting the relativistic isotropic coupling to
a spin density by a bare Fermi-contact factor would change this observable.

* The order is 0 for `nr`, 0 or 1 for `dkh1` and `zora`, and 0, 1 or 2
  for `dkh2` and `x2c`. The highest supported order is the default.
  At order zero orbitals still respond to the chosen scalar Hamiltonian.
* The default `magnetization="charge"` follows the Gaussian or point
  charge of each nucleus. Use `"point"` or a fixed positive Gaussian
  exponent in bohr$^{-2}$ to decouple the dipole and charge models. The
  widths and nuclear g factors remain fixed during differentiation.
* Real molecular UHF and UKS in vacuum or with
  [equilibrium PCM](M6_SCALAR_PCM_GRAD.md), all electrons, integer occupations,
  complete orbitals and a differentiable SCF solution are required.
  Direct, [RI-J](M6_SCALAR_PCM_GRAD.md#fitting-only-coulomb) and RI-JK
  calculations use their matching orbital response. Apply
  `scalar_relativistic` before `density_fit`. Both PySCF and GPU4PySCF
  one-electron HF representations are supported in vacuum. Use an
  iterative `scf.uhf.UHF` reference for one electron in solution.
* For DKH1/2, [`dkh_hfc.gradients`](M6_DKH_HFC_GRAD.md) adds the
  orbital and explicit mixed derivatives in vacuum and equilibrium C-PCM.
  This spin-only route excludes orbital SOC response, diamagnetic correction,
  two-electron picture change, ROHF response, frozen solvent support,
  nonlocal functional, or applied field. Molecular one-center
  decoupling is unavailable at nonzero magnetic order. The original
  [nonrelativistic derivatives](M3_EFG_HFC_GRAD.md) retain their PCM path.

## How the spin response is evaluated

Keep the two AO indices of $B_{ab}=\langle i|F_a\partial_b|j\rangle$
in their original order and let $M_{ab}=B_{ab}-\delta_{ab}\sum_k B_{kk}$.
$F$ is the negative spatial gradient of the point or Gaussian potential.
For a fixed coupling prefactor $p_N$,

$$
 A'_{ab}/p_N = \Gamma:M'_{ab} + \Gamma':M_{ab},\qquad
 X:Y = \operatorname{Tr}(X^T Y).
$$

The adjoint density $\Gamma$ is shared by all nine components at all sites.
It need not be symmetric. In the bare limit $\Gamma=2D$ for the spin
density $D=D_\alpha-D_\beta$. The spin density observable uses
$-\sum_k(2D):B_{kk}/(4\pi)$. One-sided third derivatives of the Coulomb
integrals are contracted in shell blocks. The probe derivative equals the
negative sum of the AO center derivatives by translation invariance.

The coupled HF/KS response keeps the fixed-density two-electron and
moving XC grid terms. It replaces the ordinary core derivative in those
equations with the [scalar Hamiltonian derivative](M6_DKH_ZORA.md).
On the GPU this replacement is made in the occupied–MO block used by
GPU4PySCF. In one-electron HF the virtual space is diagonalized with the
same scalar core as the occupied state, with no induced mean field.
Projected directions are normalized before rank detection, and the output
restores their original amplitudes. All probes share the same orbital solve.

For DKH and X2C transform to the orthonormal momentum basis $b$. With
$s=b^T S' b$, the gauge $b'=-bs/2$ adds $-\{s,O\}/2$ to every operator
derivative and $+\{s,D\}/2$ to the density derivative. After decoupling,
the connection of the AO contraction $b\Gamma b^T$ must also be included.
Full rank is required for the uncontracted overlap. Divided differences
of the free-particle factors have finite equal-eigenvalue limits.

### DKH

Use $P=\sqrt{2T}$ and the [free-particle factors](M6_DKH_ZORA.md)
$E=c\sqrt{P^2+c^2}$, $A=\sqrt{(1+c^2/E)/2}$ and $B=Ac/(E+c^2)$.
Here $B$ without Cartesian indices is the diagonal factor. Let $V,W$
be the scalar potential and $\mathbf p\cdot V\mathbf p$ blocks. Define

$$
 O=BWP^{-1}A-AVPB,\quad
 \mathcal L(Y)=EY+YE,\quad Z=D\mathcal L^{-1}(O)+\mathcal L^{-1}(DO).
$$

Moving the magnetic perturbation onto the density gives

$$
 \Gamma=4cADB + 2c\left(AZAP^{-1}-PBZ^TB\right).
$$

Only the first term enters order 1. The second term differentiates both
placements of the odd operator in the second-order energy. The derivative
of an inverse Sylvester map reuses its unperturbed denominators. This
starts with the direct Pauli product in the
[Sandhoefer et al. comparison](M6_MAGNETIC_PC_SANDHOEFER.md).
The adjoint and nuclear derivatives here are derived from that finite-basis
operator. The printed article and the ORCA output are separate controls.


### X2C

Let $\mathcal H$ denote the unperturbed orthonormal Dirac matrix from
[the magnetic operator](M6_MAGNETIC_PC.md#dkh-and-x2c), $K=(R,XR)^T$
its positive subspace in the polar gauge and $N$ its negative subspace.
Here the two blocks are stacked vertically. Write
$H=K^T\mathcal H K$ and $H_-=N^T\mathcal H N$. A subscript $L$ or $S$
selects the large or small component of a matrix. Set

$$
 \begin{aligned}
  K' &= NY + K\Omega, & N'&=-KY^T,\\
  YH-H_-Y &= N^T\mathcal H'K,&
  R\Omega+\Omega R &=(N_L Y)^T-N_LY .
 \end{aligned}
$$

The first solve needs only gaps **between** the bands. The second enforces
a symmetric large block through sums of positive eigenvalues of $R$.
Neither differentiates eigenvectors through a degeneracy within a band.
In the adjoint direction solve

$$
 R\Lambda+\Lambda R = HD-DH,\qquad ZH-H_-Z=-2 N_L^T\Lambda .
$$

Then

$$
 G=KDK^T+\operatorname{sym}(NZK^T),\qquad
 \Gamma=4c\,G_{LS} P^{-1}.
$$

Order 1 omits the second term in $G$ but **retains** the nuclear response
of $K$. At order 2 both adjoint solves are differentiated. In particular
$H' = K^T\mathcal H' K + H\Omega-\Omega H$ and $H_-'=N^T\mathcal H' N$.
These are derivatives in a transported basis. Replacing $H_-'$ by its
diagonal would discard part of the response.

### ZORA

Evaluate the bare operator analytically. In the grid correction
$\langle i|(2c^2/(2c^2-V)-1) F_a\partial_b|j\rangle$ differentiate the
potential, quadrature weights, both orbitals, density and probe field.
Points move with their parent atom. For the Gaussian model the field
Jacobian is

$$
 \partial_j F_i =
 \delta_{ij}r^{-3}\mathcal P(3/2,\zeta r^2)
 - 3r_i r_j r^{-5}\mathcal P(5/2,\zeta r^2).
$$

$\mathcal P$ is the normalized lower incomplete gamma function. Both
factors are one for a point probe. The displacement entering this
Jacobian is the motion of the parent relative to the probe, which cancels
exactly on the probe's own grid. The model, SAP and nuclear potentials
share the same grid response. `grid_response=False` freezes only the KS
grid. The ZORA quadrature still moves with its defining potential.

## Verification

Run the first command to replay the stored one-electron controls.
Only regeneration needs an ORCA installation.

```bash
python -m benchmarks.magnetic_pc_grad
python -m benchmarks.magnetic_pc_grad --molecule
python -m benchmarks.magnetic_pc_grad --gpu
python -m pytest -q tests/test_magnetic_pc_grad{,_gpu}.py
python -m benchmarks.magnetic_pc_grad --orca "$ORCA_PATH/orca" \
    --work /new/scratch/dir --save /new/scratch/recomputed.json
```

### Displacements of the noncoplanar CLi₃¹⁴⁺ control

This is a synthetic one-electron diagnostic with the same basis and
absolute Cartesian frame as the [rotation test](M6_MAGNETIC_PC_SANDHOEFER.md).
The [benchmark](../benchmarks/magnetic_pc_grad.py) and
[64 ORCA 7.0.0 results](../benchmarks/data/magnetic_pc_grad_orca7.json)
fix the displacement vector, inputs, version, site, units and prefactor.
Each row below uses eight independent calculations at
$\pm h,\pm2h,\pm4h,\pm8h$ with $h=0.00125$ bohr. Form five-point slopes
$D(h)$, $D(2h)$ and $D(4h)$, then extrapolate $[16D(h)-D(2h)]/15$.
The maximum total-energy difference over all displacements is
$2.32\times10^{-11}$ hartree.

The entries are maximum absolute errors in bohr$^{-4}$ after dividing out
the nuclear prefactor. **Pauli** compares the analytic derivative with
independent displaced libcint `int1e_sa01sp` calculations, including all
nine unsymmetrized components. **Iso** and **SD** compare the analytic
trace/3 and symmetric traceless part with derivatives of the printed ORCA
tensor. **Selected** compares ORCA with the displaced, empirically
selected entries defined in the earlier rotation test, using the same
stencil for both. The selection rules were fixed before the displacements.

| Hamiltonian, order | Pauli | Iso | SD | Selected |
|---|---:|---:|---:|---:|
| NR, 0 | 3.74e−10 | 3.55e−8 | 3.55e−8 | 6.16e−8 |
| DKH2, 0 | 4.98e−10 | 8.00e−8 | 4.28e−8 | 9.50e−8 |
| DKH1, 1 | 3.07e−9 | 1.15e−7 | 7.220e−3 | 1.35e−7 |
| DKH2, 1 | 2.14e−9 | 1.03e−7 | 7.220e−3 | 1.42e−7 |
| DKH2, 2 | 2.09e−9 | 1.19e−7 | 7.469e−3 | 1.42e−7 |
| DKH2, 2, Gaussian | 1.36e−9 | 1.07e−7 | 7.469e−3 | 1.30e−7 |
| X2C, 1 | 3.96e−10 | 4.73e−8 | 3.897e−5 | 5.48e−8 |
| X2C, 2 | 2.93e−10 | 4.73e−8 | 3.897e−5 | 5.47e−8 |

For DKH2 at order 2, the full Pauli error falls from $7.41\times10^{-5}$
to $4.64\times10^{-6}$ to $2.92\times10^{-7}$ before extrapolation.
In contrast, the SD discrepancy is 0.007425, 0.007466 and 0.007469.
The X2C SD discrepancy agrees in size with the derivative of the
antisymmetric part ($3.899\times10^{-5}$). The DKH2 discrepancy is much
larger and also needs the AO reversal of the spin-dipolar operator to
reproduce the output. These tests measure derivatives of ORCA's printed
`aiso,adip` tensor, not an ORCA analytic derivative or a specific
internal implementation. No fit to those entries is used.

### Relaxed polyatomic tests

The NH₂/6-31G benchmark rebuilds every SCF at two five-point step sizes
(0.003 and 0.0015 bohr). It checks all three sites, nine tensor elements
per site divided by the site prefactor, and each bare spin-density
derivative. The ten cases include UHF, PBE0 UKS, conventional and fitted
integrals, all three ZORA model potentials, an independent magnetization
width and deliberately broad nuclear charges. Some use reduced speeds
of light to magnify small terms. The maximum CPU error is
$2.13\times10^{-9}$ bohr$^{-4}$ across both step sizes. Grid level zero
on the UKS controls tests differentiation of that discrete functional.
It is not a grid-convergence recommendation.

Ten independent A100 runs with GPU4PySCF 1.8.1 gave a maximum of
$6.33\times10^{-9}$ bohr$^{-4}$ for the same checks. In an initial run
the default DIIS history lost the fine residual directions, and the X2C
reference did not meet the tight convergence criterion. The benchmark
now uses the same constant factor of $10^5$ on the DIIS error vectors on
both backends. This keeps their Gram matrix above the numerical rank
threshold without changing the SCF equations. The driver checks
convergence at every displacement. The scaling is local to the
benchmark. The default SCF algorithms are unchanged.

Also tested are a random nonsymmetric operator basis, an infinitesimal
rotation ($A'=\Omega A-A\Omega$), translation, dependent directions,
the nonrelativistic limit, both one-electron spin representations and
round trips through density fitting. The fitted backend conversions
keep a separate helper and Hamiltonian cache for the CPU and the GPU.
Only real decoupling and response algebra, matrix products and quadrature
contractions run on the GPU. libcint, preparation of grid values and
per-site result records use host memory.

### Reference consistency

Run the scalar SCF before taking derivatives. Wrapping previously converged
nonrelativistic orbitals can give a small Fock residual even though the
response is wrong. For UHF H₃/STO-3G at (0,0,0), (0.18,1.5,−0.05) and
(0.3,0.26,1.77) Å the residual after wrapping with DKH2 is about
3.18e−5 Eh. Rerunning the SCF changes the spin derivative by up to
0.042 MHz/bohr. The derivative checks both the solved Hamiltonian and
the current canonical orbitals. The Hamiltonian cache snapshots nuclear
coordinates, charges, model flags and Gaussian widths independently of
the temporary integral origins. After changing a nucleus, call
`mf.reset()` and converge the SCF again.
