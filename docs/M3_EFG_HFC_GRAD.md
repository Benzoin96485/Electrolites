# I02 · Nuclear derivatives of FC, SD, contact density and EFG

[`electrolites.efg_hfc`](../electrolites/efg_hfc.py) differentiates the
[static point-nucleus operators](M1_EFG_HFC_BS.md) with respect to Cartesian
nuclear coordinates. The probe follows the selected nucleus. A single
CPHF or CPKS calculation supplies the orbital response for all requested
nuclei, including both the charge and spin observables of an open shell.

A `scalar_relativistic` reference selects [electric picture change and
finite nuclei](M6_ELECTRIC_PC_GRAD.md) for `efg_grad`, [spin picture
change](M6_MAGNETIC_PC_GRAD.md) for `hfc_grad` and a shared orbital
response for `gradients`, including [equilibrium PCM](M6_SCALAR_PCM_GRAD.md).
ZORA supports the magnetic operator only.
The point-nucleus derivation below covers the original nonrelativistic path.

```python
from electrolites import efg_hfc
from pyscf import gto, scf

mol = gto.M(atom="N 0 0 0; H 0 0.79 0.62; H 0 -0.79 0.62",
            spin=1, basis="def2-svp")
mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
r = efg_hfc.gradients(mf, atoms=[0])[0]
print(r["dA_iso"][1, 2])      # nitrogen FC response to moving H1 along z
print(r["dV"][0, 0])          # 3 by 3 EFG response to moving N along x
print(r["drho0"])             # all nuclear derivatives of the N contact density
```

`efg_grad(mf, atoms=...)` and `hfc_grad(mf, atoms=...)` select one family.
Each routine returns one dictionary per probe in the given order, or one
for every atom by default. All arrays are on the host. By default the first two
indices are the displaced atom and its Cartesian direction. The final two
indices of a tensor are Cartesian components in the laboratory frame.
All atom indices start at zero.

| Key | Default shape per probe | Units |
|---|---|---|
| `dV`, `dV_el`, `dV_nuc` | (natm, 3, 3, 3) | EFG atomic units per bohr |
| `drho0`, `drho_spin` | (natm, 3) | bohr⁻⁴ |
| `dA_iso` | (natm, 3) | MHz/bohr |
| `dA_dip`, `dA` | (natm, 3, 3, 3) | MHz/bohr |

`drho0` is the derivative of the total electron density at a point nucleus.
It can enter [Mössbauer analysis](M3_MOSSBAUER.md) when the calibration
matches the reference and the contact operator. Finite nuclear volume,
picture change and empirical isomer shifts require separate treatment.

## Selected displacement directions

Set `directions` to the derivative of the nuclear positions (bohr) with
respect to a chosen parameter. This can be one array of shape `(natm, 3)`
or a stack of shape `(n, natm, 3)`. For example, to move the two H atoms
in the example above in opposite directions along the y axis, use

```python
import numpy as np

u = np.array([[0., 0., 0.], [0., 1., 0.], [0., -1., 0.]])
mode = efg_hfc.gradients(mf, atoms=[0], directions=u)[0]
print(mode["dA_iso"][0])      # MHz per unit amplitude
print(mode["dV"][0])          # (3, 3) in a.u. per unit amplitude
np.testing.assert_allclose(mode["dV"][0], r["dV"][1, 1] - r["dV"][2, 1],
                           atol=1.e-8, rtol=0)
```

This option is available on `gradients`, `efg_grad`, `hfc_grad` and
`mossbauer.gradients`. A leading mode axis of length `n` replaces the
atom and Cartesian displacement axes, including for a single input.
All other axes are unchanged. The caller supplies the displacement
amplitude and any mass weighting. Reversing a mode reverses the result.
The `atoms` argument continues to select the probe sites only.

The solver rescales nonzero input rows by their largest component for a
rank test. The right singular vectors with singular values above
$\epsilon_{\rm mach}\,\max(n,3N)\,\sigma_{\max}$ span the independent
directions. For each, contract **both** the overlap and explicit Fock
derivatives before solving the coupled orbital equations. Include the
occupied block of the orbital derivative in the induced potential.
Project the explicit AO, probe and nuclear terms onto the same directions.
The final transformation restores the input order and amplitudes.
Proportional inputs reuse a solve, and zero displacements have zero
response. `response_residual` refers to the orthonormal directions.

This reduces the number of coupled right-hand sides when only a few
displacements matter. Construction of the Cartesian Fock derivatives,
the underlying grid and cavity contributions, and the derivative
one-electron integrals still carries the full atom cost. Omitting
`directions` preserves the full Cartesian calculation.

The [mode tests](../tests/test_hyperfine_modes.py) compare arbitrary
combinations with the Cartesian arrays and check a solvated UKS
displacement against four independent reoptimizations. They also rotate
an isolated UHF molecule. For an antisymmetric rotation generator $W$
the derivative of a tensor $T$ in laboratory axes is $WT-TW$. Contact
densities and isotropic couplings are invariant. Further checks include
one-electron and completely occupied orbital spaces, a redundant stack
spanning more than one block, and input vectors differing in amplitude
by twelve orders of magnitude.

## Reference and scope

For the nonrelativistic point-nucleus implementation the following limits apply.

- Use a converged real molecular RHF, RKS, UHF or UKS reference with integer
  occupations and all-electron point nuclei in vacuum or equilibrium PCM.
  `gradients` returns hyperfine derivatives for UHF or UKS with
  `mol.spin > 0`. `hfc_grad` requires this case. `g_factors` accepts the
  same overrides by atom index or symbol as `hfc`. The `prefactor`
  includes the spin denominator.
- Conventional, RI-J and RI-JK integrals are supported. Use
  `mf.density_fit(auxbasis="weigend", only_dfj=True)` before SCF for
  fitted Coulomb with direct exchange. For semilocal functionals, global and
  range-separated hybrids, the reference needs an available analytic XC
  kernel. The meta-GGA route includes kinetic-energy density. Nonlocal
  correlation, external fields, ECPs and relativistic
  operators are excluded.
- By default the XC quadrature moves with the atoms. `grid_response=False`
  keeps its coordinates and weights fixed. This changes the derivative of
  the discretized functional, especially on coarse grids. CPU grid response
  supports per-element `grids.atom_grid` overrides. It matches regenerated
  points and weights to those used in the original SCF. Keep the same
  quadrature settings and SCF state throughout any displacement test.
  Restricted fixed-grid meta-GGA response avoids an overlapping GPU
  contraction. See the [same-orbital controls](M3_RKS_HESSIAN_RESPONSE.md#effects-on-two-observables)
  for M06-L, M11 and TPSSh, including density fitting.
- `backend` records the SCF response backend. On a GPU reference the Fock
  and overlap response, coupled solve and final orbital contractions use
  device arrays. The explicit probe integrals use host libcint on both
  backends. The response solver reports `response_residual`, the maximum
  absolute residual before preconditioning. Positive finite occupied-to-virtual
  energy gaps are required when coupled rotations exist. With only empty or
  full spin spaces, orthonormality alone determines the response.
- The results cover first-order spin-density terms. Derivatives of
  [spin–orbit contributions](M3_EPR_RESPONSE.md), correlated densities and
  principal axes lie outside this interface.

## Fitted Coulomb with direct exchange

For nonrelativistic RI-J references, solve the coupled equations with
the original SCF kernel. Add the difference between fitted and direct
Coulomb derivatives to the conventional force terms, using the
[RI-J nuclear perturbation](M3_VCD_RESPONSE.md#fitted-scf). Exchange,
including long-range exchange, stays direct. With PCM the explicit
reaction potential enters the direct part once. The density-dependent
reaction field enters the coupled kernel. Both full Cartesian and
directional solves use the same auxiliary basis and metric derivatives.

`python -m benchmarks.efg_hfc_rij --label nh2 --xc camb3lyp` compares
both solves with four fully reoptimized displacements. The point densities
are also evaluated directly from AOs at the displaced nuclei. For
NH₂/6-31G* with weigend, displacements of 0.008 and 0.004 bohr times
the direction in the script gave extrapolated errors of 1.74e-8 a.u./bohr
for EFG and 1.02e-6 MHz/bohr for HFC. The [tests](../tests/test_efg_hfc_rij.py)
also cover closed shells, fixed and moving grids, COSMO, C-PCM,
IEF-PCM, SS(V)PE and both PCM/DF attachment orders. For fixed grids
the steps shrink to 0.00025 and 0.000125 bohr to resolve the sharp
core density moving through stationary points.

### One-electron nuclear response

PySCF's CPU `HF1e` solver diagonalizes just the core Hamiltonian.
The corresponding force term is its derivative and the induced
two-electron potential vanishes. Earlier versions used ordinary
UHF response with the bare orbital energies. To reproduce the discrepancy,
run `python -m benchmarks.efg_hfc_rij --label core --fit exact` and
repeat with `--fit jk`. The `mixed` control holds the determinant and
eigenvalues fixed while substituting ordinary UHF force and response
terms. On H₃²⁺/6-31G* the changes in the directional HFC were 1255.77
and 1256.92 MHz/bohr respectively, matching the prior implementation.
The corresponding EFG changes were 0.21313 and 0.21332 a.u./bohr.
Using the core consistently gives errors below 8.60e-8 MHz/bohr and
2.01e-10 a.u./bohr against displacements for all three integral choices.

An explicit `scf.uhf.UHF(mol)` retains its actual exchange response.
For this geometry the two drivers agree to 6e-12 MHz/bohr with conventional
or RI-JK integrals. With RI-J, only the ordinary UHF solver has incomplete
self-interaction cancellation, changing the projected HFC derivative by
0.300 MHz/bohr. Each driver agrees with its own displaced SCFs. Use
`--label uhf1` for this ordinary UHF control.

## Equilibrium solvation

Attach the solvent before solving the SCF. This example reuses `mol` above
with the water dielectric used for the I08 response check.

```python
from pyscf import dft, solvent

mf = solvent.PCM(dft.UKS(mol, xc="B3LYP5"))
pcm = mf.with_solvent
pcm.method = "COSMO"
pcm.eps = 80.151
pcm.surface_discretization_method = "ISWIG"
mf.run(conv_tol=1e-12, conv_tol_grad=1e-9)
r = efg_hfc.efg_grad(mf, atoms=[0])[0]
print(r["solvent"], r["drho0"])
```

The reaction field changes the electronic state and its response. The
static EFG and its derivative include the molecular nuclei and electrons
only. No field-gradient operator for apparent surface charges is added.
The `solvent` entry reports `method`, `eps`, `equilibrium`, `surface` and
`lebedev_order`. Equilibrium response runs on a private solvent object and
preserves the caller's vertical-response setting and surface charges.
The PCM cavity follows the nuclei even for `grid_response=False`.

The [PCM discretization](https://pyscf.org/_modules/pyscf/solvent/pcm.html)
maps the total solute potential $\phi$ on the surface to the variational
charge $q=(K^{-1}R+R^TK^{-T})\phi/2$. For both C-PCM and COSMO, $K=S$
and $R=-fI$. Their factors are $(\epsilon-1)/\epsilon$ and
$(\epsilon-1)/(\epsilon+1/2)$ respectively. These paths reuse the
[fixed-geometry response cache](../electrolites/_raman.py). IEF-PCM
and SS(V)PE use the backend's full forward and adjoint response.
SWIG and ISWIG cavities are supported.

The derivative has two parts. The
[SCF Hessian driver](https://pyscf.org/_modules/pyscf/solvent/hessian/pcm.html)
supplies the explicit derivative of the reaction potential at fixed AO
density, including the moving cavity and nuclear source. Each iteration
of the coupled equations includes the induced potential from the change
of the total density
$D'_\alpha+D'_\beta$. Both spins see the same potential. The full orbital
response also enters the derivatives of spin observables. Frozen fields,
non-PCM models and SCFs solved before attaching the solvent are excluded.

For one electron, use `scf.uhf.UHF(mol).PCM()` explicitly. PySCF 2.13.0
can select [`HF1e`](https://pyscf.org/_modules/pyscf/scf/uhf.html)
with `scf.UHF(mol)`. Its one-electron shortcut diagonalizes the bare
core Hamiltonian without iterating the solvent. We reject this combination.
For HHe²⁺ at 1.4 bohr with def2-SVP, COSMO, SWIG, order 11 and
$\epsilon=80.151$, the shortcut gave $-1.3102045844$ hartree and an
empty energy breakdown. Iterative UHF gave $-1.9237515299$ hartree
including $-0.6136480498$ hartree of solvent energy. The hydrogen
contact-density derivative with respect to the He coordinate along the
bond is $-0.1443180340$ bohr⁻⁴ with the iterative reference.

## Differentiation

For one spin channel let $M_{ab}=D:Q_{ab}$, where $Q_{ab}$ is the
AO matrix of $\partial_{K_a}\partial_{K_b}|r-R_K|^{-1}$, including its
contact distribution. With $D=f C_o C_o^T$ and $f=2$ for a restricted
reference or $1$ for each unrestricted spin, the derivative is

$$
 M'_{ab}=D:Q'_{ab}+2f\,C_o':(Q_{ab} C_o).
$$

The second term uses [the shared nuclear response](../electrolites/_nuclear_response.py).
It includes the occupied normalization change $-S'_{oo}/2$, its induced
potential and the occupied–virtual response driven by $F'-S'\epsilon_o$.
The orbital term is contracted directly. No displaced SCFs or full stacks
of density derivatives are needed.

The PySCF 2.13 first-order XC potential uses fixed grid points. For an
integrand $B_g$ of a potential matrix and quadrature weight $w_g$,
the CPU path therefore adds
$\sum_g w'_g B_g+\sum_{g\in A}w_g\partial_c B_g$
for displacement $R_{Ac}$. The spatial derivative acts on both AO factors
and on the potential via $f_{\rm xc}\partial_c(\rho,\nabla\rho,\tau)$.
This uses the actual SCF quadrature, including pruning. GPU4PySCF supplies
its own moving-grid Fock derivative.

To obtain $Q'$, denote a pair of differentiated AOs with the Coulomb
operator between them by $(a|b)$. Subscripts on AOs are electronic spatial
derivatives. Integration by parts twice gives
$Q_{ab}=(ab|)+(a|b)+(b|a)+(|ab)$. Moving the bra center along $c$
at fixed probe gives

$$
 -(cab|)-(ca|b)-(cb|a)-(c|ab).
$$

The ket contributes equally upon contraction with a symmetric density.
The [implementation](../electrolites/_efg_hfc_grad.py) evaluates
`int1e_ipipiprinv` and `int1e_ipiprinvip` in atomic shell blocks.
By translation invariance the derivative at the probe atom, including its
own moving basis, is the negative sum of the other **explicit** derivatives.
The relaxed term is then added separately for every atom.

For $u=(R_A-R_K)/d$, $A\ne K$, the nuclear EFG derivative is

$$
 \frac{3Z_A}{d^4}\left(\delta_{ca}u_b+\delta_{cb}u_a+
 \delta_{ab}u_c-5u_c u_a u_b\right).
$$

The derivative for $K$ again follows by translation. From the sum and
difference of the two spin channels use $\rho'=-\mathrm{tr}(M')/(4\pi)$,
$V'_{\rm el}=-\mathrm{dev}(M'_{\rm total})$,
$A'_{\rm iso}=p(8\pi/3)\rho'_{\rm spin}$, and
$A'_{\rm dip}=p\,\mathrm{dev}(M'_{\rm spin})$. Here
$\mathrm{dev}(X)=X-I\mathrm{tr}(X)/3$ and $p$ is the conversion factor
shared with the static hyperfine code.


## Independent checks

The [CPU tests](../tests/test_efg_hfc_grad.py) use a symmetry-broken
geometry of NH₂ and H₂O in def2-SVP. A central difference $D_h$ comes
from two fully reconverged SCFs. The extrapolation
$(4D_{h/2}-D_h)/3$ uses $h=0.008$ bohr along a displacement that moves
all three atoms in all three directions. Densities at the moving nuclei
are also computed directly from the AO values. The tests enforce translation
invariance, tensor symmetry and trace constraints, and the rotational
commutator identities for HF. A separate Cartesian-basis check differentiates
the integral with arbitrary fixed spin densities. The SCF tests include
UHF, RHF, SVWN, PBE0, TPSS, CAM-B3LYP and a fitted PBE0 reference.

Selected maximum absolute differences from the extrapolation in the units
listed above, using two BLAS threads and level 0 quadrature for DFT, were

| System | `dV` | `dA_iso` | `dA_dip` | `drho0` |
|---|---:|---:|---:|---:|
| NH₂ UHF | 1.30e-9 | 1.31e-7 | 7.60e-8 | 6.98e-11 |
| NH₂ UKS PBE0 | 1.77e-8 | 4.89e-7 | 8.64e-7 | 5.25e-9 |
| NH₂ DF-UKS PBE0 | 1.71e-9 | 6.02e-8 | 9.40e-8 | 5.57e-10 |
| NH₂ UKS TPSS | 1.63e-9 | 1.54e-7 | 8.05e-8 | 3.09e-10 |
| NH₂ UKS CAM-B3LYP | 2.08e-9 | 6.41e-8 | 8.86e-8 | 1.50e-10 |
| H₂O RHF | 7.18e-10 | — | — | 3.40e-9 |
| H₂O RKS PBE0 | 1.34e-9 | — | — | 4.03e-9 |

The [GPU tests](../tests/test_efg_hfc_grad_gpu.py) compare the response
of identical orbitals and densities on both backends. A separate UKS PBE0
test uses GPU SCFs at the central and displaced geometries, and the static
device probe integrals for the displacement reference.

### Solvated molecules

The [PCM tests](../tests/test_efg_hfc_pcm.py) rebuild and equilibrate
the cavity at every geometry. They cover all four SCF families plus
density fitting, both discretizations and the four solvent models above.
A separate check compares finite differences of the solvent AO matrix
at fixed density to the solvent part of the explicit Fock derivative.
Another varies both spin densities at fixed geometry, including a pure
spin mode that must induce zero net charge. The absolute tolerances for
these two tests are $10^{-8}$ and $10^{-9}$ in atomic units. At
$\epsilon=1$ the full tensors agree with the vacuum limit to $10^{-10}$.

For NH₂ UKS B3LYP5/COSMO with $\epsilon=80.151$, level 3 XC quadrature
and order 29 ISWIG, the maximum errors against extrapolation are
$5.15\times10^{-9}$ for `dV`, $5.20\times10^{-10}$ for `drho0` and
$2.77\times10^{-7}$ for `dA` in the units above. This test uses 33,520
XC points and 586 surface points. At level 0 and order 11, switching
off XC grid motion changes the same derivatives by up to 0.06891,
0.03669 and 7.365 respectively. For the fixed-grid check, sharp core densities
move through stationary quadrature points, so the displacement pair
is reduced to 0.001 and 0.0005 bohr. The maxima against extrapolation
are $6.6\times10^{-9}$, $9.7\times10^{-10}$ and $3.3\times10^{-7}$
respectively. All these checks retain the cavity response. The tight
CPU molecular displacement tests scale all DIIS error vectors uniformly
to keep the smallest residuals above the linear-dependence threshold.
This does not alter the production SCF settings.

The SWIG tests include NH₂ with a 61 × 302 override for N and level 0
for H. A separate quadrature test uses `mossbauer.configure_grid` on
FeCl₄⁻, with 360 × 590 for Fe and level 5 for Cl. This generated 277,144
points after angular pruning. The test integrates a fixed oscillatory
Gaussian, isolating the motion of the numerical grid from SCF response.
The weight derivative contributes $-0.0041175170$ and point motion
contributes $+0.0040715934$. The sum agrees with two
extrapolations from three step sizes to within $2\times10^{-13}$.

For the A100 checks the same CPU orbitals were transferred to GPU4PySCF.
The seven solvent cases cover C-PCM, COSMO, IEF-PCM and SS(V)PE,
including both XC grid settings for conventional UKS B3LYP5/COSMO and
a separate fitted calculation. Across all probe sites the CPU and GPU
components agree within $2\times10^{-8}$ for the EFG and contact densities
and $2\times10^{-5}$ for the hyperfine derivatives. A separate native
GPU test solves the five UKS B3LYP5/COSMO geometries on the device,
evaluates the displaced nitrogen densities directly at the nucleus,
and checks `dV` and `drho0` against two-step extrapolation to $10^{-6}$.

### ORCA 7.0.0

The [benchmark](../benchmarks/efg_hfc_grad.py) uses
[ORCA's EPRNMR properties](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/epr.html)
at six independent NH₂ geometries for each of three settings. It requests
`aiso`, `adip`, `fgrad` and `rho` with no spin–orbit term. The
[archive](../benchmarks/data/efg_hfc_grad_orca7.json) contains Cartesian
tensors and hyperfine prefactors from `sp.property.txt`, plus contact
densities from `sp.out`. The comparison uses finite differences of these
static ORCA values. The Electrolites side is analytic.

For reproducibility the ORCA decks disable SOSCF and use
[`ConvCheckMode 0`](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/scf.html)
with tight density and gradient thresholds. The two programs' default
hyperfine prefactors differ by 2.085 ppm for ¹⁴N and 2.708 ppm for ¹H.
The matched columns multiply each ORCA tensor by the ratio of the
Electrolites and ORCA prefactors for that nucleus before separating FC
and SD. The default column retains each program's own factor.

The table gives the maximum absolute derivative errors over all probes
and Cartesian components. Each row extrapolates the indicated pair of
steps in bohr. The UKS calculation on the Electrolites side uses an
unpruned grid with 110 radial and 770 angular points per atom.

| ORCA reference | Steps | `dA` default | FC matched | SD matched | `dV` | `drho0` |
|---|---|---:|---:|---:|---:|---:|
| UHF | .020, .010 | 1.96e-4 | 4.35e-6 | 3.10e-6 | 5.09e-8 | 2.97e-8 |
| UHF | .010, .005 | 1.97e-4 | 3.94e-6 | 4.66e-7 | 6.10e-9 | 1.05e-7 |
| PBE0 DEFGRID3 | .010, .005 | 2.08e-3 | 1.89e-3 | 4.06e-4 | 5.22e-6 | 3.90e-6 |
| PBE0 dense | .010, .005 | 1.69e-3 | 1.62e-3 | 2.05e-4 | 2.69e-6 | 2.37e-6 |

On switching only the ORCA quadrature to `AngularGrid 7 IntAcc 9
GridPruning 0 HGridReduced false`, the SD and EFG residuals roughly halve.
The remaining PBE0 differences are sensitive to quadrature. Matching the
angular point count leaves different radial grids and integration details.
The comparison does not establish an ORCA defect. ORCA prints `RHO(0)` to
nine decimal places, which also limits small-step comparisons.

### Iron probe

The optional `--fe` run uses the [FeCl₄⁻ geometry](../benchmarks/molecules/tmc_fecl4.xyz),
sextet DF-UHF/def2-SVP with def2-universal-jkfit in vacuum. It displaces Fe
and one Cl together along different vectors. The ⁵⁷Fe site has
$d\rho_0/dh=0.1631326656$ bohr⁻⁴ along this path. The table compares the
analytic result with independent point values of the total and spin
densities and displaced static tensors. No isomer-shift calibration enters.

| Step in bohr | `dV` | `dA_iso` | `dA_dip` | `drho0` | `drho_spin` |
|---|---:|---:|---:|---:|---:|
| .012 | 7.94e-6 | 6.48e-5 | 6.30e-6 | 3.55e-6 | 2.24e-6 |
| .006 | 1.99e-6 | 1.59e-5 | 1.62e-6 | 8.66e-7 | 5.48e-7 |
| Extrapolated | 3.11e-9 | 4.42e-7 | 1.07e-7 | 3.00e-8 | 1.55e-8 |

For the I08 solvent check, `--fe --cosmo` switches to DF-UKS B3LYP5
and water with $\epsilon=80.151$. The geometry, basis, spin and displacement
are unchanged. The contact-density column is the analytic derivative
along the displacement. The three error columns use the same two-step
extrapolation formula. For each row all four displaced SCFs are reoptimized
on the CPU, including the surface charges. The GPU row transfers the
central CPU orbitals to the A100 for the analytic response.

| Response | XC level | ISWIG order | `drho0` | Error in `drho0` | Error in `dV` | Error in `dA` |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 0 | 11 | 0.1934229066 | 7.96e-9 | 7.89e-9 | 2.10e-8 |
| CPU | 0 | 17 | 0.1935187984 | 2.34e-9 | 1.25e-8 | 8.02e-8 |
| CPU | 1 | 11 | 0.1941103370 | 1.69e-8 | 4.34e-9 | 6.19e-8 |
| CPU | 1 | 17 | 0.1942045961 | 2.22e-8 | 9.06e-9 | 3.41e-8 |
| GPU | 0 | 11 | 0.1934229071 | 3.36e-8 | 5.48e-9 | 3.01e-8 |

At level 0 and order 11, the two analytic `drho0` values differ by
$5.60\times10^{-10}$ bohr⁻⁴. The corresponding `dA_iso` difference is
$4.81\times10^{-10}$ MHz/bohr. The maximum CPKS residual on the A100 was
$8.13\times10^{-14}$.

The XC grids contain 8,920 and 32,720 points. The two cavities contain
206 and 424 surface points. Increasing the cavity order at fixed XC level
changes `drho0` by $(9.43\text{–}9.59)\times10^{-5}$ bohr⁻⁴. Increasing
the XC level at fixed cavity order changes it by
$(6.86\text{–}6.87)\times10^{-4}$ bohr⁻⁴. These coarse grids test
differentiation at fixed numerical settings. The differences across grids
are much larger than the displacement errors. Chemical convergence and
empirical isomer-shift calibration require separate checks.

## Reproduction

From the checkout with PySCF 2.13.0, set `PYTHONPATH` to the checkout or
install Electrolites. The GPU checks used CuPy and GPU4PySCF 1.8.1 on an A100.

```bash
python -m pytest -q tests/test_efg_hfc_grad.py
python -m pytest -q tests/test_efg_hfc_pcm.py
python -m pytest -q tests/test_efg_hfc_grad_gpu.py
python -m pytest -q tests/test_hyperfine_modes.py tests/test_hyperfine_modes_gpu.py
python benchmarks/efg_hfc_grad.py
python benchmarks/efg_hfc_grad.py --fe
python benchmarks/efg_hfc_grad.py --fe --cosmo --grid-level 1 --pcm-order 17
python benchmarks/efg_hfc_grad.py --fe --cosmo --gpu
```

Add `--gpu` to a benchmark to move the response to the device while
retaining the same SCF orbitals. To regenerate the ORCA data, choose a new
scratch folder and set `ORCA_PATH` to the ORCA 7.0.0 installation.

```bash
python benchmarks/efg_hfc_grad.py --orca "$ORCA_PATH/orca" \
    --work "$SCRATCH/efg-hfc-reference" --save "$SCRATCH/efg-hfc-orca7.json"
```
