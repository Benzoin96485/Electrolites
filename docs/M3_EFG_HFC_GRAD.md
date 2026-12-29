# I02 · Nuclear derivatives of FC, SD, contact density and EFG

[`electrolites.efg_hfc`](../electrolites/efg_hfc.py) differentiates the
[static point-nucleus operators](M1_EFG_HFC_BS.md) with respect to Cartesian
nuclear coordinates. The probe follows the selected nucleus. A single
CPHF or CPKS calculation supplies the orbital response for all requested
nuclei, including both the charge and spin observables of an open shell.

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
for every atom by default. All arrays are on the host. Their first two
indices are the displaced atom and its Cartesian direction. The final two
indices of a tensor are Cartesian components in the laboratory frame.
All atom indices start at zero.

| Key | Shape per probe | Units |
|---|---|---|
| `dV`, `dV_el`, `dV_nuc` | (natm, 3, 3, 3) | EFG atomic units per bohr |
| `drho0`, `drho_spin` | (natm, 3) | bohr⁻⁴ |
| `dA_iso` | (natm, 3) | MHz/bohr |
| `dA_dip`, `dA` | (natm, 3, 3, 3) | MHz/bohr |

`drho0` is the derivative of the total electron density at a point nucleus.
It can enter [Mössbauer analysis](M3_MOSSBAUER.md) when the calibration
matches the reference and the contact operator. A finite nuclear volume,
a picture change, solvent effects and an empirical isomer shift are outside
this calculation.

## Reference and scope

- Use a converged real molecular RHF, RKS, UHF or UKS reference with integer
  occupations and all-electron point nuclei in vacuum. `gradients` returns
  hyperfine derivatives for UHF or UKS with `mol.spin > 0`. `hfc_grad`
  requires this case. `g_factors` accepts the same overrides by atom index or
  symbol as `hfc`. The `prefactor` includes the spin denominator.
- Both conventional and density-fitted J/K are supported through the
  corresponding SCF Hessian drivers. For semilocal functionals, global and
  range-separated hybrids, the reference needs an available analytic XC
  kernel. The meta-GGA route includes kinetic-energy density. Nonlocal
  correlation, mixed fitted-J/exact-K, external fields, ECPs and relativistic
  operators are excluded.
- By default the quadrature moves with the atoms. `grid_response=False`
  keeps its coordinates and weights fixed. This changes the derivative of
  the discretized functional, especially on coarse grids. Use the same
  quadrature settings and SCF state throughout any displacement test.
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
listed above, using level 0 quadrature for the DFT checks, were

| System | `dV` | `dA_iso` | `dA_dip` | `drho0` |
|---|---:|---:|---:|---:|
| NH₂ UHF | 1.18e-9 | 5.67e-7 | 8.75e-8 | 5.84e-11 |
| NH₂ UKS PBE0 | 2.05e-9 | 1.16e-8 | 8.04e-8 | 5.91e-11 |
| NH₂ DF-UKS PBE0 | 3.98e-9 | 1.23e-8 | 1.83e-7 | 7.58e-11 |
| NH₂ UKS TPSS | 2.84e-9 | 1.04e-7 | 1.04e-7 | 5.88e-9 |
| NH₂ UKS CAM-B3LYP | 2.83e-9 | 1.47e-8 | 1.23e-7 | 1.53e-10 |
| H₂O RHF | 1.15e-9 | — | — | 2.75e-11 |
| H₂O RKS PBE0 | 9.08e-10 | — | — | 6.01e-9 |

The [GPU tests](../tests/test_efg_hfc_grad_gpu.py) compare the response
of identical orbitals and densities on both backends. A separate UKS PBE0
test uses GPU SCFs at the central and displaced geometries, and the static
device probe integrals for the displacement reference.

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

## Reproduction

From the checkout with PySCF 2.13.0, set `PYTHONPATH` to the checkout or
install Electrolites. The GPU checks used CuPy and GPU4PySCF 1.8.1 on an A100.

```bash
python -m pytest -q tests/test_efg_hfc_grad.py
python -m pytest -q tests/test_efg_hfc_grad_gpu.py
python benchmarks/efg_hfc_grad.py
python benchmarks/efg_hfc_grad.py --fe
```

Add `--gpu` to either benchmark to move the response to the device while
retaining the same SCF orbitals. To regenerate the ORCA data, choose a new
scratch folder and set `ORCA_PATH` to the ORCA 7.0.0 installation.

```bash
python benchmarks/efg_hfc_grad.py --orca "$ORCA_PATH/orca" \
    --work "$SCRATCH/efg-hfc-reference" --save "$SCRATCH/efg-hfc-orca7.json"
```
