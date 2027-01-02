# D04 · Double-hybrid magnetic response

The [RI-MP2 magnetic API](M3_MP2_MAGNETIC.md) also accepts RKS
and UKS references with real, canonical orbitals. It differentiates the
chosen KS energy plus the scaled opposite- and same-spin RI-MP2 energies.
The UKS EPR operators and the distinction between an SCF and a relaxed
spin–orbit mean field are the same as for UHF.

```python
from pyscf import dft, gto
from electrolites import mp2_magnetic as mag
from electrolites.dhdft import PARAMETERS

mol = gto.M(atom='N 0 0 0; H 0 -.8 .6; H .1 .8 .6', basis='def2-svp', spin=1)
xc, os, ss = PARAMETERS['B2PLYP']
mf = dft.UKS(mol, xc=xc).run(conv_tol=1e-12, conv_tol_grad=1e-8)
opts = dict(c_os=os, c_ss=ss, frozen=1, auxbasis='def2-svp-ri')
sigma = mag.shielding(mf, **opts)
g = mag.g_tensor(mf, mean_field='relaxed', **opts)
a = mag.hyperfine(mf, mean_field='relaxed', **opts)
```

For a bare KS reference pass **both** scales explicitly. Unspecified
scales default to unity. A completed GPU `DoubleHybrid` supplies the
reference, scales, auxiliary basis and frozen core directly, e.g.
`mag.shielding(obj)` after `obj.kernel()`. London [orbital shielding](M3_MP2_MAGNETIC.md#fitted-shielding)
supports conventional, RI-J or RI-JK references. For London EPR g use
`density_fit=False` when constructing `obj`. For manually composed GPU
range-separated references call `electrolites.xc_omega.apply()` before
the SCF as in the [benchmark](../benchmarks/mp2_magnetic.py).

The functional must provide second derivatives in density, gradient
and optionally kinetic energy density. Global and range-separated exact
exchange are included. There is no Laplacian, VV10 or other nonlocal
correlation response here. The meta-GGA implementation uses a Dobson
current correction for each spin. Use the spin sum for a closed shell.

## Sources and normalization

- Stoychev, Auer and Neese, [2018 article](https://doi.org/10.1021/acs.jctc.8b00624),
  [ACS supporting information](https://ndownloader.figshare.com/files/12788600),
  pp. S1–S2, Eqs. (S1)–(S16). The [author's dissertation](https://d-nb.info/125677037X/34)
  identifies the licensed adaptation on p. iii. Sections 2.1.3–2.1.4,
  pp. 16–26, Eqs. (2.71)–(2.142) give the RI amplitude, Z-vector, London
  and XC terms. The ad hoc kinetic-energy choice on p. 26 predates these
  tests and differs from the current correction used here.
- Tran, [author's dissertation](https://d-nb.info/1382643365/34),
  pp. 47–51, Eqs. (5.1)–(5.13), for the unrestricted equations of the
  [2020 study](https://doi.org/10.1063/5.0013799). In particular the
  half factors inside Eq. (5.2) must be read with its outer factor two.
  Eq. (5.8) defines the density block as $Z^B_{ai}/2$. We solve for that
  block directly. Both dissertations and the ACS SI were checked. The
  two journal versions were not required for this derivation.
- Franzke and Holzer, [J. Chem. Phys. 157, 031102 (2022)](https://doi.org/10.1063/5.0103898),
  [open text](https://publikationen.bibliothek.kit.edu/1000150333/149243379#page=3),
  Eqs. (6)–(7), for the current-dependent AO operator. Here
  $\tau=\tfrac12\sum_i|\boldsymbol\pi\psi_i|^2$ and
  $\boldsymbol\pi=\mathbf p+\mathbf A$. Using the physical current with
  this $\tau$ gives the same corrected variable as using the paramagnetic
  current with the field-free momentum.
- The [ORCA post-HF magnetic properties manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/postHF_magprop.html)
  describes the MP2 labels used for double-hybrid properties. The comparisons
  below select the **relaxed** result. The NOC calculation uses the nuclear
  orbital perturbation described in the [EPR manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/epr.html).

## Explicit derivative of the XC response

Let $P$ be the real relaxed PT2 correction in the AO basis and
$\Omega_{\mu\nu}=\chi_\mu^*\chi_\nu$. Write $\mathbf g=\nabla\rho$,
$\gamma=\mathbf g\cdot\mathbf g$ and $\mathbf g_P=\nabla\rho_P$.
For a closed-shell GGA, differentiate the matrix element
$f_\rho\Omega+2 f_\gamma\mathbf g\cdot\nabla\Omega$ from Eq. (S6)
before integrating. Its variation with respect to $P$ is

```math
R[P]=
 (f_{\rho\rho}\rho_P+2 f_{\rho\gamma}\mathbf g\cdot\mathbf g_P)\Omega
+2(f_{\gamma\rho}\rho_P+2 f_{\gamma\gamma}\mathbf g\cdot\mathbf g_P)
  \mathbf g\cdot\nabla\Omega
+2f_\gamma\mathbf g_P\cdot\nabla\Omega .
```

At zero field both the reference density and its gradient have zero
first-order magnetic variation. For real symmetric $P$ the same holds
for its density at fixed AO coefficients. The explicit derivative of
$R[P]$ therefore replaces $\Omega$ with
$\tfrac i2[(R_\mu-R_\nu)\times r]_b\Omega$ and $\nabla\Omega$ with
the **full gradient** of that product. This chain rule fixes the gradient
contractions even where the compressed expressions in (S7), (S14)
and (2.141) leave them ambiguous. No third derivative of $f$ remains.

[LondonTau.kernel](../electrolites/_london_tau.py) contracts the Hessian
with the density variations in Cartesian gradient variables, including
cross-spin terms. The ordinary field response of the moving PT2 density
and the MO rotations of the resulting potential enter separately in
[the perturbed Z-vector](../electrolites/mp2_magnetic.py).
For $\tilde\tau=\tau-|\mathbf j|^2/(2\rho)$ the remaining current term
uses $q=f_{\tilde\tau}/\rho$. The field derivative of the current
operator differentiated along the real density $P$ is driven by

```math
\left(\frac{\delta f_{\tilde\tau}[P]}{\rho}-q\,\frac{\rho_P}{\rho}\right)
\left(\mathbf j^B_{\rm basis}+\mathbf j^B_{\rm orbital}\right)
+q\,\mathbf j^B_{\rm basis}[P].
```

The basis terms vanish in a fixed real basis, including nuclear-orbital
and spin–orbit perturbations. The orbital-current term still contributes.
The coupled kernel accounts separately for the current of the perturbed
PT2 density. Each ratio is masked in tails below $10^{-12}$ electron/bohr³.

## Independent tests

[Finite-field and invariance tests](../tests/test_mp2_magnetic.py)
recompute the complex perturbed SCF and RI amplitudes. A two-step mixed
difference tests the correlation part of the paramagnetic shielding
within $2\times10^{-4}$ ppm, including spin scaling, frozen core, a
range-separated parent and meta-GGAs. The orbital hyperfine and g
response are also tested by explicit complex fields. A further mixed
difference uses only **first** XC derivatives on complex London AOs,
their gradients and a real test density. It checks the explicit kernel
directly for LDA, B2PLYP, a TPSS hybrid and Pr²SCAN50, with both London
and fixed bases. The restricted and unrestricted limits agree.

A rigid translation $T$ adds the following to the explicit GGA response,
with the common factor $i$ removed. This is a matrix identity independent
of the PT2 equations.

```math
\Delta R^B_{\mu\nu}[P]=
\tfrac12[(R_\mu-R_\nu)\times T]_b R_{\mu\nu}[P].
```

The ordinary response on the right was calculated independently by
PySCF `nr_rks_fxc` and `nr_uks_fxc`. Both spin cases pass at $5\times10^{-12}$
absolute and $10^{-11}$ relative tolerance on a rigidly translated grid.

The CPU and A100-SXM4-40GB tests include conventional UKS RSX-QIDH and
RKS/UKS TPSS hybrids, GIAOs and a common origin. CPU–GPU tolerances are
$10^{-4}$ ppm for shielding, $10^{-6}$ a.u. for EFG, 0.01 ppm for g,
$10^{-3}$ MHz for FC+SD+orbital and $10^{-7}$ MHz for the separate
intersite gauge term. The B2PLYP `DoubleHybrid` object is checked against
explicit settings. GPU calculations use host AO integrals in the same
places as [the MP2 path](M3_MP2_MAGNETIC.md).


## ORCA 7.0.0 comparisons

The [19 magnetic cases](../benchmarks/data/mp2_magnetic_dh_orca7.json)
store the input, printed PT2 scales, energies, complete orbital shielding
and EFG matrices, and EPR principal-axis contributions where available.
The [14 NOC variants](../benchmarks/data/mp2_magnetic_noc_orca7.json)
retain the axis matrices and orbital hyperfine projections for each
requested site. These are serial calculations in clean directories with
`NoAutoStart`, `NoRI NoCOSX` for the KS step, RI for the PT2 step,
`UsePertCanOrbs false`, `FCut 0`, frozen core and a tight unpruned
integration grid. Geometries and settings are embedded in the archives.
The NH₂ and H₂CO cases use def2-SVP and def2-SVP/C. H₂O uses the
corresponding def2-TZVP pair.

### Translation of GIAO shielding

Translate every atom, including the target nuclei, by $(3,-4,5)$ bohr.
No coordinates are reoriented. The resulting maximum change of the
**total** orbital shielding tensor over all nuclei and Cartesian elements
is in ppm. The third column uses the full response. The next two tests
are diagnostics in [the benchmark only](../benchmarks/mp2_magnetic_diagnostics.py).
Write $X$ for the change due to the explicit derivative of the XC
response including the current contribution. Linearity of the last
Z-vector equation isolates $X$ as the difference between the normal
run and the one with this term suppressed. The half-weight test reports
$\sigma-X/2$. The last column is the maximum change in
$\sigma-X/2-\sigma_{\rm ORCA}$, a matrix difference before taking norms.

| Molecule and functional | ORCA | Full | Half weight | No $X$ | Residual shift at half weight |
|---|---:|---:|---:|---:|---:|
| H₂CO B2PLYP | 0.190783 | 8.7e−6 | 0.190817 | 0.381635 | 4.5e−5 |
| H₂CO PBE0-DH | 0.066507 | 9.5e−6 | 0.066514 | 0.133028 | 2.1e−5 |
| H₂CO ωB2PLYP | 0.127116 | 8.8e−6 | 0.127169 | 0.254338 | 5.3e−5 |
| H₂CO RSX-QIDH | 0.053006 | 1.2e−5 | 0.053043 | 0.106087 | 7.2e−5 |
| NH₂ B2PLYP | 0.019357 | 4.7e−7 | 0.019334 | 0.038667 | 4.4e−5 |
| H₂CO Pr²SCAN50 | 0.186816 | 8.1e−6 | 0.196079 | 0.392159 | 0.009263 |

The first row uses 120 radial × 770 angular points per atom, the others
60 × 302 for this diagnostic. ORCA's KS-only translation error is below
0.0001 ppm throughout. On H₂CO B2PLYP at the original geometry, the
maximum $|X|$ is 0.776008 ppm. The total differences against ORCA are
0.387774 ppm with the analytic response and 0.000230 ppm at half weight.
The scalar projection $\langle\sigma-\sigma_{\rm ORCA},X\rangle/
\langle X,X\rangle$ is 0.499771 at the original geometry and 0.499800
after translation. The A100 and CPU calculations at the original geometry
both reproduce the 0.39 ppm difference. These observations implicate the
weight of the explicit XC term in the GGA comparisons. They do not
establish which step in ORCA produced that weight. The finite-field
checks and the translation identity select full weight.

For Pr²SCAN50 ORCA prints `tau = Dobson`. The printed PT2 factor 0.25
multiplies spin factors 1.333 and 0, giving 0.33325 opposite-spin and
zero same-spin. At 120 × 770 the KS difference is 0.020 ppm and the
correlation differences are 0.93 and 0.98 ppm before and after translation.
The 60 × 302 diagnostic separates the correlation part to reduce the
effect of the KS grid. Its original 0.924 ppm discrepancy becomes 0.201 ppm
at half weight. The orbital-current part alone contributes up to 0.211 ppm.
Subtracting this entire part in addition to $X/2$ still leaves 0.0101 ppm.
The remaining difference is unresolved. This last subtraction is a
sensitivity test without a physical interpretation.

### Dependence of orbital HFC on the property list

For NH₂, keep geometry, basis, grid, perturbation scales, SOCFlags and
convergence unchanged. The combined request includes g, shielding, FC,
SD, orbital HFC and EFG. Removing g and shielding makes the NOC of
nitrogen the first magnetic perturbation. The table shows the second
principal-axis projection of nitrogen `A(ORB)` in MHz. In the last
column all three projections of the NOC-first result are compared with
the analytic tensor projected onto ORCA's axes.

| Method | Combined | NOC first | Max difference to NOC first |
|---|---:|---:|---:|
| B2PLYP | 0.3205 | 0.3205 | 3.8e−5 |
| PBE0-DH | 0.2910 | 0.2910 | 4.6e−5 |
| RSX-QIDH | 0.3102 | 0.3360 | 1.8e−5 |
| RSX-0DH | 0.3317 | 0.3444 | 5.0e−5 |
| ωB2PLYP | 0.3490 | 0.3782 | 4.5e−5 |
| ωB2GP-PLYP, explicit 0.36 | 0.3355 | 0.3684 | 4.8e−5 |
| ωB2GP-PLYP, native 1.00 control | 0.3503 | 0.4418 | 3.9e−5 |

For RSX-QIDH, requesting **either** g **or** shielding along with NOC
gives 0.3102 MHz for this nitrogen projection. Nitrogen alone gives
0.3360. The trace divided by three changes from 0.0823 to 0.0935 MHz,
ruling out a choice of principal axes. The SCF values agree across
requests. Requesting both hydrogens alone and exchanging just their
coordinate lines gives the following control. H₁ and H₂ below always
label the same physical positions.

| RSX-QIDH request | H₁ first projection | H₂ first projection | H₁ trace/3 | H₂ trace/3 |
|---|---:|---:|---:|---:|
| H₁ then H₂ | 0.2551 | 0.2399 | 0.1105 | 0.1051 |
| H₂ then H₁ | 0.2419 | 0.2529 | 0.1060 | 0.1095 |
| Each site in its own run | 0.2551 | 0.2529 | 0.1105 | 0.1095 |

The three separate runs for N, H₁ and H₂ agree with the analytic
projection to 0.000028 MHz. The error follows the position in the
request. The comparison at the SCF level stays within 0.00005 MHz.
Reversing the roles of nuclear PSO and electronic SOMF in the mixed
derivative changes the tensors by less than $2\times10^{-8}$ MHz
across the six named models. This points to an order-dependent ORCA
7.0.0 result for these four range-separated parents. The implementation
cause and applicability to other systems are unknown.

A separate [known scale issue](M3_EDA_DH.md#orca-method-and-grid-controls)
also occurs here. The literal `WB2GP-PLYP` keyword gives a printed PT2
scale of 1.00 and a correlation energy of −0.1531551543 hartree.
Adding `ScalMP2C 0.36` gives −0.0551358555 hartree, with the KS energy
unchanged. Both calculations are compared at their printed scales.
The production functional retains the documented value 0.36.


### Other components

For the six named NH₂ cases at their documented coefficients and
original geometry on a 120 × 770 grid, the differences in the contact,
spin-dipole and intersite gauge contributions are below 0.0005, 0.0003
and 0.00005 MHz respectively. The mass correction and one-electron
gauge part of g agree to about 0.05 ppm. The largest separate SOC
difference is about 0.12 ppm, rising to 0.44 ppm for the translated
B2PLYP calculation. As for [RI-MP2](M3_MP2_MAGNETIC.md), a screened
gauge contribution agrees with `gDSO(2el)` within 0.05 ppm. The full
two-electron mean-field gauge and exchange contributions differ from
this convention by roughly 140–160 ppm. We retain the full calculation
and report the screened result only as a benchmark diagnostic.

## Reproduction

Run in the repository with the CPU dependencies. The GPU tests and
`--gpu` comparisons require GPU4PySCF and CUDA.

```bash
python -m pytest -q tests/test_mp2_magnetic.py
python -m benchmarks.mp2_magnetic --dh
python -m benchmarks.mp2_magnetic --dh h2co-b2plyp --gpu
python -m benchmarks.mp2_magnetic_diagnostics
python -m benchmarks.mp2_magnetic_diagnostics h2co-b2plyp --grid 120 770
python -m benchmarks.mp2_magnetic_diagnostics nh2-b2plyp nh2-pbe0dh nh2-wb2plyp nh2-wb2gpplyp nh2-rsxqidh nh2-rsx0dh
python -m benchmarks.mp2_magnetic_noc
```

To regenerate both archives choose two empty scratch paths. Generate
the inputs, run ORCA 7.0.0 separately in each case directory, then
extract. The extractors check normal termination and version. All
comparisons check the stored input against the generated deck. The
double-hybrid comparison also verifies the printed PT2 scale and
spin factors before running the SCF.

```bash
python -m benchmarks.mp2_magnetic --dh --write "$dh"
python -m benchmarks.mp2_magnetic_noc --write "$noc"
for directory in "$dh"/* "$noc"/*; do
  (cd "$directory" && "$ORCA_PATH/orca" calc.inp > calc.out) || exit 1
done
python -m benchmarks.mp2_magnetic --dh --extract "$dh"
python -m benchmarks.mp2_magnetic_noc --extract "$noc"
```
