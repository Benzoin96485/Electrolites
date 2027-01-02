# M6 · HF-3c, PBEh-3c and B3LYP-3c (A06)

Install with `python -m pip install '.[composite]'`. The electronic energy,
analytic gradient and electronic Hessian use PySCF or GPU4PySCF. The
geometry corrections run on the host. Restricted and unrestricted references
are supported. GPU4PySCF 1.8.1 separately provides B97-3c, r²SCAN-3c and ωB97X-3c.

| Method | Included elements | Limitations |
|---|---|---|
| HF-3c | H–Rn | The published range ends at Xe. See [heavy MINIX cores and gradient checks](M6_MINIX_ECP.md) for Cs–Rn and the In–Xe options. |
| PBEh-3c, B3LYP-3c | H–Rn | ORCA's extensions beyond Rn are outside these tables. |

PBEh-3c with Li or Be needs `pyscf-dispersion` 1.7 or later, because the older
library counts the basis functions of these elements incorrectly. Elements beyond
Rn are not supported.

## Usage

```python
from electrolites.composite_3c import composite

mf = composite(mol, 'HF-3c').run()               # gpu=True for GPU4PySCF
mf.components_3c()                               # scf, d3, gcp, srb, total
mf.nuc_grad_method().kernel()
mf.Hessian().kernel()

from pyscf.geomopt.geometric_solver import optimize
optimize(composite(mol, 'HF-3c'))

composite(mol, 'HF-3c', polarization={'Na': .05})   # Li, Be, Na, Mg
composite(mol, 'HF-3c', minix_ecp='orca7')         # 46 core electrons on In–Xe
composite(mol, 'HF-3c', minix_ecp='def2')          # def2-ECP throughout
composite(mol, 'PBEh-3c', basis={'F': shells})           # replace stored shells
```

`composite` copies `mol` and replaces its basis set and ECP. `mol.spin != 0`
selects UHF or UKS. Settings of the returned object, such as the grid, can be
changed as usual. `undo_3c()` returns the object without the corrections.
`density_fit=True` is an approximation that is not part of the methods.
D3, gCP and SRB need the package `pyscf-dispersion` and run on the CPU.

## Equations

$$E = E_\mathrm{SCF/basis} + E_\mathrm{D3(BJ)} + E_\mathrm{gCP} + E_\mathrm{SRB}$$

| | HF-3c | PBEh-3c | B3LYP-3c |
|---|---|---|---|
| mean field | HF | modified PBE hybrid | B3LYP with VWN5 |
| basis | MINIX | def2-mSVP | def2-mSVP |
| D3 $s_6, s_8, s_9$ | 1, 0.8777, 0 | 1, 0, 1 | 1, 1.9889, 1 |
| D3 $a_1, a_2$ | 0.4171, 2.9149 | 0.4860, 4.5 | 0.3981, 4.4211 |
| gCP $\sigma, \eta, \alpha, \beta$ | 0.1290, 1.1526, 1.1549, 1.1763 | 1, 1.32492, 0.27649, 1.9560 | set `dft/sv(p)` |
| SRB | yes | no | no |

**Functional of PBEh-3c.** 42 % Fock exchange, 58 % PBE exchange with
$\kappa=1.0245$ and $\mu=10/81$, and PBE correlation with $\beta=0.03$.

**gCP.**

$$E_\mathrm{gCP} = \sigma \sum_{A\ne B} e_A^\mathrm{miss}
\frac{\exp(-\alpha R_{AB}^\beta)}{\sqrt{S_{AB} N_B^\mathrm{virt}}}$$

$S_{AB}$ is the overlap of s-type Slater functions whose exponents are $\eta$ times
the mean of the s and p valence exponents, or of the s, p and d exponents for
transition metals. PBEh-3c multiplies each pair by the damping
function of Eq. (5) in [Grimme et al.](https://doi.org/10.1063/1.4927476).

### Which gCP overlap is used

The orbital rule is explicit in [Kruse and Grimme, Eqs. (7)–(10) and
Sec. III](https://doi.org/10.1063/1.3700154). The numerical convention
is fixed by [the authors' standalone gCP 2.3.2](https://github.com/grimme-lab/gcp/blob/v2.3.2/src/gcp.f90#L2919-L2954).
Take s for H and He, the mean of s and p for Li–Ca and Ga–Kr, and the
mean of s, p and d for Sc–Zn. A 3s overlap represents the heavier shells.
This specifies Zn operationally even without an independent check of its
individual atomic exponents against [Herman's Table 3](https://doi.org/10.1088/0965-0393/12/1/003).

An earlier interpretation based on fitting the distance curves attributed
the discrepancy to omission of d orbitals in ORCA. The independent source
comparison reverses this diagnosis. [s-dftd3 1.7.0](https://github.com/dftd3/simple-dftd3/blob/v1.7.0/src/dftd3/gcp/param.f90#L472-L489)
uses $(s+d+d)/3$ for Sc–Zn and s alone for Ga–Kr. The unscaled Sc
exponent becomes 2.0517333 instead of 1.5679667. For Br it becomes 2.7523
instead of 2.50875. The standalone choice reproduces the ORCA pair energies.

For a changed pair let $S_0$ denote the linked library overlap, $S$ the
reference overlap and $q=\sqrt{S_0/S}$. The contribution becomes $q E_0$.
Its gradient uses $q E'_0+q E_0[(\log S_0)'-(\log S)']/2$.
The library supplies the actual isolated pair energy and gradient at the
requested distance, including damping. No parameter is fitted to an ORCA
observable. All other pairs retain the library values.

The overlap integral is evaluated in prolate coordinates. For exponents
$a,b$ and distances $r_1,r_2$ use $t=(a+b)(r_1+r_2-R)/2$ and
$u=(r_1-r_2)/R$. After extracting $\exp(-t)$ the dependence on $t$ is
polynomial of degree at most six. Four Gauss–Laguerre points suffice.
We use 48 Gauss–Legendre points in $u$ and differentiate the integrand
at fixed $t,u$. The tests include the known equal-exponent 1s result,
normalization at zero separation and complex displacements.

A two-distance He probe identifies the installed library convention for
each affected homologue. A Si–C derivative probe separately detects the
older equal-decay approximation described below. Corrected libraries
therefore avoid duplicate corrections. An unknown convention raises an
error. The probes and spin-independent parameters are reused. In the
[older PySCF dispersion build](https://github.com/pyscf/dispersion/blob/v1.5.0/pyscf/lib/CMakeLists.txt)
the [gCP destructor](https://github.com/dftd3/simple-dftd3/blob/86dcf336a14a8a06c27274a13b264026874daa4d/src/dftd3/api.f90#L892-L904)
has an incorrect pointer type. That compatibility path keeps one parameter
object per level and ordered atomic composition until process exit. Install
the composite extra for long jobs with many distinct compositions.

**SRB.**
$E_\mathrm{SRB} = -s\sum_{A\ne B}(Z_A Z_B)^{3/2}\exp(-\gamma (R^0_{AB})^{3/4} R_{AB})$
with $s=0.03$, $\gamma=0.7$ and the D3 cutoff radii $R^0$. It is defined for pairs
of atoms up to argon. s-dftd3 also includes heavier atoms, so the module
evaluates SRB for the light atoms only.

**Derivatives.** The gradients of all terms are analytic. The Hessian adds
fourth-order central differences of the analytic correction gradient to the
analytic Hessian of the mean field.

## Basis sets

| basis | elements | functions |
|---|---|---|
| MINIX | H–Ar | scaled MINI; one p on Li, Be, Na, Mg; one d on Al–Ar |
| | K–Zn, Ga–Kr | Ahlrichs SV, Ahlrichs SVP |
| | Rb–Rn | def2-SVP with [selectable MINIX ECPs](M6_MINIX_ECP.md) |
| def2-mSVP | H, He | def2-SV(P): H exponents times $1.2^2$, He without p |
| | Li, Be, Na–Ca, Ga–Kr | def2-SV(P) |
| | B–Ne | Ahlrichs DZ; d exponent 0.5 (B), 0.8 (C–F), 1.888 (Ne) |
| | Sc–Zn | def2-SVP |
| | Rb–Rn | def2-SVP with def2-ECP |

**DZ shells of B–Ne.** The article that defines them (doi:10.1063/1.463096) prints
their atomic energies but not the shells, which were deposited on an FTP server.
It defines the DZ set as the minimum of the atomic restricted HF energy with
respect to all exponents and contraction coefficients of the pattern {5111/31}.
`benchmarks/dz_basis.py` repeats this minimization from the SV sets of the Basis
Set Exchange. The stored shells are its result, not a copy of a published table.

| | B | C | N | O | F | Ne |
|---|---|---|---|---|---|---|
| energy here, Eh | −24.5228300 | −37.6763464 | −54.3794821 | −74.7737322 | −99.3545188 | −128.4675280 |
| article, Eh | −24.522830 | −37.676346 | −54.379482 | −74.773732 | −99.354519 | −128.467528 |

Two starting points give the same parameters within 3e-9. The gradient is below
3e-11 and all curvatures are positive. The same code reproduces the six printed
SV energies. The shells agree with those printed by ORCA, which were not used in the
derivation, within 4e-5 (relative) for every exponent and coefficient.

**p functions of MINIX.** The [Bonn MINIX file](https://www.chemie.uni-bonn.de/grimme/de/software/hf-3c/minix.txt)
gives one uncontracted p shell for Li, Be, Na and Mg with exponents 0.10,
0.25, 0.05 and 0.20 bohr⁻² respectively. All four agree with independent
ORCA 7.0.0 PrintBasis output. The exponent override remains available.

**d functions of MINIX.** The HF-3c article states one d function for Al–Ar without its
exponent. The exponents of def2-SV(P) are used. All six are equal to those printed
by ORCA.

**f functions of Sc–Zn in def2-mSVP.** The PBEh-3c article names def2-SV(P), which
has no f function in the Basis Set Exchange. The gCP parametrization of the authors
counts 31 functions per atom, which is the size with f. This number follows from
pair energies of s-dftd3 with C and N as partners; the same analysis gives the
known sizes 21 and 32 for Sc–Zn and Ga–Br in MINIX. The f function is therefore
included, as in ORCA.

**ECPs of HF-3c.** The [Bonn distribution](https://www.chemie.uni-bonn.de/grimme/de/software/hf-3c/minix.txt)
sets 28 core electrons for every element Rb–Xe. This remains the default.
The extension uses 78 on Tl–At and 60 on Rn. The HF-3c option
`minix_ecp='orca7'` changes In–Xe to 46, matching ORCA 7.0.0.
`minix_ecp='def2'` keeps 28 on In–Xe and uses 60 on Tl–At.
The article names def2-SV(P) for Rb–Xe. The f function on Y–Cd is included
as in the ORCA MINIX shells. [The core comparison](M6_MINIX_ECP.md)
gives the complete element ranges, channel construction and error bounds.

## Validation

ORCA 7.0.0, SCF grids beyond DefGrid3; stored in
`benchmarks/data/composite_3c_orca7.json` (66 calculations).

```
python benchmarks/composite_3c.py
```

The comparison uses the ORCA d exponents on B and F and the ORCA HF-3c
ECP convention. `--published` keeps the package defaults and omits the SCF
differences of HI and XeF₂ because they have different numbers of electrons.
All HF-3c rows use the packaged MINIX polarization defaults.

| largest difference from ORCA, Eh | HF-3c | PBEh-3c | B3LYP-3c |
|---|---|---|---|
| SCF, H–Ar without NaF | 4.1e-9 | 2.5e-6 | 2.4e-6 |
| SCF, H–Ar without NaF and BF3 + He + Ne | 4.1e-9 | 1.3e-7 | 1.7e-7 |
| SCF, K–Pb without alkali or silver fluoride | 7.9e-9 | 1.8e-6 | 1.5e-5 |
| SCF, NaF + Mg, KF, AgF, CsF | 4.0e-9 | 3.1e-5 | 1.2e-4 |
| D3 | 5e-10 | 5e-10 | 5e-10 |
| gCP, all 66 geometries | 1.94e-9 | 1.33e-9 | 7.80e-10 |
| SRB | 2.4e-8 | – | – |

All 66 SCF controls can be compared with `pyscf-dispersion` 1.7.0.
For HF-3c the SCF differences of HI, XeF₂ and PbH₄ are −8.2e−11,
+7.8e−9 and +4.2e−10 Eh. The gCP row uses `corrections` directly.
The older 1.5.0 package reproduces the 64 applicable gCP cases.

Shell checks against ORCA cover H–Rn for MINIX and def2-mSVP. The d
exponents of B and F in def2-mSVP differ. HF energies of closed-shell ions
XF agree within 7e−8 Eh for 19 elements between Rb and Hg, including Ce, Yb
and Lu. Some highly charged ions reach different SCF solutions. A separate
[check of all 50 heavy ECP tables](M6_MINIX_ECP.md) compares the operators
directly. It also covers 29 heavy HF-3c energies and gradients on CPU and GPU.

Independent checks in `tests/test_composite_3c.py`:

- the PBEh-3c functional against its written-out equations: 1e-10 Eh per electron;
- the DZ shells: printed atomic energies and stationarity;
- energy gradients against finite differences with 2e-3 and 1e-3 Bohr, for closed
  and open shells: the error falls quadratically and extrapolates below 3e-8 Eh/Bohr;
- the HF-3c Hessian of water against differences of gradients: below 5e-8 after
  extrapolation;
- derivatives of the corrections, translation, rotation and size consistency;
- UHF = RHF and UKS = RKS for closed shells;
- second-order SCF, density fitting and PCM keep the corrections;
- GPU against CPU: energies within 1e-8 Eh and gradients within 1e-6 Eh/Bohr for
  all three methods, HF-3c Hessian within 1e-6, HF-3c optimized geometry of water
  within 2e-5 Bohr.

For ECPs, [moving grid radii](M6_ECP_GRID_RESPONSE.md) use the same
partition as the SCF. The CsF example separates this CPU derivative
issue from the ORCA radial quadrature comparison.
[HF-3c force constants](M6_MINIX_HESSIAN.md) have separate checks.

DFT Hessians neglect the response of the grid by default, as in the parent
programs. Set `mf.Hessian().set(grid_response=True).kernel()` after
a converged KS calculation with `small_rho_cutoff=0` to include moving
grid points, atomic partitions and the corresponding CPKS source.
[Moving KS-3c Hessians and IR spectra](M6_KS_3C_HESSIAN.md)
covers the checked response, independent gradient stencil, scalar
ECP and fitted-exchange tests and ORCA 7 vibrational results.
For static spectra, `mf.raman_response()` differentiates the
polarizability analytically. `mf.raman()` projects it onto modes of the
full 3c Hessian. [Static 3c Raman spectra](M6_3C_RAMAN.md) includes
displaced controls, the sensitivity of AgH to quadrature and an ORCA
7.0.0 integral-mode failure in the HF-3c property calculation.

In a separate fixed-grid (70, 302) check the CPU and A100 Hessians differ
by 1.78e−5 for water with B3LYP-3c and by 1.08e−4 for open-shell NH₂ with
PBEh-3c (Eh/bohr²). For PH3 with PBEh-3c the CPU and GPU Hessians differ by 4.3e-5 on a
(60, 194) grid; plain PBE0 differs by 4.0e-5. Against finite differences the
error of the GPU Hessian falls from 6.2e-3 to 3.3e-5 on a (120, 590) grid (CPU:
5.3e-5). Use a fine grid for frequencies.

### Repeating the gradient controls

From the repository root run

```sh
python -m pytest -q tests/test_composite_3c.py tests/test_3c_overlap.py
python -m benchmarks.composite_3c_gradient
python -m benchmarks.composite_3c_gradient --gpu
python -m benchmarks.composite_3c_gradient --published --only bf3
python -m benchmarks.composite_3c_pairs
```

The following commands regenerate the small numerical archives using
an ORCA 7.0.0 installation. Each output directory must be new.

```sh
python -m benchmarks.composite_3c_gradient --run "$SCRATCH/grad-3c" \
    --orca "$ORCA_PATH/orca" --data "$SCRATCH/grad-3c.json"
python -m benchmarks.composite_3c_pairs --run "$SCRATCH/pair-3c" \
    --orca-dir "$ORCA_PATH" --data "$SCRATCH/pair-3c.json"
```

The first archive contains 11 native EnGrad calculations with printed
basis sets. The parser checks the input, program version, energy, atom
order and coordinates. LiH, BeH₂ and NaF with Mg give HF-3c total-energy
errors below 9.1e−10 Eh and maximum gradient differences below
2.1e−8 Eh/bohr on both CPU and A100. Correcting the overlap reduces
the GeH₄ gCP error from 8.59e−4 to 2.59e−10 Eh. Its full gradient now
agrees within 6e−9 Eh/bohr. Zn(CH₃)₂ still differs by 1.56e−6 Eh/bohr.
The Zn–C pair is among the near-equal examples below.

For the second archive we generated 72 full HF-3c calculations and
284 isolated `otool_gcp` results (8 central, 96 element-pair and 180
radial controls). Independent regeneration gave identical numerical
archives. For each method the 32 pairs X–F at 1.85 Å and X–Fe at 2.5 Å
cover all X from Sc to Kr. The maximum absolute gCP energy errors are

| Method | Direct s-dftd3 1.7.0, Eh | Corrected, Eh |
|---|---:|---:|
| HF-3c | 2.33e−3 | 9.92e−10 |
| PBEh-3c | 4.50e−3 | 1.09e−9 |
| B3LYP-3c | 4.92e−3 | 1.30e−9 |

The 3c correction gradients are also checked by differentiating the
complete energy of mixed light and heavy clusters. At a fixed geometry
the two libraries (PySCF dispersion 1.5.0 and 1.7.0) agree on these
controls after accounting for their overlap conventions.

## Differences from ORCA

### Missing balance in the HF-3c gradient

The sum of the gradients of an isolated dimer must vanish under a common
translation. Move each atom of the eight dimers separately along z,
using steps of ±0.001 and ±0.002 bohr at 1.8 Å. The two derivatives of
the ORCA total energy sum to less than 2e−9 Eh/bohr after fourth-order
extrapolation. The ORCA `.engrad` file and its isolated HF/MINIX
counterpoise program instead give the following sums in Eh/bohr.

| Dimer | Sum from EnGrad | Sum from isolated gCP |
|---|---:|---:|
| Be–He | −5.1978e−5 | −5.1978e−5 |
| He–Be | +5.1978e−5 | +5.1978e−5 |
| Be–Ne | −1.6784e−3 | −1.6784e−3 |
| Zn–He | −3.8014e−5 | −3.8014e−5 |
| Ne–Ar | +1.6272e−3 | +1.6272e−3 |
| Be–Ar, Be–Mg, Zn–Mg | ≤1.1e−11 in magnitude | 0 |

For example, Be–Ne gives (+0.042401341, −0.044079694) in EnGrad but
(+0.044079689, −0.044079689) by differentiating the same program's
energy. Isolated gCP reports zero for Be and −0.001678355 for Ne.
He and Ne have no virtual MINIX functions. Their missing-energy terms
can still use the other centre's virtual space. The corresponding pair
energy depends on both positions and requires both derivatives.
Electrolites differentiates both centres and agrees with differences of
ORCA's printed `Egcp` within 3.7e−8 Eh/bohr on all eight dimers. The
1.1e−3 Eh/bohr gradient discrepancy in BF₃ + He + Ne also occurs with a
nonzero ORCA gradient sum (z component 0.002833 Eh/bohr). These examples
isolate the imbalance without claiming access to an internal algorithm.

### Nearly equal Slater exponents

This effect is distinct from the zero-virtual-space examples. For 12
pairs in three models we displaced the second atom at 1.85 Å by ±0.01
and ±0.02 bohr. The largest discrepancy between `otool_gcp` and the
derivative of its own energy is 6.27e−5 Eh/bohr (B3LYP-3c, O–As).
The full derivative here differs from those energy differences by at most
6.85e−9 Eh/bohr. All energies used for this check have ten decimals.

For a diagnostic only, let $p=(a+b)/2$ and replace the overlap
*derivative* by $S'(p,p)(a/p)^{n+1/2}(b/p)^{m+1/2}$ when $|a-b|<0.1$.
Keep the normalization and the original energy overlap. The criterion uses
the exponents after scaling by $\eta$. It is motivated by the
[standalone derivative branch](https://github.com/grimme-lab/gcp/blob/v2.3.2/src/gcp.f90#L2093-L2104).
There are 23 pairs with distinct exponents below this gap. The diagnostic
reproduces all 36 program gradients within 2.78e−9 Eh/bohr. Co–Cu crosses
the boundary between HF-3c (gap 0.09974, error −5.53e−7) and PBEh-3c
(0.11465, −2.27e−10). Forcing equal decay above the boundary misses the
latter by 1.91e−6. This is evidence for a numerical approximation. A
specific implementation inside ORCA cannot be inferred uniquely.
The production driver removes any such approximation detected in the
linked library.

### Basis and grid comparisons

1. **d functions of B and F.** ORCA 7.0.0 prints exponents 0.8 for B and 0.5 for
   F in def2-mSVP. Manual Table 3.36 specifies def2-SVP polarization for B
   and 6-31G* polarization for C–F. The PBEh-3c paper explicitly gives 0.5 for
   B and 0.8 for C–F, the defaults here. The total energy of formamide + HF changes
   by −1.7e-3 Eh, of BF3 + He + Ne by −5.5e-3 Eh and of TiF4 by 4.3e-3 Eh (PBEh-3c).
   For the BF₃ control with He and Ne, matching the printed d shells lowers
   the PBEh-3c energy discrepancy from 5.52e−3 to 2.50e−6 Eh and the largest
   gradient discrepancy from 4.23e−4 to 1.07e−5 Eh/bohr. For B3LYP-3c
   the corresponding values are 5.97e−3 to 2.40e−6 and 4.97e−4 to 1.45e−5.
2. **ECPs of In–Xe in HF-3c.** For the same core size, choose
   `minix_ecp='orca7'` here or `%basis ECP "def2-ECP" end` in ORCA.
   [Both conventions are tested](M6_MINIX_ECP.md).
3. **DFT grid.** The [37 ORCA grid controls](M6_COMPOSITE_3C_GRIDS.md)
   isolate a quadrature issue in the archived calculations. For CsF with
   B3LYP-3c, changing only the ORCA radial scheme moves the integrated
   electron count from 17.99593658 to 18.00000351 and reduces the SCF
   discrepancy from 116.25 to 3.17 µEh. Gauss–Chebyshev radial and
   unpruned product angular grids reduce the discrepancy below 0.215 µEh
   across NaF + Mg, KF, AgF and CsF for both DFT methods. The original
   references and the table above retain their original grid settings.

## Molecular HSE-3c

`composite(mol, 'HSE-3c')` uses the same def2-mSVP basis, a screened
exchange functional and the published Table S1 radial parameters. See
[HSE-3c](M6_HSE_3C.md) for the gradient, the difference from the
s-dftd3 `hse3c` preset and the unresolved gas-phase benzene SCF
difference from Table S2. A [separate benchmark](M6_HSE_3C.md#numerical-thresholds-and-pw92)
tests how integration, screening and two XC conventions affect this result.

## Not tested

- Accuracy against experiment or high-level references.
- Excited states, NMR and other properties of the returned object.
- Geometry optimization on the GPU, except HF-3c for water.
- Explicitly screened HSE-3c Hessians against a separate external program.

## Sources

| table | source | licence |
|---|---|---|
| Scaled MINI, Ahlrichs VDZ and pVDZ, def2-SV(P), def2-SVP, def2-ECP of Ce–Lu | Basis Set Exchange 0.12, doi:10.1021/acs.jcim.9b00725 | BSD-3-Clause, text in `electrolites/data/basis_3c.json` |
| DZ shells of B–Ne | derived by `benchmarks/dz_basis.py`; definition and energies: Schäfer, Horn, Ahlrichs, J. Chem. Phys. 97, 2571 (1992), doi:10.1063/1.463096 | own calculation |
| other def2-ECPs, Stuttgart RLC used for [large cores](M6_MINIX_ECP.md) | PySCF | Apache-2.0 |
| composition of the methods | ORCA 7.0 manual, Secs. 2.12.2 and 3.7 | parameters only |
| PBEh-3c functional, D3, gCP and basis | Grimme, Brandenburg, Bannwarth, Hansen, J. Chem. Phys. 143, 054107 (2015), doi:10.1063/1.4927476, Table II | parameters only |
| HF-3c | Sure, Grimme, J. Comput. Chem. 34, 1672 (2013), doi:10.1002/jcc.23317, Table 1, Eqs. 1–4 | parameters only |
| gCP | Kruse, Grimme, J. Chem. Phys. 136, 154101 (2012), doi:10.1063/1.3700154 | equations only |
| B3LYP-3c | Pracht, Grant, Grimme, J. Chem. Theory Comput. 16, 7044 (2020), doi:10.1021/acs.jctc.0c00877 | parameters only |
| D3 reference data, pair prefactors and SRB | s-dftd3 through `pyscf-dispersion` | library calls |
| Slater means | [standalone gCP 2.3.2](https://github.com/grimme-lab/gcp/blob/v2.3.2/src/gcp.f90#L2919-L2954) and [s-dftd3](https://github.com/dftd3/simple-dftd3/blob/v1.7.0/src/dftd3/gcp/param.f90#L472-L489) | arithmetic means of published atomic exponents |
| MINIX p functions | [Bonn HF-3c distribution](https://www.chemie.uni-bonn.de/grimme/de/software/hf-3c/minix.txt) | four exponents |
| B3LYP-3c definition and BJ constants | [Pracht et al., computational details](https://pmc.ncbi.nlm.nih.gov/articles/PMC8378236/) and [the Bonn BJ table](https://www.chemie.uni-bonn.de/grimme/de/software/dft-d3/bj_damping) | method and constants |

`python -m benchmarks.composite_3c --make-basis FILE` rebuilds the data file.
