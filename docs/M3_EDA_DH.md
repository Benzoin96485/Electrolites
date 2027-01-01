# Double-hybrid EDA-NOCV (J03)

`electrolites.eda_nocv.eda` accepts a double hybrid evaluated on converged
RKS or UKS orbitals. It evaluates scaled RI-MP2 energies and optional
correlation densities on the adduct and its fragments. The ordinary
[ETS-NOCV decomposition](M3_EDA_NOCV.md) supplies the KS part. The density
and energy definitions follow [Cárdenas Sabando et al., equations
26–28](https://doi.org/10.1021/acs.jctc.5c01003) and the [ORCA 7 manual,
section 5.37.5](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/nocv.html).

## Example

```python
from pyscf import dft, gto
from electrolites import eda_nocv as eda

mol = gto.M(atom="N 0 0 0; H .1 .8 .63; H 0 -.85 .6; H 0 .15 2.85; H .74 .17 2.82",
            basis="def2-svp", spin=1)
name = "B2PLYP"
xc, c_os, c_ss = eda.double_hybrid_parameters(name, orca7=True)
mf = dft.UKS(mol, xc=xc)  # or use mf.to_gpu() before SCF
mf.grids.level = 5
mf.run(conv_tol=1e-11, conv_tol_grad=1e-7)
r = eda.eda(mf, [[0, 1, 2], [3, 4]], spins=[1, 0], double_hybrid=name,
            counterpoise=True, frozen="auto", ri_auxbasis="def2-svp-ri",
            mp2_density="relaxed")
print(eda.table(r))
eda.write_cube(r, "alpha.cube", kind="mp2_orca", channel="alpha")
```

A named correction checks that `mf.xc` matches the self-consistent part of
that method, ignoring case and whitespace. `double_hybrid=(c_os,c_ss)`
specifies explicit coefficients for any compatible KS reference. An
existing `dhdft.DoubleHybrid` or vacuum `solvent_corr.double_hybrid` object
can also serve as the first argument once its KS reference has converged.
Its own parameters then apply. For [PCM](M3_SOLVENT_CORR.md) pass the
converged PCM KS object with `double_hybrid`. The reference field and its
linear response enter the correlation calculation.

For the 25 methods in `dhdft.PARAMETERS` the default
`double_hybrid_parameters(name)` uses that table.
`orca7=True` selects the PZ81 local term for P86 and the rounded ORCA
coefficients for PBE-QIDH and PBE0-2. This interface also includes
`REVDOD-PBEP86/2021` and the DSD fits below. The three returned values
can be passed together to the existing double-hybrid drivers as `xc`.

### Dispersion

For D3(BJ), D3(0) or D4, start with a dispersion-free KS reference and
pass `dh_dispersion="d3bj"`, `"d3zero"` or `"d4"`. The method name selects
the damping parameters. For custom coefficients or a wrapper without a
method name, specify the fit as e.g. `dh_dispersion=("b2plyp", "d4", True)`.
The optional third value enables the three-body term, on by default only
for D4. Choose parameters fitted for the same functional. The table of
KS parents and MP2 scale factors alone activates no dispersion correction.

**Choose the DSD fit before SCF.** Pass the same `dh_dispersion` argument to
both `double_hybrid_parameters` and `eda`. With D3(BJ) the following fits
change the KS functional and MP2 coefficients together, as specified in
[ORCA 7, table 3.12](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/DensityFunctionalTheory.html).
The code rejects named calculations with the wrong KS parent.

| D3(BJ) method | HF fraction | Semilocal correlation fraction | $c_\mathrm{os}$ | $c_\mathrm{ss}$ |
| --- | ---: | ---: | ---: | ---: |
| `DSD-BLYP` | 0.69 | 0.54 | 0.46 | 0.37 |
| `DSD-BLYP/2013` | 0.71 | 0.54 | 0.47 | 0.40 |
| `DSD-PBEP86` | 0.70 | 0.43 | 0.53 | 0.25 |
| `DSD-PBEP86/2013` | 0.69 | 0.44 | 0.52 | 0.22 |
| `DSD-PBEB95` | 0.66 | 0.55 | 0.46 | 0.09 |

```python
opts = dict(dh_dispersion="d3bj")
name = "DSD-PBEP86/2013"
xc, c_os, c_ss = eda.double_hybrid_parameters(name, orca7=True, **opts)
mf = dft.UKS(mol, xc=xc).run(conv_tol=1e-11)
r = eda.eda(mf, [[0, 1, 2], [3, 4]], spins=[1, 0], double_hybrid=name,
            ri_auxbasis="def2-svp-ri", frozen="auto", **opts)
```

This uses `pyscf.dispersion` on the host for the real atoms of each
endpoint, including relaxed structures. Both own-basis and counterpoise
energies receive the same correction. Its atomic decomposition is in
`adld` by default, with the same conventions as [ADLD](M3_ADLD.md).
The `interaction_ks` and `energy_ks` entries include dispersion when used.
The `dispersion` interaction term and all entries involving MP2 stay separate.

For `REVDSD-PBEP86/2021` with D4, the [ORCA 7.0 dispersion
table](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/dispersioncorrections.html)
specifies $(s_6,s_8,a_1,a_2,s_9)=(0.5917,0,0.371,4.2014,1)$.
Selecting this fit by name in the installed D4 library gave
−0.0004122744 Eh for the hydrogen dimer of dimers, the same as for
`revdsd-pbep86`. Passing the 2021 parameters explicitly gave −0.0003382302
Eh, consistent with ORCA's −0.000338230 Eh. The interface supplies
explicit parameters for both 2021 revDSD and revDOD fits, and for D3(BJ)
fits missing from the library or ambiguous by name.
Specifically, the 2013 DSD methods have no matching D4 fit under those
names. The installed D4 version accepted the suffix and gave the same
result as the unversioned method. A 2013 DSD name with D4 is rejected
to avoid silently selecting the wrong damping coefficients.

## Accounting

For each endpoint $X$ let
$C_X=c_\mathrm{os} E^{(2)}_{X,\mathrm{os}}+c_\mathrm{ss} E^{(2)}_{X,\mathrm{ss}}$.
The two spin components can scale independently. A single active
electron has zero correction. The following relations use Hartree.

$$
\begin{aligned}
\Delta C^b &= C_{AB}^{AB}-\sum_X C_X^b,\\
\Delta E^b &= \Delta E^b_\mathrm{KS} + \Delta C^b,\\
\mathrm{BSSE}_C &= \Delta C^{AB}-\Delta C^{\mathrm{own}}.
\end{aligned}
$$

Here $b$ is the complete basis with ghosts when `counterpoise=True`, or
each fragment's own basis otherwise. With counterpoise the code also
computes own-basis corrections. They enter both the BSSE and preparation
energies. Numeric `relaxed` entries must be full double-hybrid energies.
Coordinates in Bohr trigger fresh KS and MP2 calculations for the
corresponding relaxed fragment.

| Result keys | Meaning |
| --- | --- |
| `interaction`, `interaction_uncorrected`, `bsse` | Full double-hybrid values |
| `interaction_ks`, `interaction_ks_uncorrected`, `bsse_ks` | Corresponding KS values |
| `mp2`, `mp2_uncorrected`, `mp2_bsse` | Scaled MP2 interaction and basis correction |
| `mp2_os`, `mp2_ss` | Scaled spin components of `mp2` |
| `mp2_adduct`, `mp2_adduct_os`, `mp2_adduct_ss` | Adduct correlation and its components |
| `fragments[i]` | `energy` and `energy_own` include correlation. `energy_ks`, `energy_ks_own`, `mp2` and `mp2_own` keep the pieces |
| `mp2_scale`, `ks_functional`, `ri_auxbasis` | Coefficients, KS functional and correlation fitting basis actually used |

The full interaction adds `electrostatic`, `pauli`, `orbital`, `dispersion`,
`numerical`, `mp2` and, in PCM, `solvent`. The MP2 term has no NOCV pair
partition. The pair eigenvalues and transition-state matrix elements use
the two KS determinants, whose spin densities are projectors. A correlated
density generally lacks this property.

## Which deformation density?

For each spin let $P$ denote the adduct KS density, $P_F$ the embedded sum
of fragment KS densities and $P_0$ the orthogonalized occupied projector.
Write $D_X$ for the change in density from the scaled MP2 correction at
endpoint $X$ and $D=D_{AB}-\sum_X D_X$. Negative signed fragment spins
exchange alpha and beta before summation. Own-basis densities use the
specified atom indices, including nonconsecutive fragments.

| `kind` in `deformation_density` and `write_cube` | Matrix |
| --- | --- |
| `orbital` | $P-P_0$, optionally one NOCV pair |
| `pauli` | $P_0-P_F$ |
| `mp2` | $D$ |
| `mp2_orca` | $D+P_0-P_F$ |
| `double_hybrid` | $D+P-P_F$ |

`channel` can be `alpha`, `beta` or `total`, with the spin sum as the
default. ORCA's `DP0.mp2` is spin summed for RKS. For UKS the alpha and
beta matrices are `DP0.mp2` and `DP1.mp2`. The ORCA convention takes the
correlated deformation relative to the raw fragment densities and
subtracts the KS orbital deformation. It therefore includes the Pauli
change. Add `orbital` to `mp2_orca` to obtain `double_hybrid`. If the
Pauli change is already included, use `mp2` for the remaining correction.

`dm_mp2_adduct`, `dm_mp2_fragments` and `dm_mp2_correction` contain
$D_{AB}$, $\sum_XD_X$ and $D$ in two spin blocks. Each fragment's
`dm_mp2_correction` is its signed $D_X$ in the basis of its `mf`. With
`mp2_density="relaxed"` (default), the [RI-MP2 response
driver](M3_SOLVENT_CORR.md) solves the coupled KS response for each
endpoint. `mp2_residual` gives the normalized Z-vector residual.
`"unrelaxed"` retains the direct occupied and virtual blocks only.
`"none"` skips the density and response calculations.

## Scope and cost

The correlation fit is independent of a possible Coulomb/exchange fit.
The default MP2 fit is resolved once on the adduct's named basis so that
explicit fragment shells inherit the same auxiliary sets. A calculation
with $n$ fragments needs up to $1+n$ MP2 endpoint evaluations, or $1+2n$
with counterpoise. Each nontrivial endpoint uses conventional RI-MP2
scaling. Response is solved only for the requested densities.

`frozen` counts frozen occupied orbitals per spin. Zero is the default.
`"auto"` uses PySCF chemical cores. An explicit `fragment_frozen` list
overrides their distribution and must sum to the adduct count. The code
checks each fragment's occupied pairs. Orbital optimization, regularized
MP2, frozen orbital index lists and restricted open-shell references are
outside this interface. Each correlated endpoint needs positive active
occupied–virtual gaps. The general [EDA restrictions](M3_EDA_NOCV.md)
also apply.

## Verification

The tests in `tests/test_eda_dh.py` independently form the three-center
integrals, invert the Coulomb metric and sum the four ordered spin pairs.
The resulting scaled components and unrelaxed AO corrections agree within
$2\times10^{-11}$ across restricted, unrestricted, frozen-core, same-spin,
opposite-spin and three-fragment cases. Tests include a fully polarized
triplet, a fully frozen fragment, counterpoise on and off, and interleaved
atom indices. Finite differences of these independent energies check
relaxed electric and spin-field derivatives, including PCM and a signed
fragment reversal. The tolerance is $3\times10^{-7}$ in atomic units.
`tests/test_eda_dh_gpu.py` checks GPU4PySCF DF-(U)MP2 endpoint energies
and compares host and device results, including spin densities and the
coupled response for closed-shell C-PCM and open-shell IEF-PCM.

### ORCA 7.0.0

`benchmarks/data/eda_dh_orca7.json` contains 74 double-hybrid calculations
on $(\mathrm{H}_2)_2$, $\mathrm{NH}_2\cdots\mathrm{H}_2$, ethane split
into oppositely oriented methyl radicals, the water dimer and
$\mathrm{Li}^+\cdots\mathrm{NH}_3$. The calculations use def2-SVP,
def2-SVP/C, no fitted Coulomb or COSX, and DefGrid3. The `Z` controls
tighten `Z_Tol` to $10^{-10}$. The `T` controls also request ExtremeSCF,
`Thresh 1e-14` and `TCut 1e-15`. Both the adduct and the independent
fragment method file specify the MP2 density and thresholds.

There are 70 complete decompositions and four failed ORCA EDA jobs with
valid adduct and fragment single points. For the latter, only endpoint
subtraction is used. No absent orbital term, NOCV or DP matrix is filled
in. The archive stores raw endpoint energies, reported components, the
first NOCV occupations and energies per channel, and atomic populations
of the deformation densities. Raw replay additionally compares every
AO element after checking the spherical AO permutation against the
exported overlap matrix.

The archive exercises every method from `dhdft.PARAMETERS`, plus
revDOD-PBEP86/2021, and both original and revised DSD fits. The separate
audit runs five HF controls, three more ωB2GP-PLYP inputs, one B95
response failure and two denser B95 quadratures. The two method issues
below explain the choice of ORCA input for the primary comparisons.

On the CPU with level-5 KS grids and $10^{-12}$ Eh SCF tolerance the
largest absolute differences were as follows.

| Quantity | Maximum |
| --- | ---: |
| Interaction | 5.20e-6 Eh |
| Scaled MP2 interaction | 1.01e-7 Eh |
| Single-point MP2 correlation | 9.99e-8 Eh |
| Single-point total | 5.20e-6 Eh |
| Electrostatic | 2.41e-7 Eh |
| Pauli kinetic and potential | 1.60e-6 Eh |
| Frozen XC change | 3.89e-6 Eh |
| Orbital term by quadrature | 1.83e-5 Eh |
| Leading NOCV occupation | 1.52e-5 electrons |
| Leading pair energy | 0.0101 kcal/mol |
| D3(BJ) or D4 interaction | 4.90e-11 Eh |
| D3(0) interaction | 3.35e-10 Eh |
| Atomic dispersion interaction | 5.14e-10 Eh |
| `mp2` per-spin AO element | 3.86e-5 |
| `mp2_orca` AO element, RKS summed or UKS per spin | 7.72e-5 |

The A100 replay of all 74 cases used level 5, `conv_tol=1e-11` and
`conv_tol_grad=1e-7`. The CPU thresholds did not converge one ethane
fragment SCF with ghosts on this device. On the A100 the largest
interaction and MP2 interaction differences from ORCA were
$5.20\times10^{-6}$ and $1.01\times10^{-7}$ Eh. The maximum AO
element discrepancies in `mp2` and `mp2_orca` were $3.85\times10^{-5}$
and $7.70\times10^{-5}$.

**Functional version.** ORCA 7 explicitly reports `LDAOpt PZ81` for
P86. For the hydrogen dimer of dimers with DSD-PBEP86/2013 the maximum
endpoint total discrepancy with the earlier VWN5 parent was 1.44e-4 Eh.
Using PZ81 lowered it to 7.04e-7 Eh. For $\mathrm{NH}_2\cdots\mathrm{H}_2$
the same change lowered it from 1.83e-3 to 3.97e-6 Eh. This is a version
difference. Keep the earlier parent to reproduce earlier calculations.

**MP2 deformation convention.** From ORCA's own spin densities and
overlap $S$, take a basis $C$ for the range of each $P_F$ and compute
$P_0=C(C^TSC)^{-1}C^T$. Direct summation of $D$ alone misses
`DP*.mp2` by up to 0.10056 in an AO element. Adding $P_0-P_F$ reproduces
the saved matrices to $3\times10^{-15}$ over all successful cases. This
identifies the reference density used by ORCA independently of the
Electrolites SCF and the response solver.

### ORCA method and grid controls

**ωB2GP-PLYP scaling.** [ORCA 7 table
3.13](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/DensityFunctionalTheory.html)
specifies a 36% MP2 contribution for
[ωB2GP-PLYP](https://doi.org/10.1021/acs.jctc.9b00013).
For the hydrogen dimer of dimers the `RI-WB2GP-PLYP` keyword and
`WB2GP-PLYP` with `RI true` in `%mp2` each gave the following results.
The second run explicitly sets `ScalMP2C 0.36` in `%method` for all
three endpoints.

| Setting | Printed factor | Adduct RI-MP2 (Eh) | MP2 interaction (Eh) | Interaction (Eh) |
| --- | ---: | ---: | ---: | ---: |
| Default, either RI spelling | 1.00 | −0.056053368 | −0.0005407548 | 0.0023623631 |
| Explicit, either RI spelling | 0.36 | −0.020179212 | −0.0001946717 | 0.0027084462 |

All other EDA components agree to printed precision. Multiplication
by 0.36 reproduces the second MP2 interaction to $10^{-10}$ Eh and
the pure MP2 deformation density to $1.6\times10^{-11}$ per AO
element. This isolates the default scale in ORCA 7.0.0. Electrolites
keeps 0.36, including in `orca7=True` mode. With the explicit scale the
CPU difference from ORCA in the MP2 interaction is $3.44\times10^{-9}$
Eh. The archive uses this explicit input.

**DSD-PBEB95 response.** On the same geometry, `RI-DSD-PBEB95` with
`Density Relaxed` fails while forming the MP2 XC kernel. ORCA 7.0.0
reports an invalid correlation functional in `qcfxc.cpp` and suggests
LibXC. Native `Density Unrelaxed` completes. Setting
`Exchange gga_x_pbe Correlation mgga_c_bc95` in `%method` for all
three endpoints gives a complete relaxed calculation. The unrelaxed
and relaxed interactions agree to $2.2\times10^{-9}$ Eh. The archive
uses LibXC for both relaxed B95 comparisons, with and without D3(BJ).

**B95 integration grids.** These four B95 cases account for the largest
interaction differences. As a control, the audit independently changes
the PySCF grid from level 5 to 7 and [ORCA's
quadrature](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/numericalintegration.html)
from DefGrid3 to `GridPruning Unpruned AngularGrid 7 IntAcc 10`. For
DSD-PBEB95 with D3(BJ), the ORCA adduct grid grows from 36,673 to
207,191 points and its interaction falls from 0.0031795751 to
0.0031742419 Eh. The signed interaction differences (Electrolites
minus ORCA) are in µEh.

| PySCF grid | ORCA DefGrid3 | ORCA unpruned |
| --- | ---: | ---: |
| Level 5 | −5.1939 | +0.1393 |
| Level 7 | −5.4236 | −0.0904 |

At the denser settings the difference in the MP2 interaction is
−0.0040 µEh. The dispersion-free B95 control gives the same trend.
Its total interaction discrepancy changes from −4.9388 to −0.0884
µEh with both grids refined. The primary table retains all the
original DefGrid3 results.

### Two ORCA issues with unrestricted references

**Own-basis density mapping.** In all four UKS cases with `BSSE False`
the ORCA 7.0.0 driver returned status 0, yet the log had no normal
termination marker. The EDA module reported `BLAS-ERROR` and
`INCOMPATIBLE MATRICES OR VECTORS FOUND` immediately after reading
fragment 1's spin density. All four inputs have consecutive fragment
atoms, as required by section 5.37.5. The two hydrogen molecules isolate
the failure with equal-sized fragments. RKS finishes for either density
mode. Adding `UHF` to both method specifications triggers the error with
either relaxed or unrelaxed densities. Using `BSSE True` restores both
UKS calculations. The same failure occurs with unequal fragment sizes
in the NH₂···H₂ complex, and with signed methyl fragments.
These controls point to the unrestricted own-basis density mapping in
this release. Always check the termination marker and expected output.

**Open-shell orbital energy.** Define $R$ as the sum of the printed EDA
components minus the printed bond energy. For
$\mathrm{NH}_2\cdots\mathrm{H}_2$ with counterpoise the KS densities and
bond energy are unchanged when only `Orbital_Approx` is varied.
`benchmarks/eda_dh_audit.py` uses the exported KS densities, projects the
fragment occupied space, and independently integrates the spin-resolved
Fock trace along the straight density path. No SCF or EDA solver enters
this reconstruction. Its first NOCV occupations agree within
$5\times10^{-11}$ electrons.

| Reference | Rule | ORCA orbital (Eh) | Direct trace (Eh) | $R$ (µEh) |
| --- | --- | ---: | ---: | ---: |
| B2PLYP | Midpoint | −0.0004801490 | −0.0004801498 | −0.0001 |
| B2PLYP | Simpson | −0.0004637941 | −0.0004801497 | 16.3548 |
| B2PLYP | Boole | −0.0004725166 | −0.0004801497 | 7.6323 |
| UHF | Midpoint | −0.0004014790 | −0.0004014790 | 0.0000 |
| UHF | Simpson | −0.0003811899 | −0.0004014790 | 20.2891 |
| UHF | Boole | −0.0003920107 | −0.0004014790 | 9.4683 |

HF energy is quadratic in the density. Its Fock trace is linear, so
each of these rules must be exact. The UHF control also removes all
MP2, DFT-grid and XC-kernel dependence. For both references the residual
ratio Boole/Simpson agrees with the endpoint weight ratio
$(7/90)/(1/6)=7/15$ to printed precision. The result implicates an
endpoint contribution in ORCA's open-shell quadrature. These data do
not establish which internal operation causes the error. A [follow-up with exported
spin Fock matrices](M3_EDA_CHANNELS.md#spin-at-the-final-quadrature-point)
reproduces the changes on NH₂, Mn²⁺ and Gd³⁺ when the final beta trace
uses the alpha operator.

The UHF ethane control has a residual of only $10^{-10}$ Eh. For
B2PLYP ethane, the actual Simpson integration error is about 38 µEh,
and direct Simpson integration agrees with ORCA within $2\times10^{-9}$
Eh. This separates ordinary quadrature error from the radical case.
The code retains the exact orbital endpoint energy in `orbital` and the
integral in `orbital_ts`.

### Sensitivity of the relaxed density

Tightening `Z_Tol` alone reduces the ethane maximum AO discrepancy in
$D$ from $1.77\times10^{-5}$ to $3.52\times10^{-7}$. For Li⁺ in the
ghost basis of ammonia, the change is small. The H₂ fragment in the
ghost basis of NH₂ also retains a visible difference. For these
two-electron fragments the audit additionally solves the full forward
CPKS matrix for the closed-shell fragment and finite-differences an
explicit RI energy in the resulting first-order Fock matrix. The compared spin-summed, correlation-only AO
elements in PySCF order are as follows.

| Fragment and zero-based AO indices | ORCA `T` | Z-vector | Forward response | SCF finite field |
| --- | ---: | ---: | ---: | ---: |
| Li⁺ (0, 36) | −2.19168e-5 | 5.51881e-5 | 5.51886e-5 | 5.51561e-5 at $10^{-8}$ |
| H₂ (2, 24) | −3.56163e-6 | 6.85410e-6 | 6.85410e-6 | 6.83550e-6 at $10^{-7}$ |

The perturbation adds $h/2$ to each of two symmetric core-Hamiltonian
entries. Both signs start from the unperturbed density passed to
the SCF kernel. At $h=10^{-3}$ the lithium finite difference yields
−2.01504e-5. The very small density on distant ghost centers makes this
test sensitive to the step and XC integration grid. The forward and
small-step checks support the derivative on the chosen grid. They do
not establish a basis- and grid-independent value for an individual
AO entry. Converge the grid and compare integrated observables before
interpreting small features there.

### Reproduction

```bash
python -m pytest -q tests/test_eda_dh.py tests/test_eda_dh_gpu.py
python -m benchmarks.eda_dh --list
python -m benchmarks.eda_dh
python -m benchmarks.eda_dh --gpu
```

The release check on an A100 replayed the following eight archived
cases. Seven have complete decompositions. For `hh-uks-own-unrelaxed`
the ORCA failure described above limits the comparison to the
independent endpoints.

```bash
python -m benchmarks.eda_dh --gpu hh-rks-cp-relaxed hh-uks-own-unrelaxed \
    hh-DSD-PBEP86 hh-revdsd-d4 hh-WB2GP-PLYP nh2h2 nh2h2-d3bj water-d4
```

Maximum absolute differences were 2.564e−7 Eh in the interaction,
1.114e−8 Eh in its MP2 term and 4.694e−10 Eh in an atomic dispersion
contribution. The largest differences in `mp2` and `mp2_orca` atomic
populations were 1.321e−5 and 1.326e−5 electrons. Comparing individual
AO elements requires the full raw outputs as in the 74-case study above.

With ORCA 7.0.0 and `orca_2json` beside the executable, choose a new
directory on scratch. Omitting `--orca` writes inputs only. Each case
has its own directory and existing case directories are protected.

```bash
work="$SCRATCH/eda-dh-run"
python -m benchmarks.eda_dh --inputs "$work" --orca "$ORCA_PATH/orca"
python -m benchmarks.eda_dh_audit --inputs "$work" --orca "$ORCA_PATH/orca"
python -m benchmarks.eda_dh --raw "$work"
python -m benchmarks.eda_dh --raw "$work" --record "$work/reference.json"
python -m benchmarks.eda_dh_audit --raw "$work" --fields
```
