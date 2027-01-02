# Simplified TDA and TD-DFT

The `stda` module computes vertical excitations with the simplified
Tamm-Dancoff approximation (sTDA) and simplified TD-DFT (sTD-DFT) of
Grimme and co-workers. It takes a converged PySCF or GPU4PySCF molecule and
needs no two-electron integrals. TDDFT-ris is a different approximation.
For analytic nuclear derivatives of these excitations and total state
forces, see [sTDA and sTD-DFT gradients](M6_STDA_GRAD.md). These include the
response of the underlying SCF and its integral derivatives.

## Usage

```python
from pyscf import dft, gto
from electrolites import stda

mol = gto.M(atom='O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692', basis='def2-svp')
mf = dft.RKS(mol, xc='pbe0').run()
r = stda.analyze(mf, ethresh=10.)        # sTDA singlets
t = stda.analyze(mf, singlet=False)      # triplets
f = stda.analyze(mf, tda=False)          # sTD-DFT
print(f['energy_ev'], f['f_length'], f['R_velocity_cgs'])
```

* `hardness` overrides the built-in table. It maps element symbols to
  $`(I-A)/2`$ in eV, or lists one value per atom.
* `mo_window` (eV) removes occupied MOs below LUMO − `mo_window` and virtual
  MOs above HOMO + `mo_window` before the selection. The default keeps all.
  See [below](#orbital-window) for the ORCA setting.
* `ethresh`, `pthresh` and `ptlimit` correspond to `EThresh` (eV), `PThresh`
  (Hartree) and `PTLimit` (eV) in ORCA, with the same defaults.
  `pt_shift=False` omits the second-order diagonal shift.
* `parameters=stda.Parameters(ax, alpha, beta)` overrides the defaults.
* All roots up to `ethresh` are returned, or the lowest `nroots`.
* `matrices` returns the dense A and B. `configurations` gives (spin, occupied
  MO, virtual MO) for each axis, counted from zero.
* Dipoles, velocities and rotatory strengths follow [M3_OPS](M3_OPS.md).
  `spectrum` applies Gaussian broadening. A `mf` from GPU4PySCF runs the
  charges, matrices and eigensolver on the GPU.

### Solvent-polarized orbitals

Run the ground-state SCF in the solvent, then explicitly request the
orbital contribution in `analyze` or `matrices`.

```python
from pyscf import dft, gto, solvent
from electrolites import stda

mol = gto.M(atom='S 0 0 0; H .06 1.01 .89; H -.08 -1.05 .8', basis='def2-svp')
mf = dft.RKS(mol, xc='pbe0').PCM()
mf.with_solvent.set(method='C-PCM', eps=80.151)
mf.run()
r = stda.analyze(mf, solvent='orbitals', tda=False, ethresh=12.)
print(r['solvent'], r['energy_ev'])
```

Grimme [4a, §§V.G–H] uses COSMO in the SCF step, including ε = 78 for
polyalanine. We use the same prescription for C-PCM and for the B matrix
of [4b]. The field changes the orbital energies and Löwdin charges.
The kernels, selection rule and property operators keep their vacuum
forms. There is no solvent response to the transition density, excited-state
relaxation or extra solvent energy added to a root. The result records
`mode='orbitals'`, `method`, `eps` and `linear_response=False` under `solvent`.
For [analytic gradients](M6_STDA_GRAD.md#static-solvent-polarization)
use the same option. The static field and the cavity follow the nuclei.

For [optical response](M6_STDA_OPTICAL.md), use `solvent='response'`
with `optical_eps`. This adds the transition field to the retained space.

A solvated reference requires an explicit option. Use a converged, unfrozen
C-PCM or COSMO SCF on the same molecule. Rebuild and rerun the SCF after
changing the solvent. This example uses the PySCF surface defaults. See
[the controls below](#orca-700-solvent-controls) for the separate calculation
with the ORCA cavity settings.

## Equations

Orbitals $`i,j`$ are occupied and $`a,b`$ virtual. The atomic charges use the Löwdin
basis, $`q^A_{pq}=\sum_{\mu\in A}\tilde C_{\mu p}\tilde C_{\mu q}`$ with
$`\tilde C=S^{1/2}C`$. For a closed shell [1, 2]

```math
A_{ia,jb}=\delta_{ij}\delta_{ab}(\epsilon_a-\epsilon_i)
+\sum_{AB}\left(s\,q^A_{ia}\gamma^K_{AB}q^B_{jb}-q^A_{ij}\gamma^J_{AB}q^B_{ab}\right)
```

```math
B_{ia,jb}=\sum_{AB}\left(s\,q^A_{ia}\gamma^K_{AB}q^B_{jb}-a_x\,q^A_{ib}\gamma^K_{AB}q^B_{ja}\right)
```

with $`s=2`$ for singlets and $`s=0`$ for triplets. For UHF/UKS $`s=1`$ for
all pairs of spin channels, and the second terms apply within one spin.
sTDA sets $`B=0`$. The damped Coulomb functions are

```math
\gamma^K_{AB}=\left(R_{AB}^{\alpha}+\eta_{AB}^{-\alpha}\right)^{-1/\alpha},\qquad
\gamma^J_{AB}=\left(R_{AB}^{\beta}+(a_x\eta_{AB})^{-\beta}\right)^{-1/\beta},\qquad
\eta_{AB}=\tfrac12(\eta_A+\eta_B)
```

Here $`\eta_A`$ is the one-center repulsion of atom A (see [Hardness](#hardness)).

Without Fock exchange $`\gamma^J=0`$.

The articles give the same equations. In [4a] they are Eq. (8) for the charges, Eqs. (6), (7) and (11)
for $`\gamma^J`$, $`\gamma^K`$ and A, and Eqs. (9) and (10) for the linear form of the exponents of global hybrids. In [4b]
B is Eq. (21), with $`a_x`$ and $`\gamma^K`$ in the second term. sTD-DFT uses the sTDA parameters without a new fit.

Configurations with $`A_{ia,ia}`$ up to `ethresh` are primary. A higher
configuration $`kc`$ enters if [2; 4a, Eq. (12)]

```math
E^{(2)}_{kc}=\sum_{ia}^{\text{primary}}\frac{|A_{ia,kc}|^2}{A_{kc,kc}-A_{ia,ia}}>\texttt{pthresh}
```

Each rejected configuration instead lowers the diagonal element of every
primary $`ia`$ by its term of this sum, as described in [4a, 5]. The default
`pthresh` of 1e-4 Eh is that of [4a, 4b]. ORCA prints the shift as "PT2 energy lowering".

## Parameters and their sources

| Functional | $`a_x`$ | $`\alpha`$ | $`\beta`$ | Printed in |
|---|---|---|---|---|
| HF and global hybrids | Fock exchange | $`1.42+0.48a_x`$ | $`0.20+1.83a_x`$ | ADF documentation [3] |
| CAM-B3LYP | 0.38 | 0.90 | 1.86 | ORCA 7 manual, sec. 5.7.9 [1]; [2, 3] |
| ωB97X | 0.56 | 4.58 | 8.00 | ORCA 7 manual, sec. 5.7.9 [1]; [2, 3] |
| ωB97 | 0.61 | 4.41 | 8.00 | stda user guide, sec. 3.3.2 [2]; [3] |
| LC-BLYP | 0.53 | 4.50 | 8.00 | stda user guide, sec. 3.3.2 [2] |
| ωB97X-D3 | 0.51 | 4.51 | 8.00 | stda user guide, sec. 3.3.2 [2] |

The articles on global hybrids [4a, 4b] give the linear form and say that four parameters were
fitted, but they do not print 1.42, 0.48, 0.20 and 1.83. These come from program
documentation, and the [printed energies](#printed-energies) support them. No source code was used. The
ORCA 7.0.0 output prints the same values for all five range-separated functionals
and for PBE, PBE0, BHLYP and HF. ORCA also has defaults for
ωB97X-D3BJ. We found no readable source and leave them out. Other
range-separated hybrids need explicit `parameters`.

**Order of α and β.** Table 1 of Ref. [5] has the same numbers for the five functionals, but
with $`\alpha`$ and $`\beta`$ interchanged: $`\alpha=1.86`$ and $`\beta=0.90`$ for CAM-B3LYP.
The ADF documentation warns of this. The energies printed in the same article decide.
Lowest bright sTDA root in eV, def2-TZVP without f functions, TPSS-D3(BJ)/def2-TZVP geometry,
8 eV and the ORCA orbital window:

| Molecule, functional | Printed in [5] | Order used here | Order of Table 1 |
|---|---|---|---|
| Coumarin-152, CAM-B3LYP | 3.735 | 3.718 | 4.617 |
| Coumarin-152, ωB97X | 4.072 | 4.049 | 4.159 |
| Dimethylaminocyanostilbene, CAM-B3LYP | 3.407 | 3.411 | 4.216 |
| Dimethylaminocyanostilbene, ωB97X | 3.686 | 3.671 | 3.711 |
| Dimethylaminocyanostilbene, ωB97 | 3.769 | 3.753 | 3.797 |

Conventional TDA differs from the printed values by at most 0.008 eV for these cases (ωB97X of
Coumarin-152 was not run), so geometry and basis are the same. The table of the article is wrong, not its energies.
LC-BLYP and ωB97X-D3 were not recomputed.

### Hardness

`stda.HARDNESS` holds the 103 values of Ghosh and Islam [6] for H to Lr,
rounded to four decimals. They are taken from Table III of the article, which
gives more digits. Its rounded periodic chart, Table II, differs by more than
rounding for three elements:

| Element | Table II | Table III, used here | Other evidence |
|---|---|---|---|
| N | 6.6824 | 6.8625 | 6.862 in the text and Table IV, linear trend of the period |
| Pb | 1.9435 | 1.9414 | linear trend between Tl and Bi |
| Md | 5.0100 | 5.0990 | linear trend between Fm and No |

The article fits $`7.2a/r+b`$ for each period. Table I of the article and the
radii of Ref. [7] reproduce Table III within 0.0013 eV for periods 1 to 3.
They do not for periods 4 to 7, but Table III is still linear in
$`1/r`$ there, except for As (0.02 eV), Ir (0.07), Am (0.08) and Hg, whose printed
radius in Ref. [7] is out of line. We keep the printed hardness for these.

**Factor of two.** The article defines the hardness as $`(I-A)/2`$. The on-site
limit of a damped Coulomb integral is the one-center repulsion $`(AA|AA)\approx I-A`$.
The code therefore uses $`\eta_A=I-A`$, twice the table value. For hydrogen
the experimental $`I-A`$ is 12.84 eV and twice the table value is 12.86 eV. The sources
[1, 2, 4a] do not state this factor. Ref. [4a] only calls it the second derivative of the energy.
ORCA confirms it: with HF, its printed J for 20 closed-shell atoms and
ions from H to Bi equals twice the Table III value within the printed 0.001 eV,
including N and Pb. Without the factor the ORCA roots are not reproduced.

## Validation

The original vacuum checks below use arbitrary round hardness values.
The solvent tests also evaluate the atom sums with independently transcribed
Table III hardnesses. These checks measure implementation agreement.

| Check | Result |
|---|---|
| A and B against literal double sums over atoms, singlets, triplets, UKS | below 1e-11 Eh |
| Roots against the nonsymmetric eigenproblem | below 1e-8 Eh |
| Strengths against explicit AO contractions, both gauges and ECD | below 1e-10 |
| Selection and shift against a loop over the full matrix | same set, 1e-12 Eh |
| `pthresh` from 1e-2 to 1e-8 at 14 eV (water, 6-31G, 3 roots) | error falls to below 1e-8 Eh |
| `ethresh` up to the full space, no perturbative selection | below 1e-10 Eh |
| UKS for closed-shell water against singlets and triplets | below 1e-7 Eh |
| Rotation, translation and inversion (H₂O₂) | below 1e-7 Eh, the sign of R inverts |
| Two water molecules 1e5 Å apart | local roots twice, charge transfer at gap − 1/R, 1e-6 Eh |
| Ne atom | gap − $`a_x\eta_A`$, below 1e-9 Eh |
| H₂S singlet C-PCM, triplet COSMO and PH₂ doublet C-PCM vs literal sums | A and B within 1e-11 Eh, roots within 1e-9 Eh |
| H₂S C-PCM at ε = 1 vs independently converged gas phase | below 1e-8 Eh |
| H₂S C-PCM and PH₂ COSMO, GPU vs CPU on the same orbitals | A, B and shifts within 1e-11 Eh, roots and strengths within 1e-9 in atomic units |

### ORCA 7.0.0

`python benchmarks/stda.py` compares 33 calculations with 898 roots. The
basis is def2-SVP, without RI or frozen core. The molecules are formaldehyde, H₂O₂, formamide,
methyloxirane, the formyl radical (UKS), benzene and anthracene. The
functionals are PBE, PBE0, CAM-B3LYP and ωB97X. All ORCA roots up to
`EThresh` are included. With the ORCA orbital window:

| Quantity | Largest difference |
|---|---|
| Number of primary and of selected configurations | none |
| Energy, sTDA singlets and doublets | 2.4e-5 eV |
| Energy, sTD-DFT singlets and doublets | 5.3e-5 eV |
| Energy, triplets | 3.5e-5 eV |
| Length and velocity oscillator strengths | 2.5e-5 |
| Length and velocity rotatory strengths | 1.2e-3 × 10⁻⁴⁰ cgs |

Strengths are summed over roots closer than 0.01 eV. One case changes all three
selection settings (`EThresh 12`, `PThresh 1e-5`, `PTLimit 18`). No parameter was
fitted. With the misprinted N value, formamide roots differ by up to 0.13 eV.

### ORCA 7.0.0 solvent controls

`benchmarks/data/stda_solvent_orca7.npz` contains the inputs, one set of
canonical orbitals per distinct SCF, configuration counts by spin and the
line tables. **52 simplified calculations** include repeated solvent
switches (440 roots, 300 in the 32 distinct vacuum and water spectra).
There are also **24 conventional calculations** on H₂S to check the
switches themselves. All use spherical def2-SVP with no RI or frozen core.
The water controls use the native C-PCM cavity, ε = 80.151 and 110 Lebedev
directions per atom before screening. Four of them use the COSMO dielectric
function (`CPCMC(Water)`). The geometries are test structures.

| Molecule | SCF | Simplified spectra | EThresh (eV) |
|---|---|---|---|
| H₂S | PBE0 | singlet and triplet | 12 |
| PH₂ | unrestricted PBE0 | spin-conserving doublet reference | 13 |
| SiH₂ | HF | singlet | 18 |
| HOCl | CAM-B3LYP | singlet | 12 |
| HSSeH | PBE0 | singlet, nonplanar | 12 |
| HOBr | ωB97X | singlet | 12 |

Both simplified methods use the [orbital window](#orbital-window) and
`PThresh 1e-4`, except PH₂ with `PThresh 1e-5` and `PTLimit 18`. The
tests check the six heavier elements against [6, Table III]. Replay uses
the stored orbitals directly, without attaching a solvent solver.
Independent replay uses live SCF references and converges all 14 SCFs
again with level 5 DFT grids and [point potentials](M3_TD_POINT_POTENTIAL.md)
for water, using the printed radii, `lebedev_order=17`,
`width_table='jpcb2005'` and `switch_cutoff=1e-7`. It checks the number of
surviving surface points. No reference orbitals seed these SCFs. The
convergence settings are `conv_tol=1e-10` and `conv_tol_grad=1e-7`.

For the two additional `CPCMC` ground states (H₂S and PH₂), the benchmark
sets $\epsilon_{\rm eff}=(2\epsilon+1)/3$ on the same point-potential
surface. This gives the COSMO factor
$1-1/\epsilon_{\rm eff}=(\epsilon-1)/(\epsilon+1/2)$ in the C-PCM solve
[1, Eq. (2.112)]. It is a static field identity. The native COSMO tests
above use the backend's COSMO setting directly.

The table reports upper bounds on the observed absolute differences from
ORCA across CPU and A100 runs, rounded up to three significant digits.
All parameters, primary and selected counts and root counts agree.
Only the strengths are grouped for separations below 0.01 eV.

| Quantity | ORCA orbitals | Independently converged |
|---|---|---|
| Excitation energy (eV) | 6.33e−5 | 2.15e−4 |
| Oscillator strength, length / velocity | 6.67e−6 / 5.33e−5 | 8.25e−5 / 5.37e−5 |
| Rotatory strength, length / velocity (10⁻⁴⁰ cgs) | 1.10e−3 / 1.20e−3 | 1.93e−3 / 2.46e−3 |

The independent SCFs differ from ORCA by at most 9.02e−5 Eh in total
energy and 6.65e−4 eV in orbital energies. The HOBr vacuum calculation
gives the largest excitation residual and HSSeH in vacuum the largest
velocity-gauge rotatory strength residual. The fixed-orbital test separates
the simplified equations from differences in the ground-state engines.

#### Reproduce the switches

1. Run `python -m benchmarks.stda_solvent --inputs DIR` with a new directory.
   The following deck is `h2s-TDA-off/calc.inp`. Set `TDA false` for full
   TD-DFT, or replace the `TDA` and `NRoots` lines with `Mode sTDA` or
   `Mode sTDDFT`, `EThresh 12` and `PThresh 1e-4` for the simplified runs.

```text
! PBE0 def2-SVP NoRI NoFrozenCore NoAutoStart VeryTightSCF DefGrid3 CPCM(Water)
%cpcm
 num_leb 110
end
%tddft
 TDA true
 NRoots 5
 LRCPCM 0
end
*xyz 0 1
S 0 0 0
H .06 1.01 .89
H -.08 -1.05 .8
*
```

2. For the index controls use `CPCM` in place of `CPCM(Water)` and add
   `epsilon 80.151` and `refrac 1.0` or `refrac 1.6` to `%cpcm`. For LR
   use `LRCPCM 1` and `CPCMEq false` (optical) or `true` (equilibrium).
   Also try `LRCPCM 0` with both values of `CPCMEq`, and compare
   `LRCPCM -1` with omitted switches. Run `orca calc.inp > calc.out` and
   `orca_2json calc.gbw` in each generated subdirectory. Retain `calc.json`,
   `calc.cpcm` for solvated runs and conventional `calc.property.txt` and
   `calc.cis` files. Check normal termination and the same SCF energy
   (−399.12305317422516 Eh for H₂S with C-PCM scaling), MO coefficients
   and eigenvalues within each set of matched controls.
3. Inspect the last Davidson `Lowest Energy`, the `LR-CPCM` header or
   `CPCM SOLVENT SHIFT` and `Making difference densities`, then compare
   `CALCULATED SOLVENT SHIFTS`, the absorption table, `DE(CIS)`,
   `$CIS_Energies` and `FINAL SINGLE POINT ENERGY` against the SCF.
4. `python -m benchmarks.stda_solvent --collect DIR` checks the inputs
   and outputs and writes `DIR/stda_solvent_orca7.npz`. For the following
   commands add `--archive DIR/stda_solvent_orca7.npz` to use a fresh
   archive. Without it the bundled data suffice.

```sh
python -m benchmarks.stda_solvent
python -m benchmarks.stda_solvent --independent
python -m benchmarks.stda_solvent --gpu
python -m benchmarks.stda_solvent --gpu --independent
python -m benchmarks.stda_solvent --shifts
```

#### What changes at fixed ground-state polarization

**Simplified modes.** The lowest H₂S singlet moves from 6.392905 to
6.839878 eV (sTDA) and 6.392921 to 6.839876 eV (sTD-DFT) from gas to
water. With C-PCM scaling all eight wet choices give identical printed line
tables per method. PH₂ also gives identical tables with default, off,
optical and equilibrium switches. With COSMO scaling, H₂S instead gives
6.836803 and 6.836807 eV. There is no printed LR or post-solve shift in
these simplified runs. This supports the orbital prescription within the
tested modes and precision. It gives no evidence for a separate LR term.

**Conventional modes.** The [ORCA 7 manual, §5.7.7](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html#including-solvation-effects-via-lr-cpcm-theory)
describes `LRCPCM 0` as turning CPCM off for TD-DFT after the solvated SCF.
The keyword table (§5.7.23) lists `LRCPCM -1`, `CPCMEq false`
and `CPCMAfterSOC false`. The [native %cpcm block, §2.14](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
specifies ε and the refractive index. We found no separate switch for
the fast term in those tables. [DoSolv in §5.12.3](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/ihfsmr.html#solvation-correction)
belongs to `%mdci` for IH-FSMR-CCSD.

In 7.0.0 `LRCPCM 0` disables the LR kernel but **still adds a solvent
correction after the Davidson solve**. ORCA labels it “fast” by default
and with `CPCMEq false`, and “slow” with `CPCMEq true`. The final first
singlet energies in eV show the distinction.

| Setting at ε = 80.151 | TDA | TD-DFT |
|---|---|---|
| LR off, n = 1.0 | 7.144919 | 7.125296 |
| LR off, n = 1.3328, CPCMEq omitted or false | 6.921133 | 6.876330 |
| LR off, n = 1.6 | 6.832897 | 6.778165 |
| LR off, n = 1.3328, CPCMEq true | 6.639271 | 6.562752 |
| Automatic, LRCPCM −1 or optical LR, n = 1.3328 | 7.131417 | 7.112634 |
| Equilibrium LR, n = 1.3328 | 7.114241 | 7.096418 |

With LR off, the unshifted first Davidson energy stays at 0.262570944428
or 0.261849814332 Eh and all five response vectors are unchanged across
the three indices and both `CPCMEq` settings within each method. At
n = 1.3328 with `CPCMEq` omitted ORCA prints first
shifts of −0.0082240 and −0.0091493 Eh. The reported `DE(CIS)` values
0.254346986 and 0.252700494 Eh already include these shifts.

The `--shifts` diagnostic independently checks this interpretation. The
`calc.cis` reader is specific to the five conventional H₂S singlets in
these decks. It checks the printed weights and the normalization
$\mathrm{Tr}(P^\mathsf{T}M)=1$ of $P=X+Y$, $M=X-Y$ ($P=M=X$ in TDA).
With occupied and virtual coefficients $C_o,C_v$, build the unrelaxed
difference density

```math
\Delta D=\tfrac12\sum_{Z\in(P,M)}
  (C_v Z^\mathsf{T} Z C_v^\mathsf{T}-C_o Z Z^\mathsf{T} C_o^\mathsf{T}).
```

Using its point potential $v$ and the surface interaction matrix $S$ of
§2.14, $-\tfrac12(1-1/\epsilon_*)v^\mathsf{T}S^{-1}v$ reproduces 20 fast
and 10 slow nonzero printed shifts to 4.8e−8 Eh and their changes in
property-file energies relative to n = 1 to 2.27e−12 Eh. Here $\epsilon_*=n^2$ by
default and $\epsilon_*=80.151$ when `CPCMEq true`. This identifies a
discrepancy in the documented scope of the switch. The diagnostic is
confined to the benchmark and leaves all excitation drivers unchanged.

Additional manual checks outside the archive start from the deck above.
Changing `%tddft` to `%cis` gives the same 6.921133 eV. Omitting `TDA true`
and using `NRoots 1` as in §5.7.7 still gives a fast shift and 6.921103 eV.
Replacing `CPCM(Water)` with bare `CPCM` gives ε = ∞ and n = 1.3300.
With only `epsilon 80.151` added, n stays at 1.3300. The sample values
`epsilon 80.0` and `refrac 1.0` in the §2.14 keyword list should not be
assumed to be the runtime defaults.

### Printed energies

PBE0 with the def-TZVP basis at the TPSS-D3(BJ)/def2-TZVP geometry, in eV.
Ref. [4a] uses 8 eV. Ref. [4b] does not state the value for Table 2.
We use 10 eV, as in its helicene and fullerene spectra. Our columns are
without and with the ORCA orbital window.

| Root | TDA here / [4a] | sTDA, all MOs | sTDA, window | [4a] | sTD-DFT, all MOs | sTD-DFT, window | [4b] |
|---|---|---|---|---|---|---|---|
| Benzene ¹B1u | 5.529 / 5.53 | 5.470 | 5.516 | 5.52 | 5.464 | 5.503 | 5.51 |
| Benzene ¹B2u | 6.442 / 6.44 | 6.480 | 6.721 | 6.72 | 6.296 | 6.423 | 6.44 |
| Hexatriene ¹Bu | 5.222 / 5.22 | 5.100 | 5.272 | 5.25 | 4.708 | 4.803 | 4.83 |
| Octatetraene ¹Bu | 4.489 / 4.49 | 4.306 | 4.441 | 4.42 | 3.930 | 4.004 | 4.01 |
| Anthracene ¹B3u | 3.521 / 3.52 | 3.256 | 3.384 | 3.37 | 3.101 | 3.179 | 3.18 |
| Naphthalene, weak | 4.552 / 4.55 | 4.385 | 4.457 | 4.56 | | | |
| Naphthalene, bright | 4.674 / 4.67 | 4.484 | 4.630 | 4.62 | | | |
| Uracil, n→π* | 4.777 / 4.78 | 4.696 | 4.696 | 4.70 | | | |
| Acetamide, n→π* | 5.730 / 5.67 | 5.821 | 5.822 | 5.73 | | | |

With the window, 12 of 14 values agree within 0.03 eV. The weak naphthalene root is 0.10 eV too low, and we
do not know why. Our acetamide geometry is not that of the article, as TDA shows.
The porphyrin cases were not run.
For bimane with CAM-B3LYP we obtain 4.162 eV where the article prints 3.972 eV. Our geometry was not
verified against the article, so this 0.19 eV is unexplained.

ORCA evaluates the magnetic dipole about the coordinate origin, while
its electric origin is the center of mass. The comparison uses `origin=(0, 0, 0)`.
The default here is the center of mass, which shifts the length-gauge rotatory strengths.
The velocity gauge does not depend on it.

### Sulfur and phosphorus in the published tables

`python -m benchmarks.stda_literature` (optionally `--gpu`) recomputes the
lowest singlets of CH₂S and P₄. It contains the coordinates from our
TPSS-D3(BJ)/def2-TZVP geometry optimizations in ORCA 7.0.0. We used
`def2/J TightOpt VeryTightSCF DefGrid3` for optimization and PBE0/TZVP
for the spectra, with no RI or frozen core. We used the window below,
`PThresh 1e-4`, 8 eV for sTDA and 10 eV for sTD-DFT as above. Energies
are in eV. Use `--conventional` for the PySCF TDA control on the same
geometry and basis.

| Root | TDA PySCF / ORCA / [4a] | sTDA here / ORCA / [4a] | sTD-DFT here / ORCA / [4b] |
|---|---|---|---|
| CH₂S ¹A₂ | 2.2635 / 2.2634 / 2.26 | 2.0885 / 2.0885 / 2.09 | 2.0885 / 2.0885 / 2.09 |
| P₄ ¹T₁ | 5.2939 / 5.2940 / 5.29 | 5.3166 / 5.3162 / 5.31 | 5.3097 / 5.3099 / 5.31 |

The references are [4a, Table I, entries 2 and 7] and [4b, Table 2, entries
1 and 5]. For P₄ we compare the centroid of three spatial components.
Configuration selection can lift degeneracies [4a, §III]. Our CPU sTDA
values span 5.3158–5.3173 eV, so the centroid differs from the printed
5.31 eV by about 0.007 eV. No empirical adjustment was made.

### Orbital window

ORCA removes MOs before the selection. In all our outputs, with
$`a_x`$ of 0, 0.25, 0.38 and 1 and `EThresh` 10 and 1000, the printed cut-offs are

```math
w=2(1+0.8a_x)\,\texttt{EThresh}
```

above the HOMO and below the LUMO (the outermost spin channel for UKS). We read this
formula off the output and found no document that states it, so it is not
the default. `mo_window=2*(1+.8*ax)*ethresh` reproduces it.

The choice matters. With all orbitals, many rejected high configurations
add to the diagonal shift and lower bright singlets. The largest root changes are
0.26 eV (formamide, ωB97X, sTD-DFT), 0.17 eV (benzene) and 0.11 eV (anthracene). Triplets
change by at most 0.004 eV. With `PTLimit 18` in formamide both choices agree, because the
limit removes the same configurations. Use the ORCA window to compare with
published sTDA results. The articles [4a, 4b, 5] also remove MOs first, by a scaled orbital
gap, but give no formula. The [printed energies](#printed-energies) agree with the window and not with all orbitals.

## Range and limits

* RHF, UHF, RKS and UKS with spherical molecular AOs, in vacuum or with
  the explicit SCF solvent option above. [Scalar ECPs](M6_STDA_ECP.md)
  have separate gas-phase checks. ROHF, spin–orbit ECPs, X2C, MM charges,
  ghost atoms and periodic systems raise an error.
* No spin flip or frozen orbitals. The separate `stda_grad` driver supports
  conventional references in vacuum and with static or optical polarization.
* A and B are dense. Memory grows with the square of the number of
  selected configurations. `max_memory` (MB) checks estimated charge and
  dense matrix storage. `block_size` bounds both dimensions of each
  configuration-pair block, including perturbative selection. Its atom
  intermediates scale as the atom count times `block_size` squared.
* sTD-DFT requires a positive definite A − B and raises an error otherwise.
* Molecular checks beyond Ne cover Si, P, S, Cl, Se and Br. The full
  hardness table does not establish molecular accuracy for other elements.
  Double hybrids, ωB97, LC-BLYP and ωB97X-D3 roots against ORCA, and
  systems of more than 38 atoms remain untested.

The CPU and GPU agree within 1e-11 Eh for the matrix elements (PBE0 water and
UKS OH). For the 38-atom example of the ORCA manual (CAM-B3LYP/def2-SVP, 406 AOs,
255 configurations, 106 roots, test hardness) `analyze` took 0.9 s on
16 CPU threads and 0.13 s on one A100 after a first GPU call of 12 s. SCF excluded.

## References

1. ORCA 7.0 manual, [§5.7, TD-DFT and simplified modes](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
   and [§2.14, Implicit solvation](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html).
2. [User guide of the stda program](https://www.chemie.uni-bonn.de/grimme/de/software/stda/stda_manual.pdf/@@download/file/stda_manual.pdf), eqs. 3–7 and sec. 3.3.2.
3. [ADF documentation, excitation energies](https://www.scm.com/doc/ADF/Input/Excitation_energies.html), section on sTDA and sTDDFT.
4. (a) sTDA: S. Grimme, J. Chem. Phys. 138, 244104 (2013), [doi:10.1063/1.4811331](https://doi.org/10.1063/1.4811331).
   (b) sTD-DFT: C. Bannwarth, S. Grimme, Comput. Theor. Chem. 1040–1041, 45 (2014), [doi:10.1016/j.comptc.2014.02.023](https://doi.org/10.1016/j.comptc.2014.02.023).
   Its footnote 2 corrects earlier printed strengths: oscillator strengths by √2 and rotatory strengths by 2.
5. Range-separated hybrids: T. Risthaus, A. Hansen, S. Grimme, Phys. Chem. Chem. Phys. 16, 14408 (2014), [doi:10.1039/C3CP54517B](https://doi.org/10.1039/C3CP54517B), Table 1 and Eqs. (10) and (11).
6. Hardness: D. C. Ghosh, N. Islam, Int. J. Quantum Chem. 110, 1206 (2010), [doi:10.1002/qua.22202](https://doi.org/10.1002/qua.22202), eq. 4 and Tables I to IV.
   M. de Wergifosse and S. Grimme, J. Chem. Phys. 149, 024108 (2018), [doi:10.1063/1.5037665](https://doi.org/10.1063/1.5037665), cite it for the values used in sTD-DFT.
7. Radii: D. C. Ghosh, R. Biswas, Int. J. Mol. Sci. 3, 87 (2002), [doi:10.3390/i3020087](https://doi.org/10.3390/i3020087), Table 1. Its own hardness values (Table 3) are a different scale.
