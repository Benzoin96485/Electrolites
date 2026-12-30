# LED dispersion interaction densities and atomic energies

The `electrolites.adld` module evaluates two distinct real-space functions.

* `interaction_density(driver, xyz)` uses the occupied orbitals of a completed
  [DLPNO-CCSD LED](M2_LED.md) or HFLD calculation. This is the dispersion
  interaction density (DID).
* `density(d, xyz)` draws normalized Gaussians carrying the atomic energies of a
  `Decomposition`, including differences between calculations. It accepts
  `local(driver)`, `nonlocal_vv10(mf)` and [D3/D4](M3_ADLD.md) results.

Coordinates have shape `(n,3)` in bohr, energies are in Eh and densities in
Eh/bohr³. NumPy and CuPy points select the respective AO and density evaluators.
Fragment selection, orbital populations and pair bookkeeping run on the host.
The default `weak=True` reconstructs the driver's full LED dispersion before
any triples estimate. Use `weak=False` to reproduce the strong-pair selection
observed in the ORCA 7.0.0 plots and atomic tables below.

## Example

```python
from pyscf import gto, scf
from electrolites import adld
from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T

mol = gto.M(atom='He 0 0 0; He 0 0 2.1', basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
cc = DLPNO_CCSD_T(mf, pno='tight', fragments=[[0], [1]], led=True,
                  auxbasis='def2-svp-ri', triples=None)
cc.kernel()  # GPU correlation driver
d = adld.local(cc, population='loewdin', cutoff=.1, weak=False)
print(adld.table(d))
adld.write_cube(cc, 'did.cube', fragments=(0, 1), weak=False)
adld.write_cube(d, 'atomic.cube', alpha=.5)
```

For a host reference calculation run `python -m benchmarks.adld_did he2`.
Its `driver` function sets `solver.fragment_plan.led_requested = True`
before the solve. The low-level `local_solver` and `interaction_density_solver`
take the solver, strong excitations and the names of the weak terms. The
high-level driver APIs additionally check the weak ledger by fragment pair.
The scope here is spin-summed, all-electron molecular LED and HFLD.
No spin-resolved ADLD, exchange decomposition or extension of the EDA-NOCV
energy model is implied.

## Orbital and atomic partitions

[Altun, Neese and Bistoni, JCTC 15, 215 (2019)](https://doi.org/10.1021/acs.jctc.8b00915),
p. 218, eq. 13, starts from interfragment strong-pair LED energies. With
unit-normalized occupied spatial LMOs $u_i$ we evaluate

$$\Gamma_{XY}(\mathbf r)=\tfrac12\sum_{i\in X,j\in Y}
\epsilon_{ij}^{\rm disp}\bigl(|u_i(\mathbf r)|^2+|u_j(\mathbf r)|^2\bigr).$$

The occupied density of orbital $i$ is $N_i|u_i|^2$. Dividing that
density by $N_i$ gives the shape in this expression, even for a singly
occupied orbital. The paper writes the divisor explicitly. The ORCA AO
trace and the alternative normalization tests below resolve how to use it
with orthonormal coefficients. `fragments=(X,Y)` selects a zero-based
unordered fragment pair. Omitting it sums all interfragment contributions.

Eq. 14 motivates assigning interfragment weak correlation to dispersion.
The weak option also distributes those energies over the same two orbital
shapes. This extension uses the solver's weak ledger, including screened
semicanonical MP2, PNO losses and distant dipoles. Each directed short-range
entry is consumed once. Each distant pair is taken from $i<j$ once with the
spin factors already in the energy. The frozen-core, HF-excluded and HFLD
subsystem choices of the solver carry through. HFLD uses its fixed weak MP2
energies and only the residual strong-pair PNO loss. The weak-only case
needs no CC amplitudes. Distant rows stream from the screening tables.
There is no second dense LMO-pair matrix for DID. An atomic decomposition
does allocate its atom-by-atom output and atom-by-LMO projections.

[Regni, Baldinelli and Bistoni, ACS Cent. Sci. 11, 890 (2025)](https://doi.org/10.1021/acscentsci.5c00356),
pp. 891–892, divides pair energies equally between electrons and maps their
energies to atoms. The [Supporting Information](https://doi.org/10.1021/acscentsci.5c00356.s001),
S1, removes populations below 0.1 electron and then normalizes. We use
per-electron populations $\omega_{Ai}$ from squared symmetric Löwdin
coefficients or signed Mulliken products. `tails='fragment'` restricts
them to the parent fragment before the cutoff, a choice of this implementation.
`tails='molecule'` retains the other atoms as candidates. `cutoff=0` keeps
signed contributions. Removing an entire orbital raises an error.

For a pair with weight $\epsilon_{ij}$ the atomic energy of $A$ receives
$\epsilon_{ij}(\omega_{Ai}+\omega_{Aj})/2$. To also resolve partners we
store $\epsilon_{ij}(\omega_{Ai}\omega_{Bj}+\omega_{Aj}\omega_{Bi})/2$
in `shares[A,B]`. This outer-product convention recovers the published
atomic rule on summing over $B$. With fragment tails it recovers the
original interfragment dispersion on regrouping.

**Triples.** Altun eq. 15 keeps triples separate. DID excludes them.
For `local(..., triples='scaled')` we implement the atomwise estimate in
Regni SI S5. Give each occurrence of an occupied orbital one third of the
recorded spatial triplet energy, including repetitions. Screened T0,
retained T0 and any iterative correction enter separately. Only orbital
sums are stored. Let $t_A$ be their population projection, $c_A$ the
atomic CCSD pair correlation including intra- and interfragment weak
terms and $d_A$ the chosen dispersion. We use $d_A(1+t_A/c_A)$. The
correlation denominator uses the solver's pair energies and excludes
separately reported open-shell Fock singles. This convention and the
ratio direction are explicit because S5 discusses several possible
ratios. Undefined ratios with nonzero contributions are rejected.
An atom with zero contributions stays at zero. Scaling can make opposite
orientations unequal and changes the total. It has no claim to an exact
triples dispersion partition. The tests cover T0 and the arithmetic of
an iterative correction.

**Gaussian plots.** The Regni density is
$\rho(\mathbf r)=(\alpha/\pi)^{3/2}\sum_A E_A
e^{-\alpha|\mathbf r-\mathbf R_A|^2}$, with the article's typical
$\alpha=0.5$ interpreted here in bohr⁻². It integrates to the sum of
the atomic energies. `difference(whole, [other])` requires mapped atoms
of the same elements and compatible model parameters. Its plot centers
are those of `whole`. The derivation above uses the cited primary sources
and SI independently of the earlier Baldinelli et al. paper
[10.1021/acs.jctc.3c00977](https://doi.org/10.1021/acs.jctc.3c00977),
whose full text was unavailable for this audit.

## Independent ORCA checks

```sh
python -m benchmarks.adld_did --gpu
python -m benchmarks.adld_did --generate "$SCRATCH/did-new" --orca /path/to/orca
python -m benchmarks.adld_did --gpu --raw "$SCRATCH/did-new"
python -m benchmarks.adld_did --raw "$SCRATCH/did-new" he2 hfld water oh2
python -m benchmarks.adld_did --gpu --beta-core --raw "$SCRATCH/did-new" oh2 toh
python -m benchmarks.adld_did --gpu --qro-fock spin_blocks --raw "$SCRATCH/did-new" oh2 toh
python -m pytest -q tests/test_adld_did.py tests/test_adld_vv10.py
```

`--generate` needs a new directory and the ORCA runtime environment,
including `orca_plot` and `orca_2json` next to `orca`. The
[compact reference](../benchmarks/data/adld_did_orca7.json) contains
the full decks, property-file energies, AO diagnostics and 64 quantiles
of each cube's squared-density mass. Repeated quantiles retain their
multiplicities. The sample estimates relative $L^2$ error using the
weighted mean of squared pointwise relative errors. `--raw` computes
the full relative norm on all $60^3$ points. The numbers below use
full grids. The ORCA 7.0 manual, sections 5.38.6 and 5.38.9, describes `DoDIDplot` and
the atomic population switches. The ORCA 7.0.0 executable used menu
entries `1,15,y,4,60,12,13` for its default `ded21` cube. The manual's
older menu lists 10 for generation. Check the selected density in the
plot log because the cube header itself reads “Total electron density”.

All cases use def2-SVP, def2-SVP/C, conventional HF, Foster–Boys occupied
LMOs and a Boys particle localization started from SCDM here. `he2`,
`water` and `oh2` are CCSD with small cutoffs, including `TCutPairs 0`,
`TCutPNO 1e-14`, `TCutDO 0` and `TCutMKN 0`. `oh2` denotes H₂O·OH
(doublet). Its initial ORCA run stopped without converging after 50 CCSD
iterations. Raising only MDCI MaxIter to 140 gave convergence on iteration
59. `twater` and `toh` use the programs' respective TightPNO presets and
T0. `hfld` is the small-cutoff water dimer with pair-domain HFLD.
The two presets need not keep identical pair or PNO spaces.

| Case | ORCA strong (µEh) | ORCA weak (µEh) | Our strong − ORCA (µEh) | Max atomic error (µEh) | DID relative error from header | DID with reconstructed grid |
|---|---:|---:|---:|---:|---:|---:|
| he2 | −94.00557 | 0 | +0.000005 | 0.0000024 | 2.64e−5 | 1.28e−6 |
| water | −1136.81943 | 0 | −0.000019 | 0.000038 | 4.95e−5 | 1.21e−6 |
| oh2 | −947.27068 | 0 | +0.01028 | 0.00918 | 2.93e−3 | 3.02e−3 |
| twater | −1156.25555 | −19.43103 | +22.48 | 12.43 | 2.35e−2 | 2.35e−2 |
| toh | −992.46107 | −31.99565 | +61.12 | 31.47 | 6.09e−2 | 6.09e−2 |
| hfld | −994.34815 | 0 | −0.000629 | 0.000256 | 5.03e−5 | 1.30e−6 |

The atomic column is the larger maximum over both population schemes,
using strong pairs and enabling the scaled estimate only for the T0
decks. The reconstructed grid uses the input coordinates, the observed
7 bohr margin and 59 intervals. The script first checks that its origin
and steps reproduce every header entry within 5.1e−7 bohr. Using the ORCA
orbitals and its own diagonal weights on this grid reproduces every cube
to relative error below 1.4e−6.

* The exported AO matrix $D$ for `ded21` satisfies
  $|\mathrm{Tr}(SD)-E_{\rm strong}^{\rm disp}|<7\times10^{-18}$ Eh
  on all six inputs. Off-diagonal elements of $C_{\rm loc}^T S D S C_{\rm loc}$
  are below 1.2e−18 Eh. Dividing unit-normalized orbital shapes again by
  occupation gives relative errors 0.5000 for water and 0.4861 for `oh2`.
  Halving only the SOMO gives 0.0411 on `oh2`.
* Independent CCSD reruns of `twater` and `toh` removing only `(T)`
  gave identical DID cubes, byte for byte. The atomic values changed.
  Using the two sets of ORCA atomic correlation energies in the ratio
  above predicts the CCSD(T) atomic dispersion to 5.5e−20 Eh for both
  charge schemes. Weak energies remain outside the observed `ded21` trace.
  Including our weak terms reduces the numerical DID differences to 0.0209
  and 0.0277 on the two TightPNO inputs by partial cancellation.
* The host reference uses CPUDLPNO and CPUUDLPNO with minimum-checked
  Boys localization. We blocked imports of CuPy and GPU4PySCF during
  the four small-cutoff runs. Those runs and the independent A100
  CC/HFLD results differ in strong energy by at most 1.27e−11 Eh. For the same
  orbitals the NumPy and CuPy DIDs differ by at most 5.5e−19 Eh/bohr³
  across the six full cubes. Level-3 PySCF quadrature recovers strong
  and full dispersion within 4.6e−10 Eh.
* Separate host tests force dipole, screened MP2 and fixed HFLD weak
  paths for He₂ and He·OH. On A100 these three choices for He·OH
  give −45.8251, −50.7626 and −55.0971 µEh. For He₃ with one weak
  pair the strong and weak sums are −194.1868 and −80.2782 µEh.
  Regrouping the atomic contributions recovers every corresponding
  HFLD fragment entry within 2e−20 Eh in these runs. Synthetic checks
  cover reversed fragment order, subsystem exclusions and a three-fragment sum.

### Frozen core control on H₂O·OH

[The projection script](../benchmarks/adld_did_orbitals.py) reads
the ORCA UHF, QRO and localized orbitals. It reconstructs each spin
Fock matrix in the exported QRO basis as $B_\sigma\epsilon_\sigma
B_\sigma^T$, with $B_\sigma=C_{\rm QRO}^T S C_\sigma$. The observed
Frobenius norms of off-diagonal elements in Eh are

| QRO block | α Fock | β Fock | Average |
|---|---:|---:|---:|
| Doubly occupied | 8.89e−2 | 6.29e−11 | 4.45e−2 |
| Virtual | 1.42e−10 | 1.70e−1 | 8.51e−2 |

The diagonal entries from β in the doubly occupied block and α in the
virtual block also reproduce the exported QRO energies to 3.17e−11 and
2.78e−11 Eh, respectively. Spin averaging instead gives maximum errors
of 0.07636 and 0.07611 Eh. Both calculations on this geometry give the
same values. A single SOMO cannot test the order of multiple SOMOs.

In `oh2` the default spin-average QRO choice gives a 9.72e−4 Frobenius
overlap between our active LMOs and ORCA's frozen core. The overlap with
the virtual block is only 1.15e−8. Holding our pair weights fixed while
substituting aligned ORCA orbitals lowers the reconstructed-grid error
from 3.02e−3 to 3.54e−5. This suggests the core/valence boundary is
important even at nearly matched total energies.

**Independent prediction.** The `--beta-core` control diagonalizes only
the UHF β Fock operator in our doubly occupied QRO space before freezing
the two oxygen 1s orbitals. It reruns the correlated calculation without
using any ORCA orbitals. The occupied determinant is invariant. The
cross overlap falls to 7.24e−10 and the error to 3.67e−5. The strong
energy difference becomes +1.89e−8 Eh. For `toh` the error stays at
0.0615. Thus this control isolates one effect in the small-cutoff case
and leaves the TightPNO differences unresolved. The test is specific
to these inputs and makes no change to the library's QRO defaults.

**Solver control.** The public [spin-block QRO](HFLD_QRO.md) choice
diagonalizes the virtual α Fock block as well. On the A100 the 216,000
points give relative errors of 3.6714e−5 and 0.061535 for `oh2` and
`toh` using full-precision positions. On `oh2` the frozen overlap is
7.24e−10 and the strong shift +1.895e−8 Eh. Evaluating the rounded
cube coordinates instead gives 1.0552e−4. Keep the spatial grids fixed
when comparing conventions. The command-line switch exercises both
the CC and HFLD solvers. The separate `--beta-core` experiment only
changes the open-shell CC controls.

## VV10 on atom-centred grids

The ORCA 7.0 manual, section 5.40.2, pp. 1296–1297, eqs. 5.229–5.231,
partitions the nonlocal double integral by generating atom. For points
$i$ of atom $A$ and $j$ of atom $B$ with $q_i=w_in_i$,

$$\mathrm{shares}_{AB}=\tfrac12\sum_{i\in A,j\in B} q_i q_j \Phi_{ij},
\quad \Phi_{ij}=\frac{-3}{2g_i g_j(g_i+g_j)},
\quad g_i=\omega_i r_{ij}^2+\kappa_i.$$

[Vydrov and Van Voorhis, JCP 133, 244103 (2010)](https://doi.org/10.1063/1.3521275),
[open manuscript](https://arxiv.org/pdf/1009.1421), pp. 1–2,
eqs. 1–6, 9, 11 and 13 give the ingredients in atomic units,

$$\omega_i^2=C|\nabla n_i/n_i|^4+4\pi n_i/3,
\qquad \kappa_i=\tfrac32 b\pi(n_i/(9\pi))^{1/6},
\qquad \beta=(3/b^2)^{3/4}/32.$$

The diagonal entries include intra-atomic terms. `d.energy` is the
sum of the nonlocal shares. `d.constant` is the local $\beta N$ term
using the integrated charge on the same screened grid. Compare
`d.energy + d.constant` to the functional's full VV10 correction.
The constant travels separately through `difference`. The PBE values
$(b,C)=(6.4,0.0093)$ follow manual section 3.4.2 and table 3.22.

```python
from pyscf import dft, gto
from electrolites import adld

mol = gto.M(atom='O 0 0 0; H 0 0 .96; H .93 0 -.24', basis='def2-svp', verbose=0)
pbe = dft.RKS(mol, xc='pbe').run()
post = adld.nonlocal_vv10(pbe, params=(6.4, .0093))
sc = dft.RKS(mol, xc='wb97m-v').run()
d = adld.decompose(sc, model='nl')
print(d.energy, d.constant, d.atoms)
```

`nonlocal_vv10` uses the converged mean-field density or an explicit
real, symmetric AO density, summing two spin blocks when present. It
uses `mf.nlcgrids` or the supplied `grids`. The grid must carry aligned
`coords`, `weights` and generating `atm_idx` labels. A fresh standard
grid is built on a copy when needed. Never reorder the three arrays
independently. Zero-weight padding is ignored. The backend follows the
grid, with CPU `libdft` or a CuPy reduction over one generating atom at
a time. This avoids storing a dense point-pair matrix. The density cutoffs
match PySCF 2.13.0 (1e−8) and GPU4PySCF 1.8.1 (1e−10, weight magnitude
above 1e−14). Only the final atomic matrix and small metadata return to
the host for a GPU grid. `decompose(mf)` keeps D3/D4 priority if both
models are enabled.

**Controls.** Independent RKS and UKS double sums on grids generated
atom by atom agree with all CPU shares to 1e−12 Eh. Tests also compare
full RKS and UKS VV10 energies to native numerical integration within
1e−11 Eh on CPU and 1e−10 Eh on A100, and each device share against
CPU on identical points within 1e−9 Eh. The A100 comparison below uses
post-SCF PBE/def2-SVP, a common converged PBE density per molecule
and level-3 PySCF nonlocal grids. Run
`python -m benchmarks.adld_vv10 --gpu --level 3`. For each choice the
total nonlocal energy differs from ORCA by at most 1.05e−7 Eh on the
water dimer and 4.90e−7 Eh on the methane dimer.

| Cell weights | Water maximum atomic difference (Eh) | Methane maximum atomic difference (Eh) |
|---|---:|---:|
| Treutler–Ahlrichs radii | 3.65e−4 | 9.72e−4 |
| Becke without radius adjustment | 6.96e−5 | 1.59e−4 |
| Stratmann without radius adjustment | 6.15e−5 | 1.46e−4 |

[ORCA reference data](../benchmarks/data/adld_vv10_orca7.json) use the
[water and methane geometries](../benchmarks/data/adld_orca7.json).
Fresh `NL` and `SCNL` calculations reproduced all printed atomic
values from the earlier controls. Comparing the default `SCNL` data
with the archived unpruned grid gives shifts up to 1.03e−5 and 6.36e−5 Eh,
respectively. The ORCA 7.0.0 output names `OptM3 with GC (2021)` and
`mBecke (2022)`. [Helmich-Paris et al., JCP 155, 104109 (2021)](https://doi.org/10.1063/5.0058766),
section II.F.1, p. 104109-6, discusses Becke partitioning, Treutler–Ahlrichs
M3 radial mapping and Lebedev pruning. We found no specification of the
later mBecke cell formula in that source or the manual. These are
grid-sensitivity comparisons. Exact mBecke weights and agreement of
the individual ORCA atomic assignments remain open.
