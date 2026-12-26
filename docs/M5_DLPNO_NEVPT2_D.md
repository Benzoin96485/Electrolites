# Class D dipole screening and mass-origin controls

The [local PC-NEVPT2 solver](M5_DLPNO_NEVPT2.md) retains every D hole
by default, including with `preset="NormalPNO"`. This choice avoids a
measurable dependence of the ORCA 7.0.0 D estimate on nuclear masses at
fixed geometry. An optional neutral transition-density model provides
an independent approximation. Its cutoff and energy have no exact
ORCA mapping. A separate result below concerns a four-atom ORCA failure
in H.

## Reproduction

Run the following from the repository root with Electrolites on the
Python path. The first two commands exercise the small systems. The
last three run the same cutoff sweeps for 3–26 waters. The memory
option sets the PySCF budget in MB. Allow additional process memory.

```sh
python benchmarks/dlpno_nevpt2_origins.py
python benchmarks/dlpno_nevpt2_d_screen.py
python benchmarks/dlpno_nevpt2_d_screen.py --suite water --memory 8500
python benchmarks/dlpno_nevpt2_d_screen.py --suite sizes --memory 8500
python benchmarks/dlpno_nevpt2_d_screen.py --suite water81 --memory 8500
```

The [origins benchmark](../benchmarks/dlpno_nevpt2_origins.py) reads
[58 archived calculations](../benchmarks/data/dlpno_nevpt2_origins_orca7.npz).
The archive contains scalar records and one occupied coefficient matrix
per geometry. All six canonical FIC references use CASSCF(2,2) singlet
CH₂, def2-SVP, conventional RIJK and def2/JK. C and O 1s orbitals are
frozen. Both active orbitals have more than 0.95 population on CH₂.
The largest absolute deviation of a recomputed canonical RI-FIC class
or correlation energy from the corresponding printout is
$1.42\times10^{-11}$ Eh or less.

To regenerate the data, put ORCA 7.0.0 and `orca_2mkl` on PATH, choose
a new directory in scratch and run

```sh
python benchmarks/dlpno_nevpt2_origins.py --run-orca "$SCRATCH/origins-new"
```

Each case gets a new directory. The script expects 53 successful jobs
and five specific failures in H. It checks the geometry input, requested
masses, program version, basis settings, convergence, orbital subspaces,
thresholds and reported class totals when available. It writes
`origins.npz` in the new directory. `--extract` on the existing directory
repeats extraction and all numerical checks without running ORCA again.
The [cutoff sweep](../benchmarks/dlpno_nevpt2_d_screen.py) uses the
separate [water archives](M5_DLPNO_NEVPT2_H.md).

## What changes in ORCA at fixed nuclei

`x7.0` and `y7.0` have one water at a C–O distance of 7 Å along the
indicated axis. `He-x5.5` replaces the water by He at 5.5 Å. A mass
scan adds `M=value` to just one atomic coordinate line. For example,
`M=13.003355` changes the carbon isotope. Extreme values such as 100 u
are deliberate numerical probes. Each job recomputes the electronic
reference. The CASSCF energy is unchanged at printed precision, and
the singular values of overlaps with the frozen, correlated inactive
and active reference subspaces differ from unity by at most
$8.50\times10^{-11}$ across successful jobs. No vibrational or
finite-nuclear-mass correction was requested.

For `x7.0` the reference energy is −114.81287811198 Eh. The screened
counts are fixed at four for A and one for D. The printed corrections
are in μEh and the final correlation energies are in Eh.

| Mass change (u) | A correction | D correction | Correlation energy |
|---|---:|---:|---:|
| None | −0.000388 | −0.077958 | −0.295187083037 |
| C 13.003355 | −0.000381 | −0.064279 | −0.295187069351 |
| C 24 | −0.000331 | −0.003378 | −0.295187008400 |
| C 100 | −0.000246 | −0.129944 | −0.295187134881 |
| O 17.99916 | −0.000398 | −0.101154 | −0.295187106243 |
| O 100 | −0.000518 | −0.578205 | −0.295187583415 |

For all three geometries B, C, E, F, G, H and the retained D energy
stay fixed to $2\times10^{-12}$ Eh as masses vary. In `x7.0` separate
changes to `TCutDOij 0`, `TCutMKN 0`, `TCutPNO 0` and `TCutDO 1e-4`
leave both the reported D count and correction unchanged. `TCutDO 1e-5`
and `TCutDO 0` restore explicit D. These observations isolate a mass
dependence of the screened electronic approximation. At fixed nuclear
charges and positions the nonrelativistic clamped-nuclei electronic
Hamiltonian has no such parameter. The effect in these examples is small,
even for exaggerated mass changes. This evidence does not identify an
internal implementation error or establish its size on other systems.
The existing A compatibility estimate also uses a mass origin. The
origin independence derived below applies to the optional D model alone.

## Which virtual domain explains the response

[Guo, Sivalingam, Valeev and Neese (2016)](https://doi.org/10.1063/1.4942769)
include D among the six prescreened spaces. Equations (24)–(26) illustrate
the direct-only SC estimate, dipole bound and oriented correction using
class E. We use these ideas to test two domain hypotheses for D.
The following origin response and the independent neutral estimator are
our derivations. The E example alone does not prescribe the additive
source or exact screen for D.

Fix all masses except $m$. Let $M$ and $C$ denote the total mass and
center of the remaining atoms. The origin moves as $C+xu$, with
$u=(r_m-C)/|r_m-C|$ and $x=m|r_m-C|/(m+M)$ in bohr. In orthonormal
orbitals the active moments obey
$d_{tv}(x)=d_{tv}(0)-x\delta_{tv}u$.
The transition dipole $d_{ia}$ and differences between orbital centers
are invariant. For $T(R)=(I-3\hat R\hat R^T)/|R|^3$, a direct dipole
estimate of $(ia|tv)$ has derivative

```math
K'_{tva}=-\delta_{tv}\,d_{ia}^T T(c_i-c_t)u .
```

Apply the normalized D channel map $P$ from the electronic reference to
$(K',0)$, with zero in the exchange slot, obtaining $B'_{ira}$. The
coefficient of $x^2$ in the magnitude of the uncoupled partially
contracted (PC) response is

```math
\kappa=\sum_{i,a,r}\frac{(B'_{ira})^2}{\omega_r+\epsilon_a-F_{ii}} .
```

It is independent of any constant additive source. The strongly
contracted (SC) quotient need not be quadratic. We fit an empirical
quadratic to the printed magnitude and compare its leading coefficient
with this PC prediction. The benchmark also prints the SC energy of
the derivative alone. That quantity is only a diagnostic.

Each $i$ is selected by independent [dense retained-space enumeration](M5_DLPNO_NEVPT2_H.md)
at the reported number of missing D holes. In the local orbital ordering
`x7.0` omits 2, `y7.0` omits 0, 2, 4 and 5 and `He-x5.5` omits 0.
For the response we compare semicanonical PAOs of the active union
$M_A$ with those of each inactive hole $M_i$. Both use the same
thresholds. The coefficients are in Eh/bohr².

| Geometry | Varied atom | Points | ORCA fit | Active domain | Hole domain |
|---|---|---:|---:|---:|---:|
| x7.0 | C | 7 | 1.353126e−8 | 1.353266e−8 | 1.760698e−6 |
| x7.0 | O | 7 | 1.327988e−8 | 1.327982e−8 | 1.767932e−6 |
| y7.0 | C | 7 | 9.064159e−12 | 9.124149e−12 | 5.015552e−6 |
| y7.0 | O | 7 | 8.961191e−12 | 9.058548e−12 | 5.003784e−6 |
| He-x5.5 | C | 7 | 8.816702e−12 | 8.883037e−12 | 2.375350e−6 |
| He-x5.5 | He | 6 | 8.760299e−12 | 8.747380e−12 | 2.360875e−6 |

The largest pointwise fit residual is $2.25\times10^{-11}$ Eh on
`x7.0` and below $4\times10^{-13}$ Eh on the other two systems. The
active-domain prediction agrees within 1.1% in all six scans. The
hole-domain prediction exceeds the measured response by at least a
factor of 130. This favors the active PAO domain for the mass-dependent
part. It still leaves the constant part undetermined.

For example, using the active-domain oriented direct dipoles plus the
ordinary inactive one-body term $\delta_{tv}h^\mathrm{in}_{ia}/N$ and
zero exchange gives SC corrections of −4.996421, −0.005290 and
−0.001995 μEh, respectively. The ORCA corrections at natural masses are
−0.077958, −0.011441 and −0.010989 μEh. The benchmark evaluates this
failed hypothesis explicitly. Matching the curvature alone cannot
justify a compatibility switch.

## Optional neutral D model

For an existing restricted PySCF CASCI or CASSCF reference `mc` and a
chosen frozen count `nf`, compare

```python
from electrolites.dlpno_nevpt2 import dlpno_nevpt2

opts = dict(nfrozen=nf, preset="NormalPNO")
full = dlpno_nevpt2(mc, **opts)
trial = dlpno_nevpt2(mc, **opts, t_cut_d=1e-7)
print(trial.e_class["D"] - full.e_class["D"])
print(trial.d_model_bounds, trial.multipole_skipped["D"])
```

The [estimator](../electrolites/_nevpt2_d_screen.py) separates a
neutral density fluctuation from the full Fock matrix before applying
a multipole expansion. Let $\gamma$ be the spin-summed active density
of trace $N$. Define $J^\gamma_{ia}=\sum_{tv}\gamma_{tv}(ia|tv)$,
$K^\gamma_{ia}=\sum_{tv}\gamma_{tv}(it|va)$ and
$F_{ia}=h^\mathrm{in}_{ia}+J^\gamma_{ia}-K^\gamma_{ia}/2$.
The exact direct slot admits the identity

```math
(ia|tv)+\delta_{tv} h^\mathrm{in}_{ia}/N =
(ia|tv)-\delta_{tv}J^\gamma_{ia}/N+
\delta_{tv}(F_{ia}+K^\gamma_{ia}/2)/N .
```

The first two terms on the right describe a neutral active fluctuation.
The long-range approximation drops the last exchange contribution
and the exchange slot $(it|va)$. It retains the full $F_{ia}$,
including its value on an unrelaxed CASCI reference. With
$C_A=\sum_{tv}\gamma_{tv}d_{tv}/N$ and
$d^0_{tv}=d_{tv}-\delta_{tv} C_A$, both $d^0$ and $c_i-C_A$ are
invariant to the dipole origin. The single center and active density
also avoid choosing a particular rotation among the active orbitals.

Let $P_d$ be the direct columns of $P$. Define $M=P_d d^0$,
$b=P_d\delta/N$, $z_a=T(c_i-C_A)d_{ia}$, $f_a=F_{ia}$ and
$x_a=Mz_a+bf_a$. For each virtual in the hole's own semicanonical
PAO domain let $D_a$ be diagonal with
$(D_a)_{rr}=\omega_r+\epsilon_a-F_{ii}$. The oriented SC estimate is

```math
E_i^\mathrm{dip}=-\sum_a\frac{(x_a^T x_a)^2}{x_a^T D_a x_a}.
```

A zero source contributes zero. For positive denominators,
Cauchy–Schwarz bounds the magnitude of each quotient by
$x_a^T D_a^{-1}x_a$. The dipole tensor has spectral norm $2/R^3$.
With $q_a=2|d_{ia}|/|c_i-C_A|^3$, expanding the quadratic form and
bounding the quadratic and cross terms separately gives

```math
|E_i^\mathrm{dip}|\le
\sum_a \left[
q_a^2\lambda_{\max}(M^T D_a^{-1}M)
+2 q_a |f_a|\,\|M^T D_a^{-1} b\|
+f_a^2 b^T D_a^{-1} b
\right].
```

**The bound is on the dipole model alone.** Exchange, higher multipoles,
domain errors and the change in inter-hole coupling are outside it.
The cutoff sweep therefore compares energies with an explicit D solve.

- Both `t_cut_d` (Eh, default zero) and `t_cut_doij` must be positive.
  A hole must have $(\sum_t \mathrm{DOI}_{it}^2)^{1/2}$ below
  `t_cut_doij`. `NormalPNO` sets this second threshold to $10^{-5}$.
- The model requires a separation of at least one bohr, a nonempty
  virtual domain and positive denominators. `d_model_bounds` stores
  the resulting bounds for eligible holes keyed by `(i,)`.
- A bound strictly below `t_cut_d` removes the hole from the D equations.
  The oriented estimate is recorded in `multipole_skipped["D"]` and
  added once in `dipole_tail["D"]`. It never receives a second
  `t_cut_sc` or PNO correction. Other classes keep their own criteria.
  The one-hole integral build can be skipped when A and G also discard
  the hole. Diagonal H remains a separate calculation.
- `t_cut_d=0` or `t_cut_doij=0` disables this approximation. Existing
  post-integral SC and PNO controls still apply.

For `t_cut_d=1e-6` the following results use `NormalPNO`. The two
energy columns are in μEh. The final column includes the correction
and measures the change relative to solving every D hole in the same
local approximation.

| Geometry | Omitted D holes | Dipole correction | Change in D |
|---|---:|---:|---:|
| x7.0 | 3 | −0.476129 | +0.127555 |
| x8.0 | 4 | −0.375681 | +0.059481 |
| x9.5 | 4 | −0.134062 | +0.019410 |
| y7.0 | 4 | −0.176997 | +0.007750 |
| 3 waters | 0 | 0 | 0 |
| 8 waters | 7 | −0.601902 | +0.076745 |
| 12 waters | 17 | −1.011690 | +0.112833 |
| 16 waters | 28 | −1.673409 | +0.176631 |
| 23 waters | 51 | −2.279404 | +0.231868 |
| 24 waters | 55 | −2.386829 | +0.243154 |
| 26 waters | 63 | −2.556093 | +0.253272 |

For 26 waters (81 atoms, 106 correlated inactive holes), tightening
the cutoff to $10^{-7}$ Eh leaves ten omissions, a correction of
−0.166807 μEh and a change of +0.014856 μEh. Explicit D gives
−0.004658863136 Eh. The canonical RI-FIC value is −0.004659530410 Eh
and the default ORCA local value with 78 omissions is −0.004660840664 Eh.
Explicit D is closer to RI-FIC in this example than either cutoff.

The benchmark checks nesting as the cutoff changes and compares every
other class with the default to $10^{-9}$ Eh. Through eight waters it
also checks the retained D energy using a separately assembled and
diagonalized matrix to $10^{-10}$ Eh. The
[tests](../tests/test_dlpno_nevpt2_d_screen.py) cover the model bound,
active rotations, translations, axis changes, degenerate channels,
mass changes, double counting and host/device channel agreement.
No general accuracy or wall-time guarantee follows from these cases.

## Four atoms and an isolated H hole

The same data include a distinct ORCA 7.0.0 failure. Use this input in
a new directory (`He-z7.0-Default`).

```text
! def2-SVP def2/JK conv RIJK TightSCF FrozenCore Bohrs
%maxcore 2000
%casscf
 nel 2
 norb 2
 mult 1
 nroots 1
 MaxIter 100
 PTMethod DLPNO_NEVPT2
 PTSettings
  LMP2TolE 1e-11
  LMP2TolR 1e-10
  MaxIter 100
 end
end
* xyz 0 1
 C 0.000000000000 0.000000000000 0.000000000000
 H 0.000000000000 1.946417908302 -1.001554846019
 H 0.000000000000 -1.870828863319 -1.058246629756
 He 0.000000000000 0.000000000000 13.228082871955
*
```

**Observed.** There are three correlated inactive orbitals and six
packed H pairs. CASSCF converges at −41.707145176813 Eh. ORCA reports
two skipped pairs and a correction of −0.244528 μEh. After local RI
regeneration in H the program stops at `qcdomain.cpp, line 1972` with
`No columns have been set to construct intermediate matrix.` The same
diagnostic occurs when adding any one of `TCutDOij 1e-5`, `TCutDO 0`,
`TCutPNO 0` or `TCutMKN 0` under `PTSettings`.

**Controls.** `TCutDOij 0` restores all six pairs. ORCA then gives
−0.078817634111 Eh for H, within $2.4\times10^{-12}$ Eh of the local
unscreened-pair result. Canonical RI-FIC gives −0.078817638871 Eh.
At the same distance along $x$ ORCA skips no H pair. Along the
$(1,1,1)$ direction it skips one. Both jobs finish and their H
energies agree with the local result to $10^{-10}$ Eh.

**Inference.** The independent local selection at the failing geometry
discards $(0,1)$ and $(0,2)$ with a combined correction of
−0.244527529 μEh. The He hole has only its diagonal left. The local solver
retains this diagonal and gives −0.078817627994 Eh for H. The pair count,
correction and recovery on restoring the pairs suggest a missing
intermediate for an isolated hole. The printed ORCA diagnostics do
not specify the skipped pair identities or the internal cause. The
local screened energy has no successful ORCA counterpart on this input.
