# TDA Hessians with a point solute potential in LR-C-PCM

[tda_hessian](../electrolites/tda_hessian.py) differentiates the total
energy of an isolated CIS or TDA root, including the solvated ground
state. The [point driver](M3_TD_POINT_POTENTIAL.md) evaluates the solute
potential at each surface center. The surface charges still interact
through the Gaussian C-PCM matrix. Ordinary `mf.PCM()` uses the
[Gaussian solute integrals](M3_TDA_CPCM.md) throughout.

## Example

```python
from pyscf import gto, scf
from electrolites import td_point_potential, tda_hessian

mol = gto.M(atom='O 0 0 0; H .1 .75 .52; H 0 -.78 .6',
            basis='def2-svp', verbose=0)
gas = scf.RHF(mol)
mf = td_point_potential.attach(gas, eps=80.151, lebedev_order=17,
                               width_table='jpcb2005', switch_cutoff=1.e-7)
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
assert mf.converged
td = mf.TDA(equilibrium_solvation=False)
td.with_solvent.eps = 1.3328**2
td.with_solvent.build()
td.run(singlet=True, nstates=4, conv_tol=1.e-9, lindep=1.e-16, max_cycle=200)
assert all(td.converged)
r = tda_hessian.analyze(td, state=1)
print(r['energy'], r['gradient'][0, 1], r['hessian'][0, 0, 1, 1])
print(r['cpcm'])
```

On PySCF 2.13.0 this gives −75.6063849300 Eh, 0.0168620162 Eh/bohr
and 0.2168688116 Eh/bohr². The distorted geometry is a derivative
check. For frequencies, optimize the selected state first.

* The one-based state index counts within the chosen spin sector.
  Set `singlet=False` before solving for a triplet. For equilibrium
  response use `mf.TDA(equilibrium_solvation=True)` and omit both
  lines changing the TD dielectric. Rebuild and reconverge after
  changing the SCF field or cavity.
* `tda_hessian.kernel(td, state)` returns the total Hessian in
  `(atom, atom, xyz, xyz)` order. `gradient` gives the first derivative.
  `analyze` returns both as NumPy arrays with response residuals,
  the same-spin separation, workspace estimate and a `cpcm` dictionary.
  The latter includes `solute_potential='point'`, the two dielectrics,
  the surface scheme and the [width and cutoff](M3_CPCM_WIDTHS.md).
  The example selects the earlier Gregersen–York table and a final
  exposure cutoff. Omitting both options uses the later table and
  the native screening threshold of the selected backend.
* To use GPU4PySCF, call `gas.to_gpu()` and pass that object to
  `attach` before solving. On GPU4PySCF 1.8.1 we used `lindep=1.e-22`
  in the TDA call. The [GPU requirements](M3_TDA_HESSIAN_GPU.md)
  apply. The native solvent `Hessian` and gradient methods remain
  guarded because they use Gaussian widths for solute integrals.
* Use conventional closed-shell RHF or RKS, point nuclei, fixed radii,
  a real spherical all-electron basis and a complete TDA space. The
  [reference and XC requirements](M3_TDA_HESSIAN.md#scope-and-dependencies)
  include fourth XC derivatives for general RKS. The first-derivative
  scope is broader. Full X/Y response, unrestricted roots, frozen
  orbitals, frozen fields, state-specific solvation and derivatives of
  screening decisions are outside the Hessian implementation.

## Integral and response derivatives

For surface site $i$ with parent $p(i)$ write $r=R_A-s_i$ and
$u_{Ai}=u_A-u_{p(i)}$ for a Cartesian direction $u$. The fixed-radius
site moves rigidly with its parent. For the nuclear term $Z_A/|r|$ the
gradient and curvature in this relative coordinate are

$$
 -Z_A r/|r|^3,\qquad
 H_{Ai}= Z_A\left(3rr^T/|r|^5-I/|r|^3\right).
$$

Its contribution to the second potential variation is
$u_{Ai}^T H_{Ai} v_{Ai}$. This vanishes for a nucleus and its own
sites. The [field implementation](../electrolites/_tda_cpcm.py)
evaluates both tensors directly in NumPy or CuPy. For an AO pair,
differentiate $B_{i,\mu\nu}=-\langle\mu\mid |x-s_i|^{-1}\mid\nu\rangle$
on the bra twice and on the bra and ket once each. Symmetry supplies
the other two terms after contraction with symmetric densities.
Expressing both AO centers relative to the site includes the
center–site and site–site derivatives by translation. The CPU uses
the libcint auxiliary point limit (exponent $10^{16}$) in every
parent block. The GPU uses `charge_exponents=None` in both second
derivative kernels and contracts charges directly. The GPU4PySCF
zero-order AO map still passes through pinned host memory.

The [stationary response](M3_TDA_CPCM.md#solvent-contribution-to-the-stationary-functional)
uses three potential rows $V=(V_N+BD,BR,BP)$ for ground density $D$,
relaxed difference $R$ and symmetrized transition $P$. For dielectric
factor $f=1-1/\epsilon$, the static entries are
$W_{00}=W_{0R}=W_{R0}=-f_s$. A singlet adds $W_{PP}=-4 f_t$
at the transition dielectric. All other entries vanish. With
$q=VK^{-1}$, $Q=Wq$ and $Y_u=V_u-qK_u$ its solvent term is

$$
 L_{uv}=Q:(V_{uv}-\tfrac12 qK_{uv})+Y_u:(W Y_v K^{-1}).
$$

Both $K$ derivatives retain the Gaussian pair interactions and the
SWIG or ISWIG switching derivatives. $V_u$ includes orbital tangents
and $V_{uv}$ includes the mixed AO–density and bilinear orbital
terms. The static reaction kernel enters the orbital adjoint and
CP-SCF equations. The singlet transition factor enters both the
stationary curvature and the projected CP-TDA source. The latter
includes the differentiated charges $Y_uK^{-1}$. For a restricted
triplet the transition row has zero weight and static relaxation
remains active. This follows the transition-density coupling of
[Herbert, Eqs. 5.23–5.26](https://arxiv.org/pdf/2203.06846#page=47).
The derivatives use the same stationary model as the
[gradient](M3_TD_CPCM.md) and require no displaced calculations.

## Independent derivative checks

The [CPU tests](../tests/test_tda_point_hessian.py) separate the
integral and response terms. One test holds random AO densities and
charges fixed, moves each site with its parent and evaluates an
independent `int1e_rinv` integral for every site. A second test moves the
AO coefficient frame along an arbitrary linear tangent and rebuilds
the screened cavity. It assembles the Gaussian pair matrix from
`erf`, obtains the electronic map from `int1e_grids` and solves directly.
The checks cover the stationary solvent curvature, fixed-density
CP-SCF source and transition source. The [GPU tests](../tests/test_tda_point_hessian_gpu.py)
also check the kernels' point arguments and exercise native iterative
TDA roots. A CPU control with artificial radii buries both hydrogen
atoms and changes the index of the only exposed atom. A translation
and a quarter turn preserving the angular grid give the correspondingly
permuted and rotated Hessian. With both dielectrics set to one, the Hessian recovers
vacuum. At a fixed static dielectric a change in the transition
dielectric affects the singlet and leaves the triplet invariant.

For the [benchmark](../benchmarks/tda_point_hessian.py), each sign of
each step gets a new cavity, converged SCF and TDA solution, and a fresh
analytic gradient. By default the benchmark diagonalizes the full
solvated TDA action. It compares the reference determinant expansion
with the four displaced roots using cross-geometry AO overlaps and
stops on a changed root index, overlap below 0.95 or changed surface
membership. The last check compares each atom's retained angular
directions, including swaps that preserve the total count. The JSON
records include all displaced energies, gradients and overlaps.

For step $h$ and direction $d$, compare the gradient difference
$D(h)=[g(R+hd)-g(R-hd)]/(2h)$ to the analytic $Hd$.
The two steps are 0.001 and 0.0005 bohr unless indicated. Each error
array contains the two central estimates' maximum absolute errors
and the error after extrapolating $(4D(h/2)-D(h))/3$. Energy slopes
check $g^Td$ independently. `--fd full` tests the entire Cartesian
matrix and `--fd direction` uses a normalized random vector.
`--fd energy` skips displaced gradients and additionally evaluates
energies along every sum of two coordinate vectors. Subtracting the
two diagonal curvatures and dividing by two gives the mixed entry.

### Cartesian matrices

The first two CPU rows below include the four RHF roots S₁ optical,
S₂ equilibrium and T₁ in both regimes. The STO-3G CPU set also includes
PBE0 S₁ optical and T₁ equilibrium at level 0 without density pruning.
The GPU and energy-only pairs use RHF S₁ optical and T₁ equilibrium.
STO-3G uses ISWIG order 11 with native screening and widths (120 sites).
The def2-SVP cases use the ISWIG order 17 settings in the example
(238 sites). Units are Eh/bohr². Each row takes the worst entry across
all nine columns and all cases in the row.

| Backend, basis, source | Displacements | First step | Half step | Extrapolated |
|---|---:|---:|---:|---:|
| CPU STO-3G gradients | 216 | 7.93e-5 | 1.98e-5 | 1.08e-9 |
| CPU def2-SVP gradients | 144 | 2.53e-6 | 6.34e-7 | 6.21e-11 |
| CPU def2-SVP energies, first step 0.004 | 360 | 6.83e-5 | 1.71e-5 | 9.28e-8 |
| A100 STO-3G gradients | 72 | 7.93e-5 | 1.98e-5 | 1.04e-9 |
| A100 def2-SVP gradients, fast | 72 | 2.53e-6 | 6.34e-7 | 3.70e-11 |

The CPU gradient stencils gave minimum determinant overlap 0.999972
and maximum translation sum $4.14\times10^{-12}$ Eh/bohr². Even the
longer mixed energy displacements retained overlap above 0.99923.
The A100 STO-3G and def2-SVP Hessians differed from the corresponding
independent CPU solutions by at most $7.65\times10^{-12}$ and
$9.94\times10^{-12}$ Eh/bohr². The def2-SVP displacements retained
overlap above 0.999975 and the same 238 sites throughout.

### Directional tests

The water SWIG cases use STO-3G at order 11. They cover HF S₂ and T₁,
PBE0 S₁, CAM-B3LYP T₁, TPSS S₁ and TPSSh T₁ at level 0. Water ISWIG
tests use def2-SVP at order 17 with HF S₁, S₂ and T₁ and PBE0 S₁ and
T₁ at level 1. Both sets select the earlier width table and $10^{-7}$
cutoff. The charged check adds a Li⁺ ion to the example water molecule
and uses native ISWIG widths and screening, order 17 with def2-SVP,
for HF S₁ equilibrium and T₁ optical. Entries are maximum errors in
$Hd$ in Eh/bohr².

| Backend and system | First step | Half step | Extrapolated |
|---|---:|---:|---:|
| CPU water SWIG | 3.71e-6 | 9.26e-7 | 2.07e-10 |
| CPU water ISWIG | 3.18e-7 | 7.95e-8 | 5.47e-11 |
| CPU Li⁺·water ISWIG | 2.68e-7 | 6.70e-8 | 2.21e-11 |
| A100 water ISWIG, HF subset | 3.18e-7 | 7.95e-8 | 3.05e-11 |
| A100 water SWIG, fast | 3.71e-6 | 9.26e-7 | 4.63e-10 |
| A100 water ISWIG, fast | 3.18e-7 | 7.95e-8 | 4.01e-11 |
| A100 Li⁺·water ISWIG, fast | 2.68e-7 | 6.70e-8 | 3.18e-10 |

For the three native GPU def2-SVP controls (HF S₁ and T₁ optical,
S₂ equilibrium), the largest Hessian difference from an independent
CPU solution was $8.51\times10^{-12}$ Eh/bohr². Repeating these three
cases with `--gpu --fast` changed the analytic Hessian by at most
$6.22\times10^{-12}$ Eh/bohr². All five GPU point tests passed with
the default drivers and again with the six optional patches.

The largest Hessian difference between accelerated GPU and CPU in
the 13 directional cases was $9.63\times10^{-10}$ Eh/bohr² (TPSS
S₁ optical). Water used the same 116 SWIG or 238 ISWIG sites on
both backends. Native screening retained 324 Li⁺·water sites on CPU
and 320 on GPU. The retained set stayed fixed along each displacement
on its own backend. The two Li⁺·water Hessians agreed with their CPU
counterparts within $3.23\times10^{-11}$ Eh/bohr².

### Reproduction

These tests use PySCF 2.13.0 and GPU4PySCF 1.8.1 on one A100.
The benchmark tightens the SCF commutator to $2\times10^{-13}$ for
stable numerical differentiation. The grid levels test derivative
consistency and should be converged separately for spectroscopy.
The commands assume a host Libxc with fourth derivatives for RKS.
See [loading Libxc](M3_TDA_HESSIAN_GPU.md#loading-libxc) for an
alternative on installations without that support.

```bash
python -m pytest -q tests/test_tda_point_hessian{,_gpu}.py
svp=(--order 17 --basis def2-svp)
custom=(--width-table jpcb2005 --switch-cutoff 1e-7)
pair=(water-hf-s1-opt water-hf-t1-eq)
python -m benchmarks.tda_point_hessian --fd full water-hf-{s1-opt,s2-eq,t1-opt,t1-eq} \
    water-pbe0-{s1-opt,t1-eq}
python -m benchmarks.tda_point_hessian --fd full "${svp[@]}" "${custom[@]}" \
    water-hf-{s1-opt,s2-eq,t1-opt,t1-eq}
python -m benchmarks.tda_point_hessian --fd energy --step .004 "${svp[@]}" "${custom[@]}" "${pair[@]}"
python -m benchmarks.tda_point_hessian --gpu --fd full "${pair[@]}"
python -m benchmarks.tda_point_hessian --gpu --fast --fd full "${svp[@]}" "${custom[@]}" "${pair[@]}"
python -m benchmarks.tda_point_hessian --surface SWIG "${custom[@]}" \
    water-hf-{s2-eq,t1-opt} water-pbe0-s1-opt water-cam-t1-eq water-tpss-s1-opt water-tpssh-t1-eq
python -m benchmarks.tda_point_hessian "${svp[@]}" "${custom[@]}" --level 1 \
    water-hf-{s1-opt,t1-opt,s2-eq} water-pbe0-{s1-eq,t1-opt}
python -m benchmarks.tda_point_hessian "${svp[@]}" liwater-hf-{s1-eq,t1-opt}
```

The last three commands run the CPU directional checks. Add
`--gpu --fast` to each for the accelerated GPU rows with independent
CPU controls at the center. The six optional patches are `fastj`,
`fastk`, `fastjk`, `fastjkip1`, `fastejk2` and `fastpcmbatch`.
Use `--gpu` alone to test the default GPU drivers. The separate
`--iterative` flag selects native iterative TDA roots.

## Checking the ORCA singlet Hessians

The [ORCA 7.0 manual, §5.7.18](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html#excited-state-hessian)
documents analytic CIS/TDA Hessians for singlet HF and DFT with
C-PCM. It lists a numerical fallback for triplet and spin-flip roots.
The [solvent section, §5.7.7](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html#including-solvation-effects-via-lr-cpcm-theory)
describes the choice of response dielectric. We explicitly selected
`CPCMEq False` in each of the excited-state jobs below.

We ran 18 ORCA 7.0.0 decks from the
[fixed 110-direction controls](../benchmarks/data/tda_cpcm_orca7.json)
and two derived SCF controls.
For each of `hf-s1-False` and `hf-s2-False` the
[replay](../benchmarks/tda_point_hessian_orca.py) writes seven
`EnGrad` inputs (center and three pairs of oxygen-y displacements)
and the matched `Freq` and `NumFreq` jobs. The latter pair differ
only by the job keyword and `%freq Increment 0.002 end`. The common
settings include the example geometry, HF/def2-SVP, `VeryTightSCF`,
`NoSOSCF`, `NoTRAH`, `DefGrid3`, `NoRI`, `NoCOSX`,
`NoFrozenCore`, `NoAutoStart`, `CPCM(Water)`, `num_leb 110`, `LRCPCM 1`,
`TDA true`, `NRoots 4`, `IRootMult Singlet` and `IRoot 1` or `2`.
All 20 printed 238 sites. The SCF controls omit just the `%tddft` block.

The excited jobs printed `LR-CPCM (non-equilibrium)`, the requested
`IROOT`, and a total energy consistent with the SCF energy plus the
selected TDA excitation. `Freq` reported `SCF Hessian ... NO`, geometric
CP-TDDFT equations, an excited-state Hessian and completion of the
C-PCM Hessian step. `NumFreq` reported central differences at 0.002
bohr with translation invariance and 12 displaced gradients. The
SCF-only analytic control reported `SCF Hessian ... YES`.

### Raw Cartesian matrices and independent gradients

The replay reads the unweighted `$hessian` blocks directly, checks
the atom order O,H,H in `$atoms` and compares the coordinates in
bohr to the deck. The excited matrices have the same origin. The
ground-state `Freq` file translates the origin, leaving all relative
coordinates unchanged. The `.engrad` files confirm atomic numbers,
coordinates, energies in Eh and gradients in Eh/bohr. Each row below
uses the signed difference **Freq minus NumFreq** at the largest
absolute entry in the 9×9 matrix. The RMS covers all 81 entries.
Units are Eh/bohr².

| State | Entry | Freq | NumFreq | Signed difference | RMS |
|---|---|---:|---:|---:|---:|
| S₁ | O y, O y | 0.034090872662 | 0.21687780034 | −0.182786927678 | 0.03641453 |
| S₂ | O y, O y | 1.1325636143 | 1.0443385292 | +0.08822508510 | 0.02392045 |
| SCF | O z, O z | 0.50160830082 | 0.50160622227 | +0.00000207855 | 6.76e-7 |

For reference, the SCF O y diagonal was 0.80905504773 (`Freq`) and
0.80905660992 (`NumFreq`). Differentiating independent ORCA `EnGrad`
calculations gives the following O y diagonals. At 0.002 bohr the
maximum differences over the **whole column** from `NumFreq` are
$3.47\times10^{-6}$ and $2.90\times10^{-6}$ Eh/bohr² for S₁ and S₂.

| State | Gradients ±0.004 | Gradients ±0.002 | Gradients ±0.001 | Energies ±0.002 |
|---|---:|---:|---:|---:|
| S₁ | 0.2169037324 | 0.2168778018 | 0.2168712440 | 0.216873005 |
| S₂ | 1.0443275949 | 1.0443385343 | 1.0443411500 | 1.044340003 |

For every explicit displacement and both frequency centers we read
the selected ORCA MO coefficients and unit-norm singles vector from
`orca_2json`. PySCF supplies the cross-geometry AO overlap. The
spin-adapted determinant overlaps with the central state were at
least 0.999611 for both roots and at most 0.006982 with the other
central singlet. Minimum gaps to other printed singlets were 0.070815
and 0.014892 Eh. The strong overlaps support a continuous assignment
along the independent O y scans. ORCA's internal `NumFreq` gradient
jobs did not retain individual exported vectors in this run.

The translation column gives the maximum absolute sum over atoms
of the corresponding Hessian rows for like Cartesian directions
(Eh/bohr²). For rotation we test the nonstationary identity
$H(a\times R)=a\times g$ with the matching central gradient $g$.
The table gives the maximum absolute residual over all components
and three Cartesian unit axes $a$ (Eh/bohr). Every raw matrix is
symmetric to its printed precision.

| State | Translation Freq | Translation NumFreq | Rotation Freq | Rotation NumFreq |
|---|---:|---:|---:|---:|
| S₁ | 2.20e-10 | 1.00e-11 | 0.0623662 | 0.00193771 |
| S₂ | 3.58e-10 | 2.00e-11 | 0.0443486 | 0.00153697 |
| SCF | 1.00e-11 | 8.00e-12 | 0.00066280 | 0.00066195 |

A finite angular grid can break exact rotation covariance. The
stronger evidence is the direct disagreement of the excited `Freq`
curvature with ORCA's own displaced gradients and energies while
`NumFreq` tracks them. The output and SCF controls distinguish the
excited calculation from a ground-state Hessian. This establishes
an inconsistency for these inputs and this build. The
[broader controls](ORCA7_DISCREPANCIES.md#singlet-hessians-with-lr-cpcm)
also show differences in vacuum. These experiments cannot assign the
cause to a specific solvent or electronic term.

The following reproduces both the archived comparison and a fresh
replay using the ORCA 7.0.0 executable and its `orca_2json` utility.
Use an empty location for the new output directory.

```bash
python -m benchmarks.tda_point_hessian_orca
python -m benchmarks.tda_point_hessian_orca --write controls
for job in controls/*; do
    (cd "$job" && "$ORCA_PATH/orca" calc.inp > calc.out &&
        "$ORCA_PATH/orca_2json" calc.gbw > conversion.log) || exit 1
done
python -m benchmarks.tda_point_hessian_orca --audit controls
```

## Comparing the solute potentials

Here the reference comes from the same
[fixed ORCA water archive](../benchmarks/data/tda_cpcm_orca7.json).
The HF set contains S₁, S₂ and T₁ with each transition dielectric.
The two PBE0 entries use S₁ and both dielectrics, with PySCF grid
level 4 and ORCA DefGrid3. All calculations use def2-SVP. The table
compares the **Electrolites total Hessian** with ORCA. The column
reference uses all nine components of the ORCA gradient at displacements
of ±0.002 and ±0.001 bohr along O y. Its extrapolate uses both steps.
The two matrix references cover only the singlets. Each entry is
the maximum absolute difference in Eh/bohr² over the listed set.

| Method and model | Column 0.002 | Column 0.001 | Extrapolated column | NumFreq matrix | Freq matrix |
|---|---:|---:|---:|---:|---:|
| HF Gaussian | 8.00e-4 | 7.97e-4 | 7.97e-4 | 8.00e-4 | 0.18253 |
| HF point | 9.22e-6 | 2.48e-6 | 1.51e-6 | 9.04e-6 | 0.18278 |
| HF point, earlier widths and cutoff | 9.17e-6 | 2.43e-6 | 1.51e-6 | 8.99e-6 | 0.18278 |
| PBE0 Gaussian | 4.21e-4 | 4.19e-4 | 4.19e-4 | 3.76e-4 | 0.06439 |
| PBE0 point | 1.56e-4 | 1.54e-4 | 1.53e-4 | 1.11e-4 | 0.06447 |
| PBE0 point, earlier widths and cutoff | 1.56e-4 | 1.54e-4 | 1.53e-4 | 1.11e-4 | 0.06447 |

On CPU the native models retain 245 sites. The earlier widths and
$10^{-7}$ cutoff retain 238 as in these ORCA jobs. The latter HF
point calculations gave maximum differences of $1.95\times10^{-9}$
Eh in total energy and $1.33\times10^{-7}$ Eh/bohr in total gradient.
For optical HF S₁ the O y diagonal changes from 0.216624 for the
Gaussian model to 0.216869 with the point solute. The reduction in
the difference from displaced ORCA gradients supports the point
model for these systems. It does not identify all integral conventions
or establish general equivalence. In particular, the PBE0 comparisons
still include differences between quadrature schemes.

We repeated the six HF comparisons on the A100 with all six patches.
Native screening left 244 sites on that backend. The earlier widths
with the explicit cutoff retained the same 238 as on CPU. Across
the 18 calculations the maximum CPU/GPU Hessian difference was
$1.94\times10^{-11}$ Eh/bohr². The differences from ORCA round to
the same HF entries shown above.

```bash
python -m benchmarks.tda_point_hessian --orca \
    water-hf-{s1,s2,t1}-{opt,eq} water-pbe0-s1-{opt,eq}
python -m benchmarks.tda_point_hessian --orca --gpu --fast water-hf-{s1,s2,t1}-{opt,eq}
```
