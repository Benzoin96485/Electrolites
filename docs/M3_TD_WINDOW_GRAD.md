# Gradients of canonical TDA and TD windows

`td_window_grad` differentiates the total energy `E(SCF) + ω` for an
isolated singlet or triplet on a real closed-shell RHF/RKS reference.
The singles space can select core donors, freeze occupied orbitals, cut
either end of the virtual space, select noncontiguous orbitals, or omit
individual pairs. The canonical orbitals follow the perturbation. The
index lists and pair membership stay fixed. The same rotation derivative
applies to [atomic populations](M3_EXCITED_POPULATION_WINDOW.md) and
[vacuum scalar-ECP gradients](M3_TD_WINDOW_ECP_GRAD.md).

## Use

```python
from pyscf import gto, scf
from electrolites import td_window_grad as grad

mol = gto.M(atom='O 0 0 0; H .1 .75 .52; H 0 -.78 .6', basis='6-31g')
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
td = mf.TDHF().set(nstates=3, singlet=False, conv_tol=1e-9)
roots = grad.solve_window(td, orbwin=(2, 3, 6, 10))
r = grad.analyze(roots, state=2)
print(r['energy'], r['gradient'], r['occupied_min_gap'], r['virtual_min_gap'])

core = grad.solve_window(mf.TDA().set(nstates=2), orbwin=(0, 0, -1, -1))
print(grad.kernel(core))  # One-based state 1, total gradient in Eh/bohr

mask = [[True, False, True], [False, True, True]]
pairs = grad.solve_window(td, occupied=[4, 2], virtual=[5, 9, 6], pair_mask=mask)
print(grad.analyze(pairs)['density'])
```

Use a fresh unfrozen driver. For a GPU reference call `to_gpu()` before
SCF. Pure functionals need a full X,Y action for a projected TD solve,
e.g. `pyscf.tdscf.rks.TDDFT(mf)` or its GPU4PySCF counterpart.
`solver='auto'` uses dense diagonalization through 512 selected pairs and
the existing block iteration above that size. The input driver is unchanged.
Choose `nstates` no larger than the selected dimension. Compute neighboring
roots when testing isolation and root order.

* [OrbWin](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
  uses inclusive, zero-based absolute indices with occupied orbitals first.
  The last three positions accept `-1` for HOMO, LUMO and last virtual.
* [Explicit orbital lists](M3_TD_WINDOWS.md) use absolute indices in the
  requested order. Omit either list for all orbitals in its sector.
  The [boolean mask](M3_TD_PAIR_MASK.md) retains True pairs in this same
  order for both X and Y. An excluded row or column can be empty.
* `analyze` and `kernel` also accept converged restricted roots from
  `cis_d.solve_window`, `dh_td.solve_window`, `cis_d.solve_frozen` and
  native PySCF with `td.frozen` set to a core count or an index list.
  Only the parent response energy is differentiated. Doubles corrections,
  localized donor derivatives, empirical shifts, root crossings and
  changes of the selected set are outside the model.

The result includes the [regular gradient outputs](M3_TRIPLET_GRAD.md)
for either spin, the lists, a detached mask or `None`, `pair_count` and
the estimated derivative workspace. `gradient` includes nuclear repulsion
and is a NumPy array. `density` and `difference` are relaxed spin-summed
AO matrices on the SCF device. For each of `occupied` and `virtual`,
`_min_gap` gives the smallest gap between different masks (`None` when
all agree) and `_response_norm` gives the Frobenius norm of the added
density block. `root_residual` is evaluated on retained pairs. The
separate `complement_residual` need not be small.

The derivative requires conventional molecular integrals, a complete
orthonormal canonical basis, real spherical orbitals, integer
occupations, no symmetry filter and a positive occupied-virtual gap.
The default `canonical_tol=1e-6` Eh bounds the complete MO Fock error.
`gap_tol=1e-7` Eh sets a lower bound for mixing inequivalently selected
orbitals. Tighten SCF and root convergence when separations are small.
The energy check detects degenerate roots among those provided. Inspect
orbital and state continuity across any finite step.

Use all-electron references for solvent and field-free vacuum references
for scalar ECPs. The [same XC restrictions](M3_TRIPLET_GRAD.md) apply, including third
derivatives for KS. Atomic KS grids move by default. For [LR-C-PCM](M3_TD_CPCM.md)
the static dielectric enters canonicalization and orbital relaxation.
Only singlets have a transition-density contribution with the TD dielectric
(optical or equilibrium). The cavity moves with the nuclei for the Gaussian
and point solute potentials. Use matching SCF and TD solvent models. The
returned `cpcm` contributions are already in the total gradient.

## Canonical rotation derivative

Write `P = (X+Y)ᵀ` and `M = (X−Y)ᵀ` as virtual-by-occupied matrices
with zeros outside the selected pairs and `2〈P,M〉 = 1`. Let `Q` project
onto the **excluded** pairs. Evaluate the usual full-space actions before
discarding any component.

```text
R_P = Q[(A+B)P − ωM]             R_M = Q[(A−B)M − ωP]
B_o = R_Pᵀ P + R_Mᵀ M            B_v = R_P Pᵀ + R_M Mᵀ
```

In TDA set `P = M = Xᵀ` and replace both residuals by their average
before checking the selected equation and applying `Q`. A skew rotation
of the orbitals changes either amplitude `U` by `K_v U − U K_o`.
Its contribution to the stationary energy derivative is
`2〈B_o,K_o〉 + 2〈B_v,K_v〉`. For either sector, differentiate
`Cᵀ F C = diag(ε)` with `δC = C(K − δS/2)`. In the MO representation
the skew part and its symmetric density adjoint are

```text
K_ij = [δF_ij − (ε_i + ε_j) δS_ij / 2] / (ε_j − ε_i)
D_ij = (B_ij − B_ji) / (ε_j − ε_i).
```

Here `δF` includes induced changes of the ground-state Fock matrix.
When two occupied rows or two virtual columns of the full pair mask are
identical, their rotation preserves the selected space. Set `D_ij = 0`
exactly, including at degeneracy. Reject a near degeneracy across unequal
masks. The two blocks modify the conventional particle and hole density
**before** building the charge-channel Z-vector source, overlap-weighted
density, XC terms, explicit integrals and solvent derivatives. All
occupied-virtual rotations participate in that solve, including omitted
pairs. A full selection gives zero correction.

For the unprojected expressions see [Peters, Kussmann and Ochsenfeld,
Eqs. (4), (7)–(8) and Appendix](https://epub.ub.uni-muenchen.de/72082/1/acs.jctc.9b00859.pdf#page=2)
and [Herbert, Eqs. (3.39)–(3.42) and the discussion of core windows](https://www.asc.ohio-state.edu/herbert.44/reprints/TDDFT_book_chapter.pdf#page=8).
The LR solvent convention follows [Herbert, Eqs. (5.25)–(5.26)](https://arxiv.org/pdf/2203.06846#page=47).
The extra pair-selection derivative above follows directly from the
canonical eigenproblem. A randomized generalized eigenvalue test varies
both the Fock matrix and the overlap independently in the two sectors.

## Independent energy derivatives

```bash
python -m pytest -q tests/test_td_window_grad.py
python -m pytest -q tests/test_td_window_grad_gpu.py
python -m benchmarks.td_window_grad --fd all --step .00025 --level 0
python -m benchmarks.td_window_grad --fd all --step .000125 --level 0 mask-pbe0-s2-td-vac
python -m benchmarks.td_window_grad --fd all --step .00025 --level 0 --point \
    mask-hf-s1-td-opt both-hf-t1-tda-eq virtual-pbe0-s1-tda-eq core-pbe0-t1-td-opt
python -m benchmarks.td_window_grad --level 1 --solver iterative --step .00025
python -m benchmarks.td_window_grad --level 0 --gpu --fast-jk --step .00025
python -m benchmarks.td_window_grad --trimer --step .0005
```

The water benchmark uses 6-31G and 16 selections spanning HF, LDA/VWN,
PBE, PBE0, CAM-B3LYP and TPSSh. Each central slope at `h` and `h/2`
comes from freshly converged SCF and projected response calculations.
The reported estimate is `(4 slope(h/2) − slope(h))/3`. The state is
matched by the absolute transition overlap across the two AO metrics.
The field test adds a one-electron `z` potential with a step ten times
smaller and compares the electronic moment to the relaxed density.

At `h=0.00025` bohr, all 144 nuclear components on CPU gave a maximum
error of 2.10e-8 Eh/bohr. The largest came from the masked PBE0 S2 root
and fell to 1.53e-9 on halving both steps. The other 15 cases gave at
most 1.24e-9. The four additional point-potential calculations gave
7.32e-10 across 36 components. Over all 20 cases, the minimum overlap
exceeded 0.999999 and the largest field error was 8.82e-9 e bohr.
For 16 cases with the iterative solver at grid level 1 the largest
directional error was 5.64e-10 Eh/bohr.

Nine A100 tests independently rebuild SCF and projected roots on CPU and
GPU, check dense and iterative gradients and densities, and forbid calls
to the CPU integral contraction or conversion of the reference to CPU.
For the 14 HF and hybrid water cases at level 0 and `h=0.00025`, two
A100 runs with the fast J/K patches gave directional and electronic-field
errors below 3.22e-9 and 5.13e-9, respectively. Every Cartesian gradient
component agreed with CPU within 1.03e-11 Eh/bohr.

The asymmetric water trimer retains 798 of 855 pairs with def2-SVP.
This exercises the automatic iterative branch with a TDHF singlet and a
TDA triplet. At `h=0.0005` bohr the CPU errors were below 5.44e-10
Eh/bohr for the direction and 7.25e-9 e bohr for the field.

## ORCA 7.0.0 cross-check

Use the [input generator and energy archive](../benchmarks/td_window_grad_orca.py)
and [density diagnostic](../benchmarks/td_window_grad_density.py) to
reproduce the comparison. The last three commands only require the
checked-in arrays and PySCF.

```bash
python -m benchmarks.td_window_grad_orca --write "$RUN"
# Run ORCA 7.0.0 calc.inp > calc.out in each generated directory.
# At each HF center (directory 0) also run orca_2json calc.gbw.
python -m benchmarks.td_window_grad_orca --collect "$RUN" > "$RUN/controls.json"
python -m benchmarks.td_window_grad_density --export "$RUN" --output "$RUN/densities.npz"
python -m benchmarks.td_window_grad_orca
python -m benchmarks.td_window_grad --orca --level 3
python -m benchmarks.td_window_grad_density
```

The controls use def2-SVP, conventional integrals, `NoFrozenCore`,
explicit `OrbWin[0]`, `EnGrad` and the first root of the specified spin.
Each of 44 accepted cases has a center and four displacements of atom 2
along y (±0.001 and ±0.0005 bohr). Two cases add the other eight axes
and three fields (±0.0001 and ±0.00005 au), giving 308 accepted jobs.
The collector checks the input echo, printed window, SCF convergence,
Davidson residuals in both requested sectors, multiplicity, selected root,
dominant pair, total energies, gradient and property file. The smallest
printed within-spin root gap was 0.021671 Eh and the lowest dominant
weight was 0.591474. The largest accepted residual was 9.2e-11.

Five extra water jobs (oxygen 1s donor, full TDHF T1, four roots)
terminated normally and wrote gradients after 100 cycles with residuals
1.50e-4 to 4.03e-4. These are recorded separately and excluded. Six
roots converged for that window. The bent HCN calculations use ten roots.

For 40 HF cases, the maximum excitation difference was 5.42e-9 Eh.
The maximum deviation of the Electrolites gradient from ORCA's own
energy slopes on atom 2 y was 8.47e-9 Eh/bohr. The four PBE0 controls
use different grids (DefGrid3 and PySCF level 3), giving maxima of
4.67e-6 Eh and 2.30e-6 Eh/bohr. In those PBE0 jobs ORCA's printed
gradient differed from its own energy derivative by up to 9.99e-4
Eh/bohr on that axis.

For full TDHF T1 the two vector tests give the following maximum absolute
errors against the ORCA total energy derivatives. The dipole is minus the
field derivative, including the nuclei. Bounds use absolute MO indices.

| System and window | ORCA gradient | Electrolites gradient | ORCA dipole | Electrolites dipole |
|---|---:|---:|---:|---:|
| Water `0,4,7,23` | 0.0058350 | 9.07e-9 | 0.0089217 | 2.39e-8 |
| Bent HCN `2,5,8,12` | 0.0159116 | 4.32e-8 | 0.0489561 | 7.05e-8 |

Units are Eh/bohr and e bohr. For example, HCN carbon z is
0.312474318176 in the gradient file and 0.328385900000 from energy
differences. The printed z dipole is −0.7765391672 versus −0.7275831167.
The full-space water singlet TDHF control on atom 2 y differs from its
own slope by only 2.68e-9 Eh/bohr.

### A test of the RHF orbital equation

Exporting the relaxed charge density supplies additional evidence.
The AO ordering is verified against the overlap and the density against
its trace, symmetry and printed dipole. In the complete canonical basis,
the occupied and virtual diagonal blocks agree to 4.53e-7 or better in
all 40 HF cases. The large difference is in the occupied-virtual block.

Let `D = O D_o Oᵀ + V D_v Vᵀ` contain **only** the two added rotation
blocks in the AO basis. The RHF adjoint includes the source
`Oᵀ (4 J[D] − 2 K[D]) V`. With `H = A+B` the independent, unprojected
singlet orbital matrix, define `ΔZ` as twice the occupied-virtual block
of the exported minus calculated density in the MO basis. A fixed
hypothesis from the water calculations is

```text
H ΔZ = Oᵀ (3 J[D] − K[D]) V .
```

This is equivalent to using `J[D] − K[D]` as the contribution of these
two blocks in the source. The benchmark solves the displayed equation
with the fixed coefficients, then propagates its solution to the density,
weighted overlap contribution, gradient and dipole. Neither fitted
coefficients nor the exported density enter those predictions.
The optional least-squares coefficients in the report are diagnostics.
The largest equation error was 1.47e-7 over the 40 HF controls.
For the four independent HCN spin and TDA/full-TD combinations, the
largest errors in the equation, predicted AO density, gradient and
dipole were 6.75e-9, 9.29e-9, 1.40e-8 and 1.66e-8, respectively.

This experiment characterizes the outputs of the specified ORCA version.
It does not identify a source-code path or establish the same relation
for density functionals. The numerical hypothesis is confined to the
benchmark. The production implementation uses the energy derivative.
