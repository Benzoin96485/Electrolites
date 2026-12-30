# Relaxed spin-flip populations and natural difference orbitals

`electrolites.ueom_sf_relaxed` compares an isolated DF-EOM-SF-CCSD
target with the **correlated DF-UCCSD reference** at the same geometry.
Both densities include amplitude and orbital response. The name `ground`
in the API denotes this parent, which may lie above some of the SF roots
in energy. A spin-lowered component of the parent may itself occur among
the targets.

## Example

```python
import numpy as np
from pyscf import gto, scf
from electrolites.dfuccsd import DFUCCSD
from electrolites import ueom_sf_relaxed as sf
from electrolites import ueom_sf_density

mol = gto.M(atom="N 0 0 0; H .03 .8 .62; H 0 -.82 .59",
            basis="sto-3g", spin=1, verbose=0)
mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
cc = DFUCCSD(mf)
cc.conv_tol, cc.conv_tol_normt, cc.max_cycle = 1e-12, 1e-10, 160
cc.kernel()

first, second = sf.solve(cc, (0, 1), delta_ms=-1)
tab = second.analyze(methods=("mulliken", "lowdin", "hirshfeld"),
                     spin_resolved=True)
print(tab["lowdin"]["charges"], tab["lowdin"]["delta_spin"])
print(tab["hirshfeld"]["population_error"])
print(tab["weight"])
ndo = second.ndo(spin_resolved=True)
attach, detach = ndo.split()
np.testing.assert_allclose(attach-detach, second.difference, atol=1e-10)

# Use the same raising pairs for state densities and transition orbitals.
pairs = cc.eomsf_pairs(2, delta_ms=1)
raised, = sf.from_pairs(cc, pairs, 0)
print(raised.energy, raised.excitation, raised.gap)
ordered = ueom_sf_density.from_pairs(cc, pairs)
print(ordered.nto(0, "0k").weights)
```

`solve(cc)` selects the first lowering root. Pass a zero-based index or
a sequence of distinct indices within the requested spin sector. Both
entry points return a tuple in the requested order. `delta_ms=-1` moves
one alpha electron to beta. `+1` moves one beta electron to alpha. This
labels the spin projection change. The targets need not be eigenstates
of total spin.

`from_pairs(cc, pairs, indices=None)` defaults to every row of the
supplied [SpinFlipPairs](M3_UEOM_SF_LEFT.md), including merged spectra.
Indices refer to the row order in `pairs`. This path rechecks the spin,
biorthogonality and both eigenvector equations for every row against the
current Jacobian. Recompute pairs after changing geometry or orbitals.
Reciprocal rescaling of left and right vectors leaves the relaxed
densities unchanged.

A private copy of the converged CC reference is used for a fresh CCSD
Lambda solution and the reference orbital response, shared across all
requested states. Each target has its own response. The code skips
nuclear derivative integrals and leaves the caller's Lambda and MO
integral cache intact. The response runs on the GPU. The densities
and subsequent analysis use host NumPy arrays.

## Meaning of the density

For real symmetric one-electron potentials $V_\sigma$ applied in the
AO basis at fixed geometry, let $h_\sigma(t)=h_\sigma+tV_\sigma$.
Write $E_k=E_0+\omega_k$ for the SF energy and use $s=0,k$ to label
the two states. The relaxed density is defined by

$$
 \left.\frac{dE_s}{dt}\right|_{0}
  =\sum_{\sigma=\alpha,\beta}
       {\rm Tr}\!\left(D^{\rm AO}_{s\sigma} V_\sigma\right),\qquad
 D^{\rm AO}_{s\sigma}=C_\sigma D^{\rm MO}_{s\sigma} C_\sigma^T .
$$

The [reference](M2_DFUCCSD_GRAD.md) uses the stationary CCSD energy.
The [SF response](M3_UEOM_SF_GRAD.md#stationary-derivative) includes the
derivative of the matched left and right eigenvalue functional. See
[Levchenko, Wang and Krylov, Eqs. (24) and (44) onward](https://iopenshell.usc.edu/pubs/pdf/jcp-122-224106.pdf)
and the [ROHF orbital constraints](M2_ROCCSD_GRAD.md). The matrix
difference $\Delta D=D_k-D_0$ therefore differentiates $\omega_k$.
Only spin-diagonal perturbations enter here. For ordered off-diagonal
spin transitions and their NTOs, use the
[unrelaxed transition interface](M3_UEOM_SF_DENSITY.md). Those singular
values and weights characterize the two transition directions separately.
A spin-independent electric dipole cannot connect the different
projections of the parent and an SF target.

| `State` attribute | Meaning |
|---|---|
| `index`, `delta_ms` | Selected row and its signed projection change |
| `energy`, `excitation`, `gap` | $E_k$, $\omega_k$ and nearest supplied same-sector separation in Hartree |
| `right_residual`, `left_residual` | Normwise eigenvector residuals in Hartree |
| `ground_density_error`, `density_error` | Signed reconstruction errors for $E_{\rm corr}$ and $E_{\rm corr}+\omega_k$ in Hartree |
| `ground`, `excited`, `difference` | Full AO spin pairs, shape `(2, nao, nao)`, alpha first |
| `ground_mo`, `excited_mo`, `difference_mo` | Full MO spin pairs in the two bases of `mo_coeff` |
| `mol`, `mo_coeff` | Molecular snapshot and the two full coefficient matrices |

The stored matrices are read-only. The full MO densities restore the
occupied frozen orbitals. Their diagonal unit occupations cancel in the
difference, while frozen–active response elements can survive. Sum the
spin blocks only after transformation to the common AO basis. With AO
overlap $S$ and projection change $\delta$, the changes obey

$$
 {\rm Tr}(\Delta D_\alpha S)=\delta,\qquad
 {\rm Tr}(\Delta D_\beta S)=-\delta.
$$

## Difference orbitals

`state.ndo()` diagonalizes the spin sum. `state.ndo(spin_resolved=True)`
diagonalizes each spin separately. For the corresponding AO difference
matrix $D$, the [natural difference orbitals](https://doi.org/10.1063/1.4885819)
are obtained from

$$
 S^{1/2} D S^{1/2}=U\,{\rm diag}(w)\,U^T,\qquad C=S^{-1/2} U .
$$

`occupations` contains the signed $w$ in ascending order. `coefficients`
contains $S$-orthonormal AO columns. Orbital signs and rotations within
degenerate occupation subspaces are arbitrary. Relaxed response matrices
can yield signed changes outside the single-electron occupation range.
The implementation retains these values.

Following the [attachment and detachment decomposition](https://doi.org/10.1021/j100039a012),
`ndo.split()` returns the positive semidefinite matrices
$A=C\,{\rm diag}(\max(w,0))\,C^T$ and
$B=C\,{\rm diag}(\max(-w,0))\,C^T$. Here $B$ is the magnitude of the
negative component in
[Plasser, Wormit and Dreuw, Eqs. (68)–(74)](https://iopenshell.usc.edu/chem599/lectures2017/Dreuw_NTO-1.pdf#page=10).
Thus $D=A-B$. `weight` in the analysis is the sum of positive
occupations over the chosen decomposition. The combined attachment
and detachment weights agree because the total particle number is
conserved. Within one spin their difference is $\pm\delta$. A pure
spin transfer can have zero spin-summed weight and unit weight in the
spin-resolved split.

## Atomic tables

`state.analyze()` includes `"mulliken"` and `"lowdin"`. Add
`"hirshfeld"` to `methods` for real-space integration. Every density
in one call uses the same weights. With $P_A$ the diagonal AO selector
for center $A$, [ORCA 7, Secs. 5.1.1, 5.1.2 and 5.1.6](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/population.html)
give the corresponding conventions. The electron population is
$\mathrm{Tr}(D V_A)$ for the following fixed operators.

| Method | $V_A$ |
|---|---|
| Mulliken | $(P_A S+S P_A)/2$ |
| Löwdin | $S^{1/2}P_A S^{1/2}$ |
| [Hirshfeld](https://doi.org/10.1007/BF00549096) | Integral of each AO product weighted by the neutral pro-atom density divided by the promolecular density |

The [stockholder profiles](M3_POPULATION.md#hirshfeld-profiles-and-independent-controls)
default to `proatoms="auto"`. The table reports the selected `proatoms`
model. The real-space path requires a spherical all-electron basis
without ghosts. It accepts a built PySCF `grids` object or builds one
at `level=3` by default, in blocks of `block_size=32768` points.

Each table reports `populations` with shape `(2, natm)`, `charges`
equal to $Z-N_\alpha-N_\beta$ and `spin` equal to $N_\alpha-N_\beta$.
The `ground_` prefix selects the parent. The `delta_` prefix denotes
target minus parent. With converged integration the total charge change
is zero and the total spin change is $2\delta$. Per-spin sums over atoms
minus the expected counts are available in `ground_population_error`
and `population_error`. No grid renormalization is applied.

`attachment` and `detachment` are electron populations of $A$ and $B$.
Their difference gives the negative of `delta_charges`. With
`spin_resolved=True` the table also gives `attachment_by_spin` and
`detachment_by_spin`, whose difference equals `delta_populations`,
and the alpha-minus-beta components `attachment_spin` and
`detachment_spin`. The choice of split affects only this decomposition
and `weight`. Atomic partitions are convention dependent and individual
Mulliken contributions can have either sign.

## Scope

Use the [SF gradient reference conditions](M3_UEOM_SF_GRAD.md#scope-and-numerical-limits).
Supported references are real, canonical UHF (including the closed-shell
limit) and stationary high-spin ROHF, with exact or fully fitted HF and
density-fitted UCCSD. UHF accepts different frozen occupied sets. ROHF
accepts a shared integer frozen core. Both spins require active occupied
and virtual orbitals. Use nonrelativistic all-electron molecules with
point nuclei in vacuum. Frozen virtuals, relativistic models, solvent,
noncollinear spin, complex roots and degenerate same-sector response
are outside this interface.

`solve` uses `conv_tol=1e-12` and by default searches one neighbor above
the largest requested index when available. Explicit `nroots` must cover
the selection. Both calls use `z_tol=1e-9` for orbital response and
reject supplied same-sector neighbors within `gap_tol=1e-7` Hartree.
The reported `gap` is infinite when there is no other computed root in
the same sector. A truncated window cannot exclude an omitted neighbor.
Opposite sectors can be degenerate for these spin-conserving probes.
Near a defective eigenvalue even a separated root may be ill conditioned.

## Independent field checks

The [benchmark](../benchmarks/ueom_sf_relaxed.py) perturbs one atom
at a time with each of the three operators above in one spin at a time.
At each field strength it reruns PySCF HF and DF-UCCSD, constructs the
right SF Jacobian column by column and diagonalizes each spin direction.
The controls use no left vectors, response equations or density
contractions. For Hirshfeld the benchmark reuses the calibrated radial
profiles, then independently integrates the AO potential on a PySCF
level-3 grid. This tests the population and response for those fixed
weights. It does not measure the calibration error of the profiles.

For each probe the [archive](../benchmarks/data/ueom_sf_relaxed_pyscf.json)
contains the DF-UCCSD energy followed by the two SF total energies at
$-2h,-h,h,2h$ with $h=0.0002$ Hartree. Their derivatives use the
fourth-order weights $(1,-8,8,-1)/(12h)$. All cases use STO-3G and the
same [geometries, orbital labels and fitting conventions](../benchmarks/ueom_sf_grad.py)
as the SF gradient controls. The two indices in the last column refer
to the lowering and raising sectors respectively. Indices for atoms,
orbitals and roots start at zero. The nonstandard UHF freezing patterns
exercise the separate spin masks.

| Case | System and HF | Frozen occupied orbitals | Probed atom | Roots |
|---|---|---|---:|---|
| `uhf` | NH₂ UHF | None | 0 | 1, 0 |
| `rohf` | NH₂ fitted ROHF | First doubly occupied | 1 | 1, 0 |
| `frozen` | NH₂ fitted UHF | Alpha 1, beta 0 | 2 | 0, 1 |
| `unequal` | NH₂ UHF | Alpha 1 only | 0 | 1, 0 |
| `h2` | H₂ UHF | None | 0 | 0, 0 |

On an A100 with PySCF 2.13.0, maximum absolute differences in electrons
over the 120 perturbed calculations were as follows. Each row includes
both spins. The density difference uses the derivative of the excitation
energy. The last row gives maxima over all three methods.

| Quantity | Maximum absolute error |
|---|---:|
| Mulliken, all three densities | 6.37e-9 |
| Löwdin, all three densities | 1.91e-9 |
| Hirshfeld, all three densities | 3.99e-9 |
| Reference, target, difference | 7.76e-10, 5.60e-9, 6.37e-9 |

The largest target spin-count integration error was 4.02e-8 electrons
on the default Hirshfeld grid. Replaying the independent
[Cartesian and random single-spin field stencils](../benchmarks/data/ueom_sf_grad_pyscf.json)
on the ten target densities gave a maximum absolute error of 2.29e-8
in atomic units.

The `frozen` lowering root illustrates the significance of the split.
The spin-summed attachment weight was 0.017166 electrons, while
separately diagonalizing both spin blocks gave 1.202594 electrons
in total. Both decompositions give the same atomic charge changes by linearity.

### Full density and orbital checks

The optional `--full` test also perturbs **each symmetric AO element**
independently for each spin in `rohf` and `unequal`. These 448 additional
energy calculations used $V_{\mu\nu}=(\delta_{\mu i}\delta_{\nu j}+\delta_{\mu j}\delta_{\nu i})/2$
as the symmetric matrix of AO potential entries. The derivative then
returns one element of $D^{\rm AO}$. Back-transformation uses
$C_\sigma^T S D^{\rm AO}_\sigma S C_\sigma$. To check the difference
orbitals, the independent generalized eigenproblem uses the field
difference density $D$ and $S^{-1}$. The residual $D S C-C\,{\rm diag}(w)$
tests the returned AO columns directly, including degenerate subspaces.

| Maximum absolute difference or residual | Value |
|---|---:|
| AO matrix element in the parent or a target | 1.86e-8 |
| MO matrix element in the parent or a target | 1.82e-8 |
| Signed occupation, spin sum | 1.24e-8 |
| Signed occupation, separate spins | 1.11e-8 |
| Orbital residual, spin sum | 1.32e-8 |
| Orbital residual, separate spins | 2.45e-8 |

### Replay

Run the first command on a CPU or GPU host. The second requires the
Electrolites GPU stack. The tests include the archived atomic fields,
opposite-sector degeneracy, a reciprocal change in the normalization
of the pairs, cache isolation and rejected inputs.

```bash
python -m pytest -q tests/test_ueom_sf_relaxed.py
python -m pytest -q tests/test_ueom_sf_relaxed_gpu.py
```

To generate new PySCF energies, set `OUT` to a scratch directory. Use
one BLAS thread per CPU worker. Run the `--gpu` commands on a GPU node.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.ueom_sf_relaxed --cpu "$OUT/fields.json" --workers 4
python -m benchmarks.ueom_sf_relaxed --gpu "$OUT/fields.json"
python -m benchmarks.ueom_sf_relaxed --cpu "$OUT/full.json" --workers 4 --cases rohf unequal --full
python -m benchmarks.ueom_sf_relaxed --gpu "$OUT/full.json" --cases rohf unequal
```
