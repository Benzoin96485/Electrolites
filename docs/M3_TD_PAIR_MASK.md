# Selecting individual single excitations

Use `pair_mask` in [cis_d.solve_window](../electrolites/_doubles_window.py)
or `dh_td.solve_window` to choose individual occupied-to-virtual
transitions. The solver projects the response **before** diagonalization.
The ground-state density still uses every occupied orbital. The doubles
correction still sums over **every orbital in the two lists**, including
rows and columns excluded from the singles.

## Closed shell

```python
import numpy as np
from pyscf import gto
from electrolites import cis_d

mol = gto.M(atom='O 0 0 0; H .05 .76 .60; H 0 -.81 .56',
            basis='6-31g', verbose=0)
hf = cis_d.reference(mol, jkfit='def2-universal-jkfit')
hf.run(conv_tol=1e-11, conv_tol_grad=1e-8)
td = hf.TDA().set(nstates=2, singlet=True, conv_tol=1e-9)
occ, vir = [4, 2, 1], [5, 9, 8, 7]
allow = np.array([[True, False, True, True],
                  [False, False, False, False],
                  [True, True, False, True]])
root = cis_d.solve_window(td, occupied=occ, virtual=vir, pair_mask=allow)
r = cis_d.analyze(root, auxbasis='def2-svp-ri')
print(r['pair_count'], r['cis'], r['excitation'])
```

The first row admits transitions from MO 4 to MOs 5, 8 and 7. The
second row excludes every transition from MO 2. That occupied MO
still contributes to the doubles sums. The six retained singlet pairs
give bare excitations 0.343820 and 1.134153 Eh and corrected energies
0.333998 and 1.105558 Eh. Use `td.singlet = False` on the fresh
response for the triplet sector.

The following two calculations admit the same four single excitations.
The first retains all listed orbitals for the doubles step. The second
removes the other orbitals from every doubles sum.

```python
rect = np.zeros_like(allow)
rect[1:, 1:3] = True
broad = cis_d.solve_window(td, occupied=occ, virtual=vir, pair_mask=rect)
trimmed = cis_d.solve_window(td, occupied=occ[1:], virtual=vir[1:3])
for roots in (broad, trimmed):
    d = cis_d.analyze(roots, auxbasis='def2-svp-ri')
    print(d['cis'], d['excitation'], d['min_abs_denominator'])
```

| First root in Eh | Bare CIS | CIS(D) | Closest shifted denominator magnitude |
|---|---:|---:|---:|
| Mask over the original lists | 1.358208 | 1.368954 | 0.038739 |
| Shorter lists | 1.358208 | 1.357343 | 2.347932 |

This example illustrates the two definitions. Strong truncation can
change states, their order, and proximity to poles. Check how the
results change on enlarging the space before interpreting them.

## Open shell and full response

```python
import numpy as np
from pyscf import gto
from electrolites import dh_td

mol = gto.M(atom='N 0 0 0; H 0 .80 .62; H .05 -.79 .60',
            basis='6-31g', spin=1, verbose=0)
mf = dh_td.reference(mol, 'WB2PLYP', jfit='def2-universal-jfit')
mf.grids.level, mf.small_rho_cutoff = 1, 0.
mf.run(conv_tol=1e-11, conv_tol_grad=1e-8)
td = mf.TDDFT().set(nstates=2, conv_tol=1e-9)
mask_a = np.array([[True, False, True], [False, True, True]])
mask_b = np.array([[True, False], [False, True], [True, True]])
root = dh_td.solve_window(td, occupied=([4, 2], [3, 1, 2]),
                           virtual=([5, 9, 8], [6, 4]),
                           pair_mask=(mask_a, mask_b), solver='iterative')
result = dh_td.analyze(root, 'WB2PLYP', auxbasis='def2-svp-ri')
print(result['pair_count'], result['uncorrected'], result['excitation'])
```

The α and β masks have different shapes. The eight retained pairs
give 0.279558 and 0.356258 Eh before correction, and 0.279176 and
0.353991 Eh with the default X+Y projection. This example uses a
small integration grid for reproducibility. Converge the grid in
production. For the GPU set `gpu=True` when building either
[reference](M3_TD_DF.md).

## Inputs and results

* Use [absolute, zero-based MO lists](M3_TD_WINDOWS.md) for `occupied`
  and `virtual`. The mask uses positions **within** these lists in
  the supplied order. Its shape must be exactly `(nocc, nvir)`, the
  lengths of the two lists after expanding any omitted list.
  A boolean NumPy or CuPy array or rectangular nested list of booleans
  works. There is no integer coercion or broadcasting.
* `True` retains a single excitation. For UHF and UKS, pass a pair
  `(alpha_mask, beta_mask)`. Using `None` for one spin includes its
  entire rectangle. All `False` for one spin excludes its singles while
  retaining its orbitals in the doubles step. Both occupied and virtual
  lists for each spin must still be nonempty. Keep at least
  `td.nstates` pairs in total. Only spin-conserving pairs are available.
* Omitting the keyword, passing `None`, or passing `(None, None)` on
  unrestricted references gives the original orbital-list calculation.
  Explicit all-True masks reproduce it. The response and analysis expose
  `pair_count` and `pair_mask`. The latter is a detached NumPy boolean
  matrix or spin pair of matrices when specified, and `None` otherwise.
  Editing these arrays does not redefine an already solved response.
* `root.xy` retains the full listed rectangle for each spin. The
  unselected entries of X and Y are exactly zero. TDA keeps the usual
  scalar zero Y for each spin. The `root.gen_vind()` action works on
  compact rows. The ordering is X followed by Y for full response,
  α before β within each, virtual position varying fastest. For example,
  on the CPU the preceding UKS example gives two 16-element rows.

```python
rectangles = np.stack([np.concatenate([a.ravel() for a in (*x, *y)])
                       for x, y in root.xy])
z = root.pack(rectangles)
action, diagonal = root.gen_vind()
print(z.shape, np.max(np.abs(action(z) - root.e[:, None]*z)))
```

For the GPU use CuPy to build the input rows and transfer the small
`root.e` array to the device. Both `pack` and analysis reject nonzero
amplitudes in an excluded entry. The residual check always includes Y
for full response, even with `projection='x'`. The returned
`root_residual` is the maximum absolute residual component per root
on the **retained** pairs, with the existing spin normalization. It
measures convergence of the projected equations. Residuals outside
this space can be large.

## Model

Let P consist of unit vectors for the retained pairs in the full
parent response space. In TDA use the principal block $P^T A P$.
For full response take $D=\mathrm{diag}(P,P)$ and solve

$$
D^T \begin{pmatrix}A & B\\ -B & -A\end{pmatrix} D
\begin{pmatrix}x\\ y\end{pmatrix}
= \omega \begin{pmatrix}x\\ y\end{pmatrix}.
$$

The same P acts on X and Y. This preserves the response metric. Since
$PP^T$ need not be the identity, projecting an already formed product
such as $(A-B)(A+B)$ can give a different eigenproblem. Both the
dense and block Davidson routes scatter a compact trial vector into
the parent space and gather the corresponding rows of the action.
With `solver='auto'`, **retained pairs** determine the 512-pair
dense limit. The parent still evaluates full-size trial densities.
A small mask alone does not reduce the storage for doubles integrals.

The paired form of the response follows
[Brabec et al., Eqs. (7) and (11)](https://math.berkeley.edu/~linlin/publications/TDDFTabs.pdf).
[Restricted excitation window TDDFT](https://pmc.ncbi.nlm.nih.gov/articles/PMC3517496/)
discusses orbital and pair restrictions following Eqs. (7)–(9).
Here the user supplies the projector explicitly. This is an
Electrolites approximation. The
[ORCA 7 OrbWin](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
controls in [the orbital-window benchmark](M3_TD_WINDOWS.md#validation)
specify ranges of orbitals. They cover the rectangular singles limit.

The singles coefficients in [CIS(D)](M3_CIS_D.md) are the expanded
vector Px with the usual restricted or unrestricted normalization.
For [double hybrids](M3_DH_TD.md) use the expanded X+Y or X with
the original response metric. As in
[Rhee and Head-Gordon, Eqs. (1)–(10) and (21)–(26)](https://digital.library.unt.edu/ark:/67531/metadc925761/m2/1/high_res_d/949213.pdf),
the singles coefficients and the summation indices for intermediate
double excitations have distinct roles. The choice here is to retain
the existing CTss, CTos, CUss, CUos contractions and denominators on the
full orbital lists, with zeros only in the supplied singles amplitudes.
The selected excitation energy enters the shifted denominators. The
pole checks therefore still include combinations of omitted singles.

The mask is tied to the chosen canonical orbitals. A change of basis
within a degenerate sector can change the subspace. Different α and β
masks can break the spin symmetry of a closed-shell limit. Inspect
⟨S²⟩ where available and verify the identities of closely spaced or
disconnected roots. Existing limits on references,
spin, convergence, positive gaps, poles and [LC conventions](M3_DH_TD_LC.md)
apply. No selection of individual double excitations, perturbative
restoration of omitted singles, gradients or corrected intensities is
included.

## Numerical checks

[The independent control](../benchmarks/td_pair_mask.py) constructs
spin-resolved AO transition densities. It builds the rectangular
response with four-center integrals or separate three-center integrals
and metrics, plus an independent UKS kernel integration for both
restricted and unrestricted KS references. It forms a principal
submatrix, diagonalizes it with a general eigensolver, normalizes both
blocks and embeds each eigenvector with zeros. A
[determinant calculation](../benchmarks/td_window_fci.py) uses these
independent coefficients to check every doubles channel. On GPU the
host control reads the actual device orbitals. Both production solvers,
the residual and the doubles contractions run on the device.

The 45 cases per backend cover H₂O singlets and triplets and doublet
NH₂, each with conventional, RI-J and RI-JK reference integrals. For
each spin and fit, there are five methods comprising HF TDA, B2PLYP
TDA and full response, and WB2PLYP TDA and full response. The orbital
basis is 6-31G and the doubles basis is def2-SVP/C. The water mask
retains 11 of 15 pairs. The NH₂ masks retain 6 of 12 α pairs and 6
of 10 β pairs, with a fully excluded α row and β column. Each solver
checks 90 bare roots. The 36 full response roots are checked with both
projections. All entries below are maximum absolute differences in Eh.
The runs used PySCF 2.13.0 and GPU4PySCF 1.8.1.

| Quantity | CPU | A100 |
|---|---:|---:|
| Principal response matrix | 4.10e-10 | 4.10e-10 |
| Bare root vs independent diagonalization | 6.91e-11 | 6.93e-11 |
| Residual against the independent principal block | 7.38e-11 | 7.38e-11 |
| Residual against the backend action | 1.44e-14 | 5.61e-15 |
| Unscaled CTss, CTos, CUss, CUos against determinants, X+Y | 1.05e-11 | 1.05e-11 |
| Same, X alone for full response | 9.06e-12 | 9.04e-12 |

For the same 45 cases, the maximum residual component **outside**
each selected space ranged from 0.0182 to 0.0792 Eh in the native
X,Y normalization. This illustrates that the roots solve a projected
problem. The residual on omitted pairs is not an energy error estimate.

[CPU tests](../tests/test_td_pair_mask.py) cover exact one-pair
solutions, different permutations of both axes, the fully retained
limit, spin-adapted closed-shell limits, an entirely excluded spin
channel with independent FCI ⟨S²⟩, pole checks and nonconvergence.
[CUDA tests](../tests/test_td_pair_mask_gpu.py) include device boolean
arrays, malformed amplitudes, a conventional LC parent with the NoRI
doubles option and checks against the independent principal blocks.

[The larger controls](../benchmarks/td_pair_large.py) retain 568 of
584 pairs for (H₂O)₂/def2-TZVP and 517 of 532 for NH₂·H₂O/def2-SVP.
Both CPU and A100 used automatic iteration for the four lowest CIS
and full TDHF roots. Full TDHF here checks only the solver. The GPU
calculation starts SCF from the converged CPU density to stay on the
same branch. Across both molecules and devices the dense and iterative
roots agreed within 1.29e-14 Eh, the selected residual norms were
below 7.62e-10 Eh and CIS(D) components agreed within 6.20e-12 Eh.
Narrowing each TDA mask to exactly 512 pairs triggered automatic
dense diagonalization. Both nested spectra satisfied the TDA min-max
bound.

## Reproduction

The tests and benchmarks run from the repository root. The small
benchmark reports maximum component errors and the residual on
excluded pairs. The large benchmark exercises both sides of the
automatic solver cutoff.

```bash
python -m pytest -q tests/test_td_pair_mask.py
python -m benchmarks.td_pair_mask
python -m benchmarks.td_pair_large
python -m pytest -q tests/test_td_pair_mask_gpu.py
python -m benchmarks.td_pair_mask --gpu
python -m benchmarks.td_pair_large --gpu
```
