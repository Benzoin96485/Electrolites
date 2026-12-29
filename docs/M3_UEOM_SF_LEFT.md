# Spin-flip DF-EOM-CCSD left and right eigenvectors

Use `DFUCCSD.eomsf_pairs` for low states with a definite change in
spin projection. A high-spin triplet with $M_s=1$ reaches the $M_s=0$
sector through `delta_ms=-1`. The solver also supports `delta_ms=1`
and merges the two spectra by default. This label specifies $\Delta M_s$.
It does not assign total spin $S$ or remove spin contamination.

```python
import numpy as np
from pyscf import gto, scf
from electrolites.dfuccsd import DFUCCSD

mol = gto.M(atom="C 0 0 0; H .05 .95 .52; H 0 -.96 .50",
            spin=2, basis="cc-pvdz")
mf = scf.UHF(mol).run(conv_tol=1e-13)
cc = DFUCCSD(mf.to_gpu(), frozen=1)
cc.conv_tol, cc.conv_tol_normt, cc.max_cycle = 1e-12, 1e-10, 160
cc.kernel()
p = cc.eomsf_pairs(4, delta_ms=-1)
print(p.energies, p.left_energies, p.delta_ms, p.groups)
print(p.right_residual, p.left_residual)
np.testing.assert_allclose(p.overlap, np.eye(len(p.energies)), atol=1e-9)
```

The [open-shell DF-CCSD driver](M2_DFUEOM.md) supports UHF and
semicanonical high-spin ROHF. Use the same active space on both sides.
`energies` gives the right Ritz energies in Eh relative to the reference
CCSD energy. `left_energies` gives the corresponding left Ritz values
before normalization. Small positive or negative energy differences are
possible. In particular, the spin-lowered member of a reference multiplet
can lie slightly away from zero in truncated EOM-CCSD.

`right` and `left` are NumPy arrays with one full packed vector per row.
One root still has a row axis. With $J$ the real packed Jacobian,

$$
Jr_k=\omega_k r_k,\qquad l_k^T J=\omega_k l_k^T,\qquad
l_i^T r_j=\delta_{ij},\qquad \|r_k\|_2=1 .
$$

`overlap` is `left @ right.T`. For a group of roots at indices `g`,
`right[list(g)].T @ left[list(g)]` gives its spectral projector.
A repeated root can have many equally valid bases. Compare the projector
or matrix elements summed over the group when individual vectors rotate.

## Single-side API

```python
wr, vr = cc.eomsf_ccsd(nroots=2)
wl, vl = cc.eomsf_ccsd(nroots=2, guess=vr, left=True)

sf = cc.EOMEESpinFlip()
imds = sf.make_imds()
mv, diagonal = sf.gen_matvec(imds, left=True)
w, v = sf.kernel(nroots=1, left=True, guess=[vr[0]], imds=imds)
print(sf.converged, np.linalg.norm(sf.l_matvec(v, imds) - w*v))
```

`left` is keyword-only and defaults to `False`. Both calls preserve
the [PySCF layout](https://pyscf.org/_modules/pyscf/cc/eom_uccsd.html).
One root gives a scalar and a one-dimensional vector. Multiple roots
give an array of energies and a list of vectors. Wrap a single guess
in a list. The low-level solver uses the combined spin-flip space,
normalizes each side independently and targets a supplied guess span
by overlap. A degenerate space can mix the two spin directions. Inspect
`sf.converged` on the EOM object, particularly after a targeted solve.
Use the paired API to resolve spin directions and enforce both residuals.
The separate `cc.eeccsd` driver that combines spin-conserving and
spin-flip roots continues to return right vectors only.

## Equation and metric

For $T=T_1+T_2$ converged on the reference determinant and
$\bar H=e^{-T}He^T$, the projection of $\bar H-E_{\rm CC}$ onto
spin-flipping singles and doubles gives $J$. The reference component
vanishes in either spin-flip sector. The left equation uses the same
projected operator acting on a bra. See
[Levchenko and Krylov, J. Chem. Phys. 120, 175 (2004)](https://iopenshell.usc.edu/pubs/pdf/jcp-120-175.pdf),
Eqs. (33) and (34), Appendix A, Eqs. (A4) through (A11) and Table V.
[Nanda and Krylov, J. Chem. Phys. 145, 204116 (2016)](https://iopenshell.usc.edu/pubs/pdf/jcp-145-204116.pdf)
give the two-sided equations in Eqs. (13) through (17) and the
commutator form in Eqs. (49) and (50).

For $\Delta M_s=-1$, use $i,j$ and $a,b$ for occupied and virtual
alpha orbitals, $I,J$ and $A,B$ for beta orbitals. The reverse sector
interchanges spins. Each packed coefficient multiplies one determinant.

| PySCF block in order | $\Delta M_s$ | Independent indices |
| --- | ---: | --- |
| `ab` | −1 | $iA$ |
| `ba` | +1 | $Ia$ |
| `baaa` | +1 | $Ijab$, $a>b$ |
| `aaba` | −1 | $ijAb$, $i>j$ |
| `abbb` | −1 | $iJAB$, $A>B$ |
| `bbab` | +1 | $IJaB$, $I>J$ |

The packed dot product equals the singles dot product plus one half
of each **unpacked** doubles contraction. Let $U$ scatter a packed
pair to its two positions with opposite signs and $P$ swap the pair.
Then $U^TU=2I$ and $UU^T=1-P$. In the transpose of a right output
antisymmetrized by $1-P$, the factor of two cancels the half weight.
On a right input, $U^T$ subtracts the exchanged component before
packing. These two operations occur at opposite ends of
`_ueom_sf_left._block`.

The right ladders act on doubles plus antisymmetrized $R_1 T_1$.
In the transpose, contract the bare ladders with the doubles bra,
add the dressing terms, then transpose the $R_1 T_1$ product into
the singles result. Both directions reuse the same contractions by
exchanging spin labels. The device implementation reuses the right
intermediates and batched fitted four-virtual contractions. It slices
three-virtual integrals along the occupied dimension. It never forms
a dense Jacobian or a four-virtual integral array.

## Root selection, normalization and failure conditions

`eomsf_pairs(nroots=1, *, delta_ms=None, conv_tol=1e-12, degeneracy_tol=1e-7)`
requires converged CCSD and at least one active occupied and one active
virtual orbital in each spin. It uses a block Davidson solve in each
selected sector, retaining only the three relevant blocks in its trial
space. Low diagonal singles and doubles seed the right solve separately.
When available, the lowering sector also starts from the normalized
singles vector $C_{\alpha,\mathrm{occ}}^T S C_{\beta,\mathrm{vir}}$.

The solver requests two additional right roots per selected sector,
up to its dimension. After sorting the merged energies, it forms
zero-based `groups`. Every member lies within `degeneracy_tol` (Eh)
of the **first** energy in its group. If the group containing the
requested cutoff reaches a search window edge, the solver expands
that window until it sees a higher neighbor or exhausts the sector.
This can return more than `nrequested` rows. Grouping never averages
energies or rotates the right vectors.

The left Davidson solve targets the span of the selected right vectors.
Within a spin sector, write $L_0$ and $R$ for the independently
unit-normalized rows and $B=L_0 R^T$. Solving $BL=L_0$ fixes the dual
basis even when the two solves choose different axes in a degenerate
space. Only the small overlap is inverted. Nearly degenerate but
distinct roots retain their own energies. A final application of both
actions in the **full** spin-flip space checks the dual transformation
and any leakage out of the chosen sector.

For $\epsilon=\min(10^{-9},\sqrt{\mathtt{conv\_tol}})$ the checks are

- Both Davidson solves require energy changes below `conv_tol` and
  residual norms below $\epsilon$. Every requested search root,
  including neighbors, must converge.
- Sorted energies must agree within $20\epsilon$ in each sector and
  $|(\omega_i^L-\omega_j^R) B_{ij}|\le5\epsilon$ for every pair.
- A smallest singular value below $10^{-8}\max(1,\sigma_{\max}(B))$
  fails the solve. The final overlap must agree with identity within
  $10^{-9}$ per entry.
- `right_residual` holds $\|Jr_i-\omega_i r_i\|_2/\|r_i\|_2$
  in Eh. `left_residual` holds $\|J^T l_i-\omega_i l_i\|_2/\|l_i\|_2$.
  The limits are $2\epsilon$ and $10\epsilon$ respectively, both
  using the **right** energy.

A failed check raises an exception. For a stalled solve, increase the
CC object's `max_cycle` or restrict the calculation to the required
spin direction. For a nearly singular overlap check the requested
manifold, CC convergence and sensitivity to `nroots`. A strongly
nonnormal or defective problem can lack a numerically stable dual.

**Limits.** This is a real, collinear, single spin-flip method.
Complex roots are outside its scope. The shared Davidson routine
considers Ritz values with imaginary parts below $10^{-3}$ Eh and the
paired solver requires the final real residuals above. A finite
starting space can miss a symmetry sector with negligible overlap.
The window check completes observed ties, without a variational
guarantee of spectral completeness. Compare more roots or target
the expected symmetry through the single-side guess API in difficult
cases. `EOM_DAVIDSON_HOST=1` streams the trial basis through pinned
host memory. The intermediates and at least one full sigma application
must still fit the device. Returned vectors and initial guesses need
host memory. Large groups can increase both costs.

Use [spin-flip property analysis](M3_UEOM_SF_DENSITY.md) for unrelaxed
target densities, spin transition orbitals and transition moments between
targets in one spin sector. Gradients, orbital relaxation and spin–orbit
mixing remain outside this implementation.
The [ORCA 7 EOM chapter](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/eom.html)
does not document an equivalent spin-flip EOM-CCSD solver.
[ORCA's collinear SF-TDA](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
uses a different excitation model. We use independent determinant
and spin-orbital checks and published EOM-SF-CCSD spectra below.

## Reproducing the checks

From the checkout with `PYTHONPATH=.` set, run

```sh
python -m pytest -q -s tests/test_ueom_sf_left.py
python benchmarks/ueom_sf_left.py --cpu
python -m pytest -q -s tests/test_ueom_sf_left_gpu.py
python tests/test_dfueom_solver.py
python benchmarks/ueom_sf_left.py --pairs
python benchmarks/ueom_sf_left.py --methylene
python benchmarks/ueom_sf_left.py --methylene --all-electron
```

The first two commands run on the CPU. The remaining checks use a GPU.
The measurements below used PySCF 2.13.0, GPU4PySCF 1.8.1, CuPy 14.0.1
and one A100-SXM4-40GB. Only the checks form dense matrices.

### Determinants and independent left equation

For an asymmetric doublet H₅/STO-3G, the CPU test constructs the
1,024-dimensional fermionic Fock space and builds all 61 excitation
columns directly from creation and annihilation operators. Of these,
45 lower $M_s$ and 16 raise it. With $P$ the orthonormal determinant
columns, the check uses $P^T e^{-T} H e^T P-E_{\rm CC}I$. In the fitted
case it combines the SCF Fock matrix with the fitted two-body
fluctuation potential. Largest elementwise discrepancies in Eh were

| Integrals | Left vs explicit projected transpose | Left vs PySCF right transpose |
| --- | ---: | ---: |
| Conventional | 1.67e−12 | 6.67e−16 |
| Fitted | 1.76e−12 | 6.67e−16 |

A separate transpose test uses unequal numbers of alpha and beta
orbitals and deliberately perturbed singles away from CC convergence.
A synthetic nonnormal matrix checks independent rotations inside a
repeated root next to another root $3\times10^{-8}$ Eh away, as well
as rejection of mismatched and rank-deficient left subspaces.

The benchmark also reconstructs antisymmetrized spin-orbital integrals
from the fitted factors. It builds the homogeneous part of the general
spin-orbital [PySCF GCCSD Lambda update](https://pyscf.org/_modules/pyscf/cc/gccsd_lambda.html)
using $D[U(L)-U(0)-L]$, where $U$ is the Jacobi update and $D$ contains
occupied-minus-virtual denominators. This checks the SF transpose
without evaluating a spin-flip right sigma. On all 61 columns of fitted
H₅ the maximum absolute difference was $1.78\times10^{-11}$ Eh.

### Device results against dense spectra

The device tests assemble the CPU PySCF right matrix at the same CC
amplitudes. A general nonsymmetric eigensolve gives the spectrum and
the left and right invariant subspaces for comparison. The cases cover
NH₂ UHF and ROHF, triplet CH₂ UHF, CH₄ and H₂ in the closed-shell
limit, all in STO-3G. They exercise noncontiguous frozen holes and
particles, single-row integral slices, mixed directions, pinned-host
and device Davidson bases and deliberate failure paths.

For symmetric methane, requesting three roots gives a pair at
0.60429388 Eh and the complete sixfold group at 0.66473064 Eh.
In the lowering sector alone a request for two returns four, after
expanding the initial search window. Displacing one H along Cartesian
$x$ by $2\times10^{-5}$ Å splits that sixfold level into three pairs.
A request for three gives four rows at the default $10^{-7}$ Eh and
eight rows at $10^{-4}$ Eh. Across these device tests the maximum
entrywise difference in the spectral projector was $1.82\times10^{-8}$
for the narrow window after displacement. The largest reported right
and left residuals were $5.22\times10^{-10}$ and $7.48\times10^{-10}$ Eh.

### Independently converged CC amplitudes

`--pairs` tests four lowering and two raising roots in each calculation,
24 in total. Both solvers use the same UHF or semicanonical ROHF
orbitals, with the 1s pair frozen, cc-pVDZ and cc-pVDZ-RI. PySCF
independently converges DF-UCCSD. We then apply its unrestricted
spin-flip right equation and its general spin-orbital Lambda equation
to the returned vectors. The table reports the full packed dimension
and maxima across six roots. Energy differences and normwise residuals
are in Eh.

| Molecule | Reference | Dimension | CC correlation energy difference | CPU right residual | CPU Lambda residual | Left/right energy difference |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NH₂ | UHF | 7889 | 3.46e−14 | 7.93e−10 | 4.34e−10 | 4.54e−12 |
| CH₂ | UHF | 5963 | 5.65e−13 | 2.15e−10 | 7.95e−10 | 2.09e−12 |
| NH₂ | ROHF | 7889 | 3.12e−13 | 3.49e−10 | 8.28e−10 | 1.55e−12 |
| CH₂ | ROHF | 5963 | 4.55e−13 | 1.01e−10 | 8.17e−10 | 1.04e−12 |

The largest entrywise error in $LR^T$ was $9.99\times10^{-16}$.
These residuals test each eigenpair independently of any root order.

### Methylene spectra

[Table VII of Nanda and Krylov (2016)](https://iopenshell.usc.edu/pubs/pdf/jcp-145-204116.pdf)
gives UHF EOM-SF-CCSD/cc-pVTZ energies at four FCI/TZ2P geometries.
The bond lengths and angles are tabulated together in
[Slipchenko and Krylov, J. Chem. Phys. 117, 4694 (2002), note 86](https://iopenshell.usc.edu/pubs/pdf/jcp-117-4694.pdf#page=15).
The benchmark places the molecule in the $xz$ plane, with $z$ the
bisector, and uses cc-pVTZ-RI for the CC integrals.

The comparison takes the four lowest lowering roots. It identifies
the $M_s=0$ triplet partner by its overlap with the normalized
spin-lowering singles vector, then shifts the zero of energy to that
root. The code requires one overlap above 0.8 and the others below
0.2. This is an assignment check for these geometries. The remaining
three gaps are compared in ascending order, without assigning
irreducible representations. The high-spin reference is the negative
of the spin-lowered energy in this convention.

The entries below give four energies in eV per calculation, starting
with the high-spin reference and followed by the three sorted gaps.
The study reports the energies to 0.01 eV. Its methylene description
does not separately specify the carbon core treatment, so the
comparison includes both choices.

| Geometry | C–H (Å) | H–C–H (deg) | Published | C 1s frozen | All electrons |
| --- | ---: | ---: | --- | --- | --- |
| X | 1.0775 | 133.29 | −0.01, 0.94, 1.52, 3.29 | −0.0169, 0.9351, 1.5226, 3.2885 | −0.0135, 0.9385, 1.5235, 3.2894 |
| b | 1.0748 | 141.56 | −0.02, 1.13, 1.48, 3.00 | −0.0194, 1.1217, 1.4738, 2.9926 | −0.0159, 1.1248, 1.4750, 2.9948 |
| a | 1.1089 | 101.89 | −0.01, −0.00, 1.74, 4.57 | −0.0132, −0.0075, 1.7377, 4.5732 | −0.0104, −0.0029, 1.7373, 4.5704 |
| c | 1.0678 | 170.08 | −0.03, 1.36, 1.36, 2.44 | −0.0310, 1.3572, 1.3600, 2.4297 | −0.0270, 1.3594, 1.3622, 2.4351 |

The maximum absolute deviation from the tabulated values was
0.0103145 eV with C 1s frozen and 0.0052245 eV with all electrons active. Reference
rounding, the core treatment and density fitting enter the comparison.
The overlap with the spin-lowering vector exceeded 0.987 for the assigned
partner and stayed below 0.006 for the other states. At geometry a
the partner was the **second** root in both calculations. At geometry c
the two gaps tabulated as 1.36 eV were separated by about 0.003 eV.
Both sets of calculations had maximum right and left residuals below
$5.5\times10^{-10}$ Eh. Spectra alone cannot verify left vectors, so the
determinant, Lambda and projector checks above are essential.
