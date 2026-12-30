# SC, FIC and quasi-degenerate NEVPT2 on restricted active spaces (H01)

Use a spin-complete [RAS/ORMAS reference](M4_ORMAS.md) or the common
determinant list of a [selected CI](M4_SCI_NEVPT2.md). A single-state run
returns both the fully internally contracted (FIC) and strongly contracted
(SC) results. The quasi-degenerate (QD) driver builds one effective
Hamiltonian for the requested contraction.

```python
from pyscf import fci, gto, mcscf, scf
from electrolites import ormas
from electrolites.sci_nevpt2 import SCINEVPT2, SCIQDNEVPT2

mol = gto.M(atom='C 0 0 .1; H 0 .98 -.55; H .05 -.98 -.5',
            basis='sto-3g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
mc = mcscf.CASCI(mf, 4, 4)
mc.fcisolver.nroots = 3
mc = ormas.restrict(mc, [(1, 1, 2), (2, 0, 4), (1, 0, 1)])
s = mc.fcisolver
s.conv_tol, s.conv_tol_residual = 1e-13, 1e-10
s.max_space, s.max_cycle, s.lindep = 32, 200, 1e-20
fci.addons.fix_spin_(s, ss=0, shift=1.)
mc.kernel()
assert mf.converged and mc.converged
pt = SCINEVPT2(mc, root=2, gpu=False, pair_basis='ordered')
pt.kernel()
print(pt.e_tot, pt.e_tot_sc, pt.ndet)

for contraction in ('sc', 'fic'):
    qd = SCIQDNEVPT2(mc, states=[2, 0], contraction=contraction, gpu=False)
    qd.kernel()
    print(qd.b, qd.heff, qd.e_tot)
```

Both drivers default to the CPU for these references. `gpu=True` uses
CuPy for contractions and linear algebra. Determinant addressing and
string generation still use the host. `states` contains distinct zero-based
indices. Its order sets the rows and columns of `b` and `heff`. The
eigenvalues `e_tot` are in increasing order. Energies are in hartree.

## Construction

1. Convert each ORMAS coefficient into a coefficient on its alpha/beta
   determinant. Keep the active orbitals and the determinant list together.
   Inactive and virtual orbitals are canonicalized for each ket.
2. Keep the action of the **full** active Hamiltonian on a restricted
   vector. An eigenvector of the restricted CI generally has a nonzero
   residual outside that space. In particular,
   $\langle P^\dagger (H-E_0)Q\rangle =
    \langle P^\dagger [H,Q]\rangle +
    \langle P^\dagger Q(H-E_0)\rangle$.
   Dropping the last term (`rank='reduced'`) is a diagnostic. For each
   restricted CH₂ reference in the determinant test this changes FIC
   by more than $10^{-6}$ Eh. The default `rank='full'` retains it.
3. Transition strings are sums over an explicit union of determinants.
   Each absent coefficient on either side is zero. QD itself requires
   orthonormal roots of **one** determinant space. It rejects `tcut`
   truncation, which independently changes the reference of each root.
4. With $B_{IJ}=\langle I|H|\Psi_J^{(1)}\rangle$, use the same
   [QD-NEVPT2](../electrolites/mrpt2_multistate.py) symmetrization as for a complete
   space, $H_\mathrm{eff}=\mathrm{diag}(E_I)+(B+B^T)/2$.
   For SC the perturber at fixed external occupation is $P_e H|J\rangle$.
   For FIC keep the directions that survive the contracted metric
   threshold. In both cases phase changes of a root transform both axes
   of $B$ and preserve the spectrum.

This extension follows directly from determinant matrix elements and the
existing [Dyall contractions](M4_SCI_NEVPT2.md#sources). It introduces no
fitted ORCA parameter. It does not assign an ORCA RASPT2 label to these
quantities.

## Checks and convergence

Run `python -m pytest -q -rs tests/test_ormas_nevpt2.py`. The independent
small-space reference enumerates **all** determinants, groups them by
external occupation for SC and solves the projected equations for FIC.
For singlet, triplet and fixed-occupation CH₂ the per-class A–H tolerance
is $10^{-9}$ Eh for SC and $10^{-10}$ Eh for FIC. Three-root ORMAS and
selected-CI controls compare the unsymmetrized matrix itself to
$2\times10^{-9}$ and $10^{-8}$ Eh, respectively. The GPU tests compare
the host and device matrices and spectra to $4\times10^{-9}$ Eh.
Additional checks cover rotations within an occupation block, optimized
orbitals, permutations and phase changes.

The complete limit uses an asymmetric H₂O/6-31G CAS(6,6) with two
unconstrained three-orbital blocks. In a one-thread control, energy
tolerances alone gave agreement within $5\times10^{-13}$ Eh for the
three reference energies, yet the complete CI solver had flagged an
unconverged root. After phase alignment the third vector differed by
$1.30\times10^{-6}$ in norm. Its FIC correction differed by
$7.07\times10^{-5}$ Eh and the maximum SC-QD eigenvalue difference
was $1.27\times10^{-8}$ Eh. With the residual convergence and Davidson
settings above both solvers converged. The vector difference fell to
$1.12\times10^{-10}$ and both energy tests were within
$2\times10^{-12}$ Eh. In this comparison both FIC runs use
`metric='molcas'`, `thresh=1e-10` and `dthresh=1e-10`. Exclude near-zero
norms **before** scaling to avoid magnifying symmetry-forbidden directions.

## Limits

Use real, restricted spatial orbitals. Supply the same active orbital
order and determinant convention as in the CI. No invariance under
rotations that change the selected space is assumed. The full-rank
construction applies to a trial vector, but a restricted reference does
not inherit every positivity guarantee of complete-space NEVPT2.
Inspect `lowest` and the denominators. Storage still includes arrays with
six active indices. The independent controls establish the matrix
elements, without claiming native ORCA parity for this combination.
