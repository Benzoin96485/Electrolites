# Nonorthogonal CI for spinor Kramers pairs

A single determinant and its time reverse can give a strongly
orientation-dependent doublet. `spinor_noci.solve` mixes determinants
obtained from different spin axes, spin rotations or both. The method
uses one common electron space and includes all time reverses. It
provides a finite variational model for an odd number of electrons.
It is independent of the scalar ORCA X2C driver.

The [generator-coordinate study of g tensors, Eqs. 11–14](https://arxiv.org/pdf/2210.12009#page=7)
motivates sampling and pairing. Here the generators use
[molecular Dirac–Coulomb Hartree–Fock](M6_X2C_SPINOR.md) and a
projector onto a common positive-energy space. The choice of projector
is part of the Hamiltonian. Different projectors need separate
convergence checks.

## Example

```python
import numpy as np
from pyscf import gto
from electrolites import x2c_spinor as sp, spinor_noci as ci

angle = np.deg2rad(109.62/2)
y, z = 1.1056*np.array([np.sin(angle), np.cos(angle)])
mol = gto.M(atom=[("O", (0., 0., 0.)), ("H", (0., y, z)), ("H", (0., -y, z))],
            spin=1, charge=1, basis="cc-pvdz", verbose=0)
axes = sp.scan_axes(mol, conv_tol=1e-13, conv_tol_grad=1e-10)  # gpu=True for A100
ref = axes["lowest"]
others = [x for x in axes["states"] if x is not ref]
x = ci.solve(ref, others)
print(x.energies, x.overlap_eigenvalues, x.projection_singular_values)
d = x.doublet(atoms=[0])
print(d.principal_magnitudes, d.hyperfine[0].A)
print(x.magnetic_response(10., [0., 0., .5]).moment_mu_b)
r = ci.solve(ref, others, rotations=[[0., np.pi/2, 0.], [-np.pi/2, 0., 0.]])
for cutoff in (1e-4, 1e-6, 1e-8, 1e-10):
    t = r.rediagonalize(cutoff)
    print(t.rank, t.energies[0], t.projected_residual, t.full_residual,
          t.doublet(frame="pair").principal_magnitudes)
```

`scan_axes` supplies starting axes. Their directions can change during
optimization or converge to the same solution. Identity is always
included. Each additional rotation is a vector in radians with length
equal to the spin rotation angle. The solver applies it to **every**
seed. The matching time-reversed determinant follows each generator
in the overlap and Hamiltonian. The `generators` array holds the occupied
raw spinors. `density(bra, ket)` returns a raw RKB transition density
for two CI roots. `operator(raw)` returns all matrix elements of an
arbitrary raw one-body operator. See the
[doublet conventions](M6_SPINOR_DOUBLET.md) for units and phase choices.

## One electron space for all determinants

Take the positive electronic eigenspace of a time-reversal invariant
four-component matrix. With `projector="mean_field"` this is the Fock
operator built from the average of the **reference** density and its
time reverse. Adding other seeds leaves it unchanged. `projector="core"`
uses the Dirac one-body Hamiltonian alone. Both choices use a finite
no-pair approximation. Mixing spinors optimized with unrelated
negative-energy spaces could otherwise introduce variational directions
outside a chosen electron space.

Strip the unitary polar factor of the large block to identify the
electronic frame and check that its isometry \(U\) intertwines time
reversal in the two bases. Let \(S_4\) be the RKB metric. For each input
determinant with occupied matrix \(C\), form \(U^\dagger S_4 C=L s R^\dagger\)
and use \(LR^\dagger\) as the orthonormal projected orbitals. By default
a singular value below 0.9 aborts the calculation. The singular values
describe each projection separately. A pair of mixed CI wavefunctions
has no single occupied overlap, so `doublet().overlap_singular_values`
is `None`. Spin rotations act on the orthonormal two-component
coordinates before mapping back to RKB.

## Singular overlaps and paired roots

For each bra and ket take the occupied-overlap SVD \(W=U_w s V_w^\dagger\),
rotate the two sets as \(A=C_aU_w\), \(B=C_bV_w\), and write
\(\eta=\det(U_w V_w^\dagger)\), \(D_i=b_i a_i^\dagger\). Use
\(p_i=\prod_{k\ne i}s_k\) and \(p_{ij}=\prod_{k\ne i,j}s_k\) for distinct
indices. Then
\[
 S_{ab}=\eta\prod_i s_i,\quad D_{ab}=\eta\sum_i p_i D_i,
\qquad
 H_{ab}=E_\mathrm{nuc} S_{ab}+\mathrm{Tr}(h D_{ab})
       +\tfrac{\eta}{2}\sum_{i\ne j}p_{ij}
       \mathrm{Tr}\big(D_i (J-K)[D_j]\big).
\]
See [nonorthogonal Slater–Condon rules](https://arxiv.org/pdf/2101.10944#page=13).
The first and second complementary minors handle one and two missing
overlaps. The regular rows share a potential, using \(p_{ij}=p_j/s_i\)
only for \(s_i\ge0.1\). Self-interactions cancel. For all other rows
compute products directly, including exact zeros. Hermitian and
anti-Hermitian parts use separate batched real Pauli kernels. The first
cofactors stay in occupied coordinates so a transition density does
not require storing all CI-root AO densities.

Each time-even matrix obeys \(M_{\bar a\bar b}=M_{ab}^*\) and
\(M_{\bar a b}=-M_{a\bar b}^*\) for adjacent time reverses. A pair
has zero internal overlap and Hamiltonian coupling. Canonical
orthogonalization keeps overlap eigenvalues greater than `cutoff`
times the largest one. The default is 1e−8. The generalized solve
subtracts a common energy first and explicitly pairs each retained
eigenvector with its time reverse. The small dense eigensolves, overlap
SVDs and final operator matrices use the host. The raw generators,
cofactors, integral contractions and transition densities use the
reference backend.

Use `projected_residual` for the retained eigenproblem and
`full_residual` for the maximum residual in the original determinant
coordinates. The second can be much larger after truncation.
A cutoff that splits a Kramers pair or gives an inaccurate retained
space raises an error. `doublet(pair=...)` requires an isolated pair
within that space. `magnetic_response` uses all retained levels in the
linear Zeeman Hamiltonian. The default field derivative uses common-origin
RKB. See [moving basis derivatives](M6_NOCI_LONDON.md) for London phases,
magnetic balance and the overlap correction between different roots.
Higher electronic states, orbital relaxation and field-quadratic
operators are absent from this thermal response.

## Reproducible checks

The [benchmark](../benchmarks/spinor_noci.py) uses complex spherical
spinor integrals. It expands the generators in the full positive
determinant basis and applies signed annihilation operators once and
twice on each column. This bypasses the occupied-overlap SVD, all
cofactor products and the real Pauli contraction.

* At \(c=12\) the three sampled H₃ spin orientations on the minimal
  basis have a rank-six variational energy of −1.5567799533 Eh. Taking
  every occupation and time reverse recovers the independent 20-state
  CI limit of −1.5813768223 Eh on CPU and A100. This is a finite-basis
  CI limit in the chosen positive projector.
* H₃ with a p shell, LiH₂ and BH₂ span 364, 2002 and 3432 determinants.
  In the CPU and A100 checks the raw generator Hamiltonians agree to
  3.39e−13 Eh, the diagonalized matrices to 2.10e−10 Eh and the signed
  Zeeman elements to 7.02e−12. The transformed energies are more
  sensitive to conditioning than the raw Hamiltonians.
* Independent CPU and A100 axis optimizations and rotations of H₂O⁺
  and NH₂ on cc-pVDZ and cc-pVTZ agreed on the retained ranks. Across
  all four generator choices the lowest energies agree to 1.07e−13 Eh,
  principal g values to 1.89e−10 and hyperfine magnitudes to 8.08e−8 MHz.
  The joint cc-pVTZ calculation for H₂O⁺ used 58 spatial orbitals.
  Observed times for three SCFs were 42.41 s on a CPU core and 18.95 s
  on an A100. Forming and solving the joint CI and computing doublet
  properties after the previous three choices took 18.77 and 0.146 s
  respectively. On cc-pVDZ the host SCFs were faster.

For the H₂O⁺ geometry in the example, use the same
[geometry source as the projected TDA controls](M3_SOC_PROJECTED_MAGNETISM.md)
and cc-pVTZ. The following shifts are \(10^6(|g_i|-2)\). The Dirac
model omits the free-electron anomaly. These are a sensitivity check.
The electronic Hamiltonian and treatment of the field differ from
the GHF study.

| Generator set | Rank | Shift 1 | Shift 2 | Shift 3 |
| --- | ---: | ---: | ---: | ---: |
| One pair | 2 | −18341.4 | −6454.7 | −218.7 |
| Three freely optimized axes | 6 | −269.0 | 4280.9 | 15401.2 |
| One seed and two spin rotations | 6 | −6242.8 | −2963.7 | 18038.8 |
| Three seeds, each also rotated twice | 14 | −273.9 | 3933.5 | 15758.0 |

For the last set the **same** raw matrices give the following results.
The principal values remain sensitive even where the total energy
changes little. The default cutoff alone cannot establish convergence.

| Relative threshold | Rank | Ground energy (Eh) | Shift 3 | Projected residual (Eh) | Full residual (Eh) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1e−4 | 6 | −75.6973319775 | 10566.4 | 5.23e−14 | 3.06e−5 |
| 1e−6 | 10 | −75.6973332381 | 15352.0 | 7.22e−12 | 4.91e−5 |
| 1e−8 | 14 | −75.6973332981 | 15758.0 | 1.72e−9 | 1.74e−5 |
| 1e−10 | 18 | −75.6973333547 | 15814.3 | 1.38e−8 | 8.59e−12 |

```sh
python -m pytest tests/test_spinor_noci*.py
python -m benchmarks.spinor_noci --exact
python -m benchmarks.spinor_noci --label b --gpu
python -m benchmarks.spinor_noci --scan water --basis cc-pvtz
python -m benchmarks.spinor_noci --scan nh2 --basis cc-pvdz --gpu
```
