# Analytic gradients and relaxed densities of DF-EOM-SF-CCSD

The module `electrolites.ueom_sf_grad` differentiates one isolated
spin-flip target on a converged molecular `DFUCCSD` reference. The energy
includes the HF energy, the CCSD correlation energy and the spin-flip
eigenvalue. The implementation uses the GPU DF-UCCSD solver and its
orbital response kernels. For a path or geometry optimization,
use the [tracked gradient scanner](M3_UEOM_SF_SCANNER.md).

## One geometry

```python
import numpy as np
from pyscf import gto, scf
from electrolites.dfuccsd import DFUCCSD
from electrolites import ueom_sf_grad as sf

mol = gto.M(atom='N 0 0 0; H .03 .8 .62; H 0 -.82 .59',
            spin=1, basis='sto-3g', verbose=0)
mf = scf.UHF(mol).run(conv_tol=1e-12)
cc = DFUCCSD(mf)
cc.conv_tol, cc.conv_tol_normt, cc.max_cycle = 1e-12, 1e-10, 160
cc.kernel()
result = sf.kernel(cc, index=1, delta_ms=-1)
print(result.energy, result.excitation, result.gap)
print(result.gradient)

pairs = cc.eomsf_pairs(3, delta_ms=1)
density = sf.from_pairs(cc, pairs, index=0, density_only=True)
c = np.asarray(cc.mo_coeff)
dao = c @ np.asarray(density.dm1) @ c.swapaxes(-1, -2)
print(np.einsum('sij,xji->x', dao, mol.intor_symmetric('int1e_r', comp=3)))
```

* `delta_ms=-1` converts an alpha electron to beta and `+1` does the
  reverse. This specifies a projection change. Neither the solver nor the
  gradient spin-adapts the target. A negative `excitation` is allowed.
* `kernel` uses a zero-based index in the requested direction. It solves
  through the next neighbour by default, when available. Optional `nroots`
  must cover the index. `conv_tol=1e-12` sets the EOM energy tolerance.
* `from_pairs` uses the row index of the supplied
  [SpinFlipPairs](M3_UEOM_SF_LEFT.md), including for merged spectra.
  It rechecks both eigenvalue equations for **every** row against the
  current Jacobian, along with spin support and biorthogonality. This
  allows a separate tracking routine to select the row. Recompute HF,
  CCSD and pairs after any geometry or active-space change.
* Both calls reject a same-direction separation at or below
  `gap_tol=1e-7` Hartree. The `gap` covers the computed rows only, with
  infinity for no other row in the same sector. Use enough roots to
  bracket the target. A gap in a truncated calculation cannot certify
  the absence of a missing neighbour. Opposite directions can be exactly
  degenerate because the perturbations here conserve spin projection.
* `energy`, `excitation`, `gap`, `right_residual`, `left_residual` and
  `density_error` are in Hartree. `gradient` is the **total** nuclear
  derivative in Hartree/Bohr with shape `(natm, 3)`. The last printed
  vector in the example is the electronic position expectation in Bohr.
  For a dipole, reverse its sign and add the nuclear contribution.
* `dm1` contains two symmetric host arrays in the full MO basis of
  `cc.mo_coeff`, including frozen occupations and the HF reference.
  Their traces are $N_\alpha+\Delta M_s$ and $N_\beta-\Delta M_s$.
  For symmetric AO perturbations $h^\sigma+\eta V^\sigma$, the total
  energy derivative at zero field is
  $\sum_\sigma\mathrm{Tr}(C_\sigma D_\sigma C_\sigma^T V^\sigma)$.
  The density includes CC amplitude and HF orbital response.
  [Ordered unrelaxed densities](M3_UEOM_SF_DENSITY.md) serve a separate
  purpose, including transition analysis. `density_only=True` retains
  both response solves, skips nuclear derivative integrals and returns
  `gradient=None`.

## Stationary derivative

[Levchenko, Wang and Krylov, J. Chem. Phys. 122, 224106 (2005)](https://doi.org/10.1063/1.1877072)
derive the [spin-orbital treatment](https://iopenshell.usc.edu/pubs/pdf/jcp-122-224106.pdf)
for HF references. Equation (24) sets up the stationary functional,
Eqs. (44)–(50) give the amplitude response and Eq. (51) onward the
orbital response. For CC residuals $F(T)$, Jacobian $J=\partial_T F$,
and a pair with $L^T R=1$, the part before orbital constraints can be
written as

$$
\mathcal L=E_{\mathrm{HF}}+E_{\mathrm{corr}}(T)
 +Z^T F(T)+L^T J R-\omega(L^T R-1).
$$

All dots here use independent packed coordinates. In a full spin-orbital
array the doubles dot has a factor of $1/4$. The reference and $Z$
conserve $M_s$. The stored rows $L,R$ have the same definite spin change,
with $L$ acting as a de-excitation in the bra. In this sector the scalar
component of $R$ vanishes. The response equation in the native UCCSD
amplitude space is

$$
J_0^T Z=-\partial_T E_{\mathrm{corr}}-b, \qquad
b^T p=L^T F''(T)[R,p]
$$

for every spin-conserving amplitude variation $p$. No ground-state
Lambda solution is required.

**Spin projection.** Form $X=T+R$ and $Y=Z+L$ in the order
$[o_\alpha,o_\beta,v_\alpha,v_\beta]$. The four SF doubles blocks
carry all fermionic permutations. Let $P_0$ retain only spin-conserving
components. In a CCSD density polynomial $G(X,Y)$ affine in $Y$, any
surviving term without $L$ contains zero copies of $R$. A surviving
term with $L$ contains exactly one copy. Consequently

$$
P_0 G(T+R,Z+L)=G(T,Z)
 +P_0 \partial_T\big[G(T,L)-G(T,0)\big][R].
$$

This computes the one-body and three-index densities in one evaluation
of each polynomial. It also explains why mixed spin directions in a
single input row are invalid. Reciprocal scaling of the two rows leaves
the result unchanged.

The same selection rule extracts the derivative of the homogeneous
Lambda action $A$ evaluated at $(T+R,L)$. As in the
[spin-conserving gradient](M3_EOM_GRAD.md#equations), this CCSD action
away from the amplitude solution contains an extra singles term
$\sum_{jb}L_{ij}^{ab} F_j^b$. Its first variation uses
$(JR)_1=\omega R_1$. Thus

$$
b_1=P_0\left[A_1(T+R,L)-\omega\sum_{jb} L_{ij}^{ab}R_j^b\right],
\qquad b_2=P_0 A_2(T+R,L).
$$

**Implementation.** The full antisymmetric spin tensors occupy one
like-spin contraction channel of the DF-UCCSD kernels. The other
channel is an uncoupled zero block of minimum nonempty size. The
physical Fock matrices and fitted factors are spin diagonal in the
first channel. Only the contractions use this storage convention.
The EOM pairs and the iterative $Z$ solve always use their physical
active spaces. Source intermediates are released before solving for
$Z$, and the one-time Lambda action streams three-virtual intermediates.

The [DF-UCCSD response](M2_DFUCCSD_GRAD.md) handles frozen rotations,
orbital relaxation, overlap, three-centre integral and Coulomb metric
derivatives. `density_error` is the signed difference between the
amplitude-relaxed density contraction and $E_{\rm corr}+\omega$.
High-spin ROHF uses the existing
[semicanonical ROHF-CCSD derivative](M2_ROCCSD_GRAD.md) with its
[spatial orbital response](M2_ROMP2_GRAD.md). The ROHF extension keeps
the occupied–virtual spin Fock blocks and freezes the shared core before
semicanonicalizing. The doubly occupied, singly occupied and virtual
spaces satisfy $(F_\alpha+F_\beta)_{vd}=0$,
$(F_\alpha)_{vs}=0$ and $(F_\beta)_{sd}=0$. Independent displaced
ROHF energies below test this choice.

## Scope and numerical limits

* Use a converged real collinear canonical UHF or high-spin ROHF
  reference, with exact or fully fitted HF exchange and Coulomb terms.
  The closed-shell UHF limit is allowed. Each spin needs active occupied
  and virtual orbitals. Use nonrelativistic molecules with point nuclei
  in vacuum and standard HF integrals. Custom Hamiltonians, solvent,
  effective core potentials, spin–orbit coupling and frozen virtual
  orbitals are outside the implementation.
* UHF supports spin-dependent sets of frozen occupied orbitals.
  ROHF uses a shared integer count of lowest doubly occupied orbitals.
  The code rejects singular frozen–active denominators below $10^{-9}$
  Hartree and checks the canonical orbital conditions. A stable HF
  reference and an isolated real eigenvalue remain necessary. Near a
  defective or degenerate root an individual derivative can be ill
  conditioned. For a complete isolated semisimple cluster use the
  [derivative matrices](M3_UEOM_SF_DEGENERATE.md) in a single spin sector.
* The amplitude response uses `cc.max_cycle` and the tighter of
  `cc.conv_tol_normt` and $10^{-10}$. The orbital response uses the
  DF-UCCSD solver with `z_tol=1e-9`. The underlying PCG solver can
  warn and retain a stalled relative residual below $10^{-6}$. Check
  warnings and convergence when tighter derivatives matter.
* Device storage depends on the total active spin-orbital counts $o,v$
  and the number of auxiliary functions $P$. Two expanded doubles
  tensors, fitted factors and their matching accumulator alone need
  $16[(ov)^2+(o+v)^2 P]$ bytes. The runtime checks this lower bound.
  Allow extra space for native CC arrays, the EOM subspace, response
  intermediates and virtual slabs. The two-electron density is contracted
  with fitted factors in blocks.

## Reproducing the checks

Run from the source tree with the package on the Python path. Give each
CPU energy worker a single BLAS and OpenMP thread.

```bash
python -m pytest -q tests/test_ueom_sf_grad.py
python -m benchmarks.ueom_sf_grad --cpu stencils.json --workers 8
python -m benchmarks.ueom_sf_grad --gpu stencils.json
python -m pytest -q tests/test_ueom_sf_grad_gpu.py
python -m benchmarks.ueom_sf_grad_molecules --ch2-cpu ch2.json --workers 4
python -m benchmarks.ueom_sf_grad_molecules --ch2-gpu ch2.json
python -m benchmarks.ueom_sf_grad_molecules --dipoles
python -m benchmarks.ueom_sf_grad_molecules --barrier default
python -m benchmarks.ueom_sf_grad_molecules --barrier larger
python -m benchmarks.ueom_sf_grad_molecules --rounding default
python -m benchmarks.ueom_sf_grad_molecules --rounding larger
```

The validation used PySCF 2.13.0, GPU4PySCF 1.8.1 and CuPy 14.0.1 on
an A100 with 40 GB of memory. The CPU algebra tests differentiate
independent PySCF GCCSD residuals
twice, away from a CC solution. They cover both directions, a general
dual vector, the singles correction and reciprocal changes of scale.
A separate H₂ test evaluates the fully polarized determinant directly
using the exact reference Fock matrix and fitted two-electron integrals.

The small-molecule [energy archive](../benchmarks/data/ueom_sf_grad_pyscf.json)
is generated with PySCF. The CPU reference explicitly builds every
column of its right spin-flip Jacobian, identifies the sectors by
unpacking the basis and diagonalizes each block. At every displaced
geometry or field the HF, DF-UCCSD and EOM equations are solved again.
Uniform DIIS scaling keeps small residuals above the host linear
dependence cutoff. H₂ uses direct CC iteration. The ROHF spin probes
enter the two Fock matrices separately while retaining the full
one-electron perturbation in the energy.

### Coordinate and field derivatives

The small tests use STO-3G, def2-SVP-RI for correlation,
all Cartesian coordinates, three Cartesian position operators and one
real symmetric random AO perturbation in each spin separately. For
each perturbation the four displaced energies enter the centred
fourth-order derivative, with steps 0.0005 Bohr and 0.0002 atomic units
for geometry and fields, respectively. A preliminary 0.002 Bohr step
gave a noisy check of translation on the higher-spin NH₂ surface, so
the final coordinates use the smaller step. The labels in the archive
denote the following references.

| Case | HF | Frozen occupied indices (zero based) | Lowering index | Raising index |
| --- | --- | --- | --- | --- |
| `uhf` | NH₂ UHF | none | 1 | 0 |
| `rohf` | NH₂ RI-ROHF | shared 0 | 1 | 0 |
| `frozen` | NH₂ RI-UHF | alpha 1, beta 0 | 0 | 1 |
| `unequal` | NH₂ UHF | alpha 1 only | 1 | 0 |
| `h2` | H₂ UHF | none | 0 | 0 |

The RI-HF calculations use Weigend fitting for both Coulomb and
exchange. The two H₂ roots have the same energy and opposite spin
directions. GPU tests also cover reuse of external rows, inconsistent
spin labels, stale energies, loss of biorthogonality, failure to
converge $Z$, changing the frozen space and preserving the caller's
integrals and Lambda caches.

The archive contains five centres, 168 geometry displacements and
100 field perturbations. Maxima over both directions and all tested
components were as follows. Energy and gradient errors are in Hartree
and Hartree/Bohr, respectively. Field errors compare the contraction of
`dm1` to total energy derivatives in atomic units.

| Case | Total energy error | Gradient error | Field error |
| --- | ---: | ---: | ---: |
| `uhf` | 2.27e-13 | 1.04e-9 | 1.86e-9 |
| `rohf` | 3.91e-13 | 1.06e-9 | 1.08e-9 |
| `frozen` | 4.19e-13 | 8.81e-9 | 2.28e-8 |
| `unequal` | 1.99e-13 | 5.54e-9 | 1.32e-8 |
| `h2` | 1.27e-14 | 1.65e-12 | 2.57e-12 |

Across these ten states the largest absolute density reconstruction
error was 1.67e-12 Hartree. The largest right and left residuals were
1.94e-10 and 7.05e-10 Hartree. The maximum absolute component in the
sum of nuclear gradients was 1.40e-14 Hartree/Bohr. The corresponding
torque was 1.53e-11 Hartree.

### Methylene

[Table VII of Nanda and Krylov (2016)](https://doi.org/10.1063/1.4967860)
gives low-lying SF energies and dipoles. Footnote a specifies orbital
relaxation for the dipoles. The benchmark follows the
[methylene spectra](M3_UEOM_SF_LEFT.md#methylene-spectra) with exact
UHF, all-electron cc-pVTZ and cc-pVTZ-RI. The molecule lies in the $xz$ plane
with both H atoms at negative $z$. At the triplet geometry the bond
length is 1.0775 Å and the angle 133.29°. The overlap with the normalized
spin-lowering singles vector identifies the triplet partner. The next root, assigned to the
lowest closed-shell singlet, was 0.93848 eV above that partner with
a total $z$ dipole of −0.56302 atomic units. The tabulated values are
0.94 eV and −0.6 atomic units.

The independent [CH₂ energies](../benchmarks/data/ueom_sf_grad_ch2_pyscf.json)
use PySCF right actions and a nonsymmetric Davidson iteration on each
of nine geometries or fields, including the origin. The displacement
direction is the unit vector parallel to
$[(0,0,-2),(0.5,0,1),(-0.5,0,1)]$ in C, H, H order. The steps are
0.001 Bohr for geometry and 0.0002 atomic units for a $+\eta z$
one-electron potential. The analytic directional derivative was
0.0597502928 Hartree/Bohr, within $1.4\times10^{-10}$ of the finite-difference
derivative. The electronic position derivative was −1.0513767712,
within $1.3\times10^{-9}$ atomic units. These are direct energy checks
independent of the reporting precision in the paper.

The `--dipoles` check repeats this comparison for all four states
at four geometries. The table gives **calculated** total $z$ dipoles
in atomic units. The triplet partner is identified by its overlap with
the normalized spin-lowering singles vector. The remaining columns are
in increasing energy order within the geometry. At geometry a the
triplet partner is the second root.

| Geometry | Triplet partner | Other 1 | Other 2 | Other 3 |
| --- | ---: | ---: | ---: | ---: |
| X | −0.24200 | −0.56302 | −0.31510 | −0.13521 |
| b | −0.22040 | −0.48567 | −0.28276 | −0.14184 |
| a | −0.28468 | −0.68199 | −0.39546 | −0.16032 |
| c | −0.07491 | −0.10143 | −0.09282 | −0.10085 |

All 16 values round to the one decimal place reported in Table VII.
The largest absolute difference from the printed values was 0.0420
atomic units. Two roots at geometry c have the same printed energy
and dipole, so this comparison cannot distinguish their assignments.

### Cyclobutadiene

[Levchenko, Wang and Krylov (2005), Fig. 1 and Sec. III](https://iopenshell.usc.edu/pubs/pdf/jcp-122-224106.pdf#page=9)
give rounded geometries and an electronic automerization barrier. The
benchmark uses all 28 electrons, cc-pVTZ on carbon, cc-pVDZ on hydrogen,
140 spherical AOs, a triplet UHF reference with exact integrals and
the lowest lowering root. The rectangle has C–C distances 1.551 and
1.344 Å, C–H distance 1.081 Å and an H–C–C angle of 134.9° to the
long bond. The square uses the first entry of the figure, 1.440 and
1.080 Å for C–C and C–H.

The rectangular reference has $B_{1g}$ symmetry. The leading flip
$B_{3g}\to B_{2g}$ has magnitude 0.928 and gives an $A_g$ target.
The square reference has the triplet $A_{2g}$ assignment. The
carbon $p_z$ projection of the singles flips has relative characters
$(-1,-1,+1)$ under $C_{4z}, C_{2x}, i$, consistent with a $B_{2g}$
flip to $B_{1g}$. The frontier two-by-two block has norm 0.945.
For both structures the spin-lowering projection of the first root
was below $10^{-10}$ and the second was above 0.96. These checks test
the target assignment without assuming an exact spin eigenfunction.

| Correlation auxiliary bases C / H | Functions | Rectangle max component | Square max component | Barrier (kcal/mol) |
| --- | ---: | ---: | ---: | ---: |
| cc-pVTZ-RI / cc-pVDZ-RI | 380 | 3.2053e-4 | 4.5410e-4 | 7.65292 |
| cc-pVQZ-RI / cc-pVTZ-RI | 648 | 2.9671e-4 | 4.4327e-4 | 7.64572 |

The gradients are maximum absolute Cartesian components in Hartree/Bohr.
The barrier is the square minus rectangular total energy, without a
zero-point correction. The paper reports 7.6 kcal/mol at optimized
geometries. The two fitted results at the printed coordinates differ
from it by +0.05292 and +0.04572 kcal/mol. Only the larger fit rounds
to 7.6. Changing the fit shifts the barrier by 0.00720 kcal/mol and
individual gradient components by up to $2.38\times10^{-5}$
Hartree/Bohr. This comparison alone cannot separate residual fitting
and geometry errors.

**Local geometry check.** The rectangle has four symmetry-allowed
in-plane coordinates. The benchmark steps each bond length by 0.0005 Å
and the H–C–C angle by 0.05°, half a unit in each last printed digit.
Symmetry leaves four independent Cartesian derivatives, $x,y$ for one
carbon and its attached hydrogen. The changes in these components form
a four-by-four linear system for cancelling the original residual.
The code checks the symmetry relations for all atoms, recomputes the
electronic state and gradient at the predicted point and uses the same
slopes for a second correction.

| Auxiliary functions | First shift in half units, long, short, C–H, angle | Recomputed maximum (Hartree/Bohr) |
| ---: | --- | ---: |
| 380 | +0.4543, −0.2573, +0.8228, −0.3597 | 3.81e-7 |
| 648 | +0.4654, −0.1992, +0.8438, −0.3669 | 2.98e-7 |

For each of the eight single-coordinate increments across the two fits,
the energy change agrees with the average of the two endpoint gradients
dotted into the Cartesian displacement to within 3.15e-10 Hartree.
This checks energy and derivative consistency over small displacements.

Both linear systems had a condition number of 8.24. The second
calculation used each first residual with the original slopes. The
resulting fitted geometries and maximum absolute Cartesian gradients
are shown with extra digits for reproducibility.

| Functions | Long C–C (Å) | Short C–C (Å) | C–H (Å) | H–C–C (°) | Max gradient (Hartree/Bohr) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 380 | 1.551226845 | 1.343871709 | 1.081411368 | 134.88206557 | 1.10e-9 |
| 648 | 1.551232433 | 1.343900638 | 1.081421869 | 134.88170682 | 8.04e-10 |

All four parameters stay inside the rounding intervals on each fitted
surface. This supports compatibility with the printed geometry. It cannot recover
the original optimizer's coordinates or establish stability to
symmetry-breaking distortions.
