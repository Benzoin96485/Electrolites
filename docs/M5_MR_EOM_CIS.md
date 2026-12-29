# Choosing an MR-EOM reference with CIS natural orbitals

This is an optional way to construct a small closed-shell CASCI before
[MR-EOM](M5_MR_EOM.md). It ranks orbitals for a specified set of singlet
and triplet states. It does not implement an ORCA keyword. Existing
MR-EOM calculations and the separate [post-CAS pruning step](M5_MR_EOM.md#core-and-virtual-orbital-selection)
are unchanged.

```python
from benchmarks import mr_eom_water_fci
from electrolites import mr_eom

roots = {0: 3, 1: 1}
anchor = mr_eom_water_fci.reference("def2-SVP")
choice = mr_eom.cis_orbitals(anchor, roots, frozen=1)
print(choice.energies, choice.occupations)
print(choice.cas_weights(4, 4))
mc = choice.casci(4, 4)
out = mr_eom.kernel(mc, roots, frozen=1, algebra="spatial",
                    tol=1e-9, max_cycle=120, diis_space=45)
print(out.e_tot, out.excitation_ev)
```

Pass a converged molecular RHF or a solved restricted CAS with real MOs,
an even electron count and $M_S=0$. The first $N/2$ spatial orbitals
define a closed-shell determinant. A CAS supplies the orbital frame and
one-electron Hamiltonian. Its existing CI coefficients play no role in
the selection. The driver uses conventional molecular Coulomb integrals
and the supplied core Hamiltonian throughout. Density-dependent external
potentials, approximate two-electron integrals and orbital optimization
are outside this construction.

The spin keys are $S$. Count the ground state in the singlet block.
Spin counts can differ between orbital selection, `casci` and the final
spectrum. The CASCI arguments are the number of active orbitals followed
by the number of active electrons, as in PySCF. Chemical labels such as
CAS(6,4) put electrons first, so use `casci(4, 6)`. The default CASCI
repeats the CIS root counts with equal weights per root. Set
`roots={0: 1}` for a ground-state control. Supply the frozen count again
to `kernel`. Neither the total number of orbitals nor the frozen columns
change during construction.

## Determinant and rotation conventions

Let $i,j$ run over the unfrozen occupied orbitals and $a,b$ over
virtuals. Build the Fock matrix for the entire closed-shell determinant
including the frozen prefix. Relative to its energy the singles block is

$$
H^S_{ia,jb} = \delta_{ij}F_{ab} - \delta_{ab}F_{ji}
 + 2\delta_{S0}(ia|jb) - (ij|ab).
$$

Include the singlet reference row and column with coupling
$\sqrt{2} F_{ia}$. This term matters in a noncanonical CAS orbital frame.
For the $R$ selected normalized states write $X^r_{ia}$ for the singles
part. The spin-summed virtual density and occupied hole density are

$$
D_{ab} = R^{-1}\sum_{ri} X^r_{ia}X^r_{ib}, \qquad
Q_{ij} = R^{-1}\sum_{ra} X^r_{ia}X^r_{ja}.
$$

Diagonalize $D$ in descending order. By default leave the occupied block
intact. With `occupied=True` also diagonalize $Q$ in ascending order to
put the highest hole weights last. Each active window takes the last
occupied and first virtual columns. Exact and near degeneracies at the
cutoffs are rejected, within $10^{-9}$ Eh for the CIS root boundary and
$10^{-10}$ for a selected natural occupation boundary. Include a whole
degenerate group or choose a different window. A numerical null space
with no information from any excited state cannot select orbitals.
The CASCI checks convergence and the spin of each returned root.
A higher-spin intruder in a fixed-$M_S$ sector is an error.

In the rotated frame, `cas_weights` gives
$1-\sum_{ia\ \mathrm{outside\ CAS}}|X^r_{ia}|^2$ for each root, retaining
any closed-shell component. A low value indicates missing singles
character. A high value gives no bound on the error in a correlated
excitation energy. This diagnostic differs from the squared weight of
a fully correlated FCI state in the CAS, and from `state.ref_weight`
of the final transformed MR-EOM eigenvector. The tests build the same
singlets and spin-flip triplets from explicit determinants, check the
density blocks against their FCI one-particle density matrices, and
compare the weights with determinant minors of both orbital rotations.

The dense CIS solve stores two-electron blocks of order
$(n_\mathrm{occ}n_\mathrm{vir})^2$ and checks its array budget before
building J/K or transforming the integrals. The subsequent CASCI and
MR-EOM steps have separate limits. The helper accepts up to seven active
orbitals and requires both active electrons and active holes.

## Water with the same frozen oxygen 1s

The input orbitals and [FCI controls](M5_MR_EOM_NEWTON.md) are identical
to the competing-Newton-root test. All four variants below use CAS(4,4),
the same Hamiltonian, three singlets and one triplet in the final U space,
the default KM equations, and the same DIIS options shown above. GS
selects a single CASCI reference state and SA averages the four states.
The entries are the largest absolute error in an individual total energy
in mEh. A step name means that it exhausted 120 iterations.

| Orbital frame and ensemble | 6-31G CC | def2-SVP CC |
| --- | ---: | ---: |
| Input, GS | T | T |
| Input, SA | 75.782 | T |
| CIS virtuals, GS | 106.141 | SXD |
| CIS virtuals, SA | 2.658 | 2.791 |

For CIS virtuals with SA the signed errors for $S_0,S_1,S_2,T_1$ are
$(-0.201,-2.658,-1.690,-1.382)$ and
$(2.791,-1.803,-0.438,-0.529)$ mEh. Maximum excitation-energy errors
are 2.457 and 4.595 mEh. CCPT with that reference gives 5.399 and
7.168 mEh in excitation energies. With the separate `sxd_equations="orca7"`
option the iterative maximum total-energy errors are 2.566 and
2.963 mEh. These comparisons change the reference only. They do not
resolve the theoretical origin of the alternate SXD contractions.

Project the independently solved FCI vectors into the two active windows
using exterior powers of the orbital rotation. The minimum squared
norm over the four states changes from 0.505795 to 0.928452 on 6-31G
and from 0.122167 to 0.912123 on def2-SVP. For comparison, the smallest
CIS weights in the new windows are 0.998732 and 0.998103. The smallest
transformed MR-EOM reference weights are 0.968540 and 0.969269.

## Transfer checks and counterexamples

The six additional RHF cases in [the driver](../benchmarks/mr_eom_cis.py)
include an asymmetric H chain and distorted ammonia. For each, solve
FCI in the original unfrozen orbitals and check spin and the residual
of the unprojected Hamiltonian. Repeat in a single $M_S=0$ calculation
seeded with the closed-shell determinant and unconstrained random
vectors. Classify these roots by $\langle S^2\rangle$. The energies
of all targeted states agree within $1.28\times10^{-13}$ Eh between
the two calculations. For example, the first three singlets of H₆
occur at indices 0, 4 and 5 in the combined list.

The maximum absolute total-energy errors below are in mEh for the
iterative KM equations with equal-weight reference mixtures. LiH has two
singlets and one triplet, HF has three singlets and two triplets, and
the other cases have three singlets and one triplet. The HF window
includes both members of the perpendicular $\pi$ pair.

| Molecule | Basis | Frozen MOs | CAS(electrons, orbitals) | Input | CIS virtuals |
| --- | --- | ---: | --- | ---: | ---: |
| LiH | 6-31G | 0 | (2,3) | 1.467 | 1.560 |
| HF | 6-31G | 1 | (4,3) | 3.250 | 3.377 |
| H₄ | 6-31G | 0 | (4,4) | 0.987 | 0.747 |
| H₆ | STO-3G | 0 | (4,4) | 13.202 | 11.987 |
| NH₃ | STO-3G | 1 | (4,4) | 9.346 | 9.320 |
| H₂CO | STO-3G | 2 | (4,4) | 7.749 | 8.236 |

LiH needs an increased iteration budget. With CIS virtuals the T residual
is $1.04\times10^{-9}$ at 120 iterations. It passes $10^{-9}$ at 146
iterations with the same history space. A separate ground-state-only
LiH control in the input frame converges to an error of 2.49 Eh.
Convergence on its own is inadequate for choosing a reference.

In H₂CO the second excited singlet is almost absent in CAS(4,4).
With CIS virtuals its CIS weight is below $10^{-10}$, the corresponding
FCI weight is below $10^{-20}$ and the U-space reference weight is below
$10^{-20}$. Adding a virtual gives a CIS weight of 0.000014. Replacing
one active virtual by an occupied orbital, CAS(6,4), raises the CIS
weight to 0.990146 and the FCI weight to 0.933270. Alternatively, rotating
both occupied and virtual blocks in CAS(4,4) raises the CIS weight to
0.999986 and the FCI weight to 0.886848. That rotation **increases**
the largest absolute gap error from 9.215 to 11.674 mEh. Preserve
the occupied block by default and inspect the character of every target.

## Reproduction

Run from a checkout with one BLAS and OpenMP thread. The water calculation
uses the archived spectrum unless `--water-device` requests new FCI
vectors for the determinant projections. The larger calculation uses
one A100 with the environment in [the FCI notes](M5_MR_EOM_NEWTON.md).
The smaller $M_S=0$ arrays have only 245,025 entries per vector.
The driver retains no raw FCI vectors on disk.

```sh
python -m pytest -q tests/test_mr_eom_cis.py
python -m benchmarks.mr_eom_cis --full
python -m benchmarks.mr_eom_cis --rule orca7 6-31G def2-SVP
python -m benchmarks.mr_eom_cis --cycles 220 LiH
python -m benchmarks.mr_eom_cis --active 4 6 CH2O
python -m benchmarks.mr_eom_cis --active 5 4 CH2O
python -m benchmarks.mr_eom_cis --holes CH2O
python -m benchmarks.mr_eom_cis --water-device cpu 6-31G
python -m benchmarks.mr_eom_cis --water-device cuda def2-SVP
```
