# Shared external orbitals in FIC-NEVPT

The standard `fic_nevpt` calculation diagonalizes each target's Fock
matrix separately within the correlated inactive and virtual spaces.
For an explicit state average, `external_fock='shared-diagonal'`
instead uses each target's diagonal elements in the pseudocanonical
orbitals of the ensemble. This reproduces the prescription following
Eq. 8 of [Kempfer, Sivalingam and Neese, JCTC 21, 3953–3967 (2025), p. 3955](https://doi.org/10.1021/acs.jctc.4c01735).
The default remains `external_fock='state'`.

```python
from benchmarks.fic_nevpt_shared import reference
from electrolites.fic_nevpt import fic_nevpt

mc, record = reference("beh2")
for i in range(len(mc.ci)):
    opts = dict(order=6, root=i, nfrozen=record["nfrozen"])
    target = fic_nevpt(mc, **opts)
    shared = fic_nevpt(mc, **opts, external_fock="shared-diagonal")
    print(i, shared.energies[2:], target.energies[2:] - shared.energies[2:])
    print(shared.shared_info)
```

The example builds CASCI states at the archived CASSCF orbitals. Both
PySCF `state_average_` and `state_average_mix_` CASCI or CASSCF objects
are supported. The reference must supply real, normalized, converged,
spin-pure CI roots and fixed nonnegative weights summing to one. Root
indices follow PySCF order. Use `density_fit=mc.with_df` for an
[explicit common fit](M5_FIC_NEVPT_RI.md). The switch works with
either setting of `renormalize` and on CPU or GPU.
`shared.make_rdm1()` returns the normalized truncated-wavefunction
expectation. From third order, the
[analytic derivatives](M5_FIC_NEVPT_SHARED_RESPONSE.md) include
rotations of the common axes and can also follow the CI roots and
optimized state-averaged orbitals.

## Definition

Use the spin-summed AO densities $D_i$ of all CAS roots to build
$\bar D=\sum_i w_i D_i$ and write $F[D]=h+J[D]-K[D]/2$.
For each of the two external blocks $B$, let $U$ diagonalize
$C_B^T F[\bar D] C_B$. In the original block coordinates, the one-body
part used in the target $t$ Dyall operator is

$$
P_t=U\,\mathrm{diag}\!\left(\mathrm{diag}
    \left[U^T C_B^T F[D_t] C_B U\right]\right)U^T .
$$

The inner diagonal extracts a vector and the outer one builds a matrix.
The average defines the axes only. Substituting the eigenvalues of
$F[\bar D]$ changes the denominators, including in one-dimensional
blocks. The true Hamiltonian, active Hamiltonian, target reference,
CI expansion and SD metric are unchanged. The projected Dyall gaps
and the residual interaction $H-H_D$ use the same $P_t$. A frozen
inactive space remains separate throughout. There is no effective
Hamiltonian mixing the roots.

`shared_info` reports the weights, eigenvalues of the two average
blocks in hartree, the smallest gap within either block (`axis_gap`)
and the largest discarded target off-diagonal magnitude
(`max_off_diagonal`). A block with fewer than two orbitals has infinite
gap by convention. Within-block rotations of the input orbitals
leave the result invariant for resolved eigenvalues. At a degeneracy
the choice of axes is arbitrary. For instance, a two-dimensional
target diagonal $(a,b)$ rotated by 45 degrees has diagonal
$((a+b)/2,(a+b)/2)$, which gives a different projected operator when
$a\ne b$. Near such a degeneracy the rotation derivative also grows
as the inverse average eigenvalue gap. This implementation therefore
rejects gaps **at or below $10^{-7}$ Eh** in the correlated inactive
or virtual block, even when a particular target might happen to be
invariant. This numerical safeguard is separate from the Dyall gap,
the SD rank threshold and the gaps between CAS roots. The default
full target operator has no such restriction.

## Reproduction and controls

From the repository root, the existing archive and all nine new inputs
can be checked without an ORCA installation.

```sh
python -m benchmarks.fic_nevpt_shared
python -m pytest -q tests/test_fic_nevpt_shared.py
```

To regenerate the [new numerical archive](../benchmarks/data/fic_nevpt_shared_orca7.json)
with ORCA 7.0.0 on `PATH`, choose an unused scratch path and run

```sh
python -m benchmarks.fic_nevpt_shared --run "$SCRATCH/fic-nevpt-shared"
python -m benchmarks.fic_nevpt_shared --collect "$SCRATCH/fic-nevpt-shared"
```

All jobs used two equally weighted singlets in STO-3G, `NoRI NoCOSX`
and `NEVPTOrder 6` with renormalization omitted. The archive records
the actual inactive range, input, MO coefficients read from Molden,
printed correlation label, orders 0–6 and `WRef(C0)`. We use the
numbered contributions, since the label can say `FIC-NEVPT5(SD)`
even when a sixth-order contribution is present. CASCI in these fixed
orbitals reproduces both printed zeroth-order energies to $10^{-9}$ Eh.
The following values are maximum absolute differences from ORCA over
orders 2–6, in hartree for each root. Columns compare the full
target block, a control replacing it by the ensemble block, and the
target diagonal on the ensemble axes.

| Case | Root | Full target | Average | Shared diagonal |
| --- | ---: | ---: | ---: | ---: |
| Archived CH₂ (4,4) | 0 | 8.90e−8 | 1.04e−5 | 4.53e−10 |
| Archived CH₂ (4,4) | 1 | 5.50e−8 | 1.04e−5 | 4.97e−10 |
| Distorted CH₂ (2,2), one frozen | 0 | 3.02e−6 | 2.67e−5 | 4.65e−10 |
| Distorted CH₂ (2,2), one frozen | 1 | 2.63e−6 | 2.48e−5 | 4.42e−10 |
| Bent BeH₂ (2,2) | 0 | 3.16e−5 | 1.02e−4 | 4.03e−10 |
| Bent BeH₂ (2,2) | 1 | 1.01e−4 | 3.76e−5 | 4.62e−10 |
| H₂O (4,3) | 0 | 1.08e−4 | 1.30e−4 | 3.96e−10 |
| H₂O (4,3) | 1 | 1.02e−4 | 1.09e−4 | 4.32e−10 |
| H₄ (2,2) | 0 | 4.06e−10 | 1.11e−4 | 4.06e−10 |
| H₄ (2,2) | 1 | 4.60e−10 | 5.92e−6 | 4.60e−10 |

The full scan includes a rerun of the archived CH₂ system, its
frozen-core counterpart, distorted CH₂ (4,4) and (2,2) and a second
BeH₂ deck requesting `FrozenCore`. ORCA retained both inactive
orbitals for both BeH₂ decks. The latter is a duplicate control.
Over all 20 root records the largest shared-diagonal order error was
$4.97\times10^{-10}$ Eh, consistent with rounding to nine decimals.
The largest error in $\sqrt{c_0}$ was $4.85\times10^{-9}$. The two
archived CH₂ roots also have natural occupations. The largest errors
for the shared axes were $4.48\times10^{-9}$ and $4.20\times10^{-9}$,
respectively, compared to $1.87\times10^{-8}$ and $1.19\times10^{-8}$
for the full target operator. In H₄
and frozen-core CH₂ (4,4) both external blocks are scalar and the
full and diagonal prescriptions coincide.

The [determinant control](../benchmarks/fic_nevpt_shared.py) constructs
the average Fock matrix from the AO density and four-index integrals,
projects the target block back into the supplied MO axes, builds the
projected Hamiltonians from explicit determinants and extracts series
coefficients on a complex contour. For the full and diagonal target
blocks, the largest difference from production was below
$1.8\times10^{-15}$ Eh. The test suite also covers unequal weights,
mixed singlet/triplet roots, common RI integrals, renormalization and
arbitrary input rotations. This evidence supports a published
orbital-convention explanation for the historical difference. It
does not establish the behavior of every ORCA version or calculation.
