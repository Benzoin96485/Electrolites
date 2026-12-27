# Direct CI for the final MR-EOM spectrum

The [MR-EOM driver](M5_MR_EOM.md) defaults to dense diagonalization.
To solve selected low roots without storing the full determinant or
spin-projected Hamiltonian, set `ci_solver="direct"`. The amplitude
solver and the final CI solver are independent choices.

```python
from benchmarks import mr_eom_water_fci
from electrolites import mr_eom

roots = {0: 3, 1: 1}
anchor = mr_eom_water_fci.reference("def2-SVP")
mc = mr_eom.cis_orbitals(anchor, roots, frozen=1).casci(6, 6)
mc.max_memory = 950  # decimal MB
out = mr_eom.kernel(mc, roots, frozen=1, algebra="spatial",
                    tol=1e-9, diis_space=45, max_cycle=150,
                    ci_solver="direct", ci_tol=1e-10)
print(out.e_tot, out.ci_info)
more = out.diagonalize({0: 4, 1: 3})
```

The second solve reuses the transformed Hamiltonian and the previous
CI solver settings. Each spin has independent diagnostics in `ci_info`.
`operator_bytes` counts the pair matrices, removal map and determinant
diagonal. It excludes the projector, vectors, scratch arrays and the
preceding amplitude solve. `ci_tol` is the absolute Euclidean residual
in Eh for each requested root, with default $10^{-9}$. Failure to reach
it within `ci_max_cycle` iterations (default 100), loss of orthogonality
or a stalled search raises an exception. The dense route keeps
`ci_info=None`.

## Common two-hole residues

For $N>1$, remove occupied positions $j<k$ in the alpha-then-beta
determinant order. The sign is $(-1)^{j+k-1}$ with zero-based indices.
Group the remaining $N-2$ strings $R$ by their core, active and virtual
electron counts for each spin. For each group take the union of the
allowed pairs $p<q$ that restore a selected determinant. In the signed
removal matrix $L_{D,(pq,R)}$, every column has at most one nonzero
and every row has exactly $\binom{N}{2}$. Pauli-forbidden columns
remain empty. All strings with the same population share one pair
matrix. In spin orbital notation it is

$$
K_{pq,rs} = \langle pq\Vert rs\rangle +
\frac{h_{pr}\delta_{qs} + h_{qs}\delta_{pr} -
      h_{ps}\delta_{qr} - h_{qr}\delta_{ps}}{N-1}.
$$

Each electron has $N-1$ possible spectators. This accounts once for the
one-body term. The two-body contraction retains only the simultaneous
electron interchange and Hermiticity symmetries of the transformed
integrals. The stronger permutation symmetries of bare Coulomb integrals
are unnecessary. The action is $L\,(\bigoplus K\otimes I_R)\,L^T$.
A single electron uses the selected one-body matrix directly.

The implementation enumerates exactly the requested hole and particle
classes, including different choices for different spins. It uses the
same sparse $S^2$ projector and determinant order as the dense route.
It supports determinants wider than 64 bits. The reference principal
block still returns **all** its eigenvalues, with the fixed closed
orbitals folded into the core potential and constant. The spin-projected
block Davidson iteration uses the projected determinant diagonal for
preconditioning. Every initial trial has a reproducible random component
to reach states in different spatial symmetry sectors. A thick restart
retains the low Ritz vectors. The final residual check applies the
Hamiltonian to each lifted vector in the selected determinant basis.

This is an exact factorization for the selected CI classes. The
amplitude model and excitation truncations remain approximations.
A small residual alone cannot certify that the targeted roots include
all lower states. For difficult or nearly degenerate systems compare
additional roots and independent starting spaces.

## Verification

The [driver](../benchmarks/mr_eom_direct.py) checks 152 choices of spin,
level and excitation classes (368 roots) against dense diagonalization of
the same transformed operator. Maximum differences are $2.31\times10^{-14}$
Eh for the final roots, $1.39\times10^{-13}$ Eh for the CAS submatrix and
$1.12\times10^{-11}$ for the oscillator strengths. A synthetic
threefold-degenerate lowest eigenspace has no support on the lowest
diagonal configurations. All three roots are recovered. The
[tests](../tests/test_mr_eom_direct.py) also compare one- and
two-electron cases, half-integer spins and wide strings with explicit
Slater–Condon actions.

For [formaldehyde with 72 correlated MOs](M5_MR_EOM_SPATIAL.md) the
12 roots at U from CC and CCPT agree with dense CI within
$1.57\times10^{-13}$ Eh. Oscillator strengths agree within
$3.25\times10^{-12}$. This compares the two diagonalizations with
identical amplitudes, orbitals and integral tensors.

### Water, CAS(6,6) with the frozen oxygen 1s

The example uses the [CIS virtual rotation](M5_MR_EOM_CIS.md) and equal
weights over three singlets and one triplet. The original 23 correlated
MOs and [independent FCI spectrum](M5_MR_EOM_NEWTON.md) are unchanged.
The following numbers use the default KM equations for CC.

| Final level and spin | Determinants | CSFs | Operator (MB) | Iterations | Largest residual (Eh) |
| --- | ---: | ---: | ---: | ---: | ---: |
| U singlet | 10,600 | 3,745 | 4.413 | 24 | 6.76e−11 |
| U triplet | 6,855 | 5,187 | 3.108 | 22 | 5.27e−11 |
| T singlet | 40,425 | 13,034 | 17.199 | 24 | 6.95e−11 |
| T triplet | 27,391 | 19,404 | 12.659 | 23 | 4.66e−11 |

With 950 MB allowed, both T and U pass the array preflight. The dense
route reserves at least $96\,N_\mathrm{det}^2$ bytes per spin, before
the temporary removal joins. This alone is 10.79 GB for U singlets.
The earlier dense path was rerun with a larger budget for U. The maximum
energy difference is $4.27\times10^{-14}$ Eh and the largest oscillator
strength change is $3.63\times10^{-13}$. At T a separate Slater–Condon
CSR builder stores 38,510,325 and 23,413,621 entries. A Lanczos solve
with independent random starts agrees within $1.43\times10^{-13}$ Eh
and the absolute vector overlaps agree with unity within $10^{-7}$.

At U the signed errors against FCI for $S_0,S_1,S_2,T_1$ are
$(-0.814,0.128,-1.162,0.773)$ mEh. The largest absolute excitation
error is 1.587 mEh. The corresponding T errors are
$(1.610,1.777,2.762,4.849)$ mEh. These are specific reference and
basis choices. They do not establish a general accuracy bound.

## Cost and reproduction

The storage estimate includes the projected eigensolver and padded
residue blocks. When an allowed domain is large but almost full, many
padded entries can be zero. The direct route can become slower or use
more storage for small spaces with many closed orbitals. The quartic
integrals, amplitude solver and full CAS submatrix retain their own
limits. The command-line verification allocates additional memory for
the independent dense or sparse matrix **after** the direct solve.
Use Linux CPU compute nodes with at least 20 GB for these checks.

```sh
python -m pytest -q tests/test_mr_eom_direct.py
python -m benchmarks.mr_eom_direct classes
python -m benchmarks.mr_eom_direct --check dense
python -m benchmarks.mr_eom_direct --level T --check lanczos
python -m benchmarks.mr_eom_direct CH2O_def2-TZVP --check dense
python -m benchmarks.mr_eom_direct CH2O_def2-TZVP --method CCPT --check dense
```

## CUDA CI and repeat solves

With `ci_solver="direct-cuda"`, CuPy keeps the two CSR directions of
the spin and pair maps, the pair matrices, and the Davidson vectors on
one CUDA device. The host builds the maps, diagonalizes the small Ritz
matrix and checks every converged vector by an independent CPU action
in the determinant basis. Both direct modes reuse one $S^2$ decomposition
for each distinct number of singly occupied sites at fixed $M_S$.
In increasing alpha-string order a doubly occupied spectator contributes
two exchange signs, so its position cannot change the block. The
original class and determinant order is retained.

Use a CUDA-matched CuPy installation. Device array storage is checked
separately against available CUDA and pool memory, with 32-bit sparse
indices. Library workspace, fragmentation and other processes may
reduce the largest usable space. A device memory failure raises an
exception. Reference construction and properties still run on the CPU.
The amplitude solver is independent of the CI backend. For device
products in the Newton equations, see
[Newton–Krylov](M5_MR_EOM_KRYLOV.md).

On a Perlmutter A100 node, with three BLAS threads, rediagonalizing the
same water Hamiltonian and checking overlaps against the initial CPU
solution gave the following wall times in seconds. Each measurement
includes the two spin spaces, construction of maps, data transfers and
host verification. Orbital selection and amplitude solves are excluded.
"First" is the first call to the timing loop after obtaining the host
reference, followed by three repeats. The CUDA context starts inside
its first call.

| CC level | CPU first | CPU median | A100 first | A100 median | max energy difference (Eh) |
|---|---:|---:|---:|---:|---:|
| U | 0.545 | 0.544 | 1.956 | 0.311 | 7.11e−14 |
| T | 6.325 | 6.347 | 2.311 | 0.841 | 8.53e−14 |

The smaller U case costs more on the first GPU call. The T-level
Lanczos check of the device results gives a maximum independent
energy difference of $9.95\times10^{-14}$ Eh.

A separate capacity check starts from the formaldehyde def2-TZVP
geometry in the [spatial comparison](M5_MR_EOM_SPATIAL.md). It selects
virtual orbitals by CIS with three singlets and three triplets, and
enlarges the CAS to (6,6) for a U-level CCPT calculation with two frozen
cores. The final six singlets and six triplets use 40,000 and 25,965
determinants. For a fixed transformed Hamiltonian, CPU and GPU agree
within $2.28\times10^{-13}$ Eh and $7.03\times10^{-13}$ in oscillator
strength. All absolute vector overlaps exceed $1-10^{-12}$. This
calculation changes the reference from the ORCA benchmark. Its smallest
final reference weight is only 0.03855. The iterative CC variant with
18 DIIS vectors still has a T residual of 0.0182 after 100 cycles.
Neither matching backends nor converged CI establishes the quality of
this enlarged reference.

```sh
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
python -m pytest -q tests/test_mr_eom_direct*.py
python -m benchmarks.mr_eom_direct --check timings
python -m benchmarks.mr_eom_direct --level T --check timings
python -m benchmarks.mr_eom_direct --level T --cuda --check lanczos
python -m benchmarks.mr_eom_direct expanded --method CCPT --cuda --check host
```
