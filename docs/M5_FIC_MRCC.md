# Experimental quadratic FIC-MRCC

**Literature checks pending.** This branch implements the finite-space model
described in [ORCA 7 §3.13.7](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html#fully-internally-contracted-mrcc-fic-mrcc).
It is an experimental result for small systems. Hold it outside the main
release pending verification against the original papers by
[Evangelista and Gauss (2011)](https://doi.org/10.1063/1.3559149) and
[Hanauer and Köhn (2011)](https://doi.org/10.1063/1.3592786). In particular,
the metric convention and the action of the retained cluster operator on
excited determinants need checking. The manual describes the relation to
scheme A of the second paper as an analogy.

```python
from pyscf import gto, mcscf, scf
from electrolites.fic_mrcc import fic_mrcc

mol = gto.M(atom='Li 0 0 0; H 0 0 3.1', unit='Bohr', basis='sto-3g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
mc = mcscf.CASCI(mf, 2, 2).run()
r = fic_mrcc(mc, nfrozen=0, conv_tol=1e-10)
if not r.converged:
    raise RuntimeError(r.residual)
print(r.e_ref, r.e_linear, r.e_quadratic, r.e_tot)
print(r.class_dimensions, r.reference_amplitude)
density = r.linearized_rdm1(ao_repr=True)
```

## Definition

Use a real restricted CASCI or CASSCF reference $`|0\rangle`$. `root` selects
a zero-based state for its own single-state solve. The spin-free generators
are $`E_{pq}=\sum_\sigma a^\dagger_{p\sigma}a_{q\sigma}`$. The cluster
operator consists of the [FIC-MRCI](M5_FIC_MRCI.md) products
$`V_P=E_{pq}E_{rs}`$ in classes A–H, including both products in class D.
The operator order in each product matters, especially when an active
index is repeated. All products act literally, without generalized normal
ordering. Symmetry-equivalent permutations are combined before contracting
with amplitudes. The operator list and the three classes with separate
contravariant projections were checked against Tables II and IV of
[Sivalingam et al. (2016)](https://doi.org/10.1063/1.4959029).

The shared metric solver groups products by external occupation. For
$`M_{PQ}=\langle0|V_P^\dagger V_Q|0\rangle`$ it retains eigenvectors
with eigenvalues above `thresh` (default $`10^{-6}`$) and scales by the
inverse square root of each eigenvalue. The existing Dyall rotation
inside the retained span supplies the iterative preconditioner. Call the
resulting matrix $`W`$. The code uses the same map for the projected
basis and the cluster coefficients,

```math
|B_i\rangle=\sum_P V_P|0\rangle W_{Pi},\qquad
T(x)=\sum_{Pi} V_P W_{Pi} x_i .
```

This choice sets the components in the discarded right singular directions
to zero. It also fixes the action of $`T`$ beyond $`T|0\rangle`$.
Invertible changes of the residual rows within a retained sector preserve
the zero of the projected equations. This observation alone does not
establish equivalence of two prescriptions for truncating the raw metric
or for forming the cluster operator.

For $`h=H-E_\mathrm{CAS}`$ in the correlated determinant sector, the code
evaluates the Baker–Campbell–Hausdorff expansion through the double
commutator,

```math
\begin{aligned}
b(x)&=\left(h+hT-Th+\tfrac12 hT^2-ThT+\tfrac12 T^2h\right)|0\rangle,\\
r_i(x)&=\langle B_i|b(x)\rangle,\\
E_\mathrm{corr}&=\langle0|[h,T]|0\rangle+
 \tfrac12\langle0|[[h,T],T]|0\rangle .
\end{aligned}
```

`e_linear` and `e_quadratic` report the two terms at the same final
amplitudes, in hartree. The full determinant action retains intermediate
states outside the contracted singles and doubles. Projection is applied
after the operator products. Each step preconditions the projected
residual by the Dyall gaps, bounding their absolute magnitudes from
below by 0.05 hartree. DIIS uses up to eight updates. `residual` is the
Euclidean norm before preconditioning. Convergence requires that norm
to be at most `conv_tol`.

`linearized_rdm1()` returns the spin-summed one-particle density of
$`(|0\rangle+T|0\rangle)/\sqrt{1+x^\mathrm{T}x}`$ with frozen pairs
restored. `reference_amplitude` is $`1/\sqrt{1+x^\mathrm{T}x}`$.
The density is a wavefunction expectation and does not include a
coupled-cluster adjoint or reference response.

## Practical bounds

- The full correlated determinant vectors and all one-body generator
  maps impose a small-system limit. The active space defaults to at
  most six orbitals, with fewer than 64 correlated orbitals in total.
  `max_memory` estimates working memory in MB, default 2000.
- Exact integrals are the default. Supply `density_fit=mc.with_df`
  for [one common Coulomb fit](M5_FIC_MRCI_RI.md). `nfrozen` counts
  initial doubly occupied inactive orbitals.
- `backend='gpu'` uses CuPy for amplitudes, sparse generator actions,
  contraction and density. AO integrals, metric eigensystems, address
  maps and DIIS coefficient solves use the host.
- The model uses the quadratic truncation only. It provides no triples,
  relaxed properties, state mixing or root tracking across geometries.
  Check convergence and the reference amplitude before interpreting
  results near small gaps.

## Independent validation

[The dense benchmark](../benchmarks/fic_mrcc.py) constructs literal
$`E_{pq}E_{rs}`$ matrices, including the frozen orbitals, from determinant
strings. It obtains the retained operator combinations by SVD of their
actions on the CAS state. The independent solver uses the full PySCF
Hamiltonian matrix, explicit dense commutators and a finite-difference
Newton iteration. A normalized determinant vector supplies the AO density.
In six STO-3G examples (two active spaces for H₄, H₅, LiH with and without
frozen core, and LiH⁺) the maximum absolute CPU errors were

| Quantity | Conventional | Weigend fit |
|---|---:|---:|
| CAS reference, Eh | 1.78e−15 | 2.67e−15 |
| Linear term, Eh | 1.10e−11 | 1.10e−11 |
| Quadratic term, Eh | 2.87e−13 | 2.87e−13 |
| Linearized AO density | 6.16e−11 | 6.16e−11 |

Tests also check active orbital rotations, zero external dimension,
memory limits, input validation and deliberate nonconvergence.

## Fixed-orbital ORCA 7.0.0 comparison

[The archive](../benchmarks/data/fic_mrcc_orca7.json) contains 17 inputs
and their exported orbitals. The [replay](../benchmarks/fic_mrcc_orca.py)
solves a new CASCI on each fixed MO frame. It uses the exact integrals
of PySCF and an amplitude tolerance of $`10^{-10}`$. There are 14 converged
native roots from 13 inputs, including two state-averaged LiH singlets,
CH₂ singlets and a triplet, the NH₂ doublet, frozen-core calculations
and the extra-virtual H₄ controls below. The duplicate CH₂ singlet
requests the linearized density in a separate run. The CPU differences
for converged roots were at most

| Quantity | Absolute difference |
|---|---:|
| Total energy, Eh | 9.12e−11 |
| Correlation energy, Eh | 7.77e−11 |
| Linearized reference amplitude (eight printed decimals) | 5.01e−9 |
| CH₂ linearized AO density from full precision occupations | 1.29e−10 |

`dimension` counts independent external directions. It can differ from
the native count of coefficients. For instance CH₂ CAS(2,2) has 124
independent directions. ORCA reports 129 coefficients and lists 24 IJAB
functions and 4 TUAB functions, where the independent ranks are 21 and
3. In IJAB, exchanging the virtual pair when both holes are the same
gives the identical generator product, accounting for three redundancies.
The listed native class counts sum to 128 before including the reference.
The rank difference alone gives no indication of an energy discrepancy.

### H₄ file-pointer failure

In four inputs, ORCA 7.0.0 printed `Error TMatrixContainers::AddMatrix -
Failed to set FilePointer` at `qcmatstore.cpp:2388` after the iteration
header, before the first FIC-MRCC update. The AUTOCI error termination
was visible in the log **even though the main process returned zero**.
The collector checks for normal termination, a convergence record for
each root, and agreement of the final energies. It omits the FIC-MRCC
energies for those failures. Their CASSCF orbitals and reference
energies remain usable for an independent calculation.

All H₄ examples use CAS(2,2). The rectangular structure has sides 2 and
2.3 bohr. Moving the fourth atom from (2, 2.3, 0) to (1.9, 2.3, 0.1)
gives the distorted structure. The ghost controls add a hydrogen basis
at (0.1, 0.3, 7.0) bohr with zero nuclear charge. Energies are in hartree.

| Archive key | Change from rectangular singlet STO-3G | Virtual orbitals | ORCA 7.0.0 | Electrolites |
|---|---|---:|---:|---:|
| `h4` | Baseline | 1 | File-pointer failure | −2.001470098484 |
| `h4-default` | Default rank and RDM screening settings | 1 | File-pointer failure | −2.001470098484 |
| `h4open` | Distorted | 1 | File-pointer failure | −2.011917620178 |
| `h4-triplet` | Triplet | 1 | File-pointer failure | −1.929630892616 |
| `h4-ghost` | Ghost | 2 | −2.001471965435 | −2.001471965505 |
| `h4open-ghost` | Distorted plus ghost | 2 | −2.011919382487 | −2.011919382485 |
| `h4-321` | 3-21G | 5 | −2.084999272593 | −2.084999272518 |

The baseline and distorted singlet failed on both shared scratch and
node-local memory storage. A rectangular FIC-MRCI control (replace
`CIType FIC-MRCC` by `CIType FIC-MRCI` and remove `D5TPre 0`) reached
−2.000236936095 Eh in ten iterations. The four FIC-MRCC failure cases
give total energies within $`2.32\times10^{-12}`$ Eh and linearized AO
densities within $`2.86\times10^{-11}`$ of the dense solver at those
orbitals. The data point to an AUTOCI problem with these small FIC-MRCC
inputs. A single virtual orbital is insufficient to explain it. LiH
CAS(2,4), BeH₂ CAS(2,3) and triplet CH₂ CAS(4,4) each have one virtual
orbital and all converged. The internal cause is unresolved.

## Reproducibility

```sh
python -m pytest -q tests/test_fic_mrcc.py
python -m benchmarks.fic_mrcc
python -m benchmarks.fic_mrcc --fit
python -m benchmarks.fic_mrcc_orca
```

Append `--gpu` to a benchmark for the CuPy production solve. The
independent dense reference remains on CPU. To regenerate the native
data, put ORCA 7.0.0 and `orca_2mkl` on `PATH` and run on a compute node
with a fresh scratch directory. The native AUTOCI step creates many
small transient files, so use node-local `TMPDIR` where available.

```sh
python -m benchmarks.fic_mrcc_orca --run "$SCRATCH/fic-mrcc-orca7"
python -m benchmarks.fic_mrcc_orca --collect "$SCRATCH/fic-mrcc-orca7"
```
