# SC and FIC NEVPT2 from a sparse spin-adapted MPS projection

For a converged DMRG state concentrated on a small number of configuration
state functions (CSFs), `dmrg_csf` provides an alternative to the
[dense four-body calculation](M4_DMRG_NEVPT2.md). The output is the
energy of the **projected, renormalized** wavefunction and its correlation
correction. There is a separate, measurable loss from filtering the MPS.
A small DMRG sweep error alone says little about this loss.

## Use

Install the `selected-ci` extra for Numba and follow the [DMRG
setup](M4_DMRG.md) for the optional block2 worker. The latter can run in
its own interpreter. For one converged CASCI or CASSCF object `mc` using
`dmrg.DMRGCI`, keep the active orbitals in the order of the final sweep.

```python
from electrolites.dmrg_csf import project, DMRGCSFNEVPT2

pt = DMRGCSFNEVPT2(mc, root=0, cutoff=1e-4, max_discarded=1e-5,
                   max_det=200000, backend="cpu")
pt.kernel()
p = pt.projection
print(p.ncsf, p.nconfig, p.ndet, pt.n_interacting)
print(p.discarded_weight, p.dm1_error, p.dm2_error)
print(pt.e_mps, p.energy_shift, pt.e_ref)
print(pt.e_corr, pt.e_tot, pt.e_class)              # FIC
print(pt.e_corr_sc, pt.e_tot_sc, pt.e_class_sc)     # SC
```

For projection only, `project(mc.fcisolver, mc.ci, cutoff=1e-5)` returns
a `Projection`. For multiple roots pass one handle, e.g. `mc.ci[1]`.
`p.vector` is a normalized [SCIvector](M4_SELECTED_CI.md) in the
original orbital frame. A new call to `kernel` reads the MPS again.
`backend="gpu"` retains the CPU sweep, search, spin conversion and
sparse generation of products. The GPU accumulates the active strings,
contracts terms and solves the [large metric blocks](M4_MRPT_METRIC.md).

Both `e_tot` and `e_tot_sc` include `e_ref = e_mps + p.energy_shift`.
Fock, metric, denominators and numerator use the projected state
consistently. Exact and fitted references keep their own integrals.
The original one- and two-electron active tensors and the total energy
are checked independently. A stale orbital basis or saved energy
invalidates the calculation.

## Spin and coefficient conventions

[Zhai et al., p. 10](https://arxiv.org/pdf/2310.03920#page=10) describe
the depth-first extraction of large coefficients and the singlet
embedding. In the SU(2) solver, [sequential coupling](https://arxiv.org/pdf/1408.5039#page=6)
uses a left auxiliary spin $S$ and ends at zero. Codes 0 and 3 leave
the spin unchanged and add zero or two electrons. Code 1 increases
the intermediate spin by one half and 2 decreases it. They do not
specify alpha and beta occupations.

Write $j,m$ for **twice** the current angular momentum and projection.
Start at $(2S,N_\beta-N_\alpha)$ and select the $M_S$ component given
by the original electron counts. Each singly occupied orbital multiplies
the coefficient by the indicated numerator divided by $\sqrt{2(j+1)}$.

| Step | alpha | beta |
|---|---:|---:|
| $j\to j+1$ | $\sqrt{j+m+2}$ | $\sqrt{j-m+2}$ |
| $j\to j-1$ | $-\sqrt{j-m}$ | $\sqrt{j+m}$ |

Update $m$ by $+1$ or $-1$ after each choice. The fixed component
of the embedded singlet carries weight $1/(2S+1)$, so the physical
coefficient acquires a factor $\sqrt{2S+1}$. Preserve the root
tracking phase. Moving the alpha creators before all beta creators
adds one minus sign for each beta on an earlier orbital, including
when one site is doubly occupied. This last step fixes relative signs
across spatial occupations. Contributions from all retained paths
for a spatial occupation are added before normalizing the vector.
Even zero-amplitude spin partners are kept.

## Control of the approximation

* `cutoff` is a positive CSF **amplitude** threshold. With normalized
  path coefficients $c_i$, the retained weight is $w=\sum_i |c_i|^2$.
  The discarded norm squared $1-w$ must not exceed `max_discarded`
  (default $10^{-6}$, roundoff allowance $10^{-12}$). It is distinct
  from the last two-site discarded weight. Neither bounds the error
  of the correlation energy.
* The search caps the number of paths before expanding spin partners.
  If the full spin space exceeds the cap, the first threshold is at
  least $1/\sqrt{\text{cap}}$. At a lower threshold $t$ at most
  $(1-w)/t^2$ **additional** coefficients can appear. The search
  tightens the bound iteratively with a roundoff allowance. When it
  cannot guarantee the requested cap it raises a memory error. This
  conservative test can reject a sparse state near the limit.
* Each distinct spatial configuration with $d$ pairs and $s$ singles
  contributes $\binom{s}{N_\alpha-d}$ determinants. Their total must
  also fit `max_det`. The implementation checks spin, norm and the
  spin-summed densities, reporting the maximum absolute difference
  for each tensor. For a normalized projected pure state the trace
  distance to the original is $\sqrt{1-w}$. Each fixed spin operator
  product has norm at most one, so element errors above
  $4\sqrt{1-w}$ or $8\sqrt{1-w}$ for the one- and two-body spin sums
  flag a possible error, subject to roundoff.
* The truncated vector generally has a residual under the active
  Hamiltonian. The [full selected-CI Dyall contraction](M4_SCI_NEVPT2.md)
  retains that residual, including the determinants outside the retained
  list. The rank-reduced commutator, a second configuration cutoff,
  an independent energy shift and active orbital canonicalization
  are disabled. `max_det` limits the reference only. The interacting
  space and sixth-order tensors can still be large. `max_memory` checks
  a minimum working set, without bounding every host or GPU allocation.

The method uses real C1 MPS roots and 64-bit occupation masks (up to
62 active orbitals for projection). The PT2 calculation is limited
much earlier by memory and the metric dimension. Selected roots are
treated separately. Independent projections need not be orthogonal,
and cannot be inserted into a multistate calculation without further
work.

## Validation

The spin tests generate all paths for three and four electrons in four
orbitals. They check the dimension, Gram matrix, and the action of
$S^2$ in the full determinant space, including a triplet with $M_S=0$,
a negative projection and a quartet with $M_S=1/2$. Two-root transition
densities check the sign across roots and after reversing one root's
phase. For CAS(3,3) with a fit and CAS(4,4) without a fit, all eight
class energies for a threshold of $10^{-12}$ are compared to
[DMRG with the dense four-body tensor](M4_DMRG_NEVPT2.md) on CPU
and CUDA. A second check uses a deliberately truncated state in the
complete determinant list for the same spin projection.

### Sixteen active orbitals

The [benchmark](../benchmarks/dmrg_csf.py) uses eight neutral hydrogen
pairs, STO-3G plus a terminal p shell, and the [16-electron orbital
optimization](../benchmarks/dmrg_scf.py). The three virtuals allow
classes C and F. The closed-shell inactive space is empty. This checks
the large active contractions without testing every excitation class.

The optimized M=16 total was −9.070751644633 Eh in eight macroiterations.
After the sweep, rotate adjacent active orbitals to bonding and
antibonding combinations. Align the occupied RHF span projected into
the active space and its orthogonal complement with those two sets by
polar decomposition. No external orbital enters this rotation. A
fresh, fixed-orbital M=32 solve gives −9.070751648900 Eh and final
two-site discarded weight $2.95×10^{-12}$. The table is for that
single MPS using an A100. The reference shift is in µEh and the two
correlation corrections are in mEh.

| Amplitude cutoff | CSFs | Determinants | Interacting determinants | Lost weight | Reference shift | FIC | SC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | 58 | 107 | 402815 | 3.5052e−4 | 1201.038 | −4.804417 | −4.802947 |
| 0.0003 | 340 | 895 | 2174559 | 1.7099e−5 | 64.027 | −4.813317 | −4.812008 |
| 0.0001 | 819 | 2355 | 4965577 | 3.9638e−6 | 14.850 | −4.814492 | −4.813184 |
| 0.00003 | 1651 | 6967 | 10055287 | 6.7611e−7 | 2.863 | −4.814544 | −4.813232 |
| 0.00001 | 3505 | 14729 | 16596287 | 1.3199e−7 | 0.572 | −4.814541 | −4.813230 |

The final two FIC corrections differ by 2.88 nEh, while the reference
energy changes by 2.29 µEh. The tightest projected total is
−9.075565618345 Eh for FIC and −9.075564306536 Eh for SC. At the
last cutoff the maximum 1- and 2-RDM element differences from the
MPS are 6.33e−6 and 2.14e−5. These are convergence data within a
fixed basis, without an exact sixteen-orbital PT2 value.

Independent host and A100 runs, beginning with the orbital
optimization, agree within 5.33e−14 Eh in both total energies at
0.0001, 0.00003 and 0.00001. The maximum class discrepancy is
3.86e−16 Eh. The [metric check](M4_MRPT_METRIC.md) compares the
individual ranks.

Two controls separate the effect of orbital choice from MPS accuracy.

* With only the pair rotation (`--pair-only`), M=32 gives
  −9.070751648932 Eh. At 0.0001 it takes 6707 determinants and the
  shift is +24.845 µEh. The active span is unchanged.
* With the projected occupied frame, M=64 gives −9.070751648937 Eh.
  At 0.0001 and 0.00003 the SC and FIC corrections change by less
  than $8.0×10^{-12}$ Eh relative to M=32. The MPS is recomputed.
  The amplitude filter still dominates the change in the total.

```bash
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export PYSCF_MAX_MEMORY=14500
python -m pytest -q -rs tests/test_dmrg_csf.py
python -m benchmarks.dmrg_csf --gpu --cutoffs .003 .0003 .0001 .00003 .00001
python -m benchmarks.dmrg_csf --check-bonds 32 64 --cutoffs .0001 .00003
python -m benchmarks.dmrg_csf --pair-only --cutoffs .0001
```
