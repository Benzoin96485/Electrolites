# Lowest physical roots in restricted ADC(2)

A small residual checks an eigenpair. It cannot show that no lower
root has been missed. In restricted EE a zero residual can also occur
for a vector in the redundant part of the coordinate space. These
two problems require different checks. Both matter before comparing
an absorption or circular dichroism spectrum.

## Spin and rank in the solver

`adc_gpu.RADC` supports EE singlets and IP or EA doublets. Denote
the two-particle exchange by P. Restricted EE doubles have the metric
G = I − P/2. Only tensors with d(ijab) = d(jiba) are physical. Use
one independent entry for each simultaneous exchange orbit, duplicating
it with a factor 1/√2 for an orbit of size two. Let B perform this
embedding. Exchange in independent coordinates is again an involution.
Its even and odd sectors have weights 1/2 and 3/2. For IP, G = 2I − P
with P the hole exchange, and for EA it is the particle exchange.
The weights are 1 and 3. Singles have unit weight throughout. The
physical dimensions at o occupied and v virtual orbitals are

* EE, n + n(n+1)/2 with n = ov
* IP, o + vo²
* EA, v + ov².

The device action is `sqrt(G) B.T sigma(B invsqrt(G) u)`. Exchange
pairs share a doubles energy and this transformation preserves the
diagonal doubles block. The solver uses the existing PySCF sigma
contractions, along with the [CVS coordinate maps](M1_RADC_CVS.md)
without a core restriction. Maps are constructed one occupied pair
at a time with 32-bit indices when possible. Expanded results keep
the full PySCF dimensions and have unit norm in the restricted
spin metric even for `compute_properties=False`.

For at most 512 independent entries, reconstruct the entire symmetric
matrix from the singles columns and diagonal doubles. Check the
returned vectors against the original action. Larger blocks use
the symmetric [device solver](M1_UADC_GPU.md) with low diagonal
entries overall and within each rank, local deterministic mixed
probes and their off-diagonal images. It iterates the requested
roots **and two additional roots** when available, including their
residual corrections. User guesses are projected and supplement
the initial space. `max_space` may grow to accommodate initial
probes and a restart. Memory limits still apply. No reference to
the molecular point group is required.

Use `adc._adc_es.conv` and `residual` for the requested states.
`guard_energies`, `guard_residuals` and `guard_converged` on the
same object describe the extra roots. Check for degeneracies and
obtain complete groups before interpreting intensities. Failure of
a guard root produces a log warning. A converged guard improves
coverage without providing a mathematical guarantee for every
possible invariant subspace.

## Counting without the iteration

`radc_count.below` takes a completed real molecular PySCF or Electrolites
RHF parent, a scalar or sequence of thresholds in hartree and optional
`tolerance`, `block_size` and `max_memory`. It supports valence
ADC(2) and the [CVS projections](#core-projections) with frozen orbital
lists, conventional or fitted integrals.
Use a fresh solver for any change to orbitals, fit, molecule or model.
It regenerates integrals from the parent. It does not use custom
integrals passed only to the parent kernel. It reuses the reference
amplitudes and singles intermediate but never reads the reported roots
or vectors.

```python
import numpy as np
from pyscf import gto, scf
from pyscf.adc import radc
from electrolites import radc_count

mf = scf.RHF(gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g")).run(conv_tol=1e-13)
a = radc.RADC(mf)
a.method_type = 'ee'
a.kernel(nroots=3)
r = radc_count.below(a, [.800, .815, .825])
np.testing.assert_array_equal(r['count'], [5, 5, 7])
```

Write S for the signed singles block, D for the physical diagonal
doubles and C for the singles-to-doubles map in the original
spin-adapted representation. The whole IP action includes its
ionization sign. In orthonormal coordinates the lower left block
is √G Bᵀ C. Block elimination by **congruence** preserves inertia.
For a threshold t away from D the number strictly below t is

$$
 n_-(D-tI) +
 n_-\!\left(S-tI-C^T B\,G(D-tI)^{-1}B^T C\right).
$$

The code forms rows of C explicitly from `ovoo` and `ovvv`,
independently of the sigma routine. For EE with unequal holes,
the two simultaneous orders give `2 C − P C`. For equal holes,
C is symmetric and the spin weight is 1/2. Both virtual orders
contribute to the product, but each physical pole is counted once.
The shifted matrices are checked for symmetry before diagonalization.
`poles_below` is the first term. `pole_gap` and `schur_gap` are
the minimum absolute diagonal denominator and the smallest absolute
eigenvalue of the Schur complement at each shift. These diagnostics
are in hartree. The latter is not an eigenvalue error bound. Shifts
within the specified clearance of a pole or a singular Schur block
are rejected. Move such thresholds to either side and repeat.

This is a separate, potentially expensive check. With n singles, m
doubles and k thresholds the main cost is O(kmn² + kn³) and the
shifted matrices take O(kn²) storage. EE uses virtual slabs of
`block_size` rows within each occupied pair. The reported memory
estimate covers the count workspace. Allow extra space for integrals,
amplitudes, their transformation and library scratch. No dense
doubles-by-doubles matrix is needed. CPU tests compare values on
both sides of the first pole and among higher poles against complete
physical spectra for IP, EA and EE, including frozen virtuals.

## A lower state in a different symmetry

The [peroxide controls](M3_ADC_PEROXIDE.md) use 188 spherical AOs and
the same conventional RHF orbitals throughout. The previous valence
solver at `7dfcbb05` could keep several trial directions but expand
only the requested Ritz residuals. On this input its one-root run
converged to a B state. Two, three and nine fitted roots found an
A state below it. The symmetry labels follow from the transition
dipoles along the twofold axis.

| Integrals | Earlier one root, eV | First of nine, eV | Current one root, eV |
|---|---:|---:|---:|
| aug-cc-pVTZ-RI | 6.566123044 | 6.102406624 | 6.102406624 |
| Conventional | 6.566831798 | 6.103370843 | 6.103370843 |

An independent adcc 0.17.0 calculation with one singlet, 15 guesses,
maximum subspace 32 and tolerance 5e-8 also reported 6.566831798 eV
for the same conventional reference. Four singlets with 16 guesses
and maximum subspace 42 found 6.103370843 eV. This observation is
specific to the stated runs. The difference from the literature
table at a **matched** first state is a separate question.

Count at 6.08 eV and at both ends of each interval of half-width
0.00001 eV around the nine multi-root values. All three integral
controls (RI, direct conventional and conventional packed on the host)
give `0, 0,1, 1,2, 2,3, 3,4, 4,5, 5,6, 6,7, 7,8, 8,9`. The
smallest pole clearance exceeds 0.6664 Eh and the smallest Schur
clearance exceeds 3.91e-7 Eh. This establishes the root order at
the tested thresholds without relying on the initial subspace.

## A nonphysical state at a doubles pole

LiH at 1.6 Å in STO-3G has 8 singles and 64 redundant doubles,
36 of them independent. In PySCF 2.13.0, requesting six singlets
returned 0.8126994306 Eh for the sixth root both with default
Davidson thresholds and with `conv_tol=1e-12`, `tol_residual=1e-9`,
`max_cycle=150` and `max_space=64`. The tight vector has residual
1.75e-15, maximum simultaneous-exchange defect 1.15247 and a
nonzero transition matrix norm of 0.024188. It coincides with
a doubles pole within 1e-15 Eh. Tightening the linear-dependence
cutoff in a separate refinement preserves this defect.

An independent Fock-space calculation builds all determinants,
projects onto total spin zero and yields 44 states. Roots six and
seven are both 0.8211419900 Eh. The complete 44-dimensional spatial
matrix and the counts at .800, .815 and .825 Eh agree with those
determinants. The 72-dimensional redundant matrix has two extra
eigenvalues at .8126994306. This explains why convergence of the
unprojected equation alone can admit a spurious state. The restricted
population, tracking and optical analysis paths check simultaneous
pair symmetry before using an EE root from an external solver.

```sh
python -m benchmarks.radc_lowest --lih
python -m benchmarks.radc_lowest --lih --gpu
d=$(mktemp -d "$SCRATCH/adc-count.XXXXXX")
python -m benchmarks.radc_lowest --mode ri --cache "$d"
python -m benchmarks.radc_lowest --mode direct --cache "$d"
python -m benchmarks.radc_lowest --mode packed --cache "$d"
python -m benchmarks.adc_peroxide center --nroots 1 --adcc --guesses 15 --max-subspace 32 --cache "$d"
python -m pytest -q tests/test_radc_count.py tests/test_radc_lowest_gpu.py
```

The peroxide commands use the optional basis loader described in the
[geometry study](M3_ADC_PEROXIDE.md). The adcc control is optional.
The automated tests include an invariant exact second-state guess
and a hidden lower pair in all three valence sectors.

## Core projections

For IP-CVS in PySCF the single-hole block already uses the first
`ncvs` *active* occupied orbitals. For [RHF GPU projections](M1_RADC_CVS.md)
and [`adc_ee.solve` core windows](M3_ADC_CVS_SOC.md) on either backend
use the selected original MO numbers, converted through the frozen
mask. For singlet or UHF neutral core states from
[`adc_ops.core_states`](M3_ADC_CORE_VALENCE.md) the CPU counter retains
the expanded parent orbitals and zero-padded valence amplitudes. A new
transform must agree with the saved first-order doubles. In all three
cases retain only core singles. In the doubles block retain pairs with
exactly one core hole or at least one, according to `include_double_core`.
If there are no such pairs the singles block alone determines the count.

The hole filter commutes with exchanging the two hole indices.
Consequently the same spin metric, exchange terms, joint-pair
multiplicities and pole signs apply as for the valence case. With RI,
reconstruct only the required virtual blocks. This method still
transforms the parent integrals, so the memory check conservatively
uses the unprojected dimensions.

```python
from electrolites import radc_count

# core = adc_ops.core_states(valence, (0,), nroots=4)
r = radc_count.audit(core, nroots=3, margin=1.e-6)
print(r['complete'], r['expected'], r['observed'])
```

`audit` sorts the parent spectrum and brackets groups formed by
overlapping intervals of half-width `margin` (Eh). The optional
`nroots` audits a low-energy prefix, extended through all reported
members of its last group. A truncated group can still fail the upper
count. The ranks alone cannot diagnose the accuracy of individual
eigenvectors in that group. Use the [spin-orbital counter](M1_UADC_COUNT.md)
for UHF spectra and the odd-spin RHF projection.

### Independent tests

In H₂O and NH₂/STO-3G the determinant tests remove the calculated
eigenpairs before evaluating the thresholds. Each run checks both
outer intervals and all resolved interior gaps, including gaps within
the doubles spectrum. The 16 host cases give 426 levels and 430 cuts.
The 36 A100 cases give 488 levels and 480 cuts. Every count agrees.
The latter include nonadjacent core orbitals, frozen occupied and
virtual orbitals, independent ground correlation and double-core
options. Separate tests remove the entire doubles space.

```sh
python -m benchmarks.adc_core_count
python -m benchmarks.adc_core_count --gpu
python -m pytest -q tests/test_adc_core_count{,_gpu}.py
```
