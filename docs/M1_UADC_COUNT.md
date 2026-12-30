# Counting physical spin-orbital ADC(2) levels

An iterative eigensolver can converge accurately to the *wrong set*
of eigenpairs. Its residual checks individual vectors. The number of
eigenvalues on each side of a reported group gives an independent
check of their ranks.

```python
from pyscf import gto, scf
from pyscf.adc import uadc
from electrolites import uadc_count

mol = gto.M(atom="O 0 0 0; H 0 .757 .586; H 0 -.757 .586",
            basis="cc-pvdz", spin=1, charge=1, verbose=0)
mf = scf.UHF(mol).run(conv_tol=1.e-13)
a = uadc.UADC(mf, frozen=((0,), (0,)))
a.method_type = "ee"
a.kernel(nroots=4)
print(uadc_count.below(a, [.54, .55, .56, .57])["count"])  # 3 4 4 5
ranks = uadc_count.audit(a)
print(ranks["expected"], ranks["observed"])
```

Use the parent solver. `below` only needs the solved reference, active
orbitals, integral model and ADC amplitudes. It does not read the Ritz
energies, residuals or vectors. `audit` takes the reported spectrum
from `a._adc_es.E`. It sorts a copy, surrounds each energy with a
symmetric interval of half-width `margin` (default 1e-6 Eh) and joins
overlapping intervals. For each group, `expected` contains the numbers
of reported roots below its two boundaries. `observed` counts physical
levels at those same boundaries. `complete` is true if both ranks agree
for every group. A match does not establish individual vectors inside
an unresolved interval or their residuals. Widen a failing window or
check the spin assignment and convergence. A cutoff too near a root
or doubles pole requires a different margin.

Use `radc_count.audit` for the [restricted singlet and charged
space](M1_RADC_LOWEST.md). Use `uadc_count` for

- valence UHF EE, IP and EA with PySCF or [Electrolites GPU UADC](M1_UADC_GPU.md)
- PySCF prefix CVS-IP, GPU [CVS-IP](M1_UADC_CVS.md) and
  [CVS-EE](M1_UADC_XAS.md) with selected active core spin orbitals
- CPU [neutral core projections](M1_RADC_LOWEST.md#core-projections)
  from `adc_ops.core_states` built on a UHF valence solve
- [RHF triplet EE](M3_RADC_TRIPLET.md) in the odd spin sector.

Energies and thresholds are in hartree, with the same signs as the
solver. For IP and EA the result includes separate `alpha` and `beta`
counts, whose sum is `count`. Neutral UADC counts all spin-conserving
states in its space. The triplet solver counts one component of each
triplet. Repeated threshold values and the input order are preserved.
Use `audit(a, nroots=k)` to check the lowest `k` reported energies,
including additional reported members of the last group.
Both conventional and RI correlation are supported. Keep the reference,
frozen orbitals and core convention fixed. All-electron and frozen-core
ground-state doubles lead to different singles blocks in the CVS
problem. The counter rebuilds the appropriate integrals, checks the
stored first-order amplitudes and uses the original singles intermediate.

## The water cation

For H₂O⁺/cc-pVDZ above, the active EE space has dimension 6,292.
Using [the same orbitals and refinement](M3_ADC_CORE_VALENCE.md)
as the ARPACK control, with oxygen 1s frozen, the first three levels
are 0.08789078, 0.24910021 and 0.51342812 Eh. The count was obtained
without importing adcc or running ARPACK.

| Solver | Requested | Fourth energy (Eh) | Reported ranks around it | Schur counts | All groups pass |
| --- | ---: | ---: | --- | --- | --- |
| PySCF 2.13.0 | 4 | 0.5628018542 | 3, 4 | 4, 5 | no |
| PySCF 2.13.0 | 5 or 6 | 0.5487747211 | 3, 4 | 3, 4 | yes |
| Electrolites A100 | 4, 5 or 6 | 0.5487747211 | 3, 4 | 3, 4 | yes |

A count of four below the reported fourth level establishes that a
lower level is absent. It does not by itself give the missing energy.
Expanding the window restores that level. On this small example the
CPU audit was faster. The six-root check, including another integral
transformation, took 0.12 s on one CPU thread and 1.09 s on the A100
in a shared allocation. These timings depend on cache state and load.

## Couplings and memory

Write the ADC matrix with singles block $A$, doubles diagonal $D$ and
doubles-by-singles block $C$. For a real threshold $t$ off the poles,
a triangular congruence gives the strict count

$$
N(t) = n_-(D-tI) + n_-\left[A-tI-C^T(D-tI)^{-1}C\right].
$$

Here $n_-$ counts strictly negative eigenvalues. The shared
[Schur sweep](../electrolites/radc_count.py) checks the distance to
each doubles denominator, symmetry and the smallest absolute
eigenvalue of the reduced matrix. Both clearances must exceed
`tolerance`, default 1e-9. The reduced clearance is not a bound on
the distance to a physical root.

The spin-orbital implementation constructs $C$ independently of
`matvec`. One leg of a neutral row in chemists' notation is

$$
F(ijab,kc)=\delta_{ik}(jb|ac)-\delta_{ac}(jb|ik).
$$

The other leg interchanges both holes and particles. Sum the two
legs for the mixed row. For equal spins subtract the particle-exchanged
sum and keep $i>j$ and $a>b$. For IP and EA the corresponding couplings
come from $(ja|ki)$ and $(ib|ac)$ with antisymmetrization for equal
spins. An overall row sign cancels in the congruence. The IP singles
intermediate carries the opposite overall sign to the ionization
matrix. See the [spin-resolved energy derivatives](M3_UADC_GRAD.md)
for the independent bilinear form.

For neutral CVS, the singles index must have a selected hole and the
two-hole predicate is either exactly one or at least one selected
hole. IP retains at least one. In the spin-odd projection, alpha-alpha
and beta-beta doubles are paired. Their two factors of $1/\sqrt{2}$
from the normalized row and column cancel against the equal spin
contributions. For mixed rows retain $i>j$ or $i=j,\ a>b$ and take
the difference of the two legs. Thus neither a padded spin-orbital
matrix nor a dense doubles-by-doubles matrix is required.

For $k$ thresholds, $n$ singles and $v$ the larger virtual count, the
EE sweep uses $O(kn^2 + Bvn + v^3)$ working memory in addition to the
ordinary ADC intermediates. `block_size` controls $B$, the number of
virtual indices in a tile. Each threshold needs its own reduced
matrix. For a long list, use several shorter calls to limit memory.
The `max_memory` check covers the estimated Schur workspace in MB,
separately from integral and amplitude storage.

## Independent tests

[Explicit determinants](../benchmarks/uadc_xas.py) supply neutral
energies. [Spin-orbital IP matrices](../benchmarks/uadc_cvs.py)
and their particle-hole dual supply both charged sectors. Ground-state
fitting obtains independent Coulomb tensors from three-index factors.
The benchmark asks for just one root, clears all computed energies and
vectors, and checks interior gaps wider than 1e-7 Eh plus two exterior
cuts. It includes asymmetric freezing, conventional and fitted integrals
and the single-component triplets of H₂O, LiH, NH₃ and CH₂.

| Backend | Cases | Reference levels | Cuts with exact multiplicities |
| --- | ---: | ---: | ---: |
| CPU | 22 | 1,834 | 1,720 |
| A100 | 32 | 2,738 | 2,634 |

The additional device cases use asymmetric CVS selections, both core
correlation choices and both neutral double-hole conventions. An
independent closed-shell test decomposes the full $M_S=0$ space into
singlets, triplets and quintets. Each pair of distinct spatial holes
and distinct particles adds exactly one spin-two level at its bare
doubles energy. The decomposition holds through the upper doubles
spectrum, including a case with $o=3,v=2$ where a packed virtual pair
has the same length as the occupied axis.

```bash
python -m benchmarks.uadc_count
python -m benchmarks.uadc_count --gpu
python -m benchmarks.uadc_count --water
python -m benchmarks.uadc_count --water --gpu
python -m pytest -q tests/test_uadc_count.py tests/test_uadc_count_gpu.py
```
