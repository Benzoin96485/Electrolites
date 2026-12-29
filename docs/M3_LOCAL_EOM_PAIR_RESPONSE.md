# Estimating the Lambda truncation error in RHF pair Dyson orbitals and singlet strengths

[External response](../electrolites/local_eom_pair_response.py) · [Pair contractions](../electrolites/_local_eom_pair_lambda.py) · [Tests](../tests/test_local_eom_pair_response.py) · [Numerics](../benchmarks/data/local_eom_pair_response.json)

A small [projected Lambda residual](M3_LOCAL_EOM_PAIR_DYSON.md)
can coexist with appreciable errors in a Dyson orbital. This optional
model estimates the missing ground-bra contribution at fixed \(T\)
and fixed charged or neutral singlet roots. It also lets the solver choose virtuals by
estimated Lambda amplitudes. The basic solver still uses unscaled
residuals and reports its original properties.
The [unrestricted variant](M3_LOCAL_UEOM_PAIR_RESPONSE.md) works in
independent spin determinants and supports neutral strengths as well.

## Example

```python
from electrolites import local_eom_pair as pair
from electrolites import local_eom_pair_dyson as dy
from electrolites import local_eom_pair_response as response

ref = pair.from_dlpno(solver)
ip, ea = [pair.Problem(ref, s, mode='projected').solve_local(
    ref.local_space(s), 2, check_full=True) for s in ('IP', 'EA')]

# Single initial Lambda solve plus the optional estimate.
result = response.solve(ref, ip, ea, mode='projected')
print(result.bra.full_residual, result.response_residual, result.minimum_gap)
for item in result.shifts:
    print(item.sector, item.original.residue, item.residue_shift,
          item.corrected.residue)

# Alternatively, refine first and evaluate an already available bra.
path = dy.refine_lambda(ref, target=1e-6, weight='amplitude', warm_start=True,
                        coverage=.8, add=3, max_steps=4, mode='projected')
print(path.converged, [x.matvecs for x in path.steps])
result = response.estimate(path.steps[-1], ip, ea, mode='projected')
```

Both functions accept one or more sets of IP, EA or singlet EE roots in any
order. The additional solve is shared across them all. `solve`
also shares the retained operator and streams the full residual
only once. `estimate` builds the operator again from a saved
bra. It can use a different backend. Projected actions support
`backend='gpu'` within the [EE cache budget](M3_LOCAL_EE_PAIR.md).
Setup, omitted rows, GMRES control and property contractions remain
on the host.

## Neutral singlet transitions

Pass paired left and right neutral roots in any position. Charged
and neutral transitions can share the same Lambda solve and induced
correction. For example, with the reference and IP roots above,

```python
from electrolites import local_ee_pair as ee

p = ee.Problem(ref, mode="projected")
roots = p.solve(p.local_space(), 2, left=True)
out = response.solve(ref, ip, roots, mode="projected")
change = out.shifts[1]
print(change.original.f, change.external.f, change.corrected.f)
print(change.strength_shift, out.full_residual, out.response_residual)
```

Each neutral result carries the scalar overlap `r0`, both spin-summed
transition densities, both electronic moments and the signed oscillator
strength. The three fields use the original bra, the external correction
alone added to it, and both the external and induced retained responses.
Recompute the scalar overlap in each contraction. The returned
`strength_shift` is a finite difference of strengths with the same
EOM roots. `out.induced_lambda` uses the restricted pair metric.
No individual intensity is invariant to a change of basis in a
degenerate subspace.

[The neutral tests](../tests/test_local_ee_pair_response.py) use
explicit determinant fields, an independent closed-shell limit of the
unrestricted response, omitted pairs and nonstationary ground amplitudes.
They check reciprocal rescaling of left and right roots, origin changes
and zero shift in the complete Lambda space. This extends the response
estimator. Property-guided selection remains available in the
[unrestricted implementation](M3_LOCAL_UEOM_PAIR_GOAL.md).

## Equations

Let \(K=J+D\) be the full fixed-amplitude bra operator before
transposition, including the disconnected singles term. Let \(y\)
be the retained algebraic dual, \(P\) the isometric injection and
\(Q\) an orthonormal complement. The full residual is
\(r=b+K^TPy\), with \(P^Tr\) small. For each unordered hole pair
\(ij\), diagonalize the virtual Fock matrix within the pair frame
and within its orthogonal complement separately. Keep only entries
\(ab\) containing at least one omitted virtual. In this basis set

\[
  F_{ijab}=\epsilon_a+\epsilon_b-f_{ii}-f_{jj},\qquad
  d_Q=-F^{-1}Q^Tr.
\]

The occupied energies are diagonal Fock elements in the ground LMO
basis. Require every used denominator to exceed `min_gap`, 0.01 Eh
by default. In full space the external increment is zero and the
minimum gap is infinite. Optional `weight='amplitude'` in
`refine_lambda` uses \(Qd_Q\) in the existing residual SVD and
rank selector. The stopping criterion is still the unmodified
\(\lVert r\rVert\). `warm_start=True` injects the previous dual
into the enlarged space as the GMRES initial vector.

The external increment perturbs the retained equations. Solve

\[
  P^TK^TP\,d_P=-P^TK^TQ\,d_Q,\qquad
  \widehat y=Py+Qd_Q+Pd_P.
\]

This enforces the retained response equation to the stated tolerance.
It is one step of a block solve, with an approximate external inverse
and no feedback of \(d_P\) into another external step. It leaves the
ground amplitudes and charged roots fixed. `response_residual`
checks only this second retained solve. `full_residual` measures
the original \(r\). No estimate is substituted into the convergence
criterion.

The contractions stream \(Qd_Q\) immediately. Each oriented pair
contributes to the occupied and virtual response matrices, the
singles adjoint and all retained target pairs. The occupied ladder
uses a row of the forward operator as a column of its transpose.
Mixed links share the same occupied column used by the EA doubles
to singles contraction. The disconnected term uses the full
ground singles residual. This stores the retained output blocks
and \(O(ov^2)\) strips without assembling the global external
increment or a mixed Jacobian.

For the ground-bra Dyson contraction, each omitted dual block
\(Z\) supplies the physical Lambda increment \((2Z+Z^T)/3\).
The spin-weighted density contractions use \(Z\) itself.
`external_mo` and `induced_mo` are the contributions of
\(Qd_Q\) and \(Pd_P\) in the original MO order. The ground-bra
amplitude and signed residue depend linearly on the Lambda change.
The two norms for the pole strength are recomputed from the
resulting vectors. The charged-bra amplitude is unchanged.
Individual residues for near-degenerate roots are basis dependent.
Inspect `warnings` and the [charged-state checks](M3_LOCAL_EOM_EXTERNAL.md).

## Controls

The [determinant tests](../tests/test_local_eom_pair_response.py)
construct the H₄ fixed-\(0.8T\) operator in all 256 determinants.
They form the complete orthonormal complement by a null-space
factorization and build the split Fock operator in canonical MOs.
Direct dense elimination checks both increments against the streamed
algorithm, including an omitted pair, a mixed virtual frame and
both IP and EA. The absolute tolerance is \(10^{-11}\). Additional
tests compare source-pair and target-pair contractions for random
water/6-31G spaces, two weak-pair policies and rotated occupied
orbitals. An empty complement gives zero change. A small external
gap raises an error.

The [benchmark](../benchmarks/local_eom_pair_response.py) uses the
same water, dimer, frozen orbitals, fitting basis and reconstructed
amplitudes as the [pair Dyson controls](M3_LOCAL_EOM_PAIR_DYSON.md).
The two lowest charged roots in each inherited domain stay fixed.
Errors are maxima in the signed residues relative to the full
PySCF Lambda solution at that \(T\). Each path takes four solves,
`add=3` and `coverage=.8`. Neither reaches the \(10^{-8}\) Eh
full-residual target.

| System and virtual selection | Coordinates | IP raw | IP with response | EA raw | EA with response |
|---|---:|---:|---:|---:|---:|
| Water, initial | 1,213 | 1.10e−4 | 5.36e−5 | 8.71e−5 | 5.59e−5 |
| Water, residual | 2,159 | 3.08e−5 | 1.10e−5 | 4.11e−5 | 1.78e−5 |
| Water, amplitude | 2,159 | 1.39e−5 | 4.85e−6 | 2.28e−5 | 8.20e−6 |
| Dimer, initial | 2,648 | 4.35e−4 | 1.11e−4 | 6.08e−5 | 5.35e−5 |
| Dimer, residual | 5,138 | 1.62e−4 | 4.47e−5 | 3.45e−5 | 2.10e−5 |
| Dimer, amplitude | 5,100 | 1.02e−4 | 2.14e−5 | 1.94e−5 | 9.56e−6 |

The isolated external step increases the initial water EA error
from \(8.71\times10^{-5}\) to \(9.76\times10^{-5}\). The induced
response reduces it to \(5.59\times10^{-5}\). Even the combined
estimate can worsen an individual line. For the second dimer IP
root in the initial domain the absolute error increases from
\(2.76\times10^{-5}\) to \(3.86\times10^{-5}\). Treat the
estimate as a diagnostic, with no guaranteed accuracy or sign.

With the amplitude selector, reusing the previous GMRES iterate
reduced total counted transpose products from 81 to 77 for water
and from 83 to 80 for the dimer. The counts include the final
residual checks. In a single two-thread CPU run, the dimer times
were 32.64 and 32.47 s, so there is little evidence for a timing
advantage here. The separate final estimate took another 12.17 s
and 21 retained transpose products shared by four charged states.
The integrated initial solve and estimate took 8.98 s, with 18 and
15 products respectively. These calculations all use projected CPU
actions. The [GPU tests](../tests/test_local_eom_pair_response_gpu.py)
compared 686-coordinate water bras from two A100 DLPNO weak-pair
choices. At fixed charged vectors the signed shifts agreed with
the corresponding CPU Lambda calculations to within \(10^{-15}\).

## Reproduction

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m benchmarks.local_eom_pair_response
python -m pytest -q tests/test_local_eom_pair_response.py
python -m pytest -q tests/test_local_eom_pair_response_gpu.py
```
