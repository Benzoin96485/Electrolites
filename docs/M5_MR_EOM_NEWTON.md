# H09 · MR-EOM Newton steps and competing amplitude roots

The default MR-EOM solver uses EKT-preconditioned Jacobi updates and
DIIS. For small to medium amplitude spaces, `solver="newton"` solves
the analytic tangent system at each iteration. `"newton-line"` also
minimizes the scaled residual norm on the search ray. A dictionary
overrides just the named iterative steps. T† has no independent solve.
A CCPT calculation can use Newton for U.

```python
from benchmarks import mr_eom_water_fci
from electrolites import mr_eom

mc = mr_eom_water_fci.reference("def2-SVP")
out = mr_eom.kernel(
    mc, {0: 3, 1: 1}, frozen=1, tol=1e-10, singular_pt=0.01,
    sxd_equations="orca7", solver={"T": "newton-line", "SXD": "newton", "U": "newton"},
)
for step in out.steps:
    print(step.name, step.solver, step.residual, step.unprojected_residual)
    print(step.step_lengths)
print(out.e_tot)
print([s.ref_weight for s in out.states])
```

**Different converged solutions are possible.** The largest amplitude
residual, its value before pair projection, the choice of reference and
the final wavefunction character should all be inspected. The code never
switches automatically between solvers or picks the solution giving the
lowest energy. A singular Jacobian, stalled search or exhausted iteration
budget is an error. A converged Newton solution does not establish
uniqueness, and the transformed CI energies have no variational guarantee.

## Analytic tangent

Use one independent coefficient for $(p,q,i,j)$ and $(q,p,j,i)$. Scale
it by $\sqrt{2}$ for distinct partners, one otherwise. This preserves
the norm of both tensor directions. For each product in the
[spatial contraction plan](M5_MR_EOM_SPATIAL.md), remove each generator
factor in turn. Contract the other tensors, leaving the residual and
differentiated generator indices open. A label on both is an identity
line. Accumulating these contributions in the packed row and column maps
yields the Jacobian. The raw two-body output adds both simultaneous
exchange orientations, giving a factor $2/s_r$ for row scale $s_r$.
Input columns divide by their scale. The singles projection includes
the derivative of the cumulant term involving $W_{vabc}$.

The optional [SXD equation](M5_MR_EOM_WICK.md) is differentiated by
excluding the same connected links of $-Y_L H Y_R$ at the diagram level.
The residual itself uses the separate factored correction. The tests
compare the tangent against central polarization of the explicit
particle-sector polynomial at finite, random amplitudes. Since the
residual is at most quadratic in the amplitudes of the current step,
this identity has no step-size truncation error.

For T, right-multiply the projected singles residual by the pseudoinverse
of the per-spin density, as in the Jacobi preconditioner. In the doubles
equation let $P$ be the retained-pair projector. The packed system for
both T and U is equivalent to

$$
 P R(x) + (I-P)(x-x_0) = 0,\qquad
 J_{\rm solve} = P J + (I-P).
$$

Here $x_0$ already contains the fixed EKT solution when a T pair has
been removed. For U the removed components stay zero. Apply the pair
projection again to the increment to suppress roundoff in those
components. The actual convergence test remains the maximum absolute
unscaled retained residual. The step count includes the first evaluation.

For a Newton step $Jd=-r$ and the full-step residual $q=R(x+d)$,

$$
 R(x+t d)=(1-t)r+t^2q .
$$

The optional line search compares the full step and positive real roots
of $2Ct^3-3Bt^2+(A+2B)t-A=0$, with $A=r^Tr$, $B=r^Tq$ and $C=q^Tq$.
This is the derivative of the squared norm up to a constant factor.
`step_lengths` contains the accepted $t$ values.

A dense Jacobian costs $O(m^2)$ storage and the solve costs $O(m^3)$
for $m$ independent amplitudes. T has $m=k+k(k+1)/2$, $k=n_v n_o$.
The memory check includes the derivative products, constraints and
linear solve before integral transformation. The def2-SVP water
calculation below has 4,185 T unknowns. For 72 correlated orbitals
in the [formaldehyde example](M5_MR_EOM_SPATIAL.md) the dense T solve
exceeds the supplied budget. See [Newton–Krylov](M5_MR_EOM_KRYLOV.md)
for the same derivative without the dense matrix and a comparison
with DIIS on a larger active space.

## Same Hamiltonian and starting point, different roots

The water geometry in Bohr is O at the origin, H at $(0,-1.43,1.15)$
and H at $(0,1.47,1.08)$. Both bases use the archived CAS(2,2) orbitals,
one frozen O 1s pair, no virtual truncation and the default U hole
threshold. The state-specific reference is a singlet. Both the CC
and CCPT spectra use the ORCA SXD and U conventions here. In the
def2-SVP input ORCA 7.0.0 stops at 100 T iterations for ordinary CC
and for the projected variant. See the [actual residuals and the
converged CCPT comparison](M5_MR_EOM_SPATIAL.md#numerical-checks).
There is no external converged CC answer for those two inputs.

The two projected calculations differ only in the T step length rule.
Both use `singular_pt=0.01`, removing three active-pair directions.
All subsequent Newton steps take the full increment.

| def2-SVP T solver | T evaluations | T norm | Max retained residual | Max before projection | Final ground energy (Eh) |
|---|---:|---:|---:|---:|---:|
| Full, no T projection | 11 | 1.717797 | 1.55e−14 | same | −76.16867211 |
| Projected, full | 12 | 2.493448 | 5.34e−12 | 0.227972 | −76.17769278 |
| Projected, line search | 9 | 0.900717 | 5.73e−12 | 0.058354 | −76.16842307 |

The two projected ground energies differ by **9.269704 mEh** and their
first excited singlet energies by 86.869112 mEh. Repeating with the KM
equations gives a 9.730264 mEh ground difference. This rules out the
optional SXD convention as the source of the multiple T roots. With
6-31G the two projected solves agree within $2\times10^{-13}$ Eh in
all four energies. The direct Newton step can increase the residual
temporarily. In the unprojected def2-SVP problem the line search has
a maximum residual above 0.02 Eh even after 20 updates, while the
full steps converge in ten updates.

## Independent FCI comparison

For each basis we transform the original molecular integrals with
PySCF CASCI using all orbitals except the same frozen core. The driver
checks the nuclear plus frozen constant and both integral tensors
against the MR-EOM inputs. The FCI diagonalization uses that original
Hamiltonian. No EOM amplitude or transformed matrix enters the reference.
The def2-SVP determinants span 8 electrons in 23 orbitals, 78,411,025
determinants at $M_S=0$ and 59,592,379 at $M_S=1$.

The high-spin projections use spin-flip CIS seeds. At $M_S=0$ we form
singlet and triplet CIS seeds separately and keep the even and odd
alpha/beta exchange sectors separate during Davidson iterations. A
plain $M_S=0$ solve can return a triplet between two singlets. Checking
the reflection in the molecular plane also matters. For example, with
two odd-sector CIS starts on def2-SVP the second converged energy was
−75.81334247 Eh. With three starts an intervening state of opposite
molecular reflection appears at −75.81516424 Eh. At $M_S=1$, using
just the first two occupation strings on 6-31G similarly skipped
−75.75977879 Eh and returned −75.75024582 Eh. A small eigenpair
residual alone does not establish that all lower roots were found.

The archive uses three roots in each of these three sectors. The
independent triplet paths agree within $1.57\times10^{-13}$ Eh on
6-31G and $5.05\times10^{-12}$ Eh on def2-SVP. A four-root def2-SVP
even-sector repeat retained the first three roots. We compute
$\langle S^2\rangle=M_S(M_S+1)+\Vert S_+\Psi\Vert^2$ by explicit
alpha creation and beta removal. Every root has the expected spin.
The unprojected Hamiltonian residuals are below $3\times10^{-7}$ Eh.
The six 6-31G energies from CPU and GPU FCI agree within
$2.56\times10^{-13}$ Eh. Independent PySCF CPU actions on the three
large-basis singlets give norms below $1.33\times10^{-7}$ Eh. CPU
checks on the first two $M_S=1$ vectors and the third $M_S=0$
triplet give norms below $2.05\times10^{-7}$ Eh.

The following differences are **MR-EOM minus FCI**, in mEh, for
total energies in ascending order per spin. They test the electronic
approximation as well as the choice of active space. They are distinct
from differences between programs implementing the same model.

| Basis | Method | Singlet 0 | Singlet 1 | Singlet 2 | Triplet 0 |
|---|---|---:|---:|---:|---:|
| 6-31G | CCPT | +13.479 | +55.065 | +69.928 | +48.661 |
| 6-31G | CC | +3.735 | +14.558 | +38.566 | +10.295 |
| 6-31G | CC projected, either | +2.649 | +19.965 | +39.656 | +11.460 |
| def2-SVP | CCPT | +19.388 | +102.584 | +101.254 | +89.421 |
| def2-SVP | CC | +6.616 | −77.041 | +51.235 | −103.995 |
| def2-SVP | CC projected, full | −2.405 | +89.868 | +47.065 | +44.888 |
| def2-SVP | CC projected, line search | +6.865 | +2.999 | +50.316 | −11.601 |

The FCI CAS weights on def2-SVP are 0.942447, 0.121593, 0.00000650
and 0.146732. Only the ground state has high weight in this CAS.
The driver prints overlaps of the bare final CI coefficients with the
FCI vectors restricted to the same determinant list. These are character
diagnostics. A physical wavefunction comparison would also need the
inverse transformations. For the unprojected CC solve the four
corresponding magnitudes are 0.971, 0.927, 0.956 and 0.929. The
energy deviations persist even for these recognizable states.

## Reproduction

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_mr_eom_newton.py
python -m benchmarks.mr_eom_newton
python -m benchmarks.mr_eom_newton --basis def2-SVP --sxd-equations km
python -m benchmarks.mr_eom_water_fci --space even
python -m benchmarks.mr_eom_water_fci --space ms1
```

For the full [FCI archive](../benchmarks/data/mr_eom_water_fci.npz)
use the CUDA build on an 80 GB GPU. The optional `--host-check` uses
PySCF for each final unprojected action. With no `--save` each run
compares against the archived energy, projected coefficients and CAS
weights. The large vectors are never part of the archive.

```sh
dir=$(mktemp -d "$SCRATCH/mr-eom-fci.XXXXXX")
for basis in 6-31G def2-SVP; do
    for space in even odd ms1; do
        python -m benchmarks.mr_eom_water_fci --device cuda --basis "$basis" \
            --space "$space" --save "$dir/${basis}_$space.npz" || exit 1
    done
done
python -m benchmarks.mr_eom_water_fci --assemble "$dir" --save "$dir/controls.npz"
```
