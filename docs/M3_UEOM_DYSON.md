# IP and EA left eigenvectors and Dyson orbitals

This part of [G09](Electrolites_Next_Development_Plan.md) extends
[DF-UCCSD EOM](M2_DFUEOM.md) for real UHF and semicanonical high-spin
ROHF references. It covers removal or attachment of one electron from
the CCSD ground state. Both transitions connect the same two states in
opposite directions.

## Example

```python
from pyscf import gto, scf
from electrolites.dfuccsd import DFUCCSD

mol = gto.M(atom='N 0 0 0; H .03 .8 .62; H 0 -.82 .59',
            basis='cc-pvdz', spin=1)
mf = scf.UHF(mol).run(conv_tol=1e-13)
mc = DFUCCSD(mf.to_gpu(), frozen=1)
mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 180
mc.kernel()

# A single call solves for Lambda and both sets of EOM eigenvectors.
ip = mc.dyson_orbitals('IP', nroots=6)
ea = mc.dyson_orbitals('EA', nroots=6)
print(ip.energies, ip.pole_strength, ip.spin_residue)
alpha, beta = ip.charged_ao
print(beta[0])  # AO coefficients for the first ionization
```

Energies are in hartree and use E(N−1)−E(N) for IP and E(N+1)−E(N)
for EA. Negate the latter for a positive electron affinity of a bound
anion. A positive EA-sector eigenvalue in a finite basis alone cannot
establish a bound anion.

Each array has one row per root, including single-root results.
`ground_mo`, `charged_mo`, `ground_ao` and `charged_ao` are pairs of
NumPy arrays in alpha, beta order. The MO arrays use the full
`mc.mo_coeff` column order with zeros at frozen positions. Each AO
array uses the corresponding spin's MO coefficients. For ROHF these
are the semicanonical orbitals used by DF-UCCSD.

To solve only the transposed eigenproblem, use
`mc.ipccsd(nroots=3, left=True)` or `mc.eaccsd(nroots=3, left=True)`.
These calls follow the existing EOM scalar and vector convention for
one root. They normalize each vector independently. `mc.EOMIP()` and
`mc.EOMEA()` also expose `l_matvec(v, imds)` and
`gen_matvec(imds, left=True)`. Use `guess=[...]` or `koopmans=True`
to select by overlap. Only the Dyson driver pairs and rescales both
sets of eigenvectors.

## Definitions and numerical checks

For IP the charged and ground labels identify the bra in the two
matrix elements

```text
c[p] = <L(N−1)| exp(−T) a[p]  exp(T) |0>
g[p] = <0|(1+Λ) exp(−T) a†[p] exp(T) |R(N−1)>
```

Here |0> is the reference determinant. EA interchanges creation and
annihilation and uses the N+1 states. The contractions retain T1, T2,
Λ1 and Λ2. The implementation uses separate spin blocks. Exchanging
particles with holes maps EA onto the same contractions, with singles
mapped to the negative transpose and doubles mapped by exchanging the
occupied and virtual pairs.

- `pole_strength` gives ‖c‖₂ ‖g‖₂, using both spin channels together,
  following [Vidal, Krylov and Coriani, Eq. 15](https://backend.orbit.dtu.dk/ws/portalfiles/portal/212201323/Dyson_Orbitals.pdf).
- `spin_residue` gives the signed inner product of the two orbitals
  separately for each spin. `residue` sums these values. In the AO
  representation the inner product uses the AO overlap matrix.
  Both scalars are invariant to opposite rescaling of the two states.
  A photoionization cross section also requires a continuum model.

The left solver transposes the action **in packed coordinates**. Each
same-spin antisymmetric pair has weight 1/2 when expanded. Transposing
the unpacking takes the difference of two exchanged entries. The
mixed-spin blocks have unit weight. The bare EA ladder is symmetric.
The left action applies it before contracting with T1. The batched
Davidson uses the same fitted virtual slabs as the right action and
never forms the full Jacobian or four-virtual integral tensor.

The driver requires converged CCSD, CCSD Lambda and both EOM solves.
A new CCSD calculation invalidates previously computed Lambda amplitudes.
The left solve starts with the converged right roots and reuses the
intermediates. The energy tolerance is at most 1e-12 Eh and the
residual norm tolerance at most 1e-9. Roots are matched by minimum
total energy difference. A mismatch over 1e-7 Eh raises an error.
Within 1e-9 Eh the overlap matrix is inverted as a block. Singular
overlaps or deviations of `left @ right.T` from the identity larger
than 1e-5 raise an error. A degenerate multiplet may rotate. Compare
summed residues across the full multiplet when comparing runs.

## Independent validation

```bash
python tests/test_ueom_dyson.py
python -m benchmarks.ueom_dyson_orca --exact
# The following commands require CUDA.
python -m benchmarks.ueom_dyson
python -m benchmarks.ueom_dyson_orca
python tests/test_dfueom_solver.py
python tests/test_dfueom.py small
```

[The CPU determinant test](../tests/test_ueom_dyson.py) builds creation
and annihilation matrices on the 1,024 determinants of distorted
H₅/STO-3G. It evaluates the finite exponentials directly. Projecting
the transformed Hamiltonian onto all 44 IP and 44 EA basis vectors
agrees with the PySCF right matrices within 1.8e-12 Eh. The two
transposes agree within 4.5e-16. The largest absolute difference in
either Dyson coefficient array is 2.3e-16. The complete IP and EA
projectors also satisfy the fermion anticommutator sum rule.

[The GPU regression](../benchmarks/ueom_dyson.py) uses the same orbitals,
T amplitudes and RI basis for the CPU PySCF right actions and the GPU
transposes. The four STO-3G matrices have 288 columns in total. The
cc-pVDZ tests use five independent random vectors on each side for
each sector. They check all 25 bilinear forms per sector. The Dyson
check expands the CPU amplitudes into spin orbitals and compares both
MO arrays with the spin-block GPU contractions.

| Reference | Core | IP and EA dimensions | Roots per sector |
|---|---|---:|---:|
| NH₂ UHF, STO-3G | frozen | 88 and 60 | 3 |
| H₂O UHF, STO-3G | frozen | 96 and 44 | 4 |
| NH₂ UHF, cc-pVDZ | frozen | 649 and 3953 | 6 |
| NH₂ ROHF, cc-pVDZ | frozen | 649 and 3953 | 4 |
| CH₂ triplet UHF, cc-pVDZ | all electrons | 861 and 4717 | 4 |

The A100-SXM4-40GB run checked 42 roots. The largest full-matrix
transpose discrepancy was 5.55e-13. The largest absolute difference
between the unnormalized random bilinear forms was 6.34e-10. The
largest eigenpair residual was 5.98e-10 Eh and the maximum deviation
of the left/right overlap from the identity was 2.59e-9. Both
spin-block Dyson arrays agreed with their CPU spin-orbital checks
within 2.23e-16. The full five-case regression took 86.5 s including
startup and CPU comparisons. Sampling every 0.3 s gave a lower bound
of 1,614 MiB on peak device memory, including allocator reservations.

The tests also check single higher roots, paired degeneracies in
water, AO and MO residues, frozen positions and Lambda invalidation.

## NH₂ comparison with ORCA 7.0.0

The [control](../benchmarks/ueom_dyson_orca.py) uses three alpha and
three beta ionizations with and without freezing the nitrogen 1s pair.
The geometry is the one above. The alpha set includes the weak
satellite near 0.578 Eh. Targeting the three highest occupied beta
orbitals reaches the deeper line near 0.962 Eh. The largest energy
difference from the printed ORCA values is 4.43e-7 Eh for conventional
PySCF UCCSD and 8.37e-5 Eh (0.00228 eV) for GPU DF-UCCSD.

ORCA reports a second-order Dyson calculation. The comparison uses
the absolute normalized overlap in the AO metric with each of the
two CCSD transition orbitals. It tests orbital shapes. The ORCA
export does not independently establish the CCSD pole strengths.

| Calculation | Overlaps for both transition directions |
|---|---:|
| All electrons, raw export | 0.998568–0.999936 |
| Frozen 1s, raw export | 0.000042–0.001561 |
| Frozen 1s, diagnostic with the 1s position restored | 0.998574–0.999935 |

The frozen-core discrepancy is visible within the ORCA files alone.
The dominant one-hole indices in the printed results are 3, 4, 4 for
alpha and 3, 2, 1 for beta, counting from zero. Projecting the exported
orbitals onto the source MOs gives 2, 3, 3 and 2, 1, 0. Without
freezing, the printed and projected indices agree. The diagnostic
interprets the frozen-core coefficients as active-space rows and
reinserts a zero at the core position. This adjustment is confined
to the benchmark. The [fixture](../benchmarks/data/ueom_dyson_orca7.json)
retains the unmodified projections. The observation is specific to
this ORCA 7.0.0 case and export path.

To regenerate the fixture, use the following input in
`nh2-Alpha-frozen/calc.inp`. Replace `DoAlpha` with `DoBeta` for
`nh2-Beta-frozen`. Repeat both as `nh2-Alpha-all` and `nh2-Beta-all`
with `NoFrozenCore`.

```text
! UHF IP-EOM-CCSD cc-pVDZ VeryTightSCF NoAutoStart NoSym FrozenCore
%mdci
  DoAlpha true
  NRoots 3
  UseQROs false
  DTol 1e-8
  DoDyson true
end
* xyz 0 2
N 0 0 0
H 0.03 .8 .62
H 0 -.82 .59
*
```

Run ORCA with stdout in `calc.out`. In each directory run
`orca_2mkl calc -molden` and `orca_2mkl calc_IPa_Dyson -molden`
(or `calc_IPb_Dyson`). Run
`python -m benchmarks.ueom_dyson_orca --extract DIR` on their parent
directory to print the JSON. The extractor checks orthonormality of
the imported source MOs with the cc-pVDZ overlap before projection.

## Remaining scope

For core ionization, [CVS-IP](M3_CVS.md) supports `core` and `spin`
on the same Dyson interface. The chosen core must remain active.

For neutral excitations, [spin-conserving EE](M3_UEOM_PROPERTIES.md)
provides left vectors and ground-state transition densities.
[Spin flip](M3_UEOM_SF_LEFT.md) provides left eigenvectors and
biorthogonal pairs in the two spin-flip sectors. For spin-resolved
densities and same-sector absorption between neutral targets see
[spin-flip properties](M3_UEOM_SF_DENSITY.md).

Open-shell CCSD(2), ionization and attachment from excited initial
states, local EOM, gradients and
complex orbitals remain outside this implementation. The tests cover
small molecules. See the [memory limits](M2_DFUEOM.md#limits) for
larger problems.
