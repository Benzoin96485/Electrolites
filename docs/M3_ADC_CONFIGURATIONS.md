# Spin configurations in neutral ADC(2)

Use `adc_configurations.analyze` on a [neutral solve](M3_ADC_EE.md)
to identify which single and double excitations carry each root. This
example uses the formaldehyde geometry and basis from
[ORCA 7.0 §5.5.4.1](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2).
The frozen orbitals are the first two occupied spatial MOs.

```python
from pyscf import gto, scf
from electrolites import adc_ee, adc_configurations

geometry = "C .016227 0 0; O 1.236847 0 0; H -.576537 .951580 0; H -.576537 -.951580 0"
mol = gto.M(atom=geometry, basis="cc-pvdz", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
adc = adc_ee.solve(mf, nroots=9, frozen=2, auxbasis="cc-pvdz-ri")
for g in adc_configurations.analyze(adc, indices=(4, 7)):
    print(g.indices, g.energies, g.singles, g.doubles, g.omitted)
    for x in g.entries:
        print(x.channel, x.holes, x.particles, x.amplitude, x.weight)
```

Both root and orbital indices start at zero. Each orbital gives its spin
(`"alpha"` or `"beta"`) and its index in the original SCF calculation.
For example, the double excitation of MO 6 into MO 8 in the fifth
root has one hole and one particle of each spin. The eighth root has
two distinct mixed-spin determinants with holes in MO 6 and particles
in MOs 8 and 9. Interchanging the particle spins leaves the singlet
weight unchanged but exchanges the labels.

- The default `indices=None` requests all computed roots. Requesting
  any member of a degenerate group returns the entire group once.
  Groups follow the order of the first selected member. The analysis
  requires a complete low-energy window. Without a saved rank check,
  it invokes the independent count before reporting a result.
- The signed `amplitude` for an isolated state uses the phases of the
  stored orbital and root vectors. Its square is `weight`. Within a
  multiplet individual vectors depend on an arbitrary rotation. Here
  `amplitude` is `None` and `weight` is the diagonal of the group
  projector, summed over its members. A complete doublet of spatially
  degenerate levels therefore has total weight two.
- `entries` is sorted by decreasing weight with hole and particle labels
  as tie breakers. `min_amplitude` defaults to 0.1. It applies to
  $\sqrt{\mathrm{weight}}$, with equality included. Zero reports every
  nonzero row. `retained` and `omitted` give the weights of the two parts.
- `channels` always contains totals for alpha and beta singles, then
  `aa`, `ab` and `bb` doubles. For a group of size $m$, their sum is
  $S+D=m$, where $S$ and $D$ are `singles` and `doubles`. The spin pairs
  `hole_weights` and `particle_weights` each sum to $S+2D$. They include
  every contribution even if the row is below the display cutoff.
  Frozen orbitals carry zero weight. These are excitation counts in the
  ADC intermediate-state basis. For electron-density changes use
  [state properties](M3_ADC_OPS.md).

## Normalization and scope

The physical expansion orders alpha before beta, then increasing
orbital index, on each side. An ordered double $ij\to ab$ denotes
$a^\dagger_a a^\dagger_b a_j a_i$. A spin-conserving UHF vector
already contains two singles and three doubles blocks. Reversing the
two packed like-spin index pairs gives two cancelling signs. The same
construction applies to the $M_S=0$ component of a projected RHF triplet.

For a restricted singlet with spatial singles $s$ and redundant doubles
$d_{ijab}=d_{jiba}$, the two spin singles are each $s/\sqrt{2}$.
The alpha-beta coefficient is $d_{ijab}/\sqrt{2}$. Each like-spin
coefficient, for $i<j$ and $a<b$, is
$(d_{ijab}-d_{ijba})/\sqrt{2}$. Summing the squares gives

$$
\|s\|^2 + \langle d,(I-\tfrac12 P_{ab})d\rangle.
$$

Here $P_{ab}$ exchanges only the particles. The Gram matrix of the
spin expansion must be the identity within a group. The same metric
applies when rechecking restricted valence residuals on the host. In
the all-electron water test the sixth residual is $9.23\,10^{-10}$ Eh.
Taking the Euclidean norm of the redundant array gives $1.07\,10^{-9}$
Eh, on the other side of the default convergence criterion. Odd and
even particle-exchange tests exercise both directions of the error.

The analysis uses the published host eigenvectors from CPU or CUDA
solves. It supports conventional and RI calculations, noncontiguous
frozen selections and both [restricted](M3_ADC_CVS_SOC.md) and
[unrestricted CVS](M3_UADC_CVS_EE_WINDOW.md) with either
choice of core correlation and double-core holes. It rejects charged
spectra, inconsistent solver vectors and incomplete groups. Resolving
one group requires workspace proportional to the full vector length
times the group size. With zero cutoff the returned table can itself
grow to the size of the determinant space.
For IP, CVS-IP and EA poles use
[`adc_ion_configurations.analyze`](M3_ADC_ION_CONFIGURATIONS.md).

## Native comparison

The [numeric archive](../benchmarks/data/adc_configurations_orca7.json)
contains 15 fresh ORCA 7.0.0 calculations, 53 roots, 78 singles and
14 doubles printed in the right-hand tables. The replay checks input
identity, normal termination, convergence of the batch, labels, energy
and property order, strengths and final energies. The manual example
gives absolute amplitudes 0.109270 for the repeated $6\to8$ pair
in root 5 and 0.104541 for $6\to9,6\to8$ in root 8. The smallest
printed magnitude in these decks is 0.100274. This observation motivates
the default display threshold. The data do not establish the general
ORCA printing rule.

The local solver uses Hermitian ADC(2) with ISR moments. The
[RI comparison](M1_ADC_RI_CONTROL.md) discusses the observed differences
from the native equations and EOM-like properties. For the seven
molecular inputs we compare absolute alpha singles and mixed-spin
doubles, identifying simultaneous pair swaps **only for this comparison**.
The largest deviations among the 45 roots are $2.44\,10^{-4}$ Eh in
energy and 0.00722 in the printed amplitudes. At 0.1 the comparison
recovers 75 of the 76 printed labels. The manual seventh root has a
$4\to11$ amplitude of 0.100274, near 0.09968 here. Both tighter native
formaldehyde decks omit that label too. All three nine-root local
calculations also have a $6\to8,5\to9$ coefficient near 0.10349
in root 9, absent from those native tables.

For eight spherical helium bases the double-to-single ratio cancels
both phase and overall normalization. Independent analytic Gaussian
integrals yield a five-dimensional spatial singlet matrix with two
singles and three doubles. Its weights agree with the local expansion
to $4\,10^{-11}$. The largest ratio deviation from the native printout
is $6.09\,10^{-5}$. The ordered-product diagnostic
$\Delta=(tK-Kt)/2$ in the singles block reduces that to $6.02\,10^{-7}$.
This diagnostic stays in the benchmark. It does not identify a unique
internal ORCA implementation.

## Reproduction

```sh
python -m benchmarks.adc_configurations_orca --audit
python -m benchmarks.adc_configurations_orca --run NEW_DIRECTORY --orca /path/to/orca
python -m benchmarks.adc_configurations_orca --read NEW_DIRECTORY --save new.json
python -m benchmarks.adc_configurations --native
python -m benchmarks.adc_configurations --helium
python -m benchmarks.adc_configurations --tiny
python -m benchmarks.adc_configurations --adcc
```

Add `--gpu` to any of the last four commands for CUDA. The tiny tests
build independent determinant Hamiltonians for 368 roots in 344 groups
across 22 conventional and RI runs, including a radical, singlet,
triplet and a nonprefix core selection. They check every signed
coefficient up to one phase per isolated root, each projector diagonal
and both orbital marginals. The RI reference solves the AO Coulomb
metric independently. Eight further controls use [adcc excitation
vectors](https://arxiv.org/pdf/1910.07757#page=10) from singlet,
triplet, frozen-core and open-shell calculations. The full antisymmetric
adcc doubles tensor contains four signed copies of a determinant.
Multiplying one ordered entry by two preserves its norm in the packed
expansion. These controls compare every determinant weight and both
sector totals, without matching arbitrary vector phases.

With PySCF 2.13.0, adcc 0.17.0 and one A100, the largest observed
absolute errors were as follows. The device column uses CUDA ADC
solutions and the same independent host controls as the CPU column.

| Quantity | CPU | A100 |
|---|---:|---:|
| Determinant energy, Eh | 5.78e−15 | 2.51e−13 |
| Signed coefficient | 1.16e−10 | 1.19e−10 |
| Configuration weight | 4.16e−11 | 4.26e−11 |
| Orbital marginal | 8.00e−15 | 2.31e−13 |
| adcc configuration weight | 1.82e−10 | 1.83e−10 |
