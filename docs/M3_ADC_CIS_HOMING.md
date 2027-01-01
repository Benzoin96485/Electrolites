# Following CIS character in EE-ADC(2)

Use `adc_cis_homing.select` to find the states that carry the most
character of specified CIS excitations. The result retains the entire
[verified ADC window](M3_ADC_EE.md) in energy order. For example,
the first three CIS singlets of this formaldehyde geometry match
ADC states 1, 3 and 4 in one-based spectroscopic notation.

```python
from pyscf import gto, scf
from electrolites import adc_cis_homing

mol = gto.M(atom="C 0 0 0; O 1.18 .02 .03; H -.55 .93 .05; H -.6 -.89 .1",
            basis="6-31g*", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
selection = adc_cis_homing.select(mf, (0, 1, 2), auxbasis="cc-pvdz-ri")
print(selection.matches)                   # ((0,), (2,), (3,))
print(selection.adc.E[selection.indices])  # hartree
for group in selection.matches:
    print(selection.adc.P[list(group)].sum())
for w in selection.windows:
    print(w.attempts, w.tail, w.lower, w.alternative_upper, w.edge_count)
```

The zero-based indices in `targets` refer to the independent CIS spectrum.
The [CIS-guided Davidson solver](M3_ADC_CIS_UPDATE.md) also supports
this matching step. Its smaller starting problem leaves the full
target spectrum and the scoring rule unchanged.
One member selects a whole multiplet. Repeated members of the same
multiplet specify one target, in first-request order. Do not repeat
the same index. `cis_energy` and the columns of `cis_vectors` describe
the full CIS eigensystem. `cis_groups` and `matches` are tuples of tuples.
`indices` flattens the latter in target order. Use group sums for
intensities and the full parent for subsequent analysis.

The first window requests `nroots` states, default `len(targets)`.
An unresolved assignment triggers a fresh, larger ADC calculation.
The default limit is the smaller of the physical dimension and
`max(2*nroots, nroots+8, max(targets)+4)`. Pass `max_roots` to
change the budget. A tied optimum, mismatched multiplicities or
insufficient accuracy can exhaust it even with all states present.
No partial assignment is returned. `attempts` records the inner
rank-check retries for that window.

## Target model and selection rule

We construct the full first-order singles matrix in the active HF
orbitals. In chemists' notation the RHF matrix elements are

$$
A_{ia,jb}=(\epsilon_a-\epsilon_i)\delta_{ij}\delta_{ab}
          +w(ia|jb)-(ij|ab),
$$

where $w=2$ for singlets and $0$ for triplets. The triplet singles
are $(X_\alpha-X_\beta)/\sqrt2$. Spin-conserving UHF uses $w=1$
within each spin and only the Coulomb term between spins. UHF
singles are stacked in α, β order. CVS restricts the hole index to
the selected active occupied MOs, which can differ by spin in a
[UHF window](M3_UADC_CVS_EE_WINDOW.md). The reference,
frozen space, correlation fit and CVS options follow `adc_ee.solve`.
The CIS calculation uses the **correlation** integral choice even
when the SCF J/K fit differs. All EE solvers support this selection.
The CIS diagonalization is dense, with quadratic matrix storage
and cubic cost in the number of retained singles. On CUDA the
transformed integrals and CIS diagonalization stay on device.
The Gram matrices, projections and small assignment problem use
the published host arrays.

We embed each CIS basis $C_i$ in ADC space by appending zero doubles,
as in [Herbst et al., Fig. 5 and p. 18](https://arxiv.org/pdf/1910.07757#page=18).
For each spectrum, chains of overlapping $\pm m$ intervals define
groups, with `margin` $m=10^{-6}$ Eh by default. Our matching
rule maximizes the sum of the normalized projection scores

$$
s_{ig}=\|C_i^T Q_g\|_F^2 / d_i,\qquad d_i=\dim C_i,
$$

where $Q_g$ is an orthonormal basis for the ADC group in the
physical metric. We allow only equal dimensions and distinct
matched groups. A projected score retains attenuation by doubles.
Rotations within either group leave it unchanged. We use the
[rectangular assignment solver in SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html).
Equal group weighting, the dimension constraint, adaptive enlargement
and the acceptance test below are Electrolites design choices.

## What a finite window establishes

The following bounds assume a real symmetric physical ADC operator,
correct inertia counts and valid residual norms. The numerical CIS
subspaces define the targets. The [Schur counts](M1_RADC_LOWEST.md)
bracket each reported ADC group by an interval containing exactly its
number of states, with no omissions between intervals. These fixed
enclosures define the reference spectral projectors. Before accepting a
partial spectrum we also count two margins beyond the final enclosure.
If that count increases, the window grows to protect the final group
from an unresolved neighbor. `edge_count` records this additional check
when performed.

For a block of computed columns $X$, take $G=X^T X$ in physical
coordinates. The RHF doubles metric in the expanded spatial layout
is $I-P_{ab}/2$. We calculate projection scores with
$Q=X L^{-T}$ for $G=L L^T$. The QR factors of the CIS groups
supply orthonormal targets.

Write $R=HX-X\Lambda$ and let $\delta$ be a lower bound on
the distance of the reported energies from all unwanted exact
eigenvalues. We use the upper edge of the previous interval and
the lower edge of the next one. At the upper frontier we use the
last upper edge. For every exterior eigenvector $u$ with eigenvalue
$\mu$, $(\mu-\Lambda_{jj})u^T X_j=u^T R_j$. Squaring and summing
over those vectors gives $\|(I-P)X\|_F\le\|R\|_F/\delta$ for the
exact projector $P$ of the group. Therefore

$$
\|QQ^T-P\|_2 = \|(I-P)Q\|_2
\le \eta = \min\left(1,\frac{\|R\|_F}
{\delta\sqrt{\lambda_{\min}(G)}}\right).
$$

The equality uses equal subspace dimensions. This is a residual
version of the subspace-angle argument, see also
[Yu, Wang and Samworth, theorem 1](https://arxiv.org/pdf/1405.0680#page=2).
Averaging the quadratic form over $d_i$ orthonormal targets
gives the same absolute bound on any score in that column of
`scores`. `errors` stores these bounds.

Apply the argument once to the whole prefix. If $s_{iW}$ denotes
its measured score, the total missing weight is at most
$\min(1,1-s_{iW}+\eta_W)$. Every invisible group individually
obeys this `tail` bound. This calculation includes even the
groups ineligible for assignment. A full spectrum has zero tail.

The candidate's `lower` is the sum of its lower score bounds.
To bound all competitors, give each target an optional private
unseen group at the tail bound when enough dimensions remain,
and every visible admissible edge its upper score bound. Remove
one chosen edge at a time and optimize again. Every different
assignment omits at least one such edge. Thus the largest of these
optima, `alternative_upper`, bounds every competitor, including
those using unseen roots. It is minus infinity if none is feasible.
Acceptance requires a strict gap larger than `assignment_tol`
(default $10^{-8}$), and each selected lower score must individually
exceed that tolerance. These are conditional bounds in the stated
model. Floating-point counts and residuals are not interval arithmetic.

## Independent numerical checks

For conventional RHF orbitals and a cc-pVDZ correlation fit, we
reconstructed the fitted tensor by solving the AO Coulomb metric
directly. Applying the PySCF TDA response to each unit vector gave
the full CIS spectrum within $4.0\times10^{-14}$ Eh on the CPU.
An independent adcc 0.17.0 ADC(1) and ADC(2) pair used the same
reconstructed integrals. We took Frobenius overlaps of the full
spin-orbital singles from the two adcc calculations, including both
spin blocks and every member of each multiplet. The maximum absolute
errors across the four final windows were 9.7e−15 Eh for the first
three CIS energies, 2.3e−15 Eh for ADC energies, 2.0e−10 in projection
scores and 4.2e−11 in summed ISR oscillator strengths.

On a Perlmutter A100 the same assignments and window sizes were
recovered. Against independent adcc results the maximum differences
were 4.5e−14 Eh in CIS energies, 2.1e−13 Eh in ADC energies,
2.1e−10 in scores and 7.4e−11 in summed strengths. CUDA tests also
checked all ten small determinant systems below, six combinations
of CVS options and the LiH Π pair with two eigensolvers.

| Three CIS targets | ADC roots in each attempt | Matched ADC groups, one-based | Final lower bound | Competitor upper bound |
|---|---:|---|---:|---:|
| H₂O/cc-pVDZ | 3 | 1, 2, 3 | 2.85576 | 1.95304 |
| CH₂O/6-31G* | 3 → 4 | 1, 3, 4 | 2.68472 | 2.00929 |
| LiH/cc-pVDZ | 3 | 1, (2, 3) | 1.90477 | 1.00249 |
| CO/cc-pVDZ | 3 | (1, 2), 3 | 1.90476 | 1.00732 |

The initial CH₂O prefix had a third-target tail bound of 0.97765.
Its apparent assignment scored at least 1.85842 against a possible
2.83650 for a competitor. The fourth ADC state alone carried
0.82670 of the third target. The new upper bound on the remaining
weight was 0.15085. Root 2 remains accessible in `selection.adc`.

Ten STO-3G controls used complete spectra of 10–37 states from
[explicit determinants](../benchmarks/uadc_xas.py). In each case
we compared the projections, total omitted weight and winning gap
against every admissible assignment of two targets in reverse order.
The controls cover NH₂ UHF with different frozen indices in the two
spins, water singlets and triplets, and nonprefix water CVS with
one selected hole. We tested a conventional correlation step on
fitted HF and a fitted step on conventional HF. The minimum guaranteed
gap was 0.97483. Score errors were below 2.7e−15. Additional tests
vary core correlation and double-core inclusion separately, apply
independent rotations of both LiH Π subspaces, and force expansion
when a neighboring state lies within two margins of the last enclosure.

## Native ORCA 7.0.0 observations

[ORCA `5.5.4.2](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
describes `FollowCIS` as following the initial singles guess.
It lists `RootHoming`, `NInitS` and `UseCISUpdate` separately.
It describes the closed-shell ADC2 module and EOM-like moments.
We retain the Electrolites Hermitian ADC(2) equations and ISR
properties. No undocumented selection algorithm is assumed.

The [archive](../benchmarks/data/adc_cis_homing_orca7.json)
contains 42 matched ADC2 inputs and four standalone conventional
CIS controls. The standalone cases request six states each except
CO, which needs seven to finish the second Π pair. All 25 energies
agreed with an unfitted AO TDA calculation within 2.6e−8 Eh and
complete-group oscillator strengths within 1.0e−5. These independent
CIS calculations do not expose the internal MDCI guesses.

For the ADC2 runs all 42 shell statuses were zero. We accepted
41 after checking termination, every batch, printed labels, the
property file, final energy and all three length tables. Twelve
accepted spectra had a permutation of output labels, including
exchanges within a degenerate pair. Twelve missed a member of the
low-energy prefix. These are different diagnostics. The native
ranks below use a 0.1 meV energy match to the corresponding
`FollowCIS false` reference, with five reference roots for CH₂O.

| CH₂O controls | Printed guess size | Target ranks |
|---|---:|---|
| Three roots, FollowCIS off | 120 | 1, 2, 3 |
| FollowCIS on, RootHoming off | 120 | 1, 2, 3 |
| FollowCIS on, NInitS 3, 6, 8 | 9, 18, 24 | 1, 3, 2 |
| FollowCIS on, NInitS 9, 10, 11, 12 | 27, 30, 33, 36 | 1, 3, 4 |
| FollowCIS on, NInitS 20, 30, 40, 65 | 60, 90, 120, 192 | 1, 3, 4 |
| FollowCIS on, NInitS omitted or 0 | 120 | 1, 3, 4 |
| FollowCIS on, DoRootwise on | 120 | 1, 3, 4 |
| Five roots, FollowCIS on | 192 | 1, 3, 4, 5, 2 |

Across these inputs the printed size followed the smaller of the
singles dimension and `NRoots` times a multiplier. Explicit positive
`NInitS` set that multiplier. With `NInitS` omitted or zero we saw
40 for these runs. The change between 24 and 27 guesses is specific
to this setup. With `DoLanczos true` the three-root CH₂O calculation
stopped at 150 iterations with residual 7.29164e−7 and no normal
termination. A separate 350-iteration budget converged in 187
iterations at 9.393e−9, giving ranks 1, 3, 4.

In CO the first two standalone CIS levels form a Π pair, followed
by a single state. The independent fitted ADC(1) guide has the same
order. Native `FollowCIS true` with homing placed ADC rank 3 first,
followed by the lower pair. The length tables and property arrays
put label 1 last, and the final energy corresponded to that label.
The archive retains RHS amplitudes in target order and
`printed_order` maps each sorted table row back to its label.
Some intermediate Davidson iterations printed complex-eigenvalue
warnings and repeated lines. The parser records the warnings and
coalesces only verbatim echoes after the warning. A repeated or
missing step otherwise fails validation. These observations do not
establish the ordering of ORCA's internal guess vectors.

```sh
python -m benchmarks.adc_cis_homing_orca --audit
python -m benchmarks.adc_cis_homing_orca --run NEW_DIR --orca /path/to/orca
python -m benchmarks.adc_cis_homing_orca --read NEW_DIR --save new.json
python -m benchmarks.adc_cis_homing --tiny
python -m benchmarks.adc_cis_homing --adcc
python -m benchmarks.adc_cis_homing --gpu --adcc
```
