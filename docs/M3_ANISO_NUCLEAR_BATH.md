# Electronic coherence in an interacting nuclear bath

[`aniso_nuclear_bath.Bath`](../electrolites/aniso_nuclear_bath.py)
computes the complex coherence of two electronic states conditioned
on an initially unpolarized nuclear environment. It uses free induction,
an ideal Hahn echo or equally spaced ideal refocusing pulses. It can
propagate the entire nuclear bath for a small system or approximate a
larger bath with the ensemble cluster-correlation expansion (CCE).
This is an independent extension of [electronic hyperfine
parameters](M3_ANISO_HYPERFINE_EPR.md). For finite microwave pulses
and resolved electron–nuclear transitions see [ESEEM](M3_ANISO_ESEEM.md).
For an implanted muon whose polarization can transfer to other spins,
see [muon spin rotation and relaxation](M3_ANISO_MUSR.md).

## Starting from orbitals

```python
import numpy as np
from benchmarks.aniso_eseem import amidogen, ISOTOPES
from electrolites import aniso_nuclear_bath as nb

soc = amidogen()
bath = nb.Bath.from_qdpt(soc, ISOTOPES, [.15, -.19, .24], states=(0, 1))
print(bath.projection.gaps_mhz, bath.projection.ratios)
t = np.linspace(0., .5, 101)                 # total free evolution in us
hahn = bath.coherence(t, pulses=1, order=None)
cpmg = bath.coherence(t, pulses=8, order=3)
```

The isotope mapping orders the sites by zero-based atom indices in
mapping iteration order. Supply records with spin, signed nuclear g
and an optional quadrupole tensor `q_mhz` in I·Q·I. Isotope records
with `Z`, `I` and `g_N` are also accepted. A quadrupole moment in barns
alone cannot determine the tensor. This example selects ¹⁵N and both
¹H. `pnmr.cas_hyperfine` supplies the three electronic operators per
site in the same spin–orbit basis as `SpinOrbitModel.from_qdpt`.
The one-electron terms are contact, spin dipole and paramagnetic
spin–orbit. No electronically mediated internuclear coupling is inferred.

For explicit input, `Bath.from_states` accepts a spin–orbit model
and [`hf.Nucleus`](../electrolites/aniso_hyperfine_epr.py) records
with three electronic matrices per nucleus. `Bath.from_tensors` accepts
an electronic spin, g[field,spin], D in cm⁻¹, and records with A in
S·A·I. `Bath(field_t, sites, pairs=...)` directly uses `Site` records with
a 2×3 array of nuclear shifts per site, one row for each electronic
branch. All shifts, A, Q and couplings use **cyclic MHz**. All methods
use a common Cartesian frame. Signed moments are in nuclear magnetons.

## Projection and evolution

Diagonalize the electronic Hamiltonian including the applied field
in T. Select two nondegenerate roots in order of increasing energy.
For branch j and site i project the three electronic operators onto
that state, a_ji = ⟨j|A_i|j⟩. The conditional nuclear Hamiltonian
divided by h is

```text
H_j = Σ_i [ (a_ji − g_Ni μ_N B/h)·I_i + I_i·Q_i·I_i ]
      + Σ_{i<k} I_i·J_ik·I_k .
```

An exact electronic degeneracy blocks the projection. The reported
diagnostic is

```text
r_j = Σ_i I_i Σ_a || (1 − |j⟩⟨j|) A_ia |j⟩ ||₂ / min_{k ≠ j}|E_j − E_k| .
```

The numerator bounds the norm of the bare off-diagonal coupling by
the triangle inequality. `max_mixing` optionally rejects excessive
ratios. The bare gap does not include nuclear splittings. The ratio
cannot bound accumulated phase errors, or guarantee accuracy near a
combined electron–nuclear resonance. The pure dephasing model omits
electron transitions during free evolution, orbital response to
the field, pulse errors, lattice relaxation and nuclear polarization.

Supply custom `pairs` as (i, k, J) with zero-based **bath** indices,
each pair once. A scalar denotes isotropic coupling. Interchanging
the indices transposes the tensor. `dipolar_pairs` and `from_qdpt`
construct all nuclear dipole tensors within an optional distance
cutoff in Å using

```text
J_ik = (μ₀/4π) μ_N² g_Ni g_Nk (1 − 3 uuᵀ) / (h r³).
```

Here u is the unit separation vector. The full tensor is the default.
A unit `secular_axis` n gives the average under common rotations
about n, (nᵀJ n)(3nnᵀ−1)/2 for the dipolar case. This retains
flip-flops even for unlike nuclei. Check both distance and secular
truncations against the full Hamiltonian where feasible.

The argument `total_us` is the entire free evolution. Zero pulses
gives free induction. N ideal π pulses at (j − 1/2)t/N exchange
the two branches. For a cluster C prepare the identity divided by
its dimension d. Let U_j follow the path starting on branch j.
The bath factor is L_C = Tr(U₁† U₀)/d. The bare electron phase
and instrumental readout are outside this definition. For even
N = 2m define A and B as the two propagators over t/(2N).
Direct multiplication gives U₀ = (ABBA)^m and U₁ = (BAAB)^m.
For odd N append BA and AB, respectively, on the left. Pulse phases
in XY8 and CPMG give the same bath factors for ideal instantaneous
exchanges in this projection.

## What order means

The ensemble expansion follows [Yang and Liu, Phys. Rev. B 79,
115320](https://doi.org/10.1103/PhysRevB.79.115320), especially
[the product and truncation in section II](https://arxiv.org/pdf/0902.3055#page=3).
For each cluster C, use the Hamiltonian restricted to its spins
and internal bonds. Divide its trace L_C by the product of irreducible
factors for all proper subsets. Multiply irreducible factors through
the requested order. Product initial conditions make disconnected
irreducible factors one.

The implementation derives integer powers of the **raw** traces by
descending subset inversion. Starting from one per retained connected
cluster, subtract each larger power from every strictly contained
connected cluster. Zero powers cancel before numerical evaluation.
A connected component within the order therefore needs only its own
trace. This handles exact zeros that cancel algebraically. Accumulate
log magnitudes and phases. If a remaining negative power has magnitude
of the base at or below `denominator_tol`, the truncated quotient is
unsafe and an exception identifies the cluster. Values of |L| above
one by more than 10⁻⁷ trigger a warning and remain visible.

Default limits are 256 product states per dense solve and 100,000
clusters. `order=None` forces a full-bath solve even for disconnected
components. Hold the physical graph and observation times fixed while
raising the order. Small orders can get worse before converging.

## Independent tests and a failure case

The [tests](../tests/test_aniso_nuclear_bath.py) compare the ordered
sequence to explicit electron flips and a 12-dimensional density matrix
including an I = 1 quadrupole, a nonsymmetric bond and complex spin
operators. A five-site graph uses direct subset recursion including
disconnected subsets at every order. Separate controls cover the
one-spin echo, isotope signs and dipolar units in SI, electronic basis
changes, zero denominators and degenerate states.

The [NH₂ replay](../benchmarks/aniso_nuclear_bath.py) uses a 6-31G
ROHF CAS(5,4) reference with three doublets and a quartet. The ten
spin–orbit states times three spin-half nuclei give 80 states. The
reference prepares an electronic superposition over the lowest two
field eigenstates and swaps just those roots at t/2. For 101 total
times between zero and 0.5 μs the maximum absolute errors relative to
the complete **nuclear** propagation are

| Scale on (0.15, −0.19, 0.24) T | max r | 80 states, diagonal A only | 80 states, full A |
|---:|---:|---:|---:|
| 1 | 0.04870 | 1.13×10⁻¹² | 0.03182 |
| 10 | 0.00487 | 1.61×10⁻¹¹ | 0.00717 |
| 50 | 0.00097 | 8.98×10⁻¹¹ | 0.00222 |

Separately, keep the electron projection fixed and sample 0 to 40 μs
every 0.025 μs at the first field. The maximum Hahn errors at orders
1, 2 and 3 are 0.868, **62.16** and zero. A small single-spin trace
in the denominator makes the second-order answer unphysical. Use
the complete eight-dimensional nuclear solve in this case. The
[replay](../benchmarks/aniso_nuclear_bath.py) intentionally triggers
the warning.

## Experiment with six ¹³C pairs

[Abobeih et al., Nat. Commun. 9, 2552](https://doi.org/10.1038/s41467-018-04916-z)
measured a single NV center at 3.7 K. We use [Fig. 4b, Eq. (6) and
Supplementary Tables I, III and IV](https://arxiv.org/pdf/1801.01196).
The reported pulse interval parameter τ is **half** the interpulse
delay. Evaluate at total time 2Nτ with τ an integer multiple of the
reported ¹³C period 1/(0.432004 MHz). This suppresses the isolated
spin resonances. We read only the 224 and 192 filled blue markers at
N = 16 and 32 from the PDF vector form, using the printed axis ticks
and circle center. No theoretical line is included. These digitized
values retain plotting precision and lack individual counting errors.

Use 12 nuclei in six disjoint pairs at 403.553 G. Convert X/2π
and Z/2π from kHz in Table IV to MHz. Set each J to diag(X, X, −2X)
in cyclic units. Set branch zero shifts to zero and the branch one
longitudinal shifts to ±Z/2. The antiparallel sector then has the
paper's pseudospin splitting X on one path and √(X²+Z²) on the
other. The polarized sectors contribute a constant half. This
explicit four-state calculation agrees with six separate pseudospin
propagations to 2.5×10⁻¹³ on the replay grid. CCE2 includes the
complete dynamics of this graph. The real solid can have additional
interactions.

The geometry control uses a₀ = 3.5668 Å, field along [111] and the
six lattice choices from Table III. It gives |X|/2π = 236.65,
236.65, 75.91, 2061.06, 186.81 and 133.43 Hz. Table IV instead
uses measured 244, 247, 83, 2082.7, 186.8 and 133.8 Hz.
For pair 4, directly combining the two measured Ramsey frequencies
2.0827 and 2.0843 kHz gives Z/2π = 0.08165 kHz. The authors
explicitly choose 0.230 kHz by fitting decoupling data because X
dominates the splitting and multiple pairs may contribute. We keep
both cases.

Following Eq. (6), fit only the residual envelope
F = 1/2 + A Re(L) exp[−(t/T)ⁿ] with equal weights. Also transfer
the N = 16 fit to N = 32, fixing A and n and multiplying T by
2^0.799 from the published scaling law. All cases use identical
fitting and timing conventions.

| Model | RMSE N = 16 | RMSE N = 32 | N = 32 with transferred envelope |
|---|---:|---:|---:|
| Independent nuclei | .07128 | .06833 | .06876 |
| Pair 4 from Ramsey only | .04031 | .04084 | .04175 |
| Geometry X and Table IV Z | .03569 | .03247 | .03410 |
| Table IV X and Z | .03520 | .03159 | .03341 |

For Table IV the fits (A, T in ms, n) are (0.50844, 9.0308, 2.7352)
and (0.49485, 15.4973, 2.5891). Correlations are 0.9811 and 0.9842.
The amplitudes are empirical and unconstrained by the physical
upper limit of 1/2 for an ideal normalized measurement. The transfer
is a consistency check. The pair parameters and power law already
incorporate experiments from the same study.

## Reproduction

```bash
python -m pytest -q tests/test_aniso_nuclear_bath.py
python -m benchmarks.aniso_nuclear_bath
# Optional Fig. 4b comparison, tested with pypdf 7.2.0
work=$(mktemp -d)
curl -fLsS https://arxiv.org/pdf/1801.01196 -o "$work/abobeih.pdf"
python -m benchmarks.aniso_nuclear_bath --nv "$work/abobeih.pdf"
```

The reader checks SHA-256
`c6494c49516f932fe93886578f0aef00f1ef6498e9a03fd15b0cbeb63b6a2686`.
