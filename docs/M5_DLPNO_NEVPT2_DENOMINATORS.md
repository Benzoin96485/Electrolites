# F07. Dyall denominators and canonical imaginary shifts

Both [local FIC-NEVPT2](M5_DLPNO_NEVPT2.md) and the complete RI-FIC
comparator can audit each root and class A–H. Strict positive diagonals
remain the default. Only the diagonal RI comparator offers a signed
diagnostic solve or an imaginary shift. The coupled local equations keep
their positivity checks in every mode.

## Reproduce the high-root control

From the repository root, this example reads a compact BeH₂ orbital
archive, solves its three-state singlet CAS(2,2) problem and compares
the third root with the saved ORCA energy. All energies are in hartree.

```python
from benchmarks import dlpno_nevpt2_denominators as controls
from electrolites.dlpno_nevpt2 import (
    DenominatorOptions, DyallDenominatorError, canonical_ri_limit,
    canonical_ri_states, dlpno_nevpt2,
)

cases, observed = controls.load()
mc = controls.states.reference(cases["BeH2"])
quiet = DenominatorOptions(max_warnings=0)
local = dlpno_nevpt2(mc, preset="NormalPNO", denominators=quiet)
print(local.denominators["H"].minimum_gap)
try:
    canonical_ri_limit(mc, root=2)
except DyallDenominatorError as err:
    print(err.root, err.cls, err.value)
else:
    raise AssertionError("expected a negative diagonal on this root")

audit = canonical_ri_limit(
    mc, root=2, denominators=DenominatorOptions(allow_negative=True),
)
print(audit.e_corr, audit.norm)
levels = canonical_ri_states(
    mc, roots=[2, 0], denominators=quiet, imag_shift=0.2,
    h_backend="cpu", h_workspace_mb=1, keep_results=True,
)
third = levels.by_index(2)
for k in "ACD":
    d = third.denominators[k]
    print(d.cls, d.minimum_gap, d.minimum_absolute_gap, d.negative)
r = third.result
print(r.e_corr, sum(r.projected.values()), sum(r.shift_correction.values()))
assert abs(r.e_corr - observed["BeH2-FIC-Shift"]["states"][2]["e2"]) < 1e-9
assert third.denominators["C"].small_positive == 1
assert third.denominators["A"].minimum == audit.denominators["A"].minimum
```

The third root is deliberately difficult. Its unshifted A contribution
is positive, and a single coordinate accounts for most of the A norm.
The shift changes the perturbation model. Always inspect the size of the
change and the selected active space before using a shifted result.

## Report semantics

Set `denominators=DenominatorOptions()` on either single-root driver or
the [state batch](M5_DLPNO_NEVPT2_STATES.md). By default the report is
empty. A positive `imag_shift` automatically enables reports in
`canonical_ri_limit` and `canonical_ri_states`. Each `RootEnergy` retains
the reports even with `keep_results=False`.

For active metric eigenchannel $\mu$ after orthogonalization and
diagonalization of the active Dyall block, let $\omega_\mu$ be the
active energy relative to the reference. The unshifted diagonal is

$$
d_{\mu I A} = \omega_\mu - \sum_{i \in I} F_{ii}
                             + \sum_{a \in A} \epsilon_a.
$$

The canonical comparator uses eigenvalues of the inactive and virtual
Fock blocks. In a local calculation $F_{ii}$ is evaluated in the
current inactive basis and the $\epsilon_a$ belong to the **retained**
semicanonical domain of the block. Coupling through off-diagonal
inactive Fock elements changes the spectrum. Local extrema describe
the preconditioner and cannot establish positive definiteness. A trial
outside the final retained space can still fail the positivity check
while constructing PAOs, PNOs or screened estimates.

Each entry in `result.denominators` is a `DenominatorReport`.

- `root` is the zero-based global CI index. `cls` labels the excitation
  class. `minimum_gap` is the smallest **signed** $d$.
  `minimum_absolute_gap` is $\min |d|$. The corresponding `minimum`
  and `nearest_zero` objects retain the sign, the correlated inactive
  indices `holes`, domain-local `particles`, and the zero-based `group`
  and `channel` within the equation. `parity` distinguishes exchange
  symmetry. Empty spaces have count zero and empty extrema (`None`).
- `count`, `negative`, `zero` and `small_positive` refer to solver
  coordinates. For two particles only $a\le b$ contributes, with $a<b$
  for negative parity. For packed holes, negative parity vanishes at
  $i=j$. Directed class E counts its ordered solver coordinates with
  both channel copies. Those counts can exceed the dimension of its
  packed physical space. Repeated-index padding is excluded from the
  packed counts. The H channel has exactly zero active contribution.
- `minimum_koopmans` and `negative_koopmans` report active eigenvalues
  before adding the inactive and external terms. H has no active
  Koopmans matrix. A tolerance of $10^{-10}$ Eh suppresses numerical
  zeros in the negative active count. Complete diagonal signs use exact
  comparisons. The archived CH₂ ground root has a D active minimum near
  −0.032414 Eh and a **positive** D minimum near 0.753127 Eh.
- `threshold` defaults to 0.01 Eh. The small positive condition is
  $0<d<\text{threshold}$. Exact zeros and negative values are always
  counted. `max_warnings` defaults to 5. It bounds `examples` and the
  per-coordinate messages per class and root, keeping the flagged
  coordinates closest to zero. Counts, extrema and active warnings
  are separate. A value of 0 suppresses examples and all log messages
  from the report without losing counts or extrema.
- The scan streams semicanonical blocks. A sorted two-particle spectrum
  needs only its smallest allowed entry when the whole block is above
  threshold. Otherwise it processes one row at a time, with binary
  searches for the sign and threshold boundaries. It never retains the
  full two-particle denominator table across pairs. A high threshold
  can increase the cost of this diagnostic substantially.

A nonpositive diagonal raises `DyallDenominatorError` by default. It
includes `root`, `cls`, `holes`, `particles`, `channel` and `value`.
The first failing trial can differ from the global minimum. Only the
canonical comparator accepts `DenominatorOptions(allow_negative=True)`.
This is an explicit request to examine an indefinite diagonal problem.
A finite negative denominator can give a positive term and a large
first-order norm. An exact unshifted pole still raises. A small finite
gap stays finite and is never clipped. The local CG solver also checks
curvature during iteration. DIIS uses the same local diagonal guard.

## Shifted canonical response

The [ORCA 7 manual, §3.18.6](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/NEVPT2.html)
restricts imaginary shifts to canonical FIC. The manual recommends
checking reference and RDM approximations first. Here the active
contractions use the existing full-CI reference and F07 active metric
threshold. There is no cumulant model or selected-CI reconstruction.
The test cases below deliberately use high roots in small active spaces.

For a real projected source $b$ and $\eta>0$, the implementation uses
the real part of the imaginary-shifted resolvent, as in
[Forsberg and Malmqvist (1997)](https://doi.org/10.1016/S0009-2614(97)00669-6)
and [Battaglia et al. (2022), Eqs. 12–14](https://pmc.ncbi.nlm.nih.gov/articles/PMC9367007/).
Here the semicanonical RI-FIC inverse is already diagonal. With $s$ the
hypotenuse of $d$ and $\eta$,

$$
t = \operatorname{Re}\frac{-b}{d+i\eta}
  = -\frac{b d}{d^2+\eta^2} = -\frac{b(d/s)}{s}.
$$

The last form avoids division by $d$ and yields exactly zero at $d=0$.
The squared norm is $t^Tt$ for these real coefficients.
`projected` stores $b^Tt$ by class. `e_class` stores the Hylleraas
functional evaluated with the unshifted diagonal,

$$
E^{(2)} = 2 b^T t + t^T D t
        = -\sum_j b_j^2
          \frac{d_j(d_j^2+2\eta^2)}{(d_j^2+\eta^2)^2}.
$$

`shift_correction` is the difference between those two energies by
class. `e_corr` sums `e_class` and `norm` sums `norm_class`.
`residuals` checks $s t + b(d/s)$ for a positive shift and $d t+b$ at
zero shift. The unshifted projected and functional energies coincide.
Tiled CPU and GPU H contractions reuse the existing six work matrices.
The imaginary shift does not consume another H tile. The shift is
independent of the local DIIS update parameter `level_shift`. Negative
or nonfinite imaginary shifts are rejected.

## Independent controls

[The benchmark](../benchmarks/dlpno_nevpt2_denominators.py) builds a
complete active-space CI vector in each saved orbital span. A second
implementation constructs explicit spin determinants and applies the
Dyall Hamiltonian with `mrpt2_ref`. It projects out the metric null
space at $10^{-6}$, diagonalizes the projected matrix $G$ to check
both extrema and solves $(G+i\eta I)x=-v$ as a **complex** system.
It takes the real part only after the solve. The determinant check
shares the CAS reference and fitted integrals with F07. It constructs
its own active and external operators.

For the third BeH₂ root the determinant comparison covers A–E.
A and B use four spatial orbitals. A virtual Fock rotation separates
each one-particle class into 30 independent five-orbital sectors.
There are 4, 3, 30, 120 and 120 retained metric directions respectively.
The smallest signed and absolute gaps agree within
$1.1\times10^{-13}$ Eh on the CPU. For $\eta=0,0.02,0.2$ the largest
absolute error among class projections, corrected energies and squared
norms is below $4\times10^{-14}$ on the CPU.

| Class | Minimum signed gap | Nearest absolute gap | Negative | Positive below 0.01 |
|---|---:|---:|---:|---:|
| A | −0.001916045 | 0.001916045 | 1 | 0 |
| C | −0.135806744 | 0.007664589 | 3 | 1 |
| D | −0.039827308 | 0.010354332 | 1 | 0 |

| Shift | Total correction | Squared norm | A contribution |
|---:|---:|---:|---:|
| 0 | −0.062799962274 | 0.122464810176 | +0.000054500622 |
| 0.02 | −0.063055794509 | 0.059989367638 | +0.000000328508 |
| 0.2 | −0.063231789119 | 0.050799776627 | −0.000000563465 |

At 0.2 Eh, the projected energy alone is −0.061254097103 Eh. The
additional −0.001977692016 Eh from the functional matters. Exact active
determinants reproduce the negative gaps in this model. The evidence
here does not require RDM screening to generate these signs. It also
does not establish that this restricted CAS describes the experimental
excited state.

[The tests](../tests/test_dlpno_nevpt2_denominators.py) extend the
complex determinant check to **all eight** classes on seven-orbital
singlet CH₂ and doublet NH₂ controls at $\eta=0.27$. They also compare
the tiled H spin sum against independent ordered $ijab$ sums with
mixed signs, force tiling on all three axes, and exercise exact zero
poles separately in an active channel and H. The streamed scan is
compared with explicit enumeration including equal-index exclusions,
zeros and exact threshold ties.

## ORCA 7.0.0 observations

[The compact archive](../benchmarks/data/dlpno_nevpt2_denominators_orca7.npz)
records 92 normally terminated, converged ORCA calculations. The six
original state references reuse the
[state archive](../benchmarks/data/dlpno_nevpt2_states_orca7.npz).
The five additional high-root controls use def2-SVP, def2/JK, RIJK,
all electrons and `D3TPre 0` and `D4TPre 0`. LiH, H₂O, BeH₂ and CH₄
use three singlets in CAS(2,2). NH₃ uses six singlets in CAS(4,4).
These are numerical stress tests. Their small active spaces are
deliberate. The extractor checks the reference energies, orbital
metric and spans, RI path, root labels, class and total sums, and the
printed denominator and shift information.

The 58 FIC jobs contribute 208 root records and the 34 DLPNO jobs
contribute 118, including repeated settings for display controls.
For 125 FIC root/shift combinations the CPU and A100 replays each differ
from ORCA by at most $6.78\times10^{-11}$ Eh in the second-order energy
and $4.34\times10^{-11}$ Eh in a class. The largest difference
from a printed active minimum is $4.78\times10^{-7}$ Eh at its output
precision. For the five high-root controls the unshifted FIC warnings
identify 24 negative coordinates. They occur only on the highest
included singlet in each case.

| System | A | C | D |
|---|---:|---:|---:|
| LiH | 0 | 4 | 0 |
| H₂O | 0 | 1 | 0 |
| BeH₂ | 1 | 3 | 1 |
| CH₄ | 0 | 6 | 6 |
| NH₃ | 0 | 2 | 0 |

The following distinctions matter when using these warnings.

1. **Meaning of a shifted warning.** The unshifted F07 eigenvalues
   reproduce the raw printed values within $1.32\times10^{-10}$ Eh.
   For BeH₂ the A warning at $\eta=0$ gives −0.00191604478125 Eh.
   At $\eta=0.2$ the same coordinate is printed as −10.43960645312077 Eh.
   Writing the Hylleraas contribution as $-b^2/d_\text{eff}$ gives

   $$
   d_\text{eff}=\frac{(d^2+\eta^2)^2}{d(d^2+2\eta^2)}.
   $$

   Substitution of the **printed unshifted** values predicts the
   shifted warnings within $7.1\times10^{-12}$ Eh. This checks the
   formula separately from rounding in the MO export. The large value
   is consistent with an energy-equivalent denominator. Interpreting
   it as a physical excitation gap would hide the near-zero pole.
   The identity holds for $d\ne0$. F07 always reports the raw gap.

2. **Warning controls.** In CH₄, `MaxWarnings 1` gave six D messages
   and one C message. At 2, six D messages and two C messages appeared.
   At 0, no coordinate values were printed and seven limit messages
   appeared per FIC root. This is evidence of class-dependent warning
   behavior in this version. `TSmallDenom 10` gave no positive
   coordinate warnings in these controls, including CH₂ with
   `PrintLevel 3`. BeH₂ also gave no warning for the positive C
   diagonal at 0.007664589 Eh with `TSmallDenom 0.01`. The observations
   leave other uses of the input threshold open. F07 defines an
   explicit small-positive threshold and applies one cap per class.

3. **Which solver changed.** All archived DLPNO runs with a modified
   imaginary shift retained their unshifted class and total energies
   at the printed precision. They gave no coordinate warnings. This
   agrees with the manual's restriction to canonical FIC. A negative
   `imaginary -0.2` in the CH₂ FIC control also left the printed
   energies unchanged. F07 rejects that input. The local replay uses
   NormalPNO with the first selected inactive basis. For the solvable
   roots the largest observed local difference is 3.86 μEh on the
   selected formaldehyde control, within the previously documented
   [local screening differences](M5_DLPNO_NEVPT2_STATES.md). H₂O, BeH₂
   and CH₄ root 2 trip our local positivity guard in C, D and C
   respectively. ORCA printed energies for all three. We do not infer
   a local shifted solve, convergence, or an error in those energies
   from normal termination alone.

## Reproduction

```sh
python -m pytest -q tests/test_dlpno_nevpt2_denominators.py
python benchmarks/dlpno_nevpt2_denominators.py BeH2 CH4
python benchmarks/dlpno_nevpt2_denominators.py
python benchmarks/dlpno_nevpt2_denominators.py --gpu
python benchmarks/dlpno_nevpt2_denominators.py --run-orca /scratch/new-directory
python benchmarks/dlpno_nevpt2_denominators.py --extract /scratch/existing-directory
```

The regeneration command needs ORCA 7.0.0 and `orca_2mkl` on PATH.
It creates a new directory, checks the outputs and writes a fresh
`denominators.npz` there. The GPU replay puts the F07 active contraction
and tiled canonical H on CUDA. The complex determinant solve, CASCI
reference generation and local pair iteration stay on the CPU.
