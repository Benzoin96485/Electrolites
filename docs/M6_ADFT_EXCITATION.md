# TD-ADFT and TDA on a stationary X-alpha fit

The [ADFT reference](M6_ADFT.md) has an explicit real adiabatic kernel.
Restricted calculations support singlets and triplets. Unrestricted
calculations include both spin channels in the spin-conserving space.
A state may have spin contamination. The comparison below uses root order
within that space and selects the first root of the specified spin sector
for restricted orbitals.

```python
from pyscf import gto
from electrolites import adft

mol = gto.M(atom='O 0 0 0; H .1 0 .96; H .73 .57 -.33', basis='def2-svp')
mf = adft.ADFT(mol).run(conv_tol=1e-12, conv_tol_grad=2e-9)
td = mf.TDDFT(frozen=1)
e, xy = td.dense_kernel(nstates=4)
print(e, td.oscillator_strength())
triplet = mf.TDA(frozen=1).set(singlet=False)
print(triplet.dense_kernel(nstates=4)[0])
```

## Orbital selection and solutions

The default `frozen=None` includes every occupied and virtual orbital.
A positive integer freezes that many occupied orbitals in **each** spin
channel in this example. Only the excitation space changes. The complete
occupied density determines the SCF orbitals, the Coulomb potential and
both fitted exchange terms. With the ORCA 7.0.0 defaults in these decks,
the printed occupied orbital indices start at 1 for H₂O, H₂O⁺ and NH₂.
H₂ starts at 0. H₂O thus uses 76 pairs. H₂O⁺ and NH₂ both use 136 pairs.
An explicit `OrbWin[0] = 0,-1,-1,-1` and its `OrbWin[1]` counterpart
for unrestricted spin restore the full window.

`kernel()` uses the PySCF iterative solver. Check the individual
`converged` flags and consider additional trial roots when states are
close. `dense_kernel(nstates=...)` solves the full small problem. It uses
the transformed three-index integrals of `get_ab()`, independently of
the iterative AO potential application. For a real local kernel,
$A-B=D$ is the diagonal matrix of positive orbital gaps. TDA
diagonalizes $A$. TDDFT diagonalizes

$$
D^{1/2}(A+B)D^{1/2}u=\omega^2 u.
$$

For a normalized eigenvector, $X+Y=D^{1/2}u/\sqrt{f\omega}$ and
$X-Y=\sqrt{\omega/f}\,D^{-1/2}u$, where $f=2$ for restricted references
and 1 for unrestricted references. TDA uses $X=u/\sqrt f$ and $Y=0$.
A nonpositive gap, nonpositive spectrum, empty space or excessive workspace
raises an error. The dense implementation does not select a symmetry
sector. Its memory check reserves twelve square pair matrices against
`td.max_memory`. Auxiliary and SCF data also consume memory.

### Iterative convergence and recovery

An unconverged root can indicate a stalled iterative subspace even
when its energy looks correct. With PySCF 2.13.0 on one BLAS thread,
the water example in 6-31G showed `[True, False, True]` for three
singlet TDA roots at `conv_tol=2e-10`. Requesting a fourth vector
allowed the same solver to converge with an independently evaluated
maximum residual of $1.61\times10^{-10}$. Simply lowering the threshold
for linear dependence gave spurious unconverged low roots in this
example.

With the default initial guess, `kernel()` retries an incomplete
iterative search once with one more root when the window permits.
All trial roots must converge in ascending positive energy order.
The implementation checks the X/Y metric and reapplies the AO operator
to the amplitudes. The largest norm of the normalized residual, including
the extra root, must satisfy the original tolerance. Only the requested
roots and amplitudes are returned and saved. A failed retry leaves the
original result and flags intact. `initial_converged`, `solver_used` and
`retry_residual` record what happened. Passing `retry=False` to `kernel`,
giving an explicit starting subspace or selecting a symmetry disables
the retry. Spin windows with unequal numbers of retained orbitals require
`dense_kernel` because the iterative unpacker uses the alpha MO count for
both spins.

Always check `converged` after iterative calculations. For example,
the unrestricted water cation in def2-SVP converged four TDDFT roots on
retry at the same tolerance, while TDA with the same settings could still
stall. Use the explicit dense solution for a small problem in this case.

## Analytical excited-state gradient

`td.Gradients().kernel(state=1)` differentiates the total energy of the
lowest computed state in Eh/bohr. `state=0` returns the ground-state
derivative. `excitation_gradient` on the gradient object holds the
excitation-only derivative. The dense and iterative amplitudes use
the same analytical derivative implementation.

```python
calc = td.Gradients()
g = calc.kernel(state=1)
print(g, calc.excitation_gradient)
print(calc.root_gap, calc.min_curvature, calc.scf_residual,
      calc.td_residual, calc.orbital_residual)
```

The derivation uses the [stationary exchange equations](M6_ADFT.md).
All densities below are per spin. Each represented spin has weight $f$.
For restricted triplets the two spins have opposite transition densities
and identical difference densities. The Coulomb part of the transition
kernel vanishes. Orbital relaxation still uses the charge response.
In the occupied and virtual blocks of the TD window define

$$
D_{oo}=-(XX^T+YY^T),\qquad D_{vv}=X^TX+Y^TY,\qquad
T_{ov}=T_{vo}^T=(X+Y)/2.
$$

The remaining entries vanish. Let $P$ be the ground-state spin density,
$F$ the Fock matrix, $K=\partial F/\partial P$ the induced potential
operator and $N=\partial(T:K[T])/\partial P$ the third derivative
contraction. The colon denotes a trace contraction. At stationary
amplitudes the excitation part of the Lagrangian is the weighted spin
sum of $F:(D+Z)+T:K[T]$, with the metric constraint for the orbitals.
$Z$ is symmetric and makes the expression stationary under allowed
orbital rotations.

For diagonal occupation $n$ (one or zero per spin) and canonical MO
energies $\epsilon$, write

$$
G(Q)=(K[Q]+N)n+\epsilon Q+2K[T]T,\qquad R=G-G^T.
$$

1. Across a frozen/active boundary within an occupied or virtual block,
   set $Z_{pq}=-R_{pq}(D)/(\epsilon_p-\epsilon_q)$. Call this initial
   same-occupation response $Z_f$.
2. Solve $(A+B)z=-R_{vo}(D+Z_f)$ in the **full** SCF charge channel.
   Include both spins for the unrestricted reference. Use the solution
   in the symmetric occupied–virtual blocks of $Z$.
3. With $Q=D+Z$, check that $G(Q)$ is symmetric using the AO response
   operator. Its symmetric part transformed to the AO basis supplies
   the excitation correction to the energy-weighted density $W$.

At fixed AO densities the excitation derivative is
$F^{[x]}:Q + T:K^{[x]}[T] - W:S^{[x]}$, summed with spin weights.
$F^{[x]}:Q$ includes the core Hamiltonian derivative and the first
variation of the fitted interaction gradient. The Coulomb part of the
kernel derivative is twice the RI-J energy gradient at the summed
transition density. The exchange part needs the second variation of
the fitted gradient, including both auxiliary bases and the metric.

Using the notation $H=W_{\rm fit}(a,:,:)$ for the whitened exchange
tensor contraction, put $a_1=M^{-1}q(T)$ and
$V=W_{\rm fit}(a_1,:,:)$, where $M$ is the electronic fit Hessian.
Differentiating the stationary fit twice along $P+tT$ gives

$$
a_2=-M^{-1}(4VH^Ta_1+2HV^Ta_1),\quad
b_1=2L^{-T}H^Ta_1,\quad
b_2=2L^{-T}(H^Ta_2+V^Ta_1).
$$

The fitted $a_2$ induces $N$ directly. The other occurrence of these
responses is the exact second product derivative of the AO–AO–A,
A–A–B and B-overlap contractions in the gradient. The tests compare
both derivatives with independent variations of the first-order fit.

### Scope and checks

Real canonical integer occupations and an isolated spin-conserving
state are required. This implementation forms the full dense spectrum
and the full dense real orbital Hessian even for an iterative input.
It checks the requested root against the ordered spectrum and measures
its gap including roots beyond the returned list. It rejects near-zero
or degenerate roots, degeneracy across the frozen boundary, an unstable
or singular SCF response in the solved channel and large residuals.
The defaults are `gap_tol=1e-6` and `residual_tol=1e-7`. Check each
tolerance against the actual accuracy needed. The Hessian check covers
the represented real rotations. It is not a general test for spin
breaking, complex instabilities or changes of state at other geometries.

Tests include separate occupied and virtual masks for the two spins,
an empty beta channel in H₂⁺, higher roots, an unstable triplet in
stretched H₂, a degenerate omitted partner, closed-shell spin reduction,
translation and rotation checks, and fourth-order energy differences
along a general nuclear direction for element-dependent alpha. The
GPU fit option offloads the cubic exchange contractions. The TD solver,
orbital response and nuclear integrals remain on the CPU.

## Independent ORCA checks

[The 120 archived calculations](../benchmarks/data/adft_excitation_orca7.json)
are 24 center runs with analytical gradients and 96 fresh single points.
Each center uses displacements of the second atom along z by
$h=\pm0.002$ and $\pm0.004$ bohr. The 24 rows are four ground-state
controls, four H₂, eight H₂O, four H₂O⁺ and four NH₂ excited-state
controls. They cover TDA, TDDFT, both restricted spin sectors and
the default and complete orbital windows where these differ. The
step convention is $0.5291772083$ Å/bohr.

The energies in each row are in Hartree, in the order
`[center, -2h, -h, +h, +2h]` for positive $h=0.002$ bohr.

* `scf` is the printed total ground-state energy. `parts` stores
  nuclear repulsion, one-electron energy, ADFT Coulomb and ADFT exchange.
  Their sum recovers `scf` within $10^{-10}$ Eh. Every excited-state
  input gives the same `scf` as its separate ground-state input at
  the same geometry to this precision.
* `roots` contains four excitation energies from `calc.property.txt`,
  computed as `CIS_Energies.totalEnergy - e0`. The triplet block follows
  the singlet block for restricted triplets. The collector checks the
  printed energies, multiplicity block size, ground-state energy,
  inclusive `windows` and normal SCF and response termination.
* `total` is `FINAL SINGLE POINT ENERGY`. It agrees with $E_0$ for the
  ground state and $E_0+\omega_1$ for the first specified excitation
  within $10^{-10}$ Eh. There is no additional ground-state Coulomb
  energy here. This check is independent of the separate
  [RI-RPA@ADFT discrepancy](M6_ADFT.md).
* `gradient` is the Cartesian gradient in Eh/bohr from `calc.engrad`.
  Its associated energy must agree with `total`. For every excited
  center the output contains `EXCITED STATE GRADIENT DONE`.

The independent SCF and dense kernel recover 120 ground-state energies
to $1.11\times10^{-10}$ Eh and 400 excitation energies to
$4.37\times10^{-10}$ Eh. The 24 fourth-order total energy derivatives
differ by at most $9.34\times10^{-9}$ Eh/bohr between the programs.
All displacements retain the same occupied and virtual ranges.
The smallest gap to the next root of the selected sector is 0.06331 Eh.

### ORCA 7.0.0 excited-state gradient discrepancy

The table compares ORCA with its own finite differences. Define
$D_h=[E(+h)-E(-h)]/(2h)$ and $D^{(4)}=(4D_h-D_{2h})/3$. Every entry
is in Eh/bohr for the second atom's z direction. These are the first
TDDFT roots in the default window.

| System | ORCA analytical | $D_h$ | $D_{2h}$ | $D^{(4)}$ | $D^{(4)}$ of ground J |
| --- | ---: | ---: | ---: | ---: | ---: |
| H₂ | −0.02166194 | −0.17388010 | −0.17388285 | −0.17387918 | −0.3420407 |
| H₂O | −0.35460427 | −0.09566124 | −0.09566580 | −0.09565972 | −2.1683744 |
| H₂O⁺ | −0.42113957 | −0.06709018 | −0.06709407 | −0.06708888 | −1.6533809 |
| NH₂ | −0.32003573 | −0.04498788 | −0.04499096 | −0.04498685 | −1.8006481 |

The four analytical ground-state controls agree with fourth-order energy
differences to $6.55\times10^{-10}$ Eh/bohr. All 20 excited-state
controls have errors between 0.152 and 0.355 Eh/bohr. Restoring the
occupied core, switching to TDA or changing restricted spin sector
preserves the discrepancy. The two central stencils differ by at most $4.60\times10^{-6}$ Eh/bohr.
Across the 20 cases, the discrepancy differs by at least 0.1249 Eh/bohr
from either sign of the ground-state Coulomb derivative, and by at
least 0.0138 Eh/bohr from either sign of the exchange derivative.
Differentiating $\omega_1$ alone instead of the total energy leaves
a mismatch of at least 0.1210 Eh/bohr. These data exclude step-size
error and a simple extra or missing ground-state energy term.
The ORCA output reports construction of an XC kernel and third derivative
on a grid during the excited-state gradient. This warrants checking
the exchange response. The log alone cannot establish the cause.
Treat the analytical ORCA entries here as diagnostics.

### Analytical derivative validation and omission control

The replay also computes the present analytical ground and excited
gradients for all 24 centers. Here are absolute maxima in Eh/bohr for
the second atom's z component.

| Fit backend | Against local total energy differences | Against ORCA total energy differences |
| --- | ---: | ---: |
| CPU, two threads | 1.33e−8 | 6.56e−9 |
| A100 fit, one host thread | 1.48e−8 | 6.56e−9 |

As a diagnostic, the benchmark records the three explicit exchange
gradient contributions from $E_x(P)$, its first variation along $Q$
and its second variation along $T$. Subtracting their sum **after**
the calculation leaves the orbitals, response solution and all
non-exchange contributions unchanged. The maximum Cartesian deviation
from the ORCA analytical output per excited state then ranges from
0.000382 to 0.0225 Eh/bohr. The water cation first TDDFT root gives the
smallest value. The H₂ TDA triplet gives the largest. This identifies
an important set of terms to inspect. A residual remains and these
data cannot identify which terms the external implementation uses.
The omission control is never used in an energy, derivative or fit.

### Reproduction

```bash
python -m benchmarks.adft_excitation
python -m benchmarks.adft_excitation --fit-backend gpu
python -m pytest -q tests/test_adft*.py
python -m benchmarks.adft_excitation --inputs "$WORK/adft_td"
for d in "$WORK"/adft_td/*; do
    (cd "$d" && "$ORCA_PATH/orca" calc.inp > calc.out) || exit 1
done
python -m benchmarks.adft_excitation --extract "$WORK/adft_td" --output "$WORK/adft_td.json"
```

Use fresh paths for the generated input directory and archive. Every
input is reconstructed from the center text and checked exactly before
collection. The default replay uses the committed data and computes
all independent SCF and excited-state energies from scratch.

### ORCA NumGrad cross-check on all Cartesian components

[Sixteen additional ORCA 7.0.0 NumGrad calculations](../benchmarks/data/adft_numgrad_orca7.json)
check eight first roots, each at two step sizes. All four molecules use
full TDDFT in their default orbital windows. H₂ and H₂O also use
restricted triplet TDA, while H₂O⁺ and NH₂ use unrestricted TDA. All
TDA controls here include every occupied orbital. For each calculation
the collector verifies the orbital ranges, four roots, central energy,
finite-difference settings and displacement count against the previous
controls. ORCA reports using translation invariance and $6(N-1)$
displaced energies for $N$ atoms, or 168 displacements in total.

The maxima over all 66 Cartesian entries are in Eh/bohr.

| ORCA self-contained numerical gradient | Deviation from local analytical gradient |
| --- | ---: |
| Central at 0.002 bohr | 1.68e−6 |
| Central at 0.004 bohr | 6.24e−6 |
| Richardson extrapolation to fourth order | 3.68e−7 |

The discrepancy between ORCA EnGrad and its own extrapolated NumGrad
reaches 0.389608 Eh/bohr for NH₂ TDA. This confirms the discrepancy
using the program's own displacement driver. Count and orientation
differ from the one-coordinate table above. To reproduce all Cartesian
checks, use the same procedure with `benchmarks.adft_numgrad` and fresh
paths. The templates add `NumGrad` and set `%numgrad CentralDiff true DX`
to each stated step.
