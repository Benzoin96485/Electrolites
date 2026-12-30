# Fixed-orbital MP2 response and a same-spin κ discrepancy

Use the converged RHF or UHF reference for a fixed-orbital energy, then
differentiate **that** energy as the field or geometry changes. At each
new point the HF orbitals move with the perturbation. The correlated
energy is never optimized over rotations here. For [high-spin ROHF](M3_REGMP2_ROHF.md),
the default adds semicanonical singles. Both this choice and the
[doubles-only variant](M3_OOMP2_ROHF.md) use the common spatial response.

```python
from pyscf import gto, scf
from electrolites.oomp2 import MP2

mol = gto.M(atom="N 0 0 0; H 0 .802 .614; H .1 -.803 .617",
            spin=1, basis="def2-svp", verbose=0)
mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=180)
mp = MP2(mf, "def2-svp-ri", sigma2=.5, frozen=1).run()
dm = mp.make_rdm1()       # UHF gives alpha and beta separately
mu = mp.dipole(unit="AU")
g = mp.gradient()         # total derivative, Eh/bohr
print(mp.e_tot, mu, g, mp.response_diagnostics)
```

The same calls accept an independently converged GPU4PySCF RHF or UHF
object. The density stays on its array backend. Dipoles and gradients
return NumPy arrays. Bare, SCS, SOS, κ, σ, σ² and combinations of one
regularizer with spin scaling share this code. Density fitting of the
correlation integrals is always used. The reference can have exact
Coulomb and exchange or a separate JK fit. For the orbital-optimized
stationarity conditions see [OO-MP2](M3_OOMP2.md).

## Differentiating the fixed-orbital energy

The [energy and orbital derivative](M3_OOMP2.md#definition) use the
damping functions in [Shee et al., Eqs. (4)–(7)](https://escholarship.org/content/qt4fb4h7h6/qt4fb4h7h6.pdf?t=rlpurp#page=9)
and [Lee and Head-Gordon, Eqs. (41), (47), (59)](https://doi.org/10.1021/acs.jctc.8b00731).
The following adjoint differentiates those expressions directly. The
[ORCA 7 manual, `3.10.18](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/MP2.html)
limits its regularized MP2 implementation to single points. Native
derivative comparisons below use independent energy calculations.

For σ², let $a\le b$ be two positive denominators, $f(a)=
-\left(1-e^{-s a^2}\right)/a$ and $\phi(s,t)=\operatorname{expm1}(-st)/t$.
The divided difference in either occupied or virtual density block is

```math
 f[a,b]=\frac{-\operatorname{expm1}(-s a^2)/a
       + e^{-s a^2}(a+b)\phi(s,(b-a)(b+a))}{b}.
```

At equal arguments use $\phi(s,0)=-s$. The difference of squares
depends on the contracted indices. Row and reduction blocks bound the
temporary arrays instead of materializing the rank-five product. For
regularizers linear in the exponent, the factored matrix products in
`_one_body` are cheaper. The tests compare the σ² expression to an
integral of $f'$ through small gaps, exact ties and widely spaced pairs.

Let $Y=C^\mathsf{T}\partial E/\partial C$ per spin, $g=Y-Y^\mathsf{T}$,
$D$ be the reference occupation projector and $P$ the derivative of the
correlation energy with respect to the semicanonical Fock matrix.
Add $\sum_s w_s\,\mathrm{Tr}(Z_s F_s)$ to the energy, where $w_s=1$
for either UHF spin and 2 for one RHF spin. Only core–active and
virtual–occupied blocks and their transposes are nonzero in symmetric
$Z$. Write $G_s(Z)=C_s^\mathsf{T}\left[J(\sum_t w_t C_t Z_t C_t^\mathsf{T})
-K(C_s Z_s C_s^\mathsf{T})\right]C_s$.

A rotation between a frozen orbital $c$ and a correlated occupied
orbital $i$ leaves the HF potential fixed. Solve these constraints first,
then couple **all** occupied orbitals $j$ to virtuals $a$.

```math
 Z^c_{ic}=-\frac{g_{ic}}{2(\epsilon_i-\epsilon_c)},\qquad
 (\epsilon_a-\epsilon_j)Z^v_{aj}+G_s(Z^v)_{aj}
 =-\tfrac12 g_{aj}-G_s(Z^c)_{aj}.
```

The HF contribution to $g_{aj}$ vanishes at convergence. Remove its
small numerical remainder before the solve so zero spin scales recover
the HF result exactly. Apply the spin-coupled operator by J/K builds in
preconditioned GMRES. Check the **unscaled** equation residual, then use

```math
 P\leftarrow P+Z,\qquad
 Y\leftarrow Y+2FZ+2G_s(Z)D,\qquad Z=Z^c+Z^v .
```

The AO density is $w_s C(D+P)C^\mathsf{T}$, and the energy-weighted
density uses $w_s(Y+Y^\mathsf{T})/4$ before back-transformation. The
same Lagrangian contracts the one-body derivatives, overlap, JK cross
terms, three-centre integrals and fitting metric as in the optimized case.

The first request computes and caches the response. Re-run SCF and MP2
after changing the Hamiltonian or geometry. The solver checks a converged
reference, Fock residuals, the frozen/active boundary, positive occupied–
virtual gaps and the final antisymmetric orbital derivative. It does not
select a stable root or project an exact zero mode. A resolvable linear
system on one branch gives no guarantee that a degenerate open shell
has a unique derivative for every perturbation. The field tests use
bent NH₂ for that reason. Keep real integer-occupation orbitals and the
gradient [restrictions](M3_OOMP2.md#limits) of the common integral code.

## Same-spin κ exchange

An invariant check uses two occupied orbitals $i<j$ and two virtuals
$a<b$ of the same spin. Put $x=(ia|jb)$, $y=(ib|ja)$,
$D=\epsilon_a+\epsilon_b-\epsilon_i-\epsilon_j$ and
$r=1-\exp(-\kappa D)$. The contribution to the implemented energy is

```math
 E_{ijab}=-\frac{r^2}{D}\,(x-y)^2 .
```

There are two independent ways to see a discrepancy with the UHF
κ single points of ORCA 7.0.0. For 1.5 Å triplet H₂ the only
contribution is αα. The magnitude at κ = 1.1 exceeds its undamped
limit by 104.13 µEh. Every term in the expression above has one sign
and $0\le r\le1$. Closed-shell water gives different RHF and UHF
results at the same κ despite identical reference energies.

A single diagnostic reproduces both observations. Replace the exchange
piece $-2xy$ in the **expanded** square by $-(1+r)xy$, leaving the
squares and opposite-spin terms unchanged. Equivalently add

```math
 \delta E_{ijab}=-\frac{r^2e^{-\kappa D}}{D}xy .
```

Only distinct occupied and virtual pairs enter this sum. The sign of
$xy$ can change. The diagnostic accounts for both positive and negative
deviations. It is equivalent to applying the extra damping to just one
exchange product in each unordered pair. The internal mechanism in ORCA
is unknown. The diagnostic is confined to
[the benchmark](../benchmarks/regmp2_kappa.py).

### Rotation control

A degenerate rotation changes diagonal and off-diagonal products in
the diagnostic. The physical sum of antisymmetrized squares is
invariant. For four rigid orientations of each linear molecule below,
the bond length and every input switch stay fixed. The axes are
$(0,0,1)$, $(1,1,1)$, $(2,-3,7)$ and $(4,5,-1)$, normalized. Values
are the **ranges** over the four total energies in µEh.

| UHF, frozen core | κ = 0.81 | κ = 1.45 | κ = 100 | Maximum physical range at the three κ |
|---|---:|---:|---:|---:|
| HF, def2-TZVP | 129.332546 | 27.450507 | 0.000137 | 0.00000029 |
| Triplet O₂, def2-SVP | 681.604319 | 455.134270 | 0.000189 | 0.0000074 |

The SCF range is at most 2e−12 Eh and the printed αβ energies are
unchanged. The variation is in the same-spin terms. κ = 100 effectively
switches off damping here. The O₂ discrepancy at 0.81 is already about
0.43 kcal/mol for a rigid rotation of a single molecule.

### Replaying the energies

The [archive](../benchmarks/data/regmp2_kappa.json) covers 56 scan
points on H, He, two triplet H₂ distances, RHF and UHF water and NH₂,
20 separate points on BeH, CH₃, HF, NH₃ and O₂, and the 24 turns above.
The last two groups were chosen after deriving the exchange diagnostic.
All use independent PySCF references and RI integrals. Two controls
are necessary to reproduce the diagnostic.

* The Be d exponent in cc-pVDZ from the test installation of PySCF
  is 0.2380, while `orca_2json case.gbw -json` reports 0.2354.
  In BeH the original SCF difference of 3.98e−7 Eh drops to about
  1e−11 Eh when that single exponent is matched. The change is local
  to the benchmark.
* The orientation of exactly degenerate levels matters for the
  diagnostic. In HF and O₂ the benchmark takes the polar factor of
  an alignment within each equal-energy block. The archive stores
  just the pivot AO rows of these blocks from `orca_2mkl case -molden`.
  An independent replay recomputes the full orbitals and checks the
  singular values. Neither occupied–virtual mixing nor a change of
  the energies is allowed. Using arbitrary native PySCF eigenvectors
  in those blocks can miss the O₂ κ discrepancy by hundreds of µEh.

Over the 100 cases the maximum absolute differences **after** the
diagnostic are 1.30e−9 Eh for total energies, 1.54e−9 for correlation
energies and 5.25e−10, 7.99e−10 and 1.02e−9 for printed αα, ββ and
αβ values. The diagnostic leaves restricted calculations unchanged.

## Independent derivative checks

[The derivative archive](../benchmarks/data/regmp2_response.json) has
96 native single points for water and NH₂, with and without frozen
core, and each of the three regularizers. Use a fourth-order symmetric
stencil at ±0.001 and ±0.002 along the Cartesian displacement and field
vectors in [the script](../benchmarks/regmp2_response.py). The field
origin is the coordinate origin and the observable is $-\mathrm dE/
\mathrm d\mathcal F$. Use def2-SVP, def2-SVP/C, exact HF and ExtremeSCF
in every case. The maximum absolute differences for the ten cases
without the UHF κ anomaly are 4.8e−9 Eh/bohr and 8.1e−9 $e\,a_0$.

The two NH₂ κ derivatives differ from ORCA by about 2.11e−4 Eh/bohr
and 3.14e−4 $e\,a_0$. Independently reevaluating just $\delta E$
along the same two paths accounts for these differences within
5.0e−9 Eh/bohr and 6.8e−9 $e\,a_0$. Production gradients differentiate
the invariant energy.

Direct tests also re-solve the reference at each step of a generic
symmetric AO perturbation. This exercises off-diagonal density entries
without relying on three dipole components. On 16 def2-SVP comparisons
of water and NH₂ with a frozen core, spin scales 6/5 and 1/3, bare or
regularized MP2 and exact or fitted JK, the largest host versus
A100-SXM4-80GB differences were 3.46e−11 Eh, 5.91e−9 in any AO density
entry, 5.31e−9 D and 1.08e−9 Eh/bohr. Maximum unscaled response residual
was 1.47e−12.

```bash
python -m pytest -q tests/test_regmp2_*.py tests/test_oomp2.py
python -m benchmarks.regmp2_kappa
python -m benchmarks.regmp2_response
python -m benchmarks.regmp2_response --gpu
```

Use `--write DIR` and then `--read DIR --save FILE` in each benchmark
to generate and recollect the corresponding native data. Run each
`case.inp` in its own directory and save stdout to `case.out`. For
the κ scan export the HF and O₂ Molden files as well. The default
replay needs neither the ORCA executable nor these files.
