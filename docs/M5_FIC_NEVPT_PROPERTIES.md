# One-electron properties of higher-order FIC-NEVPT (H06)

The [FIC energy solver](M5_FIC_NEVPT.md) supplies the reference, the
projected Dyall operator and the energy increments. For any single-root
calculation through order $m\ge3$, `result.properties()` gives three
spin-summed one-electron densities. All three keep the molecular
orbitals, reference CI vector and retained contracted space fixed.

| `kind` | Quantity | Use |
|---|---|---|
| `'dyall'` (default) | Derivative of the summed energy, including the one-body perturbation in the Dyall blocks | Frozen-reference response to an external field |
| `'fixed'` | Derivative with the **gaps** of the projected Dyall Hamiltonian held fixed | Isolate the effect of changing those blocks |
| `'expectation'` | Expectation in the normalized truncated state | Existing `result.make_rdm1()` and natural orbitals |

For [shared external axes](M5_FIC_NEVPT_SHARED_RESPONSE.md), the
`'dyall'` derivative includes their response to the ensemble Fock
matrix at fixed input orbitals and fixed CI coefficients of all roots.

The derivative densities are not required to be positive semidefinite.
Use the expectation for natural occupations. There is no response of
the optimized orbitals, reference CI or contraction coefficients in any
of these quantities. For static derivatives including those responses,
use the separate [relaxed interface](M5_FIC_NEVPT_RELAX.md).

## Example

```python
from pyscf import gto, scf, mcscf
from electrolites.fic_nevpt import fic_nevpt

mol = gto.M(atom='Be 0 0 0; H 0 .1 1.3; H .05 0 -1.4',
            basis='sto-3g', verbose=0)
mc = mcscf.CASCI(scf.RHF(mol).run(conv_tol=1e-12), 2, 2).run()
r = fic_nevpt(mc, 7, backend='cpu')   # or backend='gpu'
p = r.properties()
gamma = p.make_rdm1(ao_repr=True)
mu = p.dipole()
terms = p.dipole(by_order=True)
state_mu = p.dipole(kind='expectation')
fixed_mu = p.dipole(kind='fixed')
t = mol.intor_symmetric('int1e_kin')
kinetic = p.one_body(t, ao_repr=True)
```

- Each density is a NumPy array in `r.mo_coeff` orbital order by default.
  `ao_repr=True` selects the AO basis. Frozen orbitals are included.
  `one_body` accepts real symmetric operators of shape `(..., n, n)`
  in the same basis and returns the electronic contribution.
- `by_order=True` adds an initial axis of length `m+1` for either energy
  derivative. Entry 0 contains the reference and entry 1 is zero.
  Summing over the order axis gives the total. The normalized expectation
  uses a single truncated wavefunction and has no energy-increment axis.
- The dipole is in $e\,a_0$ including the nuclear charges. The origin,
  default `(0,0,0)`, is in bohr. For charge $Q$ an origin displacement
  $a$ gives $\mu(O+a)=\mu(O)-Qa$. The field convention is
  $h(F)=h+F\cdot r$ and $E_\mathrm{nuc}(F)=E_\mathrm{nuc}(0)-F\cdot\sum_A Z_A R_A$,
  so $\mu=-\partial E/\partial F$.
- The first derivative request on `p` computes amplitudes through
  $m-1$ and batches the bra and ket orders in the one-body contractions.
  This costs another $m-2$ applications of the projected interaction.
  Retain `p` to reuse its small cached MO matrices for multiple
  operators. The expectation alone requires no additional sigma vectors.
- On the GPU the projected sigma products, coefficient tensors,
  order contractions and normalization use CuPy. The existing FIC
  setup builds the CAS strings and orbitals on the host. Final small
  matrices, AO transformations and one-electron integrals use NumPy
  and PySCF. Working memory includes $O(m)$ raw amplitude tensors
  and a temporary of order $m^2 n_s n_t$ for an orbital block $s,t$.

## Energy derivative with a fixed reference

Let $B$ be the orthonormal retained external configurations, $H_D$ the
Dyall Hamiltonian and $E_0=\langle0|H|0\rangle$. Define
$D=B^T(H_D-E_0)B$, $v=B^T H|0\rangle$ and $W=B^T(H-H_D)B$.
Use the formal coupling $t$ and intermediate normalization
$\Psi(t)=|0\rangle+B x(t)$, $x(0)=0$. Set $\eta=0$ for the default SD
recursion and $\eta=1$ for `renormalize=True`. The two energy series
of the [solver](M5_FIC_NEVPT.md) obey

```math
e(t)=t v^T x(t),\qquad (D+tW-\eta e(t)I)x(t)=-t v .
```

For $\eta=0$, this is the series of the fixed-energy resolvent.
For $\eta=1$, it is the reference-connected eigenvalue of the finite
projected Hamiltonian, assuming an isolated reference at $t=0$. Write
$e(t)=\sum_{k\ge2}t^k E_k$ and $x(t)=\sum_{j\ge1}t^j x_j$. The
additional right amplitudes follow directly,

```math
x_1=-D^{-1}v,\qquad
x_j=-D^{-1}\left(W x_{j-1}-\eta\sum_{k=2}^{j-1}E_k x_{j-k}\right).
```

For a real one-electron perturbation $O$ define
$o=\langle0|O|0\rangle$, $u=B^TO|0\rangle$ and $A=B^TO B$.
A prime denotes a field derivative. The reference shifts by $o$ in
both prescriptions. Therefore $v'=u$ and $W'=A-oI-D'$.

- `dyall` uses $D'=B^T O_\parallel B-oI$. The matrix of
  $O_\parallel$ retains the full correlated-core, active and virtual
  diagonal blocks of the orbital operator. This includes off-diagonal
  entries **within** each block. At fixed reference density the Fock
  derivative is just the one-electron perturbation. The active
  one-electron operator changes by its active block as well. A frozen
  core contributes the same scalar to the reference and the external
  configurations, so it cancels from the gap derivative.
- `fixed` sets $D'=0$. The reference energy still shifts, which is
  essential for conservation of electron number.

Differentiating both rows, eliminating $x'$ with the transpose of the
second row and using symmetry gives

```math
(1+\eta x^T x)e' =
2t\,u^T x + x^T\left[(1-t)D'+t(A-oI)\right]x .
```

In particular, the implicit derivative of the energy shift for
$\eta=1$ produces a denominator even before truncating the series.
The default SD recursion omits that feedback. Normalizing its amplitude
sum would change the energy derivative.

Let $\gamma_0$ be the reference one-body density, $\hat E_{pq}$ the
spin-free orbital generator and

```math
G(t)=\frac{\langle\Psi(t)|\hat E|\Psi(t)\rangle
             -(1+x^Tx)\gamma_0}{1+\eta x^Tx}
       =\sum_{k\ge 1}t^k G_k .
```

Let $P$ keep the same three intraspace blocks as $O_\parallel$.
For $2\le k\le m$ the two density increments are

```math
\gamma_k^\mathrm{dyall}= P G_k+(1-P)G_{k-1},\qquad
\gamma_k^\mathrm{fixed}=G_{k-1}.
```

Only the intraspace blocks of $G_m$ enter. An intraspace one-body
operator cannot connect the CAS reference to an external occupation
pattern, so $P\langle0|\hat E|B x_m\rangle=0$. The highest amplitude
needed is $x_{m-1}$. A perturbation proportional to the overlap matrix
shifts every state by the electron number and leaves both correlation
series unchanged. Each corrected density increment has zero trace.

The separate `expectation` uses the truncated state
$\Phi_m=|0\rangle+B\sum_{j=1}^{\lfloor m/2\rfloor}x_j$
and $\langle\Phi_m|\hat E|\Phi_m\rangle/\langle\Phi_m|\Phi_m\rangle$.
For example, fourth- and fifth-order energies use the same truncated
state. Their energy derivatives generally differ.

## Checks independent of the density contractions

[The field benchmark](../benchmarks/fic_nevpt_field.py) embeds the
reference in the full determinant space of the correlated orbitals
and forms all external vectors explicitly. It orthonormalizes them by
the overlap cutoff, evaluates $H$ and $H_D$ on determinant vectors
and solves either the complex resolvent or the full eigenproblem at
32 points on a circle. The selected eigenpair has the largest reference
overlap and the eigenvalue closest to zero. Discrete Fourier coefficients
give the energies and amplitudes. Applying each $E_{pq}$ explicitly to
the determinant states supplies the density check. The analytic
continuation uses a transpose without conjugation.

A separate check recalculates both projected Hamiltonians in a unit
field. They are affine functions of the field because the orbitals,
reference and external space are fixed. For each positive and negative
field the benchmark solves the corresponding energy problem on the
complex contour, extracts each energy increment, and only then takes
a central field difference. The fourth-order extrapolation is
$(4g(h/2)-g(h))/3$. It does not use the analytic density formula.

For BeH₂/STO-3G at the geometry in the example, CASCI(2,2) gives
1,225 determinants and 124 contracted external configurations.
Through order seven the largest differences in the density increments
were $2.17\times 10^{-12}$ on contours of radii 0.30 and 0.40.
The table reports the largest difference from the analytic derivative
over the individual orders and the two denominator prescriptions on
the 0.40 contour. The Cartesian rows also maximize over the three field
directions. The independent random AO perturbation is symmetric and
uses the fixed seed 726.

| Source | `renormalize` | $h=0.002$ | $h=0.001$ | Extrapolated |
|---|---|---:|---:|---:|
| Electric field, dipole in $e\,a_0$ | False | 7.94e−6 | 1.99e−6 | 6.12e−11 |
| Electric field, dipole in $e\,a_0$ | True | 7.94e−6 | 1.99e−6 | 8.23e−10 |
| Random one-body matrix | False | 4.19e−5 | 1.05e−5 | 9.79e−10 |
| Random one-body matrix | True | 4.19e−5 | 1.05e−5 | 7.05e−10 |

Additional determinant tests cover neutral and ionized BeH₂, frozen-core
doublet NH₂, a selected excited root of H₂O and H₂O without virtual
orbitals. Tests of the AO overlap trace verify electron count at order
zero and a zero trace for every correction. The charged case verifies
the origin shift. An H₂ full CAS with no external space recovers the
reference. Rotations of the core, active and virtual orbitals of BeH₂
preserved each AO density increment within $10^{-9}$.

For a converging series at $t=1$ the gap prescriptions coincide in
the infinite-order limit. On HeH⁺, 0.78 Å, CASCI(2,1)/STO-3G, the
order-32 `dyall` densities agree with FIC-CEPA(0) for $\eta=0$ within
$2.38\times10^{-11}$ and FIC-MRCI for $\eta=1$ within
$4.58\times10^{-12}$. This tests both the recursive energy shift and
the additional normalization derivative. Convergence of a general
perturbation series is not guaranteed.

### CAS roots and independent overlap projection

The field benchmark uses direct singlet CASCI for $M_S=0$ and verifies
$\langle S^2\rangle$ and convergence for every reference, including
doublets. The test independently diagonalizes the unpenalized fixed-$M_S$
CAS matrix. For H₂O/STO-3G CAS(4,3) at the benchmark geometry, it finds
the first singlet at −74.945689586332 Eh, a triplet at −74.522637730765 Eh,
then the second singlet at −74.440009869886 Eh. The targeted excited
singlet is index 2 in that matrix and index 1 in the singlet list.

Two independent numerical issues appeared in the determinant control.
With PySCF 2.13.0, the previous `fix_spin_` setup forced iterative solves
and left CASCI unconverged for H₂O CAS(4,4) and NH₂ CAS(3,2). Example
residuals $\|Hc-Ec\|_2$ were $3.69\times10^{-7}$ and $5.85\times10^{-7}$
Eh, respectively. Full diagonalization reduced them to
$1.03\times10^{-15}$ and $6.28\times10^{-17}$ Eh in a paired run.
The test now checks the CAS vectors directly, before the energy solver
can refine them.

For H₂O CAS(4,4) with two frozen orbitals, the prior independent
projection also failed an orthogonality test intermittently. On the
29th replay an off-diagonal element of $BB^\mathsf{T}$ reached
$1.56\times10^{-10}$, above the $10^{-10}$ limit. Here $B$ contains
the orthonormalized rows of the explicit determinant vectors $R$.
The former construction diagonalized $RR^\mathsf{T}$ and multiplied
by inverse square roots of the retained eigenvalues. The smallest
retained eigenvalue was $2.48\times10^{-6}$. Forming that product can
amplify the effect of rounding in the Gram matrix.

The benchmark now takes rows of $V^\mathsf{T}$ directly from
$R=U\Sigma V^\mathsf{T}$ with **$\sigma^2>\texttt{thresh}$**. In
30 further trials, applying both algorithms to the same converged CAS
references gave maximum absolute elements of $BB^\mathsf{T}-I$ of
$3.76\times10^{-10}$ or less for the old construction and
$3.08\times10^{-15}$ or less for the SVD. These trials used NumPy 2.3.5,
SciPy 1.16.3 and two OpenMP/BLAS threads on a Perlmutter A100 host.
The occurrence of the old failure depends on floating-point reduction
order. The production solver and metric cutoff are unchanged.

`test_metric_projector` separately maps the retained Gram eigenvectors
into determinant space, orthogonalizes the images by QR and checks their
projector against $B^\mathsf{T}B$. At cutoffs $10^{-6}$ and $10^{-4}$ the
ranks are 30 and 25. Single-thread projector differences were below
$1.2\times10^{-14}$ in both cases. This also checks that applying the
threshold to the singular values themselves would retain extra directions.
The following check repeats the projection on the same raw vectors.
Set `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 2
before launching Python for the two-thread comparison.

```python
import numpy as np
from benchmarks.fic_nevpt_field import Determinants, H2O, reference
from electrolites.fic_nevpt import fic_nevpt

for _ in range(30):
    mc = reference(H2O, 4, 4)
    r = fic_nevpt(mc, 4, nfrozen=2)
    check = Determinants(mc, r)
    blocks = []
    for raw in check.ref.vectors().values():
        if len(raw):
            w, u = np.linalg.eigh(raw @ raw.T)
            keep = w > 1.e-6
            blocks.append((u[:, keep] / np.sqrt(w[keep])).T @ raw)
    for b in (np.vstack(blocks), check.b):
        print(abs(b @ b.T - np.eye(r.dimension)).max())
```

## ORCA 7.0.0 comparison

[ORCA 7, section 3.13.10](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html#fic-ansatz-unrelaxed-densities-and-natural-orbitals)
describes unrelaxed AutoCI densities and stored natural orbitals.
The [archive](../benchmarks/data/fic_nevpt_properties_orca7.json)
contains three singlet CH₂ calculations with all electrons,
STO-3G and CASSCF(2,2). Coordinates are in bohr,

```text
C 0 0 0.1
H 0 1.9 -0.9
H 0 -1.8 -1.0
```

The [replay](../benchmarks/fic_nevpt_properties.py) uses `orca_2json`
on both the CASSCF `.gbw` and the individual root `.nat`. After restoring
AO order and checking orbital normalization, it contracts the full
AO density $C_\mathrm{nat} n C_\mathrm{nat}^T$ against the position
integrals and adds nuclear charges. This is a dipole reconstructed
from the ORCA density. It does not use a separately printed dipole
or assume that ORCA differentiated its correlation energy.

A CASCI on the original CASSCF orbitals reproduced the printed
energies through the requested orders within $4.62\times10^{-10}$ Eh.
On CPU and A100 the **normalized expectation** reproduces the full
ORCA AO density. The different frozen-reference derivatives give
measurably different dipoles. All differences below are maximum
absolute elements or components. Dipoles are in $e\,a_0$.

| Order | ORCA $\mu_z$ | AO density, expectation | Dipole, expectation | Dipole, `dyall` | Dipole, `fixed` |
|---|---:|---:|---:|---:|---:|
| 3 | −0.52735445 | 1.21e−11 | 9.47e−12 | 0.003200 | 0.001726 |
| 4(SD) | −0.52578884 | 1.53e−11 | 1.12e−11 | 0.002490 | 0.001346 |
| X(SD), 7 | −0.52454857 | 1.66e−11 | 1.14e−11 | 0.002670 | 0.002332 |

### Order-seven labelling in the ORCA output

With `CIType FIC-NEVPTX(SD)` and `NEVPTOrder 7`, the ORCA 7.0.0
`Correlation treatment` and energy table headings read
`FIC-NEVPT5(SD)`. The root file is
`job.mult.1.root.0.FIC-NEVPT5.SD.nat`. The order table nevertheless
reports $E_6=-0.000631657$ and $E_7=-0.000287409$ Eh.
The following negative control evaluates order five and order seven
on precisely the same input orbitals.

| Absolute difference from the archived order-seven job | Order 5 | Order 7 |
|---|---:|---:|
| Sum of correlation increments (Eh) | 9.19e−4 | below 4e−9 |
| Reference coefficient `WRef(C0)` | 2.03e−3 | 2.23e−9 |
| AO density component | 1.11e−2 | 1.66e−11 |
| Dipole component ($e\,a_0$) | 1.24e−3 | 1.14e−11 |

The observed discrepancy is confined to the label in this job. Both
energy and density support seventh-order evaluation. Parse the input
and the complete order table when identifying a result. The evidence
does not establish the cause or the behavior of other ORCA versions.

## Reproduction

```sh
python -m pytest -q tests/test_fic_nevpt.py tests/test_fic_nevpt_properties.py
python -m pytest -q -s tests/test_fic_nevpt_properties_gpu.py
python -m benchmarks.fic_nevpt_field
python -m benchmarks.fic_nevpt_properties
python -m benchmarks.fic_nevpt_properties --gpu
python -m benchmarks.fic_nevpt
python -m benchmarks.fic_nevpt gpu
```

On a Perlmutter A100 and its host, the 17 existing FIC-NEVPT tests,
13 CPU property tests and five GPU property tests passed. The nine
historical energy checks were replayed on both backends. The device
tests check that the amplitude inputs and output of each order-resolved
density contraction remain on the GPU. The largest absolute MO
increment difference in the order-three, four and seven checks was below
$2.02\times10^{-15}$. A frozen-core CH₂/cc-pVDZ order-eight test with
2,724 configurations gave AO element differences below $2.23\times10^{-16}$
for all three prescriptions.

To regenerate the small orbital archive, put ORCA 7.0.0 and
`orca_2json` on `PATH`. The first command creates a new directory.
The second checks the decks, versions, printed occupations and energy
orders before replacing the archive.

```sh
python -m benchmarks.fic_nevpt_properties --run "$SCRATCH/fic-property-check"
python -m benchmarks.fic_nevpt_properties --collect "$SCRATCH/fic-property-check"
```

## Scope and literature

The energy definitions follow [Angeli et al., JCP 124, 054108 (2006),
Eqs. (1)–(5)](https://doi.org/10.1063/1.2148946) for the third-order
expression, [Kempfer et al., JCTC 21, 3953 (2025), Eqs. (12)–(25)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12020360/)
for the fully contracted space and fourth-order SD truncation and
[ORCA 7, Eqs. (3.169)–(3.170)](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html#fic-nevptx-sd)
for higher orders. Angeli used strong contraction. The present calculation
keeps all retained FIC directions. The two derivative prescriptions
above are derived from the projected energy definitions. No unpublished
response formula is assumed. The manual lists reference [491] as
in preparation.

The interface is limited to order three and above. It assumes a real
single CAS root, exact integrals or a [common density fit](M5_FIC_NEVPT_RI.md),
invertible projected gaps and a fixed retained metric space. There is no response to a rank change, orbital
optimization, CAS root mixing, basis motion or a geometry displacement.
Rotations are allowed within each of the frozen, correlated-core,
active and virtual spaces provided the reference and retained subspace
are unchanged. These tests give no invariance claim for rotations that
mix spaces or cross the metric threshold.
