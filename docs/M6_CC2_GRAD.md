# Ground-state CC2 gradients and orbital-relaxed density

[cc2_grad.kernel](../electrolites/cc2_grad.py) gives the analytic first
derivatives of the ground-state [CC2 energy](M5_CC_TRIPLES.md). The reference
is real canonical molecular RHF or UHF in vacuum. Both the HF orbitals and
the CC2 amplitudes respond. The dipole includes the nuclei at the laboratory
origin. The gradient includes nuclear repulsion and has the sign of
$\partial E/\partial R$.

```python
from pyscf import gto, scf
from electrolites.cc2_grad import kernel

mol = gto.M(atom="N 0 0 0; H .03 1.5 -1.22; H .08 -1.52 -1.21",
            unit="Bohr", basis="sto-3g", spin=1, verbose=0)
mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
r = kernel(mf, frozen=1)
print(r.e_tot, r.dipole, r.de)
print(r.dm1.shape, r.residual)
```

For this doublet the total energy is −54.8681071752 Eh, the relaxed dipole
is approximately (0.03118139, −0.00197755, −0.69019194) $e a_0$, and the
nitrogen gradient is (0.00304589, 0.00485258, −0.06928770) Eh/bohr.

* `dm1` is the total spin-resolved AO density, shape `(2, nao, nao)`, even
  for RHF. Contract each block against the corresponding symmetric
  one-electron perturbation. $\operatorname{tr}(S D_\sigma)=N_\sigma$.
  This Lagrangian density need not be positive semidefinite.
* `dipole` and `dipole_debye` give the relaxed moment in atomic units and
  debye. `bare_dipole` and `fixed_dipole` expose two pre-orbital-response
  definitions below. `gradient=False` skips nuclear derivatives, sets
  `de=None` and still solves for the relaxed density.
* `e_density` reconstructs `e_corr` from both integral derivatives.
  `residual` is the maximum of the singles amplitude, adjoint and orbital
  residual diagnostics. Outputs are host arrays and scalars.
* `frozen` counts the lowest doubly occupied core orbitals per spin, fixed
  by the occupied Fock projection. All virtual orbitals participate.
  `auxbasis=None` selects conventional correlation integrals, `'auto'` the
  PySCF MP2 fit, or pass a fitting basis explicitly. HF independently uses
  its own conventional or fully density-fitted J and K.
* `device=None` follows the input. Select `'cpu'` or `'gpu'` to convert
  the SCF reference before solving. The model uses the ground amplitudes
  and multipliers of [cc2_response.CC2](../electrolites/cc2_response.py).
  `solver='auto'` selects its folded or Krylov solve. `tol` controls CC2,
  `z_tol` the HF response, both default to $10^{-10}$.

## Which density?

[TURBOMOLE 7.9, Sec. 10.3.1, p. 283](https://www.turbomole.org/wp-content/uploads/Turbomole_Manual_7-9.pdf#page=283)
gives separate Lagrangians for the two field conventions in Eqs. (10.13)–(10.18).
With $\hat V=e^{-T_1}Ve^{T_1}$, the doubles commutator for a **fixed**
orbital perturbation contains $[F_0+\beta\hat V,T_2]$.
This gives `fixed_dipole`, identical to `CC2.dipole` in the dynamic
response model. The **relaxed energy** instead uses $[F,T_2]$ with the
actual HF Fock operator. Before HF relaxation its explicit derivative
contains $[V,T_2]$. `bare_dipole` reports that intermediate value. The
physical total-energy derivative adds HF and core constraints to obtain
`dipole`. A fixed-orbital response property cannot in general be recovered
by omitting only the final orbital multipliers.

[Ledermüller, dissertation, pp. 68–69](https://epub.uni-regensburg.de/29786/1/Dissertation_Katrin_Ledermueller.pdf#page=74)
Eqs. (3.1)–(3.4) show the HF, Brillouin and orthonormality terms of a
local CC2 gradient. Our canonical spin-orbital derivation uses those
stationarity conditions without a localization constraint. For the
frequency-domain partition and the diagonal doubles block see
[Fedotov, Coriani and Hättig, Sec. II](https://arxiv.org/pdf/2101.03756).
The [original RI-CC2 geometry paper](https://doi.org/10.1063/1.1564061)
is historical context. We verified its [author's abstract](https://frankfurt.theochem.rub.de/~christof.haettig/webpage/articles/abstracts/ricc2grad.html)
only. The contractions below follow by differentiating the stated energy
and residuals.

## Integral derivatives of the stationary Lagrangian

Write $t_{ia},u_{ijab}$ and $l_{ia},m_{ijab}$ for the singles, antisymmetric
doubles and their multipliers. Indices $i,j$ are correlated occupied
spin orbitals, $a,b$ virtuals, $f$ frozen, and $P$ a factor index.
The HF determinant includes all occupied orbitals. The correlation
Lagrangian at fixed orbitals is

$$
L_c=E_c+l\cdot R_1+\tfrac14 m\cdot R_2 .
$$

Treat the bare Fock matrix $F$ and two-electron factors $B^P$ as
independent arguments. Define $T_{ai}=t_{ia}$ with all other entries zero,
$U=I-T$, $V=I+T$, $B^P_{pq}=B^P_{qp}$, and

$$
\begin{aligned}
D^P&=UB^P V, &
H&=U(F+G_B[t])V,\\
G_B[t]_{pq}&=\sum_{iaP}(B^P_{pq}B^P_{ia}-B^P_{pa}B^P_{iq})t_{ia},&
Y^P_{ia}&=\sum_{jb}u_{ijab}B^P_{jb},\\
g(b)_{ijab}&=\sum_P(b^P_{ia}b^P_{jb}-b^P_{ib}b^P_{ja}).
\end{aligned}
$$

Using $b_{ia}^P=B^P_{ia}$ and $d_{ia}^P=D^P_{ai}$, the polynomial is

$$
\begin{aligned}
E_c &= \sum_{ia}F_{ia}t_{ia}+\sum_{ijab}g(b)_{ijab}
        \left(\tfrac14u_{ijab}+\tfrac12 t_{ia}t_{jb}\right),\\
R_{ia} &= H_{ai}+\sum_{jb}u_{ijab}H_{jb}
       +\sum_{cP}D^P_{ac}Y^P_{ic}-\sum_{kP}D^P_{ki}Y^P_{ka},\\
R_{ijab}&=g(d)_{ijab}+[F,T_2]_{ijab}.
\end{aligned}
$$

`_Density` collects the symmetric derivatives
$\gamma=\partial L_c/\partial F$ and
$\bar B^P=\partial L_c/\partial B^P$. In particular the action of
$[F,T_2]$ includes **all** occupied and virtual matrix elements. It reduces
to diagonal orbital energies only in the converged equations. Restricting
its derivative to diagonal elements would lose the required response
inside degenerate subspaces.

The two-electron orbital derivative, for $C\rightarrow C(I+u_\mathrm{orb})$,
is $X_{pq}=2\sum_{rP} B^P_{pr}\bar B^P_{qr}$, including rows in the
frozen space. An internal homogeneity check gives
$E_c=\sum_\sigma[\gamma_\sigma:F_\sigma+\tfrac14\mathrm{tr}X_\sigma]$.
At a stationary solution $L_c=E_c$, and each term is linear in $F$ or
quadratic in $B$.

For conventional integrals, $\bar B$ is linear in its input. Applying
it to symmetric AO pair selectors gives the two-electron density one
shell block at a time. Its contraction with the derivative on the first
center has factor $-4/2$ for four equivalent centers, the electronic to
nuclear derivative sign and the two equivalent vertices. No AO four-index
density or full derivative tensor is required. The **energy** solver still
constructs conventional AO integrals on the host and uses pivoted Cholesky
with a neglected diagonal threshold of $10^{-11}$. The gradient uses the
physical integral derivative. It does not differentiate a change of
numerical rank or pivot order.

For an RI fit, write the interaction as $A M^{-1}A^T$ in raw
three-center integrals $A$ and Coulomb metric $M$. Differentiate both
vertices and use $(M^{-1})'=-M^{-1}M'M^{-1}$. This moves both orbital
and auxiliary basis centers. Auxiliary columns of $\bar B$ can be
evaluated in batches. A detected loss of fitting rank raises an error.

## Orbital and overlap contributions

Per spin, start with the active correlation density $d=\gamma$ padded
with zeros in the core. The multiplier of $F_{fi}=0$ adds

$$
d_{fi}=d_{if}=-\frac{X_{fi}-X_{if}}{2(\epsilon_f-\epsilon_i)} .
$$

Let $G[d]$ be the HF J/K response to the two spin densities, $P$ the
occupied projector and $K(d)=X+2\epsilon d+2G[d]P$. Solve the coupled
HF equations for the occupied–virtual multipliers, including every
frozen occupied orbital,

$$
(\epsilon_a-\epsilon_i)z_{ai}+G[z+z^T]_{ai}
       =-\tfrac12(K_{ai}(d)-K_{ia}(d)).
$$

After adding $z+z^T$ to $d$, check that the antisymmetric part of $K$
vanishes in *every* orbital block. The correlation energy-weighted density
is $W=(K+K^T)/4$. Add the HF gradient, the separable terms
$d:(h'+G'[P])-W:S'$ and the two-electron derivative at fixed orbitals.
Here $G'$ moves the AO basis and, for DF-HF, its auxiliary basis.
The full derivative includes electronic and nuclear terms in $h'$ and
the derivative of nuclear repulsion in the HF part.

No orbital-energy differences within the active occupied or virtual
subspaces appear as divisors. A frozen/active separation below $10^{-3}$
Eh is rejected because the selected projection can become ill-conditioned.
The implementation also requires positive occupied–virtual gaps above
$10^{-8}$ Eh, occupied columns first, a complete orthonormal MO basis and
canonical Fock eigenpairs including the core. These are local derivative
checks. They do not establish that the HF solution is the global minimum.

Real gas-phase all-electron HF is required. ROHF, DFT, mixed DF-J with
exact K, arbitrary frozen lists and truncated virtual spaces are outside
this interface. There is no excited-state derivative or finite-field
calculation inside the production kernel.

## Independent controls

[The benchmark](../benchmarks/cc2_grad.py) re-solves HF, including all
orbital energies, and uses the separate spin-block `IterativeCC` energy
with tighter Jacobi refinement. That calculation folds doubles at the
updated singles and never constructs adjoints or orbital multipliers.
It uses central differences at $0.002,0.001$ bohr for geometry and
$0.001,0.0005$ au for fields and random symmetric one-body perturbations.
Reported arrays contain the two errors followed by the error after
$(4D_\mathrm{small}-D_\mathrm{large})/3$. The electronic perturbation is
$+{\bf f}\cdot{\bf r}$ with the opposite nuclear term, so the dipole
is the negative energy slope. Independent random alpha and beta blocks
probe the open-shell density.

```bash
python -m benchmarks.cc2_grad --finite --full --names water nh2 ch2
python -m benchmarks.cc2_grad --finite --full --fit --jfit --names water nh2 ch2
python -m benchmarks.cc2_grad --finite --gpu --fit --jfit --names water nh2
```

Maximum component errors on the host after extrapolation over all nine
Cartesian derivatives and all three dipole components per molecule.
Each case has a frozen 1s core in STO-3G. The two fits are
`def2-universal-jkfit` for HF and `def2-svp-ri` for correlation. The
density column is the error in the scalar contraction with the unit
Frobenius norm AO perturbation.

| Reference | HF and CC2 integrals | Gradient (Eh/bohr) | Dipole ($e a_0$) | Density probe |
|---|---|---:|---:|---:|
| H₂O RHF | Conventional | 5.72e−11 | 8.66e−11 | 3.26e−11 |
| H₂O RHF | Both fitted | 1.50e−10 | 5.21e−11 | 4.21e−11 |
| NH₂ UHF | Conventional | 5.95e−11 | 4.59e−11 | 2.36e−11 |
| NH₂ UHF | Both fitted | 9.21e−11 | 1.81e−11 | 2.43e−12 |
| Triplet CH₂ UHF | Conventional | 1.42e−11 | 1.18e−11 | 1.21e−11 |
| Triplet CH₂ UHF | Both fitted | 1.70e−11 | 3.08e−11 | 4.16e−11 |

The largest net gradient and torque norms were $2.80\times10^{-12}$
Eh/bohr and $6.24\times10^{-12}$ Eh. The tests also vary the two fits
independently. A separate complex-step check differentiates the explicit
four-index polynomial in arbitrary symmetric Fock and integral-factor
directions. It checks the analytic integral derivatives to $10^{-12}$.

For CH₄ in a tetrahedron, random orthogonal rotations within both
three-dimensional degenerate spaces changed the gradient by at most
$1.06\times10^{-15}$ Eh/bohr. Splitting the degeneracies by a generic
distortion gave successive directional errors of $9.65\times10^{-7}$,
$2.41\times10^{-7}$ and $9.85\times10^{-12}$ Eh/bohr. Linear HF and
quartet N in 6-31G also pass independent orbital rotations. A Ne/6-31G
test that freezes just one of the three 2p orbitals is rejected.
H and H₂⁺ recover the one-electron limit without changing the input
orbitals. Translating and rotating water and converting RHF to UHF
give the expected covariance and closed-shell limit.

For H₂⁺/6-31G, `scf.UHF` in PySCF 2.13 selects the special `uhf.HF1e`
core solver. Direct `to_gpu()` requests the corresponding class from
GPU4PySCF 1.8.1, which only exports ordinary UHF in this module. The
gradient transfers the two converged spin blocks through a UHF view
while retaining the DF object when present. Recanonicalizing the empty
space on a `copy.copy` of GPU UHF also failed because the pickle hooks
replace the J/K engine dictionaries with `None`. The one-electron
canonicalization now uses a separate SCF view with private orbital arrays
and private cache dictionaries. See `test_one_electron_device` for the
conventional and DF-HF transfer tests on the A100.

## ORCA 7.0.0 AUTOCI control

[The 30-run archive](../benchmarks/data/cc2_grad_orca7.json) contains
the input decks, energies, analytic gradients from `calc.engrad`, both
printed AUTOCI dipoles, and the last Pople solver maximum error where
applicable. Seven cases use `NoRI NoCOSX NoSym`, identical exponents and
contractions, `STol 1e-10 ETol 1e-12` and tightly converged HF. Each has
a repeat changing only `%method Z_Tol 1e-11 end`. Another 16 runs
differentiate the **ORCA energies** of H₂O and NH₂ after displacements
and fields along fixed directions.

| Largest absolute discrepancy | Default Z | Tighter Z |
|---|---:|---:|
| Energy (Eh) | 1.05e−10 | 1.05e−10 |
| Gradient (Eh/bohr) | 3.29e−6 | 1.13e−11 |
| Relaxed dipole ($e a_0$) | 1.00e−5 | 4.11e−10 |
| Printed unrelaxed vs `bare_dipole` ($e a_0$) | 4.52e−10 | 4.52e−10 |
| Printed unrelaxed vs `fixed_dipole` ($e a_0$) | 2.97e−4 | 2.97e−4 |

The largest default gradient error occurs in H₂O/6-31G. Its printed
linear solver residual drops from 1.0091e−5 to 2.0030e−12 with the
single keyword change. The gradient difference drops from 3.2894e−6
to 3.8362e−12 Eh/bohr. For triplet CH₂ the same change reduces the
dipole difference from 1.0035e−5 to 3.6523e−10 $e a_0$. The controls
point to the orbital response threshold for these inputs. They also
show which unrelaxed convention matches the printed values. The output
alone cannot establish an internal implementation.

| ORCA energy derivative vs Electrolites | Larger step | Smaller step | Extrapolated |
|---|---:|---:|---:|
| H₂O geometry | 1.61e−7 | 3.93e−8 | 1.29e−9 |
| H₂O field | 5.47e−7 | 1.36e−7 | 3.75e−10 |
| NH₂ geometry | 1.30e−7 | 3.30e−8 | 5.51e−10 |
| NH₂ field | 1.91e−6 | 4.77e−7 | 1.11e−10 |

Run the comparison directly against the bundled data. To regenerate
it, use a fresh scratch directory and an authorized ORCA installation.

```bash
python -m benchmarks.cc2_grad
root=$(mktemp -d)
python -m benchmarks.cc2_grad --decks "$root"
for dir in "$root"/*; do
    (cd "$dir" && "$ORCA_PATH/orca" calc.inp > calc.out) || exit 1
done
python -m benchmarks.cc2_grad --extract "$root" --data "$root/repeat.json"
python -m benchmarks.cc2_grad --data "$root/repeat.json"
```

## Device checks and cost

GPU4PySCF/CuPy handle CC2 and adjoint contractions, density construction,
the coupled HF response, DF integral derivatives and the HF gradient.
The conventional four-center correlation integral and derivative shell
blocks are evaluated with host libcint. They are contracted on the GPU.
The underlying CC2 solver still uses host SCF bookkeeping, DIIS vector
handling and the conventional Cholesky step. Both solvers retain doubles
amplitudes and multipliers. The folded solver may also store rectangular
Jacobian blocks. `max_memory` in MB is an allocation estimate and a
guard on major work arrays, not an operating-system memory cap.

For H₂O and NH₂, energies recomputed at each field and geometry on an
A100 gave maximum extrapolated directional errors of $5.25\times10^{-11}$
Eh/bohr and $2.36\times10^{-10}$ $e a_0$ across conventional and doubly
fitted calculations. The density probe of `--finite --gpu` deliberately
uses the host spin-dependent Hamiltonian as an independent control.
The device tests also compare identical host orbitals and fresh GPU SCF.

There is an important scale dependence in the GPU DF response.
GPU4PySCF 1.8.1 `df.df_jk.decompose_rdm1_svd` drops eigenvalues
of untagged Hermitian densities below $10^{-8}$ in magnitude.
The benchmark compares $G_\mathrm{GPU}(sD)/s$ with $G_\mathrm{CPU}(D)$
for a general signed density, using both the plain input and the exact
factorization $D=D I^T$ used by this gradient.

| DF-HF, STO-3G | Plain, $s=1$ | Plain, $s=10^{-11}$ | Explicit factors, $s=10^{-11}$ |
|---|---:|---:|---:|
| H₂O | 4.16e−14 | 0.39284 | 4.16e−14 |
| NH₂ | 4.89e−14 | 0.31641 | 4.95e−14 |

These are normalized Fock actions after a deliberately tiny input.
They measure a failure of linearity in the untagged path, not a gradient
error of that size. Supplying the factors preserves small Krylov vectors.
UHF uses a separate spin and batch dimension.

```bash
python -m benchmarks.cc2_grad --linearity --names water nh2
python -m benchmarks.cc2_grad --timing --gpu --basis def2-svp --names water nh2 --fit --jfit
python -m benchmarks.cc2_grad --timing --gpu --basis def2-svp --names water nh2
python -m pytest -q tests/test_cc2_grad.py tests/test_cc2_response.py tests/test_cc_triples.py
```

Second-call wall times in seconds for 24 AOs, three host threads, an
A100-SXM4-40GB and the direct solver. Each call starts from the same
converged host orbitals and includes all CC2, adjoint and derivative work.
The conventional run had one host call and two GPU calls. These small
systems favor the host, especially for conventional HF.

| Molecule | Integral choices | Host | GPU | Max gradient difference (Eh/bohr) |
|---|---|---:|---:|---:|
| H₂O | Both fitted | 0.210 | 1.089 | 1.32e−11 |
| NH₂ | Both fitted | 0.236 | 1.326 | 2.71e−11 |
| H₂O | Conventional | 0.297 | 9.849 | 1.95e−13 |
| NH₂ | Conventional | 0.285 | 11.053 | 7.00e−12 |
