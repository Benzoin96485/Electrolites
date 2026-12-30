# Total spin squared for DF-EOM-SF-CCSD

For [G09 and G15](Electrolites_Next_Development_Plan.md),
`electrolites.ueom_sf_spin` evaluates the spin-square matrix of
[paired SF roots](M3_UEOM_SF_LEFT.md) on real UHF and semicanonical
high-spin ROHF references. The result includes the ordered matrix between
targets, its diagonal and the spin projection $M_s$ for every root.
Request the correlated DF-UCCSD parent separately with `parent=True`.

```python
from pyscf import gto, scf
from electrolites.dfuccsd import DFUCCSD
from electrolites import ueom_sf_spin as sf

mol = gto.M(atom="C 0 .0280206 0; H 0 -.4986817 -.9058016; H 0 -.4986817 .9058016",
            spin=2, basis="6-31g", verbose=0)
mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
cc = DFUCCSD(mf, frozen=1, auxbasis="cc-pv5z-ri")
cc.conv_tol, cc.conv_tol_normt, cc.max_cycle = 1e-12, 1e-10, 160
cc.kernel()
lower = sf.kernel(cc, 4, delta_ms=-1, parent=True)
print(lower.determinant, lower.parent)
print(lower.ms, lower.spin_square)
print(lower.pairs.groups, lower.group_mean)
print(lower.matrix)

pairs = cc.eomsf_pairs(2, delta_ms=+1)
raised = sf.from_pairs(cc, pairs)
print(raised.ms, raised.spin_square)
```

The default `delta_ms=None` merges both directions. `kernel` forwards
`conv_tol=1e-12` and `degeneracy_tol=1e-7` in Hartree to `eomsf_pairs`.
A complete observed tie may add rows. `from_pairs` checks the spin sectors,
packed dimensions, dual overlap and both eigenvector residuals against
the current CCSD calculation. Keep the same orbitals, reference and
frozen spaces as in the pair solve. UHF accepts different frozen occupied
and virtual sets in each spin. ROHF uses a common integer frozen core.
Both spins need at least one active occupied and one active virtual orbital.

## Interpretation

For $T=T_1+T_2$ and reference determinant $\Phi$, the entries are

$$
K_{ij} = \langle\Phi|L_i e^{-T}\hat S^2 e^T R_j|\Phi\rangle,
\qquad \langle\Phi|L_i R_j|\Phi\rangle = \delta_{ij}.
$$

The left and right SF operators have singles and doubles with zero
reference component. See [Levchenko, Wang and Krylov, Eqs. (3)–(13)](https://iopenshell.usc.edu/pubs/pdf/jcp-122-224106.pdf)
and [Nanda and Krylov, Eqs. (9)–(20)](https://iopenshell.usc.edu/pubs/pdf/jcp-145-204116.pdf).
The parent uses $\langle\Phi|(1+\Lambda)e^{-T}\hat S^2 e^T|\Phi\rangle$.
A fresh Lambda solve on a copy leaves the caller's cached multipliers
intact. Target-only evaluation skips Lambda. These are fixed-amplitude
matrix elements without the response terms used for
[relaxed densities](M3_UEOM_SF_RELAXED.md).

| Attribute | Meaning |
|---|---|
| `pairs` | Paired energies and vectors in the solver's order |
| `ms` | $(N_\alpha-N_\beta)/2+\Delta M_s$ for each target |
| `matrix` | Ordered $K$, with the bra index first |
| `spin_square` | Diagonal of $K$, in units of $\hbar^2$ |
| `group_trace`, `group_mean` | Trace and equal-weight mean for each tuple in `pairs.groups` |
| `determinant`, `parent` | Spin square of the HF determinant and, when requested, the CCSD parent |

The real biorthogonal matrix can be nonsymmetric. Its diagonal values
are diagnostics. They can lie outside the bounds of a Hermitian
expectation, including below zero. The implementation preserves signed
values and makes no assignment of multiplicity or spin purity. In
particular, a single $M_s=0$ sector may contain both singlet-like and
triplet-like states. Multiplying the two reference transition moments
from [`spin_ladder`](M3_UEOM_SF_DENSITY.md) accounts for only one
intermediate state.

For rows transformed as $R'=UR$ and $L'=U^{-T}L$, the matrix becomes
$K'=U^{-T} K U^T$. Reciprocal rescaling leaves individual diagonal
entries unchanged. Within a degenerate sector use the group trace or
mean for invariance under any nonsingular change of basis. Opposite
spin projections have zero matrix element. `group_mean` includes every
member of a solver group, even if its energies tie across sectors.

## Spin exchange with frozen orbitals

Call the spin losing an electron the donor $d$ and the other spin the
acceptor $f$. The raising calculation interchanges these labels.
Let $X=C_d^T S_{\rm AO}C_f$. With $p,q$ donor orbitals and $P,Q$
acceptor orbitals, fermionic anticommutation gives the fixed-$M_s$
form of the [general spin operator](https://pyscf.org/_modules/pyscf/fci/spin_op.html)

$$
\hat S^2=M_s^2+N/2 -
\sum_{pPqQ} X_{pP}X_{qQ}\, d_p^\dagger f_Q^\dagger f_P d_q .
$$

Here $N$ and $M_s$ include all electrons of the state. For the determinant
the exchange term is the squared Frobenius norm of the occupied–occupied
overlap. To evaluate the correlated states, divide $X$ between active
orbitals (occupied and virtual) and frozen occupied orbitals,

$$
X_{\rm retained}=\begin{pmatrix}Y&G\\F&E\end{pmatrix}.
$$

Projecting the exchange operator onto the fixed frozen occupations gives

$$
\begin{aligned}
B&=f^\dagger Y^T d,\quad A=B^\dagger,\\
W&=-d^\dagger(YY^T+GG^T)d-f^\dagger F^TFf,\\
P_{\rm frz}\hat S^2 P_{\rm frz}&=(M_s^2+N/2-\|E\|_F^2)I+AB+W .
\end{aligned}
$$

The $YY^T$ term cancels the one-body contraction of $AB$. The other
three terms restore exchange with frozen occupied orbitals. This order
of operations retains the full one-body term even when a frozen virtual
space removes an intermediate spin-ladder path.

## Contraction without a two-particle density

The [implementation](../electrolites/_ueom_sf_spin.py) treats each
operator $O=A,B,W$ as a one-body matrix, conjugating it by singles
through $O'=(I-\tau)O(I+\tau)$ with $\tau_{vo}=T_1^T$ and all other
blocks of $\tau$ zero. Write the normal-ordered action of $O'$ as
an excitation $X_O$, a rank-preserving action $D_O$, a de-excitation
$Q_O$, and the scalar $\mathrm{tr}\,O'_{oo}$. Only $W'$ has a scalar.
Set $c=M_s^2+N/2-\|E\|_F^2+\mathrm{tr}\,W'_{oo}$ for the state in question.
Products below use the antisymmetrized excitation product $\wedge$.

For a target with $r=R_1$ and $d_2=R_2$, $B'e^{T_2}R|\Phi\rangle$
has twice the target's change in $M_s$. Its lowest rank is two, and
$A'$ can lower the rank by at most one. The necessary projections are

$$
\begin{aligned}
Z_2 &= (X_B+Q_BT_2)\wedge r + D_Bd_2,\\
Z_3 &= X_B\wedge d_2 + (D_BT_2)\wedge r + Q_B(T_2\wedge d_2).
\end{aligned}
$$

As the SF sector excludes the reference determinant, the final
$e^{-T_2}$ leaves both projected ranks unchanged. The action on $R$ is

$$
\begin{aligned}
Y_1 &= Q_A Z_2 + c r + D_W r + Q_W d_2,\\
Y_2 &= D_A Z_2 + Q_A Z_3 + c d_2 + X_W\wedge r + D_W d_2
       + Q_W(T_2\wedge r).
\end{aligned}
$$

For the parent, $B'e^{T_2}|\Phi\rangle$ gives
$P_1=X_B+Q_BT_2$, $P_2=D_BT_2$ and
$P_3=X_B\wedge T_2 + \tfrac12 Q_B(T_2\wedge T_2)$. The scalar of the
parent action is $c+Q_AP_1$. Its remaining projections are

$$
\begin{aligned}
Y_1 &= D_AP_1 + Q_AP_2 + X_W + Q_W T_2,\\
Y_2 &= X_A\wedge P_1 + D_AP_2 + Q_AP_3 + D_WT_2 - (Q_AP_1)T_2.
\end{aligned}
$$

The last subtraction is the remaining effect of $e^{-T_2}$.

For a singles matrix $x$ and doubles $D$, contract $Q(x\wedge D)$
by placing the contracted pair on $x$, on $D$, or across both.
With $q=O'_{ov}$, the crossed terms act by $-xq^T$ on each hole and
$-q^Tx$ on each particle. For $Q_AQ_B$ applied to a product of doubles,
partition the four holes and four particles into two pairs each, keeping
their permutation signs. Reduce a pair local to a factor immediately.
For a split pair, convert its virtual index to the shared occupied index
before the two factors meet. The parent uses one representative per
pair of complementary partitions to account for the factor of one half.

This algorithm uses unrestricted doubles blocks and binary contractions.
Each action takes at most $O(n^6)$ work and $O(n^4)$ temporary space,
with no four-virtual, triples or quadruples tensor. The action runs
on the GPU one ket at a time. Each packed column returns to the host
for projection against all the left vectors. The [packed metric](M3_UEOM_SF_LEFT.md)
counts each same-spin pair once. The spin-square calculation inherits
the memory and convergence requirements of the paired solve.

## Independent checks

The [ORCA 7 EOM chapter](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/eom.html)
does not document a matching spin-flip EOM-CCSD calculation. The
controls use explicit many-electron wave functions, an independent
spin Hamiltonian, PySCF full CI and published SF calculations. The
GPU tests and benchmark used an A100-SXM4-40GB, PySCF 2.13.0,
GPU4PySCF 1.8.1 and CuPy 14.0.1.

### Direct determinants and degenerate roots

The [CPU test](../tests/test_ueom_sf_spin.py) constructs fermion
creation and annihilation matrices on the entire Fock space. It applies
$e^T$ and $e^{-T^T}$ by finite power series and independently tests

$$
\hat S^2=M_s(M_s-1)+S_+S_-
         =M_s(M_s+1)+S_-S_+ .
$$

Frozen occupations enter the initial bit string. Each ladder can change
those bits in the intermediate state. Random nonstationary amplitudes
and a rotation between occupied and virtual beta orbitals test the full
S² action away from any CC solution. On doublet H₅/STO-3G, four
choices of frozen spaces with $M_s=+1/2$ give 61, 16, 24 and 26 SF
basis vectors. An additional $M_s=-1/2$ reference with more beta
electrons gives 14. Every matrix element, both directions and the parent
agree with the explicit calculation within $2\times10^{-14}$.
A deliberate nonsingular change of basis in a repeated space produces
a diagonal of $-0.5$ with the correct invariant trace.

The [device test](../tests/test_ueom_sf_spin_gpu.py) checks the actual
DF-EOM roots against the same full-space actions on NH₂ and CH₂ in
STO-3G. The calculations include a frozen pair on ROHF and different
frozen occupied and virtual orbitals on UHF. The maximum error was below
$2\times10^{-14}$. For example, on NH₂ ROHF the first raising state
has $M_s=3/2$ and a biorthogonal spin square of 3.74978434, slightly
below the Hermitian lower bound of 3.75.

Planar CH₃/STO-3G has twofold ties in the lowering rows 1 and 2 and
the raising rows 0 and 1. The tests transform the two bases by a
nonsingular nonorthogonal matrix and its inverse transpose, and check
the full matrix transformation and the invariant group means.

| Reference with 1s frozen | Lowering pair mean | Raising pair mean |
|---|---:|---:|
| UHF | 0.75013963 | 3.74949137 |
| Fitted ROHF | 0.75002581 | 3.74956348 |

For HeH⁺/6-31G, each polarized two-electron sector is complete with
six SF states. A separate PySCF full CI solution uses the same
[fitted fluctuation potential](M3_UEOM_SF_DENSITY.md). In each
direction the target matrix agrees with the FCI spin squares on the
diagonal and zero off diagonal to within $2\times10^{-14}$.
The tests also check the correlated parent, all 12 excitation energies
and the opposite-sector tie of H₂/STO-3G.

### Dense spin Hamiltonian

The [benchmark](../benchmarks/ueom_sf_spin.py) constructs
$3N/4+2\sum_{i<j}\mathbf s_i\cdot\mathbf s_j$ in all spin orbitals.
It normal orders the operator over **every** occupied orbital before
selecting active indices. Let $\bar V=e^{-T}\hat S^2e^T$. In the
[PySCF GCCSD residual](https://pyscf.org/_modules/pyscf/cc/gccsd.html)
at $T+R$, the component in the chosen SF sector contains exactly one
power of $R$, since each additional factor changes $M_s$ again.
It gives $[\bar V,R]|\Phi\rangle$. The control adds back
$R\bar V|\Phi\rangle$, including $R_1$ times the singles residual of
the spin Hamiltonian. The parent uses the energy and residuals at $T$.
A separate determinant test checks this independent algebra.

The [archived results](../benchmarks/data/ueom_sf_spin.json) include
four lowering and two raising roots per case in the following table.
All indices are zero-based. The dense spin Hamiltonian agrees within
$4.0\times10^{-15}$ over the 100 ordered matrix entries of these 30
roots and within $9\times10^{-16}$ for the determinant and parent.
The last two columns give the spin square of the lowest target in each
sector.

| Molecule and basis | HF | Frozen alpha and beta | CCSD parent | Lower | Raise |
|---|---|---|---:|---:|---:|
| CH₂/6-31G | UHF | 0 and 0 | 2.000156 | 2.000758 | 6.000010 |
| CH₂/6-31G | ROHF | 0 and 0 | 2.000080 | 2.000508 | 6.000022 |
| CH₂/6-31G | UHF | 0 and (0, 3) | 2.001569 | 1.012143 | 6.000376 |
| NH₂/cc-pVDZ | UHF | (1, 17) and 0 | 0.758310 | 0.751889 | 3.753204 |
| NH₂/cc-pVDZ | Fitted ROHF | 0 and 0 | 0.750072 | 0.750251 | 3.750271 |

Removing the lowest beta virtual of CH₂ alone disrupts the spin balance.
Three of the four lowest $M_s=0$ values are then near one. The
orbital removal can also reorder states. The table compares rows by
energy and makes no assumption of state continuity across this change.

### Methylene comparisons

The example uses the [Q-Chem 2024 workshop geometry](https://downloads.q-chem.com/istcp_2024/Exercises_ExStates/Geometries_and_outputs/methylene.xyz)
and the [6-31G exercise](https://downloads.q-chem.com/istcp_2024/Exercises_ExStates/Example_EOM_SF.pdf#page=3).
With conventional UHF orbitals, a frozen carbon 1s pair and cc-pV5Z-RI
fitting, the four lowering energies differ from the printed excitation
energies by at most $6.7\times10^{-5}$ eV. The first spin square is
**2.00075767**. The slide prints **2.000864**.

A separate conventional PySCF UCCSD calculation uses the same UHF
geometry and basis. It diagonalizes the complete 880-dimensional
[spin-lowering right matrix](https://pyscf.org/_modules/pyscf/cc/eom_uccsd.html)
for both sides, then evaluates the dense spin Hamiltonian. The lowest
spin square is **2.00075764**. Across the four roots the largest
difference between fitted and conventional spin squares is
$3.43\times10^{-8}$. This leaves the $1.06\times10^{-4}$ discrepancy
with the workshop value unresolved. The independent controls support
the unrelaxed matrix element defined here.

The [sparse determinant check](../benchmarks/ueom_sf_spin_fock.py)
independently expands those four conventional roots on all 48,400
active determinants at $M_s=0$. It restores the frozen bits, applies
each ladder into the full 13-orbital space, and checks all 16 entries
against the dense spin Hamiltonian. The maximum errors were below
$5.82\times10^{-15}$ with raising and $5.92\times10^{-15}$ with
lowering. A smaller H₆ test cross-checks the fixed-count string
representation against the full Fock space.

At [geometry X](M3_UEOM_SF_LEFT.md#methylene-spectra) with cc-pVTZ,
cc-pVTZ-RI and the carbon 1s pair frozen, the full SF dimension is
43,635. Across all 38 archived roots, the maximum right and left
residuals are $3.48\times10^{-10}$ and $8.29\times10^{-10}$ Hartree,
respectively. The final column gives the three gaps above root 0 in eV.
[Pokhilko, Izmodenov and Krylov, Table I and Fig. 6](https://iopenshell.usc.edu/pubs/pdf/jcp-152-034105.pdf#page=6)
report gaps of 0.94, 1.52 and 3.29 eV in ascending order for both
references and discuss spin mixing under virtual truncation.

| HF | CCSD parent | $M_s=0$ spin squares in energy order | Gaps (eV) |
|---|---:|---|---|
| UHF | 2.000340 | 2.001588, 0.001077, 0.001532, 0.003974 | 0.9351, 1.5226, 3.2885 |
| ROHF | 2.000225 | 2.001063, 0.000637, 0.001124, 0.003377 | 0.9332, 1.5222, 3.2873 |

## Reproducing the checks

Run the first command on the CPU. The remaining commands use the
Electrolites GPU environment. Use a scratch directory for `$OUT`.

```sh
python -m pytest -q -s tests/test_ueom_sf_spin.py
python -m pytest -q -s tests/test_ueom_sf_spin_gpu.py
python -m benchmarks.ueom_sf_spin --output "$OUT/spin.json"
```

Use `--cases workshop`, `truncated`, `doublet` or `methylene` to
select a subset. The archive stores the packed SF dimension, signed
projection changes, energies and residuals in Hartree, ordered matrices
and independent errors. The sign of an individual off-diagonal element
depends on the phases of both roots. Compare unaligned runs through
the diagonal and group traces or transform both axes to a common basis.
