# Spin-flip EOM-CCSD one-body densities

`electrolites.ueom_sf_density` uses the [paired spin-flip solver](M3_UEOM_SF_LEFT.md)
for a real UHF or semicanonical high-spin ROHF reference. It computes the two
ordered transition densities between the reference and a spin-flipped state,
as well as the reference and SF state densities. All contractions use the
active orbitals of the same `DFUCCSD` calculation.

```python
from pyscf import gto, scf
from electrolites.dfuccsd import DFUCCSD
from electrolites import ueom_sf_density as sf

mol = gto.M(atom="C 0 0 0; H .05 .95 .52; H 0 -.96 .50",
            basis="sto-3g", spin=2)
mf = scf.UHF(mol).run(conv_tol=1e-13)
cc = DFUCCSD(mf.to_gpu(), frozen=1)
cc.conv_tol, cc.conv_tol_normt, cc.max_cycle = 1e-12, 1e-10, 160
cc.kernel()
d = sf.kernel(cc, nroots=2, delta_ms=-1)
print(d.pairs.energies, d.pairs.groups)
print(d.spin_ladder(0), d.transition_product(0))
print(d.nto(0, "0k").weights, d.nto(0, "k0").weights)
print(d.populations(0) - d.populations())
alpha, beta = d.ndo(0)
print(alpha.change, beta.change)
```

If the roots are already available, use `sf.from_pairs(cc, pairs)`. This
checks the packed dimensions, spin directions, left/right overlap and
both eigenrelations against the current calculation. A density calculation
requires converged CCSD and CCSD Lambda. It solves Lambda if missing or
if the cache contains a triples multiplier. The device contracts the
amplitudes in unrestricted spin blocks, working on one root at a time.
Only one-body matrices use the full spin-orbital dimension. Returned
arrays, populations and orbital decompositions reside on the host.

## Ordered matrices and spin

With row $p$ for annihilation and column $q$ for creation, the convention is

$$
D_{ij}[p,q]=\langle\Psi_i^L|a_q^\dagger a_p|\Psi_j^R\rangle,\qquad
\langle O\rangle_{ij}=\sum_{pq} O_{qp} D_{ij}[p,q].
$$

Here $0$ labels the CC reference. Python root indices `k` start at zero
within the SF spectrum. A root with $\Delta M_s=-1$ has one fewer alpha
and one more beta electron, so alpha is the donor spin (hole) and beta
is the acceptor (particle). A raising root has the opposite assignment.
Only the following spin blocks of the reference-to-SF densities can be
nonzero.

| $\Delta M_s$ of root | `dm_0k[k]` row, column | `dm_k0[k]` row, column | `spin_ladder(k)` order |
| --- | --- | --- | --- |
| −1 | beta, alpha | alpha, beta | $\langle 0|S_+|k\rangle,\langle k|S_-|0\rangle$ |
| +1 | alpha, beta | beta, alpha | $\langle 0|S_-|k\rangle,\langle k|S_+|0\rangle$ |

`transition(k, "0k")` and `transition(k, "k0")` return the respective
active MO blocks. They may be rectangular when freezing differs by spin.
For AO output pass `ao=True`. This gives $C_p D C_q^T$ with the spin
of each coefficient matrix selected by the table. Contraction with the
AO overlap gives the spin ladder matrix element in units of $\hbar$.
The transition moment of a spin-free electric dipole between these two
states vanishes by the spin selection rule. A spin-flip density carries
information about a change in spin, even for an optically dark pair.
A definite $\Delta M_s$ alone does not assign a total spin.

`transition_product(k)` is the signed bilinear contraction
$\mathrm{Tr}(D_{0k}D_{k0})$. It is invariant under reciprocal scaling
$R_k\mapsto cR_k,\ L_k\mapsto L_k/c$ and can be negative. It is
neither a squared orbital weight nor an oscillator strength. The two
individual transition matrices depend on the eigenvector phase and
scale. Retain both directions for contractions.

## Natural transition and difference orbitals

`nto(k, direction)` orients both matrices with the reference hole on
the first axis and the SF particle on the second. For `"0k"` it uses
$D_{0k}^T$. For `"k0"` it uses $D_{k0}$. Each decomposition uses the
entire active block, including occupied–occupied and virtual–virtual
matrix elements. This is a spin-resolved application of the transition
matrix SVD in [Pokhilko and Krylov, Eqs. (1)–(6)](https://doi.org/10.1021/acs.jpclett.9b02120)
and [Tsuru et al., Eqs. (20)–(21)](https://doi.org/10.1063/1.5115154).
There is no spin reduction or angular-momentum recoupling here.

```python
import numpy as np

nto = d.nto(0, "0k")
restored = (nto.hole * nto.singular_values) @ nto.particle.T
np.testing.assert_allclose(restored, d.dm_0k[0].T, atol=1e-12)
restored_ao = (nto.hole_ao * nto.singular_values) @ nto.particle_ao.T
np.testing.assert_allclose(restored_ao, d.transition(0, "0k", ao=True).T,
                           atol=1e-12)
```

`hole_spin` and `particle_spin` refer to the same donor and acceptor
for both directions. `norm2` is the sum of the squared singular values.
`weights` divides each square by that sum, separately for each side.
An exactly zero matrix gives empty orbitals and weights. The largest
hole coefficient chooses the common sign of each pair, preserving the
original signed matrix. Tiny singular components and individual orbitals
within repeated singular values are not unique descriptions of a state.

`state()` gives the reference density and `state(k)` the SF density,
each as two ordered active MO blocks, alpha then beta. The stored
`dm_00` pair has no root axis. Each spin in `dm_kk` has a leading root
axis. `state(k, ao=True)` restores the AO projector of each occupied
frozen orbital. These occupations cancel from `difference(k)`, which
gives the ordered state-minus-reference density. `populations(k)` uses
the real symmetric AO density $D_s$ of spin $s$ and reports Mulliken
electron counts $\sum_{\mu\in A}(D_s S)_{\mu\mu}$ by spin and atom.
Omit `k` for the reference. Populations depend on the AO basis.

`ndo(k)` diagonalizes the symmetric part of each active difference
block as in [Plasser et al.](https://doi.org/10.1063/1.4885819).
Each spin result gives signed eigenvalues `change` in descending order,
the corresponding `mo` and `ao` column vectors, and positive
`attachment` and `detachment` matrices in the active MO basis. Their
difference reconstructs the symmetrized density difference.
The signed sums are $\Delta M_s$ and $-\Delta M_s$ respectively.
The raw EOM matrices need not be symmetric or positive semidefinite.
No occupations are clipped.

For an exact multiple root, apply `state`, `difference`, `ndo` or
`populations` to a complete tuple from `d.pairs.groups` to analyze the
equal-weight mean. `transition_product` takes the sum over that tuple.
These quantities are invariant under dual basis changes within the
degenerate space. Individual NTOs and state populations can change.
For a group of nearby but distinct roots, the mean describes an
ensemble, and each eigenstate retains its own energy.

## Density equations

Let $P$ be the occupied projector and define
$F(T) = P + T_1^T$ with the second term in the virtual–occupied block.
Write $B(T,L)$ for the part linear in a de-excitation bra $L$ of the
ordered CCSD density. The reference density is $F(T)+B(T,\Lambda)$.
In a spin-orbital basis, introduce

$$
M_{ij}=\tfrac12\sum_{mef}L_{im}^{ef}T_{jm}^{ef},\qquad
V_{ab}=\sum_m T_m^a L_m^b+\tfrac12\sum_{mne}T_{mn}^{ea}L_{mn}^{eb}.
$$

The four blocks of $B$ are

$$
B_{oo}=-L_1 T_1^T-M,\quad B_{ov}=L_1,\quad B_{vv}=V,\quad
B_{vo}=(T_2 L_1)^T-T_1^T M - V T_1^T ,
$$

where $(T_2 L_1)_i^a=\sum_{jb}T_{ij}^{ab}L_j^b$. For the excitation
operator $R$, set $Z_1=L_2 R_1$, $Z_2=0$, and

$$
Q(T,L,R)=\partial_T B(T,L)[R]+B(T,Z).
$$

The directional derivative is evaluated analytically. It comes from
commuting $R$ through the similarity-transformed one-body operator.
In the remaining ordering, $L R$ acting to the left contributes a
scalar overlap and the singles $Z_1$. With $X_k$ the selected SF bra,
$\langle X_k|R_k\rangle=1$ in packed coordinates. Spin selection gives
$r_0=0$ and $\langle\Lambda|R_k\rangle=0$. Therefore

$$
D_{0k}=\partial_T F(T)[R_k] + Q(T,\Lambda,R_k),\qquad
D_{k0}=B(T,X_k),\qquad D_{kk}=F(T)+Q(T,X_k,R_k).
$$

See [Andersen et al., Eqs. (20)–(21) and Appendix (48)–(59)](https://doi.org/10.1021/acs.jctc.1c00937)
for the ordered EOM matrix elements and spin-orbital blocks, and
[Levchenko and Krylov](https://doi.org/10.1063/1.1630018) for the SF
projection. The SF **state** density is the unrelaxed expectation-value
term of [Nanda and Krylov, Eqs. (43)–(46)](https://doi.org/10.1063/1.4967860).
The singles contraction $Z_1$ above is unrelated to their response
multipliers. No response of $T$ to a perturbation, orbital relaxation,
or spin–orbit coupling is included. These matrices do not give analytic
energy derivatives.

## Verification

Run from the repository with `PYTHONPATH=.`. The first command uses
the CPU and the remaining commands use a GPU.

```sh
python -m pytest -q -s tests/test_ueom_sf_density.py
python -m pytest -q -s tests/test_ueom_sf_density_gpu.py
python benchmarks/ueom_sf_density.py --h2
python benchmarks/ueom_sf_density.py --methylene
```

The CPU test builds explicit creation and annihilation operators on all
1,024 Fock states of ten spin orbitals. It uses 61 nonorthogonal SF
vectors spanning both sectors with the exact dual basis. Direct matrix
elements of all 100 one-body operators agree to maximum absolute errors
of $3.33\times10^{-16}$, $2.22\times10^{-16}$ and $8.88\times10^{-16}$
for $D_{0k}$, $D_{k0}$ and $D_{kk}$. An asymmetric frozen example checks
rectangular transitions, AO reconstruction, reciprocal scaling and
nonorthogonal rotation within a multiple root.

On one A100-SXM4-40GB with PySCF 2.13.0 and GPU4PySCF 1.8.1, the
determinant check also passes for UHF and ROHF NH₂, UHF CH₂ and the
closed-shell H₂ limit, all in STO-3G. For H₂, the two-electron CCSD
and SF expansions are complete. A separate PySCF full CI solve uses
the same SCF Fock matrix and fitted two-body interaction. Removing
either electron from the polarized determinant gives both transition
matrices from the ground-state CI coefficients, up to reciprocal
normalization. Both spin projections give the following results.

| H–H (Å) | FCI gap (Eh) | Largest NTO weight | $\|D_{0k}\|_F^2$ | $\|D_{k0}\|_F^2$ |
| ---: | ---: | ---: | ---: | ---: |
| 0.74 | 0.60649047 | 0.987334 | 0.987334 | 1.012828 |
| 1.20 | 0.22830891 | 0.942892 | 0.942892 | 1.060567 |
| 1.60 | 0.08156991 | 0.843133 | 0.843133 | 1.186052 |

Across all six states the largest matrix element discrepancy was
$1.63\times10^{-11}$. The signed transition product was one and the
spin ladder elements vanished. The individual squared norms exhibit
the reference intermediate normalization.

### Methylene state densities

The [four published geometries](M3_UEOM_SF_LEFT.md#methylene-spectra)
use all-electron UHF/cc-pVTZ with cc-pVTZ-RI. For the triplet geometry
X the signed spin ladder product for the triplet partner was 2.00010,
close to the value two for a pure spin-one multiplet. The largest two
NTO weights were 0.50028 and 0.49241 for `0k`, and 0.50088 and
0.49108 for `k0`. At geometry a the spin partner is the second root.

As a state-density check, the benchmark diagonalizes the symmetric
spin-summed density in an orthonormal AO basis. For eigenvalues $n_i$
it computes $n_u=\sum_i\min(n_i,2-n_i)$ and
$n_{u,\mathrm{nl}}=\sum_i n_i^2(2-n_i)^2$. See
[Orms et al., Eqs. (5)–(6) and Table 1](https://doi.org/10.1021/acs.jctc.7b01012)
and [Orms, USC dissertation, Table 3.10](https://iopenshell.usc.edu/people/thesis-orms.pdf#page=121).
The comparison below uses the triplet geometry for all three densities.

| CH₂ at X | $n_u$ here | $n_u$ Table 3.10 | $n_{u,\mathrm{nl}}$ here | $n_{u,\mathrm{nl}}$ Table 3.10 |
| --- | ---: | ---: | ---: | ---: |
| Reference | 2.1576 | 2.156 | 2.0160 | 2.016 |
| Triplet partner | 2.0431 | 2.040 | 2.0013 | 2.001 |
| Lowest singlet | 0.4545 | 0.454 | 0.2523 | 0.253 |

These are comparisons of diagnostics at finite precision. Density
fitting and the treatment of spin occupations can affect the last
digits. The nonlinear indices for the two SF states round to 2.00 and
0.25 as in Table 1. The calculation does not impose spin purity or fit
any occupation to these references.
