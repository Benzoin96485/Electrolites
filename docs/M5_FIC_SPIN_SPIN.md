# Dipolar spin-spin coupling from contracted FIC states

`fic_spin_spin.state_interaction` combines the one-electron SOMF
operator and the traceless two-electron dipolar spin-spin operator
on orthogonal FIC-MRCI, FIC-DDCI3 or FIC-NEVPT states. Supply a
single energy model, pure highest weights, common orbital spaces
and a common Hamiltonian. It uses the same normalized wavefunctions
as the [FIC-CI](M5_FIC_MRCI_SPIN.md) and
[FIC-NEVPT](M5_FIC_NEVPT_SPIN.md) one-body interfaces.
`davidson=True` is limited to MRCI and changes the energy diagonals
only. `shifts` adds one value per parent in hartree.

```python
from benchmarks.fic_spin_spin import references, solve
from electrolites import fic_spin_spin, somf

refs, nf = references('h6', False)
roots = solve(refs, nf, 'nevpt4', 'cpu')
mf = refs[0]._scf
z = somf.somf_integrals(mf.mol, mf.make_rdm1(), method='exact')
out = fic_spin_spin.state_interaction(roots, z, coupling='full')
print(out.levels_cm)
print(out.spin_spin_zfs(1))
```

The input SOMF matrices are real and antisymmetric including the
prefactor. Use zero matrices for a spin-spin-only model.
`coupling='same_spin'` (default) includes inter-root terms within
a multiplicity. `'full'` also includes allowed pairs of different
multiplicities. Direct coupling rejects nonorthogonal states.
`backend` selects the dipolar integrals and `g_factor` their spin
prefactor, following [CAS spin-spin conventions](M2_CAS_SSC.md).
The contractions use the energy backend. Provide the original
solutions to this function because the one-body result alone lacks
the two-particle information.

## Highest spherical component

Write $R_{pq}=a^\dagger_{p\alpha}a_{q\beta}$. The $+2$ component of a
rank-two spin tensor on a triplet pair is proportional to
$R_{pq}R_{uv}$. The two raises commute since two successive raises
on the same spin give zero. Commuting each through the scalar
spatial generators leaves a raise, with zero core trace. This gives
ordered strings on the active references. Let the bra and ket
spins be $t\ge s$. Coupling requires $t+s\ge2$ and $t-s\le2$.
Choose the ket with $M=s-k$ and $k=2+s-t$, and the bra with $M=t$.
Each step $l=0,\ldots,k-1$ lowers the active reference by

$$
(-1)^{n_\mathrm{inactive}}
\frac{S_-}{\sqrt{(2s-l)(l+1)}} .
$$

All inactive alpha occupations, including frozen ones, contribute
to the phase in the alpha-before-beta convention. The two raises
together have unit core phase. The external excitation coefficients
remain unchanged because the spatial generators commute with total
spin. The two-body density for this pair of projections is

$$
D_{pquv}=\langle t,t|R_{pq}R_{uv}|s,s-k\rangle
=\langle t,t|a^\dagger_{p\alpha}a^\dagger_{u\alpha}
a_{v\beta}a_{q\beta}|s,s-k\rangle .
$$

Each vector includes its normalization. Restrict both antisymmetric
pairs to $p>u$ and $q>v$ and contract with the five spherical
components of the antisymmetrized dipolar integrals. The triplet
spin factor for this double raise is $1/2$. Divide by the
$U_{+2}(t,s)_{0k}$ angular coefficient in descending $M$ order,
then combine each of the five reduced coefficients with its
$U_q(t,s)$ matrix. This retains the signs of the off-diagonal
couplings as well as the diagonal splittings.

The largest active string has five generators. It scales as
$n_\mathrm{act}^{10}$ and the spatial integrals and double-raise
density scale as $n_\mathrm{MO}^4$. `max_memory` in MB estimates
the additional tensor workspace, including intermediate active
spin sectors. The implementation avoids full MO determinant
vectors. It excludes contact coupling and relaxation of the
spin-free states.

## Checks

Run `python -m pytest -q tests/test_fic_spin_spin.py` and
`python -m benchmarks.fic_spin_spin`, repeating the latter with
`--fit` for the Weigend RI energy integrals. Dipolar integrals
remain exact. The control expands the spin-free states, lowers
them in the full determinant space, then applies the Cartesian
Pauli matrices directly to ordered pairs of removed electrons.
Its factor is $\sigma_1^x\sigma_2^y/8$, including the unordered
electron-pair factor. This checks signs at every projection
independently of the spherical reduction.

The CPU sweep covers FIC-MRCI, DDCI3 and renormalized FIC-NEVPT4
in STO-3G on H₅ CAS(3,3) ($S=1/2,3/2$), H₆ CAS(4,4) and LiH₃
CAS(4,4) ($S=0,1,2$). Each has one inactive pair, frozen only on
LiH₃. There MRCI and DDCI3 have the same excitation space.
Across the 18 exact and RI cases the maximum absolute differences
in Hartree were

| Comparison | Upper bound |
| --- | ---: |
| Explicit spherical spin-spin vs Pauli | 1.28e-20 |
| Contracted spin-spin vs Pauli | 2.21e-20 |
| Contracted vs explicit spin-orbit | 6.89e-22 |
| Coupled eigenvalues | 1.78e-15 |

On an A100, `--case h6 --model nevpt4 --gpu --gpu-integrals`
gave a largest spin-spin element of $3.13\times10^{-6}$ Hartree.
The errors against the CPU Pauli control in spin-spin elements
and coupled eigenvalues were at most $2.10\times10^{-19}$ and
$8.89\times10^{-16}$ Hartree. The tests include reversed spin
sectors, a separate energy-only Davidson shift, and two different
H₆ triplet FIC-NEVPT3 roots with overlap magnitude 0.00125. The
last pair fails the orthogonality check before diagonalization.
