# Spin-adapted DMRG-NEVPT2

The [DMRGCI solver](M4_DMRG.md) supplies a real SU(2) matrix product state
(MPS). `DMRGNEVPT2` computes both strongly contracted (SC) and fully
internally contracted (FIC) energies and the contributions of the eight
external classes. `DMRGQDNEVPT2` forms the Van Vleck effective Hamiltonian
on several roots of the same solve. [One-body densities and transition
dipoles](M4_DMRG_DENSITY.md) are available for both contractions.

## Example

```python
from pyscf import gto, scf, mcscf
from electrolites.dmrg import DMRGCI
from electrolites.dmrg_nevpt2 import DMRGNEVPT2, DMRGQDNEVPT2

mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="6-31g")
mf = scf.RHF(mol).run()
mc = mcscf.CASCI(mf, 2, 2)
mc.canonicalization = False
mc.fcisolver = DMRGCI(mol, spin=0, bond_dim=32, nroots=2)
mc.kernel()

pt = DMRGNEVPT2(mc, root=1, backend="cpu")
pt.kernel()
print(pt.e_tot, pt.e_class)
print(pt.e_tot_sc, pt.e_class_sc)
print(pt.action_check)

qd = DMRGQDNEVPT2(mc, states=[0, 1], contraction="sc", backend="cpu")
qd.kernel()
print(qd.b, qd.heff, qd.e_tot)
```

A converged CASSCF reference also works, including fixed-weight
state averaging. Use the same integral approximation during optimization
and perturbation theory. Set density fitting on the reference. The code
keeps the active orbitals fixed and canonicalizes the external spaces.
The energy and Fock density come from the selected root. The solver
retains one copy of the symmetrized active integrals per solve. The
driver checks these tensors and the total energy before applying the
Hamiltonian. This catches a stale basis even when the total energy is
stationary to first order. Recompute the MPS after changing the orbitals.

## Finite bond dimension

With spin-traced generators $E_{pq}$, define $f_{pq}=h_{pq}
-\frac12\sum_j(pj|jq)$ and $H=\sum f_{pq}E_{pq}+
\frac12\sum(pq|rs)E_{pq}E_{rs}$. Here $h$ includes the inactive
potential, and $H$ omits the core constant. For $e=\langle H\rangle$,
the residual $(H-e)|\psi\rangle$ can remain substantial even when
a sweep converges. The identity used for the longest Dyall string is

$$
\langle E_{ab}H E_{cd}E_{ef}\rangle =
\langle\eta| E_{ab} E_{cd} E_{ef}|\psi\rangle
+ (e-1)\langle E_{ab} E_{cd} E_{ef}\rangle
+ \langle [E_{ab},H] E_{cd} E_{ef}\rangle ,
\qquad |\eta\rangle=(H-e+1)|\psi\rangle .
$$

The unit shift is one hartree. It keeps the target norm finite for
exact eigenstates. A separate block2 multiplication fits this vector
and yields the transition density on the right. The commutator follows
from $[E_{ab},E_{pq}]=\delta_{bp}E_{aq}-\delta_{aq}E_{pb}$. Ordinary
ordered products through rank four suffice for the commutator and the
remaining terms, including the contraction with $Y$ in the
[Dyall equations](../electrolites/fic_nevpt2_gpu.py). No five-particle
density or determinant expansion is formed.

For the fit $z$, the code computes the squared distance
$\langle z|z\rangle+1+\langle H^2\rangle-e^2-2\langle z|\eta\rangle$.
It obtains $\langle H^2\rangle$ independently from the ordinary RDMs.
The allowed error is `action_tol` squared plus a roundoff allowance
based on the absolute terms in this subtraction. Small negative values
inside the allowance remain visible. An additional absolute check against
`action_tol` tests the overlap and projections through two generators.
The checks concern the multiplication of a particular MPS. Check energy
convergence separately by increasing the reference `bond_dim`.

For a distorted STO-3G H₄ chain with reference dimension 3 the variance
was 0.01043878 hartree squared. Using dimension 3 again for the product
left a squared error of 0.01043877 and a maximum projection error of
0.115. The driver rejects this fit. Increasing `action_bond_dim` to 64
recovered the action within roundoff. The tests also use four random
nonstationary CI vectors to check every ordered string against explicit
Hamiltonian action to $2\times10^{-11}$. Replacing the action by the
eigenvalue fails those tests.

## Interacting roots

For one orthonormal manifold with common orbitals, spin and electron
number, each column $B_{IJ}=\langle I|H|\Psi_J^{(1)}\rangle$ uses the
transition RDMs in the order $I,J$. The diagonal contains the selected
contraction's energy corrections. The effective Hamiltonian is
$\mathrm{diag}(E_I)+(B+B^\mathsf T)/2$. A phase change on a single
MPS reverses both its row and its column of transition elements.
The two individual directions can differ. Tests cover phase and root
permutations, fitted integrals, blocked class H, odd electron counts
and an unequal-weight CASSCF reference. For a doublet H₅ example with
CAS(3,3) and fitted integrals, the A100 and independent determinant
solutions for both SC and FIC differed by at most $1.2\times10^{-14}$
hartree in the interacting energies and $1.1\times10^{-14}$ in the
magnitudes of $B$.

## Reference comparison

[Archived ORCA 7.0.0 input and results](../benchmarks/data/dmrg_nevpt2_orca7.json)
cover three distorted chains in 6-31G, four active orbitals, both
contractions, and three choices of reference. H₄ and H₆ use four
active electrons and H₅ uses three. Each group reads its **same
converged HF file** through `NoIter MORead` and keeps the active
orbitals unchanged. `MaxIter 1` alone can start with model-potential
orbitals and give millihartree changes. A shared initial guess is
essential when comparing solvers at fixed orbitals.

The entries below are maximum absolute differences against Electrolites,
in nanohartree. Total energies are compared over SC and FIC. Class
errors also take the maximum over all eight classes. The two BLOCK
settings use `StartM`, `MaxM` and `nevpt2_MaxM` of 64.

| Chain | CSFCI total | BLOCK 1e−9 total | BLOCK 1e−12 total | CSFCI class | BLOCK 1e−9 class | BLOCK 1e−12 class |
|---|---:|---:|---:|---:|---:|---:|
| H₄ | 0.00053 | 6.35 | 1.18 | 0.0053 | 6.46 | 0.88 |
| H₅ | 0.146 | 85.0 | 0.35 | 0.445 | 59.2 | 0.63 |
| H₆ | 0.061 | 65.8 | 1.90 | 0.021 | 49.2 | 3.50 |

The change with `SweepTol` is consistent with finite sweep accuracy.
The data give no evidence of a defective external program. Across the
48 class terms the MPS and independent determinant contractions differed
by less than $2.5\times10^{-16}$ hartree on both host and A100.
These small examples test conventions. They cannot establish accuracy
for a restricted bond dimension at larger active sizes.

```sh
python -m pytest -q tests/test_dmrg_nevpt2.py
python -m benchmarks.dmrg_nevpt2
python -m benchmarks.dmrg_nevpt2 --gpu
python -m benchmarks.dmrg_nevpt2 --full-ci
python -m benchmarks.dmrg_nevpt2 --run "$SCRATCH/dmrg-pt" --orca /path/to/orca
python -m benchmarks.dmrg_nevpt2 --collect "$SCRATCH/dmrg-pt"
```

The last two commands run ORCA and regenerate the archive in that
order. Use an empty output directory. Collection checks all inputs,
the version, normal termination, HF files, class sums and final energies.
For the other commands only the local archive is needed.

## Resource limits and derivation

The optional block2 worker evaluates the MPS, the multiplication and
the RDMs on the CPU. `backend="gpu"` moves the external contractions
and energy evaluation to CUDA. [Metric diagonalization](M4_MRPT_METRIC.md)
uses the host for small blocks by default. The
ordinary four-particle density has $n^8$ elements. The guard allows
eight such float64 tensors in `DMRGCI.max_memory` (MB), including
workspace. The 1024 MB default admits at most seven active orbitals on
this path. Allow additional room for the external classes and for
block2. The 16-orbital CASSCF example in [the solver notes](M4_DMRG.md)
uses lower-order densities only. For [a sparse projection](M4_DMRG_CSF.md)
that reaches PT2 at that size, check the discarded weight and the shift
of the projected reference energy separately.

* [Guo et al., pp. 9–11](https://arxiv.org/pdf/1512.08137#page=10)
  describe SC-NEVPT2 with a DMRG reference, external orbitals and a
  four-body density. The shifted multiplication and checks above are
  specific to this implementation.
* [Hayashi et al., Eqs. (18)–(21) and (32)–(33)](https://doi.org/10.26434/chemrxiv-2024-7zqx1)
  give the Van Vleck construction. Here it operates in the full external
  spaces, without local pair or domain approximations.
* [ORCA 7, section 3.18.8](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/NEVPT2.html)
  describes the DMRG controls for both contractions. See also the
  [FIC/SC implementation](../electrolites/fic_nevpt2_gpu.py) for
  definitions and metric cutoffs.
