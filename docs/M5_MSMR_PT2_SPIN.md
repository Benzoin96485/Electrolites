# Spin operators for the joint XMS-CASPT2 contraction

For MS-MR, solve one GPU calculation per spin and pass the converged
results to [multistate spin tensors](M5_MULTISTATE_PT2_SPIN.md).
The roots in each calculation share a contracted space. Different
spin sectors may use different numbers of roots. They must share
the Hamiltonian, the frozen subspace, the inactive, active and
external subspaces and the shift settings. Supply pure highest-weight
CAS states and use zero IPEA shift. For corrected orders, store the
H amplitudes and choose the convergence tolerance at solve time.

```python
from benchmarks.multistate_pt2_spin import references
from electrolites import multistate_pt2_spin as spin, somf
from electrolites.mrpt2_multistate import MSCASPT2

refs, nf = references('lih', False)
groups = []
for mc in refs:
    p = MSCASPT2(mc, nfrozen=nf, xms=True, msmr=True, backend='gpu',
                  shift=.2, conv_tol=1.e-11, h_class='store')
    p.kernel()
    groups.append(p)

t = spin.spin_tensors(groups)
print(t.labels, t.transition(0, 2).spin_blocks(True)[1, 0])
mf = refs[0]._scf
z = somf.somf_integrals(mf.mol, mf.make_rdm1(), method='exact')
print(t.state_interaction(z).levels_cm)
```

## Contraction

The [scalar MS-MR construction](M5_MSMR_CASPT2_TRANSITIONS.md)
gives the spin trace and first-order overlaps. For a traceless
one-body spin tensor $T$ between sectors $L,R$, the quadratic
numerator contains

$$
\sum_{A,B,P,Q} t^L_{IAP} t^R_{JBQ}
\langle X_A^L|O_P^\dagger T O_Q|X_B^R\rangle .
$$

The target indices $I,J$ stay free. Each excitation pattern acting
on a source $X_A$ carries the same spatial orbital transformation
for every target. Both state axes are preserved when rotating all
orbital indices into the first solver's frame. Including the identity
with coefficient $\delta_{IA}$ gives the reference and linear
pieces. The rank-one tensor vanishes between singlets and for
$|\Delta S|>1$. A spin flip acquires $(-1)^{n_\mathrm{inactive}}$
in the alpha-before-beta determinant convention, including frozen
pairs. The spin trace includes twice the frozen projector times
the **unnormalized** overlap. Each sector uses its own first-order
Gram matrix and effective eigenvectors at the final mixing step.

The four orders, including symmetric orthonormalization at `full`,
have the [same definitions](M5_MULTISTATE_PT2_SPIN.md) as in the
single-reference contraction. These are unrelaxed matrix elements
of truncated wavefunctions. The energy equations are unchanged.
Active transition strings are formed on the host. Ordered strings
of up to four generators and the contractions over external
amplitudes use device storage. For $m_L,m_R$ roots the largest
spin string scales as $m_L m_R n_\mathrm{act}^8$.
`max_memory` estimates additional workspace in MB.

## Controls

```sh
python -m benchmarks.msmr_pt2_spin
python -m benchmarks.msmr_pt2_spin --fit
python -m pytest -q tests/test_msmr_pt2_spin.py
```

The host tests place all excitations on sources other than their
own target, and compare rectangular two-by-three spin tensors to
explicit applications on the determinants. Both spin-flip directions
and the diagonal spin difference are checked. The molecular
[control](../benchmarks/msmr_pt2_spin.py) independently solves the
union over excited determinants by classwise SVD and dense linear
algebra. Polar decomposition and interpolation give all four
orders. Spin lowering and bit-string operators check all eight
spin projections of two singlets and two triplets.

The two benchmark runs cover 18 A100 cases with exact and RI
integrals for LiH, frozen-core BeH₂ (both CAS(2,3)) and frozen-core
water (CAS(4,3)). Coupled amplitudes use real and imaginary shifts
of (0.2, 0) or (0.1, 0.12) Eh. The diagonal model uses (0.2, 0) Eh.

| Largest absolute error across 18 cases | Bound |
| --- | ---: |
| Energy | 1.27e−13 Eh |
| AO spin blocks over all four orders | 6.93e−13 |
| First-order overlap matrix | 1.35e−13 |
| Spin-orbit matrix | 4.39e−17 Eh |
| Dipole components | 1.57e−12 e bohr |
| Zeeman matrices | 2.39e−13 |

GPU regression tests additionally use a general antisymmetric probe,
reverse spin sectors and change the phase of one mixed root, compare
the spin trace with the scalar interface, couple one and two roots
across sectors, and perturb the stored norm to test metric rejection.
