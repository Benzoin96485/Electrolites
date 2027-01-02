# Mixed-spin roots in full-CAS PT2

With a PySCF `state_average_mix_` reference, the active electron pair
$(n_\alpha,n_\beta)$ belongs to the solver block containing the selected
root. The parent `mc.nelecas` can differ. `CASPT2`, `CASPT2K` and
`FICNEVPT2` use zero-based global root indices in the order of `mc.ci`.
The single-state calculation selects `mc.e_states[root]` and exposes
the pair as `pt.nelecas`. Even if an explicit 2D CI vector replaces a
mixed-solver root, its block and reference energy still follow `root`.

## Which calculations to revisit

Check previous single-state CASPT2 and FIC/SC-NEVPT2 calculations that
used a mixed solver and a selected block with different electron counts
from the parent. Recompute those roots with the corrected selection.
This applies also to their [densities](M4_NEVPT2_DENSITY.md) and
[transitions](M5_MRPT2_TRANSITIONS.md). The old code normally rejected
the CI shape. When the dimensions matched it could silently interpret
a valid vector in the wrong sector. CASPT2-K already selected the
correct sector and now uses the common implementation.

The following spin-reversal test has **identical CI dimensions** in
the two blocks. Both vectors have shape $(3,3)$, since
$\binom31=\binom32=3$. The same root of this spin-free Hamiltonian
must have equal energies for $M_S=\pm1/2$. With normalized vectors the
magnitude of $\langle+1/2|S_+|-1/2\rangle$ is one.

```python
from pyscf import gto, scf, mcscf, fci
import numpy as np
from electrolites.caspt2_gpu import CASPT2
from electrolites.fic_nevpt2_gpu import FICNEVPT2
from electrolites.nevpt2_density import density

def opposite():
    mol = gto.M(atom='H 0 0 0; H 0 .2 1.1; H .3 .7 1.9; H .1 .5 2.9',
                charge=1, spin=1, basis='sto-3g', verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1.e-13)
    up, down = [fci.direct_spin1.FCISolver(mol) for _ in range(2)]
    up.spin, down.spin = 1, -1
    up.conv_tol = down.conv_tol = 1.e-14
    mc = mcscf.addons.state_average_mix_(mcscf.CASCI(mf, 3, (2, 1)),
                                         [up, down], [.6, .4])
    mc.canonicalization = False
    mc.kernel(mf.mo_coeff)
    assert mf.converged and np.all(mc.converged)
    return mc

mc = opposite()
for cls in (CASPT2, FICNEVPT2):
    up, down = [cls(mc, root=i) for i in (0, 1)]
    for pt in (up, down):
        pt.backend, pt.h_class, pt.conv_tol = 'cpu', 'store', 1.e-11
        pt.kernel()
        assert pt.converged
    print(up.nelecas, down.nelecas, up.e_tot, down.e_tot)
    flip = up.transition(down).spin_blocks()[0, 1]
    print(abs(np.trace(flip)))
    if cls is FICNEVPT2:
        print(up.e_tot_sc, down.e_tot_sc)
        print(np.trace(density(down, 'sc').dm1s, axis1=1, axis2=2))
```

The H₄⁺/STO-3G CAS(3,3) reference energy is −1.74072890858785 Eh
for both roots. The old full-CAS driver at `027784ea` reported
$(2,1)$ for both. The corrected pairs are $(2,1)$ and $(1,2)$.

| Method | Earlier absolute splitting (Eh) | Corrected common energy (Eh) | Corrected absolute splitting (Eh) |
| --- | ---: | ---: | ---: |
| CASPT2 | 3.61118e−5 | −1.74979695792746 | 0 |
| FIC-NEVPT2 | 1.80277e−4 | −1.74892914963058 | 2.23e−16 |
| SC-NEVPT2 | 2.04549e−4 | −1.74872142846959 | 0 |

The magnitude of the spin-flip trace changed from zero to one.
The lower component now has alpha and beta density traces 1 and 2.

## Multiple roots

`MSCASPT2` and `QDNEVPT2` can select a common sector from a mixed
reference. For example, with one singlet followed by two triplets
with $M_S=1$, `states=[2, 1]` selects the triplets in reverse order.
Projection, orbital transformations and rotated-reference solves
use that sector. The parent solver and state ordering are preserved.
The effective Hamiltonian equations are unchanged.

These spin-free multistate methods reject a selection spanning
different $(n_\alpha,n_\beta)$ sectors, including when
`spin_project=False`. This check concerns $M_S$ only. It does not
establish spin purity. Use independent single-state calculations for
cross-sector [transition and SOC calculations](M5_MRPT2_TRANSITIONS.md).
The usual highest-weight requirement for the SOC model still applies.

## Tests

```sh
python -m pytest -q tests/test_mrpt2_spin_roots.py
python -m benchmarks.mrpt2_transitions --mixed
python -m benchmarks.mrpt2_transitions --mixed --fit
```

The [determinant comparison](M5_MRPT2_TRANSITIONS.md#independent-checks)
now also accepts `--mixed`. Each of the 24 models uses two singlets
and one triplet from one CASCI solver with weights 0.50, 0.28 and
0.22. The determinant control receives the three spin sectors
explicitly. The 72 states, 216 ordered pairs and 24 SOC calculations
had maximum absolute errors of 4.27e−14 Eh in the energies, 1.03e−12
in AO spin transition matrices and 7.61e−18 Eh in the SOC matrices.

Additional tests compare the triplet of an optimized mixed H₄ CASSCF
against independent CASCI on the same orbitals. A separate H₂O
CAS(4,3) calculation compares the two selected triplets with a
dedicated two-root triplet reference, for MS-CASPT2, MS-CASPT2-K,
XMS, XDW and FIC/SC-QD-NEVPT2. GPU cases include mixed-solver
transition matrices and triplet subsets with SC-QD-NEVPT2 and
MS-MR XMS-CASPT2.
