# SU(2) DMRG active-space solver

`electrolites.dmrg.DMRGCI` implements the PySCF `fcisolver` interface using
the optional open-source [block2](https://github.com/block-hczhai/block2-preview)
Python package. It solves a real spin-free molecular Hamiltonian in C1
with a spin-adapted matrix product state (MPS). It never constructs the
full determinant CI vector. All DMRG sweeps and density matrices run on
the CPU. The surrounding orbital optimization is provided by PySCF or
[Electrolites](../electrolites/casscf_gpu.py).

Install `block2==0.5.4` in a separate Python environment with its
declared runtime dependencies. Its `pyblock2` module must be importable
by the worker interpreter. Set `executable="/path/to/venv/bin/python"`
if this differs from the calling interpreter. No third-party source
code or change to the base install is required.

```python
from pyscf import gto, scf, mcscf
from electrolites.dmrg import DMRGCI

mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g")
mf = scf.RHF(mol).run()
mc = mcscf.CASCI(mf, 2, 2)
mc.fcisolver = DMRGCI(mol, bond_dim=32, nroots=2, spin=0)
mc.kernel()
a, b = mc.ci
d, gamma = mc.fcisolver.trans_rdm12(a, b, mc.ncas, mc.nelecas)
print(mc.e_tot, mc.fcisolver.history.discarded_weight)

mc = mcscf.CASSCF(mf, 2, 2)
mc.fcisolver = DMRGCI(mol, bond_dim=32, spin=0)
mc.state_average_([0.6, 0.4])
mc.mc2step()
```

## Root and density conventions

`spin` denotes $2S$. With `nelec=(nalpha,nbeta)` the default is
$|n_\alpha-n_\beta|$. Integer electron counts default to the lowest
compatible spin. All targeted roots share a particle number and total
spin, with positive state weights normalized to one. A joint optimization
uses a common renormalized basis. The individual roots are extracted as
MPSs and checked for orthonormality. The solver independently measures
physical $S^2$ by an MPO and by contracting the spin-traced two-body RDM.
The returned energy is the final MPS expectation including `ecore`. It
must agree with $h_{pq}d_{qp}+\frac12(pq|rs)\Gamma_{pqrs}+E_\mathrm{core}$
with sums over the displayed indices.

Ordinary and transition `make_rdm1`, `make_rdm12`, `trans_rdm1` and
`trans_rdm12` match [PySCF](https://pyscf.org/_modules/pyscf/fci/direct_spin1.html).
The one-body convention is $d_{pq}=\sum_\sigma\langle a^\dagger_{q\sigma}
a_{p\sigma}\rangle$. The default higher-order convention pairs each
creator with its corresponding annihilator, e.g.
$\Gamma_{pqrs}=\sum_{\sigma\tau}\langle a^\dagger_{p\sigma}
a^\dagger_{r\tau}a_{s\tau}a_{q\sigma}\rangle$. With `reorder=False`
the tensors of rank two and higher are products of spin-free unitary
generators $E_{pq}E_{rs}\cdots$. The conversion inserts all chains of
Kronecker contractions from the fermionic anticommutator. Optional
`make_rdm123`, `make_rdm1234` and the corresponding `trans_rdm...`
methods evaluate dense tensors on demand. They are for small spaces.
An explicit fourth-order RDM takes $8n^8$ bytes before intermediates.

`make_rdm1s` and `trans_rdm1s` resolve the alpha and beta one-body
densities from the same-spin root pair. At maximal projection commute
$S_+$ through the annihilator in $\sum_r \Gamma_{prrq}$ and use
$S_+|S,S\rangle=0$ and $\langle S,S|S_-=0$. The difference density at
projection $M=(n_\alpha-n_\beta)/2$ follows by vector-operator scaling,

$$
 d^\alpha_{qp}-d^\beta_{qp}=\frac{M}{S(S+1)}
 \left[(2-N/2)d_{qp}-\sum_r\Gamma_{prrq}\right].
$$

The singlet difference vanishes. Spin-changing transitions and a
spin-resolved two-body density are outside this interface.

## Approximation and storage

The input active orbital order is retained. A sequence for `bond_dim`
sets the initial two-site sweep dimensions, extending the last value.
`noises` controls the perturbative noise schedule. `cutoff` truncates
small density eigenvalues. The default 12 sweeps include four one-site
finishing sweeps. For two orbitals block2 0.5.4 needs an odd count of
initial two-site sweeps to start the one-site part backward. Forward
switches in our double-root H₂ check caused a native solver failure
or a nonfinite result. The adapter adjusts the switch while preserving
the total number of sweeps and at least two one-site sweeps.

Inspect `history.energies`, `history.bond_dims`, `history.discarded`
and `history.errors`. The maximum per-root discrepancy between the last
two sweep energies and between the last sweep and final MPS energy must
meet `conv_tol`. The optional `discarded_tol` also tests the maximum
discarded weight on the **last two-site sweep**. One-site sweeps can
have vanishing discarded weight even for a poor approximation. Sweeps
at fixed bond dimension cannot establish convergence to FCI. Increase
the dimension and examine orbital ordering, tolerances and root identity.
By default failed convergence raises. `strict=False` is available for
diagnostics and still sets `converged=False`.

Each operation runs in an isolated process because block2 uses global
memory and threading state. Set `n_threads` for CPU threads, `max_memory`
in MB for the approximate working budget and `scratch` for private
temporary directories. The default uses `PYSCF_TMPDIR`, falling back to
the Python temporary directory. A root handle keeps a private MPS
checkpoint alive for density evaluations and restart. Never mix handles
from different orbital bases. Passing `ci0` requires the complete original
set of roots. PySCF's small orbital rotation hint enables a restart
while a large rotation starts anew.

## Sources

[ORCA 7, section 3.17](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/dmrg.html)
describes the earlier BLOCK interface. Its automatic ordering, restart
logic and defaults are separate from this implementation.
[Zhai et al., JCP 159, 234801 (2023)](https://doi.org/10.1063/5.0180424)
describe block2, including [state averaging on pp. 2–3 and N-PDMs on
p. 9](https://arxiv.org/pdf/2310.03920). We use the
[DMRGDriver API](https://block2.readthedocs.io/en/latest/api/pyblock2.html)
for optimization, root extraction, MPO expectation values and normal
density tensors. [Sharma and Chan](https://arxiv.org/pdf/1408.5039#page=9)
discuss SU(2) adaptation and discarded weights. [Ghosh et al., pp. 5–6](https://arxiv.org/pdf/0712.2475#page=5)
discuss density evaluation for orbital optimization.
