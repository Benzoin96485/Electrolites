# SU(2) DMRG active-space solver

`electrolites.dmrg.DMRGCI` implements the PySCF `fcisolver` interface using
the optional open-source [block2](https://github.com/block-hczhai/block2-preview)
Python package. It solves a real spin-free molecular Hamiltonian in C1
with a spin-adapted matrix product state (MPS). It never constructs the
full determinant CI vector. All DMRG sweeps and density matrices run on
the CPU. The surrounding orbital optimization is provided by PySCF or
[Electrolites](../electrolites/casscf_gpu.py). The same roots support
[SC, FIC and quasi-degenerate NEVPT2](M4_DMRG_NEVPT2.md) within the
separate four-body density memory limit.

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

## Root tracking at fixed orbitals

For a pair of Hamiltonians in an identical ordered orbital frame,
`solver.overlap(previous, current)` contracts the MPS directly. It
includes the signs carried by the handles. An overlap between states
in different orbital frames would require a separate basis transformation.
The solver receives only integrals and cannot verify that the frames match.

`match = solver.match_roots(previous, current)` assigns complete sets
of converged roots by maximizing the sum of absolute overlaps. Each
chosen overlap must exceed its row and column competitors by `min_margin`
(default 0.05), have magnitude at least `min_overlap` (0.7), and the
energies must be separated by more than `gap_tol` (1e−7 Eh) within each
set. These checks cannot detect a missing state outside both sets.
`match.states` carries the signs aligned to `previous` in that order.
`match.permutation` maps previous indices into the supplied `current`
list. The wavefunctions on disk, the solver's native energy ordering and
the weights for state averaging remain unchanged. Supply the native
complete solve order to `ci0` for a restart.

## Independent checks

Run `python -m pytest -q tests/test_dmrg.py tests/test_dmrg_orbitals.py`
with the optional package installed in the test environment. The CASCI
controls cover a two-root singlet, two doublets and a triplet against
spin-pure FCI energies, state and transition RDMs. A separate four-H
test constructs every $E_{pq}$ directly on a determinant product basis,
forms their ordered products through rank four and compares both density
conventions for a state and a transition. A perturbed one-body integral
at fixed orbitals, deliberately exchanged roots and a reversed sign test
overlap matching against independently diagonalized FCI roots.

For LiH at 1.60 Å, STO-3G CAS(2,2), the absolute energy discrepancies
in Eh against FCI with the same integral approximation were

| Orbital iteration | Host | A100 orbital step |
| --- | ---: | ---: |
| Single root, one step, exact integrals | 5.71e−12 | 6.86e−12 |
| Roots weighted 0.6 and 0.4, two step | 3.56e−15 | 2.67e−14 |

The second row uses exact integrals on the host and fitted integrals on
the GPU. The device tests check the orbital integral builder statistics,
AO densities and state energies. Only the orbital integral and J/K work
uses the device. Independent CPU workers perform all MPS operations.

### Bond dimension and cutoff

Reproduce the uniform 1.15 Å H₁₆ chain in STO-3G with Löwdin orbitals
ordered along the chain. The CAS(16,16) space would have 165,636,900
determinants at zero spin projection. Each row uses a fresh MPS, nine
two-site sweeps followed by five one-site sweeps, and two CPU threads.

```sh
python -m benchmarks.dmrg --bonds 16 32 64 128
python -m benchmarks.dmrg --bonds 64 --cutoff 1e-8
python -m benchmarks.dmrg --bonds 64 --cutoff 1e-5
```

| M | Cutoff | MPS energy (Eh) | Last two-site weight | Final error check (Eh) |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 1e−18 | −8.469496095475 | 3.67e−5 | 3.12e−10 |
| 32 | 1e−18 | −8.469786336647 | 1.04e−6 | 5.99e−11 |
| 64 | 1e−18 | −8.469795744188 | 1.44e−8 | 2.74e−11 |
| 128 | 1e−18 | −8.469795863558 | 8.81e−11 | 4.94e−13 |
| 64 | 1e−8 | −8.469794738534 | 7.70e−8 | 3.68e−10 |
| 64 | 1e−5 | −8.469405243959 | 4.38e−5 | 1.01e−9 |

The last point narrowly failed the 1e−9 Eh sweep threshold and is
reported as unconverged. The M=64 to 128 change at 1e−18 was 1.19e−7 Eh.
For M=32 the lowest value on the final two-site sweep was −8.469787753794
Eh, 1.42e−6 below the final MPS expectation. Across the six points the
independent one- and two-body contraction reproduced the final energy
within 1.2e−13 Eh.

### Orbital optimization beyond fourteen active orbitals

```sh
python -m benchmarks.dmrg_scf
python -m benchmarks.dmrg_scf --gpu
```

These tests add three p functions to the terminal hydrogen of a chain
of eight H₂ pairs, bond length 0.80 Å, pair spacing 3.10 Å. The active
orbitals start as the sixteen s columns of the symmetrically orthogonalized
19-AO basis. Thus there are three external orbitals and nonzero rotations.
DMRG-CASSCF(16,16) with M=16 used seven sweeps per solve. Both host and
A100 integral routes converged in eight macroiterations, reducing the
energy from −8.993150318409 Eh to −9.070751644633 Eh. The final total
energies agree to 2.8e−13 Eh. The orbital gradient norm was 7.22e−6 and
the Frobenius norm of the overlap of the original external and optimized
active orbitals was 0.422. The A100 run recorded ten integral builds.
A fresh CPU M=32 evaluation in each optimized frame gave
−9.070751648932 Eh, 4.30e−9 Eh lower. This controls the MPS error at
fixed orbitals. New orbital optimization at higher M could further lower
the energy.

### ORCA 7.0.0 comparison

```sh
for mode in angstrom bohr shared
do
    python -m benchmarks.dmrg_orca run "$SCRATCH/dmrg-$mode" \
        --orca /path/to/orca --mode "$mode"
done
```

Use new directories. `collect` accepts a previous directory and its
original mode, checks input text, normal termination and actual BLOCK
sweeps, and repeats the PySCF and block2 calculations. The molecules
are small asymmetric H₄ and H₅ chains in STO-3G with every orbital
active. `MaxIter 1` and `CIStep DMRGCI` select the BLOCK CASCI route.
We set `StartM 64` and `MaxM 64` explicitly. Setting only `MaxM 128`
raised it to the default start value of 250. With both values set to
32, ORCA printed a warning about `StartM` below 50, reset it to 250 and
raised `MaxM` accordingly. The comparison reads actual M values.

The shared-coordinate, explicit-basis results below are in Eh. The
BLOCK column uses the state table printed to ten decimals.

| System and targeted roots | PySCF FCI | block2 | ORCA CASCI | ORCA BLOCK |
| --- | ---: | ---: | ---: | ---: |
| H₄ singlet, one | −2.143990558871 | −2.143990558871 | −2.143990558868 | −2.1439905588 |
| H₄ singlet, first of two | −2.143990558871 | −2.143990558871 | −2.143990558868 | −2.1439905589 |
| H₄ singlet, second of two | −1.684737920187 | −1.684737920187 | −1.684737920182 | −1.6847379202 |
| H₄ triplet, one | −1.940841106257 | −1.940841106257 | −1.940841106254 | −1.9408411062 |
| H₅ doublet, one | −2.631494073629 | −2.631494073629 | −2.631494073626 | −2.6314940735 |

The two FCI controls initially differed by up to 3.29e−9 Eh with
the same input in Å. Supplying ORCA with Bohr coordinates converted
using the PySCF constant reduced that maximum to 4.25e−12 Eh. Also
specifying PySCF's hydrogen STO-3G primitives explicitly left all ORCA
state energies unchanged at the printed precision. The tests therefore
point primarily to coordinate conversion. They do not establish an
error in either DMRG algorithm. At shared coordinates the largest
difference between block2 and the ORCA BLOCK table was 1.29e−10 Eh.

## Optional Fiedler order

Before the first solve, reorder the active columns explicitly if desired.
A fixed order makes the returned densities and checkpoints directly
interpretable in the chosen basis.

```python
from electrolites.dmrg import DMRGCI, fiedler_order

h, _ = mc.get_h1eff()
idx = fiedler_order(h, mc.get_h2eff())
mo = mc.mo_coeff.copy()
active = slice(mc.ncore, mc.ncore + mc.ncas)
mo[:, active] = mo[:, active][:, idx]
mc.fcisolver = DMRGCI(mc.mol, bond_dim=128)
mc.kernel(mo)
```

For the spectral step see
[Barcza et al., Phys. Rev. A 83, 012508, author version p. 6](https://arxiv.org/pdf/1008.4607#page=6).
The graph here uses the exchange-based weights of
[block2 orbital_reordering](https://block2.readthedocs.io/en/latest/api/pyblock2.html#pyblock2.driver.core.DMRGDriver.orbital_reordering).
For version 0.5.4 its default simplifies in this real spin-free case to
$W_{ij}=|(ij|ji)|+10^{-7}|h_{ij}|$ off the diagonal. This choice is
invariant under orbital sign changes. We remove edges at or below
`edge_tol` (default zero), group connected components by their first
input site, and sort each by the second eigenvector of
$\operatorname{diag}(W\mathbf1)-W$. The sign puts the first resolved
entry below zero. Ties preserve input order. If either adjacent gap of
the second eigenvalue is unresolved relative to the largest eigenvalue
(default `eigen_tol=1e-10`), we keep that component in its input order.
Disconnected or degenerate cases have no unique global ordering.

```sh
python -m benchmarks.dmrg --check-fiedler
python -m benchmarks.dmrg --ordering scrambled --bonds 16 32
python -m benchmarks.dmrg --ordering fiedler --bonds 16 32
```

The first command uses the native block2 driver directly in the standalone
process. All ten random orthogonal rotations of H₁₆ gave the same order
up to reversal. In the next two commands we separate even and odd sites
in the initial frame of the uniform chain. That input order failed the
sweep convergence criterion at both M values with final changes of
1.45e−3 and 1.18e−3 Eh. Fiedler ordering recovered the chain order and
the converged energies above within 2e−14 Eh. There is no guarantee
of an optimal permutation for a general molecule.

The root controls also include a rotated one-electron Hamiltonian with
overlap magnitudes $1/\sqrt2$, for which matching correctly rejects an
ambiguous assignment, and the $M_S=0$ triplet obtained independently
by spin-lowering the $M_S=1$ FCI vector.
