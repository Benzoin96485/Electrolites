# F07. Unrelaxed densities of the projected local wavefunction

`dlpno_nevpt2` can return spin densities, natural orbitals and dipoles
of the [local FIC solution](M5_DLPNO_NEVPT2.md). The default energy
calculation keeps no extra density tensors. The norm and reference
probability are always available.

```python
import numpy as np
from pyscf import gto, mcscf, scf
from electrolites.dlpno_nevpt2 import DensityOptions, dlpno_nevpt2

mol = gto.M(atom="Be 0 0 0; H 0 0 1.4; H .4 0 -1.6",
            basis="sto-3g", verbose=0)
mc = mcscf.CASCI(scf.RHF(mol).run(conv_tol=1e-12), 2, 2).run()
options = dict(t_cut_do=0, t_cut_mkn=0, t_cut_pno=1e-5)
r = dlpno_nevpt2(mc, density=DensityOptions(), **options)
d = r.density
print(r.e_corr, r.norm, r.reference_weight)
print(d.occupations, d.dipole(), d.plan)
s = mol.intor_symmetric("int1e_ovlp")
assert np.allclose(np.einsum("pq,xqp->x", s, d.dm1s_ao), mol.nelec)
assert np.allclose((d.natural_orbitals * d.occupations)
                   @ d.natural_orbitals.T, d.dm1_ao)
first = dlpno_nevpt2(mc, density=DensityOptions(order="first"), **options)
assert np.isclose(first.norm, r.norm)
print(first.density.dipole())
compact = dlpno_nevpt2(
    mc, density=DensityOptions(storage="local", workspace_mb=128), **options)
assert np.max(abs(d.dm1s - compact.density.dm1s)) < 1e-10
```

For [multiple roots](M5_DLPNO_NEVPT2_STATES.md), pass
`keep_results=True, density=DensityOptions()` to `dlpno_nevpt2_states`.
Retrieve `levels.by_index(i).result.density` for each selected root.
Its spin counts follow the individual solver block. There is no
population weighting or mixing of roots in this observable.

## Definition and conventions

Write $|0\rangle$ for the normalized CAS eigenvector and $|1\rangle$ for
the first-order function built from **only the solved amplitudes**.
Each perturber has at least one inactive hole or virtual particle.
Thus $\langle 0|1\rangle=0$. The sum of squared orthonormal coefficients
is $N=\langle 1|1\rangle$ (`r.norm`), and `r.reference_weight` gives
$1/(1+N)$. This remains true for truncated PAOs and PNOs. Scalar
energy estimates for the omitted space supply no amplitudes. `d.e_tot`
includes the parent calculation's energy corrections. Switching only
`pno_correction` changes the energy without changing the density.

Use the [H16 convention](M4_NEVPT2_DENSITY.md) with
$D^{kl}_{pq,\sigma}=\langle k|a^\dagger_{p\sigma} a_{q\sigma}|l\rangle$,
$L=D^{00}+D^{01}+D^{10}$ and $Q=D^{11}$.

| `DensityOptions` | Spin density | Reconstructed classes |
|---|---|---|
| default | $(L+Q)/(1+N)$ | A–H |
| `normalization="expanded"` | $L+Q-ND^{00}$ | A–H |
| `order="first"` | $L$ | A, C, D |

The last two can have natural occupations outside [0, 2]. All three
conserve each spin trace and omit orbital and CI response, including
any second-order wavefunction. `dm1s` has shape `(2, nmo, nmo)` in
the *input* MO frame and `dm1` sums the two spins. The `_ao` variants
are AO densities. `natural_orbitals` contains AO coefficients, sorted
by descending `occupations`. `dipole(origin=(0., 0., 0.))` gives the
total dipole in $e\,a_0$ with the origin in bohr. Energy derivatives,
transition densities, cumulant approximations, and state interactions
are outside this interface.

## Recovering coefficients

For a raw class metric $S$, let $W$ be the retained active eigenvectors
with $W^T S W=I$. The right-hand side uses $W^T S$, whereas scattering
the solved coefficients to the ordered operators requires $W$ itself.
The code retains its transpose for the requested classes. Any rotation
that matches opposite exchange parities in a degenerate G manifold also
rotates this inverse map.

For each converged active window, transform one particle by $U x$
or two by $U x U^T$, using its actual retained domain basis $U$. For
$p$ inactive holes and $q$ virtual particles, the coefficient entering
each ordered operator has the additional factor

$$
\sqrt{\frac{m}{p!\,q!}},\qquad
m=2\text{ for a packed distinct inactive pair, }m=1\text{ otherwise}.
$$

Both exchange orientations of E and H go into the indicated hole axes.
For G the reverse orientation transposes the particle indices. Explicitly
ordered E uses the direct coefficient at each key with unit factor.
This construction handles diagonal pairs, dropped reverse entries and
independent DIIS windows. `keep_amplitudes=True` returns these tensors as
`d.amplitudes`, with the axes in `nevpt2_density.CLASSES`, *localized
correlated* holes and the original active and virtual orbitals. Raw
coefficients in a null space are nonunique. Compare wavefunctions or
densities across solvers.

The H16 active spin strings then give a second norm calculation per
reconstructed class (`d.norm_class`). A mismatch against `r.norm_class`
beyond absolute $10^{-10}$ and relative $2\times10^{-8}$ fails the
calculation. `d.norm` includes all eight classes even at first order.
In that mode only A and C need an active ladder operator, applied to
the reference, and only spin-matched D overlaps can enter. With
$M=C_\mathrm{inactive}^T S_\mathrm{AO} C_\mathrm{local}$, the final
rotation embeds the correlated occupied block and adds
$I-MM^T$ in the input inactive block of each spin. This restores a
possibly rotated frozen subspace even when several roots share a core.

## Retaining the local particle spaces

`DensityOptions(storage="local")` works with all three definitions. It
contracts the retained local particle spaces directly, avoiding any
$ijab$ tensor spanning all holes and virtual orbitals. The default
`storage="dense"` remains useful for small systems, raw amplitude
diagnostics and an independent implementation of the contractions.
`keep_amplitudes=True` requires the dense format.

In a sector with fixed spins for the inactive holes and virtual particles,
factor the active strings once by singular value decomposition. Keep
singular values above $10^{-13}$ times the largest. Let $X$ be the local
coefficient matrix for a fixed ordered tuple of hole indices and one
active basis vector. For a two-particle sector its global representation
would be $U_X X U_X^T$. The overlap of this term with $Y$ only needs

$$
S_{YX}=U_Y^T U_X,\qquad
\langle Y,X\rangle=\mathrm{Tr}(X^T S_{YX}^T Y S_{YX}).
$$

With one spectator particle only one factor of $S_{YX}$ remains.
Keeping the ordered holes and spin labels explicit is important. Two
different G removal roots can share a hole and have different particle
spaces. The same holds for the reverse E orientation. Contributions on
distinct domains are combined with their rectangular overlaps, including
the off-diagonal terms within a sector. Equal-spin hole and particle
pairs are each antisymmetrized and carry weight $1/2$ on summation.

| MO block | Shared indices in a one-body matrix element | Example |
|---|---|---|
| Inactive–inactive | Group by the remaining holes and contract all particles | H–H with one common hole |
| Virtual–virtual | Match all holes and contract spectator particles, then expand the two exposed particle legs in batches | H–H and G–G |
| Active–active | Match holes and particles, then use the active Gram matrix with two active ladders | G–G |
| Inactive–active | Remove one hole, keep particles, apply one active annihilator | H–G |
| Active–virtual | Keep holes, remove one particle, apply one active creator | H–E |
| Inactive–virtual | Match the remaining holes and particles and take an active overlap | H–D |

There is no overlap threshold or additional domain truncation in this
step. First order keeps only the reference bra in the off-diagonal
blocks, symmetrizes the result and retains the reference alone in the
diagonal blocks. The three reconstructed sector norms are checked before
returning. At full order the occupied-space cost can still grow cubically
in the number of holes when many pairs have the same spectator.

Eight independent random-vector controls apply the ordered excitation
operators explicitly to a CAS(3,3) vector with $M_S=1/2$ in an eight-orbital space
of 3,920 determinants. Each particle-bearing term has two overlapping
domains of different ranks at each ordered hole tuple. The controls
isolate H–H, H–D, H–E, H–G, G–C, G–D and G–F and exercise every class
together. Each two-class test first verifies a nonzero cross term.
The unnormalized spin matrices match to $2\times10^{-12}$ per entry,
and the squared norms match to $10^{-12}$. The physical BeH₂ tests
below check both storage methods with the actual solver.

## Independent determinant and cutoff checks

`tests/test_dlpno_nevpt2_density.py` embeds the BeH₂ CAS(2,2)/STO-3G
example in all 1,225 determinants. For zero PNO cutoff it solves the
complete class equations there. For $10^{-6},10^{-5},10^{-4},10^{-3}$
the test constructs each retained pair subspace from `return_spaces=True`,
orthonormalizes its determinant vectors and solves the projected Dyall
equation. For G it identifies the active removal channels independently
in a repeated-particle slice. Applying every nonzero reconstructed
operator to the full CAS state gives the same first-order vector to
$10^{-9}$ in Euclidean norm. Projected class energies agree within
$10^{-10}$ Eh, spin densities within $10^{-9}$ and squared norms within
$10^{-10}$. The example gives $E_2=-0.025568715$ Eh, $N=0.013436990$ and
reference probability 0.98674117 including the default energy correction.

Other checks cover the two alternate density definitions, a frozen
open-shell core, a triplet, empty inactive or external spaces, mixed
multiplicity masks, rotations, ordered E, degenerate G, DIIS windows,
workspace failures and CPU versus GPU.

`benchmarks/dlpno_nevpt2_density.py --scan` compares 47 state selections
including repeated masks from the [state archive](M5_DLPNO_NEVPT2_STATES.md).
For each label the baseline has zero DOI, fitting-domain and PNO cutoffs,
canonical inactive Fock orbitals and the same RI integrals. The table gives
maxima of absolute differences against **this complete solution**. Presets
also localize the correlated orbitals and screen interactions.

| Preset | $E_2$ (μEh) | $N$ | Occupation | Dipole component ($e\,a_0$) | AO density element |
|---|---:|---:|---:|---:|---:|
| LoosePNO | 69.09 | 6.17e−5 | 1.35e−4 | 1.69e−4 | 2.29e−3 |
| NormalPNO | 13.72 | 1.25e−5 | 8.99e−5 | 4.81e−5 | 8.45e−4 |
| TightPNO | 9.06 | 8.21e−6 | 5.88e−5 | 2.28e−5 | 4.19e−4 |

Tightening the preset reduces all five maxima on this sample. Individual
states and medians can be nonmonotonic. For example the median occupation
error is $8.46\times10^{-6}$ for Normal and $1.02\times10^{-5}$ for Tight.

`benchmarks/dlpno_nevpt2_local_density.py` evaluates each of those 47
selections at all four settings with both storage methods, including the
zero-cutoff control. Repeating the comparison for all three definitions
gives 564 paired CPU tests. These are numerical checks of the particle
contractions, separate from any error due to the preset.

| Definition | Largest MO spin matrix difference | Largest class norm difference | Largest dipole difference ($e\,a_0$) |
|---|---:|---:|---:|
| Full | 6.67e−16 | 4.86e−17 | 1.07e−14 |
| Expanded | 7.78e−16 | 4.86e−17 | 1.07e−14 |
| First order | 5.47e−16 | 4.86e−17 | 7.11e−15 |

All 564 energy differences are zero. Repeating the 188 full-density
comparisons with GPU active contractions gives maxima of
$1.03\times10^{-12}$ in spin matrices, $1.55\times10^{-14}$ in class
norms, $1.11\times10^{-13}\ e\,a_0$ in dipoles and
$9.44\times10^{-15}$ Eh in energy. Local storage can be larger for
small systems or broad domains because it keeps separate spin sectors.
For instance the zero-cutoff `H2CO6ps` last singlet has about 1.25 MB
of local spin amplitudes compared with 0.48 MB of dense raw coefficients.

## ORCA 7.0.0 density discrepancy and its integral dependence

The [ORCA 7 manual §3.18.10](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/NEVPT2.html)
defines state-specific unrelaxed densities for FIC and an option dropping
$D^{11}$. Both CH₂ controls requesting `Density Unrelaxed` or
`Density FirstOrder` with DLPNO-NEVPT2 stop in `main_input_check.cpp`
with “Unrelaxed densities are only available for FIC ansatz.” Local
densities here are an extension. The external tests use the complete FIC
limit, where both programs solve the same equations.

### Matched state selections with RI integral transformation

We ran 15 matched state selections twice, once per density order, giving
47 results per order. The archive uses `NatOrbs True`, `!KeepDens`,
the printed occupations (eight decimal places) and natural orbitals
from `.mult.M.root.R.pt2.nat` converted by `orca_2mkl`. Rebuild
$D_\mathrm{AO}=C_\mathrm{nat}\,n\,C_\mathrm{nat}^T$ and compare
$C^T S_\mathrm{AO} D_\mathrm{AO} S_\mathrm{AO} C$ in the input MO
basis. This avoids aligning orbital phases or rotations at degeneracies.
The extraction checks version, termination, reference subspaces, labels,
normalization, energies and dipoles. The printed `Reference Weight` agrees
with $1/\sqrt{1+N_\mathrm{ORCA}}$ to $2\times10^{-9}$. Square it before
comparing with a probability.

All complete-space $E_2$ differences are below $1.74\times10^{-11}$ Eh.
First-order density matrices, natural occupations and dipole components
agree to $5.08\times10^{-9}$, $4.99\times10^{-9}$ and
$8.21\times10^{-10}\ e\,a_0$. The program still prints the full norm
for the first-order option. Among 47 unrelaxed results **38 norm
differences exceed $10^{-8}$**.

The most sensitive norm control is `N2Heps`, N₂⋯He CAS(6,6), third
singlet (global index 4). There $N_\mathrm{ORCA}-N=0.00766154579$.
Its largest density and occupation errors reach 0.00704569 and 0.00706436.
The maximum dipole difference, $0.00166536\ e\,a_0$, is on the first
singlet of `H2COfirst`.

Remove the two normalizations separately. Write

$$
\delta=N_\mathrm{ORCA}-N,\quad
\Delta=(1+N_\mathrm{ORCA})\gamma_\mathrm{ORCA}-(1+N)\gamma,
\quad
h=2n_c-\mathrm{Tr}(\Delta_{cc})/\delta,\quad
p=\mathrm{Tr}(\Delta_{vv})/\delta,
$$

where $c$ and $v$ denote the correlated inactive and virtual subspaces.
The number operators on these spans label sectors of the first-order
function. A difference restricted to one sector gives its hole
and particle counts. Several sectors could also give a weighted
average, so this diagnostic by itself cannot establish the cause.
At $|\delta|>10^{-4}$, chosen to limit roundoff amplification, all
cases give $(h,p)=(2,0)$ to within $5\times10^{-4}$. This suggests
class B.

As a diagnostic, double only the B coefficients of $E_{ti} E_{uj}$
with $i\ne j$ in the canonical inactive Fock basis. States with different
sets of holes are orthogonal. The resulting norm excess must therefore
be $(2^2-1) N_{\mathrm{B,distinct}}$. For the third N₂⋯He singlet the
original off-diagonal norm is 0.002553848726, predicting 0.007661546178.
With one correlated inactive orbital (`CH2big`) the prediction is zero.
The same change reconstructs *all* 47 unrelaxed matrices to
$5.04\times10^{-9}$, occupations to $5.00\times10^{-9}$, dipole
components to $6.72\times10^{-10}\ e\,a_0$ and norms to
$4.97\times10^{-10}$. The B sector cannot enter $L$, so the first-order
agreement is consistent with this observation.

### A separate switch experiment

The [H16 comparison](M4_NEVPT2_DENSITY.md) reported a different
signature, an exchange of holes in class E. We therefore varied the
integral treatment in 16 single-root all-electron controls, with
`D3TPre 0`, `D4TPre 0`, `def2/JK` and `Density Unrelaxed`. The
first bit in each label enables `RIJK` instead of `NoRI`. The second
requests `TrafoStep RI` explicitly. The parser checks the actual
transformation and JK path. Each replay re-solves the CAS at the matching
ORCA orbital subspaces and uses that path for all eight classes.

| Label | JK | Integral transform | Largest raw MO density error on H₂CO | Diagnostic that reproduces ORCA |
|---|---|---|---:|---|
| `00` | conventional | conventional | 1.089e−3 | E, exchange $i,j$ |
| `01` | conventional | RI | 7.537e−4 | B, double distinct pairs |
| `10` | RI | RI by default | 7.535e−4 | B, double distinct pairs |
| `11` | RI | RI explicitly | 7.535e−4 | B, double distinct pairs |

The same pattern holds for CH₂ CAS(2,2) and NH₂ CAS(3,3) in STO-3G,
and H₂O CAS(4,4) in cc-pVDZ. H₂CO uses CAS(4,4)/def2-SVP.
Across the 16 cases the largest reference and second-order energy
differences are $1.25\times10^{-10}$ and $2.79\times10^{-10}$ Eh.
The indicated change recovers the matrix, occupations, dipole components
and norm to $7.38\times10^{-9}$, $7.48\times10^{-9}$,
$6.92\times10^{-9}\ e\,a_0$ and $6.21\times10^{-10}$.
Every other choice among unchanged, B, E and both has a matrix error
above $10^{-7}$. The mixed `01` control separates the dependence on
the transformation from the choice of JK algorithm.

### Which wavefunction satisfies the equations?

The [Angeli, Cimiraglia and Malrieu paper](https://doi.org/10.1063/1.1515317)
defines the perturber space and operators, e.g. the pairing of $(ti|aj)$
with $E_{ti} E_{aj}$ in Eq. (5). The following density test follows from
the wavefunction and the manual's expectation value definition.

For CH₂ and NH₂ on all four paths, `direct_check` builds the Hamiltonian,
class metric and Dyall matrices directly on 1,225 or 735 determinants.
For the mixed case, the active and external ERIs are fitted. We retain
the conventional Fock matrix and add $V_\mathrm{inactive}(g_\mathrm{direct}
-g_\mathrm{RI})$ to the one-body Hamiltonian used with those ERIs to
preserve the inactive contraction. The determinant and local solutions
agree to $4.22\times10^{-15}$ in the AO spin densities. The test also
applies each indicated diagnostic independently in the determinant
representation, recovering the changed density.

The projected residual $\|W^T(v+B c)\|_2$ uses the direct coupling
vector $v$, Dyall matrix $B$, coefficient vector $c$ and an orthonormal
basis of the non-null metric space $W$. Its maximum is
$2.15\times10^{-17}$ Eh before the change. Afterwards the residuals
range from 0.00920 to 0.0567 Eh. Thus neither change represents the
solution of those equations. These controls point to **an inconsistency
in the ORCA 7.0.0 unrelaxed density or its intermediate amplitudes**.
The output cannot identify a particular source-code error. Neither
diagnostic is used by `dlpno_nevpt2`. We have no evidence here of an
energy error or of the same behavior in other versions.

## Memory and replay

`DensityOptions(workspace_mb=1024)` guards principal **additional**
density arrays on the host, capped also by `mc.max_memory`. `d.plan`
reports amplitude bytes, an estimate including spin strings, rank bounds,
work arrays and inverse active maps, and the budget. Amplitude bytes count
raw ordered operators for dense storage and the actual spin tensors for
local storage. For local storage a first check covers the inverse maps,
the final matrices and fixed work arrays. A second check incorporates
retained domain sizes after pair selection and before the local solves.
This estimate does not limit RSS, library workspaces, the main solver,
or retained results of previously completed roots. The default full
density scatters into dense ordered tensors including $O(n_c^2 n_v^2)$
for H. First order avoids that allocation entirely. The density contraction
runs on the host after CPU or GPU solves. `timings["density"]` excludes
the scattering done inside the equations and the preparation of local
spin bases at pair setup.

The [81-atom CH₂ plus 26 waters control](M5_DLPNO_NEVPT2_H.md) has
106 correlated inactive and 513 virtual orbitals. At a 128 MB density
budget, the default full calculation fails its preflight (528,136 MB
estimate). First order needs 3,519,808 raw bytes and an 86,843,632 byte
estimate. Its spin traces are both 134 and $N=1.33239887$. CPU and A100
give $E_2=-5.323426287670$ Eh with norm and energy differences below
$3\times10^{-14}$ and $3\times10^{-14}$ Eh, respectively. This is a
memory and particle-count check. A norm this large calls for caution
in interpreting first-order properties.

The `--clusters` controls use the **full normalized** density and the
default projected local energy settings. The 128 MB budget applies only
to density construction in `storage="local"`. The larger basis,
integral transformation and amplitude solver have their own memory
requirements, with `mc.max_memory=8500` MB here. The table reports
additional storage in decimal MB. Dense comparisons at 12 and 27 atoms
use a separate 8,500 MB budget. The last row uses the rejected dense
estimate without allocating the tensor.

| Atoms | Correlated holes | Virtuals | Dense estimate | Local estimate | Local spin tensors | Largest CPU spin density difference, dense vs local |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 14 | 76 | 224.37 | 2.22 | 0.602 | 6.95e−15 |
| 27 | 34 | 171 | 6,235.01 | 7.60 | 1.560 | 5.82e−14 |
| 81 | 106 | 513 | 528,135.90 | 50.39 | 5.359 | Dense calculation omitted |

At 81 atoms, 1,475 of 5,671 H pairs survive, with a median rank of
six and a maximum of 21. The resulting H norm is 1.31834399. As an
independent check on the density, each class has definite inactive
hole and virtual particle counts $(h_k,p_k)$. The inactive charge
loss and virtual population must therefore be

$$
\left(2 n_\mathrm{inactive}-\mathrm{Tr}(\gamma_{ii}),
      \mathrm{Tr}(\gamma_{vv})\right)
= \frac{\sum_k (h_k,p_k)\,N_k}{1+\sum_k N_k}.
$$

The numerator uses the norm per class from the solver. This test gives
(1.13588936, 1.14106693) with a maximum discrepancy below
$5.1\times10^{-14}$ on the A100 replay. Here both spin traces are 134,
the smallest occupation is $2.035\times10^{-5}$ and the full dipole
is approximately $(0.000344,0.012833,-0.670088)\ e\,a_0$. Comparing
the local format on CPU and A100 at these same reference orbitals gives
a maximum spin matrix error of $7.85\times10^{-15}$ and dipole error of
$2.84\times10^{-13}\ e\,a_0$. The
contraction took 4.82 s out of 37.43 s on one five-thread CPU run.
These timings exclude building the common CAS reference. They are a
capacity check rather than a scaling claim.

Run from the repository root with the package on `PYTHONPATH`.

```bash
python -m pytest -q tests/test_dlpno_nevpt2_density.py
python benchmarks/dlpno_nevpt2_density.py --scan
python benchmarks/dlpno_nevpt2_density_paths.py
python benchmarks/dlpno_nevpt2_density.py --water81
python benchmarks/dlpno_nevpt2_local_density.py --scan
python benchmarks/dlpno_nevpt2_local_density.py --scan --definition expanded
python benchmarks/dlpno_nevpt2_local_density.py --scan --definition first
python benchmarks/dlpno_nevpt2_local_density.py --clusters
```

Append `--gpu` to replay with GPU active contractions. The water case
also enables GPU H contractions. The benchmarks read
`benchmarks/data/dlpno_nevpt2_density_orca7.npz`,
`dlpno_nevpt2_density_paths_orca7.npz` and the existing state and
cluster archives. The density replay prints signed local minus ORCA
energy and norm, then absolute occupation, dipole and MO density
maxima before and after the B probe. The preset lines instead compare
against the complete local calculation and print AO density maxima.
The path replay prints all four matrix errors and the determinant tests.

With ORCA 7.0.0 and `orca_2mkl` on `PATH`, regenerate in new directories.

```bash
python benchmarks/dlpno_nevpt2_density.py --run-orca "$SCRATCH/f07-density"
python benchmarks/dlpno_nevpt2_density_paths.py --run-orca "$SCRATCH/f07-paths"
```

Use `--extract` in place of `--run-orca` to re-read the same outputs.
The two commands write `density.npz` and `paths.npz` under those new
directories. They leave the checked-in controls untouched.
