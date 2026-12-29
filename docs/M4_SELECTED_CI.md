# Selected CI as an active-space solver

[H02](Electrolites_Next_Development_Plan.md), first native backend.
`electrolites/selected_ci.py` is an iterative selected CI of the CIPSI /
configuration-expansion type with the interface of a PySCF `fcisolver`. It
works in PySCF's CASCI and CASSCF, in `casscf_gpu.CASSCF`, and with
`state_average_` and `fix_spin_`. It needs numba.

```python
from pyscf import gto, scf, mcscf
from electrolites.selected_ci import SelectedCI, pt2, extrapolate, natural_orbitals

mol = gto.M(atom='N 0 0 0; N 0 0 1.0977', basis='cc-pvdz')
mf = scf.RHF(mol).run()
mc = mcscf.CASCI(mf, 26, 10)
mc.max_memory = 100000               # MB; the CI matrix is stored if it fits
mc.fcisolver = SelectedCI(mol, tgen=1e-3)
mc.kernel()
x = pt2(mc)                          # e_var, e2, e_tot, norm, below
y = extrapolate(mc)                  # linear, quadratic, spread, e_var, e2, ndet
mc, occ = natural_orbitals(mc)       # CASCI again in its natural orbitals

mc = mcscf.CASSCF(mf, 6, 6)
mc.fcisolver = SelectedCI(mol, tgen=1e-4, ss=0)
mc = mc.state_average_([1/3]*3).run()
```

## Existing solvers

| code | what it does | what is missing here |
|---|---|---|
| `fci_gpu.FCISolver` | exact FCI, σ and density matrices on the GPU | needs the full determinant space; σ falls back to the CPU above 65 535 strings per spin |
| `casscf_gpu` | integrals and orbital step on the GPU | used as it is, with this solver attached |
| `pyscf.fci.selected_ci` | selects alpha and beta strings; the space is their full product | selection of determinants or configurations, spin completeness, PT2 |

## Projected selection (default)

The space $V$ is a list of determinants. Root $k$ has coefficients $c_{Ik}$,
energy $E_k$ and relative state weight $w_k$ (the largest is one).

1. A configuration $\Phi$ (occupation numbers 0, 1, 2) is a generator if
   $\sum_k w_k\sum_{I\in\Phi}c_{Ik}^2\ge T_\mathrm{gen}$.
2. All single and double replacements $D$ of the generators are formed. A
   configuration outside $V$ is added if it satisfies the condition below, in
   which $\bar H_\Phi$ is the mean of $H_{DD}$ over the configuration.
3. $H$ is diagonalized in the larger space. The cycle ends when nothing is
   added or no root changes by more than `select_tol` ($10^{-7}$ Eh).

$$\sum_k w_k\sum_{D\in\Phi}
\frac{\left|\sum_{I\in\mathrm{gen}}H_{DI}c_{Ik}\right|^2}{|E_k-\bar H_\Phi|}\ge T_\mathrm{var}$$

The defaults are $T_\mathrm{gen}=10^{-4}$ and
$T_\mathrm{var}=10^{-7}T_\mathrm{gen}$, as in the ORCA manual.
The score uses a denominator floor of $10^{-6}$ Eh. For configuration
screening, individual determinants below $T_\mathrm{var}/(1000\,n_\Phi)$
are discarded before the sum over the $n_\Phi$ spin partners. This approximation
can affect selection at a boundary. After the initial scan and restart,
the variational space only grows. The first cycle diagonalizes in all
singles and doubles of the start configuration to locate the roots,
and then begins again from their
generators. A calculation with a guess vector, such as each CASSCF
macro-iteration, also begins again from the generators. The start is a
determinant of low energy reached by descent, or the occupations in `refs`.

## Contracted selection

Set `contracted=True` to use the generator eigensystem. For example,

```python
mc = mcscf.CASCI(mf, 6, 6)
mc.fcisolver = SelectedCI(mol, contracted=True, tgen=1e-4, tvar=1e-7,
                          ss=0, ss_shift=1., nroots=2, weights=[.7, .3],
                          refs=[[2, 2, 2], [2, 2, 1, 1]])
mc.kernel()
print(mc.fcisolver.history)
```

* For a cold start with seed set $A$, use the magnitude of
  $\sum_{I\in A} H_{DI}^2/(H_{II}-H_{DD})$. Each seed contributes
  independently. Columns of the identity are processed in batches of 16.
  Contributions from repeated external determinants are summed before
  applying the threshold.
* Select $G$ by the same weighted squared coefficients as above. Diagonalize
  the projected Hamiltonian $P_G^\dagger H P_G$. Match the generator eigenpairs
  $(\tilde E_n,\tilde c_n)$ to the variational roots by maximizing the sum of
  squared overlaps with their normalized projections, subject to a one-to-one
  assignment. This associates unequal weights with the corresponding state
  across reorderings inside the requested root manifold. It does not track
  roots across geometry steps. The solver reports `generator_order`,
  `generator_e` and `generator_overlap` in the corresponding `history` entry.
  Insufficient rank, a lost state, missing target spin or an unconverged
  generator solve raises an exception. Add appropriate `refs`, lower
  `tgen` or request more roots when needed.
* In determinant mode accept the external $D$ if

$$\left|\sum_n w_n
\frac{|\sum_{I\in G} H_{DI}\tilde c_{In}|^2}{\tilde E_n-H_{DD}}\right|
\ \ge T_\mathrm{var}.$$

  The signed sum precedes the magnitude. Coupled denominators below
  $10^{-16}$ Eh in magnitude enter directly. Configurations use the
  fixed-$M_S$ mean diagonal at both steps and the signed sum over their
  external spin partners, with no preliminary screen. Spin-completed
  determinant selection also closes $G$ under $S^2$ before rediagonalization.
  Cold-start selections stay in the variational space. A restart on new
  orbitals starts expansion from the retained generators.

The unweighted determinant equations are those of [Chilkuri and Neese,
JCC sections 6.2–6.4, Eqs. (37)–(47)](https://doi.org/10.1002/jcc.26518) and
[their JCTC paper, Eqs. (1)–(8)](https://doi.org/10.1021/acs.jctc.1c00081).
The absolute threshold on the final signed contribution, unequal weights,
overlap assignment and the mean-diagonal configuration convention specify
this implementation. The papers do not establish that ORCA 7.0.0 uses
these details for each driver. A low-dimensional or symmetry-specific seed
can miss a desired root in both modes. [The H02 audit](M4_SCI_AUDIT.md)
compares the two modes on identical inputs and includes an explicit crossing.

## Shared behavior

**Spin.** A configuration enters with all its determinants of the given
$M_S$. The space is then closed under $S^2$ and every nondegenerate root is a
spin eigenfunction. The generator weight summed over a configuration does not
depend on the choice of spin functions. `selection='determinant'` applies the
thresholds to single determinants and then adds the partners. Pure spin is
lost only with `spin_complete=False`. `ss`, or PySCF's `fix_spin_`, selects
$S(S+1)$ with the level shift `ss_shift`. Selection of individual CSFs is not
implemented.

**PT2.** `pt2` evaluates the Epstein-Nesbet sum over every determinant
outside $V$ that couples to the vector, without a selection threshold:

$$E_2^{(k)}=\sum_{D\notin V}\frac{\left|\sum_{I\in V}H_{DI}c_{Ik}\right|^2}{E_k-H_{DD}}$$

`below` counts external determinants with $H_{DD}\le E_k$. The correction is
unreliable if it is not zero. For nonzero coupling a denominator below
$10^{-16}$ Eh in magnitude raises an exception. Small finite denominators
above that limit retain their sign and magnitude. `extrapolate` repeats the CI for decreasing
thresholds and fits $E_\mathrm{var}$ against $E_2$: a line through the last
three points, and a parabola through all of them. Their difference `spread`
is an indication and not an error bar.

**Density matrices** are exact for the selected vector: one- and
two-particle, spin-resolved and transition, in PySCF's index order.

**Kernels.** The numba kernels run in `lib.num_threads()` threads. The
selection and PT2 sums treat one external alpha string at a time, so the PT2
stores no list of external determinants. $H$ is kept as a sparse matrix if it
fits `max_memory` and is otherwise recomputed in every product. `gpu=True`
runs the Davidson iterations with the stored matrix on the GPU. A direct
CPU product requires `gpu=False`. Requesting GPU Davidson when the sparse
matrix would exceed the memory budget raises `MemoryError`. Dense
diagonalization up to 600 determinants always runs on the host. Selection,
matrix elements, PT2 and density matrices stay on the CPU.

## CASSCF

The determinant list is fixed within a macro-iteration (`approx_kernel`) and
selected again for each new set of orbitals. The energy is therefore only
piecewise smooth in the orbitals. `solver.freeze(mc.ci)` keeps the list from
then on. A selected CI is not invariant to rotations among active orbitals,
and PySCF omits these rotations unless `mc.internal_rotation = True`. Nuclear
gradients that assume a complete active space are then approximate and were
not tested.

## Validation

`tests/test_selected_ci.py` covers both selection modes. The original
checks for the projected mode are retained below.

| check | result |
|---|---|
| zero thresholds, random integrals in 6 orbitals, five electron numbers, up to four roots, against the explicit FCI matrix | within $10^{-9}$ Eh |
| spin-resolved and transition density matrices against PySCF FCI | within $10^{-11}$ |
| fixed product space of 40 × 40 strings against PySCF's selected CI | within $10^{-9}$ Eh |
| upper bound to FCI, falling with the threshold | satisfied |
| $E_2$ and first-order norm against an explicit sum over all determinants | within $10^{-10}$ |
| no outside configuration reaches $T_\mathrm{var}$ at convergence, by explicit sum | satisfied |
| $\langle S^2\rangle$ with spin partners | within $10^{-9}$ of $S(S+1)$ |
| derivative of the energy in a fixed space against the density matrices, two step sizes | within $10^{-6}$ |
| CASSCF at zero threshold against PySCF | within $10^{-8}$ Eh |

Without the spin partners $\langle S^2\rangle$ was off by up to
$9\times10^{-4}$ for three roots of water.

Water, 6-31G, CAS(8,12), 245 025 determinants, FCI −76.119948428 Eh:

| $T_\mathrm{gen}$ | configurations | $E-$FCI / mEh | $E+E_2-$FCI / mEh |
|---|---:|---:|---:|
| $10^{-2}$ | 121 | 7.408 | −0.650 |
| $10^{-3}$ | 1072 | 0.889 | 0.021 |
| $10^{-4}$ | 1993 | 0.172 | −0.005 |
| $10^{-5}$ | 2923 | 0.045 | 0.001 |
| $10^{-6}$ | 5584 | 0.002 | 0.000 |

The linear extrapolation from $10^{-3}$ to $10^{-5}$ is 0.003 mEh above FCI.

On an A100 GPU the Davidson energies in a space of 147 133 determinants agree
with the CPU within $10^{-10}$ Eh, and `casscf_gpu.CASSCF` with this solver
agrees with its own FCI within $10^{-11}$ Eh, with and without density fitting.

## Larger active spaces

π spaces of idealized acenes in STO-3G (`benchmarks/selected_ci.py acene`):

| system | $T_\mathrm{gen}$ | determinants | $E$ / Eh | $E+E_2$ / Eh |
|---|---|---:|---:|---:|
| anthracene CAS(14,14), $1.2\times10^7$ determinants | $10^{-3}$ | 77 093 | −529.697123 | −529.703387 |
| | $10^{-4}$ | 445 550 | −529.704379 | −529.706118 |
| | $2\times10^{-5}$ | 1 020 012 | −529.706016 | −529.706627 |
| | FCI | | −529.706789 | |
| pentacene CAS(22,22), $5.0\times10^{11}$ determinants | $10^{-3}$ | 1 345 424 | −831.354688 | −831.382196 |
| | $10^{-4}$, stopped at 6 million | 5 999 906 | −831.378488 | −831.394150 |

The pentacene energies are not converged: $E+E_2$ still moves by 12 mEh and
the second run hit `max_dets`. The case shows the feasible size and not an
accurate result. The first run took 2 min and the second 3 min on 30 threads
of a shared node.

N2, cc-pVDZ, CAS(10,26) has $4.3\times10^9$ determinants. With 1.1 million
of them ($10^{-4}$, 1 to 1.5 min) $E=-109.27515$ and $E+E_2=-109.27704$ Eh.
The linear extrapolation gives −109.27705 Eh, 0.18 mEh from the parabola.

## Comparison with ORCA 7.0.0 ICE-CI

`benchmarks/selected_ci.py` writes the inputs and repeats the comparison from
`benchmarks/data/selected_ci_orca7.json` without ORCA.

Tight thresholds ($T_\mathrm{gen}=10^{-10}$), water CAS(8,12): the CFG, CSF
and DET variants of ORCA are 6, 7 and 14 nEh above FCI. Three singlets and the
lowest triplet agree with the full space within 6 nEh.

Matched thresholds, configuration selection:

| water | configurations, here / ORCA | $E-E_\mathrm{ORCA}$ / Eh |
|---|---:|---:|
| $10^{-2}$ | 121 / 121 | $3\times10^{-10}$ |
| $10^{-3}$ | 1072 / 1063 | $-9\times10^{-7}$ |
| $10^{-4}$ | 1993 / 1973 | $-3\times10^{-7}$ |
| $10^{-5}$ | 2923 / 2892 | $-9\times10^{-7}$ |
| $10^{-6}$ | 5584 / 5530 | $-4\times10^{-8}$ |
| three singlets, $10^{-4}$ | 6188 / 6149 | $-1$ to $-3\times10^{-7}$ |
| three singlets, $10^{-6}$ | 15343 / 15237 | $-2$ to $-4\times10^{-8}$ |

Both programs have 64 and 67 generators in the first two cycles at $10^{-4}$.
The projected spaces here are about 1 % larger. A comparison of contracted
selection at looser thresholds is given in [the audit](M4_SCI_AUDIT.md).

**Several roots.** With weights that sum to one, the three-singlet space at
$10^{-4}$ has 5558 configurations and the energies are 14 to 18 µEh above
ORCA. With weights relative to the largest it has 6188 (ORCA 6149). This form
is the default because a normalized average loosens the thresholds as roots
are added. Eq. (45) of the JCC article specifies a sum over
roots. The counts alone would not resolve this question.

**Degenerate orbitals.** A selected space depends on the orientation of
orbitals inside a degenerate shell, which the SCF leaves arbitrary. N2,
CAS(10,26):

| $T_\mathrm{gen}$ | orbitals | configurations, here / ORCA | $E-E_\mathrm{ORCA}$ / Eh |
|---|---|---:|---:|
| $10^{-3}$ | PySCF, several runs | 10 063 to 13 016 / 13 109 | $-7\times10^{-4}$ to $1.8\times10^{-3}$ |
| $10^{-3}$ | ORCA's | 13 421 / 13 109 | $-2.6\times10^{-5}$ |
| $10^{-4}$ | PySCF, several runs | 65 216 to 69 729 / 62 477 | $-1.4$ to $2.1\times10^{-4}$ |
| $10^{-4}$ | ORCA's | 68 288 / 62 477 | $-1.1\times10^{-5}$ |

Repeated runs of the same input differ because the eigensolver picks the
orientation. $E+E_2$ varied by 0.2 mEh at $10^{-3}$ where $E$ varied by
2.5 mEh. In ORCA's orbitals the difference falls to 26 and 11 µEh.

**CASSCF.** N2 at 1.4 Å, 6-31G, CAS(6,6): the exact, $10^{-3}$ and $10^{-4}$
energies agree with ORCA within 4 nEh, for one state and for three averaged
singlets. At $10^{-2}$ they differ by up to $9\times10^{-5}$ (one state) and by
$-4\times10^{-4}$ Eh (three states). Repeated one-state runs here differ by
$7\times10^{-5}$ Eh at this threshold.

## Limits

- Real, spin-restricted integrals and at most 62 active orbitals.
- No point-group symmetry. The first cycle searches the singles and doubles of
  one configuration, and the final roots have the symmetries found there. A
  state that is not among the lowest ones in that space can be missed. Give
  `refs` or ask for more roots in doubtful cases.
- For [FIC/SC-NEVPT2](M4_SCI_NEVPT2.md) the implementation builds the required
  strings directly. There is no generic higher-density API, selected-CI
  CASPT2 or second-order (`newton`) CASSCF. No DMRG backend.
- `max_dets` (default 5 million) stops the expansion. The energy is then still
  variational but `converged` is false.
- At finite thresholds the energy is not size consistent.
- Not tested: transition-metal systems, configurations with many open shells,
  GPU Davidson runs above 0.25 million determinants, nuclear gradients.

## Sources

- CIPSI: Huron, Malrieu, Rancurel, *J. Chem. Phys.* 58, 5745 (1973), [10.1063/1.1679199](https://doi.org/10.1063/1.1679199).
- ICE-CI: Chilkuri, Neese, *J. Comput. Chem.* 42, 982 (2021), [10.1002/jcc.26518](https://doi.org/10.1002/jcc.26518), and *J. Chem. Theory Comput.* 17, 2868 (2021), [10.1021/acs.jctc.1c00081](https://doi.org/10.1021/acs.jctc.1c00081).
- [ORCA 7.0 manual, section 3.16](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/iceci.html).

The primary papers were checked during the H02 audit. Huron et al. discuss
selection by first-order amplitudes and coherent summation over repeated
paths to a determinant (Eq. 36 and the iterative procedure). The solver here
uses energy contributions for its selection. It implements Slater–Condon
matrix elements and the PySCF solver interface.
