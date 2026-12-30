# Iterative CCSDTQ for molecular RHF, UHF and high-spin ROHF

[E03](Electrolites_Next_Development_Plan.md) adds
[CCSDTQ](../electrolites/ccsdtq.py) alongside
[the iterative triples models](M5_CC_TRIPLES.md). [The determinant triples solver](M5_PROJECTED_TRIPLES.md)
uses the same projection and iteration infrastructure. It solves for every
independent single, double, triple and quadruple amplitude in the chosen
spin and orbital space. The same projected equations run on CPU and one
CUDA GPU. PySCF supplies molecular integrals and reference orbitals. The
CC equations and iterative solver are native.

## Running an energy

Install the `selected-ci` extra for Numba. The CUDA iteration also needs
CuPy. GPU4PySCF is optional when the supplied SCF reference is on the CPU.

```python
from pyscf import gto, scf
from electrolites.ccsdtq import CCSDTQ

mol = gto.M(atom="N 0 0 0; H .03 1.5 -1.22; H .08 -1.52 -1.21",
            unit="Bohr", basis="6-31g", spin=1)
mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
q = CCSDTQ(mf, frozen=1)          # device="cuda" also accepts CPU orbitals
print(q.estimate())
q.conv_tol = 1e-12
q.conv_tol_residual = 1e-10
q.run()
if not q.converged:
    raise RuntimeError(q.history[-1])
print(q.e_corr, q.e_tot, q.residual_norm)
print(q.block(2, 2).shape)        # two alpha and two beta substitutions
```

This example has seven correlated electrons. The expected energy is
−55.63404160853 Eh. Replacing `scf.UHF` by `scf.ROHF` changes the
reference and the frozen core. The ROHF result is −55.63402999469 Eh.

- `device='auto'` follows the SCF object. `'cpu'` and `'cuda'` select the
  correlation solver independently. `.build()` prepares integrals and
  one-spin connection tables. `.run(initial=t)` builds them if needed.
- `frozen=None` includes all electrons. An integer freezes that many
  lowest-index occupied orbitals of each spin. RHF and UHF accept lists of
  excluded MO indices, including virtual orbitals. UHF also accepts an
  alpha and a beta list, which can leave different active dimensions.
  High-spin ROHF freezes a common number of doubly occupied orbitals.
  The two arrays in `active_indices` map occupied-first active indices
  to the original MO indices.
- `auxbasis=None` means conventional two-electron integrals.
  `'auto'` requests PySCF's MP2 fitting basis. A named fitting basis or
  a PySCF basis dictionary can be specified. The reference energy and
  Fock operator come from the supplied SCF object in every case.
  `coupling` scales the normal-ordered two-electron term at fixed Fock
  matrix. The physical value is one.
- `.kernel(initial=t)` returns `(e_corr, amplitudes)` for the last
  evaluated iterate, including on reaching `max_cycle`. Check
  `converged` before using its energy. A restart requires exactly the
  same orbital phases, ordering and active space. Use `.residual(t)`
  to obtain the energy and unpreconditioned residual at any packed
  amplitude vector. `.jacobian_action(x, t)` differentiates both with
  respect to the amplitudes along `x`. Both routines default to the
  last solution or zero amplitudes before the first run.
- The references must have real orbitals, integer occupations and a
  positive active occupied–virtual gap of at least $10^{-6}$ Eh in each
  excitable spin. The orthonormality tolerance is $10^{-8}$.
  RHF and UHF require $\max |F_{ov}| \leq 10^{-6}$ Eh. High-spin ROHF
  requires a common-orbital stationarity residual below the same
  tolerance. The open-shell equations preserve $M_S$. They do not
  constrain the correlated state to a fixed total spin.
- The current scope is ground-state energies. There is no nuclear
  gradient, Lambda equation, excited-state solver, periodic or solvent
  treatment here. The single-reference solution can become ill
  conditioned or approach a different root in a small-gap system.

## Equations

Write $H_N=H-E_\mathrm{HF}$ with nuclear repulsion included in both
energies. Normal order with respect to the reference determinant $|0\rangle$.
An amplitude is defined by $T|0\rangle=\sum_D t_D |D\rangle$, where
$T=T_1+T_2+T_3+T_4$. Each excitation operator $X_D$ has the phase
$X_D|0\rangle=|D\rangle$. The determinant convention orders all alpha
creations and then all beta creations, in increasing orbital index for
each spin. The packed array omits the reference. Blocks run by increasing
total excitation rank, then by decreasing alpha excitation rank, with
beta varying fastest. `strings(spin, rank)` lists the integer occupation
masks in increasing order within that spin rank. Bit zero names the
first active orbital. `block(ka, kb)` views the corresponding matrix
of amplitudes on the host.

The [one-spin tables](../electrolites/_ccsdtq_space.py) factor the
Hamiltonian as

$$
H_N = H_N^\alpha \otimes I + I \otimes H_N^\beta
 + \sum_{pqrs} (pq|rs)_{\alpha\beta}
    E^\alpha_{pq}\otimes E^\beta_{rs},
\qquad E^\sigma_{pq}=a^\dagger_{p\sigma}a_{q\sigma}
              -\delta_{pq} n^0_{p\sigma}.
$$

Each same-spin operator contains the full spin Fock matrix and its
normal-ordered same-spin interaction. For example, with
$\Delta n_p=n_p-n_p^0$ the diagonal is
$\sum_p F_{pp}\Delta n_p+
\sum_{p>q}[(pp|qq)-(pq|qp)]\Delta n_p\Delta n_q$.
The coefficient of a single substitution $i\to a$ before its fermion
phase is $F_{ai}+\sum_p[(ai|pp)-(ap|pi)]\Delta n_p$.
The opposite-spin term uses normal-ordered one-body links on each
side. A closed-shell reference shares its two immutable sets of
one-spin data. The unrestricted solver retains the actual two spin
Focks for high-spin ROHF, including their occupied–virtual blocks.
The common spatial orbitals are used directly. Occupied–occupied and
virtual–virtual Fock elements also enter the equations, making separate
semicanonical rotations unnecessary.

Let $C=\exp(T)$, $C_0=1$, and give every $T_r$ a formal factor $z^r$.
Pure excitation operators commute. Differentiating with respect to $z$
and equating coefficients yields

$$
 C_d=\frac1d\sum_{r=1}^{\min(d,4)} r T_r C_{d-r}.
$$

The [projection](../electrolites/_ccsdtq_ops.py) builds these coefficients
through rank six, takes $Y=H_N C|0\rangle$ through rank four, and solves
$C F=Y$ by ascending rank,

$$
 F_0=Y_0,\qquad F_d=Y_d-\sum_{r=1}^{d} C_r F_{d-r},\quad d=1,\ldots,4.
$$

Thus $F=e^{-T}H_Ne^T|0\rangle$ on the projected rows. $F_0$ gives the
correlation energy and $F_{1:4}=0$ are the amplitude equations. The
two-body Hamiltonian can lower the excitation rank by at most two,
while multiplication by any positive-rank excitation raises it. This
proves sufficiency of the rank-six cutoff. Disconnected products in
$C_5$ and $C_6$ generally affect the answer. The H₈ regression
independently cuts the ket at ranks four, five and six to check this
boundary. No independent $T_5$ or $T_6$ is optimized.

## Iteration and resources

The [solver](../electrolites/_ccsdtq_solve.py) uses orbital-gap
preconditioning and DIIS with normalized error vectors. `level_shift`
adds that energy per substitution to the denominator. `damping`
multiplies the update. The respective defaults are 0 and 1.
`diis_space` defaults to 8. Values 0 or 1 select Jacobi steps.
The convergence test requires both an absolute energy change below
`conv_tol` (default $10^{-11}$ Eh) and a Euclidean norm of all packed
residuals below `conv_tol_residual` (default $10^{-9}$ Eh).
`max_cycle` defaults to 80 evaluations. `history` records the energy,
residual norm and update at each outer cycle.

After `newton_after` updates (default 25), right-preconditioned GMRES
with `newton_space` vectors (default 12) computes a Newton step. The
Jacobian action for an excitation direction $X$ follows directly from
the commuting excitation operators,

$$
 \mathrm d F[X]=C^{-1} H_N X C|0\rangle-XF .
$$

The Newton line search reduces the step until the residual norm drops
and falls back to a fresh preconditioned update if necessary.
`newton_after=0` starts with Newton, and `None` disables the switch.
The derivative tests at arbitrary amplitudes use a symmetric five-point
formula at unit spacing. It is exact in exact arithmetic since a
two-body connected similarity transform has degree at most four in $T$.

For $o_\sigma$ occupied and $v_\sigma$ virtual orbitals of one spin,
let $s_\sigma(k)=\binom{o_\sigma}{k}\binom{v_\sigma}{k}$.
The number of spin products at rank $d$ is
$N_d=\sum_k s_\alpha(k)s_\beta(d-k)$. Amplitudes occupy
$\sum_{d=1}^4 N_d$ doubles. One ket occupies
$\sum_{d=0}^6 N_d$ doubles. Only one-spin connections are tabulated.
In a fixed spin row the same-spin Hamiltonian has
$1+ov+\binom o2\binom v2$ links and the normal-ordered one-body
operator has $ov+2k$ links. The mixed product is evaluated on demand.
This direct implementation can scale as $O(o^6v^6)$ when occupied
and virtual counts grow together. It targets compact orbital spaces.
The fitting option still constructs active four-index integrals.

`estimate()` computes exact dimensions before integral transformation and
gives approximate additional storage in decimal MB. It includes the
integrals, links, trial vectors, DIIS, a Krylov basis and two kets for
the derivative. The active masks allow up to 62 orbitals per spin.
The packed ket and each one-spin link count must fit signed 32-bit
indices. The unallocated full CI dimension may exceed that limit.
The solver checks `max_memory` (from the SCF object) against host
process use, and the GPU estimate against 90% of available device
memory including reusable allocations in the default CuPy pool.
Runtime, JIT workspaces, fragmentation and allocator caches can
increase process memory above the predicted array storage.

Integral transformation and one-spin table generation take place on
the host. Numba kernels parallelize larger CPU blocks using the PySCF
thread count. Grouping the beta connections by excitation rank moves
the rank-dependent offsets outside the innermost CPU loops.
The [CUDA kernels](../electrolites/_ccsdtq_cuda.py)
assign one warp to each output determinant and gather the contributions
in double precision. The links, amplitudes, kets, residuals and update
vectors remain on device throughout iteration. Only convergence
scalars and small DIIS and Krylov systems cross to the host during
the solve. The final packed amplitudes are returned to the host.

## Independent determinant checks

The [validation program](../benchmarks/ccsdtq_reference.py) constructs
the active Hamiltonian from the bare core operator, the potential of the
frozen density, and uncompressed AO integrals. PySCF's unrestricted FCI
contraction acts on the entire fixed-spin sector. Independently,
products of signed single substitutions from `pyscf.fci.cistring` build
the full excitation operator. For up to 10,000 determinants, SciPy
`expm_multiply` applies the resulting sparse matrix twice. For larger
cases, $T=\sum_i A_i\otimes B_i$ is kept in factored form and the finite
Taylor series in powers of $T$ is summed on the complete CI space.
A separate H₈ control compares these two routes. This program needs no
native CCSDTQ links or rank recurrence for the check.

The following runs used PySCF 2.13.0 and conventional integrals. Q denotes
CCSDTQ and all energies and norms use Eh. The projected column is the
norm of the energy discrepancy together with the independently evaluated
residual through quadruples. The last column is the norm of the omitted
higher-rank rows of $e^{-T}H_N e^T|0\rangle$. FCI uses the same frozen
orbitals and is checked with an explicit eigenvector defect below
$10^{-9}$ Eh. One 1s pair is frozen on each B, C, N or O atom
except where marked all-electron.

| System | Basis | Reference | E(Q) | Q − FCI | Projected | Above Q |
|---|---|---|---:|---:|---:|---:|
| H₄ | STO-3G | RHF | −2.213094283567 | +1.8e−15 | 4.9e−16 | 0 |
| H₆ | STO-3G | RHF | −3.305866492971 | +1.3712e−8 | 3.1e−15 | 3.138e−5 |
| H₆⁺ | STO-3G | UHF | −2.875609443791 | +4.3623e−9 | 7.3e−16 | 3.062e−5 |
| H₆⁺ | STO-3G | ROHF | −2.875609448194 | −4.0711e−11 | 2.1e−15 | 2.860e−5 |
| NH₂ | STO-3G | UHF | −54.883229272429 | +2.2464e−8 | 6.2e−15 | 9.713e−5 |
| NH₂ all-electron | STO-3G | UHF | −54.883334684695 | +2.2265e−8 | 1.1e−14 | 9.859e−5 |
| CH₂ triplet | STO-3G | UHF | −38.472112793965 | +7.1e−15 | 1.3e−15 | 0 |
| H₂O | STO-3G | RHF | −75.013688350957 | −2.8e−14 | 6.3e−15 | 0 |
| H₈ | STO-3G | RHF | −4.411884666773 | +4.6872e−8 | 1.8e−15 | 6.692e−5 |
| H₆ | 6-31G | RHF | −3.373844414528 | +2.2463e−8 | 3.4e−15 | 2.816e−4 |
| NH₂ | 6-31G | UHF | −55.634041608533 | +6.3155e−6 | 1.1e−14 | 2.664e−3 |
| NH₂ | 6-31G | ROHF | −55.634029994691 | +6.2889e−6 | 7.4e−15 | 2.669e−3 |
| H₂O | 6-31G | RHF | −76.120159421193 | +1.1645e−5 | 1.0e−14 | 3.732e−3 |

**Why compare to both projected equations and FCI?** If the active
space permits at most four substitutions, Q contains every excitation
rank. This happens for H₄ and for STO-3G water, which has only two
virtual orbitals of each spin. A four-electron BH/cc-pVDZ frozen-core
control with 23,409 determinants also agrees with CASCI within
$9\times10^{-13}$ Eh. The higher-rank rows are appreciable on the
larger examples. In H₂O/6-31G there are 55,324 amplitudes, 208,765
ket entries and 245,025 full CI determinants. Its Q energy lies
11.65 µEh above FCI. The sign can change since the CC energy is
nonvariational. For H₆⁺ on ROHF the small negative energy difference is
accompanied by a higher-rank norm above $10^{-5}$ Eh.

The random-amplitude control adds Gaussian noise (standard deviation
0.008) to every converged amplitude and tests the correlation energy
and each residual component. Maximum errors were below $10^{-14}$ Eh
across the conventional checks. For ROHF NH₂/6-31G the maximum
occupied–virtual element in each spin Fock is 0.02263 Eh. Individual
spin singles are therefore materially tested.

For density fitting, the independent program obtains the full AO ERIs
from PySCF `df.DF.get_eri`. It subtracts the active density's fitted
Coulomb and exchange potential from the supplied Fock and sets the
scalar to recover the SCF expectation. The eight STO-3G RHF/UHF
`auto` checks and four ROHF `cc-pvdz-ri` checks gave projected defects
below $3\times10^{-14}$ Eh and arbitrary-amplitude errors below
$10^{-14}$ Eh. Tests also use a different JK fitting basis in the SCF.
The choice of correlation fit affects the Hamiltonian. On an A100 with
GPU4PySCF 1.8.1, moving from conventional to `auto` integrals changed
the NH₂ and H₂O cc-pVDZ energies by −109 and −140 µEh, respectively.

**Perturbation order.** For H₆/STO-3G define the diagonal Fock gaps
$\Delta$ and write $V=H_N-\Delta$. The validation program expands in
powers of $\lambda$ for $\Delta+\lambda V$. With
$C^{[0]}=|0\rangle$, intermediate normalization fixes
$E^{[n]}=\langle0|V C^{[n-1]}\rangle$. The coefficient of a nonreference
determinant $D$ before cluster truncation follows from

$$
 \Delta_D C_D^{[n]} =
 -\langle D|V C^{[n-1]}\rangle
 +\sum_{k=1}^{n-1} E^{[k]} C_D^{[n-k]} .
$$

For order-limited CC, subtract the known disconnected terms
$\sum_{k=1}^{n-1}(k/n) T^{[k]} C^{[n-k]}$, discard connected
coefficients above the chosen rank and add the disconnected terms
back. Repeating through eighth order gives the following first
differences. Independently solving the nonlinear equations at finite
coupling checks the same trend. The physical solver retains the tiny
off-diagonal Fock terms left by numerical SCF convergence.

| Difference | First nonzero order | Coefficient (Eh) | At λ = 1 | At λ = 0.5 | At λ = 0.25 |
|---|---:|---:|---:|---:|---:|
| CCSDT − Q | 5 | +5.59640e−6 | +6.50027e−6 | +2.61682e−7 | +6.78811e−9 |
| Q − FCI | 7 | +4.89665e−9 | +1.37118e−8 | +9.18e−11 | +4.7e−13 |

**Independent restricted solver.** PySCF's compressed `rccsdtq` was
compared on H₄, H₆, H₈ and H₂O in STO-3G and on H₆ and H₂O in
6-31G. Its uncompressed `rccsdtq_highm` was checked on the four STO-3G
systems. The largest energy difference was $4.85\times10^{-12}$ Eh.
Other checks include two H₄ units 1500 Bohr apart, separate orbital
rotations within each active occupied and virtual subspace, unequal
alpha and beta frozen masks, a fully spin-polarized four-electron
system, and restart from a deliberately stopped solver.

## Capacity measurements

The [size benchmark](../benchmarks/ccsdtq_scale.py) reports each stage
after a separate H₄ warm-up. These runs used CPU Hartree–Fock orbitals,
a single A100 for the CC iteration, four host threads, conventional
integrals and the frozen-core convention above. Energies and residuals
use Eh. The stopping tolerances were $10^{-12}$ Eh for the energy change
and $10^{-10}$ Eh for the residual. The times exclude SCF and include
explicit GPU synchronization. The memory column counts peak **live**
allocations in an isolated CuPy pool during build and solve. Pool
reservation, CUDA context, other libraries and host use are separate.
For N₂/cc-pVDZ the pool reserved 9.68 GB at the end of the run.

| System | Basis | Reference | Amplitudes | Ket entries | Full CI dimension | Build s | Solve s | Cycles | Live MB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| H₈ | STO-3G | RHF | 3,354 | 4,867 | 4,900 | 0.003 | 0.040 | 22 | 0.82 |
| NH₂ | 6-31G | UHF | 36,449 | 103,020 | 108,900 | 0.010 | 0.052 | 26 | 9.9 |
| H₂O | 6-31G | RHF | 55,324 | 208,765 | 245,025 | 0.007 | 0.046 | 21 | 13.9 |
| BH | cc-pVDZ | RHF | 23,408 | 23,409 | 23,409 | 0.004 | 0.027 | 23 | 5.9 |
| N₂ | 6-31G | RHF | 555,335 | 7,141,080 | 19,079,424 | 0.17 | 2.11 | 28 | 245 |
| NH₂ | cc-pVDZ | UHF | 1,024,084 | 11,263,565 | 15,682,205 | 0.70 | 4.09 | 28 | 503 |
| NH₂ | cc-pVDZ | ROHF | 1,024,084 | 11,263,565 | 15,682,205 | 0.83 | 4.09 | 28 | 503 |
| H₂O | cc-pVDZ | RHF | 1,821,264 | 33,340,897 | 78,411,025 | 0.53 | 4.99 | 23 | 745 |
| H₂O | cc-pVDZ | UHF from RHF | 1,821,264 | 33,340,897 | 78,411,025 | 1.04 | 4.98 | 23 | 871 |
| N₂⁺ | cc-pVDZ | UHF | 5,127,749 | 180,475,636 | 983,411,000 | 10.24 | 64.96 | 28 | 5,379 |
| N₂⁺ | cc-pVDZ | ROHF | 5,127,749 | 180,475,636 | 983,411,000 | 10.39 | 64.92 | 28 | 5,379 |
| N₂ | cc-pVDZ | RHF | 7,745,885 | 376,779,124 | 4,327,008,400 | 8.34 | 133.61 | 28 | 8,699 |

The following larger examples establish capacity and residual convergence.
There is no independent CCSDTQ or FCI reference for these large runs.
N₂ and N₂⁺ use a bond length of 2.07 Bohr, with ten and nine active
electrons, respectively. The reported $\langle S^2\rangle$ belongs to
the HF determinant. UHF and ROHF can differ in both their occupied
space and their frozen orbitals.

| System | Basis | Reference | HF $\langle S^2\rangle$ | E(Q) | Residual norm |
|---|---|---|---:|---:|---:|
| N₂ | 6-31G | RHF | 0 | −109.102252333510 | 1.4e−16 |
| NH₂ | cc-pVDZ | UHF | 0.757882 | −55.733257849324 | 2.6e−16 |
| NH₂ | cc-pVDZ | ROHF | 0.750000 | −55.733231737595 | 2.4e−16 |
| H₂O | cc-pVDZ | RHF | 0 | −76.241725123549 | 3.1e−11 |
| N₂⁺ | cc-pVDZ | UHF | 0.765317 | −108.722554319013 | 6.4e−16 |
| N₂⁺ | cc-pVDZ | ROHF | 0.750000 | −108.722509320937 | 6.3e−16 |
| N₂ | cc-pVDZ | RHF | 0 | −109.276483869322 | 2.1e−16 |

For cc-pVDZ water the two closed-shell calculations with identical
RHF orbitals agreed within $3\times10^{-14}$ Eh. On H₈, both 6-31G
hydrides, BH, NH₂ and both water references in cc-pVDZ, switching
from PySCF to GPU4PySCF for HF changed the total CCSDTQ energies by
at most $1.30\times10^{-10}$ Eh. For ROHF H₆⁺, NH₂ and triplet CH₂ in
STO-3G, using GPU4PySCF orbitals and CUDA iteration instead of PySCF
orbitals and CPU iteration changed the results by at most
$1.8\times10^{-11}$ Eh.

The shared CPU node gave iteration times of 0.14, 4.48 and 5.22 s for
H₈/STO-3G, NH₂/6-31G and H₂O/6-31G with six threads. In cc-pVDZ,
six CPU threads took 602 s for UHF NH₂ and 688 s for RHF water.
The last two energies agreed with the A100 results within
$8\times10^{-14}$ Eh. Timing depends on node load and parallelism.

## ORCA 7 controls

The [comparison driver](../benchmarks/ccsdtq_orca.py) emits Bohr
geometries and explicit `NewGTO` entries for the PySCF exponents and
contractions. All energy controls use ORCA 7.0.0 UHF AUTOCI, full
canonical orbital spaces, `NoRI`, `NoCOSX`, `NoSym`, `NoAutoStart` and a
single process. The [control data](../benchmarks/data/ccsdtq_orca7.json)
record active spaces, HF and CC energies, final orbital gradients, CC
energy changes, maximum residuals and residual thresholds. The reader
requires normal termination, SCF and CC convergence,
matching spin windows and consistency between printed HF, correlation and
total energies. It checks the last reported maximum residual against
`STol`. This quantity differs from our Euclidean residual norm. The
inputs also request `ETol 1e-12`. The AUTOCI convergence summary only
lists the maximum residual tolerance. For example, H₆/STO-3G CCSDTQ
reported convergence with a maximum residual of $7.81050\times10^{-11}$
and an energy change of $7.85111\times10^{-11}$ Eh. In 18 of 22 runs
the final absolute energy change exceeded `ETol`. The comparison uses
the actual printed convergence results.

The SCF program sometimes accepts two consecutive small energy changes
while its printed last orbital gradient or density change is still
above the corresponding requested tolerance. The comparisons therefore
report differences in the HF reference separately.

The ORCA 7.0 manual, section 3.13, table 3.57 (printed page 426),
lists an energy for UHF CCSDTQ. The RHF rows stop at CCSDT. A separate
`RHF AUTOCI-CCSDTQ` probe on H₆/STO-3G reached AUTOCI and reported
`CalcIntProxy.cpp` line 309, indicating unimplemented sigma equations.
The shell returned status zero without normal ORCA termination. The
driver offers `--probe-rhf` for this case. The closed-shell external
controls use UHF, and the native RHF implementation also has separate
restricted PySCF checks above.

All 22 jobs terminated normally. Twenty-one jobs used `STol 1e-10`.
For NH₂/6-31G CCSDTQ we used `STol 1e-8` after studying the strict
run below. It stopped at cycle 32 with a maximum residual of
$5.11738\times10^{-9}$ and an energy change of
$1.65853\times10^{-10}$ Eh. At every one of these 32 iterations, the
printed correlation energy, energy change and maximum residual
matched the corresponding numbers from the strict run.

Here $\delta$ denotes Electrolites minus ORCA. T and Q denote full
iterative CCSDT and CCSDTQ. The reference column specifies the
Electrolites HF calculation. `--increments` evaluates T with
[IterativeCC](../electrolites/cc_triples.py) on the same CPU reference
orbitals as Q. The two correlation energies each subtract their own
HF result. The increment column is in µEh. All other columns use Eh.

| System | Basis | Reference | ORCA E(Q) | δE(Q) | δE_corr(Q) | ORCA Q − T (µEh) | δ(Q − T) |
|---|---|---|---:|---:|---:|---:|---:|
| H₄ | STO-3G | RHF | −2.213094283563 | −4.15e−12 | −1.71e−12 | +0.724 | +3.37e−12 |
| H₆ | STO-3G | RHF | −3.305866492962 | −9.76e−12 | −6.51e−12 | −6.500 | +1.67e−12 |
| H₆⁺ | STO-3G | UHF | −2.875609443792 | +8.09e−13 | +3.57e−12 | +2.137 | −4.69e−11 |
| NH₂ | STO-3G | UHF | −54.883229272349 | −7.98e−11 | +4.97e−14 | −12.443 | −1.13e−11 |
| CH₂ triplet | STO-3G | UHF | −38.472112793908 | −5.70e−11 | −3.30e−12 | −9.495 | −6.07e−12 |
| H₂O | STO-3G | RHF | −75.013688350850 | −1.07e−10 | −2.26e−12 | −24.541 | −8.51e−12 |
| NH₂ all-electron | STO-3G | UHF | −54.883334684615 | −7.83e−11 | +1.51e−12 | −12.414 | −1.71e−12 |
| H₈ | STO-3G | RHF | −4.411884666767 | −6.04e−12 | −1.85e−12 | −11.833 | +2.93e−12 |
| H₆ | 6-31G | RHF | −3.373844414537 | +7.33e−12 | +8.66e−12 | −12.480 | +9.20e−12 |
| NH₂ | 6-31G | UHF | −55.634041608413 | −1.19e−10 | −4.25e−11 | −202.697 | −4.22e−11 |
| H₂O | 6-31G | RHF | −76.120159421087 | −1.06e−10 | −3.13e−13 | −434.806 | −4.92e−12 |

The largest absolute difference in total CCSDT energy was
$1.01\times10^{-10}$ Eh. The Q − T increment agreed within
$4.70\times10^{-11}$ Eh. Both signs of this increment occur in the
controls. A higher excitation rank need not lower the energy.

We also repeated all eleven Q calculations using UHF for every spin
multiplicity, then repeated both sets on an A100 with CPU reference
orbitals. Across the 44 comparisons, the largest absolute differences
were $1.06\times10^{-10}$ Eh in HF, $1.19\times10^{-10}$ Eh in total Q,
and $4.25\times10^{-11}$ Eh in the Q correlation energy. For water
in 6-31G the HF difference accounts for nearly the entire difference
in total energy.

### An ORCA 7.0.0 convergence diagnostic

The strict NH₂/6-31G input uses `STol 1e-10` and the default DIIS
depth of five. Its maximum residual reached $2.89705\times10^{-9}$
at cycle 40 and later increased to $2.11838\times10^{-4}$ at cycle
82. We stopped this run there. Even at cycle 82 the printed change
in energy was only $2.51\times10^{-11}$ Eh. An additional run with
`MaxDIIS 8` also showed excursions, from $9.08\times10^{-8}$ at
cycle 18 to $7.74\times10^{-6}$ at cycle 25 and
$3.41\times10^{-9}$ at cycle 26. Water with the default DIIS
depth exhibited a smaller transient spike and reached
$8.29407\times10^{-11}$ at cycle 43.

The [read-only diagnostic](../benchmarks/ccsdtq_orca_residuals.py)
uses numerical files generated by the calculation. The
[archived measurements](../benchmarks/data/ccsdtq_orca7_residuals.json)
contain both strict inputs, dimensions, denominator checks, ten individual
residual records and selected iterations. Each `trace` entry gives the
printed correlation energy, energy change and maximum residual in that
order. No raw working files are needed to inspect the evidence.

1. **Spin assignment and layout.** In these runs the numerical
   triples and quadruples records group occupied combinations into
   rows, with one dense array of virtual slots per row. The diagnostic
   checks the record lengths, dimensions and number of rows. It
   verifies every inverse denominator against the printed orbital
   energies, $1/D=\sum_a\epsilon_a-\sum_i\epsilon_i+0.2$ Eh.
   The largest discrepancies were $2.67\times10^{-6}$ Eh for NH₂
   and $3.33\times10^{-6}$ Eh for water, within the rounding of the
   six-decimal energies. In NH₂ the two virtual dimensions are eight
   and nine. With the same mixed-spin axis labels and Fortran
   flattening instead of C flattening the error is 1.66–3.45 Eh.
2. **Meaning of block 29.** NH₂ has four active alpha and three
   active beta electrons. Only four alpha substitutions can produce
   one occupied row and four virtual dimensions of eight. On this
   $8^4$ block, switching between C and Fortran flattening reverses
   the tuple. Both conventions give the same repeated indices.
   In water the two spin spaces have equal dimensions and energies,
   so the denominator check alone cannot assign the absolute spin
   label. The single-row quadruple block still contains one spin
   only. A repeated virtual in this block gives a zero operator
   because $(a_p^\dagger)^2=0$.
3. **Connection to the stopping criterion.** Each saved `SDIIS` slot
   was associated with an iteration by its cyclic position *and* a
   match to `MaxResidual` at printed precision. For the ten records
   all maxima occurred at repeated virtual indices of block 29.
   We also applied the same-spin permutation projector
   $\mathcal A_k=(1/k!)\sum_\pi\mathrm{sgn}(\pi)P_\pi$
   separately to the alpha and beta virtual slots and measured the
   largest component over the inspected triple and quadruple blocks.
   The independently tested projector gives the corresponding minors
   divided by $4!$ for products of four vectors.

| System | Cycle | Maximum in numerical file | Zero-based virtual tuple | Maximum after projection |
|---|---:|---:|---|---:|
| NH₂ | 68 | 8.7387588e−6 | (0, 0, 2, 0) | 1.9244e−9 |
| NH₂ | 69 | 3.7053859e−6 | (0, 0, 0, 0) | 7.7433e−10 |
| NH₂ | 72 | 1.6354992e−6 | (0, 0, 1, 0) | 6.7874e−10 |
| H₂O | 38 | 1.2044077e−10 | (0, 0, 1, 0) | 4.6216e−12 |
| H₂O | 40 | 5.9627534e−8 | (1, 0, 1, 1) | 1.1961e−9 |
| H₂O | 42 | 2.4194936e−10 | (0, 0, 1, 0) | 6.9418e−12 |

Thus components outside the determinant excitation space can dominate
the printed convergence metric. The amplitude data show a corresponding
loss of antisymmetry. In NH₂ at cycle 68, the largest element of the
matching `TDIIS` block 29 was $5.11\times10^{-5}$ and the maximum
change upon antisymmetrizing this block was $6.20\times10^{-7}$.
This does not identify where the
numerical drift originated or imply that a converged ORCA energy is
incorrect. The diagnostic only projects saved triples and quadruples
residuals. It cannot certify convergence of all equations. No energy
from an interrupted calculation is used as a reference.

To reproduce, generate the strict input in a new scratch directory and
run ORCA with the basename `calc`. Run the reader from the project in
a second shell while the solver is active, near the indicated cycle.
The temporary DIIS slots rotate with every update and disappear on
normal cleanup. If a slot is being written, repeat after the next
iteration. These working-file dimensions are checked at runtime and
only apply to the specified 7.0.0 examples.

```bash
work=$(mktemp -d "$TMPDIR/ccsdtq.XXXXXX")
echo "$work"
python -m benchmarks.ccsdtq_orca_residuals nh2_631g --input > "$work/calc.inp"
(cd "$work" && "$ORCA" calc.inp > calc.out 2>&1)
```

```bash
python -m benchmarks.ccsdtq_orca_residuals nh2_631g --work "$work"
```

Use the same directory path in both shells. Replace `nh2_631g` with
`water_631g` for the second control. Use `--trace` to read only the
iteration table. Pass `--max-diis 8` to both `--input` and `--trace`
to repeat the alternative convergence run. The working-file reader
applies to the five-vector case. The reported cycle sequence may
change with the numerical environment.

## Reproducing the checks

Run from a checkout with a writable scratch directory. Set `ORCA` to
the absolute path of the ORCA 7.0.0 executable for external generation.
The tests and the comparisons against the archived values run without
an ORCA installation. The ORCA generation command creates both CCSDT
and CCSDTQ inputs. Give `--scratch` a fast node-local directory because
AUTOCI creates many small temporary files. The final inputs, logs and
extracted summaries go under `--generate`.

```bash
python -m pytest -q tests/test_ccsdtq.py tests/test_ccsdtq_gpu.py

python -m benchmarks.ccsdtq_reference
python -m benchmarks.ccsdtq_reference --cases h6_631g nh2_631g water_631g
python -m benchmarks.ccsdtq_reference --rohf --cases h6_plus nh2 nh2_all ch2 nh2_631g
python -m benchmarks.ccsdtq_reference --fit auto
python -m benchmarks.ccsdtq_reference --rohf --fit cc-pvdz-ri
python -m benchmarks.ccsdtq_reference --orders

python -m benchmarks.ccsdtq_orca --increments
python -m benchmarks.ccsdtq_orca --uhf
python -m benchmarks.ccsdtq_orca --gpu
python -m benchmarks.ccsdtq_orca --gpu --uhf

runs="$TMPDIR/ccsdtq-orca7"
python -m benchmarks.ccsdtq_orca --generate "$runs" --orca "$ORCA" --scratch /dev/shm --jobs 2
python -m benchmarks.ccsdtq_orca --extract "$runs"
python -m benchmarks.ccsdtq_orca --data "$runs/ccsdtq_orca7.json" --increments
python -m benchmarks.ccsdtq_orca --probe-rhf "$runs" --orca "$ORCA" --scratch /dev/shm
```

The size benchmark emits JSON records. `--report FILE` also saves the
completed rows after each case. The largest N₂ examples require
substantially more device storage than the small checks. The PySCF
comparison is intended for the listed small systems.

```bash
python -m benchmarks.ccsdtq_scale --check-pyscf --cases h4 h6 water h8 h6_631g water_631g bh_cc
python -m benchmarks.ccsdtq_scale --cases h8 nh2_631g water_631g water_cc nh2_cc
python -m benchmarks.ccsdtq_scale --gpu --cases h8 nh2_631g water_631g bh_cc n2_631g nh2_cc water_cc water_ucc n2_cc
python -m benchmarks.ccsdtq_scale --gpu --cases n2_plus_cc
python -m benchmarks.ccsdtq_scale --gpu --rohf --cases nh2_cc n2_plus_cc
python -m benchmarks.ccsdtq_scale --gpu --gpu-hf --rohf --cases h6_plus nh2 ch2
python -m benchmarks.ccsdtq_scale --gpu --gpu-hf --cases h8 nh2_631g water_631g bh_cc nh2_cc water_cc water_ucc
python -m benchmarks.ccsdtq_scale --gpu --gpu-hf --fit auto --cases h8 nh2_631g water_631g bh_cc nh2_cc water_cc water_ucc
```
