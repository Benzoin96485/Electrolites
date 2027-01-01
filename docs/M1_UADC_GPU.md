# Spin-resolved GPU UHF-ADC(2) (G12)

`electrolites.adc_gpu.UADC` takes a converged PySCF or GPU4PySCF molecular
UHF calculation. It computes ionization (IP), electron attachment (EA) or
spin-conserving electronic excitation (EE) energies. The tensor equations
use the PySCF 2.13 unrestricted intermediate-state representation (ISR).
For the restricted implementation see [RADC](M1_ADC_PROPERTIES_ECD.md).
For [spin-resolved populations](M3_UADC_POPULATION.md) use a completed
solve with full transition moments. The analysis includes EE natural
transition orbitals and distinguishes IP/EA pole weights from density changes.
For [relaxed densities, static dipoles and nuclear gradients](M3_UADC_GRAD.md)
an energy-only solve suffices.

## Example

```python
from pyscf import gto, scf
from electrolites.adc_gpu import UADC

mol = gto.M(atom="N 0 0 0; H 0 .76 -.5; H .1 -.8 -.45",
            spin=1, basis="sto-3g", verbose=0)
mf = scf.UHF(mol).run(conv_tol=1e-12)
a = UADC(mf, method_type="ip", frozen=1, compute_properties=True)
e, vectors, strength, (xa, xb) = a.kernel(nroots=3)
dyson_a, dyson_b = a.compute_dyson_mo()
ground_a, ground_b = a.make_ref_rdm1(ao_repr=True)
state_a, state_b = a.make_rdm1(ao_repr=True)
print(e, a.spin_channels, a.residual, a.reference_s2)

b = UADC(mf, method_type="ee", frozen=1, compute_properties=True)
omega, vectors, f, (ta, tb) = b.kernel(nroots=3)
ao_ta, ao_tb = b.transition_density(ao_repr=True)
s2, (na, nb) = b.get_spin_square()
```

The return values are NumPy arrays. Each column of `vectors` is one
unit-norm root. The `t1` and `t2` amplitudes stay on the GPU.
The MP2 correction is `a.e_corr` in hartree and the reference energy
is `a.scf_energy + a.e_corr`. Add the reported energy to this reference
for the state energy in each sector. In particular, the EA sign here
is the attachment energy $E(N+1)-E(N)$.

| Type | Energy (Eh) | Strength | Active MO tensor for spin $s$ |
|---|---|---|---|
| `ip` | $E(N-1)-E(N)$ | Pole strength | Dyson amplitudes `(nmo_s, nroots)` |
| `ea` | $E(N+1)-E(N)$ | Pole strength | Dyson amplitudes `(nmo_s, nroots)` |
| `ee` | $E_k(N)-E_0(N)$ | Length-gauge oscillator strength | Transition density `(nroots, nmo_s, nmo_s)` |

- `compute_properties=False` is the default. Strengths and tensors then
  return as `None`. With properties enabled the full second-order moments
  are the default. `approx_trans_moments=True` omits second-order ground
  amplitudes from the transition moments. This choice leaves the ADC
  energy problem unchanged. The state densities and EE spin diagnostic
  require full moments.
- `frozen=1` freezes the first occupied MO of each spin. A two-element
  selection can specify different counts or zero-based MO index lists
  per spin, including virtuals. For example `frozen=([0], [0, 1, 6])`
  is valid for the geometry above. `get_frozen_mask()` returns two active
  masks. Construct a new solver to change the selection.
- `make_ref_rdm1` returns one matrix per spin. `make_rdm1` and
  `transition_density` include a leading root axis. They restore the
  original MO ordering by default, inserting unit occupations on frozen
  occupied orbitals for state densities and zeros for transition densities.
  `with_frozen=False` restricts the result to the active MO space.
  `ao_repr=True` applies the corresponding spin MO coefficients.
  The state densities are unrelaxed.
- `reference_s2` is the UHF determinant value, including the frozen core.
  `get_spin_square()` for EE returns the ADC expectation and two electron
  counts per root. [Spin-square matrices](M3_UADC_SPIN.md) also
  resolve mixtures inside a complete neutral multiplet.
  IP and EA report the spin of the removed or attached
  electron in `spin_channels`. This determines the change in $M_s$.
  For [IP, EA and CVS-IP spin matrices](M3_UADC_ION_SPIN.md) pass the
  result of `adc_charged.solve` to `uadc_spin.analyze`.

## Equations and backend

[Banerjee and Sokolov, Eqs. (15)–(17) and (50)](https://arxiv.org/abs/2012.06714)
give the charged eigenproblem, spectroscopic amplitudes and the restricted
spin factor. For a normalized unrestricted root $Y_k$ the amplitude is
$X_k=T Y_k$ and $P_k=\sum_{s,p}|X^s_{pk}|^2$. Each spin partner
contributes separately. In the closed-shell limit the two partners together
recover the factor of two in the restricted pole strength.

For EE, [Stahl and Sokolov, Eqs. (6)–(7), (11)–(13)](https://arxiv.org/abs/2403.06241)
give the transition moment and excited-state operator conventions. The
leading singles occupy the occupied-row, virtual-column block. In the
length gauge,

```math
\mu_{kq}=\sum_{s,p,r}(-r_q)^s_{pr} X^s_{kpr},\qquad
f_k=\frac23\omega_k\sum_{q=x,y,z}|\mu_{kq}|^2.
```

The two spin contributions are **added before squaring**. The EE spin
expectation uses the density contractions and the overlap of opposite-spin
orbitals in Eq. (11). The charged state one-particle densities follow the
effective-operator construction of [Stahl, Banerjee and Sokolov,
Eqs. (17)–(20)](https://arxiv.org/abs/2204.13164).
The cited articles motivate the definitions and spin diagnostics.
The calculations below use the default conventional four-center integrals.
Use `a.density_fit("cc-pvdz-ri")` before `a.kernel(...)` for
[fitted correlation integrals](M1_ADC_DF.md), independently of
the SCF treatment of J and K.

- `uadc_gpu` loads the installed [PySCF ADC](https://pyscf.org/user/adc.html)
  amplitude and sigma routines through the same private array adapter as
  `RADC`. PySCF module globals remain unchanged. `fastmp2` performs the
  four MO transformations using GPU4PySCF integrals. The spin labels of
  each final pair are explicit. Full EE moments use
  [AO exchange](M1_ADC_EXCHANGE.md) with two antisymmetric same-spin
  blocks and one rectangular mixed-spin block. The approximate or energy-only IP calculation skips the
  three-virtual blocks.
- The compressed spin-orbital basis is orthonormal. IP uses $1h,2h1p$,
  EA uses $1p,2p1h$ and EE uses $1h1p,2h2p$. Like-spin pairs use
  strict lower triangles. For IP and EA, the ordered blocks are
  `a, b, aaa, bab, aba, bbb`. The alpha sector uses `a, aaa, bab`
  and the beta sector uses `b, aba, bbb`. EE mixes both spin-conserving
  singles and all three compatible doubles blocks.
- Each block of at most 512 configurations uses direct GPU diagonalization.
  Larger blocks use symmetric Davidson on the GPU. IP and EA solve both
  spin sectors, check all candidate roots and then merge by energy. A
  failed high Ritz value could hide a lower root, so any candidate block
  failure aborts the solve. User guesses augment the iterative space.
  The direct solve is independent of the guesses. Both paths return
  exactly `nroots` even at a degenerate cutoff. The basis inside such a
  group is arbitrary, as is the sign of any isolated eigenvector.
- CPU work includes reading SCF metadata, AO overlap and electric dipole
  integrals, scheduling contractions and returning results. There is no
  CPU ADC or host-integral fallback. An unsupported angular momentum,
  a forced `FASTMP2_HOST` setting or an integral block too large for
  the device raises an exception. Memory use is in-core. Full EE
  properties with conventional integrals require fourth-power virtual
  storage. The fitted implementation contracts the ladder in slabs.
- Scope is real, occupied-first, canonical molecular UHF or DF-UHF with an active
  occupied and virtual space and a positive gap in each spin. The orbital
  metric is checked. The converged canonical reference is supplied by the
  caller. ROHF, KS, spin-flip, ADC(2)-x and ADC(3)
  are outside this implementation. For a selected core-ionization edge use
  [CVS-IP-UADC(2)](M1_UADC_CVS.md).

[ORCA 7, section 5.5.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
describes a closed-shell ADC2 implementation and an EOM-like transition
moment prescription. This open-shell ISR work extends the supported
reference space. No unrestricted ORCA numerical equivalence is claimed.

## PySCF 2.13.0 packed-axis ambiguity

The example above uses NH₂ in Å with `spin=1` in STO-3G. Freezing
one core orbital per spin leaves $(o_\alpha,o_\beta)=(4,3)$ and
$(v_\alpha,v_\beta)=(2,3)$. In the in-core
[UADC transformation](https://github.com/pyscf/pyscf/blob/v2.13.0/pyscf/adc/uadc_ao2mo.py#L68)
the `OVvv` block has a beta occupied index, a beta virtual index and
a packed alpha virtual pair. Its **last** axis has length
$v_\alpha(v_\alpha+1)/2=3$. Here the first axis also has length 3.

The [unpack helper](https://github.com/pyscf/pyscf/blob/v2.13.0/pyscf/adc/radc_ao2mo.py#L278-L301)
checks whether the first axis is triangular before trying the final axis.
For this `(3,3,3)` block it thus produces `(2,2,3,3)`. The required shape
is `(3,3,2,2)`. The [second-order singles contraction](https://github.com/pyscf/pyscf/blob/v2.13.0/pyscf/adc/uadc_amplitudes.py#L205-L206)
`kdac,ikcd->ia` then fails against the `(4,3,2,3)` mixed-spin doubles.
The unrestricted [copy of the unpack helper](https://github.com/pyscf/pyscf/blob/v2.13.0/pyscf/adc/uadc_ao2mo.py#L486-L509)
has the same branch order. This finding concerns the specific
three-index layout with two indistinguishable axis lengths.

`python -m benchmarks.uadc --axis-only` prints all three exceptions
on CPU followed by the corrected dense controls. With full moments,
each unmodified PySCF 2.13.0 kernel raised `ValueError` with the message
`operands could not be broadcast together with remapped shapes`. The
last-pair expansion agreed with a fresh `int2e` AO tensor contracted
against four MO coefficient matrices within $10^{-15}$ Eh across runs
($6.19\times10^{-16}$ Eh in the CPU-only reproduction).
The GPU uses explicit final pairs, including in the occupied slices
of the fitted implementation.

| Sector | Native CPU | Dense dimension | Dense three lowest energies (Eh) | Maximum GPU energy difference (Eh) |
|---|---|---:|---|---:|
| IP | `ValueError` | 88 | 0.31596923, 0.36920765, 0.39811457 | 1.0e−14 |
| EA | `ValueError` | 60 | 0.27367528, 0.69664686, 0.73998646 | 2.4e−14 |
| EE | `ValueError` | 104 | 0.06257372, 0.40974022, 0.58862077 | 1.2e−13 |

In [the benchmark](../benchmarks/uadc.py), `explicit` checks all four
packed triangles against independent AO contractions. Private copies of
the CPU equations accept these four-index blocks directly and keep the
original ISR vector packing. Applying the CPU sigma operator to every
unit vector gives a matrix whose symmetry and diagonal are checked before
dense diagonalization. This independently checks the integral layouts
and eigensolver. The underlying ADC equations are shared with PySCF.

## Independent two-orbital check

For H₂ at 0.74 Å in STO-3G the gerade ground determinant and the doubly
excited determinant form a two-dimensional even-parity space. Denote
the occupied orbital by $i$ and the virtual orbital by $a$. With
$\Delta=\epsilon_a-\epsilon_i$, $J=(ii|aa)$ and $K=(ia|ia)$,
expansion through second order gives

```math
t=-K/(2\Delta),\qquad
t^{(2)}=-[(ii|ii)+(aa|aa)-4J+2K]t/(2\Delta),\qquad
N=1-t^2/2,\qquad E_\mathrm{MP2}=t K .
```

The odd single excitations do not mix with the even double excitation.
The tests build all quantities directly from RHF orbitals and AO integrals
without a CPU ADC routine.

| Control | Analytic expression | Result |
|---|---|---:|
| IP, each spin | $-\epsilon_i-tK$ | 0.59169193 Eh |
| EA, each spin | $\epsilon_a-tK$ | 0.68428157 Eh |
| Pole strength per spin | $N^2$ | 0.99475041 |
| Dark EE triplet | $\omega_T=\Delta-J-tK$ | 0.59912402 Eh |
| Bright EE singlet | $\omega_S=\omega_T+2K$ | 0.96154495 Eh |
| Singlet strength | $\frac43\omega_S\lvert\langle i\vert\mathbf r\vert a\rangle\rvert^2(N+t+t^{(2)})^2$ | 0.89561788 |

The two transition-density entries per spin are
$X^s_{ia}=NY_s$ and $X^s_{ai}=(t+t^{(2)})Y_{\bar s}$, where $Y_s$
is the matching single-excitation coefficient. This also tests the
relative sign of the counter-rotating contribution. The EE spin
expectations are 2 and 0. A separate H₂O/STO-3G check recovers the
RADC singlet, its transition tensors and both charged spin partners.

## Reproduction and validation

From the repository root, using PySCF 2.13.0, CuPy and GPU4PySCF, run

```sh
python -m benchmarks.uadc --axis-only
python -m benchmarks.uadc
python -m pytest -q tests/test_uadc_inputs.py tests/test_uadc_gpu.py
python -u tests/test_adc_population_gpu.py sto-3g
```

The first command also runs on CPU without CUDA. The implementation
uses the UADC-EE module and internal APIs of PySCF 2.13.0. Older
PySCF builds without `uadc_ee` are unsupported. The full benchmark
uses three roots for each of IP, EA and EE on NH₂/STO-3G (all electrons
and frozen core), triplet CH₂/STO-3G (frozen core) and NH₂/cc-pVDZ
(frozen core). All frozen-core cases exclude one orbital per spin.
The largest EE problem has 6,292 configurations. Except for the
packed-axis case, the reference starts with a native PySCF CPU UADC
solve. A second CPU Davidson pass refines its eigenvectors with a
$10^{-26}$ linear-dependence cutoff and a $10^{-10}$ residual target.
The benchmark re-applies the same CPU sigma operator to verify the
refined solutions and the GPU outputs. Each GPU eigenvector is aligned
to its CPU partner with one sign shared by both spin transition tensors.

On a Perlmutter A100 the 36 roots gave the following upper bounds,
rounded up across the cases. The GPU residual target was $10^{-9}$ Eh.

| Quantity | Maximum absolute difference or norm |
|---|---:|
| MP2 correlation (Eh) | 6.1e−14 |
| Root energy (Eh) | 5.4e−13 |
| ADC eigenvector component | 9.9e−10 |
| Transition tensor component | 9.8e−10 |
| Pole or oscillator strength | 6.0e−12 |
| GPU residual norm, independently re-evaluated on CPU (Eh) | 6.4e−10 |
| Reference AO density component | 1.7e−13 |
| State AO density component | 1.4e−9 |

The tests cover the controls above, approximate transition moments,
independent MO sign changes, inversion of the spin axis, asymmetric
frozen occupied and virtual selections, malformed references and failure
paths. The device tests also use a GPU4PySCF UHF triplet while blocking
the CPU ADC solver, amplitude builder, integral transformations and
Davidson routine. The existing restricted population checks passed in
all six STO-3G cases.

- A CH₂ control overrides `mf.nelec=(5,3)` with `mol.spin=0`. The full
  occupied orbitals, including the frozen core, give the UHF spin
  expectation within $2\times10^{-12}$ of `mf.spin_square()[0]`.
  All three sectors agree with the same orbitals passed to CPU UADC
  using `mol.spin=2`. The EE spin expectation is also checked against
  the CPU result. The AO traces reproduce the actual spin counts.
- A diagonal test supplies only the five highest exact vectors as user
  guesses. A molecular test supplies the highest two exact IP roots of
  frozen-core NH₂. Both recover the requested **lowest** roots. Injected
  convergence failures, large residuals and nonfinite eigenpairs in an
  otherwise discarded charged sector all stop the calculation before
  root selection. As with any finite trial subspace, small residuals alone
  do not certify global root completeness for arbitrary systems.

## Low roots, spin channels and degeneracies

In `bfcd974` the iterative search started from unit vectors with the
lowest diagonal elements. Molecular symmetry can leave a different
invariant subspace completely unrepresented. A small residual proves
that an individual Ritz pair is accurate. It cannot detect the omitted
states. For example, the first O₂ pair below was split by a missing
partner even though the two returned vectors had CPU residuals
below $1.4\times10^{-14}$ Eh.

The following comparisons used an A100, STO-3G, molecular symmetry
enabled, `conv_tol=1e-12` for SCF and default UADC tolerances. The table
shows the last requested energy (Eh). The dense CPU control computes
every column of the action, including all doubles. NH and O₂ are
triplets. The closed shells use restricted orbitals converted to UHF.

| Molecule (Å) | Frozen per spin | Sector | Requested | `bfcd974` | CPU and corrected GPU |
|---|---:|---|---:|---:|---:|
| NH 1.02 | 1 | EE | 3 | 0.55819850 | 0.54824375 |
| O₂ 1.21 | 2 | EE | 2 | 0.22741477 | 0.22304347 |
| N₂ 1.10 | 2 | EE | 3 | 0.38636802 | 0.32642967 |
| N₂ 1.10 | 2 | IP | 3 | 0.61872990 | 0.59345592 |
| CO 1.13 | 2 | EE | 3 | 0.33604197 | 0.33036308 |

The direct algorithm uses the perturbation order of each block.
In [Banerjee and Sokolov, Eqs. (7) and (9)](https://arxiv.org/pdf/2012.06714#page=3)
both charged doubles operators are first order. At second order the
effective Hamiltonian connecting them is therefore zeroth order.
[Stahl and Sokolov, Fig. 2](https://arxiv.org/pdf/2403.06241#page=4)
gives the corresponding EE truncation. In canonical UHF orbitals
the doubles block is diagonal in all three sectors,

```math
M = \begin{pmatrix} A & B^{\mathsf{T}}\\ B & D\end{pmatrix},
\qquad D=\mathrm{diag}(d_\mathrm{doubles}).
```

Applying the sigma operator to each single-excitation unit vector
produces all of $A$ and $B$. The GPU solves this full matrix and
checks the selected eigenvectors against the original sigma operator,
including its upper coupling block. The 512 cutoff applies per spin
sector in IP and EA and to the full EE block. A real double-precision
matrix at this cutoff occupies 2 MiB. This construction depends on the
ADC(2) truncation and canonical orbitals. The `max_cycle` and `max_space`
settings control the iterative solver only.

Larger blocks start from low diagonal entries globally and separately
within every spin and excitation rank. A local, reproducible CuPy random
generator adds independent mixtures $p$ of the remaining configurations.
The initial basis also includes the independent parts of
$(M-\mathrm{diag}(M))p$. Subtracting the diagonal exposes couplings in
otherwise disconnected sectors even when all the low coordinate guesses
are exact eigenvectors. A 600-dimensional control has diagonal entries
from 0.3 to 0.5 and two couplings of 0.4 between the last four entries.
The previous iteration returned 0.30000000 and 0.30033389 with zero
residuals. The new iteration recovers 0.09916524 and 0.09983302.
This improves the search for low states in large blocks. A finite
iterative starting space still provides no general completeness proof.

Run the two sweeps separately to check the default choice and to force
Davidson on the same small systems.

```sh
python -m benchmarks.uadc_roots
python -m benchmarks.uadc_roots --iterative
```

Each sweep compares the five rows above plus Li EA and all-electron
N₂ EE (609 configurations) against full CPU actions. Each case runs with
the original MO order and with independent permutations within the
active occupied and virtual spaces. The root counts are 1, 2, 3, 4, 5,
6, 8, 9, 10 and 12. The benchmark projects each returned vector onto
its entire reference eigenspace, grouping energies within $10^{-8}$ Eh.
The same overlap matrix rotates both spin transition tensors. Summed
intensities are compared for each complete group. A partially requested
degeneracy is checked by subspace membership and the rotated tensors.

The A100 sweeps used the default residual target of $10^{-7}$ Eh.
Each included 140 solves with 840 requested eigenpairs across the
different counts. The values below are upper bounds on the maxima.
The default column includes Davidson for the all-electron N₂ EE case.

| Metric | Default | Forced Davidson |
|---|---:|---:|
| Energy error (Eh) | 1.06e−13 | 1.07e−13 |
| CPU residual norm (Eh) | 9.77e−8 | 9.77e−8 |
| Norm outside the reference eigenspace | 3.60e−7 | 4.22e−7 |
| Error in the eigenvector Gram matrix | 3.11e−15 | 3.78e−15 |
| Rotated transition tensor error | 2.11e−7 | 2.35e−7 |
| Error in complete-group strength sums | 1.11e−13 | 5.13e−9 |

The 54-test run also checked three independent sets of occupied and
virtual $\pi$ rotations for each spin of all-electron N₂. The three
lowest energies were invariant within $10^{-10}$ Eh. For the first
degenerate pair the sum of outer products of the spin AO transition
tensors was invariant within $2\times10^{-8}$ per element.
