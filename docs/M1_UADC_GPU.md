# Spin-resolved GPU UHF-ADC(2) (G12)

`electrolites.adc_gpu.UADC` takes a converged PySCF or GPU4PySCF molecular
UHF calculation. It computes ionization (IP), electron attachment (EA) or
spin-conserving electronic excitation (EE) energies. The tensor equations
use the PySCF 2.13 unrestricted intermediate-state representation (ISR).
For the restricted implementation see [RADC](M1_ADC_PROPERTIES_ECD.md).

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
  counts per root. IP and EA report the spin of the removed or attached
  electron in `spin_channels`. This determines the change in $M_s$.
  Total spin can be contaminated. There is no charged-state $S^2$ routine.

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
The calculations here use conventional four-center integrals.

- `uadc_gpu` loads the installed [PySCF ADC](https://pyscf.org/user/adc.html)
  amplitude and sigma routines through the same private array adapter as
  `RADC`. PySCF module globals remain unchanged. `fastmp2` performs the
  four MO transformations using GPU4PySCF integrals. The spin labels of
  each final pair are explicit. Full EE moments additionally require
  two antisymmetrized same-spin virtual pair matrices and one mixed-spin
  matrix. The approximate or energy-only IP calculation skips the
  three-virtual blocks.
- The compressed spin-orbital basis is orthonormal. IP uses $1h,2h1p$,
  EA uses $1p,2p1h$ and EE uses $1h1p,2h2p$. Like-spin pairs use
  strict lower triangles. For IP and EA, the ordered blocks are
  `a, b, aaa, bab, aba, bbb`. The alpha sector uses `a, aaa, bab`
  and the beta sector uses `b, aba, bbb`. EE mixes both spin-conserving
  singles and all three compatible doubles blocks.
- A real symmetric block Davidson iteration keeps the basis, residuals
  and projected eigensolve on the GPU. IP and EA solve both sectors,
  check all candidate roots and then merge by energy. A failed high Ritz
  value could hide a lower root, so any candidate block failure aborts
  the solve. User guesses augment the ordinary lowest-diagonal vectors.
  They do not select targeted high states. Degenerate states within a
  sector may rotate and the sign of any isolated eigenvector is arbitrary.
- CPU work includes reading SCF metadata, AO overlap and electric dipole
  integrals, scheduling contractions and returning results. There is no
  CPU ADC or host-integral fallback. An unsupported angular momentum,
  a forced `FASTMP2_HOST` setting or an integral block too large for
  the device raises an exception. Memory use is in-core and full EE
  properties require fourth-power virtual storage.
- Scope is real, occupied-first, canonical molecular UHF with an active
  occupied and virtual space and a positive gap in each spin. The orbital
  metric is checked. The converged canonical reference is supplied by the
  caller. ROHF, KS, density fitting, CVS, spin-flip, ADC(2)-x and ADC(3)
  are outside this implementation.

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
The GPU builds explicit four-index blocks from the outset.

| Sector | Native CPU | Dense dimension | Dense three lowest energies (Eh) | Maximum GPU energy difference (Eh) |
|---|---|---:|---|---:|
| IP | `ValueError` | 88 | 0.31596923, 0.36920765, 0.39811457 | 1.2e−14 |
| EA | `ValueError` | 60 | 0.27367528, 0.69664686, 0.73998646 | 2.4e−14 |
| EE | `ValueError` | 104 | 0.06257372, 0.40974022, 0.58862077 | 1.1e−13 |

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
| ADC eigenvector component | 6.7e−10 |
| Transition tensor component | 6.6e−10 |
| Pole or oscillator strength | 7.2e−12 |
| GPU residual norm, independently re-evaluated on CPU (Eh) | 9.5e−10 |
| Reference AO density component | 1.7e−13 |
| State AO density component | 1.5e−9 |

The 38 tests cover the controls above, approximate transition moments,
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
