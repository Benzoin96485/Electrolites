# D04 · Frequency-dependent MP2 dipole polarizability

`electrolites.mp2_dynamic` evaluates the undamped, length-gauge electronic
dipole polarizability of density-fitted MP2 at an RHF or UHF reference.
Both the orbitals and doubles respond to the field. Use this model away
from resonances. Its pole structure can produce large, unphysical peaks
even with well-converged linear equations.

## Use

```python
from pyscf import gto, scf
from electrolites import mp2_dynamic, mp2_polar

mol = gto.M(atom="O 0 0 0; H .14 .72 .59; H -.15 -.65 .53", basis="def2-svp")
mf = scf.RHF(mol).run(conv_tol=1.e-11, conv_tol_grad=1.e-8)
opts = dict(auxbasis="def2-svp-ri", frozen=1)
a = mp2_dynamic.polarizability(mf, [0., .08, .08j], **opts)
print(a["isotropic"])   # 4.52361086, 4.59075161, 4.46061945
print(a["corr_polarizability"][1])
b = mp2_polar.polarizability(mf, freq=.08, **opts)
old = mp2_polar.polarizability(mf, **opts)
```

The two entry points with `freq` use the same dynamic implementation
for an HF reference. A KS reference with explicit spin weights or
a completed `DoubleHybrid` selects the
[adiabatic double-hybrid response](M3_DH_DYNAMIC.md) through `mp2_polar`.
Omitting `freq` on `mp2_polar` keeps the
[existing static code](M3_MP2_POLARIZABILITY.md). `mp2_dynamic` defaults
to zero and evaluates its own zero-frequency limit. Frequencies are real
or purely imaginary photon energies in hartree. Signs are equivalent for
these real, time-even perturbations. A scalar selects one 3 × 3 Cartesian
tensor. A nonempty vector adds a leading frequency axis in input order.
The tensors are in atomic units. All returned arrays reside on the host.

- `polarizability` is the sum of `scf_polarizability` (TDHF) and
  `corr_polarizability`. `isotropic` is one third of its trace. `frequency`
  preserves the input signs. `fixed_amplitude` and `amplitude_response`
  partition the correlation term in the orbital gauge below.
- `orbital_residual` and `amplitude_residual` are maximum absolute residuals
  for each frequency. `residual` also includes the shared static Z-vector.
  `backend` identifies the CPU or GPU path.
- `e_tot`, `e_corr`, `dipole`, `scf_dipole`, `corr_dipole` and `corr_dm`
  describe the unperturbed state. Spin-resolved UHF correlation densities
  have an extra leading spin index. Frequencies share the same orbitals,
  RI fit, amplitudes, Z-vector and relaxed density.
- `frozen` counts the lowest occupied orbitals per spin or specifies
  zero-based occupied indices, including separate lists for UHF. `c_os` and
  `c_ss` default to 1. The spin weights on the quadratic correlation
  functional are constant during differentiation. `auxbasis` selects the
  MP2 fit independently of any SCF fit.

Use a converged, real, canonical molecular RHF or UHF in vacuum with
integral occupations and positive occupied–virtual gaps. All-electron
and [scalar-ECP valence calculations](M3_MP2_ECP_DYNAMIC.md) are supported.
A completed GPU4PySCF `DFMP2` or `DFUMP2` can supply the reference and
all MP2 settings together. For a GPU reference use `.to_gpu()` on the HF
object. The SCF kernel can use exact or fitted integrals. The correlation
part always uses an RI fit. The `mp2_dynamic` entry point accepts only
HF references. ROHF, frozen virtuals, damping, magnetic and nuclear
response are outside this implementation.

## Definition and source

The primary source checked in full is O. Christiansen, P. Jørgensen and
C. Hättig, [Int. J. Quantum Chem. 68, 1–52 (1998)](https://doi.org/10.1002/%28SICI%291097-461X%281998%2968%3A1%3C1%3A%3AAID-QUA1%3E3.0.CO%3B2-Z),
Eq. (5.88) on p. 48 and the discussion on p. 49. The time-dependent MP2
Lagrangian includes the orbital equations, left and right doubles and the
commutator of the moving-frame Fock operator with the doubles. The last
term differentiates the amplitudes in time. The article explains why
dropping that derivative changes the response and why a relaxed MP2
response can have second-order poles at HF excitation energies.

The earlier [Hättig and Heß author abstract](https://frankfurt.theochem.rub.de/~christof.haettig/webpage/articles/abstracts/tdmp2.html)
also specifies a two-field derivative with the finite-field MP2 static
limit. We used Eq. (5.88) for the working model. The RI contraction,
separate spin scalings, frozen-space convention and the real two-channel
implementation below are our derivation. We make no claim of matching
every earlier method called TD-MP2.

### Orbital equations and moving basis

Use the one-electron perturbation $+r_x F_x e^{-izt}$ and a second one
$+r_y F_y e^{+izt}$. Then $\alpha_{xy}$ is minus the mixed derivative of
the time-averaged quasienergy. Start on the real axis and analytically
continue the equations to $z=i\omega$. Write $z=a\omega$ with $\omega>0$,
$a=1$ or $i$ and $\sigma=a^2$. The harmonic rotation matrices in $U=e^X$
are $X^\pm=E\pm aO$, with $E^T=-E$ and $O^T=O$. The orbitals are $C U$.
Transposes in the continued equations are algebraic, without complex
conjugation of $z$.

In the occupied–virtual space, the even and odd amplitudes $u=E_{vo}$ and
$v=O_{vo}$ solve

```math
(A+B)u-\sigma\omega v=-r_{vo}, \qquad (A-B)v-\omega u=0.
```

$A,B$ are the full spin-conserving TDHF matrices. The odd density requires
the nonsymmetric exchange response even with a real electric perturbation.
The solver uses the same AO response kernel as the reference. For
$N$ equal to the diagonal occupation matrix in each spin block, define

```math
\begin{aligned}
h^\pm &= r + G[[X^\pm,N]],\\
\mathcal F &= U^{-1} F U-iU^{-1}\dot U,\\
\mathcal F^\pm &= h^\pm+[\epsilon,X^\pm]\mp z X^\pm .
\end{aligned}
```

Here $G$ maps density changes to the HF potential, and $\epsilon$ is the
unperturbed diagonal Fock matrix. We set rotations within each active
occupied, frozen occupied and virtual space to zero. To decouple frozen
$f$ from active occupied $i$ in the moving frame we require
$\mathcal F^\pm_{fi}=0$, hence

```math
 X^\pm_{fi} = -h^\pm_{fi}/(\epsilon_f-\epsilon_i\mp z).
```

This choice follows the corresponding periodic HF subspace and reduces
to canonical frozen-core differentiation at zero frequency.

### Doubles and mixed derivative

Each right integral has occupied kets and virtual bras,
$K_R=(ai|bj)=\sum_P B_{ia}^P B_{jb}^P$, where the first-order RI factors
come from the virtual–occupied block of $U^{-1}B^P U$. The left integral
uses the reversed bra and ket. Its derivative at one harmonic equals the
right derivative at the opposite harmonic. In particular, the odd part
of the virtual contribution changes sign. Use the full Fock blocks in

```math
(\widehat\Delta t)_{iajb} =
\sum_k \mathcal F_{ki}t_{kajb} + \sum_l \mathcal F_{lj}t_{ialb}
-\sum_c \mathcal F_{ac}t_{icjb} - \sum_d \mathcal F_{bd}t_{iajd}.
```

At zero field $\Delta=\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b<0$
and $t=K/\Delta$. The commutator in Eq. (5.88) gives
$(\widehat\Delta+i\partial_t)t=K_R$. Differentiating it yields

```math
\begin{aligned}
 W^\pm &= K_R^\pm-\widehat\Delta^\pm t = W_e\pm a W_o,\\
 (\Delta\pm z)t^\pm &= W^\pm,\\
 t_e &= (\Delta W_e-\sigma\omega W_o)/(\Delta^2-\sigma\omega^2),\\
 t_o &= (\Delta W_o-\omega W_e)/(\Delta^2-\sigma\omega^2).
\end{aligned}
```

The optimizing first-order left and right amplitudes produce the following
quasienergy derivative. The tilde denotes the spin-weighted direct and
exchange combination from the [static equations](M3_MP2_POLARIZABILITY.md#equations).

```math
 Q^{xy}_{\rm amp}
 =2\big(\langle\widetilde t_{e,x},W_{e,y}\rangle
 +\sigma\langle\widetilde t_{o,x},W_{o,y}\rangle\big).
```

The remaining terms are evaluated at fixed amplitudes. They comprise
the mixed derivatives of $K_L$ and $K_R$ contracted with equilibrium
amplitudes, including products of the two differentiated RI factors,
plus $\operatorname{Tr}(P\mathcal F^{xy})$ with the static relaxed
correlation density $P$. In both integral vertices the mixed mode is
$(-,+)$. The mixed orbital term uses the following products of first
derivatives, with $C^\pm=[\epsilon,X^\pm]\mp zX^\pm$ here denoting
the moving-frame correction.

```math
\begin{aligned}
 D^{xy}&=\tfrac12([X_x^-,[X_y^+,N]]+[X_y^+,[X_x^-,N]]),\\
 \mathcal F^{xy}&=G[D^{xy}]+[h_x^-,X_y^+]+[h_y^+,X_x^-]\\
 &\quad+\tfrac12([C_x^-,X_y^+]+[C_y^+,X_x^-]).
\end{aligned}
```

The static Z-vector enforces stationarity against the zero-frequency
mixed orbital relaxation. This eliminates any need for second-order
orbitals. Setting $\omega=0$ leaves the original static first-order
equations, including the usual relaxed density. No division by $\omega$
is used.

## Numerical limits

For at most 48 spin-conserving occupied–virtual pairs on the CPU or 256
on the GPU the solver builds both TDHF blocks from batches of AO
responses. It reuses the even block for the unperturbed Z-vector and
checks the singular values of each actual shifted system. The device
cutoff amortizes overhead from repeated small direct JK evaluations.
Larger systems use a matrix-free
Krylov solve with the unscaled equations checked afterwards. A residual
failure can retry the explicit solver for up to 384 pairs. Neither a
bare HF orbital gap nor a preconditioner singularity changes the
requested frequency.

- The dense solver rejects a smallest singular value below $10^{-9}$ Eh.
  A matrix-free residual is no certificate of spectral separation. For
  example, a dark pole could have no overlap with the electric source.
  Verify the excitation spectrum separately near a transition.
- The frozen–active separation at zero field must be at least $10^{-3}$
  Eh. The code also checks real frequencies against those separations and
  against bare doubles excitation energies to $10^{-9}$ Eh. Repeated
  same-spin hole or particle indices vanish by antisymmetry and have no
  corresponding pole.
- A narrow numerical exclusion does not make the model reliable close to
  a pole. A converged HF determinant should also be tested for stability
  when low excitation energies or symmetry breaking matter. This routine
  does not enforce stability.
- Memory includes the equilibrium doubles for each spin pair, the RI
  factors and six first-order RI blocks per spin at nonzero frequency.
  The derivative doubles are batched by the first hole and discarded by
  frequency. The AO field integrals and small returned quantities are
  host-side. A GPU calculation retains the RI, response kernel, TDHF
  solves, densities and doubles contractions on device.

### Pole check

For the NH₂ doublet geometry below in STO-3G, explicit eigenvalues of
$(A-B)(A+B)$ from PySCF `TDHF.get_ab` give a first spin-conserving
excitation $p=0.08379121952$ Eh. For frozen-core MP2 let $H$ and $C$
be the HF and correlation parts of $\alpha_{xx}$. Independent samples
on both sides of this pole give the following results.

| $\delta$ (Eh) | $\delta[H(p-\delta)-H(p+\delta)]/2$ | $\delta^2[C(p-\delta)+C(p+\delta)]/2$ |
|---:|---:|---:|
| 0.0001 | 0.086296592 | −0.000020983457 |
| 0.00005 | 0.086296570 | −0.000020983413 |
| 0.000025 | 0.086296565 | −0.000020983402 |
| 0.0000125 | 0.086296564 | −0.000020983399 |

The nonzero limiting even coefficient is evidence of a second-order
HF pole in the correlation term, as predicted on p. 49. Excitation
energies and oscillator strengths should not be inferred from these
peaks. The periodic reference below fails its density criterion at
0.084 Eh for this NH₂ example at a field coefficient of 0.003 a.u.
This point is only 0.000209 Eh from the pole. At 0.000046875 a.u.
and half that step the extrapolated correlation response differs from
the analytic value of −8.157674 a.u. by about 0.00003 a.u. Smaller
steps eventually amplify numerical noise. The off-resonance validation
uses 0.063 Eh in this case.

### Degenerate orbitals

For Ne/def2-SVP the active occupied p shell, the virtual p shell and
the virtual d shell were rotated independently with three sets of random
orthogonal matrices. Frozen-core SCS-MP2 with the weights below at
$z=0,0.083,0.159i$ Eh retained the same polarizability within 7.8e−16 a.u.
The largest deviation from an isotropic tensor was 2.0e−16 a.u.
Freezing only one member of the occupied p shell instead triggered the
frozen–active gap guard. Rotations within a fixed subspace leave the
model well defined. The choice of a subset across that boundary needs
additional information at degeneracy.

## Independent tests

### Finite periodic fields

[The validation solver](../benchmarks/_mp2_floquet.py) starts from
conventional SCF integrals in the orbital basis. It builds the nonlinear
periodic HF problem with a field $2h\,\mathbf v\cdot\mathbf r\cos(zt)$.
For harmonics $n=-k,\ldots,k$ it diagonalizes the full extended matrix
$F_{n-m}-nz\delta_{nm}$, tracks all central states by overlap and iterates
the Fourier components of both spin densities. At imaginary frequency
this is the analytic continuation of the real-frequency matrix problem.
The complex symmetric eigenvectors use transpose normalization. There
is no periodic real-time field at imaginary frequency.

The HF quasienergy is the occupied quasiorbital sum corrected for the
mean-field double count. The correlation quasienergy is computed
independently by transforming raw three-center integrals with the
quasiorbitals, applying the inverse auxiliary metric, Fourier transforming
the resulting two-electron vertices and contracting each harmonic with
its denominator $\Delta_{\rm quasi}+nz$. Both spins are explicit even
for RHF. Direct and exchange energies have separate spin weights.
No differentiated orbitals or amplitudes from the production calculation
enter this benchmark.

The directional derivative is
$[Q(0)-(Q(h)+Q(-h))/2]/h^2$. This normalization accounts for the two
field harmonics. The benchmark also computes the result at $h/2$ and the
Richardson extrapolation $(4A_{h/2}-A_h)/3$. The table uses the three
coordinate directions and three normalized pair sums to reconstruct the
full tensor. All entries are maximum absolute errors versus the analytic
result in a.u., with frozen core, $c_{\rm os}=1.12$, $c_{\rm ss}=0.92$
and def2-SVP/C for the RI fit.

| STO-3G | $z$ (Eh) | $k$ | $h$ | HF extrapolated | Correlation at $h$ | At $h/2$ | Extrapolated |
|---|---:|---:|---:|---:|---:|---:|---:|
| H₂O | 0.084 | 4 | 0.003 | 8.13e−8 | 4.49e−6 | 1.12e−6 | 1.64e−9 |
| H₂O | 0.128i | 4 | 0.003 | 6.49e−8 | 4.34e−6 | 1.08e−6 | 2.06e−9 |
| NH₂ | 0.063 | 4 | 0.003 | 1.03e−5 | 1.63e−4 | 4.21e−5 | 1.90e−6 |
| NH₂ | 0.063 | 5 | 0.0015 | 7.05e−7 | 4.21e−5 | 1.06e−5 | 1.15e−7 |
| NH₂ | 0.128i | 4 | 0.003 | 4.93e−8 | 2.35e−6 | 5.89e−7 | 2.62e−9 |
| NH₂ | 0.128i | 5 | 0.0015 | 1.52e−7 | 5.87e−7 | 1.46e−7 | 2.89e−9 |

For H₂O/6-31G in the normalized direction $(0.21,0.57,-0.44)$ with
$k=4$ and $h=0.003$, the analytic correlation terms are 0.18354578
at 0.084 Eh and 0.15175727 at 0.128i Eh. Extrapolated absolute errors
were 6.2e−9 and 2.6e−8 a.u. The finite Fourier cutoff and field step
matter. At 0.084 Eh with only two harmonics on either side the
correlation error was about 4.9e−4 a.u.

### Weak interaction limit against full CI

A second independent check uses HeH⁺ (singlet) and HeH (doublet) at
He $(0,0,0)$ and H $(0.13,0.17,0.87)$ Å in 6-31G. Use the same
def2-SVP/C fit for the HF and correlation interactions. In the
zero-field spin-orbital basis form the family

```math
 H(\lambda)=\sum_s F_s +\lambda\left(V-\sum_s G_s[D_0]\right).
```

The counterterm keeps the HF determinant and Fock matrices unchanged.
The benchmark constructs the exact fixed-$M_S$ Hamiltonian and dipole
matrices using determinant excitation links. For each $\lambda$ it
diagonalizes the full Hamiltonian and evaluates the exact spectral sum.
It subtracts an independently constructed TDHF response with kernels
scaled by $\lambda$. The leading remaining coefficient is quadratic in
$\lambda$. In the MP2 expression the two interaction vertices already
carry $\lambda^2$, so this coefficient uses the **zero** orbital kernel
with the full RI vertices. This tests the second-order coefficient,
without assuming that MP2 equals full CI at physical interaction strength.

| Maximum absolute error over all tensor elements and $z=0,0.08,0.2i$ Eh | $\lvert\lambda\rvert=0.01$ | $\lvert\lambda\rvert=0.005$ | Extrapolated |
|---|---:|---:|---:|
| HeH⁺ | 4.74e−6 | 1.18e−6 | 2.85e−10 |
| HeH | 1.28e−6 | 3.20e−7 | 4.73e−11 |

### ORCA 7.0.0 controls and static limit

The [ORCA 7 manual, §5.21.3](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/electric.html#dynamic-electrical-properties)
describes `Freq_r` and `Freq_i`. The
[archived controls](../benchmarks/data/mp2_dynamic_orca7.json) use
def2-SVP, conventional HF, def2-SVP/C for MP2, frozen core and the relaxed
MP2 density. Each geometry is in Å, with O or N at the origin and H atoms
at $(0.14,0.72,0.59)$ and $(-0.15,-0.65,0.53)$. NH₂ is a doublet.

| Maximum absolute tensor difference (a.u.) | H₂O | NH₂ |
|---|---:|---:|
| Static HF | 6.59e−8 | 2.17e−7 |
| HF at 0.08 Eh | 6.83e−8 | 1.05e−5 |
| HF at 0.08i Eh | 6.46e−8 | 1.16e−7 |
| Static relaxed RI-MP2 | 4.09e−7 | 9.22e−7 |
| Dynamic MP2 at zero against the previous static code | 1.78e−15 | 4.00e−15 |

The largest discrepancy is in NH₂ HF near the first TDHF pole
(0.08338843 Eh for def2-SVP). For example $\alpha_{xx}$ at 0.08 Eh
is 28.464303509 a.u. in ORCA and 28.464292995 here. These data do not
isolate a program error. All four dynamic RI-MP2 attempts for these
inputs stop during ORCA 7.0.0 input checking with the message
`The requested analytical MP2 frequency-dependent polarizabilities are not available`.
The nonzero-frequency correlation tests above therefore use
independent finite periodic fields and the exact weak-coupling limit.

### CPU and A100

Both the explicit solver and the iterative solver were tested for
the two def2-SVP references above with conventional HF. With the same
CPU orbitals, options and three frequencies, the explicit path solves
the static Z equation and all three TDHF problems from a single pair of
response blocks. Its maximum differences from a matrix-free CPU run
were 7.81e−12 a.u. and 3.85e−10 a.u. on the CPU for H₂O and NH₂.

| System | CPU, Krylov (s) | CPU, explicit (s) | A100, Krylov (s) | A100, explicit (s) |
|---|---:|---:|---:|---:|
| H₂O | 0.116 | 0.062 | 29.76 | 6.19 |
| NH₂ | 0.330 | 0.189 | 102.94 | 6.07 |

These are example wall times for the response, excluding SCF,
with one CPU thread for the CPU solve and two host threads on an
A100-SXM4 40 GB node. The software was PySCF 2.13.0, GPU4PySCF 1.8.1
and CuPy 14.0.1. Timings depend on initialization and kernel
caches. CPU evaluation is faster for both small examples. Replacing
the conventional HF integrals by a separate def2-universal-JKFIT SCF
fit gave GPU times of 0.98 s and 1.15 s respectively. That fit changes
the Hamiltonian, for instance the isotropic NH₂ value at 0.08 Eh from
30.54016 to 30.52307 a.u. The largest host–device tensor difference
using the same fit and orbitals was 2.74e−10 a.u. for the two molecules.

A repeat with `--solvers --gpu` on a second A100 in one process took
33.93 s and 4.30 s for H₂O, 112.13 s and 6.03 s for NH₂, in Krylov
then explicit order. There were zero dense calls for the iterative runs.
The explicit runs made four solves each, one for the Z-vector and three
for dipole response. The maximum tensor difference from the iterative
CPU reference was 4.31e−10 a.u. over these four calculations.

Starting the HF calculation independently on the GPU in 6-31G gave
maximum tensor differences of 4.08e−8 a.u. (H₂O) and 1.65e−7 a.u.
(NH₂) from CPU calculations, using $z=0,0.041,0.137i$ Eh and the same
frozen-core SCS weights as the periodic tests. The GPU SCF convergence
targets were 1e−11 Eh and 1e−8 on the orbital gradient. With the
common tightly converged CPU orbitals, the GPU correlation part agreed
with the independent directional periodic STO-3G results to 4.72e−9
a.u. over both systems and both nonzero frequencies.

## Reproduction

Use a checkout with PySCF and, for device runs, GPU4PySCF and CuPy.
For these very small examples a low BLAS thread count helps.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_mp2_dynamic.py tests/test_mp2_polar.py
python -m benchmarks.mp2_dynamic
python -m benchmarks.mp2_dynamic --gpu
python -m benchmarks.mp2_dynamic --exact
python -m benchmarks.mp2_dynamic --exact --gpu
python -m benchmarks.mp2_dynamic --poles
python -m benchmarks.mp2_dynamic --poles --basis def2-svp
python -m benchmarks.mp2_dynamic --periodic --tensor
python -m benchmarks.mp2_dynamic --periodic --tensor --spin 1 --step .0015 --k 5
python -m benchmarks.mp2_dynamic --periodic --spin 0 --basis 6-31g
python -m benchmarks.mp2_dynamic --periodic --spin 1 --real .084 --step .000046875
python -m benchmarks.mp2_dynamic --solvers
python -m benchmarks.mp2_dynamic --solvers --gpu
```

The default compares the supplied control data. `--periodic` and `--exact`
build independent numerical references on the CPU. With `--gpu` their
analytic side runs on the GPU. `--solvers` compares the two small-system
solver choices in isolation. The benchmark temporarily overrides only the
size test in its own process.

To regenerate the ORCA 7.0.0 controls, write the twelve inputs with
`python -m benchmarks.mp2_dynamic --decks DIR`. In each subdirectory
run ORCA on `calc.inp` with stdout and stderr in `calc.out`. Four runs
are expected to fail as described above. Extract using
`python -m benchmarks.mp2_dynamic --extract DIR --data new.json` and
compare using `python -m benchmarks.mp2_dynamic --data new.json`. The
extractor checks the version, input, SCF or relaxed MP2 level and
frequency. A different result for a refused input requires checking the
version and method before updating the reference.
