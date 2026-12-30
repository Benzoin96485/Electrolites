# Orbital CCSD magnetic circular dichroism

`electrolites.ccsd_mcd.mcd` computes the electronic, temperature-independent
derivative of the full complex electric polarizability with respect to
a static magnetic field. It uses a converged CCSD state, fixed real HF
orbitals, a single magnetic gauge origin, the electric length gauge
and the orbital Zeeman perturbation. Both the three-index response
tensor and its analytic frequency derivative are available.

```python
import numpy as np
from pyscf import gto, scf, cc
from electrolites.ccsd_mcd import mcd

mol = gto.M(atom="H 0 0 0; F 0 0 .916808", basis="cc-pvdz")
mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
mc = cc.CCSD(mf).run(conv_tol=1e-12, conv_tol_normt=1e-10)
z = np.array([.11391, .15 + .0045563j])
r = mcd(mc, z, origin="mass", derivatives=True)
print(2*r["dalpha_dB"][0, 0, 1, 2].imag)
print(r["raw_mcd"], r["theta_mcd"], r["dtheta_domega"])
print(r["theta_mcd"]/(2*np.pi))  # normalized-line convention, both poles
print(r["residual"], r["lambda_error"])
```

## Interface and limits

- Pass `mycc` followed by `freq`, a scalar or 1D array of
  $z=\omega+i\gamma$ in Hartree. The damping half-width $\gamma$
  must be nonnegative. Use real frequencies off poles to obtain the
  dispersive response. A nonzero width is needed for absorptive spectra.
- The trailing Cartesian axes of `dalpha_dB` are measured dipole,
  driving dipole and static field, in that order. A sequence of input
  frequencies adds a leading axis. `alpha` is the physical, zero-field
  polarizability from the same first-order solutions. Outputs are
  NumPy arrays or scalars in atomic units. `derivatives=True` adds
  `d2alpha_dB_dz` and `dtheta_domega`.
- `origin="charge"` (default), `"mass"` or an explicit three-vector
  in bohr fixes the orbital angular momentum origin. Changing it in
  a finite basis can change the result. The default is the nuclear
  charge center. There are no London orbitals or basis derivatives.
- Use molecular RCCSD with real RHF orbitals. The UCCSD option
  `allow_unrestricted=True` also accepts UHF and ROHF-derived states.
  It computes the spin-conserving orbital contribution at a fixed
  $M_S$. It does not describe thermally populated magnetic sublevels,
  a Faraday C term, spin flips, SOC, field-relaxed HF orbitals,
  nonlocal potential gauge corrections, or solvent response.
  An isolated ground state is assumed. A linear solve cannot establish
  stability of the underlying determinant.
- The conventional, density-fitted, frozen and device rules follow
  [CCSD quadratic response](M6_CCSD_QUADRATIC.md). Use PySCF CCSD on the
  host, GPU4PySCF restricted CCSD, or `electrolites.dfccsd.DFCCSD`
  and `electrolites.dfuccsd.DFUCCSD` for density-fitted device runs.
  Enable `from electrolites import fastccsd` before a conventional
  frozen-core GPU calculation. AO magnetic integrals are evaluated
  on the host. The active-space transformation, Jacobian solves,
  amplitude derivatives and nonlinear contractions run on the CC
  backend. Integral preparation can also use host memory.
- The related [CC2 MCD calculation](M6_CC2_MCD.md) shares the field
  convention, origin and output handling. It solves different amplitude
  equations. The [finite-field MCD module](M3_MCD.md) handles state
  mixing, thermal populations and experimental units separately.

## Conventions and equations

Use $\epsilon_{xyz}=+1$ and the Hamiltonian derivatives $+r_i$ and
$+L_k(O)/2=-iK_k$, where
$K=(\mathbf r-\mathbf O)\times\nabla/2$. The physical electronic
moments are $-r$ and $-L/2$. Define
$$
 \chi_{ijk}=\left.\partial_{B_k}\alpha_{ij}(z)\right|_{B=0},\qquad
 C(z)=-\epsilon_{ijk}\operatorname{Re}\chi_{ijk},\qquad
 \theta_{\rm MCD}=-\omega C(z).
$$
These correspond to `dalpha_dB`, `raw_mcd` and `theta_mcd`.
In [Faber et al., JCP 153, 114105 (2020), Eqs. (43)–(45)](https://arxiv.org/pdf/2005.06190#page=10)
the CC linear response function has the opposite sign to our physical
$\alpha$. The full Levi-Civita contraction contains six ordered
Cartesian terms. No division by $2$, $\pi$ or $3$ is applied to $C$.
The quantity $\theta_{\rm MCD}$ excludes the sample length, density
and external field. Equations (2) and (50) for the normalized
resonant spectrum have a different prefactor. To compare with
[the calibrated spectra below](#faber-et-al-ccsd-spectra), divide
the full contraction and its frequency derivative by $2\pi$.
For atomic-unit conversions see
[the shared conventions](M6_CC2_MCD.md#signs-units-and-rotations).

Write $g_{ijk}$ for the [cyclic quasi-energy contraction](M6_CCSD_QUADRATIC.md)
with the field matrices $(r_i,r_j,K_k)$ at shifts $(-z,z,0)$. Stripping
the imaginary magnetic prefactor lets us keep the zero-field CCSD
Jacobian real. Restoring it and applying the time-reversal symmetrizer
gives
$$
 \chi_{ijk}=\frac{i}{2}(g_{ijk}-g_{jik}),\qquad
 \chi(-z^*)=\chi(z)^* .
$$
This projects the **tensor** before contraction. The Levi-Civita
contraction alone would already remove the symmetric part. At zero
frequency $\chi=0$ even though its first derivative can be nonzero.
For real frequencies away from poles $\chi$ is purely imaginary. A
purely imaginary frequency gives real $\chi$. Under an improper
rotation the field index has an extra determinant sign.

### Response solves and frequency derivatives

Let $A=R_T$, $B=R_{TT}$, $F=\mathcal L_{TT}$,
$G=\mathcal L_{TTT}$ for the full CCSD residual and stationary
Lagrangian. A superscript names a field derivative.
For the leg $(V_a,z_a)$ solve
$(A-z_a I)x_a=-\xi^a$. Define
$$
 Q_{bc}=B(x_b,x_c)+A^b x_c + A^c x_b,\qquad
 (A+z_a I)u_{bc}=-Q_{bc}.
$$
Since $\sum_a z_a=0$, the latter is a mixed second right amplitude
at $z_b+z_c$. We use it in every cyclic term, including the mixed
electric-electric source with the magnetic leg outside. Thus
$$
 g=G(x_a,x_b,x_c)+\sum_{\rm cyc}
 \left[ F^a(x_b,x_c)+(\eta^a+F x_a)^T u_{bc} \right].
$$
This is equivalent to
[Faber et al., Eqs. (46)–(49)](https://arxiv.org/pdf/2005.06190#page=10)
by the transpose solve in Eq. (48). Products are bilinear. Unlike
the CC2 field-free doubles residual, $R_2$ includes all CCSD
commutators. The same field derivatives of the Jacobian and the
Lagrangian enter the electric and magnetic contractions.

For $\sigma_a=dz_a/dz\in(-1,+1,0)$ in leg order, the analytic slopes are
$$
 (A-z_a I)x'_a=\sigma_a x_a,\qquad
 (A+z_a I)u'_{bc}=-Q'_{bc}-\sigma_a u_{bc}.
$$
In $Q'_{bc}$ and $g'$ every differentiated amplitude is inserted
in turn. The derivative of a field matrix is zero. Both the explicit
shift term $-\sigma_a u_{bc}$ and $F x'_a$ in the last contraction
matter. The static leg has $z_c=\sigma_c=0$ at all widths.
The real-axis derivative at fixed width is
$d\theta_{\rm MCD}/d\omega=-C+\omega\epsilon_{ijk}
\operatorname{Re}\partial_z\chi_{ijk}$.

The static directions are reused for all frequencies. The Krylov
settings are `tol=1e-8`, `max_cycle=80` and `max_space=120` by
default. `max_memory` in decimal MB limits the response estimate and
can reduce the subspace. An optical slope adds six first derivatives
and mixed source vectors. The spin-orbital path retains dense four-index
intermediates and is intended for small systems. As in the electric
solver, the static and optical equations are tested for divergence,
large amplification and the ground-state Lambda identity. `residual`
bounds the first, second and requested derivative residuals, with
separate diagnostics and `magnetic_residual` for the static first solve.
A singular or unresolved bright pole can raise `RuntimeError`.
A driven solve cannot check the entire dark spectrum.

## Checks independent of the CCSD response implementation

### Complex fields in a truncated determinant expansion

[The finite-field program](../benchmarks/_ccsd_mcd_determinants.py)
builds signed Slater-determinant matrices. It constructs $L(O)$ from
$L(0)$ and separate momentum integrals. For each Cartesian field
$B_k=\pm h$ it solves the *complex* projected CCSD equations from
scratch by Newton iterations with the full $e^{-T}H(B)e^T$ matrix.
The exponentials terminate exactly at or before fourth order in these
spaces. A direct transpose solve gives Lambda, then a dense block
solve for both first variations gives the optical polarizability.
This reference uses the conjugate branch at $-z^*$ and central field
differences. It has no mixed second-order amplitude equations.

The following maxima cover all 27 entries at $z=0.075$,
$0.086+0.014i$ and $0.1i$ with $O=(0.72,-0.35,0.19)$ bohr on the
[asymmetric STO-3G geometries](../benchmarks/_ccsd_quadratic_determinants.py).
Field strengths and errors are in atomic units. Extrapolation uses
$(4D(h/2)-D(h))/3$.

| System | Determinants | $E_{\rm CCSD}-E_{\rm FCI}$ | max $\lvert\chi\rvert$ | error at 0.001 | error at 0.0005 | extrapolated error |
|---|---:|---:|---:|---:|---:|---:|
| H₄ RHF | 36 | 3.61e−5 | 0.02965 | 1.64e−8 | 4.09e−9 | 2.37e−12 |
| H₄⁺ UHF | 24 | 3.90e−6 | 1.01811 | 8.15e−7 | 2.04e−7 | 8.88e−12 |

Zero-field CCSD energies agreed with the independent determinant
solutions within $2\times10^{-14}$ Hartree. Their finite differences
test a genuinely truncated CC expansion. Additional tests check the
real and imaginary directional derivatives, $\omega=0$, covariance
under translation, rotation and reflection, and the closed-shell
limit of UCCSD.

The opposite spin-count limit uses UCCSD on one electron, with no
occupied beta orbital. At $z=0.063+0.012i$ and $O=(0,0.2,0.3)$
bohr, H/cc-pVDZ and scalene H₃²⁺/6-31G** gave $C=0.02303665$
and $0.04770698$. The correlation energy vanished to within
$3\times10^{-30}$ Hartree. Against the exact one-particle
[six-term sum](../benchmarks/cc2_mcd.py), the largest absolute
differences in $\chi$ and its frequency derivative were
$1.2\times10^{-15}$ and $1.7\times10^{-14}$, respectively.
For each case use `control.hydrogen()` or `control.triangle()`
as the reference in [`test_empty_beta_sector`](../tests/test_ccsd_mcd.py).

### Exact poles, Faraday A and B

For two electrons the excitation space is complete. We diagonalize
the interacting Hamiltonian on the full $|p\alpha,q\beta\rangle$
basis. [One independent contraction](../benchmarks/_cc_mcd_sos.py)
uses all six permutations of the three operators and differentiates
both spectral denominators. A second calculation forms the separate
Faraday A and B moments with $d=-r$ and $m=-L/2$ following
[Faber et al., Eqs. (3)–(4)](https://arxiv.org/pdf/2005.06190#page=4).
The degenerate block (within $10^{-9}$ Hartree) enters A as a unit
and is excluded from the inter-state sum for B. The B term retains
ground-state mixing. For an excitation at $\Omega$ write
$L_\Omega(\omega)=\gamma/[(\Omega-\omega)^2+\gamma^2]$.
The independent full response for `raw_mcd` is
$$
  2\sum_{\Omega,\ s=\pm1}
  \left[B_\Omega L_\Omega(s\omega) + A_\Omega L'_\Omega(s\omega)\right].
$$
Here the prime acts on the line argument **before** substituting
$s\omega$. Both poles contribute. The A and B terms are an exact
two-electron benchmark. The CCSD interface returns their combined
damped response without a state decomposition.

At each strongest selected pole, evaluate
$z=\Omega+(-0.6+i)\gamma$ with widths 0.05, 0.01, 0.0045563 and
0.001 Hartree. Results at 0.0045563 follow.

| System | Pole (Hartree) | A contribution | B contribution | CCSD `raw_mcd` |
|---|---:|---:|---:|---:|
| He/cc-pVDZ | 2.873564 | 40779.6019 | 0 | 40779.6019 |
| scalene H₃⁺/6-31G | 0.842359 | 0 | −689.5441 | −689.5441 |
| HeH⁺/6-31G** | 2.348897 | 14035.7944 | −150.9389 | 13884.8555 |

Across all twelve points the worst host errors relative to the maximum
tensor element at each point were $4.6\times10^{-11}$ in $\chi$ and
$6.9\times10^{-11}$ in $\partial_z\chi$. The worst relative deviation
from the broadened A+B scalar was $5.2\times10^{-12}$. The same bright
He root with zero damping triggered the pole guard.

## Literature comparisons

### Direct CCSD calculations of the dispersive response

[Coriani, Hättig, Jørgensen and Helgaker, JCP 113, 3561 (2000)](https://trygvehelgaker.no/Publications/JChemPhys_113_03561_2000.pdf#page=9),
[DOI 10.1063/1.1287833](https://doi.org/10.1063/1.1287833),
give conventional **unrelaxed** CCSD data in Tables I and II. This
tests the imaginary part of the same tensor at a real optical
frequency, $0.11391$ Hartree. Both molecules lie on the $z$ axis.
We report $2V'_{ijk}=2\operatorname{Im}\chi_{ijk}$
and the total Verdet constant
$V=(\pi\alpha_{\rm fs}/3)N\omega\epsilon_{ijk}
\operatorname{Im}\chi_{ijk}$ in atomic units. See their Eqs. (7)
and (91) for the response and the distinction from the London
orbital formulation. When converting the sign, their Eq. (3)
writes $\tilde\alpha=\alpha-i\alpha'$ and Eq. (90) labels the
two frequencies $(+\omega,-\omega)$. Here the ordered electric
legs have $(-\omega,+\omega)$, so the purely imaginary derivative
changes sign upon exchanging these conventions. The example above
prints 0.79774558 for
$2V'_{xyz}$, compared with 0.79774 in Table I.

The published tables do not fix all numerical inputs. For this
reproduction we use all electrons and an ideal-gas number density
at 1 atm and 273.15 K. We use 1.400 bohr for H₂ and the
[NIST HF bond length](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7664393&Mask=1000)
of 0.916808 Å. The mass center (CM) uses PySCF masses. H denotes
an origin at the hydrogen nucleus. The last column compares computed
magnitudes directly with the printed **unrelaxed** values, preserving
all reported decimal places in the comparison.

| Molecule, basis | Origin | $2V'_{xyz}$ | $2V'_{yzx}$ | $10^7 V$ | Largest absolute discrepancy among these three columns |
|---|---|---:|---:|---:|---:|
| H₂ cc-pVDZ | CM | 0.118455 | 0.533646 | 0.041094 | 4.6e−6 |
| H₂ cc-pVTZ | CM | 0.705932 | 1.668477 | 0.140114 | 2.4e−5 |
| H₂ aug-cc-pVDZ | CM | 3.072683 | 4.289784 | 0.403832 | 1.7e−5 |
| H₂ aug-cc-pVTZ | CM | 3.666365 | 4.712683 | 0.453721 | 3.5e−5 |
| HF cc-pVDZ | CM | 0.797746 | 1.529319 | 0.133651 | 2.0e−5 |
| HF cc-pVDZ | H | 0.797746 | 0.858337 | 0.087142 | 4.8e−5 |
| HF aug-cc-pVDZ | CM | 2.548361 | 2.494053 | 0.261192 | 6.1e−5 |
| HF aug-cc-pVDZ | H | 2.548361 | 2.241388 | 0.243678 | 8.8e−5 |

Sensitivity controls show why exact equality with printed values is
not expected. Replacing 1.400 bohr by the
[NIST H₂ distance](https://webbook.nist.gov/cgi/cbook.cgi?ID=C1333740&Mask=1000)
of 0.74144 Å changes the cc-pVDZ $2V'_{yzx}$ to 0.534374.
Freezing F 1s in HF/cc-pVDZ at CM changes it to 1.529590.
The choice of common origin in HF makes a far larger difference.
The real-frequency calculations alone cannot test the absorptive
MCD sign or the behavior at a degenerate pole.

### Faber et al. CCSD spectra

[Faber et al., DOI 10.1063/5.0013398](https://doi.org/10.1063/5.0013398)
present cyclopropane and urea as illustrative cases.
[The optional audit](../benchmarks/ccsd_mcd_paper.py) reads CCSD
energies and A/B moments from Tables I and II of the
[DTU accepted manuscript](https://backend.orbit.dtu.dk/ws/portalfiles/portal/220817161/MCD_orbit_JCP20_AR_01741.pdf#page=14)
or the [earlier arXiv version](https://arxiv.org/pdf/2005.06190#page=12).
It uses each row once. Eqs. (2), (50) and (51) use **positive
resonances only** and the normalized line $L/\pi$ at
$\gamma=0.0045563$ Hartree. Thus the reference plotted from these
rows is $-\omega\,C_+/(2\pi)$, with $C_+$ the positive-pole part
of the preceding A+B expression. The damped response from Eq. (43)
uses the full complex amplitude solves and the contraction above.

The accepted manuscript has calibrated vertical scales in Figures
2 and 3. In the earlier version only the zero level can be recovered.
The script reads the vector paths, tick positions and horizontal zero,
evaluates the reconstruction at each plotted vertex, and reports
$\lVert p/\lVert p\rVert_2-y/\lVert y\rVert_2\rVert_2$.
Removing the positive vertical scale leaves sign and relative shape
intact. For the range check each trace is cropped at the last printed
transition energy and normalized over the retained points.

| System | Listed transitions | Resonant vertices | Resonant error | Reversing A | Omitting $\omega$ | Damped error through last transition | Damped error, full plot |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cyclopropane | 4 up to 9.557 eV | 121 | 0.000889 | 1.774 | 0.0471 | 0.0363 | 0.595 |
| Urea | 10 up to 8.671 eV | 87 | 0.00879 | no A | 0.0447 | 0.0475 | 0.804 |

Reversing the whole resonant trace gives an error above 1.9999 for
both systems. Discrepancies grow near the upper end of the damped
plots, where the finite list of tabulated resonances has ended.

**Absolute vertical scale.** For the labeled DTU plots, the next
errors are $\lVert p-y\rVert_2/\lVert y\rVert_2$ without fitting
any scale or peak positions.

| Molecule | Resonant minimum, table / plot | Resonant error | Damped error through last transition | Damped error, full plot |
|---|---:|---:|---:|---:|
| Cyclopropane | −218.904 / −218.892 | 0.000908 | 0.0364 | 0.568 |
| Urea | −339.992 / −332.356 | 0.02221 | 0.0578 | 0.737 |

To assess sensitivity to the printed energies, the script bounds
each line at each frequency by evaluating both endpoints and any
stationary points for $\delta\Omega\in[-0.0005,0.0005]$ eV. For
urea the opposite-sign B terms at 8.019 and 8.054 eV are especially
sensitive. The relative distance outside these pointwise bounds
is zero for cyclopropane and 0.000466 for urea on the resonant
traces. These bounds allow different peak shifts at each point and
cannot establish a unique set of unrounded transition energies.

Using the unnormalized contraction directly for the same positive
poles increases the relative error against the **damped** trace
through the last line to 5.26 and 5.48, respectively. The factor
$2\pi$ follows separately from the full antisymmetric contraction
(2, checked against FCI) and the area of $L$ ($\pi$). The public
field response follows Eq. (43) with exactly the same convention as
the CC2 module. Its normalized-line form still contains the mirror
poles. Dividing by $2\pi$ cannot generate a finite resonant list or
account for missing high-energy states.

This audit checks the published data. The direct calculations here
are limited to smaller systems. The authors used CCSD(T)/aug-cc-pVTZ and
CCSD/aug-cc-pVDZ optimized geometries, respectively. The accepted
manuscript points to a separate SI for the Cartesian coordinates,
which was unavailable in this check. Our direct electronic-structure
tests use independently specified geometries.

## CPU and A100 validation

The following runs used PySCF 2.13.0, GPU4PySCF 1.8.1, CuPy 14.0.1
and an A100-SXM4 40 GB. The first comparison uses precisely the same
SCF orbitals on both backends. Both CC states and the responses were
computed independently. These are frozen-core STO-3G calculations on
water and NH₂ at $0.06+0.018i$ and $0.05$ Hartree, including optical
slopes. Times in seconds cover the response call with four host
threads, including any first-use overhead, excluding the ground CCSD
calculation. A small CPU run is faster here.

| Reference | ERIs | CPU s | GPU s | max abs $\Delta\chi$ | max abs $\Delta\partial_z\chi$ | max abs $\Delta C$ |
|---|---|---:|---:|---:|---:|---:|
| RHF | conventional | 1.90 | 44.95 | 3.07e−12 | 5.07e−11 | 2.70e−12 |
| RHF | DF | 1.23 | 20.92 | 1.07e−11 | 1.79e−10 | 8.26e−12 |
| UHF | DF | 5.28 | 26.95 | 1.29e−10 | 1.48e−8 | 8.21e−11 |
| ROHF → UCCSD | DF | 5.20 | 22.82 | 6.95e−9 | 3.91e−7 | 1.17e−8 |

The largest slope in the last row was about 490. All response
residuals were below $10^{-8}$. Seven common-origin real-frequency
cases (all above except H₂/aug-cc-pVTZ) gave CPU/device differences
below $4.8\times10^{-9}$ in the dispersive columns and
$4.6\times10^{-10}$ in $10^7V$.

**Independent SCF calculations.** With `--fresh` the device starts
from its own SCF guess. In one initial NH₂ UHF run the default
cycle limit was reached at the tight SCF targets $10^{-13}$
(energy) and $10^{-9}$ (gradient). No nonconverged result was
passed to CCSD. The benchmark now allows one on-device restart
from the last density with a new DIIS history, at most 200 cycles
and unchanged tolerances, and reports `scf_restart`. A subsequent
run converged directly, so the retry does not establish the
cause of the first failure. The independent UHF and ROHF maximum
orbital gradients were $2.88\times10^{-10}$ and $6.30\times10^{-10}$
on CUDA, respectively. The corresponding maximum deviations in
$\chi$ were $5.10\times10^{-10}$ and $6.90\times10^{-9}$, and in
$\partial_z\chi$ were $1.13\times10^{-8}$ and $3.94\times10^{-7}$.
For independently converged RHF on water, both the conventional
and DF calculations agreed within $1.07\times10^{-11}$ in $\chi$
and $1.79\times10^{-10}$ in the slope.

**Near-pole sensitivity.** A small response residual alone can
conceal errors in the ground amplitudes. For the twelve two-electron
points we left the device response target fixed at $2\times10^{-9}$
and tightened only the ground calculation, using the controls in
[the shared benchmark helper](../benchmarks/ccsd_quadratic.py).
Here are the maximum relative deviations from independent FCI.

| A100 ground CCSD energy / amplitude targets | $\chi$ | $\partial_z\chi$ | $C$ |
|---|---:|---:|---:|
| 1e−12 / 1e−9 | 5.44e−7 | 8.16e−7 | 3.09e−8 |
| 1e−14 / 1e−11 | 4.58e−11 | 6.81e−11 | 6.67e−12 |

For He the initial ground energy differed by $3.04\times10^{-10}$
Hartree from FCI. The relative slope error rose from
$1.62\times10^{-8}$ at width 0.05 to $8.16\times10^{-7}$ at
width 0.001 despite a $1.86\times10^{-12}$ response residual.
The tighter settings reduced the energy difference to
$2.4\times10^{-14}$ Hartree and the narrow-width slope error to
$6.81\times10^{-11}$. Use an explicit ground-state convergence
study before interpreting sharp features.

## Reproduction

Run from the repository root with the package on `PYTHONPATH`.
The three host files gave 36 passes with imports of CuPy and
GPU4PySCF blocked. The three device files gave 16 passes on A100,
including the five CCSD MCD checks and eleven regression tests of
the shared CC2 MCD and CCSD quadratic response paths.

```sh
python -m pytest -q tests/test_ccsd_mcd.py tests/test_cc2_mcd.py tests/test_ccsd_quadratic.py
python -m benchmarks.ccsd_mcd --finite --poles --verdet --extended
python -m benchmarks.ccsd_mcd --compare --gpu
python -m benchmarks.ccsd_mcd --compare --gpu --fresh
python -m benchmarks.ccsd_mcd --poles --gpu
python -m benchmarks.ccsd_mcd --poles --gpu --tight
python -m benchmarks.ccsd_mcd --verdet --gpu
python -m pytest -q tests/test_ccsd_mcd_gpu.py tests/test_cc2_mcd_gpu.py tests/test_ccsd_quadratic_gpu.py
```

The optional figure audit uses `pypdf` (tested with 7.2.0) and a local
copy of either manuscript linked above. It expects those specific PDF
vector plots. It does not use OCR or access the network.

```sh
python -m benchmarks.ccsd_mcd_paper /path/to/MCD_orbit_JCP20_AR_01741.pdf
```
