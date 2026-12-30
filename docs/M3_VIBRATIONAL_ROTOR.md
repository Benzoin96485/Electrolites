# Quantum rigid-rotor contribution to vibrational averages

`rotation='quantum'` in [vibrational_average](M3_VIBRATIONAL_AVERAGE.md)
uses a thermal ensemble of free rigid rotors to compute the **leading
centrifugal displacement**. This term accounts for stretching and bending
caused by rotation. It is available for linear, symmetric, spherical and
asymmetric tops. The default `rotation=False` omits centrifugal effects.
The existing `rotation=True` retains the classical formula for nonlinear
tops.

```python
from pyscf import gto, scf
from electrolites import anharmonic as an, vibrational_average as va

mol = gto.M(atom='O 0 0 0; H 0 .76 .58; H 0 -.76 .58', basis='def2-svp', verbose=0)
mf = an.relax(scf.RHF(mol).run(conv_tol=1.e-12), tol=1.e-7)
ff, surfaces = va.scf_surfaces(mf, ('dipole', 'efg'),
                               mass=[15.99491462, 1.007825032, 2.014101778])
averages = va.average_surfaces(ff, surfaces, temperature=[0., 4., 77., 298.15],
                               rotation='quantum', rotor_options={'rtol': 1.e-10, 'max_j': 512})
r = averages['dipole']
print(r['value'])                    # total body-fixed dipole, e bohr
print(r['centrifugal'])              # quantum rotational contribution
print(r['centrifugal_error'])        # bound from truncating the J sum
print(r['rotor']['last_j'])          # last retained J per temperature
print(r['rotor']['mean_j2'])         # <J_a²>, <J_b²>, <J_c²>
```

## Physical approximation

The electronic property $P$ and all normal coordinates $q_i$ use the
equilibrium molecular frame. For principal rotational constants
$B_\alpha=1/(2I_\alpha)$ in hartree and dimensionless angular momenta,
the rigid Hamiltonian is $H_R=\sum_\alpha B_\alpha J_\alpha^2$.
Write $D_{\alpha i}=\partial_{q_i} B_\alpha$ at equilibrium.

To derive the correction, retain the term linear in $q$ in $H_R(q)$.
Stationarity of the mean vibrational momentum gives
$\omega_i\langle q_i\rangle+\langle\partial_{q_i}H_R\rangle=0$
for the harmonic oscillator with this perturbation, through first order.
The rotational average on the right uses the unperturbed rotor.
In zero field the thermal trace of a mixed angular momentum
anticommutator vanishes by invariance under a half turn about a principal
axis. Thus only diagonal inertia derivatives enter, even for degenerate
principal moments. Equivalently, cyclicity of the thermal trace gives the
derivative of the rotational free energy $F_R=-k_BT\log Z_R$. The result is

$$
c_i=-\frac{\partial_{q_i}F_R}{\omega_i}
=-\frac{\sum_\alpha D_{\alpha i}\langle J_\alpha^2\rangle_T}{\omega_i},
\qquad
\Delta P_R=\sum_i c_i\partial_{q_i}P .
$$

`va.average` adds this contribution to the existing semidiagonal cubic
mean and harmonic covariance. The vibrational populations remain harmonic.
In the default unweighted ensemble, only $J=0$ is populated at zero
temperature and $c_i=0$. At high rotational
temperature $\langle J_\alpha^2\rangle_T\to k_BT/(2B_\alpha)$ in the
leading term. This yields $(k_BT/2\omega_i)\sum_\alpha
\partial_{q_i}\log I_\alpha$, the centrifugal term of
[Böhm, Banert and Auer, Molecules 2014, Eq. (2), p. 5303](https://pmc-oa-opendata.s3.amazonaws.com/PMC6271661.1/PMC6271661.1.pdf#page=3)
in dimensionless coordinates. For a linear rotor only the two transverse
axes contribute.

The model assumes integer rotational quantum numbers. By default it
counts all rotational states with their space-fixed degeneracy. An overall
constant symmetry divisor would cancel from $c_i$. For an equivalent
pair, [nuclear-spin statistics](M3_ROTOR_SPIN.md) are optional and
distinguish spin equilibrium from fixed ortho/para composition. A trapped
population can occupy $J=1$ even at zero temperature. The model excludes
electronic and hyperfine splittings. Also excluded are orientational
averaging of the tensor, [centrifugal distortion](M3_ROTOR_DISTORTION.md) in the level energies,
rovibrational Coriolis mixing and feedback of rotation into the
[resonant vibrational populations](M3_VIBRATIONAL_RESONANCE.md). The
result concerns a free molecule in a fixed body frame. It is unsuitable
for hindered internal rotation or a condensed-phase orientational model.

## Rotor spectrum and source check

[Chang et al., Computer Physics Communications 185 (2014), Eq. (2) and
Appendices A–C](https://bib-pubdb1.desy.de/record/155159/files/DESY-2013-01308.pdf#page=8)
give the rigid-rotor matrices. Their $hB$ corresponds to our energy $B$.
At fixed $J$ each computed level has $2J+1$ values of $M$. For a linear
rotor the single level is $BJ(J+1)$. We return half of
$\langle J(J+1)\rangle$ on each transverse axis.

For a nonlinear rotor take $A$ along the chosen body projection axis,
and $B,C$ along the other two axes. With $L=J(J+1)$ and $K=-J,\ldots,J$,

$$
H_{KK}=AK^2+\tfrac12(B+C)(L-K^2),\qquad
H_{K+2,K}=\tfrac14(B-C)
\sqrt{[L-K(K+1)][L-(K+1)(K+2)]}.
$$

Each $K$ parity is a real symmetric tridiagonal problem. Projection of
the three $J_\alpha^2$ matrices into its eigenvectors avoids dividing by
a small $B-C$. For equal $B,C$ the matrix is diagonal. The output axes
are mapped back to the input ordering.

The [author preprint, Eq. (B.2), p. 12](https://arxiv.org/pdf/1308.4076#page=12)
has a sign discrepancy for the oblate top. With conventional ordered
constants $A=B>C$ and $K$ along $c$, the Hamiltonian is
$BJ(J+1)+(C-B)K^2$. The preprint uses $B-C$ in this term. The
[published Eq. (B.2)](https://bib-pubdb1.desy.de/record/155159/files/DESY-2013-01308.pdf#page=8)
gives $C-B$, consistent with the general matrix above. Independently,
the three $J=1$ energies are $B+C,A+C,A+B$. For $A=B=9,C=6$ these are
15, 15, 18, whereas the preprint sign gives 18, 21, 21. The tests verify
the general matrix, prolate and oblate cases and all permutations of
the principal axes.

## Inputs, outputs and convergence

- `vibrational_rotor.ensemble(rotational, temperature=0., rtol=1e-10, max_j=512)`
  takes two matching transverse constants for a linear rotor or three
  positive principal constants for a nonlinear one, in hartree. It returns
  `mean_j2` per axis, the raw `partition`, `free_energy` and mean `energy` in
  hartree, and `last_j`, `partition_tail` and `j2_error`. A vector of
  temperatures in K adds a leading axis. In the low-temperature limit
  summing the excited partition separately preserves the small free energy.
- `vibrational_rotor.response(ff, temperature, ...)` adds `inverse_inertia1`
  ($D_{\alpha i}$), `gradient` ($\partial_{q_i}F_R$), `centrifugal`
  ($c_i$) and `centrifugal_error` per mode. It accepts a full
  `anharmonic.force_field` or the compact field from `va.scf_surfaces`.
  For compact fields the derivative follows by differentiating the
  point-mass inertia tensor on the supplied Cartesian modes. No new
  electronic calculation or additional displaced geometry is needed.
  Explicit fields can supply `omega`, `rotor` (`'linear'` or `'nonlinear'`),
  `rotational` and `inverse_inertia1` of shape `(axis, mode)`.
- `va.moments`, `va.average` and `va.dipole` return that response under
  `rotor` when `rotation='quantum'`. Optional `rotor_options` set `rtol` and
  `max_j` and optionally `spin`. The top-level `centrifugal` and `centrifugal_error` in the
  property averages have the units and shape of the observable.
  `va.average_surfaces` contracts a mapping of properties in one pass,
  sharing the angular calculation and its diagnostics across observables.

For the convergence check let $a=\min B_\alpha/(k_BT)$ and
$u_j=(2j+1)^p\exp[-aj(j+1)]$, with $p=1$ for linear and 2 for nonlinear
rotors. Since all energies in shell $j$ are at least
$(\min B_\alpha)j(j+1)$, $u_j$ bounds the partition contribution and
$v_j=j(j+1)u_j$ bounds each angular moment numerator. Both sequences
have decreasing ratios. For $n$ the first omitted $J$, once
$u_{n+1}/u_n<1$ and $v_{n+1}/v_n<1$ their remaining sums are bounded
by the corresponding geometric series.

Divide these two bounds by the retained partition. The first bounds the
omitted population. The second bounds the absolute error in each
$\langle J_\alpha^2\rangle$, including the change in normalization because
every retained expectation is at most $(n-1)n$. Require the first to fall
below `rtol` and the second below
`rtol` times $\max(1,\langle J^2\rangle_{\rm retained})$. Exceeding
`max_j` raises an error. The reported `centrifugal_error` propagates
these bounds by absolute values through the mode and property derivatives.
It covers only truncation of the $J$ sum. Electronic, finite-step,
floating-point and physical model errors require separate checks.

## Independent checks

The [ORCA 7 manual, section 5.20.1](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vpt2.html)
describes zero-point property averaging. Here the finite-temperature
rotor is checked against analytic limits and independent Hamiltonians.

- `tests/test_vibrational_rotor.py` builds three dense complex angular
  momentum matrices without parity splitting and compares the spectra and
  projected thermal moments. Tests include nearly equal principal
  constants, exactly degenerate levels, explicit summation through
  $J=23$, the geometric tail bounds and an insufficient-cutoff failure.
  A high rotational temperature case with $J_{\rm last}>100$ approaches
  the classical tensor correction within 0.1%.
- Interchanging hydrogen and deuterium masses on a symmetric water
  geometry reflects the body-fixed dipole and transforms each EFG by
  the same reflection on both tensor axes, with the sites exchanged.
  The partition function stays unchanged. The molecular test checks
  both total values and isolated centrifugal corrections.
- Recomputing the inertia tensor from Cartesian cross products after
  positive and negative displacements checks the free-energy gradient.
  The controls cover a linear diatomic, a bent triatomic and a spherical
  top, including changes of principal axes under translation and rotation.
  Individual ordered moments of a spherical top can have cusps. The
  free-energy derivative remains unique.
- A direct radial Hamiltonian uses $H_J=\omega(a^\dagger a+1/2)+
  BJ(J+1)/(1+s d q)^2$ with $\omega=0.009$ Eh, $B=0.00014$ Eh,
  $d=0.045$, $T=320$ K. The radial operator is evaluated in a harmonic
  basis without expanding the denominator. Direct thermal expectations
  including the $2J+1$ multiplicity agree within $2\times10^{-13}$ in
  bases of 17 and 22 radial functions with $J$ through 25 and 32. The
  first-order prediction is $\langle q\rangle=0.009662586\,s$. Errors
  at $s=1,1/2,1/4$ are $1.96\times10^{-5}$, $2.44\times10^{-6}$ and
  $3.05\times10^{-7}$. The factor of eight on halving $s$ follows from
  the leading omitted cubic term in this odd expectation.

## Electronic examples

`benchmarks/vibrational_rotor.py` uses compact RHF/def2-SVP fields
at optimized geometries, step 0.05. In HF and DF the bond points from
fluorine toward hydrogen along $+z$. In HDO the bonds have positive $z$
components and the deuterium has negative $y$. The table shows the
centrifugal part of $\mu_z$ in e bohr. The classical linear-rotor column
uses the high-temperature limit of the two transverse terms.

| Molecule | Rotational constants, cm⁻¹ | Quantum at 4 K | Classical at 4 K | Quantum at 298.15 K | Classical at 298.15 K |
|---|---|---:|---:|---:|---:|
| HF | 21.71760 | 6.6850e−11 | 8.6968e−6 | 6.25427e−4 | 6.48238e−4 |
| DF | 11.41374 | 5.8152e−8 | 8.6968e−6 | 6.36294e−4 | 6.48240e−4 |
| HDO | 24.03407, 9.32079, 6.71616 | −2.3139e−7 | 1.1917e−5 | 8.86674e−4 | 8.88267e−4 |

For a diatomic of reduced mass $\mu$, length $r_e$ and spring constant
$k=\mu\omega^2$, $B=1/(2\mu r_e^2)$ gives
$\Delta r=2B\langle J^2\rangle/(kr_e)$. The high-temperature limit
$2k_BT/(kr_e)$ is mass independent. At low temperature the first excited
shell is separated from the ground state by $2B$, which is smaller in DF.

In HDO at 4 K the principal-axis dipole contributions are
$+1.76\times10^{-8}$, $-2.93\times10^{-7}$ and $+4.43\times10^{-8}$
e bohr. The lowest $J=1$ level has energy $B+C$ and populates the last
two axes preferentially. Retaining just the ground state and the three
analytic $J=1$ energies gives $-2.31379\times10^{-7}$ e bohr versus
$-2.31389\times10^{-7}$ through $J=3$. Steps 0.10, 0.05 and 0.025 give
$-2.31431$, $-2.31389$ and $-2.31379$ in units of $10^{-7}$ e bohr.
The two smaller steps extrapolate to $-2.31375$ in the same units.
This sign is specific to the chosen component, geometry and electronic model.

Across all three molecules at 0, 4, 30, 77, 298.15 and 900 K, the largest
absolute difference between analytic $\partial_{q_i}F_R$ and central
differences of the free energy is $1.93\times10^{-12}$ Eh at
$h=0.001$ and $4.83\times10^{-13}$ Eh at $h=0.0005$.

For the same optimized geometries, the benchmark repeated the electronic
calculations with GPU4PySCF on an A100-SXM4-80GB. Both paths evaluate the
small rotor problems and the thermal contractions on the host. The
rotational moments agreed to machine precision. The table gives the
largest absolute CPU–GPU differences over temperatures, nuclei and tensor
components. Dipoles are in e bohr and electric field gradients (EFG) in
atomic units. Total values include vibrational terms that depend on second
property derivatives and on third energy derivatives.

| Molecule | Frequency, cm⁻¹ | Centrifugal dipole | Centrifugal EFG | Total dipole | Total EFG |
|---|---:|---:|---:|---:|---:|
| HF | 1.98e−7 | 1.30e−10 | 1.13e−9 | 9.30e−8 | 2.27e−7 |
| DF | 1.44e−7 | 2.53e−10 | 9.47e−10 | 9.41e−8 | 2.59e−7 |
| HDO | 4.54e−4 | 1.15e−9 | 8.84e−9 | 3.67e−7 | 8.13e−6 |

## Reproduction

```bash
python -m pytest -q tests/test_vibrational_rotor.py tests/test_vibrational_average.py tests/test_vibrational_resonance.py
python -m benchmarks.vibrational_rotor hf hdo df --gpu
python -m benchmarks.vibrational_rotor hdo --step .1
python -m benchmarks.vibrational_rotor hdo --step .025
python -m benchmarks.vibrational_rotor hdo hf df --step .025 --extrapolate
```

Omit `--gpu` for the host-only benchmark. Every run prints the equilibrium
geometry in bohr, the rotational constants, last retained `J`, angular
cutoff bound and the free-energy derivative check.
