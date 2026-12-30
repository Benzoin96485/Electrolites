# Anharmonic vibrations: VPT2, GVPT2 and NEARIR

[Roadmap I13](Electrolites_Next_Development_Plan.md). `electrolites.anharmonic`
builds a semiquartic force field from displaced analytic Hessians and solves
the vibrational problem to second order. Harmonic spectra are in
[M3_VIBRATIONS](M3_VIBRATIONS.md).

```python
from pyscf import gto, scf
from electrolites import anharmonic as an

mol = gto.M(atom="O 0 0 0; H 0 .75 .57; H 0 -.75 .57", basis="def2-svp", verbose=0)
mf = an.relax(scf.RHF(mol).run(conv_tol=1e-12))     # .to_gpu() also works
ff = an.force_field(mf)                             # 2 (3N-6) + 1 Hessians
r = an.vpt2(ff)
for label, e, s in zip(r["labels"], r["energy"], r["intensity"]):
    print(label, e, s)                              # cm^-1, km/mol
print(r["zpe"], r["x"], r["rotational_0"], r["resonances"])
print(an.zero_point(ff))                           # no excited-state diagonalization
near = an.nearir(ff)
```

## Force field

With dimensionless normal coordinates $q_i$ and the harmonic frequencies
$\omega_i$, the potential is

$$V=\tfrac12\sum_i\omega_iq_i^2+\tfrac16\sum_{ijk}\phi_{ijk}q_iq_jq_k
+\tfrac1{24}\sum_{ijkl}\phi_{ijkl}q_iq_jq_kq_l .$$

Hessians and atomic polar tensors at $\pm h$ along each mode give

$$\phi_{ijk}=\frac{H_{jk}(h)-H_{jk}(-h)}{2h},\qquad
\phi_{iijk}=\frac{H_{jk}(h)+H_{jk}(-h)-2H_{jk}(0)}{h^2},$$

and the second and semidiagonal third derivatives of the dipole moment.
Equivalent estimates are averaged. `cubic_spread` and `quartic_spread` report
their largest difference in cm⁻¹. `curvature` compares the second difference
of the energies with $\omega_i$. A deviation above 20 % raises an error
because it may indicate a change of electronic state or a poor displacement.

The Hessian projections include the dimensional factors. For atomic masses
$M_A$ in electron masses and orthonormal mass-weighted rows $L_i$,
$d_{i,Aa}=L_{i,Aa}/\sqrt{M_A\omega_i}$, the sampled geometry is
$R_0\pm h d_i$ and $H_{jk}=d_j H_{\rm Cart} d_k^T$. The three cubic estimates
and the two estimates of $\phi_{iijj}$ are averaged, while $\phi_{iijk}$
with three distinct indices uses the displacement in $i$. See
[Piccardo, Bloino and Barone, Eqs. (105)–(107), p. 961](https://pmc-oa-opendata.s3.amazonaws.com/PMC4553754.1/PMC4553754.1.pdf#page=14).
Their 0.01 Å√amu step is in mass-weighted coordinates. Here $h$ is dimensionless
and follows the displacement convention of the
[ORCA 7 VPT2 module](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vpt2.html).

- `step=0.05` is $h$. `extrapolate=True` adds $2h$ and removes the $h^2$ error.
- [Restart](M3_VPT2_RESTART.md) with `checkpoint=directory` to save each
  completed Hessian, recover after interruption or add more displacements.
- $\phi_{ijkl}$ with four different indices does not affect $x_{ij}$, the
  zero-point energy or fundamentals. It couples levels with two quanta.
  `pairs='degenerate'` computes it for degenerate mode pairs, which symmetric
  and spherical tops need. `pairs='all'` computes all of them.
- `mass` sets the isotopes. The default is the most abundant isotope of each
  element. The harmonic functions of `vibrations` use average atomic masses.
- `harmonic=(hessian, polar_tensor)` takes frequencies and modes from a higher
  level of theory at the same geometry.
- `force_field(mol, evaluate)` accepts any function
  `coords -> (hessian, polar_tensor or None, energy or None)` in atomic units.
  The Cartesian Hessian shape is `(atom, atom, xyz, xyz)` or `(3N, 3N)`,
  the polar tensor `(atom, xyz, dipole_component)` or `(3N, 3)`.
  Optional outputs must be supplied consistently at all displacements.
  Without a dipole surface, anharmonic intensities are NaN and `nearir`
  requires new data. Missing energies disable the curvature check.
- With a custom evaluator or a different harmonic level, the caller must
  check stationarity. With a single SCF level, `force_field` checks the
  internal gradient before displacing. `relax` is a local Newton optimizer.
  A displaced SCF failure terminates the calculation.
- A separate SCF copy at each point protects the reference grids. GPU
  integral screening is tightened to at most $10^{-15}$. With the default
  $10^{-13}$ screening and a requested energy tolerance of $10^{-12}$ Eh,
  a displaced H₂CO point had an energy drift of $7\times10^{-12}$ Eh
  even with an orbital gradient of $1.2\times10^{-10}$. The tighter
  screening converged all 13 SCFs with the original energy tolerance.

## Vibrational levels

The Hamiltonian at $J=0$ for a nonlinear molecule is the
[Watson form](https://doi.org/10.1080/00268976800101381)

$$H=\tfrac12\sum_i\omega_ip_i^2+V+\sum_\alpha B_\alpha\pi_\alpha^2
-\tfrac14\sum_\alpha B_\alpha,\qquad
\pi_\alpha=\sum_{ij}\zeta^\alpha_{ij}\sqrt{\omega_j/\omega_i}\,q_ip_j .$$

For a [linear molecule](https://doi.org/10.1080/00268977000101491) only the two
perpendicular axes enter and the last term is absent. The energies
then refer to $G(v,l)$ with the rotational energy $B[J(J+1)-l^2]$.

Second-order perturbation theory gives the constants
([Nielsen](https://doi.org/10.1103/RevModPhys.23.90),
[Barone](https://doi.org/10.1063/1.1824881))

$$16x_{ii}=\phi_{iiii}-\sum_k\phi_{iik}^2
\left[\frac2{\omega_k}+\frac{1/2}{2\omega_i+\omega_k}-\frac{1/2}{2\omega_i-\omega_k}\right],$$

$$4x_{ij}=\phi_{iijj}-\sum_k\frac{\phi_{iik}\phi_{jjk}}{\omega_k}
-\frac12\sum_k\phi_{ijk}^2\left[\frac1{\omega_i+\omega_j+\omega_k}
-\frac1{\omega_i+\omega_j-\omega_k}+\frac1{\omega_i-\omega_j+\omega_k}
+\frac1{-\omega_i+\omega_j+\omega_k}\right]
+4\sum_\alpha B_\alpha(\zeta^\alpha_{ij})^2\left(\frac{\omega_i}{\omega_j}+\frac{\omega_j}{\omega_i}\right).$$

The zero-point energy has only positive denominators, so resonances never
affect it:

$$E_0=\sum_i\frac{\omega_i}2+\sum_{ij}\frac{\phi_{iijj}}{32}
-\sum_k\frac{(\sum_i\phi_{iik})^2}{32\omega_k}
-\sum_{ijk}\frac{\phi_{ijk}^2}{48(\omega_i+\omega_j+\omega_k)}
+\sum_{\alpha,ij}\frac{B_\alpha(\zeta^\alpha_{ij})^2}8\frac{(\omega_i-\omega_j)^2}{\omega_i\omega_j}
-\sum_\alpha\frac{B_\alpha}4 .$$

This is the stable-minimum specialization of
[Piccardo et al., Eq. (32), p. 953](https://pmc-oa-opendata.s3.amazonaws.com/PMC4553754.1/PMC4553754.1.pdf#page=6).
Take $\hbar=1$, $\Omega_i=\sqrt{\lambda_i}>0$ and use
$q_i=\sqrt{\omega_i}Q_i$ to convert from mass-weighted to dimensionless
coordinates. In the nondegenerate limit the multiplicities are one.
[Mendolicchio et al., Eq. (9), p. 4334](https://pmc-oa-opendata.s3.amazonaws.com/PMC8280743.1/PMC8280743.1.pdf#page=3)
give the real-coordinate formula. Their
[SI §S3, pp. S-12–S-14](https://pmc-oa-opendata.s3.amazonaws.com/PMC8280743.1/ct1c00240_si_001.pdf#page=12)
connects it to symmetry-adapted forms. Count every real component once.
For linear tops omit the last term ($\Gamma=0$ in SI Eq. 24 and Piccardo
pp. 950–953). The cubic perturbation takes the vacuum only to one- and
three-quantum states, whose denominators are strictly negative energy
differences. The two negative terms above are their respective contributions.

`zero_point(ff)` evaluates this expression directly. Both it and `vpt2(ff)`
return `zpe_harmonic`, `zpe_shift`, `zpe` and `zpe_terms` in cm⁻¹. The terms
are the quartic, cubic, Coriolis and Watson corrections. This shift is
independent of the selected excited-state polyads.

## Resonances

A term $\omega_i+\omega_j\approx\omega_k$ is resonant if the gap $\Delta$ is
below `window` (200 cm⁻¹) and $W^4/\Delta^3$ is at least `martin` (1 cm⁻¹).
Here $W=\phi_{iik}/4$ or $\phi_{ijk}/\sqrt8$, as in the
[test of Martin et al.](https://doi.org/10.1063/1.469681). For degenerate
modes the code sums $W^2$ over each mode group and averages over
the degeneracy of the higher mode. The nondegenerate matrix elements and
Martin criterion follow [Piccardo et al., Table 1 and Eqs. (56)–(59)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4553754/).
The mode-group averaging and the secondary coupling screen below are
implementation choices. [Franke et al., Eqs. (37)–(46)](https://par.nsf.gov/servlets/purl/10284833#page=6)
identify the singular fractions to remove.

A Van Vleck transformation removes all other terms. Resonant terms leave the
sums above (`deperturbed`) and couple the levels in an effective Hamiltonian,
which is diagonalized (`energy`, `intensity`). This matrix also keeps the
second-order couplings $K$, including Darling–Dennison terms, if
$K^2/\Delta\ge$ `shift`. Couplings between degenerate levels are always kept.
They give the $l$ structure of symmetric tops.
The vacuum stays outside the variational diagonalization. Its second-order
admixtures enter the fundamental dipoles even when twice a low bending
frequency falls inside the coupling window.

`window=0` disables the usual resonance screen. Gaps below 1 cm⁻¹
remain protected against singular denominators, including for weak
matrix elements. With `quanta=2` a level with
two quanta can miss a partner with three. `incomplete` lists the levels with a
direct missing partner. Use `quanta=3` for them. Intensities are not available
for levels that are mostly of three-quanta character.

## Intensities

The same transformation acts on the dipole surface. Moments of fundamentals
are complete to second order, with $\mu_{ij}$, $\mu_{iij}$, cubic, quartic and
Coriolis contributions. Moments with two quanta are complete to first order:

$$\langle1_i1_j|\mu|0\rangle=\tfrac12\mu_{ij}+\tfrac14\sum_k\phi_{ijk}\mu_k
\left[\frac1{\omega_i+\omega_j-\omega_k}-\frac1{\omega_i+\omega_j+\omega_k}\right],$$

with an extra factor $1/\sqrt2$ for $i=j$. This is
[Franke et al., SI Eq. (S2), p. S2](https://ndownloader.figshare.com/files/26226145#page=2).
The integrated absorption is
proportional to $E|\langle f|\mu|0\rangle|^2$ at the anharmonic energy.

`nearir(ff)` is the semidiagonal model: harmonic frequencies and the
expression above restricted to cubic constants with at most two different
modes. `all_modes=True` removes the restriction. A gap below 10 cm⁻¹ raises an
error for a coupled resonance. This follows the two-mode and harmonic-band
conventions of [ORCA 7, §5.19.2](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vibrations.html).
Electrolites uses the supplied force field for all derivatives. For
[mixed-level NEARIR](M3_NEARIR_XTB.md), `nearir_xtb.force_field` keeps
the harmonic modes and atomic polar tensor at the reference level and
uses GFN2-xTB for the higher derivatives. This compact field supports
the semidiagonal calculation. Three-distinct-mode cubic derivatives
require a full field.

## Rotational constants

`rotational_e`, `rotational_0` and `alpha[mode, axis]`, defined by
$B_v=B_e-\sum_i\alpha_i(v_i+\tfrac12)$, contain the inertia, Coriolis and cubic
terms. Coriolis terms between degenerate modes are left out of `alpha`. They
cancel in $B_0$. `mean_q` holds $\langle q_i\rangle_0$.
The same field supplies [quartic centrifugal distortion](M3_ROTOR_DISTORTION.md)
without extra displaced Hessians.

## Supported range

- Real RHF/RKS and UHF/UKS in vacuum on the CPU or GPU, with LDA, GGA and
  global hybrids. These are the references of the analytic
  [VCD response](M3_VCD.md), which supplies the Hessian and polar tensor from
  one set of response equations. ECPs, density fitting, solvent, meta-GGA,
  range-separated and nonlocal functionals raise an error. The `evaluate`
  interface can supply them.
- Diatomic and polyatomic molecules at a minimum: asymmetric, symmetric,
  spherical and linear tops.
- For a single SCF level, the maximum internal force must be below `gradient_tol` ($10^{-5}$ Eh/bohr).
- Second-order theory fails for large amplitudes. RHF/6-31G ammonia, with a
  low inversion barrier, gives a negative overtone energy.
- [Zero-point and thermal property averages](M3_VIBRATIONAL_AVERAGE.md)
  use the same modes. [Mixed-state averages](M3_VIBRATIONAL_RESONANCE.md)
  also reuse the GVPT2 Hamiltonian and require all four-mode quartics.
- The basis has all states up to `quanta` + 3 quanta. The oscillator matrices and
  level diagonalization use host NumPy/SciPy, including for GPU electronic
  references. The largest tested molecule has 9 modes.

## Validation

| Check | Result |
|---|---|
| Closed formulas against explicit matrix elements, 35 levels, with and without deperturbation | 1e-14 Eh |
| Random cubic/quartic/Coriolis oscillators against exact diagonalization, anharmonicity halved | energies and fundamental moments 4th order, two-quanta moments 3rd order |
| Chained Fermi polyad, `quanta=3`, against exact diagonalization | 0.0009 → 0.00005 cm⁻¹ for fundamentals |
| Morse oscillator: levels, zero-point energy, Pekeris $\alpha_e$ | 0.002 cm⁻¹, relative 2e-4 |
| Exact $J=0$ levels of bent and linear triatomics (Jacobi DVR, masses × 16) | zero point and stretch or bend fundamentals 0.05 cm⁻¹ or better |
| Exact $J=1$ level of the linear bend | 0.004 cm⁻¹ |
| Residual error of the linear stretch for masses × 4 and × 16 | falls by 8, as $m^{-3/2}$ |
| Rotated symmetric and spherical tops: degenerate levels and summed intensities | 0.002 cm⁻¹, 0.002 km/mol |
| Mode phases, masses × 4 | 1e-8, $x$ to 0.02 cm⁻¹ |
| Water PBE0/def2-SVP, PySCF grid level 4, `step` 0.05 and 0.1 | fundamentals differ by up to 0.14 cm⁻¹ |
| Polynomial stretch, $h=0.1$ and $0.05$ | cubic and quartic errors drop by four, Richardson residuals below $10^{-13}$ Eh |
| A doubly degenerate pair reordered among four modes | Martin test retains the same two partners for all 24 permutations |
| An 80 cm⁻¹ quartic oscillator with a 200 cm⁻¹ window | fundamental dipole retains the analytic ground-state contribution to $10^{-13}$ e bohr |

The first reference set is the archived ORCA 7.0.0 output in
[`vpt2_orca7.json`](../benchmarks/data/vpt2_orca7.json). The table below
reports the replay with its stored geometries. Rerunning ORCA can change the
last digits and even the relative phases of the two-quantum moments.
The fresh audit further below holds the actual force field fixed to separate
such effects from differences in the vibrational solver. All entries use
RHF or UHF/def2-SVP. Values are maximum differences in cm⁻¹, except for
the moments in e bohr.

| | H₂O | H₂CO | NH₃ | NH₂ |
|---|---|---|---|---|
| Fundamentals | 0.0008 | 0.0011 | 0.0012 | 0.0010 |
| $x_{ij}$ | 0.0004 | 0.0006 | a | 0.0002 |
| Zero-point energy | 0.0001 | 0.0003 | 0.0009 | 0.0001 |
| $B_0$ | 1e-5 | < 1e-5 | 1e-5 | 1e-5 |
| Moments with two quanta | 4.4e-7 | 0.014 | a | 4.2e-7 |

Individual entries marked *a* depend on the basis within a degenerate pair.

### Formaldehyde and the PyVPT2 zero-point correction

At the geometry and settings of the
[public H₂CO test](https://github.com/philipmnel/pyvpt2/blob/ab6b5b8d8257a64a64308af0a759b8b7f7262110/pyvpt2/tests/test_h2co.py#L8-L46)
we use RHF, spherical 6-31G*, dimensionless step 0.05 and the given dihedral
of −179.9999893363°. The maximum internal gradient is $3.33\times10^{-5}$
Eh/bohr. For this comparison we preserve the input geometry and allow
`gradient_tol=1e-3`. Absolute discrepancies in the six harmonic frequencies,
deperturbed shifts and variational shifts are respectively at most
0.00011, 0.00019 and 0.00019 cm⁻¹. We compared published values and source
at the pinned revision without running Psi4.

| Contribution | Electrolites, cm⁻¹ |
|---|---:|
| Harmonic | 6408.508629 |
| Fourth-order potential | −2.482127 |
| Second order in the cubic potential | −72.414676 |
| Coriolis | +1.866862 |
| Watson | −3.076829 |
| Anharmonic shift | −76.106770 |
| Total | 6332.401859 |

The published shift is −77.2184 cm⁻¹. An isolated sign difference in the
constant term of a deperturbed Fermi-II triple accounts for the discrepancy.
The resonance screen flags only $(i,j,k)=(1,2,5)$ (zero-based), with
$|\Phi|=|\phi_{ijk}|=195.45827$, $|W|=69.10494$ and
$\omega_i+\omega_j-\omega_k=-167.74271$ cm⁻¹. Write $a,b,c$ for those
three frequencies and define

$$A=\frac1{a+b+c},\quad D=\frac1{a+b-c},\quad
E=\frac1{a-b+c},\quad F=\frac1{-a+b+c}.$$

For the perturbation $\Phi q_iq_jq_k$ the only state connected to the
vacuum is $|111\rangle$, with matrix element $\Phi/\sqrt8$. Its energy
contribution is $-\Phi^2 A/8$. In a spectroscopic-constant expansion the
three off-diagonal $x$ terms together contribute
$-\Phi^2(3A+D+E+F)/32$ at the vacuum. The constant must therefore be
$\Phi^2(-A+D+E+F)/32$. Removing the resonant $D$ from both pieces keeps
their sum unchanged. In the
[PyVPT2 Fermi-II branch, lines 504–554](https://github.com/philipmnel/pyvpt2/blob/ab6b5b8d8257a64a64308af0a759b8b7f7262110/pyvpt2/vpt2.py#L504-L554),
the regular branch at line 549 has the expected partial fractions.
The flagged branch at lines 512–515 gives the opposite sign for the
remaining constant after [normalization](https://github.com/philipmnel/pyvpt2/blob/ab6b5b8d8257a64a64308af0a759b8b7f7262110/pyvpt2/vpt2.py#L627-L634).
The predicted change in the shift is

$$\delta=\frac{\Phi^2}{16}(A-E-F)=-1.111517\ {\rm cm}^{-1}.$$

The diagnostic sum −77.218286 cm⁻¹ differs from the published value by
0.000114 cm⁻¹. Electrolites uses the resonance-free expression throughout.
Tests vary the detuning through zero, verify the pure $|111\rangle$ term,
and recover the same result from the vacuum matrix element. This analysis
is specific to the pinned implementation and a single nondegenerate triple.

For a device check we evaluated all 13 electronic Hessians and polar
tensors on an NVIDIA A100-SXM4-40GB. Against an independent CPU run the
largest differences were $1.84\times10^{-7}$ cm⁻¹ in harmonic frequencies,
$3.43\times10^{-4}$ cm⁻¹ in fundamentals, $8.15\times10^{-4}$ cm⁻¹ over
all retained transitions, and $6.10\times10^{-4}$ km/mol in intensities.
The GPU shift was −76.106817 cm⁻¹, within $4.74\times10^{-5}$ cm⁻¹ of the
CPU value. The vibrational solver used the same host implementation for both.
The CPU/A100 regression also covers RHF water and UHF NH₂ in def2-SVP.
As a hybrid control we relaxed hydrogen fluoride with PBE0/STO-3G and
grid level 3 on the CPU, then sampled the same geometry on both devices.
The maximum transition-energy difference was $3.1\times10^{-5}$ cm⁻¹.
The zero-point shift differed by $2.6\times10^{-6}$ cm⁻¹.

### Displaced Hessians and native ORCA 7.0.0 results

Both independent calculations use the above H₂CO geometry for 6-31G*.
The def2-SVP comparison uses the archived optimized geometry, with
maximum gradient $1.31\times10^{-9}$ Eh/bohr. Entries are shifts in cm⁻¹.

| Basis | $h$ | Electrolites RHF | ORCA 7 RHF |
|---|---:|---:|---:|
| 6-31G* | 0.100 | −76.138285 | −76.144292 |
| | 0.050 | −76.106770 | −76.131841 |
| | 0.025 | −76.098267 | −76.204234 |
| def2-SVP | 0.100 | −72.666641 | −72.670346 |
| | 0.050 | −72.636539 | −72.646474 |
| | 0.025 | −72.628711 | −72.654243 |

At $h=0.05$ ORCA produces identical shifts and fields at `FermiThreshold`
10 and 200 cm⁻¹. Using its masses, unprojected Cartesian Hessian and force
constants from `calc.vpt2`, the closed expression and oscillator matrix
give −76.13184096 and −72.64647436 cm⁻¹, each within $5\times10^{-7}$
cm⁻¹ of the respective native printout. The independent electronic
calculations use a rigid-motion projection. For 6-31G* replacing the full
eigenvectors with the projected ones in the native replay changes the
shift by only $10^{-5}$ cm⁻¹.

For 6-31G* the quartic part accounts for −0.025068 of the −0.025071 cm⁻¹
difference at step 0.05. We evaluated a separate tight RHF Hessian at
each of the 13 exact ORCA points, projected the Cartesian differences
into the same normal coordinates, and took the centered second
difference followed by the $1/32$ trace. The largest individual Cartesian
difference was $7.93\times10^{-8}$ Eh/bohr². Their combined contribution
was −0.025147 cm⁻¹ (−0.025161 on a second node). The corresponding
def2-SVP result was −0.010152
cm⁻¹ compared to the observed quartic difference of −0.010235 cm⁻¹.
The numerical sensitivity follows from division by $h^2$. Neither a
specific internal SCF threshold nor a unique source of the remaining
electronic differences has been established.

### ORCA 7.0.0 comparisons beyond the zero-point energy

1. **Two-quantum transition moments.** For both formaldehyde inputs we
   reconstructed the six displacement directions from the 12 displaced
   Hessian files. Differentiating them reproduces the signed cubic field
   to $1.1\times10^{-6}$ cm⁻¹. We projected the first and second dipole
   derivatives from `calc.vpt2` using those directions. The signs that map
   the resulting harmonic transition vectors to the final ORCA harmonic
   table are $(−,−,+,+,−,−)$ in def2-SVP and all negative in 6-31G*.
   This determination uses no overtone or combination-band data. Applying
   the same phases consistently to *every* tensor leaves physical intensities
   unchanged. A separate diagnostic multiplies only the projected dipole
   index by these signs, uses the raw unsymmetrized second derivative and
   omits cubic constants containing three distinct modes. For each set of
   21 ORCA moment norms the maximum residuals (e bohr) are

   | Basis | Full SI Eq. S2 | Two-mode | Two-mode, mixed phases |
   |---|---:|---:|---:|
   | def2-SVP | 0.01542 | 0.00550 | 4.97e-7 |
   | 6-31G* | 0.01614 | 4.82e-7 | 4.57e-7 |

   For example, the def2-SVP $(1,2)$ band gives 0.017456, 0.002969 and
   0.002038 e bohr respectively. The fresh ORCA run printed 0.002038,
   while the older archive contained 0.002969. This is evidence for a
   phase mismatch and omitted three-mode terms in these outputs. The
   underlying ORCA implementation was not inspected. The original
   `benchmarks.vpt2` phase fit is retained for the historical data only.
2. **Deperturbation.** Evaluating the $x$ formulas on each native field at
   `FermiThreshold 10` gives all 21 entries within $5\times10^{-6}$ cm⁻¹.
   At 200 the maximum differences are 3.34677 (def2-SVP) and 5.01034
   (6-31G*) cm⁻¹. Removing a divergent fraction in $x_{ik}$ or $x_{jk}$
   leaves a regular partner $\phi_{ijk}^2/[8(\omega_i+\omega_k-\omega_j)]$
   or its counterpart. Reversing the sign of just that partner in a
   diagnostic reproduces all 42 entries within $5\times10^{-6}$ cm⁻¹.
   The standard sign agrees with explicit matrix elements and the
   deperturbed PyVPT2 frequencies. These ORCA comparisons use a pure gap
   screen (`martin=0`), including more partners than the default Martin test.
3. **Variational step.** With `FermiThreshold 200` ORCA printed the
   deperturbed def2-SVP fundamental at 3017.98 cm⁻¹ for mode 5. The coupled
   Electrolites value at the same threshold is 3074.43 cm⁻¹. The output
   provides no evidence for an additional variational step in that run.
4. **NEARIR.** The original ORCA checks request `XTBVPT2 False` to keep
   RHF for the displaced derivatives. At `Delq 0.1` combination moments
   agree to $4.1\times10^{-6}$ e bohr. Maximum overtone differences are
   0.00302 (water) and 0.00604 (formaldehyde). Omitting partners with
   $\omega_k>1.8\,\omega_i$ as a diagnostic reduces them to
   $2.4\times10^{-6}$ and $1.9\times10^{-6}$ e bohr. This historical ratio
   fit selects the same partners on these two molecules as a signed gap
   $2\omega_i-\omega_k\ge0.002$ Eh. The latter alone also describes
   [49 controlled read-Hessian runs](M3_NEARIR_XTB.md#overtone-screen).
   The comparison script reports both. Neither filter enters the
   physical two-mode model. At
   `Delq 0.5` the largest combination residual is $7.1\times10^{-5}$ e bohr.
   The separate [default GFN2-xTB audit](M3_NEARIR_XTB.md#dipole-precision)
   quantifies the effect of the printed dipole precision at six steps.
5. **Linear HCN.** The [ORCA 7 manual, §5.20](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vpt2.html)
   explicitly lists linear molecules as unsupported. At the
   [pinned PyVPT2 cc-pVDZ geometry](https://github.com/philipmnel/pyvpt2/blob/ab6b5b8d8257a64a64308af0a759b8b7f7262110/pyvpt2/tests/test_hcn.py#L7-L35)
   ORCA recognized a linear top, produced four vibrational components
   and terminated normally. Replaying its force field with $\Gamma=0$
   gives −37.02844 cm⁻¹, consistent with −37.028 printed, and recovers
   all ten $x$ values within rounding. ORCA also printed NaN on every
   axis of $B_0$ and for several centrifugal distortion terms. Those
   entries cannot be used for validation. The independently computed
   bend shifts are −20.2022 cm⁻¹ here, −20.121 in ORCA and −19.8940 in
   the PyVPT2 test (tolerance 0.5). The independent Jacobi DVR test checks
   the linear-bend formula separately.

### HCN sensitivity to the electronic calculation

As a separate control, `--hcn-df` supplies an energy-only evaluator using
PySCF's analytic density-fitted RHF Hessian with full auxiliary basis
response. The published test specifies cc-pVDZ and omits the SCF integral
algorithm. With cc-pVDZ-JKFIT the independent harmonic values are
869.15872, 2421.45148 and 3645.13383 cm⁻¹, all matching to the printed
precision. The two stretch shifts agree to 0.00015 cm⁻¹ and the bend
shift is −19.9217 cm⁻¹, reducing the difference from 0.3082 to 0.0277.
Switching to def2-universal-JKFIT instead gives 869.7232 cm⁻¹ for the bend.
The close agreement with one fitting basis suggests an electronic
contribution. The precise original settings and remaining bend error are
unresolved. This callback supplies neither DF dipole derivatives nor a
general DF implementation of the VCD response.

DFT force fields have no native ORCA comparison in this set. We tested
fundamental intensities against exact oscillator eigenvectors. The VPT2
printouts above give no anharmonic fundamental intensities.

### Reproduction

The [second archive](../benchmarks/data/vpt2_zpe_orca7.json) contains the
native force-field data required for the zero-point and $x$ replay, projected
dipole derivatives, signed harmonic vectors and two-quantum norms. Its
`quartic_iijj_cm` contains only the entries needed for these energy checks.
For a full independent spectrum use `force_field`. The first five commands
below need no ORCA installation. Use `--gpu` with `--steps` to run the
electronic structure on a supported GPU.

```bash
python -m pytest -q tests/test_vpt2.py tests/test_harmonic_modes.py
python -m benchmarks.vpt2
python -m benchmarks.vpt2_zpe
python -m benchmarks.vpt2_zpe --steps .05 .1 .025
python -m benchmarks.vpt2_zpe --hcn-df

# Optional fresh native runs in a new scratch directory. ORCA is an absolute executable path.
run_dir=$(mktemp -d "$SCRATCH/vpt2.XXXXXX")
python -m benchmarks.vpt2_zpe --decks "$run_dir"
for job in "$run_dir"/*; do
    (cd "$job" && "$ORCA" calc.inp > calc.out) || exit 1
done
python -m benchmarks.vpt2_zpe --extract "$run_dir" > "$run_dir/replay.json"
python -m benchmarks.vpt2_zpe --archive "$run_dir/replay.json"
python -m benchmarks.vpt2_zpe --check-hessians "$run_dir"
```

The extraction checks version, echoed input, normal termination, tensor
order and symmetry, signed cubic reconstruction and equality of the force
fields at the two resonance thresholds. Keep the `calc_D*.hess` files for
the Cartesian replay. Phase signs can vary between independent ORCA runs.

## Sources

- M. Piccardo, J. Bloino and V. Barone,
  [Int. J. Quantum Chem. 115, 948 (2015)](https://doi.org/10.1002/qua.24931)
- P. R. Franke, J. F. Stanton and G. E. Douberly,
  [J. Phys. Chem. A 125, 1301 (2021)](https://doi.org/10.1021/acs.jpca.0c09526)
  and [supporting information](https://doi.org/10.1021/acs.jpca.0c09526.s001)
- M. Mendolicchio, J. Bloino and V. Barone,
  [J. Chem. Theory Comput. 17, 4332 (2021)](https://doi.org/10.1021/acs.jctc.1c00240)
  and [supporting information](https://doi.org/10.1021/acs.jctc.1c00240.s001)
- [ORCA 7 manual, sections 5.19.2 and 5.20](https://www.faccts.de/docs/orca/7.0/manual/)

The following references provide historical background.

- H. H. Nielsen, [Rev. Mod. Phys. 23, 90 (1951)](https://doi.org/10.1103/RevModPhys.23.90)
- J. K. G. Watson, [Mol. Phys. 15, 479 (1968)](https://doi.org/10.1080/00268976800101381)
  and [19, 465 (1970)](https://doi.org/10.1080/00268977000101491)
- J. M. L. Martin et al., [J. Chem. Phys. 103, 2589 (1995)](https://doi.org/10.1063/1.469681)
- V. Barone, [J. Chem. Phys. 122, 014108 (2005)](https://doi.org/10.1063/1.1824881)
- J. Bloino and V. Barone, [J. Chem. Phys. 136, 124108 (2012)](https://doi.org/10.1063/1.3695210)
