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
because it signals a change of the SCF state.

- `step=0.05` is $h$. `extrapolate=True` adds $2h$ and removes the $h^2$ error.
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

## Resonances

A term $\omega_i+\omega_j\approx\omega_k$ is resonant if the gap $\Delta$ is
below `window` (200 cm⁻¹) and $W^4/\Delta^3$ is at least `martin` (1 cm⁻¹).
Here $W=\phi_{iik}/4$ or $\phi_{ijk}/\sqrt8$, as in the
[test of Martin et al.](https://doi.org/10.1063/1.469681). For degenerate
modes $W^2$ is summed over the set.

A Van Vleck transformation removes all other terms. Resonant terms leave the
sums above (`deperturbed`) and couple the levels in an effective Hamiltonian,
which is diagonalized (`energy`, `intensity`). This matrix also keeps the
second-order couplings $K$, including Darling–Dennison terms, if
$K^2/\Delta\ge$ `shift`. Couplings between degenerate levels are always kept.
They give the $l$ structure of symmetric tops.

`window=0` is VPT2 without resonance treatment. With `quanta=2` a level with
two quanta can miss a partner with three. `incomplete` lists the levels with a
direct missing partner. Use `quanta=3` for them. Intensities are not available
for levels that are mostly of three-quanta character.

## Intensities

The same transformation acts on the dipole surface. Moments of fundamentals
are complete to second order, with $\mu_{ij}$, $\mu_{iij}$, cubic, quartic and
Coriolis contributions. Moments with two quanta are complete to first order:

$$\langle1_i1_j|\mu|0\rangle=\tfrac12\mu_{ij}+\tfrac14\sum_k\phi_{ijk}\mu_k
\left[\frac1{\omega_i+\omega_j-\omega_k}-\frac1{\omega_i+\omega_j+\omega_k}\right],$$

with an extra factor $1/\sqrt2$ for $i=j$. The integrated absorption is
proportional to $E|\langle f|\mu|0\rangle|^2$ at the anharmonic energy.

`nearir(ff)` is the semidiagonal model: harmonic frequencies and the
expression above restricted to cubic constants with at most two different
modes. `all_modes=True` removes the restriction. A gap below 10 cm⁻¹ raises an
error.

## Rotational constants

`rotational_e`, `rotational_0` and `alpha[mode, axis]`, defined by
$B_v=B_e-\sum_i\alpha_i(v_i+\tfrac12)$, contain the inertia, Coriolis and cubic
terms. Coriolis terms between degenerate modes are left out of `alpha`. They
cancel in $B_0$. `mean_q` holds $\langle q_i\rangle_0$.

## Supported range

- Real RHF/RKS and UHF/UKS in vacuum on the CPU or GPU, with LDA, GGA and
  global hybrids. These are the references of the analytic
  [VCD response](M3_VCD.md), which supplies the Hessian and polar tensor from
  one set of response equations. ECPs, density fitting, solvent, meta-GGA,
  range-separated and nonlocal functionals raise an error. The `evaluate`
  interface can supply them.
- Diatomic and polyatomic molecules at a minimum: asymmetric, symmetric,
  spherical and linear tops.
- The maximum internal force must be below `gradient_tol` ($10^{-5}$ Eh/bohr).
- Second-order theory fails for large amplitudes. RHF/6-31G ammonia, with a
  low inversion barrier, gives a negative overtone energy.
- Property averages (shieldings, g- and A-tensors), centrifugal distortion and
  a restart of partial force fields are not included.
- The basis has all states up to `quanta` + 3 quanta. The largest tested
  molecule has 9 modes.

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
| Water PBE0 at `step` 0.05 and 0.1 | fundamentals differ by up to 0.14 cm⁻¹ |

RHF or UHF/def2-SVP against ORCA 7.0.0 at the same geometry, masses and step
(largest difference, cm⁻¹, moments in e bohr):

| | H₂O | H₂CO | NH₃ | NH₂ |
|---|---|---|---|---|
| Fundamentals | 0.0008 | 0.0011 | 0.0012 | 0.0010 |
| $x_{ij}$ | 0.0004 | 0.0006 | a | 0.0002 |
| Zero-point energy | 0.0001 | 0.0003 | 0.0009 | 0.0001 |
| $B_0$ | 1e-5 | < 1e-5 | 1e-5 | 1e-5 |
| Moments with two quanta | 4e-7 | 0.014 b | a | 4e-7 |

a: depends on the arbitrary axes of degenerate modes. b: see below.

The open [PyVPT2 tests](https://github.com/philipmnel/pyvpt2) list RHF values
for water, formaldehyde and HF. Harmonic frequencies agree to 0.003 and
anharmonic shifts to 0.004 cm⁻¹. This includes the deperturbed and variational
$\nu_5$ of formaldehyde. The published zero-point correction of formaldehyde
(-77.22 cm⁻¹) differs from ours (-76.11) by 1.1 cm⁻¹. The reason is not
established. ORCA agrees with our zero-point energy of
formaldehyde in def2-SVP. For HCN the PyVPT2 bend shift
is -19.89 and ours -20.20 cm⁻¹ (stated tolerance 0.5). The exact $J=1$ check
above supports our bend formula.

Run `python -m benchmarks.vpt2` for these numbers. It needs no ORCA.

## Differences from ORCA 7

1. **VPT2 moments of formaldehyde.** The cubic constants and first and second
   dipole derivatives in the ORCA force-field file agree with ours. The printed
   moments of bands with two quanta do not. All 21 follow to 5e-7 from the
   equation above after two changes: constants $\phi_{ijk}$ with three
   different modes are left out, and the dipole derivatives of two modes have
   the opposite phase to the force constants. The phase pattern was fitted.
   Water and NH₂ have no nonzero $\phi_{ijk}$ with three modes and agree fully.
   A physical moment cannot depend on mode phases, and our expression has the
   correct order against exact diagonalization. The largest effect is
   $\nu_1+\nu_2$ in zero-based ORCA numbering: 14.6 instead of 0.4 km/mol.
2. **Deperturbation.** With `FermiThreshold 200` the ORCA constants
   $x_{ik}$ and $x_{jk}$ of a resonance $\omega_i+\omega_j\approx\omega_k$ differ
   by up to 3.3 cm⁻¹. The difference equals a sign change of the regular
   partner term $\phi_{ijk}^2/8(\omega_i+\omega_k-\omega_j)$: with it all 21
   constants agree to 0.0006 cm⁻¹. Our deperturbed constants match the explicit
   matrix elements and the PyVPT2 values. The default threshold (10 cm⁻¹) did
   not trigger this in the test molecules.
3. **GVPT2.** In the same run ORCA printed deperturbed fundamentals
   (3018.0 cm⁻¹ for $\nu_5$) without a variational step. The coupled level here
   is 3074.4 cm⁻¹.
4. **NEARIR.** Combination bands agree to 4e-6 e bohr at `Delq 0.1`. The
   default `Delq 0.5` changes moments by up to 7e-5. Some overtones differ:
   the ORCA values lack the $\phi_{iik}$ term of high-frequency modes $k$ (all
   of them with $\omega_k>1.8\,\omega_i$ in water and formaldehyde). The rule in
   ORCA is not established. Its default uses GFN2-xTB derivatives, which are
   available here only through `evaluate`.
5. Linear molecules are not supported by ORCA.

Not compared: DFT force fields with ORCA, and anharmonic intensities of
fundamentals, which ORCA does not print.

## Sources

- H. H. Nielsen, [Rev. Mod. Phys. 23, 90 (1951)](https://doi.org/10.1103/RevModPhys.23.90)
- J. K. G. Watson, [Mol. Phys. 15, 479 (1968)](https://doi.org/10.1080/00268976800101381)
  and [19, 465 (1970)](https://doi.org/10.1080/00268977000101491)
- J. M. L. Martin et al., [J. Chem. Phys. 103, 2589 (1995)](https://doi.org/10.1063/1.469681)
- V. Barone, [J. Chem. Phys. 122, 014108 (2005)](https://doi.org/10.1063/1.1824881)
- J. Bloino and V. Barone, [J. Chem. Phys. 136, 124108 (2012)](https://doi.org/10.1063/1.3695210)
- [ORCA 7 manual, sections 5.19.2 and 5.20](https://www.faccts.de/docs/orca/7.0/manual/)

The formulas were derived with the Van Vleck transformation and checked
numerically. The articles are cited for the method, not as the source of
individual equations.
