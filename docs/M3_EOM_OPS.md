# Absorption and natural circular dichroism from EOM-EE-CCSD

Use the two transition directions of a biorthonormal pair, including
the unrelaxed CCSD ground-state Λ. For a spin-conserving solution
`mc` from [DF-UCCSD](M3_UEOM_PROPERTIES.md), the following gives
length, velocity, second-order multipoles and both helicities of the
finite-wavelength interaction.

```python
from electrolites import eom_ops, ops, ecd
import numpy as np

p = mc.eomee_properties(nroots=3, with_density=True)
s = eom_ops.analyze(mc, p, semiclassical=True)
print(s['energy_ev'], s['f_velocity'], s['R_semiclassical_cgs'])
grid = np.linspace(0, max(s['energy_ev']) + 2, 1001)
absorption = ops.spectrum(s, grid, model='second', gauge='velocity')
cd = ecd.spectrum(s, grid, gauge='semiclassical')
```

For restricted singlets obtain `_, p` from
`eom_gpu.eomee_singlet_properties(mc, nroots=3, with_density=True)`.
Use the same CC object that produced `p`. The frozen masks select the
active orbitals separately for each spin. CVS projections that supply
both ordered densities work in the same way. To contract external
states in the original spherical AO basis, pass the two real,
spin-summed arrays to
`eom_ops.from_ao(mol, energy, dm_0k, dm_k0, semiclassical=True)`.
Each array has shape `(nroots, nao, nao)`. Excitation energies are in
Hartree and must be positive. The two directions must be normalized
by the solver. Both have zero charge, including the AO overlap.

The molecular integrals and angular quadrature are shared with
[one-photon spectroscopy](M3_OPS.md). NumPy and CuPy contractions
return NumPy arrays. `analyze` follows the CC singles amplitudes by
default. Set `gpu=True` or `False` to select a device explicitly.
This implementation covers real, all-electron spin-conserving
transitions. It does not include spin flips, solvent local fields,
ground-state orbital relaxation or a time-dependent CC response
correction. For coincident roots use a complete biorthonormal manifold
and sum its strengths. Individual members can depend on the chosen basis.

## Excited initial states

For a pair of spin-conserving roots from the **same** solve, including
the same core projection if present, use their two left and right
vectors in the same orbitals. The scalar right amplitudes `p['r0']`
include the effect of ground-state Λ. Request `with_density=True` from
the solver as above. No new CC or Lambda solve is needed.

```python
lines = eom_ops.transient(mc, p, initial='all', semiclassical=True,
                          return_density=True)
print(lines['initial'], lines['final'], lines['energy_ev'])
print(lines['f_length'], lines['R_semiclassical_cgs'])
```

`initial=1` selects the first root in input order. The returned
one-based labels keep that order even though lines are sorted by
increasing positive energy gap. Pairs within $10^{-8}$ Hartree are
listed in `skipped_pairs` and omitted. If there are no positive lines,
the function raises a `ValueError`. Use the same spectral broadening
routines as for the ground state. Neither populations nor stimulated
emission enter these line strengths.

For a line from $i$ to $j$, `dipole_ij` is $\langle L_i|\bar\mu|R_j\rangle$.
`dipole_ji` reverses the state labels. Likewise `dm_ij` and `dm_ji`,
when requested, each give two spin blocks in active MO order.
They need not be transposes. The spin blocks can have different
numbers of orbitals. Restricted singlets use the spin-adapted metric,
including the multiplicities of packed off-diagonal doubles. The
overlap matrix of left and right vectors must equal the identity
within $10^{-8}$. Tighten the eigensolver tolerance for close roots.

Write $\gamma(T,L)$ for the nonsymmetric CCSD density without
reference occupations. Define $G(T,L)=\gamma(T,L)-\gamma(T,0)$ to
remove the unit reference bra. For distinct biorthogonal states,

$$D^{ij}=G(T,Z)+\tfrac12[G(T+R_j,L_i)-G(T-R_j,L_i)],$$

where $R_j$ in the derivative contains only singles and doubles,
$Z_2=r_{0j} L_{2i}$ and
$Z_{1,ia}=r_{0j} L_{1,ia}+\sum_{jb} L_{2,ijab}R_{1,jb}$ in
spin orbitals. Commuting the excitation operator to the left of
the transformed one-body operator gives the derivative and the
remaining de-excitations $Z$. Its scalar overlap term vanishes
between exactly orthogonal roots. In finite precision this evaluates
the fluctuation operator $\bar O-\langle\Phi|\bar O|\Phi\rangle I$,
with $\bar O=e^{-T}O e^T$ and reference determinant $\Phi$.
It preserves zero transition charge without mixing the eigenvectors.
On the three-electron device example the residual overlap of two
roots was $1.245\times10^{-10}$, unchanged between $10^{-11}$ and
$10^{-15}$ requested convergence tolerances. The same residual
appeared in the direct occupied diagonal elements. Evaluating the
fluctuation operator in the determinant basis reduced the maximum
difference to $1.12\times10^{-16}$. Both checks use the unmodified
solver roots.

The polarization extracts the derivative
exactly since the one-body density is at most quadratic in $T$.
This is an unrelaxed EOM matrix element.

[Determinant tests](../tests/test_eom_esa.py) evaluate the two
matrix elements with explicit exponentials of excitation operators.
They cover physical two-, three- and four-electron systems, a frozen
virtual on only one spin, and arbitrary non-Hermitian amplitudes
with five electrons in nine spin orbitals. Independent changes of
phase and scaling leave the line strengths invariant. In the
two-electron test, complete CI gives all 15 lines between the lowest
six excited states at fixed spin projection. Maximum absolute
differences are $6.35\times10^{-12}$ Hartree for gaps,
$3.43\times10^{-11}$ for oscillator strengths and
$7.81\times10^{-12}$ atomic units for rotatory strengths.

## Signs and normalization

The AO convention is $D_{pq}^{0k}=\langle 0|a_q^\dagger a_p|k\rangle$.
Both raw matrix elements use $\mathrm{Tr}(O D)$. Fields with suffix
`_0k` and `_k0` give these two orderings, including the signs of
`velocity`, `angular_momentum` and `quadrupole_velocity`. As in OPS,
the electric dipole here is the position operator and velocity denotes
the real gradient matrix. To form products, transpose the reverse
density into the same orientation as the forward density. This
changes the sign for operators odd under transpose. Denote the
resulting moments by subscripts A and B. Then

$$
 f_L=\frac{2\omega}{3}d_A\cdot d_B,\quad
 f_V=\frac{2}{3\omega}v_A\cdot v_B,\quad
 R_V=\frac{v_A\cdot m_B+v_B\cdot m_A}{4\omega},
$$

where $m$ is the real $r\times\nabla$ moment. $R_L$ replaces $v/\omega$
by $d$. The directional absorption tensor in each gauge is the
symmetrized Cartesian product with trace $3f$. Every dipole interference
term in the second-order expansion uses the same symmetric ordering.
The code retains signs, including negative intensities of an approximate
non-Hermitian model. There is no least-squares adjusted origin for the
indefinite product. The velocity rotatory strength and full second-order
velocity strength are invariant to moving the origin. Length rotatory
strengths may depend on it in a finite basis.

At $k=\alpha\omega$, let A and B now denote the two complex transverse
amplitudes in a direction n. The contractions replacing the ordinary
norm and helicity difference are

$$\operatorname{Re}(A^*\cdot B),\qquad
 n\cdot\operatorname{Im}(A^*\times B).$$

Average both over directions and divide by $\omega k^2$ in the
Fourier-gradient convention of [OPS](M3_OPS.md#full-plane-waves-and-scope).
The second result is `df_semiclassical`. Its conversion to an effective
rotatory strength [uses the full left-minus-right difference](M3_OPS_ECD.md).
Taking $B=A$ recovers the one-density formula without an extra factor.
All products are unchanged by reciprocal rescaling of the two roots.
Direct cross products retain sensitivity when one direction is nearly dark.

## Independent checks

[Small asymmetric H₄ systems](../benchmarks/eom_ops.py) use a minimal
basis to keep the complete determinant calculation feasible. These
geometries serve as algebraic tests. No structural stability is assumed.

- With two electrons, EOM-CCSD spans the full excitation space. Six
  spin-conserving roots of an unrestricted calculation, including two
  dark triplets, agree with full CI in the same basis. Restricted
  calculations use singlets only.
- For the three- and four-electron systems the CPU tests evaluate
  creation and annihilation operators on the complete occupation basis
  and form both transformed densities independently of the CC RDM
  code. The dense CPU Jacobian is only for these small tests.
- The [operator tests](../tests/test_eom_ops.py) compare direct products
  with the difference of the two quadratic forms for A+B and A−B.
  They include separate frozen masks, a 0.00073 Hartree line, origin
  shifts, signed reciprocal rescalings up to 10⁶ and an almost dark
  reverse transition. Explicit circular projections use the numerical
  molecular grid with 72 directions, independently of the analytic
  Fourier pairs and Lebedev grid.

## ORCA 7.0.0 diagnostics

The [ORCA 7 OPS notes, item 8](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/ops.html#notes)
limit EOM-CCSD to electric dipoles in the length form. Additional
tables printed in response to explicit requests are diagnostics outside
that documented scope. [Earlier ADC(2) tests](ORCA7_DISCREPANCIES.md#left-and-right-adc2-rotatory-strengths)
also found a discrepancy specific to a mixed CD table. The EOM example
below has exact left and right states available through full CI.

The [archived input decks and tables](../benchmarks/data/eom_ops_orca7.json)
retain all reported transition directions and distinguish error termination,
printed zeros and complete spectra. The [replay](../benchmarks/eom_ops_orca.py)
does not adjust the native values. The comparison uses H₄²⁺ for which the
two-electron full-CI reference fixes all transition products, even if
the EOM eigenvectors use different normalizations.

### Velocity and CD in AUTOCI

The STO-3G singlet calculation (`eom2`) has three excitation energies
within 2.49×10⁻⁶ eV and length-gauge oscillator strengths within 9.41×10⁻⁹
of full CI. The printed left, right and left-right velocities and CD
strengths are zero to the table precision. The first line illustrates
the mismatch. Rotatory strengths are in 10⁻⁴⁰ cgs.

| Method | Energy (eV) | Length f | Velocity f | Velocity R | Full R |
|---|---:|---:|---:|---:|---:|
| Full CI | 15.588142 | 0.680008 | 0.369294 | −1.20984 | −1.20982 |
| AUTOCI left-right | 15.588140 | 0.680008 | 0 | 0 | 0 |
| MDCI left-right | 15.588140 | 0.679998 | 0.369289 | −1.20988 | −0.60495 |

Changing the AUTOCI guess to ORBEDIFF and reflecting the x coordinates
independently reproduce the zeros. The single-root 6-31G case (`large1`)
also prints zero velocity strength against 0.374732 from full CI.
Symmetrizing each transition density would preserve the electric
length moment and annihilate the antisymmetric velocity and magnetic
operators. This is one algebraic way to reproduce the pattern. The
internal AUTOCI contraction is unknown.

### Left-right circular normalization in MDCI

With `KCOpt KC_AOBLAS` and `DoLeft true`, the output identifies
`exact LHS`. All six left-right velocity rotatory strengths agree
with full CI within 0.000196. The full semiclassical left-right CD
table gives approximately half the full-CI values.

| Basis | Root | Full CI | MDCI left-right |
|---|---:|---:|---:|
| STO-3G | 1 | −1.20982 | −0.60495 |
| | 2 | 9.43143 | 4.71578 |
| | 3 | 4.50335 | 2.25171 |
| 6-31G | 1 | −0.82236 | −0.41115 |
| | 2 | 16.84219 | 8.42158 |
| | 3 | −12.92410 | −6.46175 |

The ratio is 0.499965–0.500034. In the **separate** left and right
tables the ratio of full to velocity CD is 0.99994–0.99999. Reflection
reverses the sign while preserving the factor in the product. For the
same inputs the ORCA CIS control and independent CIS calculation agree
within 0.00035 in full CD. The numerical real-space current integral
for the full-CI states agrees with the analytic full rotatory strength
within 2.51×10⁻⁹ atomic units. These controls point to a convention or
normalization issue specific to the tested product table. There is no
factor-of-two correction applied to the computed spectrum or archived rows.

### Root count in AUTOCI

For the 6-31G cation with two electrons, changing only `NRoots` gives
the following singlet results. The full-CI gaps are 16.865663, 23.393205
and 27.098303 eV.

| Requested | Printed excitations (eV) | Largest absolute reference component |
|---:|---|---:|
| 1 | 16.865661 | 0.02433 |
| 2 | 0, 16.865661 | 2.95×10⁵⁷ |
| 3 | 0, 0, 16.865661 | 4.19×10⁵⁹ |

The three calculations reported convergence on both sides and normal
termination. Zero-energy states cannot correspond to the lowest singlets
of the full-CI problem. The repeated positive line and very large
reference components also rule out a mere reordering. The doublet
H₄⁺ controls and ORBEDIFF neutral calculation include additional zero
roots. The neutral three-root CIS-guess run failed diagonalization
with code −5, even though the launcher returned zero. The benchmark
retains each of these observations separately and excludes affected
spectra from the precision comparison.

```sh
python -m benchmarks.eom_ops
python -m benchmarks.eom_ops --gpu
python -m benchmarks.eom_ops_orca --numerical
python -m benchmarks.eom_ops_orca --orca /path/to/orca --root /fresh/dir --jobs 2
pytest -q tests/test_eom_ops.py tests/test_eom_ops_gpu.py
pytest -q tests/test_eom_esa.py tests/test_eom_esa_gpu.py
```
