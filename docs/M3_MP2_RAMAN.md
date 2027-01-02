# Analytic static MP2 Raman scattering and first hyperpolarizability

For `auxbasis`, `c_os` and `c_ss` see the [RI-MP2 and spin-scaled
tensor and mode calculations](M3_MP2_RI_RAMAN.md).

The same conventional closed-shell MP2 Lagrangian gives the molecular
dipole, static polarizability, static first hyperpolarizability and
nuclear derivative of the polarizability. It also gives harmonic force
constants if requested. HF orbitals, pair amplitudes, frozen-core
separation and orbital multipliers all respond to the field.

```python
from benchmarks.mp2_vcd import MASS, reference
from electrolites import mp2_raman as rr

mf = reference(basis='cc-pvdz')    # or use mf.to_gpu()
a = rr.kernel(mf, mass=MASS, laser_nm=532.)
for w, s, rho in zip(a['frequency'], a['activity'], a['depolarization']):
    print(w, s, rho)

f = rr.tensors(mf, frozen=2)
b = rr.electric(mf)
print(b['beta'], b['beta_asymmetry'])
```

Use `electric` for the three electric derivatives alone and `tensors`
for the Cartesian Raman derivative as well. `kernel` includes the results
of [vibrations.raman_modes](M3_VIBRATIONS.md) and accepts a supplied
Hessian in Eh/bohr². An internally computed Hessian is returned as
`hessian`. All returned arrays are on the host.

| Key | Convention |
|---|---|
| `dipole`, `alpha`, `beta` | Negative first, second and third derivatives of the total energy with respect to a uniform electric field, in atomic units. No factorials. |
| `derivative` | $\partial\alpha_{xy}/\partial R_{Ai}$ in (atom, displacement, field, field) order, atomic units. |
| `alpha_asymmetry`, `beta_asymmetry` | Maximum residual under exchange of the first two field indices before symmetrization. |
| `response_residual`, `canonical_residual` | Maximum residual in the response solves and the input Fock residual, Eh. |
| `frequency`, `activity`, `depolarization` | Harmonic wavenumber in cm⁻¹, static Raman activity in Å⁴/amu and dimensionless depolarization ratio. |
| `stokes` | Relative Stokes weight for a specified positive `laser_nm` and `temperature` in K. This reweights a static response. |

Use a complete canonical real RHF determinant with a positive orbital gap,
without spatial symmetry adaptation, solvent or background field.
[Scalar ECPs](M3_MP2_ECP_RAMAN.md) are supported. Density fitting requires
an explicit [correlation fit](M3_MP2_RI_RAMAN.md).
An integer `frozen` counts the lowest
occupied orbitals. A cut through a degenerate shell is rejected.
[RI-MP2 and double-hybrid polarizability](M3_MP2_POLARIZABILITY.md)
and [frequency-dependent MP2](M3_MP2_DYNAMIC.md) serve different inputs.
The present in-core calculation uses the CPU for AO integrals. MO
integrals, density responses, contractions and solves use the array
backend of the reference. The memory check allows 22 real four-index
arrays, plus the first-order pair responses for the optional Hessian.
The exact peak also depends on the integral and linear algebra libraries.

## Differentiating the relaxed gradient

The derivation starts from the [stationary MP2 gradient](M3_MP2_VCD.md#electronic-response).
Work in an orthonormal frame $C\exp K$ with antisymmetric rotations.
Use zero internal rotations within the frozen, active occupied and
virtual blocks. The diagonal Fock blocks become full matrices.
Let $R(G,K)$ act on each of the four orbital indices of $G$. For
field directions $x,y$ the known part of the mixed derivative is

$$
 G_{xy}^{(0)}=\tfrac12 [R(G_x,K_y)+R(G_y,K_x)],\qquad
 h_{xy}^{(0)}=[r_x+\tfrac12[h,K_x],K_y]+(x\leftrightarrow y).
$$

An ordinary real coupled HF solve determines $K_{xy}$ from this explicit
Fock derivative. Add $R(G,K_{xy})$ and $[h,K_{xy}]$ to obtain the total
mixed derivatives. With $L$ the virtual particle minus occupied hole
action on both members of a pair, the amplitude equation is

$$
 D t_{xy}=v_{xy}+L(F_{xy})t+L(F_x)t_y+L(F_y)t_x .
$$

The two mixed terms remain present for repeated field indices.
For the correlation part $d$ of the relaxed density, $w$ the
antisymmetrized pair orbital gradient and $J_K$ the restricted
Coulomb-minus-half-exchange contraction, differentiate

$$
 [F,d]_{ik}=-w_{ik}/2,\qquad
 [F,d]_{ao}+2 J_K(G,d)_{ao}=-w_{ao}/2.
$$

Here $i,k$ are active and frozen occupied, $a,o$ are virtual and any
occupied. The same factored orbital Hessian solves the adjoints.
The [implementation](../electrolites/_mp2_raman.py) rotates the first
and second density derivatives back to the original frame. Thus the
dipole derivative and the second derivative of the nuclear gradient
can both use fixed AO operators. In particular,

$$
 -\partial_R\alpha_{xy}
 =D_{xy}:h_R+\Gamma_{xy}:G_R+D_x:r_{yR}+D_y:r_{xR}.
$$

Here $D$ denotes the full relaxed density and $\Gamma$ the symmetric
ERI density, including orbital relaxation. The integral derivatives
include the orthonormal nuclear connection. The last two terms are
necessary because the electric operator also moves with the basis.
The nuclear field energy is affine and contributes to the dipole only.
All six electric pairs use the same nuclear AO derivative integrals.
The optional Hessian shares [the VCD force-constant machinery](../electrolites/_mp2_vcd_hessian.py).

## Independent field and geometry calculations

[PySCF checks](../benchmarks/mp2_raman.py) reoptimize a real SCF in
each field, compute MP2 energies and use the independent PySCF MP2
gradient. The external scalar potential is differentiated on both AO
centers. Nine-point formulas along a normalized oblique field give
the dipole, polarizability, first hyperpolarizability and a full
Cartesian Raman projection. At a step of 0.003 au the maximum errors
are $1.08\times10^{-10}$, $1.17\times10^{-7}$, $3.56\times10^{-5}$
and $3.90\times10^{-8}$ au, respectively. The four systems are water
with and without O 1s frozen, distorted formaldehyde with frozen cores,
and all-electron hydrogen peroxide.

A gradient converged for geometry optimization can still limit second
differences. The benchmark optionally uses the original PySCF 2.13.0
gradient solve. For the tight control it rescales the linear right-hand
side by $10^7$, divides the solution by the same factor, increases the
iteration cap and checks the unscaled residual. This changes only the
serial reference program. With all other inputs fixed the maximum
Cartesian differences change as follows.

| Molecule | Default adjoint | Tight adjoint |
|---|---:|---:|
| H₂O | 0.0014006 | 3.88e−8 |
| H₂O, frozen | 0.0014290 | 3.90e−8 |
| H₂CO, frozen | 0.0035927 | 5.03e−9 |
| H₂O₂ | 0.0095527 | 3.05e−8 |

The tests also differentiate the static polarizability in a nuclear
direction, rotate degenerate methane orbitals, reflect a low-symmetry
molecule, translate a charged molecule and change isotope masses.

## ORCA 7.0.0

The [archive](../benchmarks/data/mp2_raman_orca7.json) contains 113 jobs.
One hundred compare the four systems in zero and signed fields along
three axes and three pair sums. The 25 energies, gradients and relaxed
dipoles per system give independent fourth-order stencils. The analytic
polarizability is also printed for the two all-electron systems, in
agreement with [section 5.21](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/electric.html).
Maximum differences are $2.36\times10^{-8}$ au for the direct
polarizability and $1.03\times10^{-5}$ for its field derivative.
Using the printed nine-decimal dipoles across all four systems gives
a maximum $\beta$ difference of 0.00127 au. Using gradients gives
a maximum Raman derivative difference of 0.000421 au.

For numerical differentiation, [the ORCA tutorial](https://www.faccts.de/docs/orca/7.0/tutorials/spec/IR.html)
recommends `NumFreq`. Use `NumFreq` with an explicit `%elprop Polar true`
for conventional all-electron MP2, leaving the simple keyword `Raman` out.
The full input, including the strict SCF and response controls, is in
the archive under `num-water-1`. Results for four successful calculations
are maximum absolute differences from the fully analytic spectrum.

| Molecule | Step, bohr | Derivative, au | Frequency, cm⁻¹ | Activity, Å⁴/amu | Activity with native Hessian |
|---|---:|---:|---:|---:|---:|
| H₂O | .00250 | 1.55e−5 | .00603 | .000270 | .000261 |
| H₂O | .00125 | 4.57e−6 | .00154 | .000095 | .000093 |
| H₂O₂ | .00250 | 7.08e−5 | .05380 | .000116 | .000109 |
| H₂O₂ | .00125 | 1.75e−5 | .01305 | .000027 | .000026 |

Reusing both printed tensors and the native Hessian gives agreement
within $2.51\times10^{-6}$ Å⁴/amu. The water geometry is a numerical
test point. Use the [stationary peroxide geometry](M3_MP2_VCD.md#reproducing-the-peroxide-spectra)
for interpreting a spectrum. The remaining nine jobs are a positive
RHF Raman control and eight expected failures. The [input and termination
checks](ORCA7_DISCREPANCIES.md#mp2-polarizability-and-the-raman-keyword)
distinguish those failures from valid property results.

## Reproduce

```sh
python -m benchmarks.mp2_raman
python -m benchmarks.mp2_raman --default-adjoint
python -m benchmarks.mp2_raman_orca
python -m benchmarks.mp2_raman_orca --gpu
python -m pytest -q tests/test_mp2_raman*.py
```

For new [native calculations](../benchmarks/mp2_raman_orca.py), run with
`--write ROOT`, using a fresh location. Run `orca calc.inp >calc.out 2>&1`
inside each subdirectory and record the integer return code in `status`
immediately after each job, including the expected failures. Extract
with `--read ROOT --save results.json`.
