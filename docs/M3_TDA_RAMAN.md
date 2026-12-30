# Static Raman tensors and first hyperpolarizability of a CIS or TDA state

Use these functions for **one isolated electronic state** on a real,
closed-shell RHF or RKS reference. The static field probes the energy
of that state at fixed nuclei. The harmonic Raman calculation describes
vibrations on its own potential energy surface. For a stable full X/Y root use
[td_response](M3_TD_RAMAN.md). For frequency-dependent
scattering through several electronic states see [resonance
Raman](M3_RRAMAN.md).

## A minimum on the first singlet surface of LiH

```python
from pyscf import gto, scf
from electrolites import tda_response, vibrations

mol = gto.M(atom='Li 0 0 0; H 0 0 3.5565324453466354',
            unit='Bohr', basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
td = mf.TDA().set(singlet=True, nstates=6, conv_tol=1e-10, lindep=1e-16).run()
r = tda_response.raman(td, state=1, mass=[6.941, 1.008], laser_nm=785.)
print(r['gradient'], r['frequency'], r['activity'], r['depolarization'])
print(r['derivative'][1, 2, 2, 2], r['hyperpolarizability'][2, 2, 2])
d = vibrations.raman_modes(mol, r['hessian'], r['derivative'], mass=[6.941, 2.014])
print(d['frequency'], d['activity'])
```

The first calculation gives 840.59 cm⁻¹, activity 1594.45 Å⁴/amu and
depolarization ratio 0.0749245. The H-z derivative of $\alpha_{zz}$
is −31.843367 bohr² and $\beta_{zzz}$ is −4575.542 atomic units.
Reusing the tensors with deuterium gives 631.19 cm⁻¹ and 899.01 Å⁴/amu.
At the fourth singlet minimum (3.6205580917701528 bohr, `state=4`),
the original masses give 838.87 cm⁻¹, 67.70 Å⁴/amu and 0.0832794.
The largest gradient at either geometry is below 1.47e−8 Eh/bohr.
These are finite-basis HF/def2-SVP results for the
[IR stationary points](M3_TDA_IR.md#lih-example).

## Choosing the calculation

* `tda_response.hyperpolarizability(td, state=1)` returns $\beta_{ijk}$
  in atomic units, shape `(3, 3, 3)`. It needs no nuclear derivatives.
* `tda_response.raman_derivative(td, state=1)` returns a dictionary.
  `derivative[A, x, i, j]` is $\partial\alpha_{ij}/\partial R_{Ax}$
  in bohr². `hyperpolarizability`, `dipole_dipole` (the static
  polarizability), `dipole_derivative`, `dipole`, `gradient` and
  `energy` are **total excited-state** quantities in atomic units.
* `tda_response.raman` adds `hessian`, signed `frequency` in cm⁻¹,
  mass-weighted `modes`, `tensor`, `activity` and `depolarization`.
  Use `hessian=` to supply a matching total excited-state Cartesian
  Hessian in Eh/bohr². The finite-field method also evaluates the
  unperturbed curvature in the joint response. Check stationarity
  and signed frequencies before interpreting a spectrum.
* The [mode projection and units](M3_VIBRATIONS.md#raman-activities)
  follow the [ORCA Raman conventions](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vibrations.html).
  `laser_nm` adds relative `stokes` weights at `temperature` in K.
  Changing the laser leaves the static tensor fixed. Sum activities
  within a degenerate vibrational subspace.

`state` is one-based in the supplied converged roots. `root_number`
is its one-based energy rank in the complete same-spin response space.
Use `origin` in bohr. For $E=E_{\rm SCF}+\omega_s$ and the field
convention $h(F)=h+F\cdot(r-O)$ with its nuclear counterpart,

$$
\mu_i=-E_{F_i},\quad \alpha_{ij}=-E_{F_iF_j},\quad
\beta_{ijk}=-E_{F_iF_jF_k},\quad D_{Ax,ij}=-E_{R_{Ax}F_iF_j}.
$$

The domain follows the [TDA Hessian](M3_TDA_HESSIAN.md) and
[mixed response](M3_TDA_IR.md). Both spin sectors, vacuum and
[LR-C-PCM](M3_TDA_CPCM.md) with Gaussian or point solute potential are
supported. Ground-state charge response always uses the static
dielectric. Transition charges use the selected equilibrium or optical
response. The field couples directly only to the solute. Keep the
cavity support and AO rank fixed. Use a field-free reference, all
orbitals, conventional integrals and no symmetry filter. Density
fitting, custom field-dependent Hamiltonians, electronic degeneracies,
complex orbitals, optical dispersion and full TD are outside these
three functions.

## CIS at zero field

The RHF default (`method='analytic'`) uses one electronic solution.
The [implementation](../electrolites/_cis_raman.py) propagates three
first derivatives and six independent second derivatives with the
ordinary product rule. All fields share an LU factorization of the
charge response and one complete CIS spectrum. A root is accepted
only after testing the input residual, energy, overlap and separation.
Use its phase-aligned spectral vector for both response orders and
the adjoint. The original TD object remains unchanged.
`input_root_residual` and `root_residual` report the supplied and
refined errors. An unconverged or mismatched root still fails.

Let $o,v$ hold occupied and virtual columns, $D_0=2oo^T$ and $F$
denote the SCF Fock matrix. Let $G$ be the RHF charge map $J-K/2$
and $T$ the transition map $2\delta_s J-K$ with $\delta_s=1$ for a
singlet and 0 for a triplet. Include the respective solvent response
in each Coulomb term. The parallel orbital frame has
$o_i=v k_i$, $v_i=-o k_i^T$, and

$$
o_{ij}=v k_{ij}-\tfrac12 o(k_i^Tk_j+k_j^Tk_i),\qquad
v_{ij}=-o k_{ij}^T-\tfrac12 v(k_i k_j^T+k_j k_i^T).
$$

Solve each differentiated $v^TFo=0$. The normalized excitation $X$
has virtual rows and occupied columns. With $P=vXo^T$ the eigenproblem
and second normalization constraint are

$$
F_{vv}X-XF_{oo}+v^TT(P)o=\omega X,\qquad
X:X_{ij}=-X_i:X_j.
$$

The response sums over all other singlet or triplet eigenvectors.
For the orbital multiplier $Z$, write
$\Delta=vXX^Tv^T-oX^TXo^T+\operatorname{sym}(vZo^T)$ where
$\operatorname{sym}(A)=(A+A^T)/2$. Differentiate

$$
F_{vv}Z-ZF_{oo}+4v^TG(\Delta)o+
2[(v^TT(P)v)^TX-X(o^TT(P)o)^T]=0 .
$$

The weighted density is the symmetric part of
$S^{-1}[F(D_0+\Delta)+G(\Delta)D_0+T(P)P^T+T(P)^TP]$.
The reference $\Delta$ and weighted density are checked against the
existing relaxed gradient. Differentiate that gradient twice at fixed
nuclei. The field-independent two-electron kernel is bilinear, so four
sets of first nuclear derivative potentials suffice, one reference and
one for each field. Include both terms involving the explicit derivative
of $r-O$. Contracting $-(r-O)$ with $(D_0+\Delta)_{ij}$ gives $\beta$.

## RKS and an independent field path for RHF

RKS defaults to `method='finite_field'` and `step=0.0005` atomic units.
An explicit positive `step` selects the same method on RHF. At
$\pm h,\pm h/2$ along each Cartesian direction, [reoptimize the
SCF](../electrolites/_tda_field.py) and diagonalize the full TDA
operator. Each of these 12 calculations starts from the unperturbed
orbitals. Match the state by spin-adapted determinant overlaps,
including occupied and virtual rotations. Reject an overlap below
0.98, a change of spectral rank, too small a gap or an invalid SCF.

Differentiate the analytic polarizability and the atomic polar tensor,
including the derivative of the bias Hamiltonian in the mixed block.
Extrapolate two centered differences as $(4D(h/2)-D(h))/3$. This
requires XC derivatives through fourth order (host LibXC with LXC
enabled), and avoids fifth derivatives of the functional. For both
backends, `derivative_asymmetry` and `beta_asymmetry` give permutation
defects before symmetrization. The analytic Cartesian derivative stores
the six independent field pairs by construction. Inspect
`minimum_overlap`, `field_separation`, `scf_residual`,
`derivative_correction` and `beta_correction` on field runs.
The corrections measure the change from the half-step result. Repeat
with a different step near a small gap.

The dense orbital and TDA responses use the [same memory
controls](M3_TDA_HESSIAN.md#memory-and-cost) as the Hessian. The
estimates are incremental. Allow additional memory for SCF, library
and grid caches. On GPU use GPU4PySCF SCF and TDA objects. The
electronic contractions stay on the selected device apart from the
integrals, XC, field SCF DIIS and gradient work listed under `host_terms`. Normal modes
and returned arrays are on the host.

## Independent checks

1. The [two-primitive reference](../benchmarks/cis_single_channel_reference.py)
   differentiates the reoptimized energy at 45 decimal digits.
   A transverse displacement rotates the axial polarizability.
   Including that rotation checks every Cartesian component in 11
   diatomics and both spin sectors. On CPU the maximum absolute
   differences are 4.82e−11 bohr² for the Raman derivative and 3.64e−10
   atomic units for $\beta$. A one-configuration triplet has no axial
   third field derivative.
2. [Independent ORCA 7.0.0 probes](../benchmarks/cis_raman_orca.py)
   use the [113 field records](../benchmarks/data/cis_raman_orca7.json)
   together with the earlier water field and LiH IR archives. Each
   signed probe is checked against the reference determinant using
   exported orbitals. Take the negative field curvature of the
   gradient, and the positive curvature of the relaxed dipole.
   Use six directions, three steps and Richardson extrapolation.
   For LiH S₁ and S₄ the largest derivative discrepancy is
   1.48e−4 bohr². An independent displacement and field difference of
   $\mu_z$ agrees with the two H-z derivatives within 1.27e−5 bohr².
   For H₂O S₁, S₂ and T₁ the largest error is 0.0113 bohr² on a scale
   up to 320. The largest $\beta$ error over all five states is 0.026
   atomic units. These checks use ORCA gradients and dipoles. See the
   [distinct frequency-job issue](ORCA7_DISCREPANCIES.md#dipole-derivatives-in-excited-state-frequency-jobs).
3. Independently reoptimize both the nuclear displacements and the
   electric perturbations. Compare the derivative of $\alpha$ along
   nine nuclear directions and the curvature of the gradient and
   dipole along six field directions. Three steps and two signs give
   90 solutions per case. The 15 cases below include two spin sectors,
   different dielectrics, both potentials, range separation and a
   τ meta-GGA. Use the same quadrature at every displacement. The
   small grids are derivative tests. They are too coarse for a
   converged spectrum.

Across 1,350 reoptimizations the smallest determinant overlap was
0.999889. The two derivative routes agree with the direct result to
1.65e−6 and 1.58e−5 bohr² respectively, and the dipole curvatures with
$\beta$ to 7.70e−5 atomic units. Translation residuals stay below
1.55e−10 bohr². The gradient, dipole derivative and polarizability match
the joint IR response to 4.84e−13 in the respective atomic units.

Across the same 15 unperturbed A100 evaluations the largest CPU–GPU
differences in the derivative and $\beta$ were 2.74e−6 bohr² and
1.91e−6 atomic units. Both were for the coarse-grid TPSS case.
For the nine HF calculations the maxima were below 2.9e−9 bohr² and
2.8e−8 atomic units. These differences measure arithmetic and solver
agreement at a given quadrature.

For example, the rotational covariance defect in vacuum HF is below
1.4e−11 bohr³. For PBE0 in vacuum it falls from 0.0095 to 0.00031
when the numerical grid goes from level 0 to 3. In optical C-PCM the
TPSS value is about 0.14 at level 0, cavity order 11, and 0.012 at
level 3, order 41. Intermediate changes can be nonmonotone. Converge
the grid and surface before interpreting small activities.

## Reproduction

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_tda_raman.py tests/test_tda_raman_gpu.py
python -m benchmarks.cis_raman_orca
python -m benchmarks.tda_raman --primitives
python -m benchmarks.tda_raman --orca
python -m benchmarks.tda_raman --fd all hf-s1-vac hf-s2-vac pbe0-s1-vac pbe-t1-vac
python -m benchmarks.tda_raman --fd all hf-t1-opt hf-s1-opt pbe0-s1-opt tpss-s1-opt
python -m benchmarks.tda_raman --fd all --point hf-t1-eq hf-s2-eq cam-t1-eq pbe0-s1-opt
python -m benchmarks.tda_raman --fd all --basis def2-svp hf-s1-vac hf-s2-vac hf-t1-vac
python -m benchmarks.tda_raman --level 3 --order 41 hf-s1-opt pbe0-s1-vac pbe0-s1-opt tpss-s1-opt
```

Use `--gpu` on the numerical driver for A100 calculations. Omit
`--fd all` to evaluate the response without the independent probe
series. Add `--records` to save the individual perturbations in the
JSON lines. Use `python -m benchmarks.cis_raman_orca --inputs NEW_DIR`
for the 113 decks and `--audit DIR` to recheck completed raw files.
The two coarser water fields are in
[the field control](../benchmarks/tda_response_orca.py) and the
axial dipoles are in [the IR control](../benchmarks/tda_ir_orca.py).
