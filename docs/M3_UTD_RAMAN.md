# Raman scattering on open-shell excited surfaces

`utd_response` gives the static polarizability derivative, first
hyperpolarizability and nonresonant harmonic Raman properties of an
isolated spin-conserving TDA, TDHF or TDDFT root. Use an unrestricted
reference on CPU or CUDA. See [resonance Raman](M3_RRAMAN.md) for
scattering through an electronic intermediate, and
[restricted TDA](M3_TDA_RAMAN.md) or [full TD](M3_TD_RAMAN.md) for
closed-shell singlet and triplet surfaces.

## An example with three real vibrational modes

The first UHF/def2-SVP excitation of NH₂ has a bent stationary geometry
in this calculation. The H coordinates depend on the electronic model.
Use bohr and explicit isotope masses in u.

```python
from pyscf import gto, scf
from electrolites import utd_response, vibrations

y, z = 1.79113854098, .546270008073
mol = gto.M(atom=[('N', (0., 0., 0.)), ('H', (0., y, z)), ('H', (0., -y, z))],
            spin=1, unit='bohr', basis='def2-svp', verbose=0)
mf = scf.UHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=180)
td = mf.TDHF().set(nstates=2, conv_tol=1.e-8, lindep=1.e-15, max_cycle=150).run()
r = utd_response.raman(td, state=1, mass=[14.007, 1.008, 1.008], laser_nm=532.)
print(abs(r['gradient']).max(), r['frequency'], r['activity'], r['depolarization'])
print(r['hyperpolarizability'][2, 2, 2])
d = vibrations.raman_modes(mol, r['hessian'], r['derivative'], mass=[14.007, 2.014, 2.014])
print(d['frequency'], d['activity'])
```

The TDHF example gives $\beta_{zzz}=-3.70328$ a.u. and a maximum absolute
gradient below $10^{-9}$ Eh/bohr. For the corresponding TDA stationary
point use `y, z = 1.79619752682, .52645823231` and `mf.TDA()`.
Frequencies and activities below are harmonic results on the computed
surfaces. Spin contamination, anharmonicity and vibronic mixing can
matter when comparing to experiment.

| Model | Masses | Frequencies (cm⁻¹) | Activities (Å⁴/u) |
|---|---|---|---|
| TDA | NH₂ | 965.568, 3849.459, 4177.688 | 1.12081, 86.23313, 6.89317 |
| TDA | ND₂ | 721.351, 2736.044, 3123.373 | 0.62045, 43.63659, 3.69211 |
| TDHF | NH₂ | 986.712, 3845.201, 4169.137 | 0.65522, 87.30217, 7.60957 |
| TDHF | ND₂ | 736.870, 2734.046, 3116.043 | 0.36161, 44.18891, 4.08440 |

The [mode check](../benchmarks/utd_raman_modes.py) recomputes the full
polarizability along each mass-weighted NH₂ eigenvector, uses both
signs at 0.002 and 0.001 bohr·u$^{1/2}$, then extrapolates and forms
the anisotropy from component differences. Over 24 new SCFs and TD
solves the minimum transition overlap was 0.9999989. Maximum differences
from the analytic projection were $1.31\,10^{-9}$ Å²/u$^{1/2}$ in
the tensor, $3.16\,10^{-9}$ Å⁴/u in activity and $7.6\,10^{-10}$ in
depolarization. Repeating all 24 displaced calculations on an A100
gave maxima of $8.61\,10^{-10}$, $3.08\,10^{-9}$ and
$6.99\,10^{-10}$ in the same order and units.

## Definitions and interface

Given a fixed origin in bohr, use the total state energy
$E(F,R)=E_0(F,R)+\omega_s(F,R)$ including both nuclear and electronic
couplings to the uniform field. All Cartesian electronic tensors use
atomic units. `state` is one-based among input roots. `root_number`
gives the corresponding rank in the complete response space.

* `utd_response.hyperpolarizability(td, state)` gives
  $\beta_{ijk}=-E_{F_iF_jF_k}$ without nuclear integral derivatives.
* `utd_response.raman_derivative(td, state)` gives
  `derivative[A,x,i,j]` $=-E_{R_{Ax}F_iF_j}$ (bohr²),
  `hyperpolarizability`, `dipole_dipole` (polarizability),
  `dipole_derivative`, `dipole`, `energy` and `gradient`.
* `utd_response.raman(td, state)` adds `hessian` and
  [mode analysis](M3_VIBRATIONS.md#raman-activities). A supplied
  `hessian=` must describe the same state, molecule and model in
  Eh/bohr² with atom indices first. `laser_nm` and `temperature`
  affect the relative Stokes weights. The electronic response is static.
  Check stationarity and the sign of each frequency before interpreting
  the activities.

The [unrestricted Hessian restrictions](M3_UTD_HESSIAN.md) apply.
Use a field-free, real, conventional all-electron reference, a complete
canonical basis and one stable isolated spin-conserving root. Gaussian
and point-potential [LR-C-PCM](M3_UTD_CPCM.md) use separate equilibrium
and transition reaction fields. The applied electric field acts on
the solute. Frozen or selected orbitals, spin flips, density fitting,
crossings and nonperturbative treatments of degenerate states lie outside
this interface. The dense response is intended for small systems.

## Derivatives of the unrestricted equations

For UHF the default path is analytic, with `field_solves=0`. The
[implementation](../electrolites/_ucis_raman.py) carries each matrix
with its zeroth, three first and six independent second field derivatives.
The product rule includes both orders of the first derivatives. For
spin $\sigma$, let $O,V$ be its occupied and virtual coefficients and
write the AO transition as
$P_\sigma=V X_\sigma O^T + O Y_\sigma^T V^T$, with particle-first
amplitudes. The density response uses the spin sum for Coulomb and the
reaction field, and separate exchange actions on each spin.

1. Differentiate both orthogonal frames with the same coupled UHF
   matrix. The quadratic occupied and virtual terms maintain the AO metric.
2. Solve the first and second eigenvector equations in the complete
   spin-conserving space. Full TD includes the negative-frequency
   partners and the second derivative of $X^TX-Y^TY=1$. TDA uses
   $Y=0$ and the orthogonal tangent space.
3. Differentiate the orbital adjoint twice. Its relaxed density and
   energy-weighted density at zero field are checked against the
   [independent stationary solution](M3_UTD_HESSIAN.md) before contracting
   field moments and explicit nuclear derivatives. The C-PCM contraction
   differentiates the moving cavity as well as the induced charges.
4. Inspect `cpscf_residual`, `cptd_residual`, `adjoint_residual` and the
   root gap. The analytic path rejects static permutation defects larger
   than $10^{-7}\max(1,\lVert T\rVert_\infty)$ before averaging.

UKS and an explicit positive `step` on UHF differentiate the analytic
electric and mixed Hessian blocks. Each Cartesian direction uses
independent SCF and TD solutions at $\pm h,\pm h/2$ from the same
unperturbed orbitals. The fourth-order estimate is
$[4D(h/2)-D(h)]/3$, with `h=0.0005` a.u. by default. These 12
calculations require fourth XC derivatives for general UKS functionals.
The occupied overlap determinant includes spectators of the opposite
spin. [Root tracking](../electrolites/_utd_field.py) contracts the
same-spin and cross-spin minors and both signs of the TD spectrum.
A weak overlap, rank change, unresolved root or large permutation
defect ($10^{-5}$ on the scale above) aborts the stencil. Report both
`minimum_overlap` and the extrapolation terms `beta_correction` and
`derivative_correction`. The code leaves the supplied SCF and TD vectors
unchanged.

CUDA uses the input device for the orbital, transition and adjoint
equations. `host_terms` records staging such as one-electron integrals,
field DIIS, quadrature derivatives with host Libxc, surface integrals and
the final mode projection. Host Libxc needs LXC for general semilocal
functionals. Pure Slater exchange can use KXC.

## Low-density XC sensitivity

Inspect grid convergence and `beta_asymmetry` or `derivative_asymmetry`
before interpreting a field derivative. One CH₂/TPSS run on level 2
gave a raw $\beta$ permutation defect of 0.0214 in vacuum and one optical
C-PCM electric block had a defect of $1.0834\,10^{-7}$. In a diagnostic
at field step 0.000125 the raw defect fell from 0.05928 to 0.000148
when contributions from the fourth XC derivative below total density
$10^{-14}$ bohr⁻³ were omitted. This diagnostic alters just one derivative
order. Production uses the original Libxc settings unless the caller
explicitly chooses a consistent threshold **before SCF**.

```python
from pyscf import dft
from electrolites.xc_threshold import density_threshold

with density_threshold(1.e-11) as prepare:
    mf = prepare(dft.UKS(mol, xc='tpss'))  # put .to_gpu() inside prepare for CUDA
    mf.small_rho_cutoff = 0.
    mf.run(conv_tol=1.e-12, max_cycle=180)
    td = mf.TDA().set(nstates=4, conv_tol=1.e-8).run()
    r = utd_response.raman_derivative(td)
```

The function prepares a copy of a fresh molecular RKS or UKS object
with independent grids, NumInt and private Libxc functions. Keep the
functional, backend and all evaluations, including displaced calculations,
inside the context. It supports local, semilocal and global hybrid
functionals. The CPU name is unregistered on exit. CUDA uses private
functions for both spin settings and the same host threshold for LXC.
Ordinary cached defaults stay in effect for other objects. This threshold
is distinct from pruning a molecular quadrature with `small_rho_cutoff`.

For CH₂/TPSS full TD in vacuum and optical point C-PCM, and CH₂/TPSSh
TDA with the equilibrium point model, nine level-2 runs at thresholds
$10^{-13}$, $10^{-11}$ and $10^{-9}$ gave maximum spans of
$2.58\,10^{-10}$ Eh in energy, $2.90\,10^{-8}$ in the Raman derivative
and $1.49\,10^{-7}$ in $\beta$. At $10^{-11}$ the corresponding
A100 versus CPU maxima in both third derivatives were $2.51\,10^{-9}$
and $3.14\,10^{-8}$. Another 270 independent displaced calculations
gave minimum overlap 0.9999489. Changing the threshold is a model
choice. Check the spread for the molecule and basis of interest.


## Independent displacement and program checks

The [open-shell benchmark](../benchmarks/utd_raman.py) rebuilds all
nine nuclear coordinates and six independent field directions at three
pairs of steps, 90 additional calculations per case. For STO-3G, level 0
and surface order 11 the 12 cases were NH₂ UHF TDA and TD in vacuum,
UHF TDA with optical solvent and TD with equilibrium solvent, VWN and
Slater TDA in vacuum, PBE TD in vacuum, PBE0 TDA in optical solvent
and CAM-B3LYP TD in equilibrium solvent. CH₂ used point charges for
UHF and TPSS full TD in optical solvent and TPSSh TDA in equilibrium
solvent. All used the first root. The smallest transition overlap was
0.9999316 in 1,080 displaced solves.

| Independent contraction | Extrapolated steps (a.u.) | Maximum deviation (a.u.) |
|---|---|---:|
| Derivative of polarizability with respect to positions | 0.002, 0.001 | 1.70e−7 |
| Negative second field derivative of gradient | 0.0005, 0.00025 | 3.70e−5 |
| Second field derivative of permanent dipole | 0.0005, 0.00025 | 1.59e−4 |

Across all 12 systems the CPU and A100 differences were below
$6.0\,10^{-13}$ Eh in state energy, $4.26\,10^{-8}$ in
$\partial_R\alpha$ and $2.78\,10^{-7}$ in $\beta$.
The sum over atomic derivatives was below $4.55\,10^{-11}$. Rotation
covariance held to $3.2\,10^{-11}$ for vacuum UHF. Rotating the
molecule under a finite angular grid also tests quadrature convergence.
The maximum infinitesimal rotation defect reached 7.00 for the coarse
CH₂/TPSS grid. For vacuum NH₂/PBE the defect fell from 0.355 at
level 0 to 0.0198 at level 4. For CH₂/UHF with the point potential
it fell from 0.0193 at order 11 to 0.00362 at order 35. At the common
density threshold $10^{-11}$, increasing the CH₂/TPSS XC grid from
level 3 to 4 reduced the defect from 2.364 to 0.0784 in vacuum and
from 2.433 to 0.1192 with optical point C-PCM of order 23. The peak
derivative in the latter case shifted from 7.43 to 7.76 bohr². Monitor
both the derivative and this covariance check as the grids are refined.

The [ORCA 7.0.0 archive](../benchmarks/utd_raman_orca.py) contains 244
standard and 196 tighter field calculations with full input hashes,
root checks, gradients and dipoles. The comparison uses six signed
directions at fixed geometries in def2-SVP. These are independent
curvatures of ORCA observables, without invoking an ORCA excited-state
Raman implementation. The tight runs used `RTol 1e-14` and
`Z_Tol 1e-12`. The table shows fourth-order absolute errors.

| Case | Field steps (a.u.) | Peak derivative | Error | Peak β | Error |
|---|---|---:|---:|---:|---:|
| NH₂ TDA | 0.0064, 0.0032 | 6.07 | 0.00396 | 22.67 | 0.0103 |
| NH₂ TDHF | 0.0064, 0.0032 | 6.00 | 0.00036 | 22.62 | 0.00506 |
| CH₂ TDA | 0.0008, 0.0004 | 777.12 | 0.0178 | 10312.39 | 0.230 |
| CH₂ TDHF | 0.0008, 0.0004 | 748.04 | 0.0154 | 9972.71 | 0.198 |

The CH₂ root lies within 0.005 Eh of its neighbor in this geometry.
Reducing the field limits nonlinear effects, then the second difference
amplifies numerical noise. For example NH₂ TDHF derivative errors grow
from 0.00036 to 0.00198 and 0.00596 under consecutive halvings of
both steps. The evidence does not isolate an ORCA defect. A further
360 independent Electrolites displacements at the same basis gave
errors up to $5.94\,10^{-6}$ from polarizabilities, 0.000194
from gradients and 0.00231 from dipoles.

```sh
python -m benchmarks.utd_raman_modes --full --fd
python -m benchmarks.utd_raman nh2-uhf-td-eq --fd all
python -m benchmarks.utd_raman ch2-tpss-td-opt --point --level 2 --threshold 1e-11 --fd all
python -m benchmarks.utd_raman_orca --tight --compare --reoptimize
python -m benchmarks.utd_raman_orca --tight --run /scratch/new-ur --orca /path/to/orca
```
