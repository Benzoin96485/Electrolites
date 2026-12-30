# Analytic TDA gradients and Hessians with LR-C-PCM

The [TDA Hessian](M3_TDA_HESSIAN.md) accepts PySCF and GPU4PySCF C-PCM calculations
in either equilibrium or non-equilibrium linear response. It differentiates
the **total energy** of an isolated CIS or TDA state, including the
solvated ground state. The implementation covers restricted closed-shell
RHF and RKS, both spin sectors, fixed atomic radii and Gaussian charges
on SWIG or ISWIG surfaces. The solute potential defaults to Gaussian
integrals. The [point-solute option](M3_TDA_POINT_HESSIAN.md) evaluates
it at the centers while preserving the Gaussian surface interactions.
The [GPU implementation](M3_TDA_HESSIAN_GPU.md)
uses the supplied cavity and GPU4PySCF dielectric solver. The two
libraries have different thresholds for retaining buried points.
For full TDHF/TDDFT triplet first derivatives, see
[triplet gradients in LR-C-PCM](M3_TRIPLET_CPCM.md). Both interfaces
check the static electrostatic energy against the converged SCF. If
the static dielectric changes, rebuild the field and rerun SCF and TD.
The TD optical dielectric is separate.

## Example

The following non-equilibrium calculation uses a distorted water
molecule. Its Cartesian curvature is a derivative check away from a
stationary point. Use an optimized geometry for harmonic frequencies.

```python
from pyscf import gto, scf
from electrolites import tda_hessian

mol = gto.M(atom='O 0 0 0; H .1 .75 .52; H 0 -.78 .6',
            basis='def2-svp', verbose=0)
mf = scf.RHF(mol).PCM()
mf.with_solvent.set(eps=80.151, lebedev_order=17,
                    surface_discretization_method='ISWIG')
mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
td = mf.TDA(equilibrium_solvation=False)
td.with_solvent.eps = 1.3328**2
td.with_solvent.build()
td.set(nstates=4, singlet=True, conv_tol=1.e-9, lindep=1.e-16).run()
r = tda_hessian.analyze(td, state=1)
print(r['energy'], r['gradient'][0, 1], r['hessian'][0, 0, 1, 1])
print(r['cpcm'])
```

On PySCF 2.13.0 the result is −75.6064542344 Hartree, 0.01683820355
Hartree/bohr and 0.2166239191 Hartree/bohr². The surface retains 245
points. For equilibrium response create `td = mf.TDA(equilibrium_solvation=True)`
and omit both lines changing the optical solvent. Solve the new TD
problem before calling `analyze`. For triplets set `singlet=False`
before solving. See [PySCF solvation models](https://pyscf.org/user/solvent.html).

* `kernel(td, state)` returns just the Hessian in atom, atom, Cartesian,
  Cartesian order. `gradient(td, state)` evaluates only the gradient,
  with third XC derivatives sufficient. The gradient path checks the
  supplied roots. The Hessian also checks isolation in the full TDA
  space. General DFT Hessians need fourth XC derivatives as in vacuum.
* `analyze` adds a `cpcm` dictionary with `equilibrium`, static `eps`,
  effective `transition_eps`, `surface` and retained `points`.
  `ground_energy` is the ground-state electrostatic solvent energy.
  `coupling` is the reaction contribution to the TDA Rayleigh quotient
  for the selected vector on fixed orbitals. Both are in Hartree and
  already included in the reported total. A solvent shift requires a
  second calculation in vacuum and matching the electronic state.
* Set the static dielectric **before** the SCF. If setting a custom
  optical dielectric, rebuild the TD solvent after changing it. PySCF
  2.13.0 constructs a surface operator when creating the TD object.
  Keep both cavities identical. The code leaves the original SCF and
  TD solvent objects intact. The SCF orbital response uses the static
  dielectric even when the TD transition uses the optical one.
* The [vacuum restrictions](M3_TDA_HESSIAN.md#scope-and-dependencies)
  on references and functionals apply. Both dielectric regimes support
  [range-separated hybrids and kinetic-energy-density meta-GGAs](M3_TDA_HESSIAN_XC.md).
  Frozen fields, state-specific
  solvation, other solvent kernels, SMD corrections and derivatives of
  geometry-dependent radii are outside this implementation. A response
  calculation with a changing set of exposed points needs separate
  convergence checks. This code differentiates the retained points.

## Solvent contribution to the stationary functional

For background on excited-state second derivatives in a continuum see
[Liu and Liang, JCP 138, 024101 (2013)](https://doi.org/10.1063/1.4773397).
Here the [implementation](../electrolites/_tda_cpcm.py) uses the
stationary TDA functional, a symmetric C-PCM interaction matrix $K$ and
the Gaussian discretization in the supplied PySCF model.

Write $B$ for the **negative** three-center Coulomb integrals mapping a
density to its potential at the surface. The rows of $V$ are the
nuclear plus ground-state potential $V_0=V_N+B D$, the relaxed
difference potential $V_R=B R$ and transition potential $V_P=B P$.
The [vacuum derivation](M3_TDA_HESSIAN.md#stationary-second-derivative)
defines the densities. With $f(\epsilon)=1-1/\epsilon$, static factor
$f_s$, transition factor $f_t$ and singlet indicator $s$ use

$$
 q=V K^{-1},\quad Q=Wq,\qquad
 W=-\begin{pmatrix}f_s&f_s&0\\f_s&0&0\\0&0&4s f_t\end{pmatrix},
 \qquad L_{\rm pcm}=\tfrac12 V:Q .
$$

The colon denotes a Frobenius product. The factor four follows from
the unit-norm spin-adapted TDA vector and the overall half. The triplet
has no transition charge. Its orbital energies and orbitals still
respond to the ground-state field. For both spins we include the static
reaction kernel in the Z-vector and CP-SCF systems. The differentiated
singlet transition potential also enters the projected CP-TDA source.

Along displacement $u$ define $Y_u=V_u-qK_u$. Symmetry gives

$$
 L_u=Q:(V_u-\tfrac12 qK_u),\qquad
 L_{uv}=Q:(V_{uv}-\tfrac12 qK_{uv})+Y_u:(W Y_v K^{-1}) .
$$

In the explicit gradient the densities are fixed. In the stationary
second variation $V_u$ includes orbital tangents. $V_{uv}$ contains the
mixed density and integral variations and the bilinear MO term. The
adjoint removes the need for second orbital derivatives. Solvent solves
reuse a diagonally scaled Cholesky factorization on CPU and the native
stored factorization on GPU. The code uses first and second surface
derivatives from the corresponding backend including the switching
function on the diagonal of $K$. Integral derivatives use positions
relative to each point's parent atom. For the Gaussian solute model
the negative mixed nucleus–site derivative supplies the same-center
term by translational invariance. This avoids cancellation from taking
two derivatives on an extremely narrow nuclear Gaussian. The point
solute model differentiates the nuclear Coulomb formula directly.

## Reoptimized controls

The [benchmark](../benchmarks/tda_cpcm.py) uses def2-SVP and rebuilds
the SCF solution, cavity and TDA operator at every displacement. It
checks the overlap of the selected spin-adapted state with all four
displaced roots. It stops on a changed index or overlap below 0.95.
The default for these tests is an ISWIG surface with 110 directions per
sphere and PySCF XC grid 1. Use finer grids for physical predictions.

* Twenty full matrices span water HF S₁, S₂ and T₁, LDA exchange S₁,
  LDA/VWN T₁, PBE and PBE0 S₁ and T₁, and LiH HF S₁, each with both
  dielectric choices. There are 174 Cartesian directions and 1530
  matrix entries. Central differences at ±0.001 and ±0.0005 bohr gave a
  minimum overlap of 0.999975. After Richardson extrapolation the
  largest absolute differences were $4.65\times10^{-10}$ Hartree/bohr
  for gradients from energies, $9.19\times10^{-11}$ Hartree/bohr² for
  Hessians from gradients and $2.35\times10^{-6}$ Hartree/bohr² for
  diagonal curvatures from energies. The last check loses significant
  digits at small steps.
* Repeating the eight water HF S₁, HF S₂, HF T₁ and PBE0 S₁ controls
  with steps 0.004 and 0.002 bohr reduced the largest energy-based
  diagonal difference to $1.27\times10^{-7}$ Hartree/bohr².
* A separate test reconstructs **every element using only energies**.
  For the six HF water matrices, differentiate along each coordinate
  and along each sum of two distinct unit directions. Subtract both
  diagonal curvatures from the latter and divide by two to recover the
  mixed derivative. At steps 0.004 and 0.002 bohr the 1080 displaced
  solves retained the same point count and minimum overlap 0.999239.
  The largest extrapolated difference over all elements was
  $8.08\times10^{-8}$ Hartree/bohr².
* SWIG directional checks on the same twenty cases gave a maximum
  Hessian-vector error below $3\times10^{-11}$ Hartree/bohr². On
  Li⁺·H₂O with ISWIG the corresponding error was below
  $6.2\times10^{-9}$ for HF S₁ and PBE0 T₁. In both triplet regimes
  the static response remains active. Setting both dielectrics to one
  recovers vacuum gradients and Hessians.

## Surface resolution

The oxygen y curvature in the water example changes nonmonotonically
with the number of directions per sphere. These non-equilibrium S₁
values use Hartree/bohr² and XC grid 3 for PBE0.

| Directions | HF ISWIG | HF SWIG | PBE0 ISWIG | PBE0 SWIG |
|---:|---:|---:|---:|---:|
| 110 | 0.216624 | 0.217873 | 0.348275 | 0.349423 |
| 194 | 0.215384 | 0.216558 | 0.347300 | 0.348306 |
| 302 | 0.216499 | 0.216653 | 0.348236 | 0.348343 |
| 434 | 0.217383 | 0.216167 | 0.348894 | 0.347874 |
| 590 | 0.217159 | 0.215989 | 0.348696 | 0.347729 |
| 770 | 0.216077 | 0.215910 | 0.347754 | 0.347619 |

The largest change between the final two HF ISWIG tensors is 0.00108
Hartree/bohr². Finite angular quadrature also breaks exact rotational
covariance. Check convergence of the modes of interest and inspect
rotational residuals. At 770 the HF ISWIG calculation retained 1358
points and used about 647 MiB peak RSS on one CPU thread. The dense
surface arrays scale quadratically with point count. The workspace
estimate includes the pair derivatives and three-center integrals.

For the six [ORCA 7.0.0 solvent comparisons](ORCA7_DISCREPANCIES.md#singlet-hessians-with-lr-cpcm)
at 110 directions, the largest difference from ORCA `NumFreq` among
all Hessian elements is 0.000800 Hartree/bohr² with XC grid 4 for
PBE0. The corresponding maximum against ORCA analytic `Freq` is
0.183 Hartree/bohr². The two programs retain 245 and 238 surface
points respectively with O and H radii of 1.824 and 1.320 Å. The
discrepancy log uses ORCA's own energy and gradient differences to
separate its internal inconsistency from discretization differences.

```sh
python -m pytest -q tests/test_tda_cpcm.py
python -m benchmarks.tda_cpcm all --fd full
python -m benchmarks.tda_cpcm all --fd full --equilibrium
python -m benchmarks.tda_cpcm water-hf-s1 --fd energy --step .004
python -m benchmarks.tda_cpcm water-pbe0-s1 --order 29 --level 3 --surface SWIG --fd direction
python -m benchmarks.tda_cpcm liwater-pbe0-t1 --fd direction
python -m benchmarks.tda_cpcm_orca
```
