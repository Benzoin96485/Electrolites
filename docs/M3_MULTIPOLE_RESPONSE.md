# Finite electric fields and molecular response

The [roadmap](Electrolites_Next_Development_Plan.md) entries A13, I11 and I12
share the same dipole and quadrupole operators. Use
[atomic_response](M3_ATOMIC_RESPONSE.md) for fixed-weight atomic partitions
and [velocity response](M3_VELOCITY_RESPONSE.md) for momentum, modified
velocity and mixed length–velocity tensors at all three frequency types.
For meta-GGAs, [`tau="dobson"`](M3_VELOCITY_RESPONSE.md#optional-meta-gga-current)
includes spin current in the momentum and dynamic length responses.
The default `tau="canonical"` retains the original comparisons below.
With one doubly occupied orbital both conventions use the
[paired meta-GGA derivatives](M3_PAIRED_MGGA.md).

For isolated singlet and triplet CIS/TDA states, see the
[excited-state static response](M3_TDA_RESPONSE.md).

For the first hyperpolarizability of an isolated **excited** CIS or
TDA state see [static third derivatives](M3_TDA_RAMAN.md).

## Usage and scope

```python
from pyscf import gto, dft
from electrolites import multipole as mp

mol = gto.M(atom="O 0 0 0; H 0 .76 .59; H 0 -.76 .59", basis="def2-svp")
mf = dft.RKS(mol, xc="pbe0")  # or add .to_gpu() here
mf.grids.level = 4
mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
origin = (.2, -.1, .3)  # bohr
field = mp.with_field(mf, [0, 0, .0002, .0003, 0, 0],
                      efield=[.0001, 0, 0], origin=origin)
field.kernel()
moments = mp.moments(field)
static = mp.polarizability(mf, origin=origin)
real = mp.polarizability(mf, .04, origin=origin)
imag = mp.polarizability(mf, .08j, origin=origin)
gauges = mp.polarizability(mf, .04, velocity=True, origin=origin)
v = mp.velocity_polarizability(mf, .08j, origin=origin)
beta = mp.hyperpolarizability(mf, origin=origin)
```

Use a converged real RHF/RKS or UHF/UKS reference with integer occupations
and positive occupied–virtual gaps. Both all-electron and
[scalar molecular ECP](M3_MULTIPOLE_ECP.md) references in vacuum are supported.
Exclusions include spin-orbit ECPs, X2C, embedded and periodic models, nonlocal
correlation response, damped frequencies and nuclear derivatives of the applied
field. Static beta needs third XC derivatives. The density, gradient and
kinetic energy density τ are supported, including hybrid and range-separated
exchange. Laplacian-dependent beta is unsupported.

`with_field` copies the driver, clears the SCF result and disables checkpoint
output on the copy. Run it before requesting properties. The field survives
`to_gpu()` and `to_cpu()`. On GPU, PySCF supplies the small set of AO operators.
The iterative solve, exchange and XC contractions use device arrays. Results
are NumPy arrays in atomic units. The existing GPU dipole-only functions in
`polar_gpu` use the same equations at the nuclear charge centre.

## Operators and response

With positions **r** relative to a fixed origin, define **R** as
`(xx, yy, zz, xy, xz, yz)`. Each entry is a single Cartesian product.
The one-electron addition is **F**·**r** + **q**·**R**. The nuclear energy
includes the negative of this potential multiplied by each nuclear charge.
Thus the negative energy gradient in the nine coefficients gives the total
dipole and raw quadrupole. The field strengths have units of Hartree per
elementary charge per bohr or bohr squared, respectively. The default origin
is the field origin on a wrapped driver and zero elsewhere. The API always
takes bohr. The supplied [ORCA finite-field](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/finEfield.html)
and [electric property](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/electric.html)
inputs use the same explicit point in ångström for `EFieldOrigin` and `Origin`.

The first index labels the moment and the second labels the field. The four
blocks `dipole_dipole`, `dipole_quadrupole`, `quadrupole_dipole` and
`quadrupole_quadrupole` have shapes 3×3, 3×6, 6×3 and 6×6. They are returned
without imposing reciprocity. `reciprocity_error` is the largest difference
from the transpose in the joint 9×9 matrix. Let P subtract one third of the
trace from the three diagonal entries and preserve the other entries.
The ORCA traceless conventions verified with the supplied decks are
1.5 P Q for moments, 1.5 DQ P for the mixed block and 0.75 P QQ P for the
quadrupole block.

For a length perturbation h in the virtual–occupied basis, set
U = (X+Y)/2 and V = (X−Y)/2. At real frequency ω solve

```text
(A+B) U − ω V = −h
(A−B) V − ω U =  0
```

At iω, divide V by i and change the first coupling to +ω V.
The real symmetric and antisymmetric density changes share one
`gen_response(hermi=0)` call per matrix application. Static length response
uses only A+B. The static `velocity` block is ORCA's momentum response
2 f pᵀ(A−B)⁻¹p, with the factor i removed from the momentum integrals,
f = 2 for a doubly occupied restricted reference and 1 per unrestricted
spin or single electron. The default returns this block only at zero.
Use `velocity=True` to request the complete velocity response at any
frequency, or `velocity=False` to omit it. For a scalar ECP, set
`ecp_velocity='nonlocal'` to include the nonlocal potential commutator.
The one-electron HF case uses
the projected core Hamiltonian for `HF1e`, direct UHF and RI-JK UHF.
Iterative UHF with fitted J and direct K retains a residual two-electron
interaction and uses the full SCF response.

The solver bounds small denominators in the preconditioner only, refines
unresolved perturbations separately and checks the original equations.
The maximum residual must be finite and at most `max(1e-7, 20*tol)`.
Avoid poles. A small residual alone cannot bound the difference between
two calculations close to an excitation.

Static β is −∂³E/∂F³. The 2n+1 expression uses the six permutations of
the first-order Fock matrix contracted with two orbital responses in
the virtual and occupied blocks with opposite signs. A separate term
contracts the third XC derivative with three induced densities, retaining
both spin channels. `block_size` bounds the number of grid points per
contraction and defaults to 4096.

## One-electron RI-J

Use `scf.uhf.UHF(mol).density_fit(only_dfj=True)` to iterate the
one-electron RI-J equations. PySCF's `scf.UHF(mol)` selects `HF1e`
for one electron and solves the core eigenproblem even with a fit
attached. These two references have different energies and responses.
The same distinction applies to [atomic response](M3_ATOMIC_RESPONSE.md).
For GPU checks, `benchmarks.hf1e_rij --gpu` transfers converged UHF
references and uses PySCF's `scf.RHF(mol)` for the `HF1e` control.
GPU4PySCF 1.8.1 has an `rohf.HF1e` class and lacks an `uhf.HF1e`
converter. These tests concern the response on transferred orbitals.

For an independent check, the direct J and K terms cancel on every
one-electron density $D=oo^T$. Write $L$ for the fitted minus exact
Coulomb integral tensor. The reduced energy is
$E=h:D+(D|L|D)/2$. Form $F=h+L:D$ and use the SCF virtual space $V$.
The odd matrix is $M=V^TFV-(o^TFo)I$. The even matrix adds
$2(ao|L|ob)$ to $M$ for each pair of virtual orbitals $a,b$.
The [test program](../benchmarks/hf1e_rij.py) diagonalizes these small
matrices without SCF virtual energies or the iterative response kernel.

For H₃²⁺/6-31G* with the Weigend fit, the old projected-core shortcut
on RI-J UHF gave a static $\alpha_{yy}$ of 5.03289878 a.u. The reduced
functional and the corrected implementation give 5.03324044. `HF1e`,
direct UHF and RI-JK UHF all give 5.03342281. At 0, 0.10 and 0.12i
Hartree the maximum error across dipole, quadrupole, mixed and momentum
blocks is 6.80e−13 a.u. Five-point derivatives of independently
reoptimized dipoles with field steps of 0.001 a.u. agree within
6.80e−10 for static $\alpha$ and 4.02e−8 for $\beta_{ijj}$.

```sh
python -m benchmarks.hf1e_rij
python -m pytest -q tests/test_hf1e_rij{,_gpu}.py
```

## Numerical checks

The [33 inputs and outputs](../benchmarks/data/multipole_orca7.json) use
ORCA 7.0.0, def2-SVP, conventional integrals, NoRI and NoCOSX.
They cover water/RHF, NH₂/UHF, H₂CO/PBE, H₂O⁺/PBE0, NH₂/CAM-B3LYP and
water/TPSS. There are 12 applied-field calculations and 21 response
calculations at zero, 0.08, 0.08i and selected 0.04 Hartree frequencies.
The inputs retain the [SCF](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/scf.html)
and [CP-SCF](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/cpscf.html)
controls. Both `Z_Tol` and the static velocity calculation's `%eprnmr Tol`
were set to 1e−10. The two codes use different integration grids.
PySCF used level 4 with density pruning disabled. GPU comparisons used
GPU4PySCF with the fastj, fastk and fastjk patches on A100.

Maximum absolute component differences over CPU and GPU, in atomic units,
for 31 cases away from the two sensitive real-frequency points follow.

| Reference | Energy | Dipole | Quadrupole | DD | DQ | QQ | Velocity |
|---|---:|---:|---:|---:|---:|---:|---:|
| HF | 4.54e−10 | 9.67e−9 | 1.65e−8 | 1.89e−6 | 5.05e−6 | 1.34e−5 | 1.83e−8 |
| KS | 2.42e−8 | 1.98e−6 | 5.07e−6 | 3.52e−5 | 9.05e−5 | 1.11e−4 | 1.28e−6 |

For the two sensitive points at 0.08 Hartree the relative difference below
is the maximum CPU difference divided by the largest magnitude in the
raw ORCA 9×9 tensor. The independent check assembles PySCF A and B explicitly
at the same orbitals and grid and solves the full shifted system on CPU.

| Reference | First excitation (Hartree) | Largest ORCA magnitude | Max CPU difference | Max GPU difference | Relative (CPU) | CPU vs dense solve |
|---|---:|---:|---:|---:|---:|---:|
| NH₂/CAM-B3LYP | 0.081698 | 234.95 | 0.02330 | 0.02329 | 0.00992% | 1.17e−10 |
| H₂O⁺/PBE0 | 0.084995 | 29.17 | 0.00485 | 0.00486 | 0.01664% | 6.52e−11 |

The six separate ORCA RHF field derivatives at ±1e−5 and ±3e−5 reproduce
the six raw quadrupole moments within 3e−8. The CPU tests independently
reconverge 72 RHF and UHF field calculations for all nine coefficients.
The extrapolated energy and moment derivatives agree within 1e−7. Further
checks include rotations, charged-origin translations, linearly dependent
perturbations, residual failure, full A/B solves and CPU/GPU transfers.

### Static first hyperpolarizability

[Ten analytic ORCA tensors](../benchmarks/data/hyperpolar_orca7.json)
include closed and open shells. Over eight cases the largest absolute
β difference across both devices is 6.07e−4. The maximum computed
permutation discrepancy over all ten cases is below 2e−14. The CPU tests
also differentiate the explicit A+B polarizability at ±0.0002 and
±0.0004 along each axis for nine reference and functional combinations.

Two open-shell ORCA 7.0.0 LibXC results break static permutation symmetry
by more than 8e4. Their raw values remain in `beta`. The native ORCA TPSS
and TPSSh probes stopped in the third XC derivative setup. Differentiating
ORCA analytic polarizabilities also gave inconsistent permutations for
NH₂/TPSS. The comparison for these two cases uses `beta_fd` from an
independent 25-point SCF dipole calculation per functional. It uses the
zero field and ±0.003 and ±0.006 along x, y, z, x+y, x+z and y+z.
Directional second derivatives are Richardson extrapolated. Subtract the
two pure derivatives from each mixed direction and divide by two.

| NH₂ method | ORCA analytic βzzz | ORCA dipole βzzz | Electrolites βzzz | Max difference from ORCA dipoles over 27 entries |
|---|---:|---:|---:|---:|
| TPSS | −9,247,361.75 | −29.26395 | −29.26372 | 0.00198 |
| TPSSh | −52,814,688.26 | −27.85720 | −27.85684 | 0.00189 |

The ORCA dipole stencil itself has permutation differences up to 0.00286.
The same-grid PySCF dipole test with polished SCF states at ±0.001 and
±0.002 gives maximum errors below 1.1e−6. The cause of the two ORCA
analytic anomalies remains undetermined.

## Cost and reproduction

One A100-SXM4 40 GB and four CPU threads per case, PBE0/def2-SVP, level 3.
Times in seconds use synchronized device calls. The response columns are
the second pass on the converged reference. Static includes velocity.
Memory is a sampled lower bound across setup, SCF and both response passes,
including allocator retention. Sampling interval was 0.25 s.

| System | AO | SCF | Static | 0.04 | 0.08i | GPU MiB | Host MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| H₂O | 24 | 5.63 | 1.18 | 0.92 | 0.92 | 2324 | 1020 |
| NH₂ | 24 | 5.80 | 2.20 | 2.03 | 1.85 | 2408 | 1024 |
| TiOCl₂ | 81 | 8.07 | 5.84 | 4.84 | 4.87 | 2358 | 1046 |

Run from the repository root with PySCF 2.13.0 and GPU4PySCF 1.8.1.
Omit GPU options to run the same references on CPU.

```sh
python -m pytest -q tests/test_multipole.py tests/test_atomic_response.py
python -m pytest -q tests/test_multipole_gpu.py tests/test_atomic_response_gpu.py
python tests/test_polar_gpu.py
python tests/test_hyperpolar_gpu.py
python -m benchmarks.multipole --gpu --fast-jk
python -m benchmarks.multipole --data benchmarks/data/hyperpolar_orca7.json --gpu --fast-jk
```

To regenerate references, save each case's `input` as `<root>/<name>/calc.inp`.
Run ORCA there, keeping `calc.out` and `calc.property.txt`. For beta also
generate and run the additional dipole inputs under `fields` before extraction.

```sh
python -m benchmarks.multipole --data benchmarks/data/hyperpolar_orca7.json --write-fields fields
# Run ORCA in each generated directory.
python -m benchmarks.multipole --extract response --data response.json
python -m benchmarks.multipole --extract beta --beta-fields fields --data beta.json
```
