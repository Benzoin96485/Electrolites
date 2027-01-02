# Scalar effective cores in closed-shell DLPNO gradients

The [RHF response](DLPNO_ANALYTIC_GRADIENT.md) supports scalar molecular
ECPs in the dense forward gradient and the adjoint with dense or local RI
energies. Use the same scalar HF Hamiltonian, ECP and auxiliary basis in
energy and gradient. Specify `frozen_core=False` to correlate all explicit
electrons. The coupled-cluster response is unchanged. The ionic forces
and one-electron density contractions account for the effective charges,
basis motion and derivatives of both local and nonlocal ECP terms.
The same restrictions on stationary Boys orbitals and discrete
selections apply. Spin-orbit ECPs, periodic pseudopotentials, X2C and
open-shell local CC with ECPs are outside this calculation.

```python
from benchmarks.dlpno_ecp_gradient import reference, system, solve

mf = reference(system('sih2'), 'J')
job = solve(mf, 't0', local=True)
grad = job.nuc_grad_method()
print(grad.kernel())
```

The example uses a deliberately small validation basis and truncation
thresholds. Set `backend='cupy', ri_backend='gpu', response_backend='gpu'`
on the adjoint to request device contractions. A response checkpoint
preserves the ECP molecule, the effective charge distribution and SCF
fit. Its final contraction can be repeated on the host.

## Nuclear displacements and restarts

Run `python -m benchmarks.dlpno_ecp_gradient`. The tests use LANL2DZ
on the heavy atom, STO-3G on hydrogen and Weigend RI. CCSD has exact
SCF, T0 uses RI-J and T1 uses RI-JK. For each displacement the SCF and
Boys equations are solved again. Energy differences use four points.
The program rejects a change in the effective pair domains, support,
PNO or TNO ranks. For TeH₂ T1, steps 0.001, 0.00025 and 0.0001 cross a
TNO rank boundary. Only 0.00005 was used for that comparison.

| System | Max energy slope difference (Eh/bohr) |
|---|---:|
| MgH₂ | 2.96e−9 |
| SiH₂ | 5.75e−12 |
| TeH₂ | 4.84e−8 |

The Te discrepancy has the scale of the independently measured
[LANL2DZ core matrix slope](M3_MP2_ECP_NUCLEAR.md#a-core-integral-check).
No numerical correction is applied. Across nine cases sharing the same
LMOs, dense and local energies agree to 1.78e−15 Eh and the host
gradients to 1.08e−15 Eh/bohr. With `--systems mgh2 --direct` the three
forward and adjoint gradients agree to 4.43e−13 Eh/bohr.
`--systems mgh2 sih2 --gpu` checks device derivatives and host restarts
of their checkpoints. Both errors are below 1e−12 Eh/bohr.

`--branch` documents why a comparison at common orbitals matters.
For TeH₂ the dense and local defaults reach scaled Boys curvatures
−1.37130 and +0.61709, respectively. The first is a saddle. The total
CCSD energies are −9.012027068789 and −9.011958191824 Eh, and the Te
gradient along z is +0.00127473 versus +0.00104429 Eh/bohr. When
supplied the same saddle orbitals, both drivers reproduce the first
energy and gradient. The gradient always follows the requested solution.

## RI-J and effective cores on GPU

`--reference` isolates SCF gradient, potential and quadratic-force
contractions on H₂O, MgH₂ and TeH₂. In GPU4PySCF 1.8.1 the unpatched
`only_dfj` call passed the molecule in the density slot and the DF
gradient also fitted K. In this local response path, build J using a
density argument, call direct K and use the same
[RI-J derivative](M2_MP2_RIJ_GRAD.md) as the SCF fit. This works
independently of the optional global acceleration patches.

Even for exact SCF the raw device reference gradient and the host ECP
derivative differed by up to 4.82e−7 Eh/bohr for TeH₂. With RI-J the
raw differences reached 7.68e−5 for H₂O and 2.45e−4 for TeH₂. For an
ECP the adjoint now uses the same host one-electron and overlap
derivatives for the reference and correlation densities. It keeps the
two-electron force on device. Over all nine references the largest
gradient difference against the host is 3.40e−13 Eh/bohr. Device
potential and quadratic force contractions on the occupied and
indefinite trial densities agree with their host counterparts to
3.0e−13 and 5.56e−13 au. Tests also scale the signed densities to 1e−12.
