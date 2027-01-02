# Scalar ECP gradients, force constants and infrared intensities

The [spin-resolved MP2](M3_UMP2_HESSIAN.md), [closed-shell local](DLPNO_MP2_SECOND.md)
and [unrestricted local](M5_DLPNO_UMP2.md) response drivers accept
scalar molecular effective core potentials. Their reference must be HF.
Use a vacuum calculation with the same effective Hamiltonian in the SCF
and the derivative. Spin-orbit ECPs, periodic pseudopotentials and X2C
are outside this model.

```python
from pyscf import gto, scf
from electrolites import mp2_hessian
from electrolites.dlpno_ump2 import DLPNO_UMP2, tighten

mol = gto.M(atom='Mg 0 0 0; H .1 .2 1.77', spin=1,
            basis={'Mg': 'lanl2dz', 'H': 'sto-3g'}, ecp={'Mg': 'lanl2dz'})
mf = tighten(scf.UHF(mol).run(conv_tol=1.e-12))
ir = mp2_hessian.infrared(mf, auxbasis='weigend')
local = DLPNO_UMP2(mf, frozen_core=False, auxbasis='weigend')
local.kernel()
print(ir['gradient'], local.infrared()['apt'])
```

The small basis, fit and geometry illustrate the calls. For production
spectra select a converged correlation fit and a stationary geometry.
`frozen_core=False` correlates the explicit occupied space. A requested
frozen count is in addition to any orbitals removed by the potential.
For [closed-shell canonical Raman and IR](M3_MP2_ECP_RAMAN.md)
the existing relaxed-density interface remains available.

The nuclear charge in the external-field term and nuclear repulsion
is the effective charge. The one-electron derivative uses both the
moving basis and the moving local and nonlocal potential centers.
The integral and nuclear derivatives come from the same host molecule
as the SCF Hamiltonian, including when the pair algebra is on an A100.
No frozen-core dipole or separate atomic core response is added.

## Independent local checks

`python -m benchmarks.mp2_ecp_nuclear --full --backend cupy` compares
all-pair calculations to a canonical treatment without local orbitals.
MgH, MgH₂, TeH₂ and TeH₂⁺ use LANL2DZ on the heavy center and STO-3G
on H, removing ten and 46 core electrons on Mg and Te. Each calculation
uses exact, RI-J or RI-JK SCF and the Weigend correlation fit. Across
12 tests the projected nuclear, field and mixed entries agree to
1.33e−12 au. Tests include complete MgH and MgH₂ spectra and the total
charge sum rule for the TeH₂⁺ polar tensor.

Omit `--full` to solve the selected local problem again at every
displacement. The open shells use spin scaling. A displacement by t
combines the same geometry change with zero field and both signs of a
field proportional to t. All three series are compared to analytic
directional derivatives. The reference geometry and the four displaced
points use the same discrete selections.

| Quantity, maximum absolute difference (au) | Step 0.001 | Step 0.00025 |
|---|---:|---:|
| First derivative of energy | 5.29e−8 | 5.29e−8 |
| Second derivative of energy | 6.12e−7 | 9.58e−7 |
| Second derivative of correlation energy | 2.27e−6 | 7.34e−7 |
| Derivative of independent analytic gradient along the displacement | 3.35e−9 | 3.36e−9 |

### A core integral check

For TeH₂⁺ and TeH₂ with LANL2DZ, `--diagnose --systems teh2+ teh2`
compares the molecular core Hamiltonian at displaced coordinates to
the analytic core derivative before the MP2 contractions. In PySCF
2.13 the largest matrix difference stays at 2.58e−7 Eh/bohr for
steps 0.004, 0.001 and 0.00025. At 0.001, differentiating the analytic
first derivative agrees with the analytic second derivative to
2.43e−13 Eh/bohr². The same slope test for MgH gives a matrix difference
below 3.41e−13 Eh/bohr.

Contracting the first difference with the relaxed density predicts
the observed energy slope error. For example, in TeH₂⁺ with exact SCF
the observed value is −5.15454e−8 and the prediction −5.15567e−8
Eh/bohr. The discrepancy left after this comparison is below 1.83e−11
Eh/bohr over the six Te systems and fits. This isolates the numerical
effect in the core integral path. Its cause inside the integration
routine has not been established. The diagnostic does not change the
derivatives used by the library.

## ORCA 7.0.0 controls

The [28 native calculations](../benchmarks/data/ump2_ecp_orca7.json)
use doublet TeH₂⁺, def2-SVP and a 28-electron Te ECP. All explicit
electrons are correlated. These are separate from the LANL2DZ tests.

```sh
python -m benchmarks.ump2_ecp_orca --aux "$CONDA_PREFIX/share/psi4/basis/def2-svp-ri.gbs" --exchange-probe
```

Add `--orca /path/to/orca --root NEW_DIR --write table.json` to
regenerate. Without the complete fit file, only the conventional
calculation is compared. The displacements and projections follow
[the NH₂ tests](M3_UMP2_HESSIAN.md#orca-700-and-the-ri-jk-gradient).
Both CPU and A100 reproduce the four energies within 2.11e−10 Eh,
the projected dipoles within 7.63e−11 e bohr, and their derivatives
within 6.00e−9 au. Energy slopes agree within 3.32e−9 Eh/bohr.

Conventional, RI-MP2 with exact SCF, and RI-J give gradient slopes
within 1.06e−9 Eh/bohr². For spin-scaled RI-MP2 with RI-JK the projected
gradient is lower by 1.051e−5 Eh/bohr and the gradient slopes differ by
8.52e−6 and 8.53e−6 Eh/bohr². Substituting a four-center explicit exchange
derivative in the benchmark reproduces all seven gradient projections
within 7.31e−11 Eh/bohr and their slopes within 1.36e−9 Eh/bohr².
As in NH₂, the fitted derivative agrees with the energy slope.
