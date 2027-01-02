# Unrestricted MP2 force constants and harmonic IR

Use canonical UHF orbitals to compute total first and second energy
derivatives. The same calculation gives a relaxed atomic polar tensor
(APT), a dipole including nuclear charges and the electronic static
polarizability. Force constants include nuclear repulsion.

```python
from pyscf import gto, scf
from electrolites import mp2_hessian
from electrolites.dlpno_ump2 import tighten

mol = gto.M(atom='N 0 0 0; H 0 .80 .62; H .05 -.82 .60',
            basis='sto-3g', spin=1, verbose=0)
mf = tighten(scf.UHF(mol).run(conv_tol=1.e-12))
opt = dict(frozen=1, auxbasis='def2-svp-ri')
ir = mp2_hessian.infrared(mf, mass=[14., 1., 2.], **opt)
print(ir['frequency'], ir['ir_intensity'])
print(ir['gradient'], ir['hessian'], ir['apt'])
```

Use `gradient(mf, **opt)` for a total gradient in Eh/bohr, or
`kernel(mf, **opt)` for both gradient and Hessian. Cartesian Hessian
indices are (atom, atom, displacement, displacement). APT indices are
(atom, displacement, dipole). Inspect the gradient before interpreting
harmonic spectra. The example geometry only illustrates the interface.

- Omit `auxbasis` for four-center UMP2 on an exact reference. Specify
  the correlation fit independently of an exact, RI-J or RI-JK SCF.
  Both metrics must be full rank. Use `c_os` and `c_ss` to scale the
  opposite- and same-spin components.
- `frozen` accepts an occupied count, a set of indices as a list, or
  two lists for different alpha and beta cores. Frozen orbitals enter
  the SCF response. A boundary through a degenerate subspace is rejected.
- This in-core implementation requires real canonical orbitals, a
  complete overlap-orthonormal frame, separated occupied and virtual
  spaces and a bare molecular Hamiltonian in vacuum. Both all-electron
  and [scalar ECP](M3_MP2_ECP_NUCLEAR.md) references work. An RHF
  input to `directional` or `infrared` is split into spin orbitals.
  RHF `gradient` and `kernel` keep the separate
  [closed-shell calculation](M3_MP2_RI_HESSIAN.md).
- `directional` and `infrared` take `backend='numpy'` or `'cupy'`.
  The default follows the orbitals. Pair transforms, metric solves and
  amplitude contractions can use a device. AO integral derivatives,
  orbital equations and final arrays are on the host. Limit the number
  of directions for large systems. With n directions the implementation
  evaluates n(n+1)/2 analytic curvatures.

## Mixed derivatives

```python
import numpy as np

v = np.array([[.1, .3, -.1], [.4, -.4, .2], [.6, -.2, .2]])
f = np.array([.3, .5, .8])
d = mp2_hessian.directional(mf, [v, 0*v], fields=[0*f, f], **opt)
print(d['hessian'][0, 0], -d['hessian'][0, 1], -d['hessian'][1, 1])
print(d['components']['ab'], d['response_residual'])
```

The printed scalars are the curvature along v, the APT projected onto
v and f, and the polarizability along f. Directions and fields are in
atomic units with no implicit normalization. The complete matrices split
into `reference`, `aa`, `ab` and `bb` terms. Mixed entries use the
polarization identity, so their symmetry is built in. Independent
displaced observables test their values.

The [local UHF response](M5_DLPNO_UMP2.md) supplies first and second
orbital derivatives without localization in this path. Project the
virtual frame out of the responding occupied space and differentiate
its symmetric orthonormalization at the identity. Retain the full
occupied and virtual Fock blocks in the transported frame. The UMP2
equations use all occupied-virtual products and no pair cutoffs.

Write $D$ for the sum of occupied Fock actions minus both virtual
actions and $K$ for the transformed interaction. For equal spins
antisymmetrize $K$ in the virtual indices and multiply all energies by
one quarter. In each class $D T=K$ and $B=K'-D'T$. Stationarity gives

$$
E'=T:(2K'-D'T),\qquad
E''=T:(2K''-D''T)+2 B:D^{-1}B .
$$

Only the unperturbed $D$ is diagonal. With RI, differentiate the
three-center products and inverse metric twice, including both moving
auxiliary bases if the SCF also uses a fit.

## Independent controls

Run `python -m benchmarks.ump2_hessian` with either the default or
`--backend cupy`. For NH₂ in STO-3G and 6-31G, two field signs, frozen
core and spin-scaled all-electron cases, displaced PySCF UMP2 energies
give correlation curvatures within 7.28e−9 and total slope components
within 1.41e−10 au. The independent local pair equations in the full
space give reference and spin components within 1.75e−13 for exact,
RI-J and RI-JK SCF on CPU and A100.

The PySCF UMP2 gradient is sensitive to the adjoint solve in these
small examples. The benchmark assembles the same adjoint operator by
applying its matrix-vector product to each basis vector, then replaces
only the iterative solve during the comparison.

| Basis | Default adjoint residual | Default gradient error | Dense gradient error | Dense gradient slope error |
|---|---:|---:|---:|---:|
| STO-3G | 1.86e−5 | 1.24e−7 | 4.03e−16 | 3.93e−12 |
| 6-31G | 2.59e−6 | 1.67e−8 | 7.32e−16 | 1.18e−10 |

These are upper bounds for the residual and projected errors in atomic
units. This substitution is confined to the benchmark.

## ORCA 7.0.0 and the RI-JK gradient

`python -m benchmarks.ump2_hessian_orca --exchange-probe` replays
[42 calculations](../benchmarks/data/ump2_hessian_orca7.json).
Regenerate with `--orca /path/to/orca --root NEW_DIR --write table.json`.
The inputs use UHF/cc-pVDZ with one frozen core, relaxed dipoles, no
symmetry and displacements 0, ±0.001, ±0.002 and ±0.004 bohr times v.
Both four-point slope estimates use the v and f above.

Conventional NH₂ and triplet CH₂, plus RI-MP2 NH₂ with exact or
RI-J SCF, give projected gradient slopes within 1.99e−8 Eh/bohr².
Across all six series including RI-JK and spin-scaled RI-JK, the
projected dipole slopes agree within 6.32e−8 au. ORCA energy slopes
agree within 1.65e−9 Eh/bohr. The second differences of the printed
energies lose precision, with errors up to 6.22e−6 Eh/bohr².

| NH₂ RI-JK | Gradient minus analytic | Gradient slope error at 0.001 | At 0.002 |
|---|---:|---:|---:|
| RI-MP2 | −5.00025e−6 | −3.62552e−5 | −3.62621e−5 |
| SCS, 1.2 and 1/3 | −5.00596e−6 | −3.62522e−5 | −3.62595e−5 |

A separate gradient calculation changes only the explicit exchange
integral derivative from fitted to four-center. The stationary density,
orbital Hessian, density response kernel and correlation fit stay the
same. This reproduces all 14 ORCA gradient projections to 1.34e−10
Eh/bohr and both sets of slopes to 4.98e−9 Eh/bohr². It also reproduces
the discrepancy with the ORCA energy slopes. These observations support
the same explanation as the
[closed-shell controls](M3_MP2_RI_RAMAN.md#native-gradient-diagnostics).
They do not establish how the executable is implemented. The library
differentiates fitted exchange consistently with the SCF energy.
