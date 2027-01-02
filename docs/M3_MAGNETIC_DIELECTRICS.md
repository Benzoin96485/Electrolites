# Magnetic properties with Gaussian continuum charges

An all-electron RHF, UHF, RKS or UKS determinant in equilibrium
C-PCM, COSMO, IEF-PCM or SS(V)PE supplies the orbitals, orbital energies
and reaction field for the following properties.

* [NMR shielding and coupling](M3_NMR_CPCM.md) include NICS, orbital
  contributions, NCS and the longitudinal spin response in open shells.
* [Magnetizability](M3_MAGNETIZABILITY.md) uses first and second
  derivatives of the electrostatic potential in the London basis.
* [Spin-rotation and rotational g tensors](M3_SPINROT_PCM.md) use a
  co-rotating cavity. Masses and magnetic currents belong to the solute.
* [EPR g and hyperfine response](M3_EPR_RESPONSE.md#solution-orbitals-and-london-phases)
  use the scalar PCM reaction field and solute spin-orbit operators.
* [Harmonic VCD](M3_VCD_RESPONSE.md#moving-gaussian-continua) adds
  the nuclear derivatives of the cavity and its dielectric matrices.

```python
from pyscf import gto, scf
from electrolites import magnetizability as mag, nmr

mol = gto.M(atom="N .1 0 0; H 0 -1.51 1.13; H .19 1.51 1.13",
            basis="sto-3g", unit="bohr", spin=1, verbose=0)
base = scf.UHF(mol)                       # or base.to_gpu() before fitting
mf = base.density_fit(auxbasis="weigend").PCM()
mf.with_solvent.set(method="IEF-PCM", eps=5., lebedev_order=11)
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
print(nmr.shielding(mf)["total"])
print(nmr.spin_spin(mf, [(0, 1)])["K_iso"]["total"])
print(mag.magnetizability(mf)["total"])
print(mag.spin_rotation(mf)["total"], mag.rotational_g(mf)["total"])
```

Use direct SCF, RI-J or RI-JK with a native SWIG or ISWIG cavity.
Build the solvent after fitting and converge on the chosen backend.
The surface potential uses Gaussian sampling. The point-solute option
requires C-PCM with direct SCF. A change of geometry, density, surface,
model or dielectric calls for a new solution. Frozen charges, low-memory
GPU PCM and nonequilibrium solvent response are excluded. VCD
requires a differentiable cavity with a stable set of surface points.

## Stationary charges

At fixed geometry let $K q=R v$ with electrostatic potential $v$
and write $M=K^{-1}R$. The variation of the scalar energy
$v^TMv/2$ with respect to $v$ gives

$$
q_s=\tfrac12(M+M^T)v .
$$

The [London terms](../electrolites/_magnetic_pcm.py) use $q_s$
from the SCF. The scalar potential has zero first derivative in an
odd magnetic field. The derivatives of its AO matrices are essential
even in that case. The [longitudinal spin kernel](../electrolites/nmr.py)
uses $(M+M^T)/2$ acting on the variation of the potential from the sum
of both spin densities.

For COSMO, $K=S$ and $R=-fI$ with $f=(\epsilon-1)/(\epsilon+1/2)$.
For IEF-PCM and SS(V)PE, $f=(\epsilon-1)/(\epsilon+1)$ and
$R=-f[I-DA/(2\pi)]$, where $A$ contains patch areas and $D$ is the
normal derivative matrix. The two choices of $K$ are

$$
 K_\mathrm{IEF}=S-\frac{f}{2\pi}DAS,\qquad
 K_\mathrm{SS}=S-\frac{f}{4\pi}[DAS+(DAS)^T] .
$$

The same dielectric factor can survive a change between the latter
two methods. Checking $Kq-Rv$ against the stored forward charges
detects this mismatch without another factorization. We also compare
the stored energy, electrostatic potential and AO potential with the
variational field at the current density.

## Complex-field controls

```sh
python -m benchmarks.magnetic_pcm
python -m benchmarks.magnetic_pcm --step .0025
python -m pytest -q tests/test_magnetic_dielectrics{,_gpu}.py tests/test_spin_rotation_pcm.py
```

The [nine cases](../benchmarks/magnetic_pcm.py) combine COSMO, IEF-PCM
and SS(V)PE with direct SCF, RI-J and RI-JK, using water or NH₂,
STO-3G, the Weigend fitting basis, $\epsilon=5$ and Lebedev order 11.
Real Cartesian integrals with up to two extra powers of coordinates
generate polynomial London phases. The complex HF iterations recompute
the reaction field for every density. A finite magnetic field samples
six directions at two strengths. The independent energy derivative
uses the converged density for the total and the fixed-density
Lagrangian including the overlap constraint for the explicit term.

| Largest absolute difference | 0.005 a.u. | 0.0025 a.u. |
|---|---:|---:|
| Magnetizability (a.u.) | 7.47e−7 | 1.35e−7 |
| Explicit (a.u.) | 2.60e−8 | 9.70e−8 |
| Response (a.u.) | 7.40e−7 | 1.37e−7 |

The zero-field energies agree within 1.0e−13 Hartree. The largest
$|q_s-q|$ in electron charges is 6.94e−18 for COSMO, 2.07e−4 for
IEF-PCM and 7.22e−4 for SS(V)PE. Quadrature of the physical current
for a Gaussian probe gives every shielding component within 9.61e−6
ppm. Finite Gaussian moments reproduce all five Ramsey contributions
to the projected coupling within 3.10e−8 in units of $10^{19}$
T²/J. These checks compare with independent field evaluations of
the same Hamiltonian. The ORCA comparisons in the linked pages use
C-PCM.
