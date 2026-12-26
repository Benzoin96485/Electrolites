# Magnetic properties of CCSD

The magnetic part of the [roadmap](Electrolites_Next_Development_Plan.md) entries E05, I01, I02 and I07.
`electrolites.cc_magnetic` computes GIAO shieldings, EPR g and hyperfine tensors, the spin–spin part of the
zero-field splitting (ZFS) and Fermi-contact nuclear couplings of CCSD, for RHF and UHF references. The electric
part is in [cc_polarizability](M3_CC_POLARIZABILITY.md), the MP2 analogue in [mp2_magnetic](M3_MP2_MAGNETIC.md).

## Usage

```python
from pyscf import gto, scf
from electrolites import cc_magnetic

mol = gto.M(atom="O 0 0 0; H 0 .76 .59; H 0 -.76 .59", basis="cc-pvdz")
mf = scf.RHF(mol).run(conv_tol=1e-11, conv_tol_grad=1e-8)
st = cc_magnetic.solve(mf)                         # amplitudes, multipliers, densities
r = cc_magnetic.shielding(st)                      # r["total"], r["isotropic"], r["scf"] in ppm

fixed = cc_magnetic.solve(mf, orbitals="unrelaxed")
cc_magnetic.spin_spin(fixed)["J_fc"]               # Hz

nh = gto.M(atom="N 0 0 0; H 0 0 1.036", basis="cc-pvdz", spin=2)
st = cc_magnetic.solve(scf.UHF(nh).run(conv_tol=1e-11, conv_tol_grad=1e-8), device="gpu")
cc_magnetic.g_tensor(st).shift_ppm
cc_magnetic.hyperfine(st)[0]["A_total"]            # MHz, also A_iso, A_dip, A_orb
cc_magnetic.zfs_spin_spin(st).D_cm
```

| Item | Supported |
|---|---|
| Methods | CCSD, and CCD with relaxed orbitals |
| Reference | real canonical RHF and UHF with exact integrals. `mf` can also be a GPU4PySCF object |
| Orbitals | `'relaxed'` (default) or `'unrelaxed'` |
| Frozen core | any number of frozen orbitals per spin, with their response |
| Shielding | London orbitals (GIAO), atoms or points, relaxed orbitals |
| g tensor | GIAO (relaxed), or a common origin (both), operators of [epr_response](M3_EPR_RESPONSE.md) |
| Hyperfine | contact, dipolar and second-order spin–orbit terms |
| ZFS | first-order spin–spin term from the two-particle density, S ≥ 1 |
| Nuclear coupling | Fermi-contact term |
| Device | NumPy, or CuPy with `device='gpu'` |

Not supported: CCSD(T), CC2, CC3 and CCSDT, the other methods of `cc_family` (see below), ROHF, density fitting,
ECPs with London orbitals or g, X2C, solvent, the explicit two-electron spin–orbit operator (`SOC2` of ORCA), the
spin–orbit part of the ZFS, the diamagnetic gauge correction of the hyperfine tensor, and the PSO, DSO and SD parts of J.

## Definition

With F the Fock matrix and $V=\langle pq||rs\rangle$ over spin orbitals, all properties are derivatives of

```math
\mathcal L=E_{HF}+\langle 0|(1+\Lambda)e^{-T}(F+V)_N e^{T}|0\rangle+\sum_{ai}z_{ai}F_{ai}+\sum_{fi}z_{fi}F_{fi}.
```

$f$ is a frozen and $i$ an active occupied orbital. "Unrelaxed" leaves out the last two terms and the response of
the orbitals. First-order properties are

```math
\frac{dE}{dx}=\sum_{pq}h^x_{pq}D_{pq}+\tfrac14\sum_{pqrs}V^x_{pqrs}\Gamma_{pqrs}.
```

The spin densities give the contact and dipolar hyperfine terms. The operator of the ZFS term acts on
two electrons, and

```math
D_{KL}=\frac{g_e^2\alpha^2}{8S(2S-1)}\sum_{\mu\nu\kappa\lambda}
\left(\mu\nu\left|\frac{r^2\delta_{KL}-3r_Kr_L}{r^5}\right|\kappa\lambda\right)q_{\mu\nu,\kappa\lambda},\qquad
q=\langle 2s_{1z}s_{2z}-s_{1x}s_{2x}-s_{1y}s_{2y}\rangle .
```

For a second-order property the density in the field $x$ is contracted with the operator of $y$ (the asymmetric form),

```math
\frac{d^2E}{dx\,dy}=\sum_{pq}h^{xy}_{pq}D_{pq}+\sum_{pq}h^y_{pq}\frac{dD_{pq}}{dx}.
```

Three field directions serve all nuclei of a shielding calculation and the g tensor. Three spin–orbit
components serve all hyperfine tensors. J needs one perturbation for every second nucleus.

**Imaginary perturbations.** $\mathcal L$ is analytic in F and V. A magnetic operator $ih$ with $h$ real and antisymmetric
can therefore be replaced by the real matrix $h$. Only the parity under exchange of creation and annihilation
indices differs from an electric perturbation. The response of the orbitals has the opposite parity, and
$\mathcal L$ is replaced by the mean of itself and its complex conjugate, which symmetrizes the densities.

**Complex step.** The amplitude equation is $A\,t^x=-\xi^x$, and $A^T\lambda^x=-(\eta^x+F t^x)$ for the multipliers. The
sources, and the first-order densities and orbital gradients, are directional derivatives of the unperturbed
expressions. The code evaluates these expressions with complex arguments,

```math
f'(x;d)=\mathrm{Im}\,f(x+i\epsilon d)/\epsilon,\qquad \epsilon=10^{-40}.
```

This has no subtraction and no step error. So one routine for the residual, one for $\partial\mathcal L/\partial t$, one for the
densities and one for the orbital gradient provide everything. The Jacobian products and the linear solver are those of
`cc_polarizability`.

**London orbitals.** The orbitals are orthonormalized symmetrically in the field, $-\tfrac12 S^x$, and then rotated.
F, V and S contain the complete first-order London terms with exact four-index integrals.

**Other cc_family methods.** CCD is CCSD without singles. QCISD, the CEPA methods and CISD are not expectation values
of a transformed Hamiltonian with the operators above. They need their own Λ equations for non-symmetric integrals and are not included.
CCSD(T) needs the derivative of the triples in perturbed orbitals and is not included either.

**Choices.** `mean_field='scf'` (default) builds the spin–orbit mean field from the SCF density,
`'correlated'` from the CCSD density, as ORCA does. With fixed orbitals g depends on the gauge origin. The default there is
the centre of the SCF spin density. The two-electron gauge term includes the response of the mean field
([SCF document](M3_EPR_RESPONSE.md)), which makes the GIAO result independent of the position of the molecule.
CCSD J couplings with relaxed orbitals inherit the triplet instabilities of the RHF reference. Fixed orbitals are the usual choice.

## Validation

`python -m pytest -q tests/test_cc_magnetic.py`: 15 tests, about 25 s on 4 threads.

The main reference is an independent program in the tests: a complex SCF in a finite field with London orbitals, followed by
PySCF's complex GCCSD iterations on the transformed integrals. It uses no Λ, response or Z-vector equations.
The limits below are those of the tests.

| Check | Limit |
|---|---:|
| Correlation energy against that program (CCSD, CCD, frozen core, RHF, UHF) | 1e-9 Eh |
| Shielding, mixed second derivative of the energy, extrapolated from two steps, H₂O and NH₂ | 2e-4 ppm of 8–15 ppm |
| Field × spin–orbit and nuclear moment × spin–orbit, NH₂, relaxed with frozen core and unrelaxed | 2e-5 relative |
| Fermi contact, H₂O, relaxed and unrelaxed. Exchange of the two nuclei | 1e-5 and 1e-7 relative |
| Relaxed density against the energy with a random operator | 1e-7 |
| Unrelaxed density against PySCF | 1e-7 |
| Spin–spin D: CCSD energy with the two-electron dipolar operator in SCF and CCSD, CH₂, with and without frozen core | 1e-6 cm⁻¹ |
| H₂ singlet: shielding and J against FCI (relaxed and unrelaxed J are equal) | 1e-5 ppm, 1e-6 relative |
| Triplet HeH⁺: A(SOC) and spin–spin D against FCI, g relaxed = unrelaxed | 1e-6 relative, 1e-7 cm⁻¹, 1e-4 ppm |
| Translation by 7 bohr: shielding, g (both mean fields), A | 1e-5 ppm, 1e-3 ppm, 1e-5 MHz |
| UHF against RHF, H₂O | 1e-5 ppm and Hz |
| GPU against CPU, H₂O, NH₂ doublet and quartet, 6-31G (`tests/test_cc_magnetic_gpu.py`) | 1e-6 in every unit |

### ORCA 7.0.0

`python -m benchmarks.cc_magnetic` compares with [seventeen AUTOCI-CCSD calculations](../benchmarks/data/cc_magnetic_orca7.json),
all electrons correlated because ORCA's second derivatives require it. Correlation energies agree within
2e-9 Eh. Largest absolute differences of all tensor elements or principal values:

| Property | Cases | Difference |
|---|---|---:|
| GIAO shielding, relaxed | H₂O, H₂CO, NH₂ cc-pVDZ, HF, H₂O and NH₃ cc-pVTZ | dia 6e-7, para 2.2e-5 ppm (correlation parts up to 190 ppm) |
| g: mass, one-electron gauge and both spin–orbit terms | NH₂ and NH GIAO relaxed, NH₂ and CN unrelaxed | 0.05 ppm (ORCA prints 0.1 ppm) |
| A(FC), A(SD) | the same | 2.3e-4 MHz, but A(FC) of CN 1.3e-3 MHz |
| A(ORB) | the same | 5e-5 MHz (ORCA prints 1e-4) |
| Spin–spin D | NH cc-pVTZ, O₂ and CH₂ relaxed, CH₂ unrelaxed | 4e-8 cm⁻¹ |
| J(FC), unrelaxed | HF cc-pVTZ, N₂ and H₂O cc-pVDZ | 7e-6 Hz |

- **Centre of spin density.** For NH₂ and CN ORCA prints origins of (0.019, 0.026, 0.242) and (0, 0, 1.205) bohr. The
  centres of the SCF spin density are (0.000, −0.002, 0.001) and (0, 0, −2.662), those of the CCSD spin density
  (0.001, −0.001, 0.018) and (0, 0, −0.458). The comparison uses the coordinates that ORCA prints and then agrees.
  With our own centre, one g component of NH₂ differs by 105 ppm (one-electron SOC part) and CN by 490 ppm. How ORCA defines
  its centre is not known. The [SCF module](M3_EPR_RESPONSE.md) shows the same.
- **Two-electron gauge term.** The definition differs, as described for the [SCF module](M3_EPR_RESPONSE.md). It is not compared.

## Cost

All integrals and densities over spin orbitals are kept, also for RHF. With $n$ spin orbitals
about $13n^4$ numbers are needed on the CPU and $19n^4$ on the GPU, and `solve` checks this against `max_memory` or the free device memory.
Time scales as $n^4 n_{occ}^2$ for each iteration. The code is meant for small molecules.

One run each on a shared node; the CPU numbers (16 threads) depend on its load.

| Case, cc-pVTZ | Spin orbitals | Device | `solve` | `shielding` | Peak memory |
|---|---:|---|---:|---:|---:|
| NH (UHF) | 88 | A100 | 1.4 s | 2.7 s | 8.5 GB |
| NH (UHF) | 88 | CPU | 33 s | 105 s | 6.4 GB |
| H₂O | 116 | A100 | 2.6 s | 7.4 s | 27.2 GB |
| H₂O | 116 | CPU | 65 s | 341 s | 19.2 GB |

In CuPy 14.0.1 a `.real` or `.imag` view that spans more than 2 GiB (from 108 spin orbitals) reads wrong
addresses. It gives wrong numbers or a crash. The code takes imaginary parts by contiguous slabs instead.

## Not tested

Heavy elements, near-degenerate references, linear dependencies, molecules with more than four atoms,
literature benchmark values and comparison with experiment.

## Sources

The equations were derived from the Lagrangian above and not compared term by term with the articles.

- CCSD shieldings: J. Gauss, J. F. Stanton, J. Chem. Phys. 102, 251 (1995), [10.1063/1.469397](https://doi.org/10.1063/1.469397);
  103, 3561 (1995), [10.1063/1.470240](https://doi.org/10.1063/1.470240).
- CC g tensors: J. Gauss, M. Kállay, F. Neese, J. Phys. Chem. A 113, 11541 (2009), [10.1021/jp9028535](https://doi.org/10.1021/jp9028535).
- CC spin–spin couplings: S. A. Perera, M. Nooijen, R. J. Bartlett, J. Chem. Phys. 104, 3290 (1996), [10.1063/1.471092](https://doi.org/10.1063/1.471092).
- Complex step: W. Squire, G. Trapp, SIAM Rev. 40, 110 (1998), [10.1137/S003614459631241X](https://doi.org/10.1137/S003614459631241X).
- Definitions of the ORCA properties: [ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/), sections 3.13.4, 5.22 and 5.23.
