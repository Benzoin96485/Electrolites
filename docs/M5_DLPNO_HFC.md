# Spin densities and first-order properties of high-spin DLPNO-CCSD

[The F05 driver](../electrolites/dlpno_hfc.py) computes symmetric alpha and
beta AO density matrices, Mulliken and Löwdin spin populations, Fermi
contact and spin-dipolar hyperfine tensors, and electric field gradients.
It uses a real molecular UHF/QRO or ROHF reference, the ordinary local
CCSD energy, and the converged [open-shell adjoint](DLPNO_OPEN_GRADIENT.md).
The property equations originated in 9ff4b44. This version uses the
current fixed-frame Fock response and supports the
[spin-block QRO option](HFLD_QRO.md).
The [ORCA 7 comparison](DLPNO_HFC_ORCA7.md) documents a substantial
difference between small positive and zero PNO cuts for planar radicals.
The [memory audit](DLPNO_HFC_MEMORY.md) gives protected single-GPU
commands, complete H₂CO⁺ tensor records and a two-GPU validation path.

~~~python
from pyscf import gto, scf, df
from electrolites import dlpno_hfc

mol = gto.M(atom='N 0 0 0; H 0 .8 .6; H 0 -.8 .6', spin=1,
            basis={'N': 'cc-pcvdz', 'H': 'cc-pvdz'})
mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=200)
r = dlpno_hfc.kernel(mf, pno='tight', auxbasis=df.autoaux(mol),
                     qro_fock='spin_blocks', atoms=[0],
                     density=('unrelaxed', 'derivative'))
print(r.e_tot, r.hfc['unrelaxed'][0]['A_iso'])  # Eh and MHz
print(r.hfc['derivative'][0]['A_dip'])         # MHz
print(r.efg['derivative'][0]['V'])             # atomic units
print(r.populations['unrelaxed']['lowdin'])    # spin per atom
print(r.dm['unrelaxed'].shape)                 # (2, nao, nao)
~~~

The default is an unrelaxed density, all electrons correlated, the
ordinary tight PNO level, the CPU energy driver and NumPy response.
Choose a fitting set that includes the core. The spin density close to
a nucleus can be particularly sensitive to core polarization. Use
`frozen_core=True` to freeze the chemical core. The reference defaults
to the average-Fock QRO convention for UHF. The spin-block option can
change the frozen-core projector. For ROHF omit `qro_fock`.

* The other ordinary levels are `loose`, `normal` and `very_tight`.
  `pno='full'` retains the complete independent PAO and PNO spans and
  turns off pair, domain and coefficient screening for small-molecule
  controls. The overlap rank cutoff still applies. Keep all amplitudes
  converged and check the selected ranks when working near a threshold.
* `driver='gpu', backend='cupy'` uses the device CC driver, local GPU RI
  blocks and accelerated transpose contractions. Reference and orbital
  response, fitting metric and the property contractions run on the host.
  `driver='cpu'` uses local RI by default. A dense host replay can be
  requested with `integral_backend='dense'`.
* `dm`, `hfc`, `efg` and `populations` also contain the mean-field
  entry `'scf'`. The additive reference of the correlated density is the
  common spatial determinant. For UHF it is a QRO determinant. `atoms`
  selects tensor sites in order. Atomic populations always cover all
  atoms. Isotope overrides and units follow
  [efg_hfc](M1_EFG_HFC_BS.md).
* `dm, info = dlpno_hfc.densities(solver, 'derivative')` reuses an
  open-shell CPUUDLPNO or DLPNO_CCSD_T parent and returns the two
  dictionaries keyed by density type. It uses the CCSD component only.
  The replay checks the parent energy, pair classes and retained ranks.
  The property driver also checks both spin electron counts via the AO
  overlap, with an absolute tolerance of \(10^{-7}\).
  Each rerun invalidates the previous total before computing the new
  parent. A failed parent or response raises an exception. The property
  driver returns a result only after every requested density and tensor
  has been computed.

## Definition of the density

Perturb the one-electron Hamiltonian of each spin by a real symmetric
matrix \(h^\sigma \mapsto h^\sigma + \lambda W^\sigma\).
For converged residuals \(R(t,\lambda)=0\) and energy \(E(t,\lambda)\)
use the stationary Lagrangian

\[
 {\cal L}=E+z^T R,\qquad R_t^T z=-E_t,\qquad
 \frac{d E}{d\lambda}=\sum_\sigma {\rm tr}(D^\sigma W^\sigma).
\]

Each reverse solve includes the sources of all energy terms in the
selected DLPNO-CCSD calculation. These include this implementation's
LMP2, weak-pair, distant-pair and PNO-truncation contributions when
present. The reference contributes the occupied determinant density
explicitly. The correlation Hamiltonian uses the same external field
in its two spin Fock matrices. For UHF/QRO the UHF and QRO Fock leaves
both receive this field. The orbital response adds the corresponding
adjoints and symmetrizes the result. A pure one-electron perturbation
requires only coefficient sources from RI backtransformation. The
adjoint skips nuclear derivatives of the auxiliary metric and AO
three-center integrals.

* `unrelaxed` holds the reference determinant, localized occupied
  orbitals, PAOs and both PNO generations fixed. Their internal virtual
  rotations are a choice of coordinates. Retaining off-diagonal Fock
  derivatives in the fixed frame avoids denominators between degenerate
  virtual orbitals. The selected subspace is held fixed in both the
  energy correction and the CC residual. In a complete space this gives
  the symmetric part of the usual CCSD Lambda one-particle density.
  The fixed replay directly uses the converged parent's reference and
  localized coefficients, including its exact frozen-core boundary.
  It skips a second SCF response and Boys refinement. A transported
  amplitude guess still has to pass the energy and residual checks.
* `derivative` follows the SCF, QRO, frozen-core, localization and
  PNO response of the truncated energy. Discrete selections, including
  the retained occupation clusters, must remain unchanged. The derivative
  can change rapidly when a dropped occupation approaches a retained
  one. It can fail at a change of localization basin or a singular SCF
  response. A centered difference crossing such a boundary measures a
  different quantity.

For a first-order spin field \(W^\alpha=-W^\beta\), the coupling
involves \(D^\alpha-D^\beta\) and normalization by \(2S\). Equal
perturbations probe the charge density. The EFG includes the nuclear
term after the electronic contribution has been evaluated.
The contact and spin-dipolar tensor use the point-nucleus,
nonrelativistic convention of the
[ORCA 7 EPR manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/epr.html).

## Independent checks

[The finite-field benchmark](../benchmarks/dlpno_hfc_fields.py) builds
a conventional PySCF UCCSD problem from the same reference determinant,
exact determinant Coulomb and exchange, and a full RI-fitted correlation
ERI array. The unrelaxed check solves UCCSD in the perturbed field with
fixed occupied and virtual projectors. The derivative check repeats
the UHF, QRO, localized CCSD calculation at each field. The contact
operator comes directly from the AO values at the nucleus. A displaced
Coulomb origin with two step lengths gives the mixed \(xz\) second
derivative used for the dipolar and electronic EFG checks.

Here are the hydrogen results for tilted BeH, 6-31G with cc-pVDZ-RI,
all electrons correlated. Absolute discrepancies use extrapolated central
differences with field strengths \(4\times10^{-4}\) and
\(2\times10^{-4}\) in atomic units.

| Mode | \(A_{\rm iso}\) (MHz) | Error | \(A_{xz}^{\rm dip}\) (MHz) | Error | \(V_{xz}^{\rm el}\) (a.u.) | Error |
|---|---:|---:|---:|---:|---:|---:|
| Unrelaxed | 218.93887985 | 1.13e−6 | 6.15077466 | 3.76e−8 | −0.20241055 | 6.01e−11 |
| Derivative | 220.78252269 | 1.96e−7 | 6.13283992 | 1.61e−8 | −0.20235103 | 2.84e−11 |

On asymmetric NH₂, 6-31G, all-electron full-space QRO and ROHF energies
are within \(3.4\times10^{-12}\) Eh of conventional UCCSD. Unrelaxed
density elements agree within \(2.2\times10^{-11}\). A separate
spin-block QRO control freezes one core orbital in both solvers.
The fixed-selection derivative also passes a mixed contact and dipole
field on frozen-core NH₂ at finite ordinary PNO cuts. The two step
errors are \(7.55\times10^{-8}\) and \(1.89\times10^{-8}\) for QRO and
\(8.28\times10^{-8}\) and \(2.07\times10^{-8}\) for ROHF. The two
extrapolated errors are below \(5\times10^{-11}\).

With two SOMOs, conventional UCCSD and the full-space unrelaxed density
agree within \(4.4\times10^{-11}\) per matrix element on triplet NH
and CH₂ (6-31G), and within \(1.2\times10^{-11}\) on triplet O₂
(6-31G and cc-pVDZ at 1.2 Å). The preliminary LMP2 iteration failed
to converge on O₂/STO-3G at this geometry. An unconverged reference
or parent is an error.

A100 tests include truncated UHF/QRO and ROHF NH₂ and a full-space
triplet CH₂. They compare both densities, EFGs and all hyperfine tensor
components with the CPU results. The tests also check real device
integrals and the absence of nuclear integral derivative work.
With two GPUs the NH₂ QRO test also splits CCSD residual rows across
both devices and checks the same properties against the CPU solver.
A separate test compares a fresh density to a CC restart from a saved PNO checkpoint.
The near-planar, slightly pyramidal CH₃ test uses both frozen-core QRO
choices and compares each energy and density with its own UCCSD control.

~~~bash
python -m benchmarks.dlpno_hfc_fields
python -m pytest -q tests/test_dlpno_spin_field.py tests/test_dlpno_hfc.py
python -m pytest -q tests/test_dlpno_hfc_gpu.py
~~~

## Scope of the comparison

The open-shell reference and local excitation model follow the existing
[Saitow et al. 2017](https://doi.org/10.1063/1.4981521) implementation.
[Saitow and Neese 2018](https://doi.org/10.1063/1.5027114) report a
DLPNO Lagrangian for high-spin densities. The full 2018 text was not
available for this audit. The ORCA manual identifies two specialized
truncation settings as Default1 and Default2. This driver does not
expose those settings, assign any HFC-specific singly occupied or
core scale, or claim a match to the 2018 weak-pair density convention.

No solvent, ECP, relativistic operators, spin-orbit hyperfine correction,
fragment-dependent thresholds, or triples density is included. The
molecular reference must use integer occupied-first orbitals, and the
response requires Boys localization. The full-space benchmark is for
small molecules. The response can cost substantially more memory and
time than one energy evaluation.
