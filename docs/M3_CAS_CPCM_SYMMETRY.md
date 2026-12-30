# CASCI and CASSCF with point-group symmetry in equilibrium C-PCM (H03)

The [CAS reaction-field driver](M3_CAS_CPCM.md) accepts a finite Abelian
molecular group. It builds an atom-centred surface in the **symmetry frame**,
uses the input frame for the electronic structure, and checks that the two
problems retain the same symmetry. An aligned geometry is convenient but
the input coordinates may be rotated and translated.

## Use

```python
from pyscf import gto, mcscf, scf
from pyscf.solvent.pcm import PCM
from electrolites import cas_pcm, symmetry

mol = gto.M(atom='C 0 0 0; O 0 0 1.205; H 0 .943 -.587; H 0 -.943 -.587',
            basis='def2-svp', symmetry='C2v', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-12)
pcm = PCM(mol).set(method='C-PCM', eps=78.3553, lebedev_order=17,
                   surface_discretization_method='ISWIG')
mc = mcscf.CASSCF(mf, 3, 4)
mo = mc.sort_mo_by_irrep({'B1': 2, 'B2': 1}, {'A1': 5, 'B2': 1})
mc = symmetry.set_roots(mc, [(1, 'A1', 1), (1, 'A2', 1)], mo_coeff=mo)
s = cas_pcm.SolvatedCAS(mc, pcm).run()
assert s.converged
print(s.e_tot, s.labels, s.field.errors)

# Relax the equilibrium solvent around one particular root at fixed orbitals.
ci = symmetry.set_roots(mcscf.CASCI(mf, 3, 4), [(1, 'A2', 1)], mo_coeff=s.mo_coeff)
excited = cas_pcm.SolvatedCAS(ci, pcm).run()
assert excited.converged
print(excited.e_tot, excited.labels)
```

The first calculation has one common reaction field for two singlets.
Its average is −113.7365895403 Eh. The second selects the lowest singlet
in A₂ and gives −113.6611507261 Eh. To form a state-specific
equilibrium excitation energy, solve another CASCI for the reference
state on the same orbitals and subtract its energy. A state of the
common field and a state-specific energy use different functionals.

For the device route, replace the SCF and CAS constructors as follows.

```python
from gpu4pyscf import scf as gscf
from electrolites import casscf_gpu

mf = symmetry.adapt(gscf.RHF(mol)).run(conv_tol=1.e-12)
mc = casscf_gpu.CASSCF(mf, 3, 4, density_fit=False)
```

The remaining steps, including `symmetry.set_roots`, are the same.
GPU4PySCF supplies the cavity, PCM system and electrostatic integrals.
The CAS solver retains its [exact or fitted device path](M4_SYMMETRY.md).
The symmetry checks, AO frame transformations, spin diagnostics and
charge iteration bookkeeping use NumPy on the host. The input SCF
itself is separate. For an arbitrarily rotated structure a vacuum
symmetry-adapted SCF avoids an initial laboratory-frame PCM grid.

## Root definition

- The active orbital irreps are recomputed from the input coefficients
  even when the array has a pre-existing `orbsym` tag. A tag may have
  survived column reordering. Each CI solver receives the verified active
  labels before its first fixed-orbital kernel call. The allowed orbital
  rotations for CASSCF are those of PySCF's symmetry-adapted driver.
- A single `wfnsym` selects one spatial block. Without this setting, the
  initial CI vector can identify the block, otherwise the reference
  determinant supplies it. A spatial block can contain several total
  spins. Use `symmetry.set_roots` for specified multiplicities. In the
  formaldehyde (4,3) example the lowest A₂ root with $M_S=0$ is a triplet.
  Choosing A₂ alone therefore does not select the lowest singlet A₂.
- A plain multiroot CASCI accepts zero-based `state` or normalized
  `weights`. Its ordering is followed by maximum overlap with the previous
  CI vectors on fixed orbitals. A selected root with squared overlap no
  greater than one half (within roundoff) is ambiguous and raises an error.
  A state-average solver uses its own weights and its within-block energy
  order. `symmetry.set_roots` preserves the order of the specified blocks.
  No ordering across blocks by global energy is implied.
- Each solved CI vector is tested in the determinant basis for weight
  outside its requested irrep (limit $10^{-10}$). Within a common
  electron-number, spin-projection and spatial sector, returned vectors
  must be normalized and orthogonal within $10^{-7}$. Explicit spin
  penalties are checked against the resulting $\langle S^2\rangle$
  to $10^{-6}$. `s.labels` reports the **free energies**, measured
  multiplicities, irreps and irrep weights. Raw fixed-field eigenvalues
  such as those read from `s.mc` count the electrostatic interaction
  differently and should not replace `s.e_states`.

## Quadrature, operator and derivative

Cossi, Barone and Robb, [J. Chem. Phys. 111, 5295 (1999)](https://doi.org/10.1063/1.479788),
pp. 5297–5298, Eqs. (19)–(21) and (24)–(26), give the electrostatic energy
and operator. The energy here remains $G=\phi^T Q\phi/2$ with the static
C-PCM kernel and the full reaction potential in the Hamiltonian. The
[state-average functional](M3_CAS_CPCM.md#energy-functional) and the
finite-group construction below are extensions of the single-state
electrostatic result. No new solvent parameters enter.

In a D₂h subgroup each operation acts by sign changes in the appropriate
orthogonal coordinate frame. For molecular origin $r_0$ and symmetry
axes $A$, build the PCM integral molecule at

$$X'=(X-r_0)A^T.$$

The original molecular geometry, AO coefficients and electronic integrals
are unchanged. For every operation, the code tests the atom permutation,
the bijection of retained points with the correct parent atoms, positions,
normals, Lebedev weights, switching function, areas and charge exponents.
This includes the effects of SWIG or ISWIG point removal. The surface has
the ordinary number of points for that aligned orientation. The code
neither replicates the mesh over the group nor projects a broken-symmetry
density back into an allowed block.

Let the aligned basis functions in the original frame be $\chi'=\chi U$.
The [AO rotation](M4_SYMMETRY.md) acts on every contracted shell. At the PCM
boundary use

$$D'=U^{-1} D U^{-T},\qquad V=U^{-T}V'U^{-1}.$$

The second relation follows by differentiating $G$ and preserves
$\mathrm{Tr}(D V)=\mathrm{Tr}(D'V')$. Cartesian higher angular momentum
shells require the inverse even for an orthogonal coordinate rotation.
The internal `s.field.static.mol`, its surface and point order refer to
the aligned frame. Transform the grid back by
`grid_coords @ mol._symm_axes + mol._symm_orig` to compare against a
laboratory-frame integral evaluation.

During the solution each state density, the solute potential, charges
and AO reaction matrix are checked against the operations. For a real
one-dimensional irrep the density of a pure state is totally symmetric,
including for non-totally-symmetric wave functions. A classical ensemble
of different irreps has the same invariance. The constraints include
$R_g D R_g^T=D$ and $R_g^T V R_g=V$ for the input-frame AO coefficient
representation $R_g$. The default maximum absolute tolerance is $10^{-8}$
in atomic units for these arrays, $10^{-9}$ for the surface checks.
The maxima are available in `s.field.errors`. Geometry, basis, cavity,
field and irrep mismatches fail explicitly. This does not establish
stability against symmetry-breaking orbital variations.

## Reproducible checks

```bash
python -m pytest -q tests/test_cas_pcm_symmetry*.py
python -m pytest -q tests/test_cas_pcm*.py tests/test_symmetry.py tests/test_symmetry_gpu.py
python -m benchmarks.cas_pcm_symmetry --orders 17 29 41
python -m benchmarks.cas_pcm_symmetry --gpu --orders 17 29
python -m benchmarks.cas_pcm_symmetry --orca "$ORCA_PATH/orca" --scratch "$scratch"
```

The last invocation creates three new input and output folders for ORCA
7.0.0. Pass only `--scratch` to reuse them. Results below used PySCF
2.13.0, GPU4PySCF 1.8.1 and double precision. With CUDA hidden, the
first command passed 15 tests and skipped the device module. On the
A100, the five device-specific tests passed, and the second command
passed all 89 tests including the earlier CAS and point-group checks.
Point closure is the largest
nearest-image distance under any group operation in bohr. Operator defects
are $\max_{g,p,q}|(R_g^T V R_g-V)_{pq}|$ in Hartree.

### Independent grid and AO checks

Rotate the formaldehyde geometry by the rotation vector $(0.34,-0.66,0.89)$
in radians, translate by $(3,4,-5)$ bohr, keep that orientation in
`symmetry.symmetrize` and solve RHF/6-31G in vacuum. Compare the two
order-17 cavities for **the same density** and $\epsilon=78.3553$.

| Mesh | Points | Closure | Operator defect | $G$ (mEh) |
|---|---:|---:|---:|---:|
| SWIG, unrotated | 282 | <1e−14 | <1e−15 | −8.383997 |
| SWIG, rotated, laboratory axes | 282 | 0.83147 | 1.45e−5 | −8.386593 |
| SWIG, rotated, symmetry axes | 282 | 1.78e−15 | <1e−15 | −8.383997 |
| ISWIG, unrotated | 292 | <1e−14 | <1e−15 | −8.371259 |
| ISWIG, rotated, laboratory axes | 299 | 1.03682 | 5.15e−5 | −8.366322 |
| ISWIG, rotated, symmetry axes | 292 | 1.78e−15 | <1e−15 | −8.371259 |

Matching point counts alone would have missed the SWIG defect. The
independent integral test evaluates the electrostatic potential and
AO reaction matrix directly at the back-transformed points with the
original input-frame Gaussian basis. It covers spherical and Cartesian
6-31G* shells to $2\times10^{-12}$ a.u. The quadratic energy is also
differenced along a symmetric density displacement. For CASSCF, a
separate full-integral functional tests displaced orbital and CI slopes
at steps 0.002 and 0.001 with extrapolated tolerance $10^{-7}$.

### Root, density and ORCA comparisons

The benchmark uses formaldehyde/def2-SVP and SA-CASSCF(4,3) with
equal weights on the singlet A₁ and A₂ roots. Repeat using a molecule
with symmetry disabled, a common starting orbital matrix and the first
two singlets in C₁. Over the three CPU ISWIG grids, maximum absolute
differences were $3.13\times10^{-13}$ Eh in the average,
$2.08\times10^{-9}$ Eh in a state energy and $4.09\times10^{-8}$ in an
AO density matrix element. The state average is stationary, whereas
individual roots and densities can vary to first order in the remaining
orbital error. Separate tests cover D₂h ethylene, individual and weighted
CASCI roots and a three-state singlet/triplet average.

**Reference setup matters.** On PySCF 2.13.0,
`mol.set_geom_(mol.atom_coords(), unit='Bohr', symmetry=False, inplace=False)`
on the example returns a molecule still flagged `'C2v'`. The array path
in `Mole.set_geom_` updates coordinates directly, retaining the earlier
symmetry metadata. In a 6-31G CASCI(4,3) check the two requested singlets
were then A₁ and A₁. The benchmark prints the flag, uses an atom list
to force a rebuild and checks that the comparison molecule actually
has symmetry disabled. The same precaution applies to the aligned PCM
integral molecule.

The ORCA comparison explicitly sets `UseSym` with irrep blocks 0 and 1
and then removes `UseSym` and requests two singlets. Both calculations
retained 496 cavity points and gave −113.736581091457 Eh for the average.
Individual roots agreed within $10^{-13}$ Eh. The following shifts
subtract the corresponding **vacuum** root at the same symmetry settings.

| Program and grid | Points | A₁ shift (mEh) | A₂ shift (mEh) |
|---|---:|---:|---:|
| ORCA 7.0.0, UseSym | 496 | −5.002495 | −2.748804 |
| ISWIG 17 | 292 | −5.011700 | −2.756497 |
| ISWIG 29 | 734 | −5.012834 | −2.760019 |
| ISWIG 41 | 1332 | −5.015864 | −2.761528 |

The largest shift difference, $1.34\times10^{-5}$ Eh, is far larger
than the symmetry-on/off differences in either program. The meshes
differ and changing the quadrature changes both shifts, consistent with
the [earlier C-PCM comparison](M3_CAS_CPCM.md#orca-700). This case
provides no evidence for a root-selection error in ORCA.

### A100 and solver safeguards

The device comparisons use the CPU solution's orbitals when isolating
the CASCI or CASSCF backend. Separate symmetry-adapted GPU SCF starts
are also checked against CPU SCF. The device tests exercise exact and
density-fitted mixed-spin CASCI and CASSCF on rotated formaldehyde, verify
CuPy surface arrays and a device CI sigma build, and compare the frozen-field
SC-NEVPT2 correction of a single triplet A₂ state. For the two singlets
above at orders 17 and 29, the A100-SXM4-40GB symmetry route and C₁ CPU
reference agreed to $4.27\times10^{-13}$ Eh for the average, $1.34\times
10^{-9}$ Eh for each root and $1.46\times10^{-7}$ for the density.

A Davidson iteration can stop before the energy-change test is available.
The benchmark runs the local `fci_gpu._davidson` on
$\operatorname{diag}(-1,2)$ from $(1,0)^T$. The first Ritz energy is
−1 and the residual norm is zero. There is no new direction and the
flag is `False`. For a symmetric **CASCI** with an unset convergence
flag this driver independently contracts the complete, unpenalized CI
Hamiltonian in each spin sector. Each $\|Hc-Ec\|$ must be at most
$10^{-8}$ Eh. A shifted energy is rejected by a negative control.
`s.field.residual_checks` counts these contractions. The shared Davidson
solver and the orbital convergence criteria are unchanged.

### Cost and boundaries

Only one cavity is built. Point matching takes approximately
$O(|G|N_\mathrm{surf}\log N_\mathrm{surf})$ work. Dense AO representations
use $O(|G|N_\mathrm{AO}^2)$ memory and operator checks require
$O(|G|N_\mathrm{AO}^3)$ work per matrix. A D₂h subgroup has at most
eight operations. The residual checks, rotations and host/device
transfers have a cost even in a small active space.

One CPU run with three threads took 4.42, 5.49 and 6.60 s with symmetry,
and 4.12, 5.25 and 6.75 s in C₁ at orders 17, 29 and 41, respectively.
For this very small problem the A100 was slower. The separate `--gpu`
run took 41.5 and 47.2 s for symmetric CASSCF at orders 17 and 29, with
C₁ host controls of 0.69 and 1.14 s in the same process. These are
single timings from the driver construction through charge convergence,
excluding vacuum optimization. Hardware, thread count and library
initialization differ between runs.

- Select a finite D₂h subgroup for linear, atomic or higher groups,
  for example via `symmetry.symmetrize(mol, subgroup='D2h')` if present
  in the molecule. Inexact symmetry or inequivalent basis functions,
  non-real orbitals and ghost centres are unsupported. C₁ retains the
  original path.
- With a nontrivial point group the supported solvent is equilibrium
  C-PCM, including SWIG and ISWIG. Optical or frozen charges, `vertical`,
  IEF-PCM and other PCM variants are excluded. The low-level
  `ReactionField` constructor still gives the ordinary laboratory grid.
- `state_specific_` lacks tracking through orbital optimization and is
  rejected for this route. Select a single root by its spin and irrep or
  optimize an average followed by a fixed-orbital solve. Genuine ambiguity
  between roots of the same spin and irrep can still require a larger
  averaged space and inspection of state character.
- As in the original driver, `energy`, `gradient` and `nevpt2` are not
  defined for `state_average_mix_`. The gradient diagnostic concerns
  orbital and CI variables. No nuclear gradient or solvent response of
  the perturbative density is provided here.
