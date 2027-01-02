# Harmonic IR at a real SCF reference

[Roadmap I13](Electrolites_Next_Development_Plan.md).
`electrolites.vibrations` returns the permanent solute dipole, static
atomic polar tensor (APT) and harmonic intensities for a converged RHF,
UHF, RKS or UKS reference on the CPU or GPU. It needs no magnetic-field
response. The electric part is shared with [VCD](M3_VCD.md).

```python
from electrolites import vibrations as vib

result = vib.ir(mf, atom_pairs=True)
print(result["frequency"], result["ir_intensity"])

# Reuse a Cartesian Hessian, or request just the electronic response.
external = vib.ir(mf, hessian=h, mass=isotope_masses)
tensor = vib.ir_tensors(mf)
remass = vib.ir_modes(mf.mol, result["hessian"], result["apt"], mass=isotope_masses)
```

## Hamiltonian and response

* All-electron direct, RI-J and RI-JK calculations support vacuum and
  equilibrium Gaussian C-PCM, COSMO, IEF-PCM and SS(V)PE. Point-solute C-PCM
  (`td_point_potential.attach`) requires a direct SCF. The dipole includes
  the nuclei and electrons polarized by the medium. The induced surface
  charges themselves are excluded from the observable. Cavity and reaction
  field derivatives enter the orbital response and force constants.
* The default `grid_response=True` differentiates the KS quadrature including
  grid motion and weight partitioning. Set `small_rho_cutoff=0` on GPU KS
  references before running SCF. Use `grid_response=False` for fixed grids.
  VCD retains its original fixed-grid default. Use matching settings when
  comparing the two spectra. The one-electron HF1e special solver requires
  the CPU. See [Raman](M3_VIBRATIONS.md#ri-j-checks) for the fitted Coulomb
  derivative and auxiliary metric conventions.
* With no Hessian argument, `ir` solves the nuclear response once and
  uses those orbitals for the force constants and APT. It returns `hessian`
  in $(A,B,x,y)$ order. With a supplied Hessian or in `ir_tensors`, three
  electric adjoints replace the nuclear solve. This route retains the
  explicit AO dipole derivative and the occupied-overlap terms and omits
  force-constant assembly. `response_residual` refers to the solve used,
  with `tol=1.e-10` and `max_cycle=80` by default. Neither route computes
  an axial tensor. Results are on the host, with `backend` identifying
  the reference and `grid_response` indicating moving KS grids.

`dipole` is the solute dipole in atomic units at the laboratory origin.
`apt[A,x,y]` is $\partial\mu_y/\partial R_{Ax}$ in units of $e$.
`apt_charge[A]` is its trace divided by three. `translation_error` is
the largest absolute component of $\sum_A P_A-Q I$. `rotation_error`
compares $\sum_A (\hat e_i\times R_A)P_A$ to $\hat e_i\times\mu$ in
atomic units. These diagnostics use the raw tensor. A finite angular grid
can break rotational covariance even when the derivative agrees with
displacing that same grid.

## Modes and signed contributions

Supply a Cartesian Hessian in $E_h/a_0^2$, either $(3N,3N)$ or
$(N,N,3,3)$, and optional `mass` in amu (default isotope averages).
`ir_modes` projects out translation and rotation. `all_frequencies`
contains signed wavenumbers. `mode_index` selects the entries above
`cutoff` (default zero) for `frequency` in cm⁻¹, `dipole_strength` in
$10^{-40}$ esu² cm² and `ir_intensity` in km/mol.

With `atom_pairs=True`, for mode $m$ and mass-normalized Cartesian
displacements $L$, the outputs are

$$
 p_{mAy}=\sum_x L_{mAx}P_{Axy},\qquad
 I_{mAB}=\frac{\pi\alpha^2 N_A a_0}{3000\,\mathrm{AMU2AU}}
          p_{mA}\cdot p_{mB}.
$$

Here $a_0$ is in metres. `polar_by_atom` sums over atoms to `polar`.
Sum **both ordered atom indices** of `ir_intensity_pair` to recover
the total. Its row sums `ir_intensity_by_atom` can be negative because
atomic dipole changes can cancel. The formula requires no normalization
by intensity and also applies to silent modes. These optional arrays are
also used by `mp2_ir.modes`, which always includes them.

## Checks

```sh
python -m benchmarks.scf_ir
python -m benchmarks.scf_ir --orca h2o-rhf hofion-uhf per-RHFpcm110 per-PBE0pcm110 hydion-PBE0pcm110
python -m benchmarks.scf_ir --orca h2o-rhf hofion-uhf per-RHFpcm110 per-PBE0pcm110 hydion-PBE0pcm110 --native
```

The first command compares the projected APT and Hessian to independently
reconverged dipoles and gradients at steps ±0.001 and ±0.0005 bohr.
Across 16 CPU cases the maximum differences were $2.42\times10^{-9}\,e$
and $4.39\times10^{-8}\,E_h/a_0^2$. Switching between the shared nuclear
solve and three adjoints changed the APT by at most $1.58\times10^{-11}\,e$
and intensities by $2.39\times10^{-9}$ km/mol. Translation errors were
below $2.5\times10^{-11}\,e$. The coarse 25 × 74 TPSSh SS(V)PE case
had a rotational residual of 0.00432 a.u.

The last two commands use the [VCD archive](M3_VCD.md) from ORCA 7.0.0
with the original atomic masses, vacuum HF or Gaussian C-PCM HF/PBE0
and KS grid level 5. Maxima over those five inputs are

| Force constants | Δ frequency, cm⁻¹ | Δ APT, e | Δ intensity, km/mol |
|---|---:|---:|---:|
| ORCA Cartesian Hessian | 0.000242 | 1.35e−6 | 0.00153 |
| Analytic SCF Hessian | 0.0462 | 1.35e−6 | 0.0198 |

The supplied-Hessian route isolates the electric response from differences
in force constants and mode mixing. For `per-PBE0pcm110` the intensity
difference changed from 0.0198 to 0.000409 km/mol with the original
Hessian, with the same APT error of $6.3\times10^{-7}\,e$.

The device tests compare both routes and the pair arrays against host
calculations. For comparisons to `ir_uks.eval_ir_freq_intensity` in direct
vacuum HF, set `mf.conv_tol_cpscf=1.e-10` to match the response tolerance.
On the A100 NH₂ case, tightening that legacy setting from $10^{-6}$ to
$10^{-10}$ reduced the APT difference from $8.52\times10^{-6}$ to
$4.23\times10^{-9}\,e$ and the intensity difference from 0.00128 to
$2.23\times10^{-6}$ km/mol. The legacy defaults are unchanged.

## Scalar ECPs and partial isotope substitution

`ir` and `ir_tensors` also accept direct scalar molecular ECP references
in vacuum and equilibrium Gaussian C-PCM. They differentiate the same
contracted potential in the first and second nuclear orders as
[VCD](M3_VCD.md). The APT and dipole use the **effective ionic charges**
and the valence density. Both magnetic paths give the same APT within
the response tolerance. IR takes no `ecp_path`, does no London integral
work and makes no assumption about a nonlocal operator in a magnetic field.
The device route uses host ECP integral derivatives, including in fixed-grid
meta-GGA RKS. Use orbital angular momentum through g and ECP channels
through h. Spin-orbit channels, other solvent models, density fitting and
pseudopotentials outside this scalar ECP model are excluded.

```sh
python -m benchmarks.scf_ir_ecp
python -m benchmarks.scf_ir_ecp --orca teoh mirror ion iooh tete
```

The first command includes a local-only potential and full LANL2DZ Na
with H or HF ligands. It compares the projected APT to reconverged
dipoles and the Hessian curvature to total energies at ±0.002 and
±0.001 bohr. The largest deviations over nine cases were
$4.01\times10^{-8}\,e$ and $7.97\times10^{-8}\,E_h/a_0^2$ on the CPU.
The coarse 25 × 74 PBE grid gave a rotational residual of 0.184 a.u.
Use converged grids for spectroscopy. The second command uses the five
archived Te and I RHF/UHF def2-SVP controls from ORCA 7.0.0 with a
28-electron core. The APT errors stayed below $1.26\times10^{-7}\,e$.
With the archived and analytic Hessians the respective frequency errors
were below 0.000211 and 0.000214 cm⁻¹ and the intensity errors below
0.000021 and 0.000362 km/mol.

**Mass lookup.** Vibrational masses always refer to the nucleus of
the original element. In PySCF 2.13 `mol.atom_mass_list(isotope_avg=True)`
with any `mol.nucprop` entries uses the effective charge as a table index
for unspecified sites. With empty `nucprop` it instead uses element names.
The legacy `ir_uks` projector used the charge index even when `nucprop`
was empty.

The first row of `benchmarks.scf_ir_ecp` reproduces this with NaH₂⁺,
RHF, LANL2DZ on Na (10-electron core), 6-31G on H and
`mol.nucprop = {2: {"mass": 2.0141}}`. The coordinates in Å are
Na (0.14, −0.19, 0.11), H (−0.30, 0.12, 2.00), H (0.40, −0.20, 2.10).
The raw table then assigns 1.008 amu to sodium instead of 22.98976928.
Holding the Cartesian Hessian and APT fixed, that changes the largest
absolute frequency and intensity differences to 404.18 cm⁻¹ and
604.12 km/mol. This geometry was chosen for the mass diagnostic.

Both the `vibrations` mode projector and `ir_uks._modes` now use an
element-based ECP lookup on a private copy. The resulting frequencies
and intensities match explicitly supplied masses [22.98976928, 2.0141,
1.008] exactly in this test. An explicit `mass` vector still takes
precedence. Site and symbol isotope overrides retain PySCF precedence,
ghost sites retain their mass semantics, and `vibrations` still requires
positive masses. The correction is local to callers of
`electrolites._nuclear_mass.atom_mass_list`. It leaves the original
molecule, electronic charges and upstream routines unchanged.

**Rechecking saved spectra.** For a scalar ECP calculation, check the
masses in older `ir_uks` results and in `vibrations` runs with partial
isotope specifications. A saved Cartesian Hessian and atomic polar
tensor suffice to repeat the mass projection with `ir_modes`. Supply
the complete mass vector if it is known. For a two-electron RKS
meta-GGA calculation, also repeat the electronic response as described
below if the final virtual block changed. Remassing alone leaves the
force constants and dipole derivatives unchanged.

## Two-electron meta-GGA response

An RKS determinant with one real occupied spatial orbital has
$\tau=|\nabla\rho|^2/(8\rho)$ where the density is positive. At that
boundary the virtual block of the last SCF Fock matrix can differ from
a fresh build at the returned orbitals, even when the density and
occupied gradient have converged. This was observed for TPSS correlation,
including TPSSh. The response kernel is built at the returned orbitals.
Combining that kernel with the previous virtual energies can affect
both electric and nuclear derivatives.

For an integer two-electron RKS meta-GGA only, the shared SCF IR,
VCD and nuclear Hessian driver checks

$$
  \delta=\max\left| C_v^T F[D] C_v -
    \mathrm{diag}(\epsilon_v)\right|.
$$

It uses the converged density and the same solved PCM potential when
present. If $\delta>10^{-10}$ hartree, it diagonalizes the symmetric
virtual block on a private copy before building the perturbations.
This leaves the occupied state, its density and the caller's orbital
arrays unchanged. There is no division by gaps between virtual levels.
Both the input and updated occupied-to-virtual gaps must be positive
and finite. Other electronic references incur no Fock rebuild here.
This check applies to the three vibrational routes above. It does not
modify the SCF solver or the global XC implementation.

```sh
python -m benchmarks.two_electron_tpss
python -m benchmarks.two_electron_tpss --case na --axes
python -m benchmarks.two_electron_tpss --case na --dense
python -m benchmarks.two_electron_tpss --case na --step .001
python -m benchmarks.two_electron_tpss --case na --gpu
```

The control bypasses just the virtual-block update. Both spectra
use the same converged determinant. The reference consists of four
independent SCF energies and dipoles for each displacement direction,
without response equations. Selected maximum absolute errors at steps
±0.002 and ±0.001 bohr, 25 × 74 grid, are

| System | δ, hartree | Original Δ APT, e | Updated Δ APT, e | Original Δ curvature, hartree/bohr² | Updated Δ curvature |
|---|---:|---:|---:|---:|---:|
| NaH₂⁺ TPSSh, C-PCM | 0.01077 | 7.67e−5 | 5.32e−10 | 6.12e−6 | 4.39e−9 |
| Same, all nine coordinate directions | 0.01077 | 3.65e−4 | 5.06e−10 | 2.01e−5 | 4.49e−9 |
| Same, A100 directional check | 0.00412 | 2.79e−5 | 5.43e−10 | 1.72e−6 | 4.38e−9 |
| H₃⁺ TPSSh, C-PCM | 0.00373 | 6.98e−5 | 1.18e−10 | 8.94e−6 | 3.86e−10 |
| H₃⁺ TPSSh, RI-J vacuum | 0.00844 | 2.59e−4 | 9.58e−11 | 7.43e−7 | 1.37e−9 |
| H₃⁺ TPSSh, RI-JK IEF-PCM | 0.00241 | 4.70e−5 | 1.69e−10 | 3.99e−6 | 1.78e−9 |
| NaH₂⁺ TPSS correlation alone, C-PCM | 0.00193 | 2.05e−5 | 2.11e−10 | 3.96e−7 | 5.20e−11 |

For the first row the original signed dipole derivative errors along
x, y and z were $(7.67,-3.09,0.125)\times10^{-5}\,e$. Halving the
step left the maximum at $7.67\times10^{-5}\,e$. On a 60 × 302 grid
the error changed from $2.26\times10^{-5}$ to $2.73\times10^{-11}\,e$
upon updating the block. TPSS exchange alone, r²SCAN, PBE0 and a
four-electron NaH₂⁻ TPSSh control all agreed within
$6\times10^{-9}\,e$ already. The all-electron H₃⁺ case and the
vacuum calculation rule out the ECP and the dielectric as necessary
conditions. These tests measure consistency with the chosen discrete
energy and dipole. They do not establish convergence in basis or grid.
