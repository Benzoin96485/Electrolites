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
