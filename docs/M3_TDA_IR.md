# Analytic dipole derivatives and harmonic IR of CIS and TDA states

Use `tda_response.vibrational` for one isolated singlet or triplet
on a closed-shell RHF/RKS reference. The calculation returns the
total energy gradient, Cartesian Hessian, relaxed dipole, static
polarizability, atomic polar tensor and normal-mode intensities.
It uses the same stationary functional as the [nuclear Hessian](M3_TDA_HESSIAN.md)
and the [static field response](M3_TDA_RESPONSE.md). At the same
geometry, [Raman activities](M3_TDA_RAMAN.md) use the polarizability
derivative and can reuse the returned Hessian.

## LiH example

The example uses the first singlet CIS stationary point, HF/def2-SVP
with all orbitals active and the masses from the ORCA comparison.

```python
from pyscf import gto, scf
from electrolites import tda_response, vibrations

mol = gto.M(atom='Li 0 0 0; H 0 0 3.5565324453466354',
            unit='Bohr', basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
td = mf.TDA().set(singlet=True, nstates=6, conv_tol=1e-10, lindep=1e-16).run()
r = tda_response.vibrational(td, state=1, mass=[6.941, 1.008])
print(r['gradient'], r['all_frequencies'])
print(r['dipole_derivative'][1, 2, 2], r['ir_intensity'])
d = vibrations.ir_modes(mol, r['hessian'], r['dipole_derivative'],
                        mass=[6.941, 2.014])
print(d['frequency'], d['ir_intensity'])
```

For the original masses the H-z derivative of the z dipole is
−0.654500445 in atomic units. The stretch is at 840.59 cm⁻¹ with
intensity 474.46 km/mol. Reusing the same electronic derivatives
with the heavier isotope gives 631.19 cm⁻¹ and 267.52 km/mol. Set `mf = mf.to_gpu()` before running the SCF
to use GPU4PySCF. Import `gpu4pyscf.tdscf` for its TDA implementation.

## Conventions and scope

* `state` is one-based in the solved spin sector. This is an **intrastate**
  vibrational transition on the selected potential-energy surface. It
  requires neither the ground-to-excited transition dipole nor an oscillator
  strength. Check the total `gradient` and `all_frequencies` before
  interpreting a spectrum. Away from a stationary point, the Cartesian
  derivatives remain useful but the projected normal modes alone cannot
  establish a minimum.
* `origin` is fixed in bohr and defaults to zero. The total `dipole`
  includes the nuclei. The `dipole_derivative` indices are atom,
  displacement direction and dipole component. They are in atomic units.
  For fixed total charge $Q$, moving the origin by $\mathbf a$ shifts
  the dipole by $-Q\mathbf a$ and leaves the derivatives unchanged.
  Summing over atoms gives $Q I_3$. In vacuum, contracting with the
  rigid displacement $\mathbf u_A=\mathbf b\times(\mathbf R_A-\mathbf O)$
  gives $\mathbf b\times\boldsymbol\mu$. The tests include a charged
  one-configuration triplet and a neutral asymmetric singlet.
* `mass` is one positive mass per atom in amu. The default uses PySCF's
  isotope averages. `all_frequencies` contains signed cm⁻¹ after removal
  of rigid motions. `frequency` contains only positive wavenumbers
  strictly above `cutoff` in cm⁻¹. `mode_index` gives their zero-based
  positions. Negative values flag imaginary modes. The mode sign and
  the basis within a degenerate vibrational subspace are arbitrary.
  Compare summed intensities for such a subspace.
* The electronic domain matches the [restricted TDA Hessian](M3_TDA_HESSIAN.md),
  including range separation, τ meta-GGAs and [LR-C-PCM](M3_TDA_CPCM.md)
  with either Gaussian or point solute potentials. Use a fixed cavity
  support under the perturbation. In solution the field couples to
  the solute alone. Both equilibrium and optical response are available.
  The result excludes an optical local-field factor, any direct coupling
  of the imposed field to the continuum, line shapes and anharmonic effects.
* Use the conventional field-free reference. Custom field-dependent
  integrals or core Hamiltonians, full TD, incomplete orbital spaces,
  frozen cores, degeneracies of the electronic state and complex response
  are outside this interface. The complete same-spin spectrum enters the
  isolation check even when only a few states were requested.
* The solver uses `3N+3` directions in one CP-SCF and one projected
  CP-TDA response. `max_memory` (decimal MB) bounds the estimated
  workspace including these directions. `workspace_mb`, `root_residual`,
  `cpscf_residual`, `cptda_residual` and `separation` have the meanings
  in the Hessian driver. Dense response matrices still scale quadratically
  with the number of occupied–virtual pairs. GPU work includes the
  response, Hessian and electronic dipole-derivative contractions.
  `host_terms` reports the remaining host work, including one-electron
  integrals and normal modes. The public results are host arrays.

## Mixed derivative

With electronic coupling $+\sum_f F_f r_f$ and nuclear coupling
$-\sum_{Af} Z_A F_f (R_A-O)_f$, define
$A_{Axf}=\partial\mu_f/\partial R_{Ax}=-E_{R_{Ax}F_f}$.
The field rows have zero overlap derivative. The nuclear rows still
differentiate the metric, electron repulsion, exchange-correlation grid
and solvent terms. The mixed block contains the response of the
stationary functional **and** an explicit derivative of the field
operators. In the electronic energy curvature that explicit term is

$$
\sum_{\mu\nu} D^{\rm rel}_{\mu\nu}
\partial_{R_{Ax}}\langle\chi_\mu|(r_f-O_f)|\chi_\nu\rangle .
$$

Here $D^{\rm rel}$ is the total relaxed density of the chosen state.
For an AO on center $A$, a center derivative has the opposite sign to
its electronic gradient. The implementation contracts `int1e_irp`
with both bra and ket contributions. Negating the electronic curvature
and adding $Z_A\delta_{xf}$ gives the atomic polar tensor. The purely
nuclear and purely electric blocks independently reproduce the ordinary
Hessian and negative static polarizability.

`vibrations.ir_modes(mol, hessian, apt, *, mass=None, cutoff=0.)` is
also available separately, with `mass` and `cutoff` as keyword arguments.
It shares the electric part of [VCD](M3_VCD.md) including its units.
For mass-normalized Cartesian modes $L_{kAx}$ in amu$^{-1/2}$ the
returned `polar` is $p_{kf}=\sum_{Ax}L_{kAx} A_{Axf}$ and
`ir_intensity` in km/mol is

$$
 I_k=\frac{\pi \alpha^2 N_A a_0}{3000\,(m_{\rm u}/m_{\rm e})}
     \sum_f |p_{kf}|^2 ,
$$

where $a_0$ is in metres. `dipole_strength` is in $10^{-40}$ esu² cm².
The linear diatomic test uses two different mass pairs and a unit
stretch derivative, so the squared norm must be $1/m_1+1/m_2$.

## Reoptimized checks

[The benchmark](../benchmarks/tda_ir.py) independently differentiates
relaxed total dipoles at displaced geometries and gradients under
electric fields. It evaluates the explicit AO contribution to the field
test by displacing the dipole integrals, without using `int1e_irp`.
The nuclear steps are 0.002 and 0.001 bohr. Field steps are 0.0005
and 0.00025 atomic units. The last column uses $(4D_{h/2}-D_h)/3$.

| Test on distorted H₂O/STO-3G | Larger step | Smaller step | Extrapolated |
|---|---:|---:|---:|
| CPU, all 27 entries from dipoles | 7.48e−4 | 1.87e−4 | 4.20e−8 |
| CPU, all 27 entries from gradients | 2.58e−4 | 6.44e−5 | 5.30e−9 |
| A100, O-y displacement | 7.48e−4 | 1.87e−4 | 4.21e−8 |
| A100, field along z | 3.48e−7 | 8.70e−8 | 2.18e−10 |

The table gives upper bounds on absolute errors across eleven cases
using level 0 grids and Lebedev order 11 in solution. All 528 CPU
and 88 GPU displacements retain overlap above 0.999889. For the
**complete analytic tensors**, maximum CPU–A100 disagreement is
8.72e−10, the translational sum rule holds to 5.11e−14 and the
separate relaxed-density dipoles agree within 7.63e−12. The test grids
are for derivative consistency. They do not establish basis or grid
convergence.

```sh
python -m benchmarks.tda_ir hf-s1-vac hf-s2-vac hf-t1-vac lda-s1-vac tpssh-t1-vac --fd all
python -m benchmarks.tda_ir pbe0-t1-opt hf-s1-eq --point --fd all
python -m benchmarks.tda_ir hf-t1-eq cam-s1-opt tpss-s1-opt pbe-s1-eq --fd all
```

For the device checks replace `--fd all` by `--gpu --fd axis`.
Add `--records` to retain signed displacements and overlaps.
Use a Libxc build with fourth derivatives for the relevant functionals.


Two larger LR-C-PCM controls combine PBE0 S₁ with a Gaussian potential
and optical response, and CAM-B3LYP T₁ with a point potential and
equilibrium response. Both use def2-SVP. For these two complete tensors
the largest CPU–A100 difference is 1.47e−11. In the additional 32
displacements (two directions, two steps, both signs and both backends)
the minimum overlap exceeds 0.999905. Maximum errors after extrapolation
are 9.90e−10 from moments and 2.25e−10 from gradients.

```sh
python -m benchmarks.tda_ir pbe0-s1-opt --basis def2-svp --order 17 --level 1
python -m benchmarks.tda_ir cam-t1-eq --basis def2-svp --order 17 --level 1 --point
# Repeat with --gpu.
```

## ORCA 7.0.0 dipole derivatives

The [ORCA manual on excited-state Hessians](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html#excited-state-hessian)
describes analytic CIS/TDA singlet Hessians. The
[vibrations chapter](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vibrations.html)
discusses IR output. We could not establish from these sections that
the dipole-derivative block in an excited-state frequency job represents
the selected state's relaxed dipole. The experiments below test that
specific interpretation in the Linux AVX2 7.0.0 build.

The [75-job archive](../benchmarks/data/tda_ir_orca7.json) includes
50 LiH `EnGrad` probes, four singlet `Freq`, three SCF `Freq`,
ten `NumFreq` and eight extra density controls. All use HF/def2-SVP,
all-electron CIS, no RI and no frozen core. For LiH we use two separate
stationary geometries with $R$ of 3.5565324453466354 (S₁) and
3.6205580917701528 (S₄) bohr. Maximum computed gradient components
are below 1.47e−8 Eh/bohr. The same-spin gap among the six ORCA
states exceeds 0.03429 Eh at all LiH field and geometry probes.
Determinant overlaps with the selected center state exceed 0.999985.

Compare three derivatives, all obtained from ORCA outputs, with Li
fixed and H displaced along the positive z axis. They use the relaxed
total dipole, the selected total energy gradient, and the four corners
of the total energy as a function of $R$ and $F_z$. Specifically,

$$
 A_{Hz,z}=\partial_R \mu_z=-\partial_{F_z} E_R
          =-\partial_{R}\partial_{F_z}E.
$$

Central differences use 0.004, 0.002 and 0.001 bohr, with fields
0.0004, 0.0002 and 0.0001 atomic units respectively. Values below use
the smaller two steps and fourth-order extrapolation. The energy
cross-difference is most sensitive to printing precision.

| Source of $A_{Hz,z}$, atomic units | S₁ | S₄ |
|---|---:|---:|
| ORCA SCF `Freq` at the same geometry | −0.477060449 | −0.480303279 |
| ORCA excited `Freq` | −0.477060449 | −0.480303279 |
| ORCA excited `NumFreq` at 0.001 bohr | −0.477060446 | −0.480303282 |
| ORCA relaxed dipoles | −0.654500437 | −0.074769677 |
| ORCA gradients under fields | −0.654500445 | −0.074769671 |
| ORCA mixed energy difference | −0.654500291 | −0.074769268 |
| Electrolites analytic | −0.654500445 | −0.074769672 |

With the masses in `calc.hess` (6.941 and 1.008 amu), multiplying
the squared derivative by 1107.59539 gives the intensity in km/mol
for this stretch. The factor is the one above multiplied by the
inverse reduced mass. It reproduces the printed intensities from
the **SCF** derivatives.

| Root | ORCA `Freq` cm⁻¹ | ORCA `NumFreq` cm⁻¹ | Analytic cm⁻¹ | ORCA IR, either path | Analytic IR |
|---|---:|---:|---:|---:|---:|
| S₁ | 701.66 | 840.59 | 840.59 | 252.07 | 474.46 |
| S₄ | 712.98 | 838.87 | 838.87 | 255.51 | 6.19 |

The numerical Hessian fixes the frequency discrepancy here. The
printed intensities still follow the ground-state derivatives.
For both roots, repeating `Freq` and the smaller-step `NumFreq`
with either `KeepDens` or `%tddft UPop true end` leaves this conclusion
unchanged. These controls concern the tested output and switches only.

At a common distorted H₂O geometry, `Freq` for S₁ and S₂ gives the
**same entire dipole-derivative block** as the ground-state control
to file precision. For S₁, S₂ and T₁, `NumFreq` converges toward this
block, with maximum differences of 5.43e−7 and 1.27e−7 on halving
the step. Using the [separate 75-job field archive](M3_TDA_RESPONSE.md#orca-700-electric-fields)
to differentiate excited gradients gives maximum differences from
the ground-state block of 6.17, 6.88 and 6.03 atomic units respectively.
Both Electrolites backends agree with those field derivatives within
5.33e−6, 2.25e−5 and 4.11e−5 for the complete tensors. No stationary
IR spectrum is inferred from the distorted water structure.

Use relaxed dipoles or gradients under fields to verify a chosen
excited-state intensity. The evidence does not identify an internal
ORCA routine responsible for the observed output.

### Reproduce the comparison

```sh
python -m benchmarks.tda_ir_orca
python -m benchmarks.tda_ir --orca
python -m benchmarks.tda_ir --orca --gpu
python -m benchmarks.tda_ir_orca --inputs /path/to/new/jobs
# In each new directory run ORCA on calc.inp and save calc.out.
# For the EnGrad directories also run orca_2json calc.gbw.
python -m benchmarks.tda_ir_orca --audit /path/to/new/jobs
```

The [reader](../benchmarks/tda_ir_orca.py) checks the inputs, normal
termination, root, spin, reference and total energies, geometry,
increment, IR table and, where used, the exported orbitals and CIS
vectors. A common translation in the Hessian file is allowed. The
electric-field comparison for water uses the independently replayable
archive linked above.
