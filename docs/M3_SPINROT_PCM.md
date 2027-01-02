# Nuclear spin-rotation and rotational g tensors in PCM

The [magnetizability functions](M3_MAGNETIZABILITY.md) accept an
equilibrium PCM reference on CPU or GPU. The model describes the
**solute** as a rigid rotor. The electrostatic cavity moves with the
molecule. Its surface charges represent polarization, with no assigned
mass, nuclear moments or magnetic currents. The results exclude
hydrodynamic drag, solvent magnetic fields, dielectric relaxation,
vibrational averaging and electron spin-rotation. For an open shell
the response is orbital.

```python
from pyscf import gto, scf
from electrolites.magnetizability import spin_rotation, rotational_g

mol = gto.M(atom="O 0 0 .2217; H 0 1.43 -.8867; H 0 -1.43 -.8867",
            unit="Bohr", basis="def2-svp")
base = scf.RHF(mol)                      # or scf.RHF(mol).to_gpu()
mf = base.PCM()
mf.with_solvent.set(eps=80.151, lebedev_order=17)
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
mass = [16.999132, 1.007825, 1.007825]   # water with oxygen-17
c = spin_rotation(mf, atoms=[0], mass=mass)
g = rotational_g(mf, mass=mass)
print(c["total"][0])                     # kHz, spin then rotation
print(g["total"])                        # dimensionless, field then rotation
```

For the ORCA comparisons replace the PCM attachment and setup with

```python
from electrolites import td_point_potential
mf = td_point_potential.attach(base, eps=80.151, lebedev_order=17,
                               width_table="jpcb2005", switch_cutoff=1.e-7)
```

Then converge the SCF. The point option samples the solute electrostatic
potential at the surface sites. The default PCM uses Gaussian probes.
Use the same mass array in both calls to specify the same rotor. Nuclear
g factors are independent of mass. The native comparisons below use the
masses of ¹H and ¹⁶O and the moments of ¹H and ¹⁷O, as in their input decks.

Both functions require a converged real all-electron RHF/UHF or RKS/UKS
reference with an unfrozen SWIG or ISWIG cavity. A changed dielectric,
density or cavity needs a new SCF. [Gaussian C-PCM, COSMO, IEF-PCM and
SS(V)PE](M3_MAGNETIC_DIELECTRICS.md) also support molecular
[RI-J and RI-JK](M3_MAGNETIZABILITY.md#fitted-reference). Point-solute
C-PCM requires conventional integrals. The vacuum restrictions on
ECPs, external fields and relativistic Hamiltonians still apply.
On a GPU, the SCF and coupled orbital response run on the device.
The surface potential integrals and the [host operations used for
magnetizability](M3_MAGNETIZABILITY.md#supported-range) still run on CPU.

## Body-frame derivatives

In the molecular frame the positions and widths of the surface sites
are fixed. For a real zero-field solution, the first-order density in a
magnetic field or angular velocity is imaginary and antisymmetric. Its
contraction with a real symmetric electrostatic operator vanishes.
The first London derivative of that operator also gives zero against
the real density. The surface potentials and the induced charges
therefore have zero first derivative in either perturbation. This
argument leaves the solution orbitals and orbital energies in place.

Let $V_s$ be the matrix of the electronic potential for a unit positive
surface charge. The field derivative of the Fock matrix retains
$\sum_s q_s V_s^B$. The moment of a probe nucleus leaves the London basis
unchanged. Its mixed derivative with the field needs only that first
Fock derivative. The magnetizability additionally needs
$\sum_s q_s\,\mathrm{Tr}(D V_s^{BB})$. Both terms follow by differentiating
the stationary polarization energy $v^Tq/2$ at fixed geometry.
[Lipparini, Cappelli and Barone, Eqs. (24)–(28)](https://ricerca.sns.it/bitstream/11384/40127/1/1.4811113.pdf#page=5)
give the magnetic response of an electrostatic fluctuating-charge
model. The same argument applies to the symmetric part of the
[PCM surface operator](M3_MAGNETIC_DIELECTRICS.md).

A rotation with angular velocity $\omega=I^{-1}J$ enters the London
phase through $B-2\omega$. A scalar co-rotating potential commutes with
that phase. Consequently the [rotational London identities of Gauss,
Ruud and Helgaker, Eqs. (29)–(37)](https://trygvehelgaker.no/Publications/JChemPhys_105_02804_1996.pdf#page=4)
continue to hold for this solute model. In atomic units the orbital terms
are

$$
C_K^{\rm el}=-2 g_K\mu_N
  [\sigma_K^{\rm GIAO}-\sigma_K^{\rm dia}(R_K)]I^{-1},
\qquad
g^{\rm el}=-4m_p[\xi^{\rm GIAO}-\xi^{\rm dia}({\rm CM})]I^{-1}.
$$

The ordinary diamagnetic terms use the *solution* density at the
nucleus and center of mass, respectively. The nuclear terms use only
the solute nuclei. These operators give $H=I_K^T C_K J$ and
$H=-\mu_N B^TgJ$. The first axis of `spin_rotation`'s `shielding` is
the moment, the second the field. [NMR](M3_NMR_CPCM.md) returns the
transpose. A linear rotor uses the pseudoinverse of the inertia tensor.

## Finite angular velocities

[The tests](../tests/test_spin_rotation_pcm.py) solve complex SCF in a
rotating frame with separately specified angular velocity and magnetic
field. For $r$ measured from the center of mass the kinetic operator is

$$
\tfrac12(p+B\times r/2)^2-\omega\cdot L =
\tfrac12[p+(B-2\omega)\times r/2]^2
+\tfrac12[(B-\omega)\times r]\cdot(\omega\times r).
$$

Closed-form integrals over London s functions include the displaced
surface potentials. Numerical integration supplies the last scalar
term. The charges are solved afresh at every SCF iteration. The mixed
field and angular velocity difference of the energy gives the
electronic rotational g tensor. The first derivative of the canonical
current, integrated about nucleus zero in its own gauge, gives its
electronic spin-rotation term.

The table reports absolute errors for one direction of angular
momentum. For $C$ it gives the largest spin component in kHz. For $g$
it gives the projection along an independent field direction. The last
two columns keep the solution orbitals and drop the London derivatives
of the solvent potential. All four cases use 6-31G.

| System | Surface potential | $C$ | $g$ | $C$ without phases | $g$ without phases |
|---|---|---:|---:|---:|---:|
| H₄ RHF | Gaussian | 6.65e−5 | 1.76e−8 | 0.0833 | 0.0158 |
| H₃ UHF | Point | 4.24e−5 | 8.63e−8 | 0.0647 | 0.0117 |
| H₃ UKS TPSS | Gaussian, SWIG | 5.48e−5 | 9.47e−8 | 0.0800 | 0.0141 |
| H₄ RKS CAM-B3LYP | Point | 7.11e−5 | 2.52e−8 | 0.0793 | 0.0157 |

Translation plus a proper signed permutation preserves the finite
Lebedev grid. This tests rigid motion without introducing a cavity
quadrature error. Other controls cover isotope masses, a linear rotor,
the unit dielectric limit, unchanged stored charges and invalid fields.

## ORCA 7.0.0 controls

[The archive](../benchmarks/data/spin_rotation_pcm_orca7.json) contains
12 calculations for H₂O, H₂O₂ and HO₂ in def2-SVP with `CPCM(Water)`,
110 points per sphere and `Mass2016`. Each input requests `srot`,
`shift`, `Magnetizability` and [the quadrupole
moment](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/electric.html).
These runs print spin-rotation directly. To obtain an independent
comparison for $g$, the benchmark combines the total **raw** Cartesian
quadrupole $Q$ at the center of mass from `quadTotal` with the GIAO
magnetizability $\xi$ from `mag_matrix`. The trace must be retained.

$$
g_{\rm ref}=m_p[\mathrm{Tr}(Q)\mathbf{1}-Q-4\xi]I^{-1}.
$$

This expression combines the nuclear and electronic second moments.
It uses no Electrolites density or magnetic response. The reference
is a reconstruction from ORCA observables. On CPU the largest element
differences in $g$ are 1.06e−6 for HF, 1.26e−6 for closed-shell
PBE, PBE0, TPSS and TPSSh, and 5.77e−5 for open-shell PBE0 and
TPSS. The DFT integration grids differ. The separate CAM-B3LYP
comparison follows below.

Across these 12 cases the largest CPU versus A100 differences are
7.12e−4 kHz in $C$, 4.64e−6 in $g$ and 9.33e−12 hartree in SCF energy.
The rotational constants differ from ORCA's by at most 0.059 MHz,
or 7.2e−8 relative to each rotor's largest constant. The
[six device tests](../tests/test_magnetic_pcm_gpu.py) also use isotope
substitution and both surface potential models.

### Sign and index order

The [ORCA manual, sections 5.22.9 and 5.22.11](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/nmr.html)
uses field first for the shielding. The printed spin-rotation convention
is $M=-C$. The manual displays a minus sign before $M^{\rm nuc}$ while
referring to [Eq. (14)](https://trygvehelgaker.no/Publications/JChemPhys_105_02804_1996.pdf#page=3)
for its definition. Equation (34) in the article adds that nuclear
term. ORCA's own output agrees with the addition. For `h2o_hf`, first
hydrogen, $xx$, ORCA gives $+220.683-187.239=+33.444$ kHz.

After sign conversion on CPU, nuclear terms agree within 0.000493 kHz and
isotropic electronic terms within 0.00244 kHz over all 12 controls.
Individual electronic entries can differ by 153.57 kHz for UHF HO₂.
Transposing the shielding **before** the right contraction with
$I^{-1}$ reduces this difference to 0.000504 kHz for UHF HO₂ and
leaves at most 0.00766 kHz over all 12 controls. This reproduces
the [vacuum observation](M3_MAGNETIZABILITY.md#comparison-with-orca-7).
The finite-velocity current test above gives errors above 0.01 kHz in
every case if we make that exchange. We keep the nuclear moment first
and contract the field index with the inverse inertia tensor.

### Translation control

Moving H₂O₂ by $(2,-3,1.5)$ bohr changes the ORCA CAM-B3LYP raw
quadrupole by at most 1.17e−11 a.u. The reconstructed $g_{zz}$ changes
from 0.890359 to 2.935704. Electrolites on CPU gives 0.761254 at both positions,
with a maximum tensor change of 2.51e−8. For PBE0 the maximum changes
are 2.78e−8 and 3.48e−9, respectively. The difference originates in the
[ORCA CAM-B3LYP magnetizability](ORCA7_DISCREPANCIES.md#cam-b3lyp-magnetizability-in-c-pcm).
The independent mixed-energy control above checks the range-separated
response on H₄.

### Reproduction

```bash
python -m pytest -q tests/test_spin_rotation_pcm.py tests/test_magnetic_pcm.py
python -m pytest -q tests/test_magnetic_pcm_gpu.py
python -m benchmarks.spin_rotation_pcm --tensors
python -m benchmarks.spin_rotation_pcm --gpu --tensors
```

Regenerate the archive with `--write-inputs DIR`, run ORCA 7.0.0 for
each `calc.inp` in its own directory with output in `calc.out`, then
use `--collect DIR`. The collector checks the native version, input,
termination, cavity grid and quadrupole convention.
