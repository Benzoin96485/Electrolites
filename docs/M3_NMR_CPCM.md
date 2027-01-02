# NMR at equilibrium in PCM

Use the same `nmr` functions as in [vacuum](M3_NMR.md). Converge the
solvent SCF first. All quantities refer to the chosen cavity, geometry and
dielectric constant. A probe is a coordinate in bohr, with no basis function,
radius or nuclear charge.

```python
from pyscf import dft, gto
from electrolites import nmr, td_point_potential
from electrolites.ncs import ncs

mol = gto.M(atom="O 0 0 0; H 0 .76 .58; H .1 -.73 .55", basis="def2-svp")
base = dft.RKS(mol, xc="pbe0")              # or base.to_gpu() before attachment
mf = td_point_potential.attach(base, eps=80.151, lebedev_order=17,
                               width_table="jpcb2005", switch_cutoff=1.e-7)
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
sigma = nmr.shielding(mf)
probe = nmr.shielding(mf, points=[[0., 0., 3.]])
orbitals = nmr.orbital_shielding(mf)
natural = ncs(mf)
j = nmr.spin_spin(mf, [(0, 1)])
```

For Gaussian surface charges use `mf = base.PCM()` and
`mf.with_solvent.set(method="IEF-PCM", lebedev_order=17, eps=80.151)`
before `run`. Gaussian sampling supports C-PCM, COSMO, IEF-PCM and
SS(V)PE on CPU or GPU. Choose C-PCM for the point-solute option. See
[magnetic response in Gaussian PCM](M3_MAGNETIC_DIELECTRICS.md)
for the symmetrized dielectric operator and finite-field checks.
Both discretizations use the stationary ground-state charges.
[RI-J and RI-JK shielding](M3_NMR.md#fitted-and-finite-moment-shieldings)
and its orbital decompositions support Gaussian surface charges.
The point-potential solver requires conventional SCF. Probe magnetization
is independent of the surface charge distribution. ISWIG and
SWIG are supported with real, collinear RHF, UHF, RKS and UKS determinants.
This extension is confined to the SCF properties in `nmr` and `ncs`.
The NMR [reference restrictions](M3_NMR.md#supported-references)
otherwise apply. Frozen charges, a mismatched density or a changed
dielectric require a new, unfrozen calculation. No optical or delayed
dielectric response is inferred from a time-dependent model.

## Magnetic field and probe response

Write the solvation energy at fixed geometry as $v^T Q_s v/2$, where
$v$ is the surface electrostatic potential and $Q_s$ the symmetric
part of the linear map from potentials to charges. At zero magnetic
field all scalar sources are time even. Their first derivatives with
respect to either an external magnetic field or a probe moment vanish.
The London basis changes with the external field. The first Fock
derivative therefore still contains $\sum_p q_p V_p^B$, with
$q=Q_s v$ and $V_p$ the matrix for a unit positive surface charge.
There is no analogous basis derivative for the probe moment.
[Order-two solvation response](M3_MAGNETIZABILITY.md#c-pcm-at-fixed-geometry)
gives the same result by taking one of the two derivatives with respect
to the probe moment. See [Lipparini, Cappelli and Barone (2013),
Sec. III A, Eqs. (24)–(28)](https://ricerca.sns.it/bitstream/11384/40127/1/1.4811113.pdf#page=5).

The reference gradient and default NBO analysis use the equilibrium
Fock matrix. The London response uses the solution orbitals, their
energies and the explicit field derivative above. This also applies
to meta-GGAs with the current correction. The molecular-orbital pairs,
natural-orbital contributions and Lewis plus non-Lewis contributions
recover the whole shielding at both nuclei and probes. The stored
surface charges are left intact.

An independent complex SCF recalculates the surface potential with
complex Boys functions at each iteration. The direct current integral
at fields of 0.002 a.u. reproduces every shielding component within
0.002 ppm on H₄ RHF and CAM-B3LYP and H₃ UHF and TPSS. The tensor
is nonsymmetric. This checks its index order as well as its scale.

## Nuclear spin coupling

Conventional, RI-J and RI-JK SCF support [point or Gaussian nuclear
moments](M3_NMR.md#finite-magnetic-moments-and-fitted-scf) with Gaussian
surface charges. Keep the point-surface driver on conventional SCF.
In the [Ramsey convention](M3_NMR.md), DSO uses the solution density.
The PSO perturbation is imaginary and has zero first-order surface
charge. For FC and SD the restricted triplet density responses cancel
in the spin sum. With an unrestricted reference the longitudinal spin
perturbation can change the total density. For each perturbation column,
the electronic kernel receives the additional **same** potential in
both spin blocks,

$$
  \delta F^\alpha_{\rm pol}=\delta F^\beta_{\rm pol}
    =\sum_{p q} V_p (Q_s)_{p q}
       \operatorname{Tr}[V_q(\delta D^\alpha+\delta D^\beta)] .
$$

This follows by differentiating the stationary scalar energy. Opposite
operator signs in the two spin channels do not imply opposite charges.
The spin convention excludes transverse spin flips and thermal
contributions from the splitting of the ground multiplet.

`tests/test_nmr_j_pcm.py` independently builds the site matrices from
one-center Coulomb integrals, solves the cavity equations and recomputes
the charges at every finite-moment SCF iteration. The table uses reduced
N–H contact couplings in $10^{19}\ {\rm T^2/J}$ on NH₂/STO-3G,
$\epsilon=7$. Central slopes at 0.002 and 0.001 are extrapolated.
The last column keeps the solution orbitals but omits $\delta F_{\rm pol}$.

| Method | Analytic | Finite moment | Fixed charges |
|---|---:|---:|---:|
| UHF | 13.95868261 | 13.95868253 | 13.95762997 |
| CAM-B3LYP | 4.88892557 | 4.88892556 | 4.88866676 |
| TPSSh | 5.04778450 | 5.04778447 | 5.04841079 |

A separate RHF/KS singlet control has no induced charge in this
channel. Tests also cover finite PSO and combined spin moments, the
unit-dielectric limit and batched right-hand sides.

## ORCA 7.0.0 controls

The [shielding archive](../benchmarks/data/nmr_pcm_orca7.json)
contains 28 jobs. The [coupling archive](../benchmarks/data/nmr_j_pcm_orca7.json)
contains 18 additional jobs. Adding `ssall` left the printed energy,
dielectric, surface count and the two shielding matrices unchanged in
all 18 overlapping cases. These tests use def2-SVP, C-PCM water and 110
points per parent sphere before pruning. The matching point-potential
model uses 239 points for H₂O and 237 for NH₂. Absolute K errors below
refer to reduced tensors, in the same units as above.

| Reference | Largest shielding error, CPU / A100 (ppm) | K(DSO) | K(PSO) | K(FC) | K(SD) |
|---|---:|---:|---:|---:|---:|
| Water, 9 methods | 0.000237 / 0.000224 | 0.000050 | 0.000053 | 0.00231 | 0.000156 |
| NH₂, 9 methods | 0.00404 / 0.00397 | 0.000052 | 0.000085 | 0.00404 | 0.000297 |

The largest FC differences occur with r²SCAN. The two programs use
different DFT grids. The FC–SD term retains the
[printed sign and scale difference](M3_NMR.md) seen in vacuum. The UHF
N–H and H–H components test the sign of the electrostatic response.
For NH₂, the maximum K(SD) difference from ORCA falls from 0.07476
with the field fixed to 0.0000495 with the charge response included.
The analogous FC errors are 0.01913 and 0.0000451.

### The cavity changes when NICS probes have radii

A benzene probe at the ring center alone leaves 698 surface points.
Adding a second H ghost 1 Å above the plane increases the native
surface to 711. Assigning both ghost radii 0.01 via
`AtomRadii(12,0.01) AtomRadii(13,0.01)` restores 698 points.
The indices start at zero. Reducing the radii to 0.0001 leaves the
dielectric energy within $10^{-11}$ hartree and the separate shielding
components within $2\times10^{-6}$ ppm of the 0.01 result.
Neither the ghost coordinates nor their tight functions were changed.

| Method | Native radii, nuclei | Native radii, probes | Small radii, nuclei | Small radii, probes |
|---|---:|---:|---:|---:|
| PBE0 | 0.13419 | 0.01411 | 0.00275 | 0.000851 |
| CAM-B3LYP | 0.12253 | 0.01243 | 0.00139 | 0.000605 |

Entries are maximum absolute tensor component errors in ppm relative
to the Electrolites probe calculation. The change in nuclear shieldings
provides an independent indicator that the extra sphere modified the
reaction field. Treat this as a difference in cavity definitions. A
small remaining difference can include the basis functions and grids.

## Reproduction

```bash
python -m pytest -q tests/test_dso_radial.py tests/test_nmr_pcm*.py tests/test_nmr_j_pcm.py
python -m pytest -q tests/test_magnetizability.py -k pcm_shielding
python -m benchmarks.nmr_pcm water-hf nh2-wb97x benzene-pbe0
python -m benchmarks.nmr_pcm --gpu benzene-cam-b3lyp
python -m benchmarks.nmr_j_pcm --diagnose water-hf nh2-hf
python -m benchmarks.nmr_j_pcm --gpu nh2-cam-b3lyp
```

Both benchmark modules accept `--write-inputs DIR` and `--collect DIR`.
Use separate directories and run ORCA with each `calc.inp` in its
own folder. The collectors check input identity and complete output
before replacing the archives. `--gaussian` on `benchmarks.nmr_pcm`
selects a different electrostatic model and cavity.
