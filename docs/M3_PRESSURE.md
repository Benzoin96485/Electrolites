# Molecules under hydrostatic pressure: pV and GOSTSHYP

`electrolites/pressure.py` adds two pressure terms to a molecular SCF
calculation: the work $pV$ on the cavity, and GOSTSHYP (Gaussians On Surface
Tesserae Simulate HYdrostatic Pressure), which compresses the electron
density. Energies, Fock matrices and nuclear gradients are analytic.

```python
from pyscf import gto, scf
from pyscf.geomopt.geometric_solver import optimize
from electrolites.pressure import attach

mol = gto.M(atom='''O -1.55 -.12 0; H -1.93 .76 0; H -.60 .04 0
                    O 1.35 .11 0; H 1.68 -.37 .76; H 1.68 -.37 -.76''',
            basis='def2-svp')
mf = attach(scf.RHF(mol), gostshyp=20.)   # GPa; pv=5. adds the cavity work
mf.kernel()
mf.nuc_grad_method().kernel()
print(mf.scf_summary['e_gostshyp'], mf.with_pressure.volume())
relaxed = optimize(mf)

wet = scf.RHF(mol).PCM()                  # PCM first, then the pressure
wet = attach(wet, gostshyp=20., pv=20.)   # on the cavity of the PCM
```

`gostshyp` and `pv` are separate because the two models may be used alone or
together. The cavity options are `vdw_scale` (1.2), `r_probe`,
`radii_table` (bohr), `lebedev_order` (29, 302 points) and
`surface_discretization_method` (`'ISWIG'`, `'SWIG'`, or `'DROP'` for the smooth
surface of [M3_MOIST.md](M3_MOIST.md)).
`mf.with_pressure.info` holds the values for every surface point.

## Definition

A surface point $i$ has position $\mathbf c_i$, switched area $a_i$ and
outward normal $\mathbf n_i$. With the nuclear centroid $\mathbf c$,

$$E_{pV}=pV,\qquad V=\tfrac13\sum_i a_i(\mathbf c_i-\mathbf c)\cdot\mathbf n_i .$$

Each point carries a Gaussian with unit integral,

$$G_i(\mathbf r)=\left(\frac{\omega_i}{\pi}\right)^{3/2}e^{-\omega_i|\mathbf r-\mathbf c_i|^2},
\qquad \omega_i=\frac{\pi\ln 2}{a_i},$$

and two moments of the density,

$$g_i=\int\rho\,G_i\,d\mathbf r,\qquad f_i=\int\rho\,\mathbf n_i\cdot\nabla G_i\,d\mathbf r .$$

The amplitude $p_i=p\,a_i/f_i$ balances the pressure on the area, and

$$E_\mathrm{GOSTSHYP}=\sum_i p\,s(a_i)\,a_i\,g_i\,R(f_i),\qquad R(f)=S(|f|)/f .$$

The factor $s$ rises from 0 to 1 while $1/\omega_i$ goes from $10^{-4}$ to
$10^{-3}$ bohr², and $S$ while $|f|$ goes from $10^{-12}$ to $10^{-10}$
bohr⁻⁴. These windows are the ones given in the MOIST documentation. Both use
the quintic $t^3(10-15t+6t^2)$. The documentation calls $s$ a $C^2$ polynomial
of the area without printing it; the amplitudes printed by ORCA follow the
quintic to $2\times10^{-6}$. $S$ is a different smooth function in MOIST. It had
no effect here, since the smallest $|f|$ in any comparison was above
$10^{-3}$ bohr⁻⁴.

The Fock contribution and its first-order response are

$$v=\sum_i w_i\,[R\,\langle G_i\rangle+g_iR'\langle\mathbf n_i\cdot\nabla G_i\rangle],
\quad w_i=p\,s(a_i)\,a_i,$$

$$\delta v=\sum_i w_i\,[R'\delta f_i\langle G_i\rangle+(R'\delta g_i+g_iR''\delta f_i)
\langle\mathbf n_i\cdot\nabla G_i\rangle].$$

The nuclear gradient contains the motion of the basis functions, of the
points with their parent atoms, and of the areas. The exponent depends on the
area, and $\partial G/\partial\omega=-\nabla^2G/(4\omega^2)$ gives that term.
Normals do not change on spheres; on the DROP surface their motion and that of
the projected points is included. The normalization derivative is included.

All integrals are three-center overlaps from libcint. They are stored if they
fit in half of the free `max_memory` and otherwise recomputed in blocks. With
a GPU4PySCF object the integrals still come from the CPU; they are stored and
contracted on the GPU. There is no GPU integral kernel. The gradient of the
pressure term runs on the CPU.

## Supported range

- RHF, UHF, ROHF, RKS, UKS and ROKS, with or without density fitting (tested
  for RHF). ROHF and ROKS were tested on the CPU only. The solvent model may be PCM or
  one of the models of `moist.py`; SMD is refused.
- Second-order SCF (`.newton()`) and gradient scanners.
- `density_fit()`, `PCM()` and `sfx2c1e()` must be called before `attach`.
  Hessians, TDDFT, correlated methods, ghost atoms, periodic systems, GHF and
  the packed low-memory GPU SCF raise an error. Frequencies can be computed
  from gradient differences.
- `scf.UHF(mol)` returns a non-iterative object for one electron. Use
  `scf.uhf.UHF(mol)` there; `attach` refuses the other.

The nuclei do not feel GOSTSHYP directly, and the change of the solvent
permittivity with pressure is not described.

### Choice of the cavity

The default is the union of switched spheres. The ORCA manual advises
against such surfaces for GOSTSHYP, since crevices between spheres reach into
the density, and recommends its SvdW-DROP or isodensity surfaces. SvdW-DROP is
available as `'DROP'`; the isodensity surface is not implemented. If density leaks out of the cavity or a crevice cuts
into it, $f_i$ and the amplitude become negative. Such points are kept, as in
ORCA, and a warning is printed after the SCF. `suppress_negative=True` drops
them, which leaves a very steep energy close to $f_i=0$. Larger radii are the
better remedy. A level shift helps convergence: water with radii of 0.684 and
0.495 Å (five negative points) needed 112 cycles with DIIS and 15 with a
shift of 0.3 Eh.

GOSTSHYP depends on the surface grid, because the width of the Gaussians
follows the area. Water (RHF/6-31G, 50 GPa, pV at 5 GPa), mean and spread
over six random orientations:

| Points per sphere | Mean energy (Eh) | Spread (Eh) |
|---:|---:|---:|
| 50 | −75.83592 | 5e-4 |
| 110 | −75.84661 | 1.6e-3 |
| 194 | −75.85149 | 2e-4 |
| 302 | −75.85437 | 3e-4 |
| 590 | −75.85722 | 3e-4 |

The energy keeps moving by millihartrees with the grid. Compare only
energies from the same grid and radii. The grid does not rotate with the
molecule, so rotational invariance is approximate at the level of the last
column; it is exact for the octahedral rotations.

## Validation

| Check | Largest difference |
|---|---|
| $g_i$, $f_i$ against molecular quadrature | below 1e-6 relative |
| H atom, 100 GPa, sphere of 3 bohr, against a radial solution with analytic angular averages | below 1e-8 Eh |
| Fock matrix and response against finite differences, two steps, with negative points | below 3e-5 and 3e-4 relative |
| $dE/dp=E_\mathrm{GOSTSHYP}/p$, He | below 1e-4 relative |
| Zero pressure against the plain SCF | below 1e-11 Eh |
| Translation and 90° rotation | below 1e-10 Eh |
| GPU against CPU, energy and gradient | below 1e-8 Eh, 1e-6 Eh/bohr |

The full RHF/6-31G water gradient (60 GPa, pV at 8 GPa) differs from central
differences by 1.9e-6, 4.8e-7, 1.2e-7 and 3.0e-8 Eh/bohr at steps of 4, 2, 1
and 0.5 mbohr: quadratic convergence. UHF, ROHF, RKS, UKS, ROKS (with
grid response), density fitting and PCM agree to 1e-6 at 1 mbohr.

Water dimer, RHF/def2-SVP, optimized with geomeTRIC (302 points):

| GOSTSHYP, pV (GPa) | O–O (Å) | Donor O–H (Å) | Volume (bohr³) |
|---|---:|---:|---:|
| 0, 0 | 2.977 | 0.9444 | 365.1 |
| 5, 0 | 2.940 | 0.9429 | 363.9 |
| 0, 5 | 2.856 | 0.9416 | 361.0 |
| 5, 5 | 2.829 | 0.9401 | 360.0 |
| 20, 0 | 2.823 | 0.9386 | 359.7 |

For eight water molecules (344 basis functions, 3962 points) on 8 threads one
potential takes 6 s without stored integrals and one gradient 26 s.

### ORCA 7.0.0

`python benchmarks/pressure.py` recomputes the cases stored in
`benchmarks/data/pressure_orca7.json` (def2-SVP, the same iSwiG spheres and
110 points, 1 to 50 GPa).

| Case | Total energy (Eh) | Gradient (Eh/bohr) |
|---|---:|---:|
| H₂O RHF, GOSTSHYP | 4e-10 | 7e-9 |
| H₂O RHF, GOSTSHYP + pV | 5e-10 | 7e-9 |
| H₂O RHF, pV | 3e-10 | 8e-9 |
| H₂O RHF, five negative points | 4e-10 | 1e-8 |
| NH₂ UHF, GOSTSHYP | 8e-10 | 5e-9 |
| H₂O PBE: vacuum / GOSTSHYP | 1.41e-5 / 1.41e-5 | 3.5e-6 / 3.5e-6 |
| NH₂ PBE0: vacuum / GOSTSHYP | 8.8e-6 / 8.8e-6 | 3.3e-6 / 2.7e-6 |
| H₂O RHF, CPCM: alone / with both terms | 1.19e-5 / 1.67e-5 | 3.9e-6 / 6.8e-6 |

- The DFT differences are the same without pressure. They belong to the
  functional and grid, not to the pressure terms.
- The CPCM difference exists without pressure too. PySCF smears the surface
  charges in the solute potential. Replacing them by point charges at the
  same density changes the solvation energy by 1.1915e-5 Eh, against an
  observed difference of 1.1921e-5 Eh. With both pressure terms the numbers
  are 1.6668e-5 and 1.6675e-5 Eh.
- The default cavities differ (SvdW-DROP in ORCA). Comparisons on SvdW-DROP are
  in [M3_MOIST.md](M3_MOIST.md).

## Not done

The isodensity cavity, the pV Fock term of a density-dependent cavity, analytic
Hessians, excited states, and GPU integrals.

## Sources

- ORCA 7.0 manual, section 2.15, and the MOIST documentation (pages on
  GOSTSHYP and PV, moist.readthedocs.io). No program source was read.
- M. Scheurer et al., J. Chem. Theory Comput. 17, 583 (2021),
  doi:10.1021/acs.jctc.0c01212 (model; cited by the manual, not read here).
- A. Pausch, F. Zeller, T. Neudecker, J. Chem. Theory Comput. 21, 747 (2025),
  doi:10.1021/acs.jctc.4c01502 (open access; text on amplitudes and widths).
- A. W. Lange, J. M. Herbert, J. Chem. Phys. 133, 244111 (2010),
  doi:10.1063/1.3511297 (switched surfaces, as implemented in PySCF).
