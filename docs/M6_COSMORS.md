# openCOSMO-RS: activity coefficients and solvation free energies (C01)

`electrolites/cosmors.py` computes the screening charges of a molecule in a conductor,
its σ-profile and σ-moments, activity coefficients of mixtures, and solvation free
energies with the parameters openCOSMO-RS 24a, which ORCA 7 also uses.

```python
from pyscf import dft, gto
from electrolites import cosmors

def segments(atoms):
    mol = gto.M(atom=atoms, basis=cosmors.BASIS)
    return cosmors.segments(dft.RKS(mol, xc=cosmors.XC).density_fit())

methanol = segments('C -.66 0 .02; O .74 0 -.12; H 1.12 0 .77; H -1.03 0 -1; '
                    'H -1.03 .89 .54; H -1.03 -.89 .54')
water = segments('O 0 0 .12; H 0 .76 -.47; H 0 -.76 -.47')
out = cosmors.gsolv(methanol, water)
print(out['dgsolv_kcal'], out)                      # total and parts
print(cosmors.ln_gamma([methanol, water], [.3, .7], 298.15))
sigma, area = methanol.profile()
print(methanol.moments(), methanol.hb_moments())
```

The parameters belong to BP86/def2-TZVPD (`XC`, `BASIS`). Geometries are not optimized.
Heavy elements such as I need the ECP: `gto.M(..., ecp={'I': cosmors.BASIS})`.

## Definition

**Segments.** The molecule is converged in the gas phase and in C-PCM with
$\varepsilon=\infty$. A Lagrange multiplier corrects the charges for the density outside
the cavity: $q'=q+\lambda A^{-1}1$ with $\sum q'=0$. The energy uses $q'$ too,
$\Delta E=E_0[D]+\tfrac12q'\cdot v-E_\mathrm{gas}$.

The densities $q'/a$ are averaged over the neighbours $n$ (with $r_n^2=a_n/\pi$):

$$\sigma_m=\frac{\sum_n w_{mn}\,q'_n/a_n}{\sum_nw_{mn}},\qquad
w_{mn}=\frac{r_n^2r_\mathrm{av}^2}{r_n^2+r_\mathrm{av}^2}
\exp\Big(-\frac{d_{mn}^2}{r_n^2+r_\mathrm{av}^2}\Big),$$

with $r_\mathrm{av}=0.5$ Å for $\sigma$ and 1 Å for $\sigma'$;
$\sigma^\perp=\sigma'-0.816\,\sigma$.

**Interaction** of two segments:

$$E=\frac{a_\mathrm{eff}}2\alpha(\sigma_1+\sigma_2)\big[\sigma_1+\sigma_2
+f_\mathrm{corr}(\sigma_1^\perp+\sigma_2^\perp)\big]
+a_\mathrm{eff}c_\mathrm{hb}(T)\min(0,\sigma_d+\sigma_\mathrm{hb})
\max(0,\sigma_a-\sigma_\mathrm{hb}).$$

Only segments of hydrogen are donors $d$.
$c_\mathrm{hb}(T)=c_\mathrm{hb}\max(0,1-1.5+1.5\cdot298.15/T)$.

**Statistics.** The segment activity coefficients solve
$1/\Gamma_i=\sum_jx_j\Gamma_je^{-E_{ij}/RT}$. The residual part is
$\ln\gamma^\mathrm{res}=\sum_iA_i\ln\Gamma_i/a_\mathrm{eff}$ and the combinatorial part
is that of Staverman and Guggenheim with $z=10$ and cavity areas and volumes. As in
the reference program, $\sigma$ and $\sigma'$ are divided over a grid of 0.001 e/Å²;
`step=None` keeps all segments and moves the free energies below by 0.02 to 0.05 kcal/mol.

**Solvation free energy**, 1 mol/L in both phases, 298.15 K:

$$\Delta G=\Delta E+RT\ln\gamma^\infty-\sum_k\tau_kA_k-\omega\,n_\mathrm{ring}-\eta
-RT\ln\frac{V_\mathrm{gas}}{V_\mathrm{liq}}.$$

$\gamma^\infty$ has the conductor as reference. $V_\mathrm{liq}$ comes from the 24a model
of molar volumes, for water from its density, or from `molar_volume=`.

**Rings.** The article speaks of the number of rings, the interface of ORCA of the atoms
in rings. Here $n_\mathrm{ring}$ is the number of ring atoms. Benzene in benzene supports
this: 12.69 kPa and 89.4 cm³/mol of the liquid correspond to −4.56 kcal/mol. The model
gives −4.45 with 6 and −3.14 with 1. `rings=` changes the count.

## Supported range

- Neutral molecules, closed and open shell; any mixture for `ln_gamma`, one pure solvent
  for `gsolv`. One conformer for each molecule.
- H, C, N, O, F, Si, P, S, Cl, I as solutes. Br has a radius but no τ in the article: it
  works in solvents, and as a solute with `parameters={'tau': {..., 'Br': value}}`.
- iSwiG (default) and SvdW-DROP surfaces. The parameters were fitted on iSwiG.
- **Iodine is doubtful.** Its τ in the article is six times larger than any other. For
  CH₃I in water ORCA gives −9.98 kcal/mol with it, which is not plausible for this
  solute. The value is used as published.
- Not available: gradients, ions, vapour pressures as a function of temperature.

## Parameters

| Data | Source | License |
|---|---|---|
| 24a table, model of molar volumes | Müller et al. 2025 | CC BY 4.0 |
| radius of $\sigma'$, $z$, slope of $c_\mathrm{hb}(T)$ | ORCA 7 manual | cited values |
| cavity radii | output of ORCA 7 | cited values |
| 0.816 | Klamt et al. 1998 | cited value |

The source code of openCOSMO-RS (LGPL-3.0) was not opened. Details that the articles
leave open (grid, donors, outlying charge, volume of water) were determined from
inputs and outputs of the program. The articles with the full definition of σ⊥ and the
radii (Gerlach et al. 2022, Klamt et al. 1998) could not be opened. 0.816 is known from
secondary sources and agrees with the program's results.

## Validation

`tests/test_cosmors.py`: closed form for uniform molecules and for one hydrogen bond at
three temperatures (1e-10), Gibbs–Duhem (1e-8), pure liquids and ideal mixtures (1e-11),
corrected charges against an independent matrix of the conductor (equal potential to
1e-7, energy to 1e-8 Eh), σ-profile moments against ORCA (1e-5), ring atoms.

Segments from GPU4PySCF agree with those from PySCF to 3e-9 e (water, def2-TZVPD).

### ORCA 7.0.0

`python benchmarks/cosmors.py`, kcal/mol. ORCA counts no ring atoms, see below, so these
rows use `rings=0`.

| Solute in solvent | ORCA | iSwiG − ORCA | DROP − ORCA |
|---|---:|---:|---:|
| acetone in water | −4.176 | 0.008 | 0.409 |
| methanol in water | −4.674 | −0.037 | 0.247 |
| benzene in benzene | −2.868 | −0.015 | 0.072 |
| benzene in acetonitrile | −2.361 | −0.030 | 0.091 |
| acetic acid in octanol | −5.649 | −0.025 | 0.501 |
| dimethyl sulfoxide in ethanol | −7.696 | −0.005 | 0.546 |
| acetonitrile in chloroform | −4.756 | −0.030 | 0.246 |
| water in hexane | −1.097 | 0.045 | 0.143 |
| tetrahydrofuran in water | −0.916 | −0.019 | 0.223 |
| iodomethane in water | −9.980 | −0.004 | 0.070 |

- **Statistics.** On ORCA's segments the results differ by 0.005 to 0.008. This is the
  rounding of τ in the article. With the parameters in ORCA's input file 18 pairs
  agreed to 3e-5.
- **Surface.** ORCA uses 5 points/Å², here each sphere has 302 points. On ORCA's points
  three pairs differed from ORCA's segments by 0.0005, 0.001 and 0.010; the last value
  (acetone in water) was not traced further.
- **DROP** lowers the dielectric energy in magnitude, because the smooth surface also
  encloses the space between the spheres. It needs its own parameters.
- **Rings.** ORCA 7.0.0 writes `dGsolv_numberOfAtomsInRing: 0` for benzene, naphthalene
  and tetrahydrofuran, also with default input. Its results lack the ring term of the
  model, 1.58 kcal/mol for benzene. Its program returns −4.446 for benzene in benzene
  if the count in the input file is set to 6.

Not tested: activity coefficients of mixtures against ORCA or experiment, temperatures
other than 298.15 K against ORCA, open shells against ORCA, Si and P, statistics against experiment.

## Sources

- S. Müller et al., Fluid Phase Equilib. 2025, 589, 114250,
  doi:10.1016/j.fluid.2024.114250 (parameters 24a, molar volumes, ΔG).
- arXiv:2406.05244 and arXiv:2502.08520 (equations of openCOSMO-RS).
- T. Gerlach et al., Fluid Phase Equilib. 2022, 560, 113472,
  doi:10.1016/j.fluid.2022.113472 (openCOSMO-RS; not accessible).
- A. Klamt, V. Jonas, T. Bürger, J. C. W. Lohrenz, J. Phys. Chem. A 1998, 102, 5074,
  doi:10.1021/jp980017s (0.816; not accessible).
- ORCA 7 manual, section on openCOSMO-RS.
