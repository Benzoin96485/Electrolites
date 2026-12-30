# Liquid activity responses for openCOSMO-RS 24a (C01)

Given [fixed neutral conductor surfaces](M6_COSMORS.md), compute the
temperature slope and composition derivatives of all activity coefficients.
The same solve gives partial molar excess enthalpies and their misfit and
hydrogen bond contributions. The pure liquid is the reference by default.

```python
import numpy as np
from electrolites import cosmors as c

ms = [c.read_orcacosmo(f'run.{name}.orcacosmo') for name in ('solute', 'solvent')]
x = np.array([0., 1.])
a = c.activity_response(ms, x, temperature=298.15, backend='cpu')
print(a['ln_gamma'][0], a['partial_h'][0])        # solute at infinite dilution
print(a['dln_gamma_dn'] @ np.array([1., -1.]))   # change x1 at fixed x1+x2
print(a['g_excess'], a['h_excess'], a['s_excess'])
```

Energies are in kJ/mol, entropies in kJ/mol/K, temperatures in K.
`dln_gamma_dT` has units of K⁻¹. `dln_gamma_dn[i,j]` is dimensionless,
$n\,\partial\ln\gamma_i/\partial n_j$ with total moles $n$ and all other
amounts fixed. Column $j$ is the derivative along $e_j-x$. For a tangent
displacement $\sum_i dx_i=0$, use the matrix product `dln_gamma_dn @ dx`.
The logarithm of the **activity coefficient** has a finite limit even when
$\ln x_i$ diverges. The ideal mixing term is excluded.

## Equations and scope

[Gerlach et al., manuscript pp. 4–7](https://tore.tuhh.de/entities/publication/105a8ef7-c785-4985-8b7c-c1d964d503e3)
give the liquid equations (2–15), contact probabilities (16), mean energies
(17) and partial enthalpies (18). The following implicit derivation uses
Gibbs–Helmholtz directly on the segment equations. [Müller et al., 24a,
Table 1 and sections 2.3 and 3.3](https://doi.org/10.1016/j.fluid.2024.114250)
give the parameters and fit. Their data overview includes infinite dilution
data from 262 to 393 K, principally near 25 °C or athermal alkane mixtures
at 373 K. Section 3.3 describes parameterization at 25 °C with single
lowest-energy conformers. Treat other temperatures as extrapolations and
enthalpies as model derivatives. Surfaces, volumes and electronic energies
are held fixed. The absolute solvation free energy routine `gsolv` remains
restricted to 298.15 K.

For molecular areas $A_{ia}$ in type $a$, set $A_i=\sum_a A_{ia}$,
$\bar A=x^T A_\mathrm{total}$ and $X_a=(x^T A)_a/\bar A$. For the
converged segment log activities $\ell_a=\ln\Gamma_a$, define

$$
 C_{ab}=\exp(\ell_a+\ell_b-G_{ab}/RT),\qquad
 W_{ab}=C_{ab}X_b,\qquad
 P_{ab}=X_aW_{ab}.
$$

$W$ is row-stochastic. Differentiate the logarithm of its row sum, using
$n\,\partial X_b/\partial n_j=(A_{jb}-X_b A_j)/\bar A$. With
$D_{aj}=n\,\partial\ell_a/\partial n_j$ and
$U_a=-RT^2\,\partial\ell_a/\partial T$ this gives

$$
 [(I+W)D]_{aj}=\frac{A_j-\sum_b C_{ab}A_{jb}}{\bar A},\qquad
 [(I+W)U]_a=\sum_b W_{ab}H_{ab},\qquad H=G-T\partial_T G.
$$

One factorization on the occupied types solves every right-hand side.
For $X_b=0$ the corresponding column of $W$ vanishes, so the remaining
rows follow by direct substitution. The composition forcing still includes
$C$ for pairs of absent types, critical for simultaneous infinite dilution.
There is no $\partial\ln X$ division and no small concentration parameter.

The misfit contributes its free energy unchanged to $H$. For hydrogen
bonding let $f=1-c_T+c_T T_0/T$. The multiplier for the interaction free
energy is $\max(0,f)$ and that for its enthalpy is $f+c_T T_0/T$ on the
active branch and zero for $f<0$. The response rejects the kink at $f=0$
if an affected contact contributes. For the default $c_T=1.5$ the kink is
at 894.45 K, far outside the fit.

Divide the area-weighted sums of $\ell$, $D$ and $U$ by $a_\mathrm{eff}$.
This yields conductor-reference residual activities, their amount Jacobian
and `partial_h`. Gerlach's contact mean `contact_h` instead uses half the
area-weighted sum of the energy right-hand side. Their component values
can differ greatly. The molar means coincide because $X^TW=X^T$.
For `reference='pure'` subtract each pure liquid's own activity and
enthalpy. A pure liquid has identical contact and partial molar energies.
Its reference shift is independent of the mixture composition.

The optional Staverman–Guggenheim term is temperature independent.
With $\phi_i=V_i/\bar V$ and $\theta_i=A_i/\bar A$, differentiation gives

$$
 J^\mathrm{comb}_{ij}=(1-\phi_i)(1-\phi_j)
  - \frac{z\bar A}{2a_\mathrm{std}}(\theta_i-\phi_i)(\theta_j-\phi_j).
$$

The total Jacobian is symmetric, $x^TJ=0$ (Gibbs–Duhem) and $Jx=0$.
For the pure reference, $g^E=RT\,x^T\ln\gamma$,
$h^E=x^T\bar h^E$ and $s^E=(h^E-g^E)/T$. The conductor reference
omits these three excess outputs. The code checks normalization and
the linear residual and leaves the Jacobian unsymmetrized.

`backend='gpu'` uses CuPy for the segment iterations, all contact kernels,
the dense response solve and molecular projections. Surface binning and
merging, molecular combinatorial terms and output are on the host.
`max_memory` in MB guards an estimate of dense working arrays after exact
type merging. For many distinct types `step=None` can require substantially
more than the default grid. This is a quadratic-memory direct solve, with
cubic factorization cost in the number of occupied types. The guard is
an estimate and excludes CUDA initialization and allocator reserves.

## Independent checks

Reproduce the finite differences using the committed ORCA 7.0.0 BP86
surfaces. The optional second command uses the same input directories as
[the original comparison](M6_COSMORS.md), regenerated by
`benchmarks/cosmors_orca.py`. Omit `--gpu` for a CPU-only run.

```bash
python benchmarks/cosmors_response.py --gpu
python benchmarks/cosmors_response.py --gpu --orca-files \
  "$scratch"/{acetone-in-water,methanol-in-water,benzene-in-benzene,dimethyl-sulfoxide-in-ethanol,acetonitrile-in-chloroform,acetic-acid-in-octanol,water-in-hexane}
```

Acetone / methanol / water compositions $(.21,.28,.51)$, $(0,.3,.7)$
and $(0,0,1)$ at 273.15, 298.15, 350 and 400 K give 48 combinations of
the 24a and ORCA control settings with the two liquid references. The
displaced values come from `ln_gamma`, which independently solves its
original unsorted lists of segment types. Amount displacements use
$(x+h e_j)/(1+h)$ with central differences in the interior and second
order forward differences at zero.

| Maximum absolute error | Larger step | Smaller step |
|---|---:|---:|
| $\partial_T\ln\gamma$ (0.08, 0.04 K) | 1.16e−8 | 2.90e−9 |
| Partial enthalpies via these slopes (kJ/mol) | 7.20e−6 | 1.80e−6 |
| $J$ (2e−5, 1e−5 relative amounts) | 1.26e−7 | 3.88e−8 |

CPU and A100 differed by at most 3.02e−13 across all outputs. Largest
$|x^TJ|$, $|Jx|$ and $|J-J^T|$ were 8.19e−13, 1.64e−12 and 9.24e−13.
The molar means of each partial and contact contribution agreed to
9.57e−13 kJ/mol.

An additional 280 binary jobs cover the seven listed mixtures at the
same temperatures, first-component mole fractions 0, 0.1, 0.5, 0.9 and 1
and both reference states. [opencosmorspy 1.0.0](https://pypi.org/project/opencosmorspy/1.0.0/)
uses composition derivatives of contact probabilities for the partial
molar enthalpies (Eq. 18). We enabled contact statistics, specified
the Table 1 parameters and compared its `pm_E_*` and `aim_E_*` divided
by 1000 with the 24a A100 results. Maximum discrepancies were
5.90e−11 and 1.71e−11 kJ/mol respectively and 4.90e−10 for $\ln\gamma$.
The 400 K and dilute water cases test the equations outside the fit.

For acetone at infinite dilution in water at 298.15 K the misfit and
hydrogen bond partial contributions were −2.0381842512 and −6.8637115984
kJ/mol, compared with contact means −3.0301487435 and −12.0891003979.
Using 0.529177210903 instead of the reference reader's 0.52917721092
Å/bohr on exactly the same segment coordinates, areas and charges changes
the hydrogen bond partial term by −4.28e−9 kJ/mol. The independent
fixed-value test uses the reader's conversion.
