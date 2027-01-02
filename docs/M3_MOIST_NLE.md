# Nonlocal dielectric controls and response

The nonlocal model needs a static permittivity `eps`, a positive
`correlation_length` in bohr and either an optical permittivity
`eps_inf` or a refractive index `refractive_index`. The latter sets
$\varepsilon_\infty=n^2$. An explicit `eps_inf` takes precedence.
All supplied numeric inputs must be finite and $n\ge 1$. The active
permittivities must obey $1\le\varepsilon_\infty\le\varepsilon$.
For a quantum density the solute permittivity stays at one.

```python
from pyscf import gto, scf
from electrolites import moist, moist_nle
from electrolites.moist_radii import RadiiSet

mol = gto.M(atom='H 0 0 0; He .1 .02 2.45', unit='bohr',
            charge=1, basis='def2-svp', verbose=0)
mf = moist.attach(scf.RHF(mol), 'NLE', eps=30., refractive_index=1.4,
                  correlation_length=17./.5291772083, nle_source='mixed',
                  point_potential=True, scheme='ORCA7', lebedev_order=17,
                  wleb_prune=0, drop_tolerance=1.e-13, radii_table=RadiiSet())
mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=250)
print(moist_nle.parameter_derivatives(mf))
```

This HeH⁺ example gives $-0.0003064172$ hartree for the derivative
with respect to $\varepsilon$, $-0.02905856$ for $\varepsilon_\infty$,
$-0.08136397$ for $n$ and $+0.0004806717$ hartree/bohr for $\lambda$.
The index derivative includes the dependence through $\varepsilon_\infty$.
Use one optical variable when applying the chain rule. ORCA interprets
`%nonlocal Lambda` in angstrom even with `! Bohrs`. The divisor in the
example reproduces its printed lengths. The Python API always uses bohr.

The default source is `'potential'`. For the ORCA comparison choose
`'mixed'` as above. Read `mf.with_solvent.eps_inf` for the active value.
For an index input, `settings()` retains the index and leaves `eps_inf`
unset, so a scanner or GPU conversion retains the optical convention.
For explicit `eps_inf` the inactive index is dropped.

## Analytic derivative

The [source equations](M3_NLE_SOURCE.md#source-and-flux) define the
boundary operators and the two choices of reaction flux. They follow
the coupled local equations of [Hildebrandt et al.](https://arxiv.org/pdf/physics/0401086)
and the boundary formulation of
[Bardhan, Knepley and Brune, Eqs. 27–29](https://arxiv.org/pdf/1208.3866#page=6).
The [MOIST source at ba52c8c](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/model/continuum/component/pcm/nonlocal.f90#L26-L31)
specifies the screening length. In the notation of the source equations,
use $P=v+\psi$, $L=Yt+b$, $g=d-c$, $c=1/\varepsilon$ and
$d=1/\varepsilon_\infty$. The residual and energy are

$$
 R=O\chi+gL,\qquad \chi=v+Sq-cP,\qquad E=\tfrac12 v^T q.
$$

At fixed charges, $P$ and the traces multiplying $Y$ are independent of
the three material parameters. Put $T=t+z$ for the potential source
and $T=t+h$ for the mixed source. Then $\partial_\kappa L=Y' T$.
Solve $R_q^T y=v/2$ and form

$$
 C=y^T(OP+L),\qquad B=y^T L,\qquad
 K=\kappa y^T\bigl(W_\kappa'\chi-gY'T\bigr).
$$

These are the energy derivatives with respect to $c$, $-d$ and
$\log\kappa$ when treating the three as independent. Both screened layers
use the [analytic kernel derivative](M3_MOIST_LPB.md), including the
Gaussian self term. With $\kappa=\sqrt{\varepsilon/\varepsilon_\infty}/\lambda$,

$$
 E_\varepsilon=-C/\varepsilon^2+K/(2\varepsilon),\qquad
 E_{\varepsilon_\infty}=B/\varepsilon_\infty^2-K/(2\varepsilon_\infty),\qquad
 E_\lambda=-K/\lambda,\qquad E_n=2nE_{\varepsilon_\infty}.
$$

The SCF energy is stationary with respect to the electronic degrees of
freedom. These fixed-nuclei derivatives therefore apply to the converged
equilibrium energy and to its difference from an unchanged vacuum energy.
An isodensity contour is rebuilt at the reference density. It has no
explicit dependence on the varied parameters. The same reasoning applies
to pressure terms held fixed during the variation. Frozen and unconverged
references are rejected. No displaced SCF or explicit inverse is needed.
At $\varepsilon_\infty=\varepsilon$, $E_\lambda$ vanishes. A displacement
along this local limit must include both permittivity derivatives.

## Native parameter tests

The [ORCA 7 manual, Eqs. 2.118–2.119 and Table 2.103](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
gives the central charge in a sphere as one check. The analytic derivatives
of that closed form are used in `tests/test_moist_nle_material.py`.
Another check reconverges the SCF along combined parameter directions
for RHF and UHF, both sources, a moving isodensity cavity, and a system
with simultaneous pV and GOSTSHYP. Dense solves are checked against
matrix-free GMRES on CPU and GPU. Converge the orbital gradient explicitly
when testing material derivatives. For HeH⁺ with a minimal basis, using
only `conv_tol=1.e-13` gave CPU/GPU discrepancies near $10^{-9}$ hartree
for the optical derivative. With `conv_tol=1.e-14` and
`conv_tol_grad=1.e-10` the differences fall below $2\times10^{-10}$.

The [89 native jobs](../benchmarks/data/moist_nle_material_orca7.json)
use ORCA 7.0.0, MOIST 1.2.1-alpha (ba52c8c). Four HF/def2-SVP
calculations pair HeH⁺ and water with either explicit
$\varepsilon_\infty=1.96$ or $n=1.4$, at $\varepsilon=30$ and
$\lambda=17$ Å. Each has 12 independent displaced total energies for
fourth-order central differences. The steps are 0.15 in $\varepsilon$,
0.005 in $\varepsilon_\infty$, 0.003 in $n$ and 0.1 Å in $\lambda$.
These jobs use point potentials, 110 Lebedev points per atom, SvdW-DROP
without pruning and a dense solver. The maximum absolute deviations
against the printed native data were

| Quantity | Maximum error |
| --- | ---: |
| Total energy (hartree) | 9.42e-11 |
| Cartesian energy gradient (hartree/bohr) | 7.03e-10 |
| Static permittivity derivative (hartree) | 7.64e-13 |
| Optical permittivity derivative (hartree) | 1.27e-10 |
| Refractive index derivative (hartree) | 1.17e-10 |
| Correlation length derivative (hartree/bohr) | 3.27e-12 |
| Surface point distance (bohr), 894 matched points | 8.12e-10 |
| Surface potential (atomic units) | 8.92e-10 |
| Potential derivative weight (atomic units) | 5.02e-10 |

Eight separate inputs probe defaults, priority and the local limit.
For water, omitting `Eps_Inf` agrees at printed energy precision with
`Refrac 1.3328` and explicit `Eps_Inf 1.77635584`. Specifying 1.78
instead changes the HeH⁺ energy by $1.10\times10^{-4}$ hartree.
An explicit value also overrides `Refrac 1.42`. With
$\varepsilon_\infty=\varepsilon=78.355$, the 5, 20 and 80 Å tests all
give −3.051219279925 hartree. Five further inputs record rejection of
missing or nonpositive length, an index or high-frequency permittivity
below one, and a high-frequency permittivity above the static value.

## Table 2.103 and geometry controls

The other 24 inputs pair six solutes with IEF-PCM at 78.355, NLE at
20 Å using either the explicit 1.78 or the water default, and IEF-PCM
at 1.78. All use PBE/def2-SVP, TightSCF, SvdW-DROP, 170 points and
ORCA's level-2 pruning. The comparison uses PySCF level 3 and RI-J
with def2-universal-jfit. The programs use different DFT integration
grids. Gas and solution energies differ by up to $1.26\times10^{-4}$
hartree. Their difference agrees to $1.24\times10^{-7}$ hartree in
the fixed-geometry tests. All 6,808 points from the IEF-PCM and
explicit 1.78 NLE runs match in position and owner (maximum distance
$3.98\times10^{-8}$ bohr). The NLE file gives a potential derivative
weight. It omits the separate apparent charge column found in IEF-PCM.

The manual omits coordinates and the nitrobenzoic acid isomer. We chose
a tetrahedral ammonium ion (1.03 Å N–H) and the para acid. The neutral
coordinates are fixed in the benchmark. They were generated with RDKit
2025.09.3, ETKDGv3 seed 119 and MMFF94s for `CC(=O)N` and
`O=C(O)c1ccc([N+](=O)[O-])cc1`. No geometry generator is needed to
replay the tests. The following pairs in kcal/mol give the IEF-PCM
value first, followed by explicit 1.78 NLE. MOIST denotes the final
continuum energy, and GSOLV the difference of electronic energies
including the cost of changing the solute density.

| Solute | Manual | MOIST, fixed | GSOLV, fixed | MOIST, optimized | GSOLV, optimized |
| --- | --- | --- | --- | --- | --- |
| Na⁺ | −60.2 / −42.6 | −60.187 / −42.603 | −60.186 / −42.603 | — | — |
| F⁻ | −92.7 / −59.8 | −92.740 / −59.869 | −92.740 / −59.869 | — | — |
| Cl⁻ | −77.2 / −50.5 | −77.243 / −50.506 | −77.243 / −50.505 | — | — |
| NH₄⁺ | −79.6 / −54.0 | −79.739 / −54.366 | −79.724 / −54.328 | −79.672 / −54.327 | −79.626 / −54.283 |
| Acetamide | −9.8 / −3.5 | −9.420 / −3.417 | −7.844 / −3.159 | −9.767 / −3.426 | −7.902 / −3.132 |
| Nitrobenzoic acid | −9.6 / −3.6 | −8.780 / −3.312 | −7.854 / −3.146 | −8.929 / −3.266 | −7.788 / −3.071 |

The [ten additional ORCA controls](../benchmarks/data/moist_nle_controls_orca7.json)
include six `GSOLV Opt` jobs. Each optimizes gas and solution separately.
The replay evaluates the two saved final geometries independently. Its
purpose is to check the energy definition at common endpoints. The
neutral table entries are closer to the continuum energies than to
GSOLV on these geometries, but the reference inputs and reporting
convention cannot be reconstructed from that observation alone.

The remaining four controls use VeryTightSCF with an explicit residual
test on the two neutral solutes. The initial TightSCF run for acetamide
with NLE declared convergence at orbital gradient $8.28\times10^{-5}$.
The tighter run finished at $5.44\times10^{-10}$. Its MOIST energy
differs from our converged calculation by $1.73\times10^{-9}$ hartree,
compared to $9.31\times10^{-7}$ with the original threshold. GSOLV
changes by only $9\times10^{-9}$ hartree on tightening the native SCF.

## Reproduction

```sh
python -m pytest -q tests/test_moist_nle_material.py tests/test_moist_nle_material_orca.py
python -m pytest -q tests/test_moist_nle_material_gpu.py

# Four HF reference points and 24 fixed-geometry PBE comparisons
python -m benchmarks.moist_nle_material_orca
python -m benchmarks.moist_nle_material_orca --gpu --case ion/index water/optical NH4/fixed

# Show the additional native controls or replay selected endpoints
python -m benchmarks.moist_nle_material_orca --controls
python -m benchmarks.moist_nle_material_orca --controls --case \
  tight/acetamide/fixed tight/acetamide/ief tight/para/fixed tight/para/ief \
  opt/NH4/fixed opt/NH4/ief opt/acetamide/fixed opt/acetamide/ief opt/para/fixed opt/para/ief

# Regenerate against ORCA 7.0.0 in two fresh directories
python -m benchmarks.moist_nle_material_orca --folder "$TMPDIR/nle" \
  --orca "$ORCA_PATH/orca" --workers 2 --data "$TMPDIR/nle.json" --save --case ion/index
python -m benchmarks.moist_nle_material_orca --controls --folder "$TMPDIR/nle-controls" \
  --orca "$ORCA_PATH/orca" --workers 2 --data "$TMPDIR/nle-controls.json" --save
```

Omit `--orca` to reparse existing native runs. The comparison checks
the echoed input, software versions, cavity and dielectric parameters,
phase energies, converged optimizations and final coordinates. The HF
runs also check the energy, atom list and geometry
records in `case.engrad`. Five deliberate native input errors must emit
the expected diagnostics.
