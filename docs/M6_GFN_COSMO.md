# Domain-decomposition COSMO with native GFN1 and GFN2 (A12, C04)

The `xtb-cosmo` option solves the self-consistent xTB 6.8.0 continuum
for GFN1, GFN2 and their spin-polarized extensions on CPU or CUDA.
The [GFN0 implementation](M6_GFN0_COSMO.md) uses P16 for the same
option, following [xTB's level dispatch](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/xtb/calculator.f90#L271-L285).

## Usage

Install the [native GFN dependencies](M6_GFN.md) and obtain the
verified xTB 6.8.0 parameter archive once using
`python -m electrolites.gfn0_data --download`. Alternatively set
`ELECTROLITES_GFN0_DATA` to the unmodified
[release archive](https://codeload.github.com/grimme-lab/xtb/tar.gz/refs/tags/v6.8.0).
The [reader](../electrolites/gfn0_data.py) shares this archive across
all three levels. It reads numerical tables only. Spin polarization
and shared 4sp/5sp exponents additionally use
`python -m electrolites.gfn_data --download` for tblite 0.8.0 tables.

```python
from pyscf import gto
from electrolites import xtb
from electrolites.gfn import GFN

mol = gto.M(atom='O 0 0 0; H .961 0 .015; H -.251 .927 -.06', verbose=0)
mf = GFN(mol, 2, model='xtb-cosmo', solvent='water').run()
print(mf.e_tot, mf.components, mf.gradient())

change = xtb.solvation(mol, 2, backend='native', model='xtb-cosmo',
                       solvent='water', grad=True, device='cpu')
print(change.energy, change.gradient)
```

The returned free energies use Eh and their gradients use Eh/bohr.
`xtb.solvation` includes the change in electronic state from separate
gas and solution calculations at the same geometry. In the native
`GFN` constructor, a named solvent with no explicit model still selects
ALPB. Use `device='cuda'` for the dense electronic and solvent solves.
The native implementation uses dense matrices of dimension $49N$
for $N$ atoms, with quadratic storage and a cubic solve. The
linear-scaling performance of the original iterative algorithm
does not apply to this implementation.

## Which xTB model does ORCA invoke?

The ORCA 7.0.0 external `GFN-xTB` and `GFN2-xTB` jobs tested with
`DDCOSMO(water)` invoke `otool_xtb --cosmo WATER`. The bundled
executable reports xTB 6.8.0 revision `4b8c987066c7e9bd0c2b727ce026fb9a581c273a`,
matching [the v6.8.0 tag](https://github.com/grimme-lab/xtb/tree/v6.8.0).
The [xTB manual](https://xtb-docs.readthedocs.io/en/latest/gbsa.html)
warns that the legacy COSMO gradient lacks density response. For
this version the source and displaced energies establish the following.

* The [SCC loop](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/scc_core.f90#L429-L445)
  calls the solvation potential at each iteration. The
  [COSMO potential](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/solv/cosmo.f90#L312-L341)
  includes the direct and adjoint solutions.
* [CM5 initialization](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/scf_module.F90#L310-L328)
  leaves the GFN1 charge correction zero for COSMO. GFN1 and GFN2
  both use the atom sums of the SCC shell charges.
* The [gradient dispatch](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/scf_module.F90#L765-L782)
  reaches the [adjoint and field terms](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/solv/cosmo.f90#L395-L451)
  as well as the solvent-accessible surface derivative.

`backend='xtb', model='cosmo', grad=True` accepts GFN1/2 results from
xTB 6.8.0. Other versions require explicit `grad='central'` for this
model. The [other backends](M6_XTB.md) retain their own dispatch and
checks. In particular `backend='tblite', model='ddcosmo'` selects ddX,
and the GFN2 CPCM-X correction is evaluated after SCF.

## Numerical model

The [native implementation](../electrolites/_gfn_cosmo.py) uses
the sphere decomposition of [Cancès, Maday and Stamm](https://doi.org/10.1063/1.4816767)
and the regularized [energy and first derivatives](https://doi.org/10.1021/ct400280b)
of Lipparini and co-workers. See also their [semiempirical treatment](https://doi.org/10.1021/jz5002506).
The [xTB grid settings](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/solv/cosmo.f90#L186-L236)
give 110 Lebedev nodes per electrostatic sphere and 230 per
solvent-accessible surface. The latter count appears in the program log.

Write $z_{ig}=r_i+a_i u_g$ for node $g$ on the sphere of centre
$r_i$ and radius $a_i$. For $j\ne i$ form
$t_{igj}=\lVert z_{ig}-r_j\rVert/a_j$ and
$v=\operatorname{clip}((1-t_{igj})/0.2,0,1)$.
The overlap weights are $\chi_{igj}=v^3(10-15v+6v^2)$, with
$\chi_{igi}=0$. Set $f_{ig}=\sum_j\chi_{igj}$,
$U_{ig}=\max(0,1-f_{ig})$ and
$\omega_{igj}=\chi_{igj}/\max(1,f_{ig})$.

Let $H_\alpha(x)=|x|^\ell Y_{\ell m}(\hat x)$ be real regular solid
harmonics through $\ell=6$ and $P_{\alpha g}=w_gY_{\ell m}(u_g)$
with $\sum_g w_g=4\pi$. The Cartesian recurrence remains finite at
the poles and at the centre. Absorbing the diagonal $4\pi/(2\ell+1)$
into the unknowns gives a dense system with blocks

$$
A_{i\alpha,j\beta}
 =\delta_{ij}\delta_{\alpha\beta}
 -\sum_g P_{\alpha g}\omega_{igj}
     H_\beta((z_{ig}-r_j)/a_j),\quad
B_{i\alpha,j}
 =-\sum_g P_{\alpha g}U_{ig}/\lVert z_{ig}-r_j\rVert .
$$

A buried point contributes zero to $B$, including a point exactly on
a neighbouring nucleus. Solve $AX=B$ once for all unit atomic sources.
Select the monopoles $K_{ij}=X_{i,00,j}/\sqrt{4\pi}$. In a dielectric
$\epsilon$ the electrostatic energy and SCC shift at charges $q$ are

$$
M=\tfrac12(1-1/\epsilon)(K+K^\mathsf T),\qquad
E_\mathrm{el}=\tfrac12 q^\mathsf T Mq,\qquad
\partial_q E_\mathrm{el}=Mq .
$$

The unsymmetrized $K$ is generally asymmetric on a finite grid.
Differentiation through the solve includes $A^{-\mathsf T}$.
The [tests](../tests/test_gfn_cosmo.py) independently build PySCF's
ddCOSMO matrix in its radius-dependent normalization and use its
analytic $L'$ and $f'$ with an explicit transpose solve. A formate
geometry checks every entry of $K$, every charge derivative and every
Cartesian derivative. Two widely separated spheres check the
$-1/a_i$ self term and $-1/r_{ij}$ long-range kernel.

The [parameter selection](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/solv/model.f90#L414-L445)
takes the permittivity and surface tension from the corresponding
GFN1 or GFN2 ALPB table for any of the 25 solvent names. Numeric
permittivities above one use the generic COSMO table.
`'infinity'` uses its own radii and surface table. The
[solvent-accessible area](../electrolites/_gfn_alpb.py) contributes
$10^{-5}\sum_i\gamma_i S_i$ in Eh. Only the default `gsolv` convention
is accepted. There is no hydrogen-bond or standard-state offset.
For water at GFN2, `'water'` and `80.2` have identical SCC charges
but surface contributions of 0.004597747589 and 0.000301680545 Eh.

## Validation and limits

[Eight ORCA records](../benchmarks/data/gfn_cosmo_orca.json) contain
water, doublet NH₂, NH₄⁺ and formaldehyde for each level. Formaldehyde
uses acetonitrile and the others use water. Each centre has six ORCA
displacements along the second atom's $x$ coordinate. A separate
[xTB archive](../benchmarks/data/gfn_cosmo.json) contains 164 cases on
37 structures, including anions, radicals, transition metals, isolated
atoms and a water dimer. Each has independent `--grad` and single-point
jobs at `--acc 0.001`. Their printed energies agree in all 164 cases.
Another 1,464 single-point jobs give 154 directional and 90 Cartesian
derivatives from steps of 0.004, 0.002 and 0.001 bohr. The latter
include all components of the eight driver cases.

| Control | Largest absolute error |
|---|---:|
| Native energy vs ORCA 7.0.0 | 1.37e-9 Eh |
| Native gradient component vs ORCA 7.0.0 | 2.09e-9 Eh/bohr |
| Native energy vs standalone xTB, CPU and A100 | 1.38e-9 Eh |
| Native gradient vs standalone xTB, CPU and A100 | 3.70e-8 Eh/bohr |
| Atomic charge vs standalone xTB | 4.51e-8 e |
| Electrostatic contribution vs standalone xTB | 1.19e-9 Eh |
| Surface contribution vs standalone xTB | 5.00e-13 Eh |
| External gradient vs external five-point SP differences | 2.17e-7 Eh/bohr |
| Native gradient vs native five-point differences, fixed visibility | 1.15e-9 Eh/bohr |

These are matched-state comparisons. Three details matter for reproduction.

1. Use `GFN(..., expansion='shared')` for the standalone GFN1
   4sp/5sp exponents. The default `'separate'` matches the
   [ORCA native convention](M6_GFN.md). The external xTB GFN2 OH
   doublet here has [equal occupations](M6_GFN_STABILITY.md), reproduced
   with `resolve_degeneracy=False`. Allowing a split lowers its
   free energy by 282.704 µEh and barely changes the gradient.
2. For GFN1 ScF₃ in water the ordinary native initial guess gives
   $q_\mathrm{Sc}=+0.92970$ e and $E=-16.56402361$ Eh. The standalone
   executable converges to a severely charge-separated solution
   ($q_\mathrm{Sc}=-15.33677$ e, $E=-75.14760959$ Eh) even though the
   molecular charge is zero. The same anomaly occurs in gas. A
   metal-localized starting density reproduces the solution in water.
   The [benchmark](../benchmarks/gfn_cosmo.py) uses this guess only
   for the matched comparison and the tests retain both solutions.
   Inspect the charges before interpreting a converged state.
3. The surface quadrature drops weights at visibility $10^{-6}$.
   Gradients describe the local branch. Along the I₂ displacement,
   a 0.0001 bohr step changes this mask, giving an apparent GFN2
   discrepancy of 2.42e-7 Eh/bohr. The geometry-only mask check
   chooses 0.000025 bohr for I₂, reducing the discrepancy below
   4e-12 Eh/bohr. The other 152 molecular checks retain 0.0001 bohr.
   At exact boundaries of the surface mask, the overlap partition
   or an electronic state, derivatives can be discontinuous.

## Reproduction

Use fresh work directories for both generators. The archive replay needs
the optional numerical tables and the native GFN packages. It works
without the ORCA or xTB executables.

```sh
python -m benchmarks.gfn_cosmo --orca "$ORCA_PATH/orca" --work "$SCRATCH/gfn-cosmo-driver" --out driver.json --jobs 4
python -m benchmarks.gfn_cosmo --run "$ORCA_PATH/otool_xtb" --work "$SCRATCH/gfn-cosmo-sp" --out standalone.json --jobs 4
python -m benchmarks.gfn_cosmo --extract --work "$SCRATCH/gfn-cosmo-sp" --out check.json --jobs 4
cmp standalone.json check.json
python -m benchmarks.gfn_cosmo --fd
python -m benchmarks.gfn_cosmo --device cuda
ELECTROLITES_XTB="$ORCA_PATH/otool_xtb" python -m pytest -q tests/test_gfn_cosmo.py tests/test_xtb.py
```
