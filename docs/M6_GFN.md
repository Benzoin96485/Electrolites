# Native molecular GFN1/2 and spGFN1/2 (A12)

## Running a calculation

Use Python 3.10–3.12 with `pip install '.[gfn]'`. The upstream
`tad-dftd4==0.8.0` metadata requires NumPy below 2. The CPU tests
include a fresh Python 3.11 environment with CPU PyTorch 2.7.1
and that dependency constraint enabled.

```python
from pyscf import gto
from electrolites.gfn import GFN
from electrolites import xtb

water = gto.M(atom='O 0 0 0; H .961 0 .015; H -.251 .927 -.06', verbose=0)
mf = GFN(water, 2).run()
print(mf.e_tot, mf.components, mf.charges, mf.dipole())
print(mf.gradient())
assert mf.converged

# The same solver behind the common result interface.
res = xtb.run(water, 2, backend='native', device='cpu', grad=True)
assert abs(res.energy - mf.e_tot) < 1.e-10
```

Use `device='cuda'` on a CUDA PyTorch installation. AO integrals and
their derivative contractions, GFN1 D3, Fermi occupations and the
small mixing system run on the host. Dense electronic matrices, SCF
eigensolves, multipoles, the GFN2 D4 terms and their differentiation
use the chosen PyTorch device. Small molecules generally run faster on
a CPU. This is a double precision, molecular implementation. Periodic
boundaries, external ECPs, ghost atoms and a linearly dependent AO
metric are unsupported. See [native GFN0](M6_GFN0.md) for the direct solver.

For [self-consistent ALPB](M6_GFN_ALPB.md), pass `solvent='water'`
to `GFN` or `model='alpb', solvent='water'` to `xtb.run`. This
supports all four GFN variants and their analytic gradients.
For the [xTB 6.8.0 COSMO model](M6_GFN_COSMO.md), set
`model='xtb-cosmo'` with a solvent name, permittivity or `'infinity'`.
For a gas-phase transition-metal convergence check, see the
[CuH₂ mixer, derivative and orbital tests](M6_GFN_CUH2.md).

Spin polarization, ALPB and optional shared exponents require data from
the original [tblite 0.8.0 source distribution](https://pypi.org/project/tblite/0.8.0/).
Run `python -m electrolites.gfn_data --download` once, or set
`ELECTROLITES_TBLITE_DATA` to that PyPI `tblite-0.8.0.tar.gz` on
a machine without network access. The [reader](../electrolites/gfn_data.py)
checks its SHA256 and reads numerical tables from the archive in memory.
No archived files are executed. A calculation never downloads data.

```python
import numpy as np

oh = gto.M(atom='O 0 0 0; H .21 -.03 .96', spin=1, verbose=0)
rad = GFN(oh, 2, spin_polarized=True, temperature=300).run()
print(rad.nelec, rad.mo_energy, rad.occupations, rad.spins)
print('FOD', np.einsum('sij,ij->s', rad.fod(), rad.get_ovlp()))
restart = GFN(oh, 2, spin_polarized=True).run(rad.make_rdm1())
assert abs(rad.e_tot - restart.e_tot) < 1.e-10
```

The molecular charge and `spin = Nα − Nβ` refer to the valence
electron count from the shell reference occupations. Some elements
including Ce have an odd number of electrons in the implicit core.
An incompatible spin is rejected. For a common Fock matrix, `mo_coeff`,
`mo_energy` and `mo_occ` have one channel. The last is the sum over
the two spin populations. With [spin polarization](https://doi.org/10.1002/jcc.27185)
these arrays have a leading dimension of two. `occupations` always
exposes both spin occupations. `make_rdm1(spin_resolved=True)`
returns both AO density matrices in the GFN basis, independent of
the input molecule's basis. A supplied initial density selects the
SCF starting point and disables the automatic degenerate-pair test.
It must use the same AO order, described by `mf.basis.mol.ao_labels()`.

## Functional and forces

The [driver](../electrolites/gfn.py) solves the electronic problem in
Electrolites. The [basis builder](../electrolites/_gfn_basis.py) uses
the standard TOML and STO-nG data from [dxtb 0.4.0](https://pypi.org/project/dxtb/0.4.0/)
and a PySCF molecule containing only those spherical contractions.
A second hydrogen s contraction in GFN1 is orthogonalized to the
first. See [the parameter guide](M6_GFN_PARAMETERS.md) for using a JSON
path or a mapping as `parameters=` and the `layout='orca7-export'`
option for a fresh ORCA export. Use the standard functional form
for the selected method when editing parameters. Energy levels and
coordination shifts use the fitted conversion of 27.21138505 eV/Eh
as in `tblite/src/tblite/xtb/gfn1.f90` and `gfn2.f90`.

The [functional](../electrolites/_gfn_model.py) constructs the
coordination-dependent extended Hückel Hamiltonian, repulsion, shell
Coulomb kernel, third-order terms and optional on-site spin energy.
See [GFN1](https://doi.org/10.1021/acs.jctc.7b00118) and
[GFN2](https://doi.org/10.1021/acs.jctc.8b01176). GFN1 adds the
directional halogen correction and D3(BJ) through simple-dftd3.
GFN2 retains the first and traceless second moments about each
atomic center, damped charge–dipole, dipole–dipole and charge–quadrupole
couplings, on-site exchange-correlation kernels, charge-dependent
two-body D4 and charge-independent ATM. It uses tad-mctc coordination
numbers and the tad-dftd4 reference polarizabilities, weights and
dispersion kernels. Spin polarization adds $\tfrac12 m^T Wm$ for
shell spin populations $m$ and the s,p,d constants from
`src/tblite/data/spin.f90`. None of these calculations invokes
an external xTB SCF driver.

The solver mixes shell charges, atomic multipoles and, when enabled,
shell magnetizations. `conv_tol` bounds the maximum absolute fixed-point
residual. Its default is $10^{-10}$. `max_cycle` bounds each SCF attempt.
A failure raises an exception. The energy in Hartree includes the
electronic $-TS$ contribution at the requested temperature (default 300 K).
The nuclear gradient in Eh/bohr uses the stationary free energy and the
energy-weighted density $W$,

$$\frac{dF}{dR} = \left.\frac{\partial E}{\partial R}\right|_{P,f}
             -\operatorname{Tr}\left(W\frac{\partial S}{\partial R}\right).$$

The first term includes the nuclear dependence of the moment origins,
CN, spin, multipoles and dispersion. Derivatives of the raw moment
integrals are contracted with their adjoints using libcint bra and ket
derivative integrals. No SCF iterations are differentiated. Molecular
dipoles in e bohr use the actual orbital first moments, including for
GFN1, and are reported about the input coordinate origin.

## Two controls that distinguish implementation choices

### GFN1 4sp and 5sp contractions

For six-primitive 4s, 4p, 5s and 5p fits the default `expansion='separate'`
uses independent exponents as in the dxtb data. `expansion='shared'`
instead selects the 4sp and 5sp fits documented in tblite 0.8.0
`src/tblite/basis/slater.f90` for GFN1. The s and p coefficients
remain separate, as do the shell Slater factors. Both conventions
are in use. For ScF₃ the first agrees with ORCA to $10^{-9}$ Eh
while differing from tblite by $1.292\times10^{-5}$ Eh. Switching
only the expansion reduces the difference from tblite to below
$3\times10^{-10}$ Eh. The tests repeat the comparison for eight
systems including H₂O and AuF where this switch cannot change the
basis. This is a difference of conventions.

### OH and the finite-temperature solution

See [GFN FOD and thermal response](M6_GFN_MOIST_FOD.md) for
`mf.fod_analysis()` and `mf.thermal_response()`, including solvent
polarization and pressure at fixed geometry.

With a symmetric initial density, GFN2 OH can converge with two
degenerate β orbitals occupied by 0.5 electrons each. The default
driver optimizes finite, number-conserving occupation transfers
within a degenerate frontier group. If the free energy decreases it starts
a second SCF with separated occupations and requires a lower final
free energy. `initial_energy` records the original stationary value.
`resolve_degeneracy=False` retains the first solution. This directional
test cannot certify stability against arbitrary perturbations.
Use [`mf.stability()` and `mf.minimum()`](M6_GFN_STABILITY.md) for
the fixed-spin free-energy curvature, a variational SCF and
reoptimization along negative modes.

At 300 K the two solutions differ by 0.000282704 Eh. In spGFN2 the
lower solution has β occupations 0.943645 and 0.056355. Its standard
gradient is practically identical to that of the symmetric solution.
At 500 K both starts converge to the symmetric state. The separate
temperature scan brackets the change between 475 and 500 K.
The oxygen 2p analysis gives a limiting temperature of 476.408 K.
The lower solution reproduces ORCA 7.0.0. tblite 0.8.0 with its
standard guess reaches the symmetric solution on this input. A
small SCF residual or agreement of the gradient alone cannot
distinguish these states.

## Reproduction and tolerances

* [Gas controls](../benchmarks/data/gfn_parameters.json) use the
  22 `builtin` runs of the [parameter experiment](M6_GFN_PARAMETERS.md).
  At the ORCA geometry conversion, 0.5291772083 Å per bohr, the largest
  energy and Cartesian gradient differences were $1.47\times10^{-8}$ Eh
  and $6.53\times10^{-9}$ Eh/bohr. The latter was AgCl. Angular
  dependencies, overlap and Fock residuals, spin populations and
  electron counts are checked separately.
* [36 thermal controls](../benchmarks/data/gfn_fod.json) cover GFN1,
  GFN2 and their spin-polarized variants for H₂O, FeCl₂ and OH.
  The largest energy and gradient differences are below $9\times10^{-8}$
  Eh and $4\times10^{-8}$ Eh/bohr. FOD traces agree within
  $2\times10^{-5}$ electrons, with the largest deviation near the
  OH transition at 475 K. The ORCA `XTBFOD` population table
  subtracts FOD populations from valence reference counts. In the
  300 K GFN2 water case the sum in the column labeled
  `MULLIKEN ATOMIC CHARGES` is 8, despite a neutral input. Keep
  those numbers distinct from the SCF charges. `mf.fod()` returns
  the weighted density separately. Its overlap trace is the total
  FOD count. For spGFN the weights are holes below each spin
  occupation boundary and particles above it. The common-orbital
  convention counts singly occupied orbitals as well.
* [Tests](../tests/test_gfn.py) include four-point energy derivatives,
  a density-direction derivative of the spin-dependent functional,
  translation and rotation of a charged molecule, analytic one-electron
  limits, an independent bromine halogen-bond check and CPU/CUDA
  comparisons. Convergence to a stationary point does not identify
  the physical ground state of a transition-metal complex.

```bash
python -m benchmarks.gfn_fod --run "$SCRATCH/new-fod" --orca "$ORCA_PATH" --workers 4
python -m benchmarks.gfn_fod --extract "$SCRATCH/new-fod" --output /tmp/thermal.json
python -m pytest -q tests/test_gfn.py tests/test_gfn_parameters.py tests/test_xtb.py
```

The first two commands use a fresh directory for the run and verify
the original input, version, termination, convergence, coordinates,
energy, gradient and population totals during extraction.
