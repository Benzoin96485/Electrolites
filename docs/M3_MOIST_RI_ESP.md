# MOIST potentials from a Coulomb density fit

[MOIST](M3_MOIST.md) accepts a full-density fit for energies, response
to a density perturbation and first nuclear derivatives. A separate
`moist_ri.orca_report` driver replays the incremental calculation found
in the ORCA 7.0.0 controls. The two compute different quantities.

## Choosing an interface

For geometry optimization, use the variational full-density fit.

```python
from pyscf import gto, scf
from electrolites import moist, moist_ri

mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46', basis='def2-svp')
gas = scf.RHF(mol).density_fit(auxbasis='def2-universal-jfit', only_dfj=True)
gas.conv_tol, gas.conv_tol_grad, gas.max_cycle = 1.e-13, 1.e-9, 250
gas.kernel()
cfg = dict(method='CPCM', eps=78.355, cavity='DROP', scheme='ORCA7',
           lebedev_order=17, wleb_prune=2)
wet = moist.attach(gas, esp='ri', **cfg)
wet.kernel()
grad = wet.nuc_grad_method().kernel()  # hartree/bohr
```

For a seeded ORCA comparison, supply the real symmetric starting AO
density in the same AO order and basis as `gas`. An unrestricted
reference needs two spin blocks. In the example this is the optimized
gas density. The comparison archive reads the occupied orbitals that
ORCA used, including any differences in the vacuum solution.

```python
report = moist_ri.orca_report(gas, gas.make_rdm1(), reset_frequency=100, **cfg)
print(report['energy'], report['medium'], report['reported_gradient'])
print(report['updates'], report['rebuilds'], report['linear_correction'])
```

The report includes final and last reference densities (the latter
spin-summed), the medium Fock contribution, surface coordinates and
areas, potential, energy weights and apparent charges. All quantities
are in atomic units. `gradient=False` skips the gradient. The reported
gradient is a diagnostic for this comparison and can disagree with a
finite difference of the reported energies. Keep it out of optimizers.

`reset_frequency` is a positive integer, default 20. The initial
potential and Fock evaluation counts as update 1. Rebuilds occur on
updates $1,1+r,1+2r,\ldots$ for frequency $r$. A frequency of 1
recovers exact point integrals. Set $r$ above the number of updates
to retain one reference. The count includes SCF final orbital checks.
If an exact rebuild invalidates convergence on such a check, the
calculation resumes within the original cycle limit. A changed
reference restarts the built-in DIIS history for $r>1$. Intermediate
rebuild densities depend on the SCF trajectory. Matching the frequency
alone does not ensure identical energies across two solvers.

## Scope

* Apply `density_fit(auxbasis=..., only_dfj=True)` before `moist.attach`.
  This fits the Coulomb part of the gas calculation and evaluates
  exchange directly. The potential uses the same auxiliary functions.
  Standalone `moist.Continuum(mol, esp='ri', ri_auxbasis=..., **cfg)`
  accepts the basis explicitly. The Coulomb metric must be positive
  definite. The incremental protocol requires direct SCF on PySCF.
* Restricted closed shells and unrestricted references support C-PCM,
  COSMO, IEF-PCM, SS(V)PE and LPB on fixed-radius DROP, iSwiG or SwiG.
  `esp='ri'` sets the solute coupling to point charges. The surface
  interaction operators retain their usual Gaussian widths. A pV load
  can be applied to the variational model. GOSTSHYP, a density-following
  surface, DRACO, models requiring normal fields, Hessians and the
  specialized MOIST field-response drivers are outside this option.
* The two fit factors are stored in memory even with
  [matrix-free boundary equations](M3_MOIST_KRYLOV.md). The leading
  storage is $n_\mathrm{aux}(n_\mathrm{pair}+n_\mathrm{point})$
  doubles plus the metric and work arrays. The code checks the in-core
  fit estimate against the solvent's `max_memory`. Gradient integrals
  are blocked over auxiliary shells and surface points.
* On a GPU the whitened factors and repeated contractions reside on
  the device. Factor construction and explicit derivatives of the
  fitted point potential use host integrals. For a separate gas SCF
  on GPU4PySCF 1.8.1, call `electrolites.patch('fastdfj')` before the
  gas calculation. Attachment to a GPU RI-J reference enables this
  repair. The [RI-J driver](README_fastdfj.md) alone leaves the
  underlying full-DF gradient unchanged. MOIST locally combines the
  fitted Coulomb derivative with the four-center exchange derivative,
  also for the exact point control on an RI-J reference.

## Full-density fit

Let $B_{ijP}=(ij|P)$, $M_{PQ}=(P|Q)$ and $G_{Pg}=(P|g)$, where $g$
denotes a unit point charge. Define $b_P=\sum_{ij}D_{ij}B_{ijP}$
using the total density and $M=LL^\mathsf{T}$. The stored factors
are $BL^{-\mathsf{T}}$ in packed AO pairs and $L^{-1}G$. Both off-diagonal
density entries enter each packed element.

$$
\rho=M^{-1}b,\quad v=v_\mathrm{nuc}-G^\mathsf{T}\rho,\qquad
q=\tfrac12(K+K^\mathsf{T})v,\quad
E_\mathrm{pol}=\tfrac12 v^\mathsf{T}q .
$$

$K$ maps the total solute potential to apparent charges. $q$ contains
the energy weights and can differ from $Kv$. The medium Fock matrix is
$F_\mathrm{fit}(q)=-B M^{-1}Gq$. The same pair of maps acts on density
perturbations without the nuclear contribution.

With $D$ and $q$ fixed and $\eta=M^{-1}Gq$, differentiation of the
electronic potential gives

$$
q^\mathsf{T}\,\mathrm d v_\mathrm{el}
=-\eta^\mathsf{T}\,\mathrm d b
+\eta^\mathsf{T}(\mathrm d M)\rho
-\rho^\mathsf{T}(\mathrm d G)q .
$$

The first term moves both AO centers and the auxiliary center. The
second moves both metric centers. The last moves the auxiliary basis
and the grid. Its point derivative passes through the usual surface
adjoint together with derivatives of the nuclear potential and
boundary operators.

The fit follows [Williams-Young et al., section II.B, Eqs. 7–12](https://escholarship.org/content/qt5h87r4f5/qt5h87r4f5_noSplash_022505f57fb5727e1b39d93be160460d.pdf?t=s2b5kr#page=6).
The auxiliary-center terms can be checked against
[PySCF's Coulomb gradient](https://pyscf.org/_modules/pyscf/df/grad/rhf.html#get_j).


## Incremental protocol

The [ORCA 7 manual, section 2.14, printed p. 198](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
describes `ESP ri`, its RI-J basis and its model restrictions. The
following update and final-gradient conventions are inferred from
controlled ORCA 7.0.0 runs. They are specific to the tested protocol.

At a rebuild $D_0$, evaluate exact point integrals for $v_0$,
$q_0=K_\mathrm{sym}v_0$ and $F_0=F_\mathrm{exact}(q_0)$. Write
$V_\mathrm{fit}$ for the linear electronic potential map. Between
rebuilds the equations are

$$
v=v_0+V_\mathrm{fit}(D-D_0),\quad q=K_\mathrm{sym}v,\quad
F=F_0+F_\mathrm{fit}(q-q_0).
$$

The reported polarization energy is $v^\mathsf{T}q/2$. At a fixed
reference its density derivative differs from the Fock contribution by
$F_0-F_\mathrm{fit}(q_0)$. The report exposes
$(F_0-F_\mathrm{fit}(q_0)):(D-D_0)$ as `linear_correction`. Adding that
linear term restores the Fock derivative at a fixed reference. It is
excluded from the native energy and does not account for reference
changes when nuclei move.

The gradient control retains the final orbitals and orbital energies
for the energy-weighted density. It rebuilds the explicit solvent
gradient with exact point integrals at the converged density. Water
with one initial reference (110 points per sphere, pruning level 2)
gives the following distinctions.

| Check at the native final density | Maximum absolute error |
|---|---:|
| Point potential with the incremental update | 5.43e−10 |
| Point potential from a full-density fit | 3.30e−3 |
| Point potential rebuilt exactly | 1.68e−4 |
| Occupied–virtual Fock block with the incremental update | 1.26e−9 |
| Same block with the entire surface weight fitted | 4.22e−4 |
| Same block with exact AO integrals for the current weight | 5.70e−5 |
| Gradient using the rebuilt exact field and native orbitals | 8.10e−11 |
| Gradient with the incremental field inserted in the exact derivative | 4.22e−6 |

The archived AO test independently checks these assignments by a Fock
commutator and re-diagonalization. On the same water geometry the
variational full fit gives −75.9712780325 Eh, the single-reference
report −75.9709997475 Eh and the exact reset −75.9709924917 Eh.
The report's linear term is +6.023e−6 Eh.

## ORCA 7 controls

[Native records](../benchmarks/data/moist_ri_orca7.json) cover RHF
water in five dielectric models, UHF NH₂ in C-PCM, two water iSwiG
variants and `FASTMOIST` plus `VERYFASTMOIST`. All use def2-SVP,
def2/J, RIJONX, tight thresholds and the same vacuum guess for the
three calculations at each geometry. `MOREAD` consumes an identical
copy of the vacuum GBW file. The two presets choose RI automatically
in both RI controls. Their exact controls specify `ESP exact`.

| Mode | ESP | DirectResetFreq | Purpose |
|---|---|---:|---|
| `exact` | exact | 100 | Direct point coupling |
| `reset` | ri | 1 | Exact rebuild at every step |
| `increment` | ri | 100 | One reference for the entire calculation |

There are 56 jobs. Each of ten centers and four independent water
displacements has one vacuum and three solvent calculations. The
reader checks the input echo, auxiliary basis, reset frequency,
starting file, SCF convergence and native surface columns. For the
centers it also tests orbital orthogonality and electron counts
before constructing the AO densities. Regeneration requires ORCA
and its `orca_2mkl` utility. The packaged replay needs neither.

```sh
python -m benchmarks.moist_ri_orca --folder /scratch/new-esp --orca /path/to/orca --data /scratch/ri.json --workers 2
python -m benchmarks.moist_ri_orca --folder /scratch/new-esp --data /scratch/reread.json
python -m benchmarks.moist_ri_orca
python -m benchmarks.moist_ri_orca --gpu --select cpcm nh2 --modes increment reset
python -m pytest -q tests/test_moist_ri.py tests/test_moist_ri_orca.py
python -m pytest -q tests/test_moist_ri_gpu.py
```

Across 30 CPU comparisons the maximum absolute deviations are
9.69e−11 Eh in total energy, 6.98e−12 Eh in medium energy,
4.11e−10 Eh/bohr in the reported gradient and 1.09e−9 in the density.
One-to-one matching by Cartesian distance covers all 6,819 surface
rows. The six iSwiG cases explicitly select the [native switch
cutoff](M3_MOIST_ISWIG.md) of 1e−10. This restores three points per
table of area at most 2e−9 bohr². The largest potential,
energy weight and separate apparent charge differences are 7.08e−10,
5.17e−10 and 5.00e−10.

For the water C-PCM directional derivative, the independent vacuum seed
is recomputed at offsets ±0.002 and ±0.004 bohr. A fourth-order central
difference of the native energies agrees with the native projected
gradient to 8.92e−10 Eh/bohr for `exact` and 5.61e−10 for `reset`.
The `increment` difference is 9.48e−6 Eh/bohr. Reoptimized full-fit
tests separately cover RHF, UHF, PBE0 RKS and UKS with grid response,
and the pV combination. At steps of 0.0002 and 0.0001 bohr these five
directional derivatives differ from central differences by at most
4.69e−9 Eh/bohr. The maximum absolute sum over atoms is
9.41e−15 Eh/bohr. Geometry scanners and `gsolv` retain separate
auxiliary basis objects for each geometry. Other checks use a direct unpacked AO map,
nonsymmetric perturbations, auxiliary-shell blocking, Cartesian basis
functions, surface motion and translation invariance.

The same 30 comparisons on an A100 reproduce the native totals within
9.93e−11 Eh, medium energies within 9.26e−12 Eh and reported gradients
within 7.46e−10 Eh/bohr. The largest deviations in the AO density,
point potential, energy weight and separate apparent charge are
2.37e−9, 1.07e−9, 5.59e−10 and 5.02e−10. Single-reference runs used
19–34 potential updates and all rebuilt only on update 1.
