# Direct RI-RPA and σ-functionals in equilibrium solution

This extension of [RI-RPA](M3_RPA.md) uses a converged RHF, UHF, RKS or
UKS reference in a linear reaction field. PySCF and GPU4PySCF PCM support
C-PCM, COSMO, IEF-PCM and SS(V)PE. Their SMD implementation supplies both
the electrostatic model and the cavity, dispersion and solvent structure
energy (CDS). The same [reference field](M3_SOLVENT_CORR.md) is available
for DF-MP2 and double hybrids.

```python
from pyscf import gto, dft
from electrolites.rpa import RPA

mol = gto.M(atom="O 0 0 .05; H 0 -.757 .587; H .1 .79 .55", basis="def2-svp")
mf = dft.RKS(mol, xc="pbe")
mf.grids.level, mf.small_rho_cutoff = 3, 0.
# For a device calculation use mf = mf.to_gpu() before attaching SMD.
mf = mf.SMD()
mf.with_solvent.solvent = "water"
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
mp = RPA(mf, auxbasis="def2-svp-ri", sigma="PBE_S1", nw=50, x0=2.5).run()
print(mp.e_hf, mp.e_corr, mp.e_tot, mp.dip_moment())
g = mp.gradient(grid_response=True)
dm = mp.make_rdm1(relaxed=True)
```

Omit `sigma` for dRPA. An HF calculation can start with
`scf.RHF(mol).PCM().run()`. Converge the parent SCF after changing its
geometry, solvent or dielectric. Then call `mp.reset()` to bind a new
field to that parent, or construct a new solver. The response and
explicit gradients work on private solvent caches. A frozen field, a
nonconverged parent, PySCF's solvent-bypassing `HF1e` shortcut and
open-shell restricted references are refused.

## Energy and response

Let $D$ be the spin-summed equilibrium determinant density, $G(D)$ its
polarization energy plus any CDS term, $V$ the first density derivative
and $B$ the linear part of $V$. For these models $G$ is at most quadratic
in the density. Using the frequency integral and bare Coulomb matrix of
[ORCA 7, section 3.9](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/rpa.html)
and an equilibrium field as in the
[solvation chapter](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
gives

$$
E=E_{\rm HF}^{\rm vac}(D)+G(D)+E_c^{\rm RI}(C,\epsilon).
$$

The orbital coefficients $C$ and energies $\epsilon$ come from the
solvated SCF, including for a KS reference. This procedure leaves the
correlation kernel unscreened and keeps the field at $D$. It does not
iterate the field against a correlated density. The exchange choice
`exx` affects the HF evaluation as it does in vacuum.

The equivalent reference uses $h+V(D)$ and a scalar correction
$G(D)-\mathrm{Tr}[D V(D)]$. Together these give $G$ exactly once.
The coupled orbital equations also include $B[\delta D]$ in both spin
blocks. A pure spin perturbation has no charge response. The relaxed
density is a solute AO density. The dipole is the negative derivative
of the total energy for a field coupled to the solute charges, in
atomic units. There is no extra classical dipole from the surface charges.

Let $P$ denote the relaxed correction to $D$, including the change
from KS to exact exchange. The explicit solvent derivative left after
the electronic response is

$$
G^{(x)}(D)+\mathrm{Tr}[P V^{(x)}(D)]
=G^{(x)}(D)+\tfrac12[G^{(x)}(D+P)-G^{(x)}(D-P)] .
$$

The equality follows by expanding the quadratic at fixed AO densities.
There is no step size. The density-independent CDS derivative cancels
from the difference. We add it once to the electrostatic derivative,
because the PySCF 2.13 and GPU4PySCF 1.8.1 lower-level SMD gradient
routines include different terms. Cavity motion is always included.
`grid_response=True` additionally differentiates the KS quadrature,
including [supported device grids](M3_RPA_GRID.md).

## Independent displacement and field tests

[Native checks](../benchmarks/rpa_pcm_derivatives.py) use distorted
H₂O and NH₂, 6-31G with def2-SVP/C, a normalized direction containing
all nine coordinates, and a field along $(1,2,-3)/\sqrt{14}$. Each
energy has independently converged orbitals and a rebuilt cavity.
Central differences at $h$ and $2h$ are combined to fourth order,
using $h=0.001$ bohr and $0.0005$ a.u. for the two perturbations.
Cases span all four PCM choices, water and acetonitrile SMD, exact
and fitted SCF, frozen cores, both spins, PBE, PBE0, TPSS, CAM-B3LYP,
three exchange evaluations, dRPA and four σ sets.

| Comparison | Largest absolute differences in this run |
|---|---|
| Ten CPU references vs their own energies | 3.5e−8 Eh/bohr and 1.2e−8 a.u. in dipole |
| Ten A100 references vs their own energies | 3.0e−8 Eh/bohr and 1.0e−8 a.u. in dipole |
| Independent CPU and A100 solutions | 3.1e−10 Eh, 2.2e−9 per density entry, 3.8e−9 a.u. in dipole and 3.0e−10 Eh/bohr |
| A100 translation sum over all atoms | 1.4e−14 Eh/bohr in the cross-backend tests |

For RKS PBE_S1/COSMO the device directional error falls from
1.55e−6 to 1.47e−9 Eh/bohr with the KS grid derivative. For UKS
PBE_W1/SMD in acetonitrile it falls from 7.68e−7 to 4.9e−10.
The benchmark uses full Fock builds for tight independent SCFs.
Triplet response, nonequilibrium polarization, solvent screening of
the frequency kernel and thermal solvent observables are outside
this calculation.

## ORCA 7.0.0 controls

[Thirty references](../benchmarks/data/rpa_pcm_orca7.json) use
def2-SVP and def2-SVP/C, all electrons, NORI for the reference,
DefGrid3 and `Z_Tol 1e-9`. Each is a center with a density and an
analytic gradient. The cases comprise two HF parents, three KS
parents and five σ calculations in vacuum, C-PCM and SMD(water).
The table gives the largest absolute component differences with a
99 × 590 unpruned KS grid per atom.

| Parent and energy | Cases | Total energy, Eh | Dipole, a.u. | Gradient, Eh/bohr |
|---|---:|---:|---:|---:|
| RHF/UHF dRPA | 6 | 4.2e−9 | 2.0e−8 | 1.1e−8 |
| PBE or PBE0 dRPA | 9 | 6.9e−9 | 2.7e−6 | 6.6e−7 |
| PBE_S1, PBE0_S2, PBE_W1, TPSS_W1 | 15 | 2.1e−7 | 8.3e−6 | 1.3e−5 |

The [replay](../benchmarks/rpa_pcm.py) isolates the model conventions.
The benchmark constructs ORCA's ISWIG surfaces, treating the charges
as Gaussians in the surface interaction and points in the solute
potential. Both parts are differentiated separately. C-PCM uses
1.2 times modified Bondi radii with $\epsilon=78.3553$. In the
SMD(water) controls, H, O and N use 1.20, 1.52 and 1.89 Å, respectively.
H and O use 110 directions with exponent factor 4.901 and N uses 194
with 4.903. Here $\epsilon=78.355$. The benchmark adds CDS and its
derivative once to that C-PCM calculation. ORCA's printed RPA total
omits CDS while its final energy and gradient include it. The files
are checked for this relation. The point counts agree, areas differ
by at most 1.7e−6 bohr² and CDS gradients by at most 1.6e−9 Eh/bohr.
These settings only reconstruct the two test molecules. The native
SMD interface uses its backend's own electrostatic model.


## SCF and response grids

For PBE and TPSS_W1 water we generated a further 89 ORCA inputs per
functional. [PBE data](../benchmarks/data/rpa_pcm_grid_pbe_orca7.json)
and [TPSS_W1 data](../benchmarks/data/rpa_pcm_grid_orca7.json) contain
nine new centers and 80 displaced energies each. The three DefGrid3
centers per functional come from the primary archive. The four
settings used in `%method` are

| Label | Change to DefGrid3 |
|---|---|
| default | None |
| scf | `AngularGrid 7`, `IntAcc 8`, `GridPruning 0`, `HGridReduced false` |
| response | `Z_GridXC 7`, `Z_IntAccXC 8` |
| both | Both rows above |

Changing only the response grid leaves each printed energy unchanged.
We compare each ORCA analytic dipole to the negative derivative of
ORCA's own energy at the corresponding SCF grid. The displacement
directions are the z coordinates of O and the first H atom. The table
shows signed analytic minus fourth-order differences using the same
steps as the native calculations. Dipoles are in a.u. and gradients
in Eh/bohr.

| Water | Field | μz default | μz response | μz both | H₁z default | H₁z both |
|---|---|---:|---:|---:|---:|---:|
| PBE | vacuum | 1.64e−6 | −6.66e−9 | −4.99e−10 | 3.42e−7 | −5.70e−9 |
| PBE | C-PCM | 1.81e−6 | −2.67e−9 | 2.30e−8 | 3.38e−7 | 2.35e−9 |
| PBE | SMD | 1.91e−6 | 1.84e−9 | 9.88e−10 | 3.47e−7 | −1.09e−8 |
| TPSS_W1 | vacuum | 9.51e−6 | −3.13e−8 | −6.98e−9 | −1.22e−5 | −2.34e−8 |
| TPSS_W1 | C-PCM | 9.82e−6 | −4.15e−8 | −1.63e−8 | −1.40e−5 | −3.81e−9 |
| TPSS_W1 | SMD | 1.00e−5 | −4.27e−8 | 3.03e−8 | −1.48e−5 | 8.44e−9 |

A second comparison uses Electrolites on a 140 × 974 unpruned grid.
For the six centers with both ORCA grids tightened, the largest
differences are 9.8e−9 Eh, 4.1e−8 a.u. and 8.3e−8 Eh/bohr over the
full vectors. For TPSS_W1/SMD, the maximum gradient difference is
1.26e−5 with the response setting alone, 7.01e−7 with only the SCF
setting and 8.22e−8 with both. In particular, refining response
alone need not improve the gradient. The controls show grid
sensitivity for these inputs. They give no reason to change the
continuum derivative or infer a general defect in ORCA.

**SMD step check.** A coarse O displacement can obscure the effect.
For TPSS_W1/SMD the Electrolites analytic O gradient minus the energy
derivative is −1.818e−7 at 0.001 bohr. CDS alone gives −1.821e−7.
At 0.00025 bohr these differences are −5.52e−9 and −1.08e−9.
The isolated CDS error falls further to −2.63e−11 at 0.0001 bohr.
For the same ORCA input with both grids tightened, the total
differences are −1.95e−7 and −6.55e−8 at the first two steps.
A finite displacement test of the total energy therefore needs an
independent check of CDS and of the step size.

## Reproduction

Run the host tests and the guarded GPU suite in separate processes.
The first two replay commands need no ORCA executable. The
[grid driver](../benchmarks/rpa_pcm_grid.py) prints ORCA's own
finite differences by default. `--replay` calculates independent
Electrolites values. `--fd` adds the displaced wave functions.

```bash
python -m pytest -q tests/test_rpa_pcm.py
python -m pytest -q tests/test_rpa_pcm_gpu.py tests/test_rpa_grid_gpu.py
python -m benchmarks.rpa_pcm --replay
python -m benchmarks.rpa_pcm_grid
python -m benchmarks.rpa_pcm_derivatives
python -m benchmarks.rpa_pcm_derivatives --gpu
for xc in "water PBE" "water TPSS_W1"; do
    python -m benchmarks.rpa_pcm_grid --case "$xc"
    for model in vac cpcm smd; do
        python -m benchmarks.rpa_pcm_grid --case "$xc" --replay "$model" --grid 140 974 --fd
    done
done
```

To regenerate the ORCA controls, specify the absolute executable in
`ORCA` and write each family to its own scratch directory. The
collectors verify the version, echoed input, completion and
energy consistency. They only archive numerical quantities.

```bash
set -e
work=$(mktemp -d "$SCRATCH/rpa-pcm.XXXXXXXX")
python -m benchmarks.rpa_pcm --write "$work/base"
python -m benchmarks.rpa_pcm_grid --case "water PBE" --write "$work/pbe"
python -m benchmarks.rpa_pcm_grid --case "water TPSS_W1" --write "$work/tpss"
for job in "$work"/*/*; do
    (cd "$job" && "$ORCA" calc.inp > calc.out 2>&1)
done
python -m benchmarks.rpa_pcm --collect "$work/base" > "$work/centers.json"
python -m benchmarks.rpa_pcm_grid --case "water PBE" --collect "$work/pbe" > "$work/pbe.json"
python -m benchmarks.rpa_pcm_grid --case "water TPSS_W1" --collect "$work/tpss" > "$work/tpss.json"
```
