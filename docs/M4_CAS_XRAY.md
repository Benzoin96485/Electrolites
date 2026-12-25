# M4 Core-level spectra from CASCI and RASCI manifolds (H15)

`electrolites.cas_xray` computes absorption (XAS), emission (XES) and
resonant inelastic scattering (RIXS) with core orbitals in the active
space. Valence and core-hole states of several multiplicities use the same
orbitals and the same Hamiltonian. The occupation limits come from the
[ORMAS solver](M4_ORMAS.md). SOC mixing, thermal populations, core-hole
widths and the Kramers-Heisenberg map are those of the
[ROCIS SOC](M3_ROCIS_SOC.md) and [ROCIS RIXS](M3_ROCIS_RIXS.md) modules.

## Use

```python
import numpy as np
from pyscf import gto, mcscf, scf
from electrolites import cas_xray

mol = gto.M(atom='Ti 0 0 0; O 0 0 2.05; H .1 .76 2.63; H -.1 -.79 2.61',
            charge=3, spin=1, basis='def2-svp', verbose=0)
mf = scf.ROHF(mol).run()
mc = mcscf.CASSCF(mf, 5, 1)               # valence orbitals, five doublets
mc = mc.state_average_([.2]*5).run()

# 2p = columns 3-5 and 3d = columns 14-18 of mc.mo_coeff, one 3d electron
m = cas_xray.states(mf, core=(3, 4, 5), valence=range(14, 19), nelec=1,
                    roots={.5: None, 1.5: None}, mo_coeff=mc.mo_coeff)
r = cas_xray.couple(m, temperature=300., initial=2)
grid = np.linspace(460., 480., 400)
xas = cas_xray.spectrum(r, grid, fwhm_ev=.5)
rixs = cas_xray.rixs(r, grid, np.linspace(-1., 8., 200), fwhm_ev=.3)
```

Inspect the orbitals before you choose the columns. For emission after core
ionization take the core and all donor orbitals into the active space and
remove one electron:

```python
m = cas_xray.states(mf, core=0, valence=(1, 2, 3, 4, 5), nelec=7,
                    roots={0.: None, 1.: None}, ionized=True)   # NH2, N 1s
xes = cas_xray.emission(cas_xray.couple(m))
y = cas_xray.spectrum(xes, np.linspace(370., 430., 400), fwhm_ev=1.)
```

- `states` returns a `Manifold` with the spin-free roots. `nelec` counts the
  electrons in the valence orbitals when the core is full. `donor` names a
  second core shell, such as 2p for 1s2p RIXS or Kα emission.
- `roots` maps each spin $S$ to `None` (all states) or to the numbers of
  (valence, core-hole[, donor-hole]) states. A number that splits a
  degenerate level raises an error in the dense solver.
- `couple` mixes the states by SOC. The result has the keys of
  `rocis_soc.analyze`. `soc_scale=0` gives the spin-free spectra.
- `rocis_soc.group_lines`, `rocis_rixs.core_widths` and the width options of
  `rocis_rixs.spectrum` accept the result. First-row K edges have no
  tabulated natural width, so give `gamma_ev`.
- Compare spectra with the energies as they are. No shift is applied.

## Method

**Configuration space.** The active orbitals are ordered core, donor,
valence. With $n_c$ and $n_d$ core and donor orbitals and $h_c$, $h_d$ holes
in them, three spaces are available:

| `space` | Determinants | Notes |
|---|---|---|
| `'cvs'` (default) | $(h_c,h_d)$ = (0,0), (1,0) and (0,1), solved separately | the Hamiltonian elements between hole classes are left out |
| `'ras'` | $h_c+h_d\le 1$ in one matrix | the RASCI model of the ORCA manual |
| `'cas'` | complete active space | roots with two or more holes are dropped |

Up to `dense_limit` determinants (6000), the CI matrix is formed in a basis
of $\hat S^2$ eigenvectors at $M=S$ and diagonalized completely. This gives
the core-hole states in the interior of the spectrum directly and with pure
spin. Larger `'cvs'` blocks use the Davidson solver of `ormas` for the
requested number of roots.

**State interaction.** With $|IM\rangle$ the spin components of root $I$,

$$ H_{IM,JM'} = \delta_{IJ}\delta_{MM'}(E_I+\Delta_I) +
   \langle IM| i\sum_{k,pq} z^k_{pq}\hat s^k_{pq} |JM'\rangle $$

where $z$ is the SOMF operator and $\Delta_I$ an optional shift. The
couplings follow from $M=S$ transition densities and Clebsch-Gordan factors,
as in [QDPT](M2_CAS_QDPT.md). They include the elements between core and
valence orbitals. The mean-field density is the average of the valence
states (`density='valence'`) or of all states (`'all'`, as in ORCA), with
equal weights for each spin and each root of a spin.

**Spectra.** For initial levels $i$ with Boltzmann weights $p_i$ and
length-gauge dipoles $D$,

$$ f_{if}=\tfrac23 (E_f-E_i)\,p_i\,|\langle f|D|i\rangle|^2 . $$

The lines go to all levels above the initial set, so that d-d transitions
are in the list as well. In emission each core-hole level $v$ with weight
$p_v$ goes to all lower levels without a core hole. The weights are equal by
default. They can be thermal or given by the user, for example from
ionization probabilities. `rate` is the Einstein coefficient
$2\alpha^3 (E_v-E_f)^2 f$ in atomic units. RIXS uses the same levels and
dipoles $\langle f|D|v\rangle\langle v|D|i\rangle$ in the map of
[ROCIS RIXS](M3_ROCIS_RIXS.md#intensity-convention), including its
orientation average.

**NEVPT2.** `pt2='sc-nevpt2'` adds the state-specific strongly contracted
correction of every root to its diagonal energy. All electrons are
correlated and the common active space is kept. The method assumes an
eigenstate of the complete active space. This holds for `space='cas'`. For
the other spaces `cas_residual` gives $\|(H-E)c\|$ in the complete space.
The shifts are averaged over degenerate spin-free levels, because the
strongly contracted energy depends on the choice of degenerate vectors.

## Validation

`tests/test_cas_xray.py`:

| Check | Largest difference |
|---|---|
| PH₂ 2p, 6-31G, all doublets and quartets, three spaces, against PySCF full-CI matrices with explicit occupation filters | below 1e-9 Eh |
| line strengths from PySCF transition densities | below 1e-7 a.u. |
| SOC matrix and levels against `qdpt.state_interaction` | below 1e-11 and 1e-10 Eh |
| SOC blocks against explicit lowering of $M$ | below 1e-6 cm⁻¹ |
| spin-free sum rule $\sum_f\lvert\langle f\lvert D\rvert 0\rangle\rvert^2=\sum_{cvw} r_{cv}\cdot r_{cw}(2\delta_{vw}-\gamma_{vw})$ | below 1e-12 a.u. |
| Cu²⁺ 2p⁶3d⁹→2p⁵3d¹⁰: strengths (3/2→1/2):(3/2→3/2):(5/2→3/2) = 5:1:9 | below 1e-7 |
| the same: L₃:L₂ = 2 without 3d SOC, no L₂ from the j=5/2 ground level | below 1e-10, 1e-12 |
| 2p and 3d splittings against the one-electron SOMF matrix | below 1e-9 Eh |
| random rotations of degenerate roots, XAS and RIXS | below 1e-8 of the peak |
| RIXS against an explicit path sum with the absorption dipoles | below 1e-10 of the peak |
| rotated molecule and shifted origin, XAS and RIXS | below 1e-6 of the peak |
| emission of NH₂⁺ against PySCF transition densities | below 1e-8 |

With SOC the absorption sum rule for the core-hole levels holds only
approximately (0.1% for PH₂), since SOC mixes a small core-hole component
into the initial level.

Effect of the configuration space with ROHF orbitals (exact SOMF, 300 K,
0.5 eV Gaussian width, absolute energies, difference to `'cas'`):

| System | Space | First edge level / eV | Integrated absolute difference / area |
|---|---|---:|---:|
| Ti(H₂O)³⁺ 2p, def2-SVP | `cvs` / `ras` | -0.004 / -0.004 | 0.005 / 0.005 |
| NH₂ 1s, cc-pVDZ | `cvs` / `ras` | 0.026 / 0.026 | 0.026 / 0.014 |

### ORCA 7.0.0

`benchmarks/cas_xray.py` replays stored ORCA results at ORCA's ROHF orbitals
(`MaxIter 1`, `refs RAS(...)`, `SOCFlags 1,4,3,0`, `SOCMaxCenter 4`). Here
`space='ras'`, `density='all'`, `method='exact'`.

@@TABLE@@

