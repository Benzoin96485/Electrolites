# Scalar ECPs in sTDA and sTD-DFT

Use spherical molecular AOs and a conventional RHF, UHF, RKS or UKS
reference. The scalar ECP defines the valence orbitals and occupations.
[Hardness](M6_STDA.md#hardness) uses the actual element. In particular a
60-electron core on Pb leaves 22 explicit electrons on the neutral atom,
but Pb keeps its own on-site repulsion. Spin–orbit potentials, periodic
pseudopotentials, ghosts, MM charges and X2C are outside this model.

```python
from pyscf import dft, gto
from electrolites import stda, stda_grad

mol = gto.M(atom='I 0 0 0; O .13 0 1.91; H .85 .31 2.32',
            basis='def2-svp', ecp={'I': 'def2-svp'}, verbose=0)
mf = dft.RKS(mol, xc='pbe0')
mf.grids.level = 5
mf.small_rho_cutoff = 0.
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
opts = dict(ethresh=12., pthresh=1.e-4, mo_window=28.8, tda=False)
s = stda.analyze(mf, multipoles=False, **opts)
print(s['ecp_core_electrons'], s['energy_ev'], s['f_length'])
print(stda_grad.analyze(mf, state=1, **opts)['gradient'])
```

`velocity` and `f_velocity` use the canonical momentum operator throughout
the native comparison. The output records `velocity_convention` as
`'canonical'`. These quantities omit the commutator with the nonlocal
potential. To include the [nonlocal current](M3_ECP_CURRENT.md), specify
`ecp_path='center'` or `'straight'`. No core reconstruction or spin–orbit
correction is applied.

## Orbital controls

The [archive](../benchmarks/data/stda_ecp_orca7.npz) contains 50 ORCA
7.0.0 outputs reduced to inputs, SCF energies, exported orbitals,
configuration counts and spectral lines. Each system uses def2-SVP,
NoRI, VeryTightSCF and DefGrid3. There are two models and five positions
of the last nucleus along z (0, ±0.002 and ±0.004 bohr). The test uses
the [observed orbital window](M6_STDA.md#orbital-window) with the printed
thresholds and the unmodified hardness table.

| System | Reference | EThresh (eV) | Roots across both models and five positions |
|---|---|---:|---:|
| HIO | PBE0 | 12 | 100 |
| PbH₂ | HF | 18 | 200 |
| SbH₂ | unrestricted PBE0 doublet | 12 | 180 |
| AgH | PBE0 | 12 | 290 |
| Xe···HF | HF | 18 | 330 |

Every primary and selected count agrees, including the separate spins.
Over 1100 roots the largest energy difference is 1.156e−4 eV. Grouping
consecutive printed lines separated by at most 0.001 eV gives maximum
absolute errors of 2.171e−5 and 1.796e−5 for the length and velocity
oscillator strength sums. The largest individual discrepancy in AgH is
0.05587 in velocity form. The sum is insensitive to rotations within
a degenerate subspace. The benchmark retains both measures.

## Forces

For the [analytic derivative](M6_STDA_GRAD.md), the ECP derivative
contracts with the ground density and the relaxed total density in
separate traces. The remaining terms use the effective charges. A local
CPU grid view matches [the radii used by the energy](M6_ECP_GRID_RESPONSE.md).
GPU grid evaluation uses a private AO cache for the temporary molecular
view. Neither the ECP table nor the original SCF object is replaced.

For HIO and SbH₂ the first root stays isolated and the selections agree
across the five points. Differencing printed excitation energies gives
total gradient discrepancies up to 4.45e−4 Eh/bohr. Recomputing just
the excitations on the native orbitals and using the native SCF energies
reduces this to 6.13e−7 for the two step sizes. This is an orbital replay
check. The printed slopes alone cannot identify a gradient error.

In PbH₂ at −0.004 bohr, 19 configurations are primary instead of 20,
although 48 survive at all five points. In AgH and Xe···HF the screening
distinguishes orbitals separated by less than 1e−9 Eh. Avoid
differentiating through those changes. The independent directional tests
use all singles for these three molecules. HIO and SbH₂ retain screening.
A four-point difference of total and excitation energies with new SCFs
at each point (0.001 bohr, grid level 1) agrees within 4.17e−9 Eh/bohr
in all ten tests. Root separation and pair labels are checked at every
displacement. These are gas-phase controls.

```sh
python -m benchmarks.stda_ecp --replay
python -m benchmarks.stda_ecp
python -m benchmarks.stda_ecp --displace
python -m benchmarks.stda_ecp --gpu hio sbh2
python -m benchmarks.stda_ecp --orca "$ORCA_PATH/orca" --root "$SCRATCH/stda-ecp" --jobs 4 --replay
```
