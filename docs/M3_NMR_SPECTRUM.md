# NMR spectra

`electrolites.nmr_spectrum` turns shieldings and spin-spin couplings into a spectrum of
one isotope (roadmap I05). It handles strong coupling, equivalent nuclei, a
reference compound and line shapes.

```python
from pyscf import gto, scf
from electrolites import nmr
from electrolites.nmr_spectrum import simulate

mol = gto.M(atom="C 0 0 0; C 1.5 0 0; O 2.15 1.02 0; H 1.95 -1.01 0; "
                 "H -.37 -.52 .88; H -.37 -.52 -.88; H -.36 1.02 .05", basis="6-31g")
mf = scf.RHF(mol).run(conv_tol=1e-11, conv_tol_grad=1e-7)
sigma = nmr.shielding(mf)["isotropic"]
h = [3, 4, 5, 6]
j = nmr.spin_spin(mf, [(a, b) for a in h for b in h if a < b])

s = simulate([mol.atom_pure_symbol(i) for i in range(mol.natm)], sigma,
             dict(zip(j["pairs"], j["J_iso"]["total"])), "H",
             reference=31.8,              # shielding of the reference compound
             frequency=400.,              # 1H frequency of the spectrometer in MHz
             equivalent=[(4, 5, 6)])      # zero-based atoms
s.shift, s.intensity                      # lines in ppm, intensities in nuclei
s.weights, s.groups                       # share of each group in every line
x, y = s.curve(width=1., shape="lorentzian")    # width in Hz, or "gaussian"
```

Shieldings and couplings may come from different methods. The total shieldings of
[M3_PNMR.md](M3_PNMR.md) can be used as well.

## Equations

The shift against the reference is $\delta = (\sigma_{\rm ref}-\sigma)/(1-\sigma_{\rm ref})$. The nuclear
spin Hamiltonian in the rotating frame of each isotope is, in Hz,

$$H = \sum_i \nu_X\delta_i I_{iz}
 + \sum_{i<j}^{\rm same} J_{ij}\,\mathbf I_i\cdot\mathbf I_j
 + \sum_{i<j}^{\rm different} J_{ij} I_{iz}I_{jz} ,$$

with $\nu_X = \nu_{\rm H}|g_X/g_{\rm H}|$. Different isotopes keep only the secular term because
their frequencies are far apart. A line at $E_a - E_b$ has the intensity

$$|\langle b|\sum_{i\in X} I_i^-|a\rangle|^2 ,$$

normalized so that the sum is the number of observed nuclei. Shared intensity of
strongly coupled groups can give small negative `weights`. The intensities themselves are never negative.

Atoms in one entry of `equivalent` get the mean shielding and the mean couplings to all
other nuclei. The couplings inside the group then have no effect. The group enters as a sum
of composite spins $F$ with their multiplicities, for example $3/2 + 2\times 1/2$ for a methyl
group. This is exact and keeps the matrices small. Chemically equivalent nuclei with
different couplings (AA'XX') must not be listed; give them equal shieldings instead.

Every set of coupled nuclei is diagonalized completely, one block for each total
$M$ of every isotope. `max_block` limits the block size.

## Options

| Option | Meaning |
|---|---|
| `coupled` | elements whose couplings are visible, e.g. `("H", "F")`. The default is homonuclear only, so ¹³C spectra are decoupled |
| `isotopes` | `{"N": (15, .5, -.56637768)}` replaces the first isotope of PySCF's table |
| `min_coupling` | couplings up to this size are dropped, 0.05 Hz |
| `merge`, `threshold` | joins lines closer than 0.01 Hz and drops intensities below 1e-4 |

## Validation

`tests/test_nmr_spectrum.py`, about 3 s. The reference is a diagonalization of the
complete product space without symmetry or composite spins.

| Check | Result |
|---|---|
| Two spins | closed formulas for positions and intensities |
| Five strongly coupled protons at two fields | 1e-6 of the signal |
| A₃B₂C with equivalent groups and arbitrary couplings inside them | 1e-6 |
| H₂FN₂ with two spins 1, all three isotopes, complete $\mathbf I\cdot\mathbf I$ at large frequency differences | 1e-4 |
| Ethyl group at high field | 1:2:1 and 1:3:3:1 |
| Area and width of the curves | pass |

### ORCA 7.0.0

`benchmarks/nmr_spectrum.py` compares with `orca_nmrspectrum`
([data](../benchmarks/data/nmr_spectrum_orca7.json)). The largest distance of ORCA's lines
from the lines here, in Hz:

| Case | This work | Model of ORCA |
|---|---:|---:|
| Two protons, Δν = J = 20 Hz | 2.96 | < 0.001 |
| Three protons, Δν = 15 to 35 Hz, J = 5 to 12 Hz | 1.78 | 0.004 |
| Acetaldehyde, frozen methyl group, 1 GHz | 13.3 | 0.004 |
| Acetaldehyde, equivalent methyl protons, 1 GHz | 0.10 | |
| Methanol, equivalent methyl protons, 1 GHz | 0.006 | |

ORCA prints 0.01 Hz in these runs. The differences come from three properties of
ORCA, which the model in the benchmark reproduces:

1. **Flip-flop term.** ORCA's lines are those of $J(I_zI_z + \tfrac12(I_xI_x+I_yI_y))$. For two spins the
   exact separation is $\sqrt{\Delta\nu^2+J^2} = 28.28$ Hz. ORCA gives $\sqrt{\Delta\nu^2+J^2/4} = 22.36$ Hz.
   Second-order shifts are therefore a quarter of their value.
2. **Intensities.** ORCA counts transitions. The two-spin lines have equal
   intensity, and the roof effect is missing. The exact intensities are 0.15, 0.85, 0.85 and 0.15. For groups the
   ratio is not that of the nuclei: CH₃ and OH of methanol give 18 : 8.
3. **Clusters.** Each nucleus is treated with its direct partners only, and couplings below about 1 Hz are
   dropped. Lines up to about 0.9 Hz apart were merged with `NMRCoal = 0.001`.

First-order spectra agree. ORCA also uses $\delta = \sigma_{\rm ref}-\sigma$. The difference is
0.02 % for ¹³C, which is 0.03 ppm at 150 ppm. The atom numbers in `NMREquiv` start from zero.

## Limits

- No natural-abundance satellites, relaxation, exchange rates or quadrupolar broadening.
- All spins of a cluster are treated exactly. More than about 14 inequivalent protons in one
  cluster need a larger `min_coupling` or groups.
- No vibrational or conformational average.

## Sources

- Levitt, *Spin Dynamics*, 2nd ed., Wiley 2008, for the spin Hamiltonian and two-spin spectra.
- Definition of the shift scale: IUPAC, [10.1351/pac200173111795](https://doi.org/10.1351/pac200173111795).
- ORCA 7.0 manual, section 5.22.4.
