# NMR spectra

`electrolites.nmr_spectrum` turns shieldings and spin-spin couplings into a spectrum of
one isotope (roadmap I05). It handles strong coupling, equivalent nuclei, a
reference compound and line shapes.
See [nuclear quadrupole resonance](M3_NQR_SPECTRA.md) for solid-state sites
with electric field gradients and RF polarization.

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

## Isotope fractions and satellites

For two isotopes of one element, one magnetic and one spinless, supply the
magnetic fraction in `abundance`. For example, take a proton coupled to
carbon with a specified 1.1% spin-½ fraction. The numbers in this example
are inputs to a model of the splitting.

```python
from electrolites.nmr_spectrum import simulate

s = simulate(["H", "C"], [0., 80.], {(0, 1): 125.},
             coupled=["C"], frequency=500., abundance={"C": .011})
# s.shift       [-.125, 0., .125] ppm
# s.intensity   [.0055, .989, .0055]
```

Site keys are zero-based and override element keys. For example,
`{"C": .011, 2: .9}` assigns site 2 a probability of 0.9 if it is active.
All unspecified active sites have probability one. Couplings must already
be in Hz for the selected isotopes. The simulator keeps chemical shifts
and couplings fixed across substitutions. It assumes independent labels,
a common isotope per active element and a spin-zero alternative.
Partially occupied exchangeable spin sites, isotope shifts and combinations
of two magnetic isotopes of one element would need a different model.

The intensity integral before filtering is the expected number of observed
magnetic nuclei. It therefore changes with the observed isotope fraction.
The calculation merges all configurations before dropping weak lines.
`threshold=0` retains even faint satellites. A species at zero concentration
gives an empty peak list and a zero curve.

## Equations

The shift against the reference is $\delta = (\sigma_{\rm ref}-\sigma)/(1-\sigma_{\rm ref})$. The nuclear
spin Hamiltonian in the rotating frame of each isotope is, in Hz,

$$H = \sum_i \nu_X\delta_i I_{iz}
 + \sum_{i<j}^{\rm same} J_{ij}\,\mathbf I_i\cdot\mathbf I_j
 + \sum_{i<j}^{\rm different} J_{ij} I_{iz}I_{jz} ,$$

with $\nu_X = \nu_{\rm H}|g_X/g_{\rm H}|$. Different isotopes keep only the secular term because
their frequencies are far apart. A line at $E_a - E_b$ has the intensity

$$|\langle b|\sum_{i\in X} I_i^-|a\rangle|^2 ,$$

normalized so that the sum is the number of observed nuclei for a fixed isotopic composition. Shared intensity of
strongly coupled groups can give small negative `weights`. The intensities themselves are never negative.

Atoms in one entry of `equivalent` get the mean shielding and the mean couplings to all
other nuclei. The couplings inside the group then have no effect. The group enters as a sum
of composite spins $F$ with their multiplicities, for example $3/2 + 2\times 1/2$ for a methyl
group. This is exact and keeps the matrices small. Chemically equivalent nuclei with
different couplings (AA'XX') must not be listed; give them equal shieldings instead.

Every set of coupled nuclei is diagonalized completely, one block for each total
$M$ of every isotope. For a group with independent site probabilities, start
with $w(0)=1$. When adding a site of spin $I$ and probability $p$, a term
$w(F)$ contributes $(1-p)w(F)$ at $F$ and $p w(F)/(2I+1)$ at each
$F'=|F-I|,\ldots,F+I$. These are weights **per magnetic sublevel**. The
identity $\sum_F(2F+1)w(F)=1$ is preserved after each step. For each product
of group spins multiply the transition strengths by the product of the
weights and divide by $2I_X(I_X+1)/3$. This last factor is the spin trace
of $I_X^+ I_X^-$ divided by the spin dimension. Equivalent labels require
no enumeration of subsets and use no fixed-width integer multiplicities.

Before constructing the product basis, `max_states` bounds the summed
dimensions over spin choices of a connected cluster. `max_block` bounds
each dense eigensystem. Its largest possible size follows from the central
coefficient of the magnetic sublevel polynomial for each isotope. With
`backend="gpu"`, CuPy diagonalizes the real blocks and evaluates the
transition matrices and interference weights in double precision. Basis
construction, grouping of lines and the returned arrays stay on the host.
For small spectra CPU execution is generally preferable.

## Options

| Option | Meaning |
|---|---|
| `coupled` | elements whose couplings are visible, e.g. `("H", "F")`. The default is homonuclear only, so ¹³C spectra are decoupled |
| `isotopes` | `{"N": (15, .5, -.56637768)}` replaces the first isotope of PySCF's table |
| `abundance` | active isotope probabilities keyed by element or site. Default one |
| `max_block`, `max_states` | largest block (4000) and total basis size per cluster (1,000,000) |
| `backend` | `"cpu"` or `"gpu"` for eigensystems and transition moments |
| `min_coupling` | couplings up to this size are dropped, 0.05 Hz |
| `merge`, `threshold` | joins lines closer than 0.01 Hz and drops intensities below 1e-4 |

## Validation

`tests/test_nmr_spectrum.py` and `tests/test_nmr_spectrum_gpu.py`. The reference is a diagonalization of the
complete product space without symmetry or composite spins.

| Check | Result |
|---|---|
| Two spins | closed formulas for positions and intensities |
| Five strongly coupled protons at two fields | 1e-6 of the signal |
| A₃B₂C with equivalent groups and arbitrary couplings inside them | 1e-6 |
| H₂FN₂ with two spins 1, all three isotopes, complete $\mathbf I\cdot\mathbf I$ at large frequency differences | 1e-4 |
| Ethyl group at high field | 1:2:1 and 1:3:3:1 |
| Area and width of the curves | pass |
| Five-site isotopic mixture | Explicit isotope subsets in a complete spin product basis. Maximum difference in the Gaussian signal below 2e−8 |
| Eighty equivalent spin-½ spectators | Exact binomial reference, including the weakest satellites |
| CPU and A100 | Equivalent H and N groups with different observed nuclei and occupancies, plus nine inequivalent protons |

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

The older archive uses 1 MHz to resolve shifts to 0.01 Hz. For an
independent check, [37 new controls](../benchmarks/data/nmr_ab_orca7.json)
use a fresh ORCA 7.0.0 ethene property file as a four-proton template.
Only two sites are coupled. Two spectator lines at 200 and 300 ppm
verify the input and reference. The template supplies the file layout,
not measured or computed AB parameters. Set the total tensors (`STot`) as
well as `siso`. Replacing only `siso` left the original 26.2319 ppm
reference in a control calculation. The input sets `NMRCoal=0.001` Hz.

For two spin-½ sites separated by $\Delta\nu$ in Hz the two middle basis
states have off-diagonal element $J/2$. Their eigenvalue separation is
$D=\sqrt{\Delta\nu^2+J^2}$. The four lines are at
$\bar\nu+(\pm D\pm J)/2$, with intensities $(1-|J|/D)/2$ for the outer
and $(1+|J|/D)/2$ for the inner lines. This follows by diagonalizing the
two by two submatrix and applying the sum of the lowering operators. For
$\Delta\nu=J=20$ Hz and $\bar\nu=10$ Hz the results are

| Model | Positions in Hz | Relative intensities, sum 2 |
|---|---|---|
| Isotropic coupling | −14.142, 5.858, 14.142, 34.142 | 0.146, 0.854, 0.854, 0.146 |
| ORCA 7.0.0, 1 MHz | −11.18, 8.82, 11.18, 31.18 | 0.5, 0.5, 0.5, 0.5 |

The scan covers changes in the gap, sign of $J$, assignment of the
shieldings and nominal field from 1 to 400 MHz. It also scales both
frequencies and couplings to keep the printed resolution comparable.
Only couplings above 1 Hz produced four lines in these probes. All 34
resolved cases had four equal printed intensities. Replacing $D$ by
$\sqrt{\Delta\nu^2+J^2/4}$ predicts every printed position within 0.00484 ppm
(half a printed unit is 0.005 ppm). The full isotropic formula differs
from the printed values by as much as 8.221 ppm in the low-field controls.
Electrolites agrees with the full two-spin formula within 7.2e−15 ppm and
2.3e−16 in intensity. This comparison identifies a spectral pattern. The
ORCA implementation and whether its approximation is deliberate remain
unknown. Electrolites keeps the full homonuclear coupling and transition
matrix elements.

For the larger molecules the local-cluster diagnostic in the first table
restricts each nucleus to its direct coupling partners. ORCA's grouped
methanol intensities give 18 to 8 for methyl to OH. The small residuals of
the local model give no unique identification of the grouping algorithm.
The ORCA runs use zero-based `NMREquiv` indices and shifts consistent with
$\sigma_{\rm ref}-\sigma$. At 150 ppm the denominator in the frequency
definition can change a carbon shift by about 0.03 ppm.

Replay the comparisons, or regenerate into a new scratch directory with
the matching ORCA environment.

```bash
python -m benchmarks.nmr_spectrum
python -m benchmarks.nmr_ab
python -m benchmarks.nmr_ab --run "$SCRATCH/nmr-ab" --orca-dir "$ORCA_PATH" \
    --data "$SCRATCH/nmr-ab/results.json"
```

## Limits

- Isotope fractions must be specified. No relaxation, exchange rates or quadrupolar broadening.
- All spins of a cluster are treated exactly. More than about 14 inequivalent protons in one
  cluster need a larger `min_coupling` or groups.
- No vibrational or conformational average.

## Sources

- Levitt, *Spin Dynamics*, 2nd ed., Wiley 2008, for the spin Hamiltonian and two-spin spectra.
- Definition of the shift scale: IUPAC, [10.1351/pac200173111795](https://doi.org/10.1351/pac200173111795).
- ORCA 7.0 manual, section 5.22.4.
