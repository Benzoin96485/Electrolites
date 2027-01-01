# Select magnetic isotopes by site

Choose the nucleus once and pass the same records to each magnetic
property. Atom indices start at zero and take priority over element
symbols. Here the first hydrogen is deuterium.

```python
from pyscf import gto, scf
from electrolites import efg_hfc, nmr, nuclear_isotopes as ni

mol = gto.M(atom="N 0 0 .1; H .8 .3 -.3; H -.2 .9 -.2; H -.5 -.7 -.4",
            basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-12)
sites = ni.select(mol, {'N': 15, 1: 2})
print(sites[0].A, sites[0].I, sites[0].g_N, sites[0].Q)
efg = efg_hfc.efg(mf, quad_moments=sites)
coupling = nmr.spin_spin(mf, pairs=[(0, 1)], g_factors=sites)
print(efg[0]['C_Q_MHz'], coupling['J_iso']['total'])
```

The nitrogen record has spin 1/2, a negative g factor and zero electric
quadrupole moment. The molecular electric field gradient (EFG) still
exists. Its nuclear quadrupole coupling is absent. The deuteron has
spin one. Its coupling uses a positive quadrupole moment. For a
spin-zero isotope the hyperfine and J tensors vanish even when the
underlying electronic response and reduced coupling are nonzero.

`select` returns a dictionary. It includes all real nuclei by default.
Pass `atoms=[1, 0]` for a subset in a chosen order. A selected site
without a mass override uses the first magnetic isotope in the PySCF
table. This can differ from the default quadrupolar isotope used by
`efg_hfc.efg` when no records are supplied. An isotope record controls
the mass number, spin and moment together. The original numeric
`g_factors` and `quad_moments` arguments still override only the
quantity named by the argument.

## Interfaces

| Argument | Accepts the site dictionary |
| --- | --- |
| `quad_moments` | `efg_hfc.efg`, `x2c_spinor.Result.efg` and `.efg_grad` |
| `g_factors` | `efg_hfc.hfc` and its gradient, `epr_response` hyperfine, `kramers_tensors`, `spinor_doublet`, `nmr.spin_spin`, `magnetizability.spin_rotation` |

For other methods accepting only numbers, extract
`{k: v.g_N for k, v in sites.items()}`. The isotope tag is then
external to those methods. Nuclear magnetic parameters do not change
the nuclear charge model, magnetic spatial width, mass in amu or the
SCF wavefunction. Specify dynamical masses separately. Only the
explicit `mol.nucprop` mass convention in the original NMR helper
also selects a magnetic isotope without a site dictionary.

## Data and controls

`lookup('N', 15)` looks up a mass number. It reads the supplemental
`pyscf/data/nuclear_g_factor.dat` shipped with PySCF, which identifies
the EasySpin compilation. The default magnetic entries agree with
`ISOTOPE_GYRO` wherever both are present in the tested installation.
The supplemental file has 323 populated ground-state entries here.
It contains rounded constants. The loader omits placeholder rows,
preserves unknown quadrupole moments as `None` and raises on a
missing mass. The EFG conversion needs a known Q for spin one or
higher. For a specified alternative use an explicit record or a
replacement of a known one.

```python
from dataclasses import replace
from electrolites import nuclear_isotopes as ni

o17 = replace(ni.lookup('O', 17), Q=-.02558)
d = ni.Isotope(Z=1, A=2, I=1., g_N=.8574382335, Q=.00286)
```

The g factor is dimensionless. `moment` is the signed projection
$I g_N$ in nuclear magnetons. This differs from a vector magnitude
convention with $\sqrt{I(I+1)}$. See the
[CODATA deuteron data](https://physics.nist.gov/cuu/pdf/RevModPhys.97.025002.pdf)
and [IUPAC spin conventions and Table 2](https://publications.iupac.org/pac/2001/pdf/7311x1795.pdf).
The packaged deuteron g factor is 0.8574382. The example above gives
a higher precision value. For ¹⁷O the PySCF file uses −0.0256 barn.
The [evaluated oxygen data](https://webhome.phy.duke.edu/~gsheu/ENSDF/17O.pdf#page=2)
also quote −25.58 mb. Tests change only Q and check the coupling ratio
at an identical EFG.

### Carbon-14 data conflict

The PySCF 2.13.0 supplemental file on the test machine assigns ¹⁴C
$I=3$, $g_N=0.273$ and missing Q. The
[NNDC evaluated ¹⁴C decay record](https://www.nndc.bnl.gov/ensnds/14/N/beta_decay.pdf#page=1)
gives $J^\pi=0^+$ at zero excitation. This is also an even-even
nucleus. The loader sets its ground-state spin and both moments to
zero in memory. The upstream data file is untouched. The tests
exercise the override and reject a manually supplied spin-three
¹⁴C ground state. The other entries are consistency-checked against
spin and mass-number parity. That check does not establish the
experimental accuracy of all 323 entries.

`tests/test_nuclear_isotopes.py` checks deuterium/protium hyperfine
scaling in UHF and the Dirac doublet, signed nitrogen couplings,
quadrupole derivatives, reduced versus isotope-scaled H–D couplings,
site ordering, wrong species, ECP charges and ghost sites.
