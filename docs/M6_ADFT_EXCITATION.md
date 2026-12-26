# TD-ADFT and TDA on a stationary X-alpha fit

The [ADFT reference](M6_ADFT.md) has an explicit real adiabatic kernel.
Restricted calculations support singlets and triplets. Unrestricted
calculations include both spin channels in the spin-conserving space.
A state may have spin contamination. The comparison below uses root order
within that space and selects the first root of the specified spin sector
for restricted orbitals.

```python
from pyscf import gto
from electrolites import adft

mol = gto.M(atom='O 0 0 0; H .1 0 .96; H .73 .57 -.33', basis='def2-svp')
mf = adft.ADFT(mol).run(conv_tol=1e-12, conv_tol_grad=2e-9)
td = mf.TDDFT(frozen=1)
e, xy = td.dense_kernel(nstates=4)
print(e, td.oscillator_strength())
triplet = mf.TDA(frozen=1).set(singlet=False)
print(triplet.dense_kernel(nstates=4)[0])
```

## Orbital selection and solutions

The default `frozen=None` includes every occupied and virtual orbital.
A positive integer freezes that many occupied orbitals in **each** spin
channel in this example. Only the excitation space changes. The complete
occupied density determines the SCF orbitals, the Coulomb potential and
both fitted exchange terms. With the ORCA 7.0.0 defaults in these decks,
the printed occupied orbital indices start at 1 for H₂O, H₂O⁺ and NH₂.
H₂ starts at 0. H₂O thus uses 76 pairs. H₂O⁺ and NH₂ both use 136 pairs.
An explicit `OrbWin[0] = 0,-1,-1,-1` and its `OrbWin[1]` counterpart
for unrestricted spin restore the full window.

`kernel()` uses the PySCF iterative solver. Check the individual
`converged` flags and consider additional trial roots when states are
close. `dense_kernel(nstates=...)` solves the full small problem. It uses
the transformed three-index integrals of `get_ab()`, independently of
the iterative AO potential application. For a real local kernel,
$A-B=D$ is the diagonal matrix of positive orbital gaps. TDA
diagonalizes $A$. TDDFT diagonalizes

$$
D^{1/2}(A+B)D^{1/2}u=\omega^2 u.
$$

For a normalized eigenvector, $X+Y=D^{1/2}u/\sqrt{f\omega}$ and
$X-Y=\sqrt{\omega/f}\,D^{-1/2}u$, where $f=2$ for restricted references
and 1 for unrestricted references. TDA uses $X=u/\sqrt f$ and $Y=0$.
A nonpositive gap, nonpositive spectrum, empty space or excessive workspace
raises an error. The dense implementation does not select a symmetry
sector. Its memory check reserves twelve square pair matrices against
`td.max_memory`. Auxiliary and SCF data also consume memory.

## Independent ORCA checks

[The 120 archived calculations](../benchmarks/data/adft_excitation_orca7.json)
are 24 center runs with analytical gradients and 96 fresh single points.
Each center uses displacements of the second atom along z by
$h=\pm0.002$ and $\pm0.004$ bohr. The 24 rows are four ground-state
controls, four H₂, eight H₂O, four H₂O⁺ and four NH₂ excited-state
controls. They cover TDA, TDDFT, both restricted spin sectors and
the default and complete orbital windows where these differ. The
step convention is $0.5291772083$ Å/bohr.

The energies in each row are in Hartree, in the order
`[center, -2h, -h, +h, +2h]` for positive $h=0.002$ bohr.

* `scf` is the printed total ground-state energy. `parts` stores
  nuclear repulsion, one-electron energy, ADFT Coulomb and ADFT exchange.
  Their sum recovers `scf` within $10^{-10}$ Eh. Every excited-state
  input gives the same `scf` as its separate ground-state input at
  the same geometry to this precision.
* `roots` contains four excitation energies from `calc.property.txt`,
  computed as `CIS_Energies.totalEnergy - e0`. The triplet block follows
  the singlet block for restricted triplets. The collector checks the
  printed energies, multiplicity block size, ground-state energy,
  inclusive `windows` and normal SCF and response termination.
* `total` is `FINAL SINGLE POINT ENERGY`. It agrees with $E_0$ for the
  ground state and $E_0+\omega_1$ for the first specified excitation
  within $10^{-10}$ Eh. There is no additional ground-state Coulomb
  energy here. This check is independent of the separate
  [RI-RPA@ADFT discrepancy](M6_ADFT.md).
* `gradient` is the Cartesian gradient in Eh/bohr from `calc.engrad`.
  Its associated energy must agree with `total`. For every excited
  center the output contains `EXCITED STATE GRADIENT DONE`.

The independent SCF and dense kernel recover 120 ground-state energies
to $1.11\times10^{-10}$ Eh and 400 excitation energies to
$4.37\times10^{-10}$ Eh. The 24 fourth-order total energy derivatives
differ by at most $9.34\times10^{-9}$ Eh/bohr between the programs.
All displacements retain the same occupied and virtual ranges.
The smallest gap to the next root of the selected sector is 0.06331 Eh.

### ORCA 7.0.0 excited-state gradient discrepancy

The table compares ORCA with its own finite differences. Define
$D_h=[E(+h)-E(-h)]/(2h)$ and $D^{(4)}=(4D_h-D_{2h})/3$. Every entry
is in Eh/bohr for the second atom's z direction. These are the first
TDDFT roots in the default window.

| System | ORCA analytical | $D_h$ | $D_{2h}$ | $D^{(4)}$ | $D^{(4)}$ of ground J |
| --- | ---: | ---: | ---: | ---: | ---: |
| H₂ | −0.02166194 | −0.17388010 | −0.17388285 | −0.17387918 | −0.3420407 |
| H₂O | −0.35460427 | −0.09566124 | −0.09566580 | −0.09565972 | −2.1683744 |
| H₂O⁺ | −0.42113957 | −0.06709018 | −0.06709407 | −0.06708888 | −1.6533809 |
| NH₂ | −0.32003573 | −0.04498788 | −0.04499096 | −0.04498685 | −1.8006481 |

The four analytical ground-state controls agree with fourth-order energy
differences to $6.55\times10^{-10}$ Eh/bohr. All 20 excited-state
controls have errors between 0.152 and 0.355 Eh/bohr. Restoring the
occupied core, switching to TDA or changing restricted spin sector
preserves the discrepancy. The two central stencils differ by at most $4.60\times10^{-6}$ Eh/bohr.
Across the 20 cases, the discrepancy differs by at least 0.1249 Eh/bohr
from either sign of the ground-state Coulomb derivative, and by at
least 0.0138 Eh/bohr from either sign of the exchange derivative.
Differentiating $\omega_1$ alone instead of the total energy leaves
a mismatch of at least 0.1210 Eh/bohr. These data exclude step-size
error and a simple extra or missing ground-state energy term.
The ORCA output reports construction of an XC kernel and third derivative
on a grid during the excited-state gradient. This warrants checking
the exchange response. The log alone cannot establish the cause.
Treat the analytical ORCA entries here as diagnostics.

### Reproduction

```bash
python -m benchmarks.adft_excitation
python -m benchmarks.adft_excitation --fit-backend gpu
python -m pytest -q tests/test_adft.py
python -m benchmarks.adft_excitation --inputs "$WORK/adft_td"
for d in "$WORK"/adft_td/*; do
    (cd "$d" && "$ORCA_PATH/orca" calc.inp > calc.out) || exit 1
done
python -m benchmarks.adft_excitation --extract "$WORK/adft_td" --output "$WORK/adft_td.json"
```

Use fresh paths for the generated input directory and archive. Every
input is reconstructed from the center text and checked exactly before
collection. The default replay uses the committed data and computes
all independent SCF and excited-state energies from scratch.
