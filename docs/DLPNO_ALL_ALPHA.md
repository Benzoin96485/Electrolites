# High-spin DLPNO with zero beta electrons or no retained doubles

A singly occupied orbital (SOMO) carries a diagonal **spatial**
entry for singles. It has no diagonal occupied spin pair. In the
ordinary high-spin ROHF/QRO drivers the list `s.sop` of ordered
occupied spin pairs can therefore be empty, even when `s.pl.pairs`
and the virtual spaces are nonempty.

Run the [regressions](../tests/test_dlpno_all_alpha.py) with
`python -m pytest -q tests/test_dlpno_all_alpha.py`. They cover the
dense and local host routes, the public MP2 and CCSD(T) device
wrappers, high-spin F12, the analytic gradient and the
[fragment field response](DLPNO_FRAGMENT_FIELD.md).

```python
from pyscf import gto, scf
from electrolites import dlpno_field
from electrolites.dlpno.reference_cpu import CPUUDLPNO

mol = gto.M(atom="He .22 .02 .005; H 0 0 .811",
            spin=1, charge=2, basis="6-31g", verbose=0)
mf = scf.ROHF(mol).run()
cc = CPUUDLPNO(mf, reference="rohf", triples="t1",
               auxbasis="cc-pvdz-ri", fragments=[[0], [1]])
cc.kernel()
print(cc.e["corr"], cc.nuc_grad_method().kernel())
response = dlpno_field.kernel(cc)
print(response.spin_dm, response.dipole())
```

## Which terms survive?

* With one electron in a stationary HF orbital the MP2 and CC
  correlation energies vanish to roundoff. The **total** energy
  includes the determinant and nuclei. The analytic gradient, relaxed
  density and dipole retain these contributions. The correlation-only
  and individual fragment pair/triples derivatives vanish.
* A frozen DOMO plus one active SOMO has no active doubles. A QRO
  determinant can still relax through singles. In the BH³⁺
  6-31G control the T1 energy is −3.20356 × 10⁻¹⁰ Eh. A separate
  [fragment regression](../tests/test_dlpno_fragment_ucc.py)
  resolves its geometry derivative in def2-SVP.
* Prescreening can eliminate the last physical pair. The removed
  pair retains its semicanonical estimate or its distant-pair term.
  In triplet H₂ with `T_CUT_PAIRS_MP2=.5` the former is
  −0.000177566222 Eh with no iterative doubles. Only the empty
  MP2 solve is skipped. The original diagonal spaces, T1 equations,
  pair accounting and response replay remain active.
* Two or more alpha electrons can have nonzero doubles, and three
  or more can have nonzero triples. A zero total beta count must
  never be used as an empty-pair test.
* [UDLPNOCCSDF12](M5_UDLPNO_CCSD_F12.md) returns no geminal
  pair energy for one electron. CABS singles correct the reference
  basis. They can be nonzero, e.g. −0.00952722176 Eh for H₂⁺
  below with `cabs="6-31g**"` and D. A spin with an empty occupied
  or external block contributes zero to that singles sum. An actual
  occupied–external gap below the ordinary tolerance still fails.

The empty MP2 stage used to concatenate an empty list on the host.
On the device an empty spin-index array acquired a floating dtype.
The shared energy driver now detects the absence of occupied pairs
before either solve. Identical spin orbitals and absent beta
occupied legs cannot contribute to the semicanonical amplitudes.
The solver omits these denominators to avoid spurious roundoff
and 0/0. Spatial triples with repeated SOMO indices can survive a
zero cutoff even though there is no spin triple. Zero total T0 has
no meaningful fractional threshold for the iterative correction.

A system with no DOMOs has no doubly occupied core to freeze. For a
positive DOMO count smaller than the chemical core count, specify
`frozen_core=False` or use an appropriate different reference.
The `nev_doublet` model still requires an active DOMO. In a fully
saturated alpha orbital basis with no beta electrons, the UHF
internal stability search has no occupied–virtual rotations. The
public wrappers skip it for this case. A standard PySCF UHF object
can be used directly with the GPU wrapper. In our environment the
PySCF `uhf.HF1e` specialization has no matching class for `to_gpu()`
in GPU4PySCF. The wrapper performs the GPU correlation calculation
on the host-supplied orbitals in that case.

## Numerical checks

For one electron, independently solve

$$
 [h(\mathbf R)+\mathcal E z] c
 = S(\mathbf R)c\,\epsilon,\qquad
 E=\epsilon_0+E_\mathrm{nuc}-\mathcal E\sum_A Z_A z_A .
$$

The spin density is $(c_0 c_0^T,0)$. The test uses the lowest
generalized eigenvalue at each geometry and field, independent of
both SCF and DLPNO response. Coordinates are in Å in the test
fixtures. The gradient is for the last atom and the dipole uses
the coordinate origin. The reported numbers use 6-31G.

| System | Energy (Eh) | $g_z$ (Eh/bohr) | $\mu_z$ (a.u.) |
| --- | ---: | ---: | ---: |
| HeH²⁺ | −1.375275911487 | −0.353568743650 | +1.460021087919 |
| H₂⁺ | −0.574725066149 | −0.060634492305 | +0.788960657006 |

ROHF and QRO agree with these values. For the HeH²⁺ centered
differences at steps $2\times10^{-4}$ and $10^{-4}$ in the
corresponding atomic units the gradient errors were $6.56\times
10^{-9}$ and $1.64\times10^{-9}$. The two dipole errors were
$5.95\times10^{-9}$ and $1.49\times10^{-9}$. The maximum AO density
error on either system was below $4\times10^{-15}$.

For the all-alpha multi-electron controls we independently form
the dense RI two-body tensor $G$ over the cc-pVDZ-RI fitting set.
The local parent uses the exact HF Fock matrix and fitted residual
two-body interaction. To compare the same normal-ordered Hamiltonian
in PySCF GCCSD(T), use the one-body matrix

$$
 h' = F^\alpha_\mathrm{HF} - J_G[D_\alpha] + K_G[D_\alpha].
$$

Check the occupied projector after a new unrestricted solve and
compare correlation energies in the generalized spin-orbital
basis. There are no beta excitations in this sector. The global
one-body shift changes the reference energy. The geometry checks
use independently displaced DLPNO energies with the original
Hamiltonian and zero truncation thresholds.

| System | Local CCSD (Eh) | Local triples (Eh) | Absolute CCSD difference (Eh) | $g_z$ of atom 2 (Eh/bohr) |
| --- | ---: | ---: | ---: | ---: |
| H₂ triplet | −0.000262507503108 | 0 | 1.37 × 10⁻¹⁴ | −0.119722282134 |
| H₃ quartet | −0.001673116726751 | −0.000000208949453 | 2.38 × 10⁻¹⁴ | −0.263563603284 |

The quartet triples agree within $7.3\times10^{-16}$ Eh. Its one
physical occupied triple has no coupling to another triple. At
$2\times10^{-4}$ and $10^{-4}$ bohr the largest gradient differences
were $3.38\times10^{-9}$ and $8.49\times10^{-10}$ Eh/bohr.

For these finite differences we use `E_CONVERGENCE=1e-13` and
`R_CONVERGENCE=1e-11` at the center and at both displacements. With
the looser 1e−11 and 1e−9 settings, some displaced H₂ solves stopped
after six iterations instead of eight. An energy change of only
4.57e−11 Eh can alter the shorter central quotient by 2.29e−7 Eh/bohr.
In 30 repeats at each of one, two and three threads, 9 of 180 central
differences exceeded 1e−8 Eh/bohr, although the analytic derivative
varied by less than 6e−15. With the tighter settings all 180 passed,
with maxima 1.09e−9 and 2.73e−10 Eh/bohr for the two step sizes.
These settings apply to the derivative check. The solver defaults
are unchanged.

## ORCA 7.0.0 zero-beta boundary

Four additional native controls used cc-pVDZ-F12. These runs are
separate from the 41 archived [high-spin F12 comparisons](M5_UDLPNO_CCSD_F12.md).
All four converged the reference. In each case the output then
reported `Localizing the core orbitals`, `CopyBlock failed`, an
invalid zero-column source interval `c0,1=0,-1 (0)` and MDCI error
termination. Each process returned zero. None printed a final
correlated energy or reached the UHF DLPNO F12 correction banner.

| System | Charge | Multiplicity | Native SCF energy (Eh) | Source rows | Requested columns |
| --- | ---: | ---: | ---: | ---: | ---: |
| H₂⁺ | 1 | 2 | −0.589647787178 | 18 | 0 |
| HeH²⁺ | 2 | 2 | −1.390213721379 | 19 | 0 |
| H₂ | 0 | 3 | −0.908060743048 | 18 | 0 |
| H₃ | 0 | 4 | −1.188801814201 | 27 | 0 |

All four determinants lack beta electrons and doubly occupied
orbitals. The zero-column diagnostic is consistent with a missing
empty-space check during localization. It does not identify the
internal array or imply an error in any F12 contraction. The
[one-beta controls](M5_UDLPNO_CCSD_F12.md#native-one-beta-failure)
reached a later stage and showed a different error.

To reproduce, use the following ORCA input for H₃. For the other
rows use the listed charge and multiplicity and change the Cartesian
block to the matching geometry in the tests. H₂⁺ uses the first
two atoms of H₃. For neutral triplet H₂ change the second atom's last
coordinate to 1.123 Å.

```text
! ROHF DLPNO-CCSD-F12/D cc-pVDZ-F12 cc-pVDZ-F12-CABS cc-pVTZ/C VeryTightSCF TightPNO NoRI
%maxcore 3500
%mdci TCutDO 0 TCutMKN 0 TCutDOij 0 TCutPairs 0 TCutPNOSingles 0 TCutPNO 0 STol 1e-11 end
* xyz 0 4
H 0 0 0
H .03 .11 .835
H .63 .81 .23
*
```
