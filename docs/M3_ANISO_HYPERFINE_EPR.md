# Exact electron–nuclear EPR spectra

`electrolites.aniso_hyperfine_epr` couples a spin multiplet or a general
electronic manifold to explicit nuclei. The result can be used in
[CW-EPR](M3_ANISO_CW_EPR.md) for crystal and powder spectra, transition
strengths, field derivatives and finite-amplitude modulation.
For coherent microwave and RF pulses on a resolved electronic
doublet see [Mims and Davies ENDOR](M3_ANISO_ENDOR.md). Use
[`from_kramers`, ESEEM and HYSCORE](M3_ANISO_ESEEM.md) to start
directly from a CAS/RAS spin–orbit interaction.

```python
import numpy as np
from electrolites import aniso_hyperfine_epr as hf, aniso_cw_epr as cw

proton = hf.Nucleus(spin=.5, g_n=5.58569468, a_mhz=1413.7)
h = hf.from_tensors(.5, [proton], g=2.00294)
z = [0., 0., 1.]
lines = cw.lines(h.model, .34, 292., orientation=z)
print(lines.frequency_ghz, lines.strength_mu_b2)
sweep = cw.spectrum(h.model, np.linspace(.305, .367, 501), 9.4801, 292.,
                    hwhm_ghz=.007, orientation=z)
rf = cw.lines(h.model, .34, 292., orientation=z, drive=h.nuclear[0])
```

## Hamiltonian and probes

Use $H/(hc)$ in cm⁻¹, ordinary frequencies in MHz for hyperfine and
quadrupole tensors, and fields in T. Put $c'=29979.2458$ MHz per cm⁻¹.
With dimensionless angular momenta,

$$
\frac{H}{hc}= S^T D S +
\frac{1}{c'}\sum_k (S^T A_k I_k+ I_k^T Q_k I_k)
+ \frac{\mu_B}{hc} B^T
\left(g S-\frac{\mu_N}{\mu_B}\sum_k g_{n,k} I_k\right).
$$

The electronic terms follow [ORCA 7, §5.23, Eq. (5.127)](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/epr.html).
The nuclear Zeeman term follows from the **signed** nuclear moment
$g_n\mu_N I$ and $H_Z=-\mu\cdot B$. The g matrix has field rows
and spin columns. A has electron rows and nuclear columns. Give
`g` and `a_mhz` as scalars, three diagonal entries or real 3×3
matrices. Keep off-diagonal and antisymmetric entries. `d_cm` and
`q_mhz` accept three diagonal entries or symmetric matrices. Their
traces contribute a constant to every energy and are discarded.

`quadrupole(I, cq_mhz, eta, axes=R)` implements the diagonal convention
in [the ORCA hyperfine example, §5.23.2](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/epr.html).
For $I\ge1$, signed $C_Q=e^2qQ/h$ and axes in columns,

$$
Q_k = \frac{C_Q}{4 I(2I-1)}
 R\,\mathrm{diag}(\eta-1,-1-\eta,2)\,R^T.
$$

For the full Cartesian EFG $V$, $C_Q$ is proportional to $V_{zz}$ and
$\eta=(V_{xx}-V_{yy})/V_{zz}$. Thus `quadrupole_from_efg(I, V, q_barn)`
uses $2 V$ times the signed nuclear quadrupole moment and the
[atomic-unit conversion](M1_EFG_HFC_BS.md), divided by $4I(2I-1)$.
It avoids choosing a direction within a tied subspace. Check the isotope
used for the EFG and for the hyperfine tensor independently.

Use `g_tensor(...).g` and `zfs(...).tensor_cm` from
[epr_response](M3_EPR_RESPONSE.md), the complete A including all desired
terms, and `V` and signed `Q` from `efg_hfc.efg`. For a Kramers doublet
take `k.g.matrix` and `k.hyperfine[atom].matrix.T` because
[the doublet convention](M5_KRAMERS_GAUGE.md) places the nuclear index
first. All tensors must refer to the same axes and electronic basis.

For `from_states(model, nuclei)` the electronic part is the supplied
[spin-orbit model](M3_ANISO.md). Each `a_mhz` must instead contain
three Hermitian operators of shape `(3, n, n)`, one for each nuclear
Cartesian component. These are the same operators as for
[`pnmr.state_shielding`](M3_PNMR.md), with the chosen isotope factor
included. They may mix different electronic multiplets. The test
`test_cas_hydroxyl_doublet_against_direct_operators` shows their
construction from a CAS(5,4) calculation on OH.

The static field always couples to the full system. With no `drive`
argument the oscillating field also couples to the full system. The
amplitudes add before squaring. For a hypothetical selective probe
supply `drive=h.electron`, `drive=h.nuclear[k]`, a sum of these, or
three field-independent Hermitian matrices in μB in the model's
zero-field basis. The convention is the Zeeman **coefficient**, the
negative of the physical magnetic moment. Different probes can interfere.
For an isotropic pair of spin halves with positive A, a linear drive at
zero field connects the singlet to the triplet with summed strength
$(g+g_n\mu_N/\mu_B)^2/4$. The electronic and nuclear intensities in
isolation omit its cross term.

All product states are retained and the zero-field eigenbasis is used
for both static and oscillating operators. `model.spin` denotes the
electronic spin. `model.orbital` is a residual chosen to reconstruct
the total Zeeman coefficient, including nuclear terms. Orbital analysis
of that residual has no physical meaning. The dimension is
$n\prod_k(2I_k+1)$, capped by `max_states=512` by default. The method
needs dense complex matrices, quadratic storage per operator and cubic
diagonalization time. There are no nuclear pair couplings, nuclear
shielding corrections, relaxation kinetics or optical pumping. A
nuclear-only spectrum is a linear-response diagnostic. The
[pulsed ENDOR model](M3_ANISO_ENDOR.md) computes the microwave echo
following RF excitation. Fluorescence readout requires additional dynamics.

## Spectroscopy checks

**Hydrogen.** For the isotropic spin-half pair put
$x=g\mu_B B/h$ and $y=g_n\mu_N B/h$ in frequency units. The two
parallel states have frequencies $A/4\pm(x-y)/2$. Diagonalizing the
remaining two-dimensional block gives
$-A/4\pm\sqrt{A^2+(x+y)^2}/2$. This direct form of the
[Breit–Rabi spectrum](https://doi.org/10.1103/PhysRev.38.2082.2)
checks the sign of both Zeeman terms and the mixing. Tests cover
positive and negative A and nuclear g, zero and signed fields through
17 T, and singlet–triplet intensities at exact degeneracy.

[Stoll et al., J. Magn. Reson. (2010), Figs. 2–4](https://nationalmaglab.org/library/publications/NHMFL_Publication-5279.pdf#page=2)
measured two intense X-band lines of the hydrogen standard H@iBuT₈
about 50.7 mT apart. With their room-temperature parameters at 292 K,
$A=1413.7$ MHz and $g=2.00294$, the two strongest transverse transition
frequencies cross 9.4801 GHz at 310.92595 and 361.63615 mT, a separation
of **50.71020 mT**. The parameters are empirical. This checks the line
positions without attempting to reproduce the host satellites or
linewidth.

**Nitrogen-vacancy centers.** [Xie et al., Eqs. (3)–(5)](https://arxiv.org/pdf/2107.01453#page=2)
studied six ¹⁴N transitions of the spin-1 NV⁻ center. The
[measured frequencies and fitted parameters](https://arxiv.org/pdf/2107.01453#page=13)
are in supplemental Tables I and III. Use the second center's
$P=-4.9457530$ MHz, $A_\parallel=-2.1646861$ MHz,
$A_\perp=-2.6315$ MHz and signed electron to nuclear gyromagnetic
ratio −9114.05 for every center. Set $D=2870$ MHz along the axis and
$\mu_B g/h=28.033$ GHz/T. For $I=1$, $P I_z^2$ plus an irrelevant
constant corresponds to $C_Q=4P/3$. Retain the transverse hyperfine
term in the full nine-state Hamiltonian. The comparison uses
frequencies of the six transverse nuclear lines only.

The paper gives rounded fields near 50.9 mT, with center 6 near 51.2 mT.
For the second center the largest discrepancy is 41.98 Hz at the
nominal field. Calibrating just the field against the first frequency
($m_S=0$, $m_I=0\leftrightarrow+1$) gives 50.913211 mT. Applying the
same calibration independently to each center gives the following
residuals on the other five lines.

| Centers | Lines | Maximum absolute residual |
|---|---:|---:|
| 2, whose fit supplied the parameters | 5 | 1.84 Hz |
| 1, 3, 4, 5, outside the solid immersion lens | 20 | 29.13 Hz |
| 6, 7, inside the lens | 10 | 220.50 Hz |

Center 2 is a reconstruction check. The others test transfer with
only a field adjustment. The larger errors inside the lens illustrate
the limit of shared parameters. Dropping $A_\perp$ changes at least
one center-2 line by over 4 kHz. These calculations include neither
strain terms nor field misalignment.

## ORCA 7.0.0 isotope controls

[Table 5.23 of the manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/epr.html)
describes `ist=<N>` as “Selects isotope `<N>` for selection”.
Separate entries set the hyperfine prefactor (`PPP`) and spin (`III`).
[The general EPRNMR keywords](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/nmr.html)
also allow specifying the quadrupole moment (`QQQ`).
The following tests concern SCF HFC and EFG records. Other uses of
isotope labels, such as spin–spin constants in NMR, have separate
implementations and are outside these checks.

This is the complete `h2` control. The label denotes one deuterium
atom. There is just one H basis center.

```text
! UHF def2-SVP TightSCF
* xyz 0 2
H 0 0 0
*
%eprnmr
 Nuclei = all H {aiso, ist=2}
end
```

Change only the contents of the braces as shown. The three jobs exit
0 with normal termination. The per-site HFC text and the machine-readable
`$SCF_A_Tensor` in `calc.property.txt` agree.

| Case and selection | Mass number | Spin | PFAC (MHz bohr³) | Aiso (MHz) |
|---|---:|---:|---:|---:|
| `h`, `aiso` | 1 | ½ | 533.551395 | 1201.2843 |
| `h2`, `aiso, ist=2` | 2 | ½ | 533.551395 | 1201.2843 |
| `h2_fixed`, `aiso, ist=2, III=1.0, PPP=81.9033932688` | 2 | 1 | 81.903393 | 184.4045 |

The label alone leaves both the HFC spin and prefactor at the proton
values. With these calculated constants the corresponding zero-field
multiplet gap $|A|(I+1/2)$ is 1201.2843 MHz for the unchanged record
and 276.6067 MHz for the explicit deuterium record. These illustrate
the spectral consequence of the input choice. The small electronic
basis lacks the accuracy required for absolute atomic hyperfine metrology.

The input prefactors here use the native proton scale multiplied by
$g_n/5.58569468$. For consistency the tests use the rounded
[CODATA deuteron value](https://physics.nist.gov/cuu/pdf/RevModPhys.97.025002.pdf#page=48)
0.8574382 and the ¹⁵N value −0.56637768 from
[Weil and Bolton, Appendix H](https://xuv.scs.illinois.edu/516/handouts/weil%20bolton%20epr/weil%26bolton.app8.pdf#page=5).
The benchmark uses (spin, g) = (1, 0.403761) for ¹⁴N and
(½, 5.58569468) for ¹H. The comparison to the native default accounts
for rounding of the ¹⁴N g factor.

The [archive](../benchmarks/data/aniso_hyperfine_epr_orca7.json) includes
triplet NH and doublet NH₂ along with the following controls.

* `nh-labels` and `nh2-labels` add only `ist=15` on N and `ist=2` on H.
  Every Cartesian A component is unchanged. The nitrogen EFG record
  also changes the mass to 15 but retains $I=1$ and `QFAC=0.02044` b,
  giving $C_Q=-2.227385$ and −4.843243 MHz for NH and NH₂. Physical
  ¹⁵N has spin ½ and has no quadrupole interaction.
* `-base` and `-iso` request the EFG at hydrogen instead. The A and
  EFG records can refer to different nuclear spins even on the same
  atom. Reordering `ist` within each selection (`nh-reversed`) leaves
  the discrepancy intact. `nh-spin` corrects only the spin labels.
  `nh-pref` changes only the prefactors and rescales the A matrices.
* `-manual` uses the explicit selections below. For NH the isotropic
  A values become −149.98456 and −14.20832 MHz, from +106.92151 and
  −92.55868 MHz. The two molecules' complete tensors agree with
  direct scaling by the prefactor ratios to 4.27×10⁻¹⁴ MHz.
* `nh-qqq` doubles the nitrogen moment with `QQQ=0.04088`. V stays
  fixed and the printed $C_Q$ doubles within 1.1×10⁻⁶ MHz.
  `nh-quad-zero` requests the nitrogen EFG with `III=0.5, QQQ=0.0`.
  It retains the EFG, sets `QFAC` to zero and omits a nitrogen
  quadrupole coupling. The separate deuterium term is 0.242209 MHz.

```text
 Nuclei = all N {aiso, adip, aorb, ist=15, III=0.5, PPP=-54.1009881106}
 Nuclei = all H {aiso, adip, aorb, fgrad, ist=2, III=1.0, PPP=81.9033932688}
```

Check spin, prefactor and quadrupole moment independently before using
native tensors. The public API requires explicit spin and nuclear g.
The benchmark's H/N reader rejects incompatible records. It deliberately
does not assign an isotope by reading an atomic mass alone.

## Orbital contribution and response convergence

[ORCA 7, §5.23.2 and Table 5.23](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/epr.html)
defines `aorb` and two paths for computing it. On NH and NH₂, keeping
`aorb` as the sole hyperfine request (cases ending in `-only`) gives
`iso=NO dip=NO orb=NO gauge=YES` per nucleus on the default SOC0 path.
The global count is two or three respectively. The individual A(ORB)
and A(DIA) contributions and the full response matrices are present.

* Subtracting the runs with `aorb` removed (`_off`) from the full runs
  recovers the `-only` Cartesian tensors within 9.61×10⁻¹⁵ MHz.
  The largest removal effects are 0.10719 MHz (NH) and 0.39897 MHz (NH₂).
* Keeping `aorb` on N alone (`_n`) reproduces the full N and switched-off
  H matrices exactly. The selection count becomes one.
* Adding `AvoidSOC0Resp true` (`_nucorb` and `_nucorb-only`) changes
  the method to NucOrb and the per-site indicator to `orb=YES`.
  All five sites agree with SOC0 within 2.07×10⁻⁹ MHz in both the
  full and isolated orbital comparisons. The flag is path dependent
  and cannot establish the absence of this contribution.

A separate control (`nhrot`) rotates the N–H vector from (0, 0, 1.95)
to (0.65, −1.30, 1.30) bohr with `Tol 1e-8`. The SOC Pople iteration
ends at 127 with a displayed value of 2.88×10⁻⁷. The CP-SCF convergence
marker is absent. The earlier six-perturbation solve did converge.
The property tables still appear, the process returns 0 and the job
reports normal termination. With the original direction (`nh`) the
marker appears at iteration 11. At `Tol 1e-6` both the axial (`nh_tol`)
and rotated (`nh_rot`) runs have the marker at iterations 8 and 9.
We retain `nhrot` as a diagnostic and exclude it from spectral validation.
The output alone does not bound the error in a particular property.

## Independent electronic calculations

The 31 native jobs provide **parameters**. The spectra are computed
here. Across 69 native hyperfine matrices, their traces divided by
three match the stored isotropic values within 2.28×10⁻¹³ MHz.
For 31 active quadrupoles the Cartesian EFG route and the printed
$C_Q,\eta$ route give Q matrices within 2.35×10⁻⁶ MHz. This includes
the isotope diagnostics as algebraic checks.

The optional `--scf` control also solves unrestricted HF/def2-SVP
for each of five inputs, forming the complete A, EFG, g and D from
Electrolites response. All ordered-up transition gaps are evaluated
at 0.07, 0.34, 2.3 and 3.6 T along z, x and (1, −2, 3). Both calculations
use the same isotope moments. The largest errors are 0.00688 MHz in
A, 1.42×10⁻⁵ a.u. in V and 4.21×10⁻⁶ cm⁻¹ in traceless D.
Transposing A in the low-symmetry NH₂ run increases its error from
0.00665 to 0.19467 MHz. The default electronic g uses a two-electron
gauge contribution. The diagnostic column replaces just that term
by the [screened nuclear-charge approximation](M3_EPR_RESPONSE.md)
used in the native jobs. This reduces the largest g error from
1.66×10⁻⁴ to 2.97×10⁻⁸.

| System | Gaps | Max difference (MHz) | Screened g diagnostic (MHz) |
|---|---:|---:|---:|
| NH | 1836 | 0.90053 | 0.00756 |
| NH₂ | 3312 | 3.02483 | 0.01146 |
| Rotated NH, relaxed tolerance | 1836 | 0.73484 | 0.17446 |
| ¹⁵ND | 1836 | 0.90025 | 0.00727 |
| ¹⁵ND₂ | 7560 | 3.02008 | 0.00625 |

## Reproduction

```bash
python -m pytest -q tests/test_aniso_hyperfine_epr.py tests/test_aniso_cw_epr.py
python -m benchmarks.aniso_hyperfine_epr
python -m benchmarks.aniso_hyperfine_epr --scf
```

The tests additionally construct an 18-state example with independent
Kronecker products, check parallel and mixed nuclear axes responsible
for nominally forbidden lines, verify the 1:2:1 intensity pattern
of two equivalent spin halves, and compare nuclear-drive derivatives
and harmonics against field differences.

Use a fresh `DIR` and an absolute `ORCA_PATH` for the native runs.
Tested on ORCA 7.0.0 RELEASE, Linux x86-64 AVX2. SHA-256 for `orca` is
`db6779e0bfa077e30f5d056f956b305f29ba82f2e7c106499e2998271cf465d4`
and for `orca_prop` is
`80fa230ddf7887c668e4b2cee9dc2f87e76ab35a91844b113213014c797ca179`.
The collector checks termination, text headers, property records
and the number of orbital contributions. Numerical iteration paths
can vary across installations.

```bash
python -m benchmarks.aniso_hyperfine_epr --prepare DIR
ulimit -s unlimited
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for d in DIR/native/*
do
    (cd "$d" && "$ORCA_PATH/orca" calc.inp >calc.out 2>calc.err
     echo $? >calc.status)
done
python -m benchmarks.aniso_hyperfine_epr --collect DIR
```

## Hyperfine data from a Dirac doublet

Supply the same [magnetic isotope records](M3_NUCLEAR_ISOTOPES.md)
to both steps. The hyperfine tensor already contains its signed nuclear
factor. Reusing the records checks its label and scale and supplies the
spin and nuclear Zeeman term.

```python
from pyscf import gto
from electrolites import nuclear_isotopes as ni, spinor_doublet
from electrolites import aniso_hyperfine_epr as hf

mol = gto.M(atom='H 0 0 0', spin=1, basis='def2-svp', verbose=0)
sites = ni.select(mol, {0: 2})
doublet = spinor_doublet.one_electron(mol, g_factors=sites)
model = hf.from_doublet(doublet, sites)
print(model.model.energies_cm)
```

For a coupled multiplet, pass `efg=records` to include the quadrupole
interaction from an EFG calculation in the same laboratory frame.
Each nucleus of spin one or higher then requires a Cartesian `V`.
The signed Q comes from `sites`. Omitting `efg` leaves out this
interaction. The order of nuclear probes follows `sites` with
spin-zero sites omitted. Supply at least one magnetic nucleus.
