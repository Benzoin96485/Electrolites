# I07 · Longitudinal CC spin couplings

The [CC magnetic driver](M6_CC_MAGNETIC.md) can now give the response of the
Fermi-contact (FC) and spin-dipolar (SD) operators on an unrestricted reference
at **fixed $M_S$**. It differentiates the stationary CC Lagrangian, including
amplitude and multiplier response. Orbital relaxation is optional at CCSD.
The two perturbations act with opposite signs on α and β, and never change
their electron counts. The result is a spin-conserving part of the indirect
nuclear coupling. A full open-shell spin tensor would also need transverse
spin flips and a prescription for multiplet degeneracy.

## Usage

```python
from pyscf import gto, scf
from electrolites import cc_magnetic

mol = gto.M(atom="N .1 0 0; H 0 -1.51 1.13; H .19 1.51 1.13",
            unit="bohr", basis="sto-3g", spin=1)
mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
st = cc_magnetic.solve(mf, orbitals="unrelaxed", tol=1e-10, device="cpu")
q = cc_magnetic.spin_spin(st, [(0, 1)], terms=("fc", "sd"),
                          spin_response="longitudinal", spin_axis=(2, 3, -1))
print(q["spin_axis"], q["spin_operators"])
print(q["K_spin"][0])                # unprojected scalar responses, 7 × 7
print(q["J"]["fc_sd"][0])            # both crossed terms, 3 × 3
print(q["J_fc"][0], q["J_iso"]["fc"][0])
```

* The default `spin_response="auto"` leaves the open-shell FC result
  unchanged and rejects SD on open-shell and broken-symmetry references.
  Selecting both `fc` and `sd` requests both orders of the cross term.
  Selecting just `sd` requires only the six symmetric dipolar operators.
* In longitudinal mode a real finite nonzero `spin_axis` is normalized.
  The FC scalar `J_fc` is the derivative **before** projecting onto this
  axis. The projected 3 × 3 matrix is `J_fc` times $nn^T$, so its trace
  divided by three is `J_fc/3`. The same rule applies to `K_fc`.
* Omitting the axis in longitudinal mode sets `spin_axis` to `None` in the
  result and sums three separate collinear projections. This convention
  agrees with [SCF spin couplings](../electrolites/nmr.py). It preserves
  the FC scalar in the one-third trace and gives the usual spin tensor
  for a singlet. For a general open shell the sum is neither a thermal
  average nor the response to transverse spin operators.
* `J_spin` and `K_spin` give the unprojected matrix for the requested spin
  operators, ordered on both nuclei by `spin_operators`. Rows correspond
  to the first nucleus of each zero-based pair. Units are Hz and
  $10^{19}$ T²/J, respectively. Full orbital DSO and PSO contributions
  may be selected separately. An axis projects only the spin terms.
* `orbitals="relaxed"` includes the SCF orbital response and the active
  and frozen occupied rotations. The same longitudinal contraction works
  for relaxed CCD. The supported references and memory limits are those
  of [CC magnetism](M6_CC_MAGNETIC.md). `device="gpu"` uses CuPy in the
  correlated equations. AO integrals, initial amplitudes, small projected
  solves and the final contraction of AO responses are on the host. A
  GPU4PySCF reference is converted as in `cc_magnetic.solve`.

## Derivation and sources

Let $r_A$ be the electron position relative to nucleus A. Removing
$\alpha^2$ and the nuclear moments, the one-body operators on the α block
are

```math
F_A=\tfrac{4\pi}{3}\delta(r_A),\qquad
T_{A,xp}=\frac{3 r_{A,x}r_{A,p}-r_A^2\delta_{xp}}{2r_A^5}.
```

The factors include the electron spin projection $+1/2$ and the β block
has the opposite sign. These operators follow directly from the magnetic
induction in [Helgaker, Watson and Handy (2000)](https://doi.org/10.1063/1.1321296),
p. 9403, Eqs. (2)–(6), and are explicit in [Helgaker, Jaszuński and
Pecul (2008)](https://trygvehelgaker.no/Publications/ProgNuclMagnResonsSpectrosc_053_00249_2008.pdf#page=3),
p. 251, Eqs. (5), (6), (9) and (10). The longitudinal projection below
is a restriction of those operators to one spin sector. The singlet
spectral reduction in the papers is not assumed for a general UHF state.

For each site write $O_A=(F_A,T_{A,xx},T_{A,yy},T_{A,zz},T_{A,xy},T_{A,xz},T_{A,yz})$.
All six symmetric T components are retained even
though their diagonal sum vanishes. Let $R(X,Y)$ be the mixed energy
derivative for perturbations $X\otimes\sigma_z$ and $Y\otimes\sigma_z$
in the chosen spin frame. The raw output contains $R(O_{A,u},O_{B,v})$
after unit conversion. For a unit direction $n$ the FC and SD operators
on nuclear coordinate $x$ are $n_x F_A$ and $\sum_p T_{A,xp}n_p$.
Bilinearity therefore gives the spin terms

```math
\begin{aligned}
Q^{FC}_{xy}&=P_{xy}R(F_A,F_B),\\
Q^{SD}_{xy}&=\sum_{pq}P_{pq}R(T_{A,xp},T_{B,yq}),\\
Q^{FC\text{–}SD}_{xy}
 &=\sum_qP_{xq}R(F_A,T_{B,yq})+\sum_pP_{py}R(T_{A,xp},F_B).
\end{aligned}
```

$P=nn^T$ gives one projection. Summing over three orthogonal quantization
directions gives $P=I$. Only the latter guarantees a traceless FC–SD
term. The two orders generally differ. Swapping nuclei transposes each
combined tensor. Rotating the molecule and axis together rotates both
tensor indices. Reversing the spin axis leaves all bilinear results unchanged.
No additional CC solves are needed when the axis changes.

Two details of the printed equations matter for this check.

1. Equation (10) on p. 9403 of the 2000 paper contains $r_{iL}$ in the
   first scalar product of the operator on nucleus K. That extra index L
   is undefined there. Equation (5) on the same page and Eq. (10) of the
   2008 review both give $r_{iK}$ throughout. Independently, the trace
   and traceless part of the Coulomb Hessian at **one** nucleus give the
   two operators above.
2. In Eq. (11) on p. 252 the 2008 review prints positive response terms
   with denominators $E_n-E_0$. For the energy derivative defined by
   its Eq. (5), differentiating the eigenvalue equation gives
   $2\,\mathrm{Re}\sum_{n\ne0} X_{0n}Y_{n0}/(E_0-E_n)$, as printed in
   Eq. (11) of the 2000 paper. The independent energy differences below
   measure the sign directly. For example the triplet H₃⁺ contact response
   is positive, +414.414 Hz for the first two protons. The existing
   [singlet control](M6_CC_MAGNETIC.md#validation) verifies the same sign
   against the exact spectrum including spin flips.

## Independent calculations

```bash
python -m pytest -q tests/test_cc_magnetic_orbitals.py tests/test_cc_magnetic_longitudinal.py
python -m benchmarks.cc_longitudinal
python -m benchmarks.cc_longitudinal --gpu
python -m benchmarks.cc_longitudinal --case nh2 --fields --step 5e-4
python -m benchmarks.cc_longitudinal --case nh2 --fields --step 5e-4 --modes relaxed --frozen 1
python -m benchmarks.cc_longitudinal --case nh2 --fields --step 1e-3 --modes relaxed --frozen 1
```

The [benchmark](../benchmarks/cc_longitudinal.py) makes a separate set
of FC and SD integrals by integrating the Hessian of $1/r$ by parts,
using `int1e_ipiprinv` and `int1e_iprinvip`. For the Coulomb Hessian $D$,
$F=-\mathrm{tr}(D)/3$ and $T=(D+IF)/2$. Production uses point AO values
and `int1e_sa01sp`. For all 49 raw entries the benchmark calls the
finite-field energy at $(\pm h,\pm h)$ with independent signs. The
extrapolation combines two central differences as $(4D_{h/2}-D_h)/3$.

The H₃⁺/6-31G triplet contains two α electrons. At the scalene geometry
`H 0 .1 -.2; H .3 0 1.3; H 1.55 .54 .2` in bohr, direct diagonalization
in all 15 two-α determinants gives an isolated ground state within
$M_S=1$. Both fixed and relaxed CCSD agree with the FCI energy within
6.6e−14 Eh on CPU and A100. The maximum error in any of the 49 responses
versus the exact spectral sum is 1.71e−8 in reduced K units. Independent
energy differences with $h=0.001$ and $0.0005$ give errors of 8.03e−4
and 2.00e−4, reduced to 9.08e−7 after extrapolation. The tests also
construct the combined FC and SD operators at $n=(2,3,-1)/\sqrt{14}$
before summing over the excited states. This separately checks all
projected components including the two orders of the mixed term.

For NH₂/STO-3G in the usage example each row below requires 392 finite
field UCCSD energies. In the relaxed calculations the occupied subspace
of each spin is spanned by $C_o+C_v X$. A nonlinear root search solves
$(C_v-C_o X^T)^T F (C_o+C_v X)=0$ in the displaced Hamiltonian. A fresh
diagonalization must reproduce the same occupied projector. The reference
energies use PySCF UCCSD iterations without any CC response or multiplier
equations. Scaling the vectors entering DIIS keeps small updates above the
absolute linear-dependence threshold. The table reports the largest
absolute K error over all 49 entries.

| NH₂/STO-3G | $h$ | Error at $h$ | Error at $h/2$ | Extrapolated |
|---|---:|---:|---:|---:|
| Fixed, all electrons | 0.0005 | 9.00e−3 | 2.25e−3 | 3.51e−7 |
| Relaxed, all electrons | 0.0005 | 9.05e−3 | 2.26e−3 | 4.14e−7 |
| Relaxed, one frozen core | 0.0005 | 9.04e−3 | 2.26e−3 | 4.12e−7 |
| Relaxed, one frozen core | 0.001 | 3.62e−2 | 9.04e−3 | 5.59e−6 |

Tight convergence of the displaced amplitudes matters because each entry
divides four energy values by $4h^2$. For the frozen-core row at $h=0.0005$,
a preliminary solve (amplitude update norm 5e−11, energy 1e−14 Eh,
DIIS vector scale 1e5) left an extrapolation error of 2.71e−5. The
table uses thresholds 1e−13 and 5e−15 Eh and a DIIS scale of 1e7.
The production equations were unchanged. Reversing the two nuclei
transposed the analytic 7 × 7 blocks to within 6.05e−10 in K units.

The [tests](../tests/test_cc_magnetic_longitudinal.py) independently
differentiate a pair of combined FC and SD operators along oblique nuclear
directions. A relaxed frozen-core CCD check uses PySCF GCCSD with singles
set to zero, outside the production CCD solver. Rotations use an
off-axis spin direction, the full nuclear tensors, translation and an
isotope sign reversal. Swapping nuclei, selecting only one operator class,
the RHF/UHF singlet limit and a spin-broken H₂ reference are also tested.
At identical input orbitals the CPU and A100 runs compare all 49 K and
J elements and every projected contribution, for both fixed all-electron
and relaxed frozen-core NH₂.

## ORCA 7.0.0

[ORCA §5.22.3.1](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/nmr.html#coupled-cluster-fermi-contact-spin-spin-couplings)
and [§3.13.4](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html#autoci-response-properties-via-analytic-derivatives)
specify the UHF-CCSD, orbital-unrelaxed, FC-only calculation.
The [input and property archive](../benchmarks/data/cc_magnetic_orca7.json)
includes the following three all-electron 6-31G runs with `ssfc`. The
extractor reads the AUTOCI block of the property file and checks the
printed correlated contributions. Only scalar FC has a direct comparator.

| Molecule | Multiplicity | Pair | ORCA (Hz) | CPU and A100 (Hz) |
|---|---:|---|---:|---:|
| NH | 3 | 0–1 | 15.15862381 | 15.15862435 |
| NH₂ | 2 | 0–1 | 31.10872075 | 31.10872145 |
| NH₂ | 2 | 0–2 | 30.82113748 | 30.82113827 |
| NH₂ | 2 | 1–2 | −12.94024353 | −12.94024363 |
| CH₂ | 3 | 0–1 | 190.17021509 | 190.17021750 |
| CH₂ | 3 | 0–2 | 190.38603977 | 190.38604382 |
| CH₂ | 3 | 1–2 | 35.01742563 | 35.01742539 |

Both the default and the explicit longitudinal calculation give the same
FC values. The largest absolute deviations are 4.05e−6 Hz and 4.63e−10 Eh
in the correlation energy. The comparison does not validate transverse
terms, SD or FC–SD, or the relation to a measured paramagnetic coupling.

```bash
python -m benchmarks.cc_magnetic nh-j-631g nh2-j-631g ch2-j-631g
python -m benchmarks.cc_magnetic nh-j-631g nh2-j-631g ch2-j-631g --gpu
python -m benchmarks.cc_magnetic nh-j-631g nh2-j-631g ch2-j-631g --write /scratch/orca-fc
```

For a fresh comparison choose a writable scratch path. Run ORCA 7.0.0 on
each `calc.inp` in its own directory, saving `calc.out` and the property
file, then use the same case list with
`--extract /scratch/orca-fc --data /scratch/fc-rerun.json`.
