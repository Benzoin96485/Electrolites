# Magnetic entropy, heat capacity and reversible magnetocaloric response

`electrolites.aniso_magnetocaloric` evaluates a canonical spin–orbit
manifold in a magnetic field. Its inputs are the same levels and
operators used for [Zeeman diagrams](M3_ANISO_ZEEM_SPECTRUM.md).
It extends that model with thermodynamic observables. The native
comparisons below use ORCA 7.0.0 energies and magnetic moments.
The entropy and constant-entropy solver are Electrolites calculations.

```python
import numpy as np
from benchmarks.aniso_zeeman import model, replay
from electrolites import aniso_magnetocaloric as mc

m = model(replay()[0]['cobalt'])
r = mc.thermodynamics(m, np.array([[3.], [4.5]]), [.125, 5.625], order=31)
print(r.entropy_j_mol_k, r.heat_capacity_j_mol_k, r.isentropic_slope_k_t)
ds = mc.isothermal(m, 4.5, .125, 5.625, order=31)
ad = mc.adiabatic(m, 4.5, 5.625, .125, order=31)
print(ds, ad.status, ad.final_temperature, ad.delta_temperature)

# Rotate a single crystal in a fixed field.
print(mc.isothermal(m, 4.5, 2., 2., orientation=[1, 0, 0],
                    final_orientation=[0, 0, 1]))
```

Temperatures in K and signed scalar fields in T broadcast. All extensive
quantities are per mole of copies of the input manifold. Divide a molar
entropy by the molar mass in **kg/mol** for J/(kg K). `isothermal` returns
$S(T,B_f)-S(T,B_i)$. Refrigeration papers often plot the **negative**
of this quantity. `delta_temperature` is $T_f-T_i$ for the indicated
direction of the process.

## Canonical calculation

Use a single finite partition, for example a coupled cluster constructed
with [aniso.couple](M3_ANISO.md#several-centers) and `excited=False`.
The signed isolated-site corrections in a truncated cluster can violate
monotonicity of the approximate entropy. They are excluded here. Include
enough local states for the thermal range of interest. There is no
intermolecular mean field, ordering transition, dissipative sweep,
hyperfine term or diamagnetic background added by the routine.

For each orientation diagonalize the full Zeeman Hamiltonian in cm⁻¹.
Write $x_i=(E_i-E_{\min})/(k_BT)$ in matching units,
$p_i=e^{-x_i}/Z'$, and $m_i$ for the diagonal magnetic moment along the
specified unit direction in μB. The entropy formula is the canonical
expression in [Schnack and Heesing, Eq. (6)](https://arxiv.org/pdf/1207.0299#page=2).
We evaluate the following direct derivatives with field-independent
operators.

$$
S_m/R=\ln Z'+\langle x\rangle,\qquad C_{m,B}/R=\mathrm{Var}(x),
\qquad M=\langle m\rangle,\qquad
(\partial M/\partial T)_B=\mathrm{Cov}(m,x)/T.
$$

The energy reference for $U_m$ and $F_m=U_m-TS_m$ is the zero-field
ground state. The field-dependent ground energy is restored in $U_m$.
Entropy and heat capacity need only gaps. Tied levels have equal
populations, giving invariant traces inside each degenerate block.
The residual entropy is $R\ln g_0$, with ground multiplicity $g_0$
resolved to 16 machine epsilons times the larger of one and the spectral
radius in cm⁻¹. This numerical threshold does not enforce Kramers symmetry
on rounded input data. Inspect small splittings before extrapolating
to very low temperatures.

With $C$ the **total** heat capacity and $A=N_A\mu_B$ in J/(T mol),
the Maxwell relation and [Eq. (8) in Schnack and Heesing](https://arxiv.org/pdf/1207.0299#page=2)
give

$$
(\partial S/\partial B)_T=A(\partial M/\partial T)_B,\qquad
(\partial T/\partial B)_S=-T A(\partial M/\partial T)_B/C.
$$

`isentropic_slope_k_t` is NaN when the heat capacity vanishes.
The [AC response](M3_AC_MAGNETISM.md) with frozen populations concerns
a different process. Here the spins remain internally equilibrated along
an ideal reversible adiabatic path.

## Orientations, roots and limits

`orientation='powder'` averages free energy, entropy and heat capacity
at fixed grain orientations using normalized Lebedev weights. This is a
quenched powder in thermal contact. Averaging partition functions would
reweight crystal orientations in the field. Use a positive-weight grid
such as order 29 or 31. Some Lebedev rules, including 13, 25 and 27,
have negative weights and are rejected to retain a monotone entropy.
`'xyz'` uses only the three positive Cartesian directions.
`final_orientation` permits a change between two explicit directions
of one crystal.

For an adiabatic change we solve **one** equation
$\sum_d w_d S_d(T_f,B_f)=\sum_d w_d S_d(T_i,B_i)$, including any
field-independent lattice entropy. Solving separately for each grain
would describe thermally isolated grains. For example, the three-axis
CoCl₄²⁻ change 5.625 to 0.125 T at 4.5 K gives 0.122484 K for the
common equilibrium temperature. The three isolated final temperatures
are 0.136977, 0.117734 and 0.118190 K.

Brent's method in log temperature uses an expanding bracket. Near the
lower entropy limit, evaluate the log entropy rise above $R\ln g_0$
from the excited-state Boltzmann tail. In the absence of a lattice the
upper limit is $R\ln N$ for $N$ states. Near it, evaluate the deficit
as relative entropy to the uniform state, using a series for
$(1+u)\ln(1+u)-u$ with $u=Np_i-1$. These forms preserve temperature
information even if the two absolute entropies round to the same number.
Check `status` before using the final temperature.

| Status | Meaning |
|---|---|
| `ok` | Unique finite solution. Check `entropy_error_j_mol_k`. |
| `below_floor` | Initial entropy below the final ground-space residual entropy. |
| `zero_limit` | The target is attained only in the zero-temperature limit. |
| `infinite_limit` | The initial manifold is exactly flat and the final one approaches that entropy only at infinite temperature. |
| `nonunique` | Both manifolds are flat, with no heat reservoir to determine the temperature. |
| `out_of_range` | The numerical bracket or attainable precision is insufficient. |

For all other statuses besides `ok`, `final_temperature` is NaN. An
isolated spin with an exactly degenerate zero-field multiplet cannot
reversibly reach that flat spectrum from a partially polarized finite
field at positive temperature in the spin-only model. Taking $B\to0$
along a constant $B/T$ path differs from solving at exactly $B=0$.
Real low-energy splittings and additional heat reservoirs matter.

## Lattice contribution

Use `lattice=mc.CubicLattice(beta)` for a measured low-temperature
$C_{\rm lat}=\beta T^3$ with $\beta$ in J/(mol K⁴). Then
$S_{\rm lat}=C_{\rm lat}/3$ and $U_{\rm lat}=TC_{\rm lat}/4$.
Check that the initial **and** final temperatures are in its range of
validity. Alternatively `lattice=mc.Debye(theta, modes)` takes the
cutoff temperature in K and a specified number of modes per formula
unit. `modes=3` gives a high-temperature heat capacity $3R$.
The lattice is independent of the field and cancels in an isothermal
entropy change. It generally changes an adiabatic temperature change.

Integrating the thermal oscillator energy over the
[three-dimensional Debye density of states](https://euler.phys.cmu.edu/widom/teaching/33-448/2020-03-03_Debye_DOS.pdf)
gives the following formulas. Write $x=\Theta_D/T$ and
$D_3(x)=3\int_0^1 y^2 xy/(\exp(xy)-1)\,dy$. For $N_v$ modes, omitting
zero-point energy,

$$
U_{\rm lat}/(N_v RT)=D_3,\quad
S_{\rm lat}/(N_v R)=4D_3/3-\ln(1-e^{-x}),\quad
C_{\rm lat}/(N_v R)=4D_3-3x/(e^x-1).
$$

The integral uses 48-point Gauss–Legendre quadrature and its
$\pi^4/(5x^3)$ limit at $x\ge48$. Independent integration of the
single-mode entropies and heat capacities checks both derivatives
and the high- and low-temperature limits.

## Native checks with two independent observables

Four ORCA 7.0.0 `otool_single_aniso` controls retain all 40 states of
each cobalt example. At 4.5 K we change the field from 0.125 to 5.625 T
along z, along (1, −2, 3) normalized and on the native 185-direction
hemisphere. Electrolites uses the full order-31 Lebedev rule for this
powder comparison. From 3,216 printed moments after removing repeated
directions, the independent Maxwell estimate uses

$$
\Delta S \simeq A\int_{B_i}^{B_f}
\frac{M(T-2h)-8M(T-h)+8M(T+h)-M(T+2h)}{12h}\,dB
$$

with $h=0.04$ K and composite Simpson quadrature on 45 and 89 equally
spaced fields. The second estimate uses only the two single-crystal
`zeeman_energy_*.dat` endpoint spectra and $-R\sum p_i\ln p_i$.
All entries below are J/(mol K). The first three columns give signed
Electrolites entropy changes and the last three give maximum absolute
deviations over the available directions.

| Model | z | Oblique | Powder | Maxwell 45 | Maxwell 89 | Endpoints |
|---|---:|---:|---:|---:|---:|---:|
| CoH₂ | −5.7114892 | −5.7097801 | −4.2799267 | 6.83e−5 | 2.02e−5 | 4.44e−8 |
| CoCl₄²⁻ | −5.2942621 | −5.8989168 | −3.8388794 | 9.56e−6 | 1.97e−5 | 1.94e−6 |

Finite differences amplify print rounding. The residual need not
decrease on the finer field grid. For the 89-point powder estimates
alone it is below 8.67e−7. A separate angular convergence check gives
−4.2799501677 and −4.2799501683 for CoH₂ at orders 53 and 77, and
−3.8388794315 at both orders for CoCl₄²⁻.

Two `otool_poly_aniso` runs use a pair of spin-7/2 sites, the first
with the ferromagnetic parameters below, the second with $J=0$, $g=2$.
The independently obtained total-spin energies relative to the
zero-field ground state are

$$
E_{s,m}=\tfrac12 J[56-s(s+1)]+g\mu_B B m/(hc),
\quad s=0,\ldots,7,\quad -s\le m\le s
$$

in cm⁻¹ with $J$ in the same units. At 15 fields (0.125 to 7.125 T)
the 1,920 native energies agree within 3.74e−5 cm⁻¹. At 0.8, 1.8 and
3.7 K the 90 native moments agree with the canonical calculation within
5.07e−6 μB and the entropies reconstructed from the native spectra
within 1.20e−5 J/(mol K). The full zero-field dimer has a 15-fold
ground multiplet. The integral of $C_{m,B}/T$ from 0.001 to 100,000 K
recovers $R\ln(64/15)$ in the model.

## Gadolinium compounds

The checks below use published parameters without fitting the entropy
data. [Lorusso et al., pp. 3, 6–8 and note 25](https://arxiv.org/pdf/1212.2877#page=8)
give the formate measurements, the acetate high-field comparison and
molar masses (292.30 and 812.89 g/mol respectively). For Gd(OOCH)₃
use independent $S=7/2$, $g=2$ ions. The calculation uses two copies,
so we divide by twice the formate molar mass. For the Gd acetate dimer
use $-J\mathbf S_1\cdot\mathbf S_2$ with $J/k_B=0.068$ K and $g=2.01$
from [Evangelisti et al.](https://doi.org/10.1002/anie.201102640).
The temperature for the 1 T acetate entry follows the
[original article, Fig. 5 and associated text](https://www.academia.edu/70960931/Cryogenic_Magnetocaloric_Effect_in_a_Ferromagnetic_Molecular_Dimer)
(about 0.5 K). The later formate comparison associates the same
27 J/(kg K) value with about 0.8 K.

| Compound | Initial T (K) | Field from 0 (T) | Calculated −ΔS (J/(kg K)) | Reported −ΔS (J/(kg K)) |
|---|---:|---:|---:|---:|
| Formate | 1.8 | 7 | 58.19 | 56.0 |
| Formate | 0.8 | 1 | 42.33 | 31.2 |
| Acetate dimer | 1.8 | 7 | 41.36 | 40.6 |
| Acetate dimer | 0.5 | 1 | 33.49 | 27.0 |

The low-field errors are substantial. For example, the free-ion
formate omits the weak antiferromagnetic interactions and low-temperature
anomalies in the measured heat capacity. The ideal dimer omits
intermolecular interactions and any splitting of its ground multiplet.

The acetate article reports a Debye temperature of 61.6 K from a
six-fold Debye fit and peak adiabatic changes of 12.7 K at 7 T and
3.5 K at 1 T. To show sensitivity to the oscillator normalization,
using `mc.Debye(61.6, modes=6)` at the two tabulated acetate starting
points gives temperature changes of 12.45 K and 3.66 K. Taking six
three-mode terms (`modes=18`) gives 8.50 K and 3.38 K. These are
fixed starting points. We have not established a unique normalization
of the experimental lattice term or optimized over the initial
temperature to reproduce a peak.

## Reproduction

`python -m benchmarks.aniso_magnetocaloric` replays the archived data
and evaluates the material examples. `tests/test_aniso_magnetocaloric.py`
also checks matrix-exponential moments, numerical thermodynamic
derivatives, axial powder integration, signed fields and doublet
isentropes from $10^{-8}$ to $10^{12}$ K.

For a fresh collection prepare `co.CASSCF.anisofile` and
`cobalt.CASSCF.anisofile` from the
[CoH₂](M3_ANISO_ZEEM_SPECTRUM.md#orca-700-parser-control) and
[CoCl₄²⁻](M3_ANISO_ABCC_ORCA.md) controls. Use the same
[SINGLE_ANISO](M3_ANISO_ZEEM_SPECTRUM.md#orca-700-parser-control)
and [POLY_ANISO](M3_POLY_ANISO_LOCAL.md#native-expectation-values-and-a-finite-probe)
executables. Set `ORCA_PATH` to the absolute installation directory.

```bash
python - <<'PY'
import json, shutil
from pathlib import Path
a = json.loads(Path('benchmarks/data/aniso_magnetocaloric_orca7.json').read_text())
for name, row in a['cases'].items():
    d = Path('DIR/native')/name
    d.mkdir(parents=True)
    (d/'in').write_text(row['input'])
    if not name.startswith('gd'):
        f = ('co' if name.startswith('co') else 'cobalt')+'.CASSCF.anisofile'
        shutil.copyfile(f, d/f)
PY
ulimit -s unlimited
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for d in DIR/native/*
do
    exe=otool_single_aniso
    if grep -q '^&POLY' "$d/in"; then exe=otool_poly_aniso; fi
    (cd "$d" && "$ORCA_PATH/$exe" <in >o 2>err
     echo $? >status)
done
python -m benchmarks.aniso_magnetocaloric --collect DIR
```

The collector checks exits, success markers, intact electronic inputs,
the number of retained states, the field and temperature grids, the
direction headers and agreement between repeated MVEC and ZEEM tables.
