# Neutral core-excited EE-ADC(2) and spin-orbit state interaction

[`adc_ee.solve`](../electrolites/adc_ee.py) computes **singlet and
triplet neutral core excitations** of a canonical RHF reference on CPU
or one GPU. [`adc_soc`](../electrolites/adc_soc.py) mixes the ground
state with these two sets of core-excited states. A core hole and a
promoted electron are both present. For electron removal use
[CVS-IP](M1_RADC_CVS.md) instead.
For resonant scattering into valence states, see
[spin-orbit RIXS](M3_ADC_SOC_RIXS.md). Its CVS intermediate
block excludes the ground state and uses the valence ground energy.
For vibrational derivatives of the spin-free singlets and triplets,
see [CVS-EE vibrations](M3_ADC_CVS_VIBRATION.md).

## Atomic L-edge example

The following selects all three 2p holes of Ar by their original
zero-based RHF MO indices. Check the orbital assignment for each
molecule and basis. Freezing the 1s and 2s orbitals leaves them
doubly occupied, with no excitations or MP correlation from them.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import adc_ee, adc_ops, adc_soc

mol = gto.M(atom="Ar 0 0 0", basis="aug-cc-pvdz", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=2.e-10)
opts = dict(frozen=(0, 1), core_orbitals=(2, 3, 4), gpu=False)
result = adc_soc.run(mf, nroots=1, **opts)
lines = result.grouped()
print([len(g) for g in lines["groups"]])
print(lines["energy_ev"], lines["f_length"])
profile = adc_ops.spectrum(lines, np.linspace(245., 255., 2001), fwhm_ev=.12)
```

Both root windows expand to include three degenerate spatial
states. The 13-dimensional interaction basis contains the reference,
three singlets and nine triplet components. For signed matrices and
repeated operator choices one can instead obtain the sectors explicitly.

```python
s = adc_ee.solve(mf, 1, **opts)
t = adc_ee.solve(mf, 1, triplet=True, **opts)
print(s.window_sizes, t.window_sizes)
print(s.rank_check["observed"], t.rank_check["observed"])
d = adc_soc.densities(s, t)
print(d.labels)
print(d.mix(method="1e").grouped()["energy_ev"])
print(d.mix(method="exact", mean_field="scf").grouped()["f_length"])
singlets = adc_ops.analyze(s, group_degenerate=True)
```

For a K edge, `ncvs=1` selects the first occupied spatial MO.
`ncvs=k` selects the prefix `range(k)` in the **original** ordering,
even when orbitals are frozen. `core_orbitals` accepts a nonempty
selection of distinct original occupied indices. Specify one selector.
Omitting both gives the existing [valence window](M3_ADC_EE.md).
A selected MO cannot be frozen. General UHF references are outside
this spin-adapted interface. For a spin-conserving UHF core spectrum
see [CVS-EE-UADC](M1_UADC_XAS.md).

The solvers expose the resolved indices as `s.core_orbitals` and
`t.core_orbitals` (one tuple per spin for the triplet). The original
`ncvs` field is reserved for IP-CVS and stays unset. The singlet
`s.single_weights()` has one row per selected hole and one column
per root. Sum the two arrays from `t.single_weights()` for the
corresponding triplet weights. Summing over all selected holes gives
the singles weight of each root. For a complete spectrum the sum over
all roots is the active virtual dimension per hole.

## Projection, residuals and ground state

Use the same selected spatial set $C$ for both spins. The projector
$P$ retains singles $i\to a$ for $i\in C$. Among doubles $ij\to ab$
it retains those with **exactly one** occupied index in $C$, counting
the two spin holes separately even at $i=j$. With
`include_double_core=True` it also retains those with both indices
in $C$. No other configurations enter the secular solve. For $o$
occupied and $v$ virtual active spatial orbitals, $c=|C|$ and $n=cv$,
the restricted singlet dimension is

$$
n+n(o-c)v+\mathbf 1_{\rm both}\,n(n+1)/2.
$$

The singlet solver uses $G=I$ on singles and $G=I-P_{ab}/2$ on
doubles, keeping one independent coordinate per $(ia,jb)$ exchange
orbit. If $B$ inserts normalized, simultaneous-pair symmetric
coordinates, $G_B=B^\mathsf{T}GB$, the action is

$$
 G_B^{1/2} B^\mathsf{T} M B G_B^{-1/2}.
$$

The returned columns are $B G_B^{-1/2} y$, including both partners
and zeros in every omitted row. Restricted host residuals reapply the
ADC action in these coordinates. The [triplet
solver](M3_RADC_TRIPLET_CVS.md) projects the spin-odd $M_S=0$ sector
of the closed-shell unrestricted limit. It also checks the residual
before spin projection within the CVS space. For both spins an exact
eigenvector may have $(1-P)Mu\ne0$. Norms of these unselected rows
are unsuitable as convergence tests. The SOC input checks reapply the
projected equations on both backends and reject leakage of $u$ itself.

With `correlate_core=False`, the default, the ground-state MP
driving integrals are masked on **both** occupied ends before forming
first-order doubles. The second-order singles and doubles are computed
from that source and their external selected-hole entries are cleared.
The secular action and property integrals keep their unmasked ERIs.
The result has the MP2 reference of a calculation freezing $C$ in
addition to the spectators. `correlate_core=True` restores the full
active MP reference. This flag and the double-core switch operate
independently. Selecting all occupied orbitals and enabling both
switches recovers the valence model. Selecting all and leaving
both off reduces to singles with a Hartree–Fock ground state.
See [Herbst and Fransson, Sec. II and Fig. 1](https://arxiv.org/pdf/2005.05848#page=2)
for the contributions removed by separating the core and valence
spaces and by excluding doubly core-excited configurations.

Use `auxbasis='cc-pvdz-ri'` for a fitted correlation calculation.
Omission requests conventional ADC integrals even on a fitted SCF
reference. An SOC pair requires the same fit, backend, geometry,
frozen space, ordered RHF orbitals up to real signs, selected holes
and both projection flags. A frozen boundary or selected-hole
boundary within $10^{-7}$ hartree of a degenerate MO partner is
rejected by the SOC interface. A valid projector should include a
complete shell when its orientation is arbitrary.

`verify_count=True` checks physical ranks on both sides of each
spatial group with the independent [restricted](M1_RADC_LOWEST.md)
or [triplet](M1_UADC_COUNT.md) inertia calculation. It enlarges
the window as needed up to `max_roots`. `triplet_roots` in
`adc_soc.run` sets the initial triplet count separately. When the
count check is disabled a residual alone cannot establish the rank.
A known cut through the last degenerate group prevents mixing.
Individual spatial amplitudes inside a repeated eigenspace depend on
the eigensolver's choice of basis. Sum strengths over complete mixed
groups, including all $M_S$ components.

## Operators and scope

The projector depends only on spatial hole numbers, so
$[P,S_z]=[P,S_\pm]=0$. Use the [valence spin reduction and
density ordering](M3_ADC_SOC.md) directly on the full embedded
columns with the corresponding ground amplitudes. This retains the
second-order ground moments and the subtracted one-body intermediate
state representation (ISR) blocks of orders 2, 1, 0 in the
singles–singles, singles–doubles and doubles–doubles sectors. In
particular the triplet–triplet spin vector requires applying the spin
ladder to **both** correlated amplitudes. Two $M_S=0$ states by
themselves have a vanishing longitudinal component.

The spin-free gaps plus the projected one-body $i\mathbf z\cdot
\mathbf s$ form the Hermitian interaction matrix. The default
molecular spin-orbit mean field (SOMF) uses the whole RHF density,
including frozen and selected orbitals. `method='1e'` keeps the
nuclear term. `mean_field='mp2'` uses the chosen core correlation
policy and `'average'` includes one vote for the reference and each
spatial root. The same unitary transforms the reference-relative
electric dipole matrices. The length-gauge strength for each mixed
excited state $k$ uses the **mixed** ground state,

$$
 f_{0k}=\frac{2}{3}(E_k-E_0)
 \left\|\left(U^\dagger\boldsymbol\mu U\right)_{0k}\right\|^2 .
$$

Both reference and final-state mixing can contribute. `f_ss`,
`f_tt` and the signed `f_interference` sum to `f_length`. A finite
interaction window leaves out all valence excited states and higher
core states. Check orbital choice, diffuse and core-flexible basis
functions, and convergence of both spin windows. The resulting sticks
have no lifetime or continuum physics. They are dimensionless dipole
oscillator strengths. This treatment omits scalar relativistic
corrections, explicit two-body spin-orbit transition operators,
spin-spin terms and SOC contributions to the perturbative ADC
secular matrix.

`gpu=True` selects the device integral, amplitude, projected solver,
inertia and ISR contractions. The full restricted columns and moments
are returned on the host. The unrestricted working amplitudes and
reduced density blocks stay on the GPU. Set `somf_device='gpu'` to
request the exact two-electron SOMF path explicitly. The nuclear SOC
integrals, final small Hermitian diagonalization and public arrays
remain on the host. The full-space tensors are still required for
the sigma action and ISR operator, even though the eigensolver works
in reduced coordinates.

For spin-free states with a higher buffer root,
[`radc_grad.kernel`](M3_RADC_GRAD.md) and
[`uadc_grad.kernel`](M3_UADC_GRAD.md) give singlet and triplet
gradients. The restricted relaxed `dm1` is a single spin-summed AO
matrix. Its contraction with a real symmetric AO perturbation `v`
is `np.vdot(dm1, v)`. The matched frozen-core valence convention also permits
[core–valence transitions](M3_ADC_CORE_VALENCE.md) and
[RIXS](M3_ADC_RIXS.md) from spin-free roots. The
[local vibronic model](M3_ADC_IC.md) and
[EE vibration scanner](M3_ADC_VIBRATION.md) retain their valence
scope. Analytic derivatives of the SOC-mixed levels are outside
these interfaces.

## Independent checks

Run these commands from the repository root. Each benchmark prints
one JSON record per case. Add `--gpu` to a benchmark for the CUDA
calculation. The `--adcc` option needs adcc 0.17.0 separately.

```bash
python -m pytest -q tests/test_adc_cvs_soc.py tests/test_adc_cvs_soc_gpu.py
python -m benchmarks.adc_cvs_soc
python -m benchmarks.adc_cvs_soc --adcc
python -m benchmarks.adc_cvs_soc --argon
python -m benchmarks.adc_cvs_soc --molecule
```

The [ORCA 7.0.0 targeting checks](M3_RADC_TRIPLET_CVS.md#orca-700-core-and-spin-targeting)
did not produce matched neutral CVS-ADC(2) triplets. The L-edge
ionizations in [Chiang et al., Sec. 4.4](https://arxiv.org/pdf/2609.30772)
change the electron count. The comparisons here use neutral
excitation energies throughout.

### Atomic angular momenta

In the `--argon` control a separate Ar/6-31G calculation keeps only
2p and the lowest virtual s orbital. The selected holes do not
correlate and no two-hole excitation survives. With $i\in2p$, $a=s$,
the unmixed spin energies in this space follow from ordinary
Slater–Condon matrix elements,

$$
 E_T=\epsilon_a-\epsilon_i-(ii|aa),\qquad E_S=E_T+2(ia|ia).
$$

For Ar the positive spin-orbit constant $\zeta$ equals the
Frobenius norm of the three real antisymmetric 2p matrix blocks
divided by $\sqrt 6$. The control forms the nuclear and four-centre
SOMF integrals in the AO basis directly. A **hole** gives the
interaction $-\zeta\,\mathbf L\cdot\mathbf s_h$. Within the triplet
the two spin halves each contribute $\mathbf S/2$, so the $J=2,0$
energies are $E_T-\zeta/2$ and $E_T+\zeta$. The remaining $J=1$
pair follows from

$$
 \begin{pmatrix}
 E_S & \zeta/\sqrt2\\
 \zeta/\sqrt2 & E_T+\zeta/2
 \end{pmatrix}.
$$

The magnitude of the off-diagonal follows, for example, by setting
$E_S=E_T$ and requiring the two hole eigenvalues $-\zeta/2,+\zeta$.
Only $J=1$ is dipole allowed. Each bright group's strength equals
$(4/3) E\,|u_S|^2\sum_{i\in2p}\|\langle i|\mathbf r|a\rangle\|^2$
for its normalized singlet component $u_S$. Each group's summed
linear-polarization tensor equals its isotropic strength times $I_3$.

On CPU and A100, with either the nuclear or full molecular HF SOMF
operator, the maximum absolute deviations from these formulas were
$1.96\,10^{-14}$ hartree for energies, $3.02\,10^{-15}$ for strengths
and $7.47\,10^{-15}$ for polarization tensor entries. The reduced
space has $E_S-E_T=0.597285$ eV. $\zeta$ falls from 1.609783 eV
(nuclear only) to 1.347360 eV with HF screening.

### Correlated Ar

With only 1s and 2s frozen, the 3s and 3p orbitals supply MP
correlation. Doubles with one 2p hole and one valence hole enter
the excited space. The independent counters enlarged each one-root request
to three. Both backends gave multiplicities 5, 3, 1, 3 in energy
order, with strengths below $10^{-20}$ for the quintuple and lone
groups. These degeneracies count $M_J$ levels. The electronic parents
are still spin singlets and triplets.

| Basis | Operator | Lower bright eV | Upper bright eV | Splitting eV |
|---|---|---:|---:|---:|
| 6-31G | nuclear | 257.71160 | 260.02363 | 2.31203 |
| 6-31G | HF SOMF | 257.83957 | 259.76440 | 1.92483 |
| aug-cc-pVDZ | nuclear | 248.13195 | 250.52758 | 2.39564 |
| aug-cc-pVDZ | HF SOMF | 248.26331 | 250.26478 | 2.00147 |

For aug-cc-pVDZ with HF SOMF the two group strengths are 0.00709227
and 0.00382396. The ratio is 1.855. Projection of the singlet singles
onto the AO s subspace using the overlap metric gives 0.999966
for the fraction of s character of the promoted electron.
[Chew et al., Phys. Rev. A **97**, 031407(R)
(2018)](https://api.creol.ucf.edu/Publications/12518.pdf#page=2)
discuss the Ar $2p^{-1}4s$ features near 244.4 and 246.5 eV.
The unshifted aug-cc-pVDZ model puts them about **3.9 and 3.8 eV too high**.
The large absolute basis dependence remains even with a plausible
splitting. The examples test a finite manifold and leave out
coupling to higher Rydberg and continuum states.

### Determinants and adcc

[`benchmarks.adc_cvs_soc`](../benchmarks/adc_cvs_soc.py) takes two
routes independent of the production spin reduction.

1. In small bases, interleave spins in Slater determinant bit
   strings. Count holes on the strings and diagonalize the
   $M_S=0$ matrix after projecting $S^2=S_-S_+$. Embed the columns
   in the full determinant space. The ISR reference includes
   normalized ground corrections, explicit triples and the
   singles Gram correction. Applying $S_\pm$ to each determinant
   supplies all three projections, so every ordered spin density
   element is available directly. For a degenerate group use one
   orthogonal transformation fitted to its ground-to-$M_S=0$
   transition densities and repeat it for $M_S=\pm1$. Contract
   independent four-centre AO integrals and Pauli matrices to
   check nuclear-only and all three molecular mean-field choices.
2. With [adcc](https://arxiv.org/abs/1910.07757) 0.17.0, solve
   native CVS-ADC(2) singlets and triplets plus separate $M_S=-1$
   roots in the closed-shell UHF limit. Compare native ground
   moments. Use adcc's `transfer_cvs_to_full`, pad its valence
   MP amplitudes and density correction by spin-orbital labels
   and evaluate its ordinary `state2state_transition_dm` operator.
   This control uses prefix cores, one selected hole and a
   core-frozen MP reference. For a fitted calculation supply
   explicit $B^\mathsf T B$ integrals to adcc while retaining
   the same SCF orbitals and energies.

The 12 determinant comparisons per backend cover water/STO-3G,
H₂/STO-3G and Ar/6-31G with conventional and cc-pVDZ-RI correlation.
The water cases exercise all four combinations of the CVS switches,
including two nonadjacent selected orbitals and frozen occupied and
virtual spectators. The H₂ case has one configuration per spin
sector. The Ar case uses a complete 2p shell. The table reports
maximum absolute errors over the cases and operator choices.

| Quantity | CPU | A100 |
|---|---:|---:|
| Spin-free energy, hartree | 3.20e−14 | 1.44e−13 |
| All ordered MO spin-density elements | 1.42e−13 | 2.25e−13 |
| SOC element, hartree | 4.43e−16 | 4.70e−16 |
| Dipole element, atomic units | 1.13e−13 | 5.03e−13 |
| Mixed level, hartree | 5.33e−14 | 1.45e−13 |
| Grouped oscillator strength | 4.26e−12 | 2.37e−11 |

Six adcc comparisons per backend cover water/STO-3G, water/cc-pVDZ
and formaldehyde/cc-pVDZ with both C and O 1s selected, each with
conventional or cc-pVDZ-RI correlation. The maxima below compare the
AO spin blocks after sign alignment.

| Maximum absolute error | CPU | A100 |
|---|---:|---:|
| Excitation energy including spin flip, hartree | 7.11e−14 | 1.16e−12 |
| Ground transition | 7.93e−10 | 7.45e−10 |
| Singlet–singlet | 1.59e−9 | 1.69e−9 |
| Singlet–triplet | 1.57e−9 | 1.54e−9 |
| Triplet–triplet, $M_S=0$ | 1.53e−9 | 1.39e−9 |
| Triplet–triplet, $M_S=-1$ | 3.08e−9 | 2.80e−9 |

### Sulfur 2p window in H₂S

`--molecule` uses conventional RHF/cc-pVDZ, cc-pVDZ-RI correlation
and exact molecular SOMF with the HF density. The coordinates in
ångström are S (0, 0, 0), H (0, 0, 1.335) and H (1.342, 0, −0.055).
Freeze orbitals 0 and 1, select 2–4 and leave both CVS switches off.
The first unmixed singlet and triplet are at 169.34025 and 169.03362 eV.

| Spatial roots per spin | Lowest mixed gap, eV | Lowest group strength | Strength weighted by first triplet |
|---:|---:|---:|---:|
| 3 | 168.732933 | 9.6035e−9 | 4.93846e−4 |
| 6 | 168.724664 | 9.1167e−6 | 7.31193e−4 |
| 9 | 168.724686 | 9.1201e−6 | 7.34441e−4 |

The last column sums each group's strength times its mean weight
on all spin projections of the lowest triplet. This diagnostic
is invariant under rotations within a complete degenerate group.
From three to six roots the lowest gap moves by only 0.0083 eV,
while its strength increases by almost three orders of magnitude.
For these windows the CPU and A100 differences in the first six
groups stay below $3.79\times10^{-12}$ eV and $3.95\times10^{-13}$
in strength. The agreement checks the implementation. The sensitivity
of weak intensities to the window warrants a separate convergence study.
