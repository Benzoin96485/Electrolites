# Singlet and triplet EE-ADC(2) with spin-orbit coupling

[`adc_soc`](../electrolites/adc_soc.py) mixes the correlated ground
state, closed-shell singlets and all three spin projections of
each triplet. Use a valence window or [matched neutral core
windows](M3_ADC_CVS_SOC.md). It returns the spin-orbit matrix in the spin-free basis,
the mixed energy levels, signed complex electric dipoles and borrowed
length-gauge intensities. The spin-free inputs come from
[`adc_ee.solve`](M3_ADC_EE.md) on the **same canonical RHF orbitals**.
This is a finite state-interaction model. Check the effect of adding
states, particularly before interpreting weak lines.
Use the same pair of singlet and triplet inputs to model
[magnetic circular dichroism in a finite field](M3_ADC_MCD_FIELD.md).

```python
import numpy as np
from pyscf import gto, scf
from electrolites import adc_ee, adc_soc, adc_ops

mol = gto.M(atom='C 0 0 0; O 0 0 1.212; H 0 .94 -.562; H 0 -.94 -.562',
            basis='cc-pvdz', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=2.e-10)
opts = dict(frozen=2, auxbasis='cc-pvdz-ri', gpu=False)
out = adc_soc.run(mf, nroots=6, triplet_roots=6, **opts)
print(out.socc_cm)
lines = out.grouped()
print(lines['energy_ev'], lines['f_length'])
print(lines['f_ss'], lines['f_tt'], lines['f_interference'])
linear = adc_ops.polarized(lines, [1., 0., 0.])
broadened = adc_ops.spectrum(lines, np.linspace(2., 10., 2001), fwhm_ev=.08)
```

`gpu=True` uses the GPU ADC solvers and ISR contractions. Add
`somf_device='gpu'` to request exact two-electron spin-orbit integrals
on the GPU, even for a small molecule. The default `'auto'` uses
[the SOMF device policy](../electrolites/somf.py). On a CPU-only
machine use the defaults. To vary the SOC treatment or inspect signed
spin blocks without solving for the electronic states again, continue
with the same `mf` and `opts`.

```python
s = adc_ee.solve(mf, 4, **opts)
t = adc_ee.solve(mf, 6, triplet=True, **opts)
d = adc_soc.densities(s, t)
a = d.mix()
b = d.mix(method='1e')
c = d.mix(method='exact', mean_field='average')
k = len(s.E) + 1
print(d.labels[k:k+3])                   # first triplet, M=+1,0,-1
st = d.density(k+1, 1)                   # T1(M=0) bra and first excited singlet ket
flip = d.density(k, 1)[1, 0]             # T1(M=+1) bra, alpha creation
tt = d.density(k, k+3, ao_repr=False)    # T1,T2 at M=+1 in active MOs
assert np.allclose(st[0, 0], -st[1, 1])
assert np.allclose(flip, -np.sqrt(2.)*st[0, 0])
```

## Inputs and outputs

- `mix(s, t, **options)` is the direct form of
  `densities(s, t).mix(**options)`. Both sectors must have full
  second-order transition moments, positive excitation energies and
  orthonormal physical vectors. Give a projected [RHF triplet
  solve](M3_RADC_TRIPLET.md) with $M_S=0$ for each multiplet. A
  general spin-conserving UHF spectrum may contain singlets and
  quintets and is rejected. Use real all-electron spherical orbitals
  in vacuum. For core spectra use [matched CVS singlets and
  triplets](M3_ADC_CVS_SOC.md) with the same selection in both
  sectors. Charged states, DFT, spinors, ECPs and scalar
  relativistic references are excluded.
- `frozen` is a count of occupied spatial orbitals or their original
  zero-based MO indices, with explicit virtual freezing also possible.
  A frozen/active orbital separation of $10^{-7}$ Eh or less is
  rejected. Match the geometry, AO basis, frozen mask, canonical
  orbital order and energies, ADC fit, MP amplitudes and device of
  the two solves. A change of spatial MO signs between the solves is
  removed on every active index. Resolve arbitrary degenerate orbital
  rotations by using a common SCF solution.
- `nroots` counts excited singlets and defaults to 4. The requested
  triplet count defaults to the same number. The two windows can
  grow independently. By default [physical spectrum counts](M1_RADC_LOWEST.md)
  check each window, including the [odd triplet sector](M1_UADC_COUNT.md).
  `run` uses the counts and automatic expansion of `adc_ee.solve`.
  `densities` and `mix` recheck externally supplied solves, refusing
  incomplete input. `verify_count=False` skips the independent checks
  and automatic completion. It cannot exclude missed roots or a cut
  through a spatial multiplet. A known split terminal group still
  raises an error. The separate checks of convergence, spin, normalization,
  MP amplitudes and signed ground moments remain enabled.
- Positions in `labels` are **zero based, including the ground state**.
  Each label is `(parent, S, M)` with one parent per spatial state.
  For $n_S$ excited singlets let $k=1+n_S$. The reference occupies
  position 0. Singlet ADC index $i$ occupies $1+i$, and triplet ADC
  index $j$ occupies $k+3j,k+3j+1,k+3j+2$, in descending $M$.
  `spin_free` repeats the triplet energies in the same order. The
  array `metadata['singles_weight']` omits the ground state and
  lists each spatial root once. Large doubles weights signal a
  limitation of the truncation used for the property operator.
- `d.density(i, j)` returns a real host array in the AO basis. In
  spin order alpha, beta,
  $D_{ts,qp}=\langle i|a^\dagger_{ps}a_{qt}|j\rangle$ so a general
  spin-orbital one-body matrix contracts as
  `np.einsum('stpq,tsqp', op, D)`. With `ao_repr=False` the coordinates
  are the active MOs in the singlet frame. With `relative=True` the
  diagonal omits the common spin-free ground density. Absolute AO
  densities include frozen core. `d.reference` is the total
  fixed-orbital MP2 density. Individual matrices in a degenerate
  space are basis dependent.
- `out.soc` and `out.hamiltonian` are in the spin-free basis.
  `out.energies` are relative to the spin-free MP2 energy, in hartree.
  The first energy can be negative. `levels_cm` are relative to
  the lowest **mixed** state. Columns of `vectors` are its ordered
  eigenvectors and `weights` sums probabilities over the $M$ levels
  of each parent. `socc_cm` is the Frobenius norm of each entire
  parent-pair block of `soc` in inverse centimetres. There is no
  initial multiplicity average. For a degenerate spatial group, add
  squared block norms before taking the square root.
- `unmixed_dipoles` and `dipoles` are Cartesian-first matrices
  relative to the same spin-free reference dipole before and after
  mixing. `oscillator_strengths` starts with the transition to
  mixed level 1 from a unique lowest level 0. `grouped(tol=1.e-8)`
  clusters consecutive final levels by gaps in hartree, gives
  centroid energies, sums the strengths evaluated at individual
  gaps and averages parent weights. Its `groups` are mixed level
  indices. Compare complete groups near degeneracies. The
  `f_length_tensor` uses the real part of the outer product with
  the conjugate and its trace is three times the isotropic strength.
  Use only the length gauge with `adc_ops.polarized` and
  `adc_ops.spectrum`.

## Operator and spin conventions

The spin-free energy diagonal consists of $0$ and ADC(2)
excitation energies. With $s_c=\sigma_c/2$ and real antisymmetric
spatial matrices $z^c$ including $\alpha^2/2$, the Hamiltonian is

$$
 H_{ij}=E_i\delta_{ij}+
 i\sum_{c,pq,st} z^c_{pq}(s_c)_{st}\langle i|a^\dagger_{ps}a_{qt}|j\rangle.
$$

[Mai et al.](https://arxiv.org/pdf/1901.03241#page=7), Eqs. 11–18,
give the spin operators and HF molecular mean field. Their Sec. II.B
also identifies the ground-state terms omitted by the CC2
simplification. Here [the ordered ISR operator](M3_ADC_ESA.md)
retains those terms. [Chiang et al.](https://arxiv.org/pdf/2609.30772#page=4),
Eqs. 9–18, give the common-projection reduction and state-interaction
construction. We use a projected closed-shell model with exact
spin labels. Their molecular tests include other references,
relativistic Hamiltonians and an averaged mean field.

The [SOMF integral engine](../electrolites/somf.py) supplies

$$
 z^c=\frac{\alpha^2}{2}\big[h^c+J^c(P)-\tfrac32 K^c(P)\big].
$$

`method='exact'` evaluates all centres in both contractions of the
**mean-field** approximation. `'1e'` keeps only the nuclear term.
`'ri'` fits the Coulomb term with exact exchange, `'ri1x'` uses a
one-centre exchange treatment, and `'rijk'` fits both. Use
`somf_auxbasis='def2-universal-jkfit'` or another exchange-capable
basis with `'rijk'`. The SOMF fit is separate from the RHF J/K fit
and the ADC correlation fit chosen by `auxbasis`. To supply integrals
directly, use `d.interact(z)` with shape `(3, nao, nao)` in hartree.
The factor $i$ and spin matrices are applied internally.

The default `mean_field='scf'` uses the spin-summed RHF density.
`'mp2'` uses the fixed-orbital ground density. `'average'` uses an
equal-weight average over the ground state and each included spatial
excited state, counting each triplet once. The three choices retain
all occupied core contributions. `d.mean_density(choice)` returns the
actual AO matrix. The operator is common to all state pairs.

### Raising triplets

The scalar and vector parts of a one-body density are fixed by
rotation in spin space. Between two triplets the $M=0$ to $M=0$
matrix of the vector part vanishes identically. See [Krauter,
pp. 51–52 and Eq. 5.4](https://archiv.ub.uni-heidelberg.de/volltextserver/16696/1/promotion_kompr.pdf).
Using this pair for the triplet–triplet SOC would remove a physical
coupling. We construct $|T,+1\rangle=S_+|T,0\rangle/\sqrt2$ with
the original root phase. Write $u^\alpha,u^\beta$ for the two
singles blocks and $U,D,W$ for the fully antisymmetrized
$\alpha\alpha,\alpha\beta,\beta\beta$ doubles blocks in occupied,
occupied, virtual, virtual order. The mixed block labels refer to
the holes and the corresponding particle ordering. Commuting
$S_+$ through the excitations flips a beta particle with a plus
sign and an alpha hole with a minus sign. The nonredundant entries are

$$
\begin{aligned}
 u^+_{i\beta,a\alpha}&=(u^\beta-u^\alpha)_{ia}/\sqrt2,\\
 d^+_{i\alpha,j\beta,a\alpha,b\alpha}
  &=(D_{ijab}-D_{ijba}-U_{ijab})/\sqrt2,\\
 d^+_{i\beta,j\beta,a\alpha,b\beta}
  &=(W_{ijab}-D_{ijab}+D_{jiab})/\sqrt2 .
\end{aligned}
$$

The other elements follow from antisymmetry. The scalar ground
correlation and ISR orthogonalization commute with spin rotation.
The [raised contractions](../electrolites/_adc_spin.py) thus use
the same spin-orbital operator as in [the ordered derivation](M3_ADC_ESA.md),
with the two surviving doubles blocks and one singles block. With
$Z_{ij}=(\rho^\alpha-\rho^\beta)/2$ using creation rows, set

$$
\begin{aligned}
 Z^{TS}_{ij}&=\langle T_i,0|s_z|S_j\rangle,&
 \langle T_i,\pm1|s_\pm|S_j\rangle&=\mp\sqrt2 Z^{TS}_{ij},\\
 Z^{TT}_{ij}&=\langle T_i,+1|s_z|T_j,+1\rangle,&
 \langle T_i,M|s_c|T_j,M'\rangle&=(S_c^{(1)})_{MM'}Z^{TT}_{ij}.
\end{aligned}
$$

Here each $s_c$ denotes an orbital-resolved spin one-body operator.
The scalar part connects only equal $S,M$. The overlap traces of
the $TT$ vectors equal $\delta_{ij}$ at $M=+1$. The $TS$ traces
vanish. Ground-to-triplet matrix elements are retained even when
the spin-summed electric transition vanishes.


### Perturbation order and density convention

The ordered operator between excited states is the subtracted
one-body ISR of [Schirmer and Trofimov, Eqs. 24–27, Fig. 2 and
Appendix A](https://files.isu.ru/ru/about/others/lab_kvant_himii/docs/ISR.pdf).
Singlets use the physical spatial metric $I-P_{ab}/2$ on doubles.
Triplets use packed determinant amplitudes. In spin orbitals each
column $(u,d)$ has norm $u:u+d:d/4=1$. The singles/singles,
singles/doubles and doubles/doubles property blocks are retained
through orders 2, 1 and 0, respectively.

Ground moments are rebuilt from the same signed vectors and tested
against the full moments `X` of both solves. For first-order MP pairs
$T$, second-order MP pairs $T^{(2)}$ and second-order singles $s$,
use the contractions $C_1,C_2,K,M$ defined in
[the ordered operator](M3_ADC_ESA.md#ordered-operator). In the
internal convention $\rho_{pq}=\langle 0|a^\dagger_p a_q|I\rangle$,

$$
 (\rho_{oo},\rho_{vv})=C_1(s,u)+C_2(T,d),\quad
 \rho_{ov}=u+\tfrac12M(u),\quad
 \rho_{vo}=[K_{T+T^{(2)}}(u)]^T .
$$

For example, expanding a single generates the first-order triples
$Bu=E(u)|T\rangle$. Contracting them against the MP1 bra gives
$B^\dagger Bu$ in $\rho_{ov}$. Orthogonalizing the excited single
subtracts half of this term. Normalizing the ground state subtracts
$\lVert T\rVert^2 u/2$. The combination is $M(u)/2$, evaluated
without a triples tensor. Comparing just scalar oscillator strengths
would miss inconsistent relative signs in these contributions.

The subtracted excited-state operator removes the ground expectation
**before** truncating each block. The full MP2 density is then
restored on each diagonal if `relative=False`. For the absolute
density built by PySCF 2.13.0 `make_rdm1_eigenvectors`, that MP
correction enters only with the singles weight. The relation per
spin at $M=0$ is

$$
 D^{\rm here}_{ii} =
 D^{\rm PySCF}_{ii} + (1-u_i:u_i)(P^{\rm MP2}_0-P^{\rm HF}_0).
$$

For the distorted water geometry in the benchmark, all electrons
in STO-3G, the first singlet has $1-u:u=0.0143010141$. The largest
raw AO difference per spin is $1.6444651\,10^{-4}$. Applying the
identity leaves $2.4\,10^{-16}$ or less. Over three singlets and
three triplets with and without the O 1s frozen the residual stays
below $2.8\,10^{-15}$. The distinction also matters for fitting a
mean field to the state average. This is a property convention.
The matrices are fixed-orbital densities and exclude analytic
energy-derivative response.

### Where the intensity comes from

Diagonalize $H$ with columns $U$ and use the spin-free electronic
dipole matrix $\mu$, including excited-state blocks. Subtract the
same ground dipole on every diagonal. A nuclear term or origin shift
is then immaterial. For a mixed final level $j$ and the lowest
mixed state 0, define

$$
 A_j=U_{S,0}^\dagger\mu_{SS}U_{S,j},\qquad
 B_j=U_{T,0}^\dagger\mu_{TT}U_{T,j},\qquad
 f_j=\tfrac23(\epsilon_j-\epsilon_0)\lVert A_j+B_j\rVert^2 .
$$

$S$ includes the ground parent. Each $A_j,B_j$ has three Cartesian
components. `f_ss` and `f_tt` use their squared norms and
`f_interference` uses $2\,\mathrm{Re}\,A_j^\dagger B_j$, all
with the same energy factor. The last term can be negative. The
split depends on the chosen common dipole subtraction. Only their
sum is the total line strength. A model retaining only transitions
out of the spin-free reference loses the $B_j$ amplitude and higher
order terms in $A_j$. The tests independently perturb both initial
and final states at weak coupling and compare with the summed
strength of a full triplet through quadratic order.

The SOC term is first order in the effective operator. Diagonalizing
it in a finite space resums mixing within that space. This does not
supply omitted states, explicit two-electron transition pair densities,
spin-spin interactions, relativistic orbital response, vibronic
couplings or thermal averaging. Avoid interpreting a triplet spread
as a full zero-field splitting or a borrowed line as an intersystem
crossing rate. This treatment is distinct from an atomic mean field,
a correlated relativistic ADC Hamiltonian and the EOM-like moments
described in [ORCA 7 Sec. 5.5.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2).

## Reproducible controls

Run from the project root. Add `--gpu` to each benchmark command
to use CUDA. The adcc comparison needs adcc 0.17.0 separately.
The ORCA comparison reads the existing, archived TDA data.

```bash
python -m pytest -q tests/test_adc_soc.py tests/test_adc_soc_gpu.py
python -m benchmarks.adc_soc
python -m benchmarks.adc_soc --adcc
python -m benchmarks.adc_soc --cis
python -m benchmarks.adc_soc --window
```

The [benchmark](../benchmarks/adc_soc.py) uses a separate
Slater–Condon ADC matrix, explicit triples and $S_-S_+$ projection
on bit determinants. Both $S_+$ and $S_-$ act directly on the
perturbation series. Every ordered spin-orbital density, including
spin flips, is compared after matching a single sign per spatial
root. Nuclear-centred integrals and full four-centre tensors are
contracted explicitly with Pauli matrices. Tests cover conventional
and fitted correlation integrals, one-electron SOC, HF-, MP2- and
state-averaged SOMF, frozen orbitals and one occupied or virtual
orbital. The eight determinant runs per backend use water, distorted
formaldehyde and hydrogen in STO-3G.

| Maximum absolute difference from determinants | CPU | A100 |
| --- | ---: | ---: |
| Active spin-orbital density | 5.48e−14 | 2.63e−13 |
| SOC matrix, Eh | 1.50e−17 | 9.60e−17 |
| Relative dipole matrix, a.u. | 1.14e−13 | 7.28e−13 |
| Mixed energies, Eh | 1.46e−14 | 1.44e−13 |
| Oscillator strengths | 4.26e−15 | 5.35e−14 |

[adcc](https://arxiv.org/abs/1910.07757) supplies separate
spin-adapted singlet and triplet roots and
[ordered state-to-state densities](https://github.com/adc-connect/adcc/blob/v0.17.0/adcc/adc_pp/state2state_transition_dm.py).
A third solve uses unrestricted closed-shell orbitals and the
spin-flip sector with $M=-1$, matching a root sign by its singles
overlap with the lowered $M=0$ vector. This tests the vector part
of the triplet–triplet operator independently. Conventional and
fitted water/STO-3G, water/cc-pVDZ and formaldehyde/cc-pVDZ are
included. For the double-zeta calculations the heavy-atom 1s
orbitals are frozen. At these geometries the spin-flip roots can
be identified with the lowest triplets without a quintet crossing.

| Maximum absolute difference from adcc | CPU | A100 |
| --- | ---: | ---: |
| Spin-free energies, Eh | 9.0e−15 | 2.54e−13 |
| Ground-to-excited AO density | 9.94e−10 | 9.65e−10 |
| $S,S$ AO density | 7.08e−10 | 8.30e−10 |
| $T,S$ AO density | 2.00e−9 | 1.88e−9 |
| $T,T$ AO density at $M=0$ | 1.83e−9 | 1.75e−9 |
| $T,T$ AO density at $M=-1$ | 1.33e−9 | 9.09e−10 |

The **CIS limit** replaces ADC eigenpairs by genuine RHF-TDA
solutions, setting all MP and excited pair amplitudes to zero in
the property kernel. For water and formaldehyde, def2-SVP and four
roots per channel, the same-orbital [SOC-TDA](M2_SOC_TD.md) matrix
agreed within $4.86\,10^{-18}$ Eh. Comparing the resulting mixed
levels with [archived ORCA 7 SOC-TDA runs](../benchmarks/data/soc_td_orca7.json)
gives a maximum absolute difference of 0.00441 cm⁻¹. The largest
difference in oscillator strength is $3.80\,10^{-6}$ over all lines
and $4.29\,10^{-10}$ over the 24 predominantly triplet lines.
These are tests of the uncorrelated operator limit only.


### Formaldehyde and the truncation window

The `--window` benchmark uses the geometry of the first example in
ångström, conventional RHF/cc-pVDZ, two frozen occupied orbitals,
cc-pVDZ-RI for ADC and exact molecular SOMF with the RHF density.
The first singlet and triplet are at 4.041764 and 3.486783 eV.
Each row gives the summed absorption into the three levels with
the largest first-triplet weight. Each of those weights exceeds
0.90. The reference is included in addition to the indicated
number of excited roots per spin. All four strength columns are
in units of $10^{-7}$.

| Roots per spin | SS | TT | Interference | Total | SOC-only spread, cm⁻¹ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.02078 | 1.21365 | 0.00000 | 1.23443 | 0.23073 |
| 4 | 0.06492 | 1.21073 | −0.40241 | 0.87325 | 0.20177 |
| 6 | 0.33533 | 1.44829 | 1.26964 | 3.05325 | 0.19002 |
| 8 | 0.33646 | 1.44878 | 1.28220 | 3.06744 | 0.18806 |

The interference changes sign between four and six roots even
though the largest singlet coupling to the first triplet stays at
59.0065 cm⁻¹. At eight roots, changing to the spatial-state average
gives $3.03914\,10^{-7}$, and omitting two-electron screening gives
$7.39067\,10^{-7}$. These figures show finite-window and operator
sensitivity. Larger windows and basis sets are needed for a
quantitative molecular prediction.

Across the twelve combinations of window and operator above, the
CPU and A100 calculations differed by at most $3.58\,10^{-16}$
in this summed strength and $8.74\,10^{-11}$ cm⁻¹ in the spread.
The maximum absolute difference in the largest singlet or triplet
coupling to the first triplet was $1.23\,10^{-8}$ cm⁻¹.

### Cost and verification scope

Write $m=o+v$ for the active MO dimension and $n_T$ for the number
of triplets. The retained real active density blocks have
$(k^2+kn_T+2n_T^2)m^2$ entries. Each pair uses $O(o^2v^2)$
workspace for the property contractions with no explicit triples.
A few expanded roots are held at once. The small complex
diagonalization has dimension $k+3n_T$. The spin-free integral,
Davidson and optional [rank-check costs](M3_ADC_EE.md) are
additional. The CPU residual check may regenerate integral blocks.
On CUDA, active pair contractions, raising, the MO transformations
of the operators and the spin expansion run on the device. The
existing restricted solver publishes host columns, copied to the
device as needed. Reference checks, nuclear and dipole integrals,
RI-SOMF fit steps, small eigensolve and reporting use the host.
The triplet solve and device integrals can dominate small runs.
No speedup is assumed.
