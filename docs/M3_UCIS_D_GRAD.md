# UHF RI-CIS(D) gradients and permanent electric dipoles

[`ucis_d_grad`](../electrolites/ucis_d_grad.py) differentiates the total
energy of a spin-conserving CIS(D) state on a conventional UHF reference.
The [restricted interface](M3_CIS_D_GRAD.md) dispatches UHF inputs
to the same implementation. Ground correlation and the vertical
excitation share the orbital lists and the fitting basis.

## Usage

```python
from pyscf import gto, scf
from electrolites import cis_d, cis_d_grad

mol = gto.M(atom="N 0 0 0; H 0 .80 .62; H .05 -.79 .60",
            basis="def2-svp", spin=1)
mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
td = mf.TDA().set(nstates=3, conv_tol=1e-9)
roots = cis_d.solve_window(td, occupied=(range(1, 5), range(1, 4)))
r = cis_d_grad.analyze(roots, state=2, auxbasis="def2-svp-ri",
                       scaling=(.333, 1.2, .43, 1.24), decompose=True)
print(r["energy"], r["gradient"], r["dipole"])
print(r["s2"], r["excitation_gradient"], r["excitation_dipole"])
print(r["parts"]["correction"]["gradient"])
```

For a GPU reference, call `scf.UHF(mol).to_gpu()` before SCF. The
benchmark enables `electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')`.
Supply a converged native UHF TDA calculation, `cis_d.solve_frozen`,
or [`cis_d.solve_window`](M3_TD_WINDOWS.md). An integer `frozen` on
the CPU means the same number of leading occupied orbitals in each spin.
For arbitrary lists give separate zero-based alpha and beta MO indices.
Absolute virtual indices include the occupied offset in that spin.
A [`pair_mask`](M3_TD_PAIR_MASK.md) is two Boolean matrices in the
selected order. One spin may have no retained singles. Both spins
still contribute to the doubles sums over the whole orbital lists.

The one-based `state` refers to the original joint UHF CIS root order,
including when the shifts change the energetic ordering. All four
coefficients default to unity. `kernel` returns the total gradient.
`dipole` and `analyze(..., gradient=False)` skip the derivative
integrals for nuclear motion. The gradient is returned in Eh/bohr,
the energy in Eh and the permanent moment in $e$ bohr.
`origin` is a point in bohr and defaults to zero.

| Fields | Meaning |
|---|---|
| `energy`, `gradient`, `density`, `dipole` | Total corrected state, including ground RI-UMP2 |
| `ground_energy`, `ground_gradient`, `ground_density`, `ground_dipole` | Correlated ground state |
| `excitation`, `excitation_gradient`, `difference`, `excitation_dipole` | Excited minus ground results |
| `cis`, `correction`, `mp2` | Bare excitation, weighted shift and weighted ground correlation |
| `components`, `mp2_components` | Unweighted CIS(D) terms in CTss, CTos, CUss, CUos order and the same- and opposite-spin MP2 energies |
| `s2`, `reference_s2` | $\langle S^2\rangle$ for the CIS vector and UHF determinant |
| `ri_gradient`, `ground_ri_gradient` | Explicit derivatives of the fitted integrals and metric at fixed orbitals |
| `parts` | Optional `uhf`, `mp2`, `cis` and `correction` contributions, each with energy, density, dipole and (if requested) gradient |

Each density has shape `(2, nao, nao)` in alpha, beta order on the
reference device. Other array results are NumPy arrays. The static
moment includes the nuclei and equals the negative derivative of the
total energy with respect to a uniform electric field. A common
one-body perturbation measures the sum of the spin densities. Applying
opposite signs measures their difference. `excitation_dipole` is the
change in permanent moment. This API does not compute corrected
transition moments or oscillator strengths. To change the coefficients
rerun `analyze` on the same root set. The energy-only `cis_d.rescale`
rejects records with derivatives to prevent stale densities.

## Spin-resolved pairs

The [energy implementation](M3_CIS_D.md#unrestricted-references)
and [Rhee and Head-Gordon, Eqs. (3)–(10), (21)–(26)](https://digital.library.unt.edu/ark:/67531/metadc925761/m2/1/high_res_d/949213.pdf#page=7)
give the spin-orbital starting point. The
[ORCA 7 manual, Section 5.7.10](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html#double-hybrid-functionals-and-doubles-correction)
specifies the four scale factors and the full CIS shift $\lambda=1$.
For $b=(b_\alpha,b_\beta)$, $b^Tb=1$, the energy here is

$$
 E_I=E_{\rm UHF}+\sum_{k=\rm ss,os} c_{T,k} E_{{\rm MP2},k}
       +\omega_I+\Delta_I,\qquad
 \Delta_I=\sum_k(c_{T,k}T_{I,k}+c_{U,k}U_{I,k}).
$$

Let $B_s^P$ denote orthogonalized three-center factors for the selected
MOs of spin $s$, and $L_s^P$ their occupied-virtual block. Define

$$
 \begin{aligned}
 Q^P &= \sum_s L_s^P:b_s,\qquad
 H_s=\sum_P (Q^P L_s^P-L_s^P b_s^T L_s^P), \\
 M_s^P &= b_s b_s^T L_s^P + L_s^P b_s^T b_s,\qquad
 Z_s^P=b_s B_{s,vv}^P-B_{s,oo}^P b_s.
 \end{aligned}
$$

Use $(XY)_{ijab}=\sum_P X^P_{ia}Y^P_{jb}$ and $X\otimes Y$ for the
uncontracted product of two matrices. The
[blocked derivative](../electrolites/_ucisd_pair_response.py)
uses all four ordered spin combinations $(s,q)$. With
$\mathcal A=1-\delta_{sq}P_{ab}$, where $P_{ab}$ exchanges the virtual
indices only for equal spins, form

$$
 \begin{aligned}
 D &= \epsilon_a^s-\epsilon_i^s+\epsilon_b^q-\epsilon_j^q,\qquad
 G=(L_s L_q),\qquad t=-\mathcal A G/D, \\
 R &= \mathcal A[(Z_s L_q)+(L_s Z_q)],\qquad X=R/(D-\omega), \\
 I &= H_s\otimes b_q-(L_s M_q).
 \end{aligned}
$$

The ordered contribution to the three energies in channel $k$ is

$$
 E_{{\rm MP2},k}\mathrel{+}=\tfrac12 G:t,\quad
 T_k\mathrel{+}=I:t,\quad U_k\mathrel{-}=\eta R:X,\qquad
 \eta_{\rm ss}=\tfrac14,\quad\eta_{\rm os}=\tfrac12.
$$

For equal spins $G:t=(\mathcal A G):t/2$. Each unlike-spin order
contributes half the MP2 and direct energies of that unordered pair.
The two indirect terms are distinct. The shared $Q^P$ couples the
spins even in a term classified by a like-spin pair.


## Reverse derivatives

Writing $\bar Z$ for the derivative with respect to $Z$, the explicit
excitation-energy derivative $s_\omega$ and direct numerator source are

$$
 s_\omega=-\sum_{s,q}\eta c_{U,k}\,X:X,\qquad
 \bar R=-2\eta c_{U,k}X .
$$

For the indirect and ground terms take
$\bar t=c_{T,k}I+c_{{\rm MP2},k} G/2$.
Under reversal of the pair order the indirect numerator becomes
$I^{\rm rev}=b_s\otimes H_q-(M_s L_q)$. Form
$V=-(\bar t+\bar t^{\rm rev})/D$. To differentiate *both* Fock blocks
of each denominator, combine the two orders on the second index with

$$
 D^{q}_{jl}\mathrel{-}=\sum_{iab}V_{ijab}t_{ilab},\qquad
 D^{q}_{bc}\mathrel{+}=\sum_{ija}V_{ijab}t_{ijac}.
$$

Use the same update with $(V,t)=(2\eta c_{U,k}X,X)$ for the direct term.
Symmetrize the resulting occupied and virtual blocks. These are full
matrices, including within a degenerate set. Replacing them by only
their diagonal loses the orbital response unless the missing parts
are accounted for elsewhere.

For raw AO three-center integrals $A_s$ and metric $J=LL^T$ let
$B_s=L^{-1}A_s$ before MO transformation. After reversing the MO
transformation, define $\Gamma_s=L^{-T}\bar B_s$ and
$\Lambda=\sum_s\Gamma_s(J^{-1}A_s)^T$ with flattened AO pairs.
Only the spin **sum** is required to be symmetric. The explicit
[RI derivative](../electrolites/_cisd_ri.py) is

$$
 \sum_s\Gamma_s:dA_s-\tfrac12\Lambda:dJ.
$$

The common metric enters once. The derivative of the MO transformation
also contributes to the orbital source below.

### Joint CIS and orbital response

On the retained joint singles basis solve

$$
 (A-\omega)w=-(1-bb^T)\bar b,\qquad b^Tw=0,\qquad
 u=(1+s_\omega)b+w .
$$

The correction contributes through both the root and its vector.
The parent derivative is $u^T(dA)b$. Embed both vectors in the
full spin-specific singles spaces, with zeros on every excluded pair.
Writing $O_s,V_s$ for the complete occupied and virtual coefficient
matrices, set $T_s(b)=V_sb_s^TO_s^T$ and
$G_s[T]=J[T_\alpha+T_\beta]-K[T_s]$. Differentiating
$\sum_s T_s(u):G_s[T(b)]$ supplies the parent orbital source and
explicit two-electron derivatives. Its Fock terms add
$-\operatorname{sym}(b_su_s^T)$ and
$\operatorname{sym}(b_s^Tu_s)$ to the occupied and virtual blocks
of $D^s$. Here $\operatorname{sym}(a)=(a+a^T)/2$.

Define $Y_s$ by $dE=Y_s:\kappa_s$ for $dC_s=C_s\kappa_s$ on the
explicit orbital terms. Within either the occupied or virtual space,
let $B=Y/2+\operatorname{diag}(\epsilon)D$. When two orbitals have
different singles patterns or different membership in the doubles
lists, add $(B_{ij}-B_{ji})/(\epsilon_j-\epsilon_i)$ to $D_{ij}$.
Check stationarity for every equivalent pair without forming an
inverse gap. This is the [fixed canonical window](M3_TD_WINDOW_GRAD.md)
response separately for each spin.

Transform the adjusted blocks $D$ to the AO basis. With
$Z_s=\operatorname{sym}(V_s z_s O_s^T)$ solve the coupled system

$$
 (\epsilon_a^s-\epsilon_i^s)z_{ai}^s+
  2(V_s^T G_s[Z]O_s)_{ai}
 =-\left(Y_{vo}^s-(Y_{ov}^s)^T+2V_s^T G_s[D]O_s\right)_{ai}.
$$

Thus the relaxed correction density is $D^r=D+Z$ and the total
density is $P^0+D^r$, where $P_s^0=O_sO_s^T$. The overlap derivative
enters as $-W:dS$ with

$$
 W=\sum_s\operatorname{sym}\left(
 \tfrac12 C_sY_s C_s^T+C_s\operatorname{diag}(\epsilon_s) C_s^T
 S(P_s^0+D_s^r)+ C_s C_s^T G_s[D^r] P_s^0\right).
$$

For nuclear derivatives the ordinary UHF terms use the relaxed
density to first order. Polarize the transition term using
$T_\pm=(T(b)\pm T(u))/2$. Evaluate the difference of the two
quadratic contractions, each with its symmetric and antisymmetric
parts. Include nuclear repulsion once and add the explicit RI
derivative. Ground and uncorrected excited-state derivatives reuse
the same equations with the corresponding sources removed.

## Limits and cost

Use a complete, real, canonical molecular UHF basis in vacuum, with
spherical all-electron AOs and conventional reference J/K. Only the
doubles use RI. The two occupation patterns and selected canonical
indices must stay fixed in a neighborhood of the geometry or field.
The implementation assumes a positive occupied-virtual gap in each
spin, an isolated positive CIS root, a nonsingular orbital response
and a well-conditioned fit. It checks the coupled residual, the
canonical Fock matrix and the selected root. Defaults reject a CIS
gap below $10^{-6}$ Eh, inequivalent orbital gaps within $10^{-7}$
Eh and shifted pair poles within $10^{-8}$ Eh. Check the conditioning
when a perturbation approaches a crossing. A root's spin expectation
can differ from the reference even if the occupation counts agree.

The derivative diagonalizes a dense selected CIS matrix, with
$O(m^2)$ storage and $O(m^3)$ work for $m$ retained pairs, even if
the original roots were obtained iteratively. The pair contractions
block the first occupied index. The transformed fit and its adjoints
are in core. The memory check uses `max_memory` in MB or the reference
setting and, on GPU, available device memory. The response equations
use **all** occupied-virtual rotations of both spin sets. A small
singles mask alone does not make a large doubles space inexpensive.

## Independent derivatives

Run from the repository root with PySCF. The GPU runs also need
GPU4PySCF and CuPy. Commands using brace expansion assume Bash.

```bash
python -m pytest -q tests/test_ucis_d_grad.py
python -m pytest -q tests/test_ucis_d_grad_gpu.py
python -m benchmarks.ucis_d_grad --all
python -m benchmarks.ucis_d_grad --basis def2-svp --all {nh2,ch2}-full-{1,2,3}-{full,scs}
python -m benchmarks.ucis_d_grad --basis sto-3g --determinant --all \
  nh2-full-1-full nh2-both-1-scs ch2-mask-2-scs ch2-core-1-full \
  nh2-full-1-{ctss,ctos,cuss,cuos} ch2-mask-2-{ctss,ctos,cuss,cuos}
python -m benchmarks.ucis_d_grad --gpu --fast-jk --solver iterative
python -m benchmarks.ucis_d_grad --gpu --fast-jk --solver iterative --all \
  nh2-full-3-scs ch2-mask-2-scs nh2-both-1-scs
python -m benchmarks.ucis_d_grad --basis def2-svp --solver iterative dimer-frozen-2-scs
python -m benchmarks.ucis_d_grad --solver iterative tbu-full-3-full
python -m benchmarks.ucis_d_grad --solver iterative --step .001 tbu-full-3-full
python -m benchmarks.ucis_d_grad --parent-probe --basis sto-3g
python -m benchmarks.ucis_d_grad --parent-probe --basis 6-31g
```

The [benchmark](../benchmarks/ucis_d_grad.py) reoptimizes the UHF
orbitals and CIS roots at each perturbation, with initial SCF
thresholds $10^{-11}$ and $10^{-8}$, followed by a commutator target
of $2\times10^{-13}$. It matches signed transition densities across
both spin channels with the cross-geometry AO overlap, taking the
absolute value only after the sum. It requires an overlap of at
least 0.99 and no competing score above 0.5.

Ground RI-UMP2 comes from PySCF `dfump2.kernel` on the converged
orbitals, copied to the host for GPU checks. The shift comes from
`cis_d.analyze` or, in `--determinant` mode, the independent
[explicit determinant Hamiltonian](../benchmarks/td_window_fci.py).
Use centered slopes at $h$ and $h/2$ and take
$(4D_{h/2}-D_h)/3$. The default $h$ is 0.0005 bohr, with one tenth
that value for fields and AO operators. The same symmetric random
one-electron operator is tested with equal and opposite signs in
the two spins. Directional runs use one nuclear displacement and
the z field alongside both AO tests. Full runs use every nuclear
axis and all three fields.

The table gives maximum absolute errors over the total, ground,
excitation and all four additive pieces in atomic units. The
default 6-31G cases use doublet NH₂ and triplet CH₂ with
`def2-svp-ri`. They include frozen, core, virtual, unequal and
permuted two-sided windows, arbitrary pair masks and each spin
alone in the singles problem.

| Controls | Nuclear | Field | Common AO | Spin-odd AO |
|---|---:|---:|---:|---:|
| 11 CPU cases, all axes | 2.91e-10 | 2.69e-9 | 6.77e-10 | 5.39e-10 |
| 11 A100 cases, iterative roots, directional | 2.90e-10 | 2.72e-9 | 1.97e-9 | 1.96e-9 |
| 3 A100 cases, iterative roots, all axes | 5.74e-10 | 1.85e-9 | 5.77e-10 | 1.55e-9 |
| 12 CPU determinant cases, STO-3G, all axes | 1.47e-10 | 8.50e-10 | 3.33e-10 | 5.53e-10 |
| 12 CPU cases, def2-SVP, all axes | 3.84e-10 | 2.27e-9 | 1.06e-9 | 1.08e-9 |
| NH₂–water, def2-SVP, 654 pairs, CPU and GPU | 8.40e-10 | 6.99e-9 | 5.64e-9 | 3.29e-9 |
| tert-butyl, 6-31G, 1,237 pairs, CPU and GPU | 1.11e-9 | 4.81e-8 | 2.59e-9 | 2.20e-9 |

Repeat the two larger cases with `--gpu --fast-jk`. The maximum
CPU–GPU differences in total energy, gradient and dipole were
$4.62\times10^{-13}$, $2.19\times10^{-11}$ and $5.45\times10^{-11}$
across the 11 small cases and $4.84\times10^{-13}$,
$7.77\times10^{-11}$ and $8.42\times10^{-11}$ across the two larger
ones. The first tert-butyl root has a gap of $2.08\times10^{-7}$ Eh
and triggered the guard on both devices. The table uses root 3,
with a gap of $1.97\times10^{-3}$ Eh. Its largest CPU field
difference occurs mainly in the UHF term. Doubling the step reduced
the largest field difference to $4.74\times10^{-9}$.

The tests also check the RHF singlet and triplet limits, exchange
of the two spins, phase invariance, a charged origin shift, separate
spin traces, one retained pair, a degenerate Fock-block rotation,
native frozen CIS and isolated CT and CU terms. GPU checks forbid
host fallback of the derivative contractions and compare the ground
gradient against the independent DF-MP2 implementation.

### Native PySCF CIS comparison

For the bare CIS gradient the default native UHF CPHF solve on
NH₂/STO-3G left a maximum preconditioned residual of $3.52\times10^{-6}$
even with `cphf_conv_tol=1e-11`. The gradient differed by
$6.05\times10^{-7}$ Eh/bohr. The `--parent-probe` control changes
only the Krylov linear-dependence cutoff from $10^{-13}$ to $10^{-24}$,
reducing these to $1.72\times10^{-10}$ and $3.67\times10^{-12}$.
Explicit dense solution of the same system gives
$9.54\times10^{-17}$ and $3.06\times10^{-12}$. For both molecules
and both bases the largest dense-solve gradient difference was
$7.09\times10^{-12}$. Production code checks its own unpreconditioned
residual and leaves PySCF unchanged.

## ORCA 7.0.0 energy slopes and residuals

The archived controls use NH₂ and CH₂, def2-SVP and def2-SVP/C,
all occupied and virtual orbitals, no COSX, and the first three
spin-conserving roots. The independent total is the separate
RI-UMP2 total energy plus `CIS_Energies.totalEnergy - e0`.
`DCorr 0` isolates the parent. `DCorr 4` gives the corrected
excitation. The scaled controls use `SCSPar 0.333,1.2,0.43,1.24` and
separately set `Pt .333` and `Ps 1.2` in RI-SCS-MP2, following the
[MP2 manual](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/MP2.html).
The four unit vectors in scale space have independent inputs. For
the two indirect channels use the matching same- or opposite-spin
ground energy, and for the direct channels use UHF. Across all
displacements the recombined correlations reproduce the unscaled
and scaled MP2 and CIS(D) energies within $3.63\times10^{-13}$ and
$4.82\times10^{-12}$ Eh, respectively.

The [collector](../benchmarks/ucis_d_grad_orca.py) checks the echoed
input, convergence, field and origin, occupation windows, spin
coefficients, root indices, labels, dominant pairs and spin
expectations. NH₂ has printed multiplicities 2, 2, 4 and spin
expectations 0.760277, 0.764359, 2.558812. Its property file labels
all three roots with the reference multiplicity 2. The dominant
pairs are 3β→4β, 2β→4β, 3β→5β for NH₂ and 2β→3β, 2β→4β, 4α→5α
for CH₂, using the ORCA indices. The minimum dominant weight in
the primary sweep is 0.757902 and the minimum spacing among the
three roots is 0.0025568 Eh.

Each molecule and method has a center and four displacements per
Cartesian coordinate and field, with $h=0.001$ bohr and
$h_F=0.0001$ au. The primary sweep uses `TRAH` and
`ConvCheckMode 0` with 12 inputs at each point, 1,176 runs.
A second sweep uses the default SCF convergence test and six
inputs per point, 588 runs. It omits the one-channel controls.
Tight Davidson limits are `ETol 1.e-15`, `RTol 1.e-16`. The loose
control uses `ETol 1.e-12`, `RTol 1.e-10` for the unscaled shift.
The table shows maximum absolute analytic versus energy-slope
differences in atomic units. The energy column uses the center.

| Sweep | Roots × scalings | Energy | Gradient | Dipole |
|---|---:|---:|---:|---:|
| TRAH, tight, total | 36 | 2.15e-9 | 1.07e-8 | 1.93e-7 |
| TRAH, tight, shift alone | 36 | 1.05e-9 | 7.25e-9 | 1.96e-7 |
| TRAH, loose, total | 6 | 5.50e-8 | 1.54e-6 | 1.16e-5 |
| Default SCF test, tight, total | 12 | 8.67e-9 | 2.93e-7 | 4.21e-6 |

The CPU and GPU totals for all 42 rows of the primary comparison
agree to $4.20\times10^{-13}$ Eh, $5.46\times10^{-11}$ Eh/bohr
and $2.65\times10^{-11}$ $e$ bohr. These are comparisons with
external energy slopes. No external analytic derivative is assumed.

### Separating two convergence effects

1. **SCF.** The [ORCA SCF manual](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/scf.html)
   describes the energy and all-criteria checks. An additional 45
   inputs vary only the SCF controls at the centers and along N or C
   y and field x. For the unscaled NH₂ root 3 excitation dipole x,
   the analytic value minus the slope is $-3.375\times10^{-6}$ with
   the default energy check. Changing only to `ConvCheckMode 0` gives
   $+7.250\times10^{-7}$. Adding `TolX 1.e-11` leaves that value
   unchanged. Using `NoSOSCF` with the all-criteria check gives
   $-7.677\times10^{-7}$ and `TRAH` gives $+4.326\times10^{-9}$
   in this separate control. The corresponding largest printed last
   orbital gradients fall from $1.16\times10^{-7}$ to
   $9.55\times10^{-12}$. Rediagonalizing CIS on the *same* default
   orbitals changes the x slope by only $1.36\times10^{-10}$.
2. **CIS vectors.** The [replay](../benchmarks/ucis_d_grad_vectors.py)
   reads both spin MO sets and the full signed CIS vectors at
   22 points in each sweep, in each of the two Davidson settings.
   It evaluates the response action and RI pairs independently,
   then repeats with eigenvectors rediagonalized at the very same
   orbitals. The tight vectors also predict the other scale inputs.
   The 660 corrected excitation energies from saved vectors differ
   from the corresponding ORCA results by at most $9.55\times10^{-11}$
   Eh. The largest true residual norm is $2.91\times10^{-7}$ for
   tight and $7.75\times10^{-6}$ for loose settings. Its **square**
   agrees with the printed maximum residual norm within
   $4.54\times10^{-13}$ at all 88 exports. For the unscaled TRAH NH₂
   root 2 excitation dipole y the tight discrepancy is
   $+1.616\times10^{-7}$, and rediagonalization alone gives
   $+1.620\times10^{-7}$. The loose root 3 discrepancy
   $+1.150\times10^{-5}$ is likewise reproduced at fixed orbitals.

The two controls distinguish the sensitivity to SCF stopping and to
the CIS vector for these calculations. They do not establish how
other ORCA versions implement the solvers.

### Reproduction

The following commands use the JSON and compressed orbital/vector
archives in [benchmarks/data](../benchmarks/data).

```bash
python -m benchmarks.ucis_d_grad_orca
python -m benchmarks.ucis_d_grad_orca --gpu --fast-jk
python -m benchmarks.ucis_d_grad_orca --energy-check
python -m benchmarks.ucis_d_grad_vectors
python -m benchmarks.ucis_d_grad_vectors --energy-check
```

To rerun with a local ORCA 7.0.0 installation, choose new directories.
Set `ORCA_PATH` to the directory containing the executables.

```bash
python -m benchmarks.ucis_d_grad_orca --write trah
python -m benchmarks.ucis_d_grad_orca --write energy --energy-check
python -m benchmarks.ucis_d_grad_orca --write-scf pilot
for folder in trah/*/*/* energy/*/*/* pilot/*/*; do
  (cd "$folder" && "$ORCA_PATH/orca" calc.inp >calc.out) || exit 1
done
python -m benchmarks.ucis_d_grad_orca --collect trah > trah.json
python -m benchmarks.ucis_d_grad_orca --collect energy --energy-check > energy.json
python -m benchmarks.ucis_d_grad_orca --collect-scf pilot > pilot.json
for folder in {trah,energy}/nh2/{full,loose}/{center,{g1,f0,f1}-{0,1,2,3}} \
              {trah,energy}/ch2/{full,loose}/{center,{g2,f2}-{0,1,2,3}}; do
  (cd "$folder" &&
   echo '{"MOCoefficients":true,"BasisSet":true,"1elIntegrals":["S"]}' > calc.json.conf &&
   "$ORCA_PATH/orca_2json" calc.gbw > export.out) || exit 1
done
python -m benchmarks.ucis_d_grad_vectors --collect trah --archive trah.npz
python -m benchmarks.ucis_d_grad_vectors --collect energy --archive energy.npz --energy-check
python -m benchmarks.ucis_d_grad_vectors --archive trah.npz
python -m benchmarks.ucis_d_grad_vectors --archive energy.npz --energy-check
```

The vector collector specifically checks this 7.0.0 binary layout
and uses the checked-in energies and solver diagnostics as controls.
Independent runs can differ in their last digits and Davidson cycle
counts. Inspect any mismatch against the freshly collected JSON
before replacing a control.
