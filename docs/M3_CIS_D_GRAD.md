# Total RI-CIS(D) gradients and permanent electric dipoles

[`cis_d_grad`](../electrolites/cis_d_grad.py) differentiates a singlet or
triplet on a conventional closed-shell RHF reference. The excited-state
energy includes the ground-state correlation

$$
 E_I = E_{\rm RHF} + c_{T,\rm ss} E_{\rm MP2,ss}
       + c_{T,\rm os} E_{\rm MP2,os}
       + \omega_I + \Delta_I,\qquad
 \Delta_I = c_T\cdot T_I+c_U\cdot U_I .
$$

Here $\omega_I$ is the bare CIS excitation. The four coefficients and
the RI fit are shared with [`cis_d.analyze`](M3_CIS_D.md). All
coefficients default to 1. The two $c_T$ values also scale the
ground-state MP2 pairs. This choice specifies the reference energy when
using custom coefficients.

## Usage

```python
from pyscf import gto, scf
from electrolites import cis_d, cis_d_grad

mol = gto.M(atom="O 0 0 0; H .05 .76 .60; H 0 -.81 .56", basis="def2-svp")
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
td = mf.TDA().set(nstates=3, singlet=False)
roots = cis_d.solve_window(td, occupied=range(1, mol.nelectron//2))
r = cis_d_grad.analyze(roots, state=2, auxbasis="def2-svp-ri",
                       scaling=(.333, 1.2, .43, 1.24), decompose=True)
print(r["energy"], r["gradient"], r["dipole"])
print(r["parts"]["correction"]["gradient"])
```

Use `mf = scf.RHF(mol).to_gpu()` before running SCF for GPU execution.
The A100 benchmarks use `electrolites.patch('fastj', 'fastk', 'fastjk',
'fasttdejk')`. The projected CIS equation, RI fit and contractions,
orbital adjoint and derivative integral contractions stay on the SCF
backend. Small results and the position integral use the host.
AO densities stay in NumPy or CuPy.

Use a one-based index in the original CIS order. Inputs include native
restricted TDA, `cis_d.solve_frozen` or a
[canonical window](M3_TD_WINDOW_GRAD.md). The occupied and virtual
lists define both MP2 and CIS(D) pair sums. A `pair_mask` changes only
the CIS eigenproblem. Even a row with no retained singles belongs
to the correlated space if its orbital is listed. The complete RHF
density and every occupied–virtual rotation enter the RHF adjoint.

| Output | Meaning |
|---|---|
| `energy`, `gradient`, `density`, `dipole` | Total $E_I$ (Eh), nuclear gradient (Eh/bohr), relaxed spin-summed AO density, permanent dipole ($e$ bohr) |
| `ground_energy`, `ground_gradient`, `ground_density`, `ground_dipole` | Matching RI-MP2 ground state with the same orbitals and $c_T$ |
| `excitation`, `excitation_gradient`, `difference`, `excitation_dipole` | Excited state minus ground state for each property |
| `cis`, `correction`, `mp2` | $\omega_I$, $\Delta_I$ and scaled ground correlation, in Eh |
| `components`, `mp2_components` | Unscaled $T_{\rm ss},T_{\rm os},U_{\rm ss},U_{\rm os}$ and MP2 ss, os |
| `ri_gradient`, `ground_ri_gradient` | Explicit three-center and auxiliary metric contributions at fixed orbitals |
| `parts` | With `decompose=True`, separate `rhf`, `mp2`, `cis` and `correction` contributions, each containing energy, density, dipole and optionally gradient |

`kernel(roots, state=2, ...)` returns the total gradient.
`dipole(roots, state=2, ...)` and `analyze(..., gradient=False)` skip
all nuclear integral derivatives. The optional `origin` is a Cartesian
point in bohr, defaulting to zero. With $P_I$ the relaxed total density
and $r_o=r-o$, the static moment is

$$
 \mu_I=-\partial E_I/\partial {\cal E}
       = \sum_A Z_A (R_A-o) - {\rm tr}(P_I r_o).
$$

`excitation_dipole` is a difference of permanent moments.
No ground-to-excited transition matrix element or correction to
oscillator strengths is computed here.

## Derivatives

### Pair energies and denominators

[Rhee and Head-Gordon, Eqs. (3)–(10) and (21)–(26)](https://digital.library.unt.edu/ark:/67531/metadc925761/m2/1/high_res_d/949213.pdf)
give the spin-resolved energy expressions. We differentiate the
[spatial implementation](M3_CIS_D.md#definition-and-spin-conventions).
The singlet/triplet sign $s$ is $+1/-1$. Write $b=\sqrt{2}X$ with
$b:b=1$ and $L^P=B^P_{ov}$ for the OV block of the fitted integrals.
Let $(X Y)_{ijab}=\sum_P X^P_{ia}Y^P_{jb}$ denote a pair product and
$P_{ab}$ interchange the virtual indices. Define

$$
 G=(L L),\quad I_{\rm ss}=(1-P_{ab})G,\quad I_{\rm os}=G,\quad
 D_{ijab}=\epsilon_a+\epsilon_b-\epsilon_i-\epsilon_j,\quad
 t_\sigma=-I_\sigma/D .
$$

$E_{\rm MP2,\sigma}=G:t_\sigma$. To combine the three indirect terms
use $M^P=bb^T L^P + L^P b^T b$ and

$$
 O_\sigma=(1+s)G-\eta_\sigma P_{ab}G,\quad
 (\eta_{\rm ss},\eta_{\rm os})=(1,s),\qquad
 r_{ijab,\sigma}=(O_\sigma b)_{ia} b_{jb}-(L M)_{ijab}.
$$

$T_\sigma=t_\sigma:r_\sigma$ includes V3 in the first term and XI
and XE in the second. For the direct terms put
$d^P=bB^P_{vv}-B^P_{oo}b$, $F=(d L)+(L d)$,
$R_{\rm ss}=(1-P_{ab})F$, $R_{\rm os}=(d L)+s(L d)$.
With $x_\sigma=(D-\omega)^{-1}R_\sigma$ and
$(\alpha_{\rm ss},\alpha_{\rm os})=(1/4,1/2)$,

$$
 U_\sigma=-\alpha_\sigma R_\sigma:x_\sigma,\quad
 \delta U_\sigma=-2\alpha_\sigma x_\sigma:\delta R_\sigma+
  \alpha_\sigma x_\sigma:(\delta D-\delta\omega)x_\sigma .
$$

The unshifted term uses
$\delta t_\sigma=-D^{-1}(\delta I_\sigma + \delta D\,t_\sigma)$.
The adjoint of $t_\sigma$ is $c_{T,\sigma}(G+r_\sigma)$ for the
excited state and $c_{T,\sigma}G$ for the ground state.

$\delta D$ acts on four legs by the full perturbations
$+\delta F_{vv}$ on each virtual and $-\delta F_{oo}$ on each occupied.
Differentiating the inverse before evaluating it in the canonical basis
keeps off-diagonal elements and has a finite equal-energy limit.
[The pair code](../electrolites/_cisd_pair_response.py) folds the
first-pair contribution onto the second by simultaneous exchange of
$(i,a)$ and $(j,b)$. Two-occupied, two-virtual arrays are blocked by
`block_size` first occupied indices. Reverse contractions give $\bar B$,
$\bar b$, $\bar\omega$ and two symmetric Fock blocks.

### Parent CIS and reference orbitals

Let $A$ be the conventional CIS matrix on the retained pairs. The
correction is nonstationary with respect to $b$. Solve

$$
 (A-\omega)y=-(1-bb^T)\bar b,\qquad b^T y=0,\qquad
 u=(1+\bar\omega)b+y .
$$

The explicit CIS contribution is $u^T(\delta A)b$. The $1+\bar\omega$
includes the bare root and the shift of the direct resolvent. Use the
projected eigensystem to invert on the orthogonal complement and check
the spectral gap, including unrequested roots. Expand $u,b$ by zeros
before taking orbital derivatives. The CIS Fock blocks add
$-\mathrm{sym}(u b^T)$ and $+\mathrm{sym}(u^T b)$, with
$\mathrm{sym}(X)=(X+X^T)/2$. The bilinear transition kernel is
$2J-K$ in the singlet and $-K$ in the triplet. Polarize the existing
quadratic TDA gradient with the transitions of $(b+u)/\sqrt8$
and $(b-u)/\sqrt8$ to obtain its explicit nuclear derivative.

Denote the resulting Fock adjoints by $D_o,D_v$ and the direct orbital
derivative by $Y$, with $\delta C=C\,K$ and orbital work $Y:K$.
$Y$ includes both transition factors and the response of the RI factors
to the complete orbitals. For each diagonal sector $p=o,v$, set
$Q_p=Y_{pp}/2+\mathrm{diag}(\epsilon_p)D_p$. For two orbitals with
different CIS mask rows (columns for virtuals) or different membership
of the correlated list, add to $D_p$

$$
 \delta D_{ij}^{\rm can}=(Q_{ij}-Q_{ji})/(\epsilon_j-\epsilon_i).
$$

Equivalent orbitals have invariant rotations, checked through the
antisymmetric residual. The code rejects small gaps between inequivalent
orbitals. No localized or empirically shifted donor model enters.

Let $O,V$ be the occupied and virtual coefficients,
$D=O D_o O^T+V D_v V^T$ after these additions,
and ${\cal G}(P)=J(P)-K(P)/2$. The full RHF adjoint is

$$
 (\epsilon_a-\epsilon_i)z_{ai}
 + 2[V^T{\cal G}(VzO^T+Oz^TV^T)O]_{ai}
 = -[Y_{vo}-Y_{ov}^T+4V^T{\cal G}(D)O]_{ai}.
$$

$D_{\rm rel}=D+\mathrm{sym}(VzO^T)$ and $P_I=2OO^T+D_{\rm rel}$.
For the overlap term $-W:S'$ the diagonal blocks before symmetrization
are $Y_{pp}/2+\{\epsilon_p,D_p\}/2$ with an additional
$2\epsilon_o+2O^T{\cal G}(D_{\rm rel})O$ in the occupied block.
The VO block is $Y_{ov}^T+z\epsilon_o$ and the OV block is zero.
Transform to AO and symmetrize. The matching MP2 ground state uses the
same procedure with all CIS terms omitted. Optional decomposition solves
the [parent adjoint](M3_TD_WINDOW_GRAD.md) separately.

### The auxiliary metric

[Lee and Head-Gordon, Eqs. (11)–(17) and (22)](https://doi.org/10.1021/acs.jctc.8b00731)
describe the RI factorization and orbital variation used for MP2.
For raw three-center integrals $A_{P,pq}$ and metric $J=LL^T$,
$B=L^{-1}A$. With $\Gamma=L^{-T}\bar B$, $C_J=L^{-T} B$,
$\Lambda=\mathrm{sym}(\Gamma C_J^T)$, the explicit RI derivative is

$$
 \Gamma:A' - \tfrac12 \Lambda:J'.
$$

An orthogonal auxiliary rotation cancels in every pair product.
[The RI code](../electrolites/_cisd_ri.py) checks the antisymmetric
part before symmetrizing. Both primary centers and the auxiliary center
move. Retaining one unrestricted MO index gives the orbital derivative
$Y_{ij}^{\rm RI}=2\sum_{Pk}B^P_{ik}\bar B^P_{jk}$, including rotations
into orbitals absent from the correlated window.

## Domain and costs

Use real canonical RHF, all-electron molecular spherical bases in vacuum,
a positive orbital gap and an isolated positive TDA root. The Coulomb
metric must admit full-rank Cholesky. The same API dispatches a
spin-conserving [UHF calculation](M3_UCIS_D_GRAD.md) to the unrestricted
implementation. Both exclude KS, fitted reference J/K, full $X,Y$
response, solvent, degenerate root
manifolds and derivatives of discrete window changes. A window crossing
or state swap requires a fresh state assignment.

The derivative builds a dense projected CIS matrix even for an iterative
parent solve. For $m$ retained singles the spectral solve takes
$O(m^2)$ storage and $O(m^3)$ work. The fit stores three-index factors
with one complete and one active MO index. `workspace_mb` is an
incremental estimate, checked against `max_memory` and free GPU memory.
`block_size` controls the pair contractions only. `root_residual`,
`cis_residual`, `rotation_residual` and `orbital_residual` bound separate
stationarity equations. Check `min_abs_denominator`, `root_gap` and
`occupied_min_gap` / `virtual_min_gap` before interpreting a large
response. A missing gap indicates no competing orbital pair or root.

## Numerical checks

[The independent finite differences](../benchmarks/cis_d_grad.py)
rebuild the RHF orbitals, projected CIS eigenvectors, RI fit and pair
energies at every perturbation. They call `cis_d.analyze` and the
separate PySCF `dfmp2.kernel` with the same lists of orbitals. For GPU
benchmarks this independent MP2 energy check runs on a host copy of
the GPU-optimized orbitals. Each displaced state must retain at least
0.99 transition-density overlap and have no competing overlap above
0.5. The centered slopes at $h$ and $h/2$ give a fourth-order
Richardson derivative. Nuclear steps use $h=0.0005$ bohr, field and
symmetric AO probes use $h=0.00005$ a.u. For the dipole the independent
code perturbs by $-{\bf r}$ and includes the positive nuclear term.

```bash
python -m benchmarks.cis_d_grad --all --parts
python -m benchmarks.cis_d_grad --parts --gpu --fast-jk --solver iterative
python -m benchmarks.cis_d_grad --all --parts --h2co --basis def2-svp full-t3-scs
python -m benchmarks.cis_d_grad --trimer --parts --solver auto --basis def2-svp
python -m benchmarks.cis_d_grad --solver iterative --parts --step .00025 \
    full-s1-ctss full-s1-ctos full-s1-cuss full-s1-cuos \
    mask-t1-ctss mask-t1-ctos mask-t1-cuss mask-t1-cuos
```

Maximum absolute errors across all seven outputs, including the four
additive parts, on CPU are given below. The AO probe contracts the
relaxed density with a seeded unit-norm symmetric matrix.

| System and checks | Nuclear, Eh/bohr | Dipole, $e$ bohr | AO probe |
|---|---:|---:|---:|
| H₂O/6-31G, eight cases, all 72 coordinates and 24 fields | 7.55e-10 | 2.38e-9 | 1.92e-9 |
| H₂CO/def2-SVP, scaled T3, all 12 coordinates and 3 fields | 1.88e-9 | 7.41e-9 | 3.20e-9 |
| H₂O, each spin component separately in S1 and masked T1 | 2.96e-10 | 8.76e-9 | 2.35e-9 |

For just the doubles shift $\Delta_I$ the H₂O nuclear and field maxima
in the first row were 1.80e-10 and 5.05e-11. The
[CPU tests](../tests/test_cis_d_grad.py) also differentiate synthetic
pair sums through two independently perturbed, exactly degenerate Fock
blocks and compare the relaxed ground density with PySCF's independent
`SCSDFRMP2` implementation. [GPU tests](../tests/test_cis_d_grad_gpu.py)
prevent the use of CPU gradient contractions or reference conversion.

For the eight H₂O cases with independent GPU SCF and iterative parent
roots, all-component errors on a seeded nuclear direction, the $z$
field and a symmetric AO perturbation were below 5.32e-10, 2.88e-9
and 2.70e-9. The largest CPU/GPU differences were 8.14e-12 Eh/bohr
for the full gradient and 3.68e-11 $e$ bohr for the total moment.

The def2-SVP water trimer keeps 798 pairs after freezing one occupied
orbital. This exercises automatic selection of an iterative parent
and the dense projected derivative. CPU tests for S1 and scaled T1
had nuclear, field and AO errors below 1.10e-9, 6.63e-9 and 4.69e-9
respectively, including the decomposition. With `--gpu --fast-jk`
the corresponding errors were below 1.21e-9, 1.13e-8 and 8.06e-9.
The two backends agreed within 3.30e-11 Eh/bohr and 3.31e-11 $e$ bohr
for the total gradients and dipoles.

## ORCA 7.0.0 energy derivatives

Adding `EnGrad` and `IRoot 1` to the water `full` input stops with a
warning that the analytical gradient is unavailable for CIS with doubles
correction. The external reference therefore differentiates independent
ORCA **energies**. [ORCA section 5.7.10](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
defines `DCorr`, `SCSPar` and the full shift. The ground-state
[MP2 settings](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/MP2.html)
use `Pt=.333` and `Ps=1.2` for the scaled controls.
Both the singlet and triplet results below use the six roots produced
by the archived `DCorr 4` input. This observation is specific to these
RHF jobs and version. It makes no assumption about ORCA's internal
triplet implementation.

[The benchmark](../benchmarks/cis_d_grad_orca.py) generates 49 points
for water and 61 for formaldehyde. Each point has two MP2 jobs and four
CIS(D) jobs with def2-SVP and def2-SVP/C, no frozen core and no COSX.
The four combinations use all-one or (.333, 1.2, .43, 1.24) scaling,
and one of two Davidson settings. The collector checks the echoed
input, version, convergence markers for SCF and both spin sectors,
orbital ranges, applied electric field, spin and root numbers,
energies and dominant orbital pair. The smallest leading weight was
0.8487. The smallest same-spin corrected gap was 0.00181 Eh.

For each of the 660 runs use `calc.inp` in its own directory, retaining
`calc.out` and `calc.property.txt`. The total state energy is the
MP2 total plus `CIS.totalEnergy − CIS.e0`. Nuclear and field steps are
0.001 bohr and 0.0001 a.u., each repeated at half step. ORCA's field
has the physical sign, so the negative slope gives the moment.

```bash
python -m benchmarks.cis_d_grad_orca                  # replay stored energies
python -m benchmarks.cis_d_grad_orca --gpu --fast-jk
python -m benchmarks.cis_d_grad_vectors               # replay exported vectors

# To regenerate, set work to a new scratch directory and ORCA_PATH to the binaries
python -m benchmarks.cis_d_grad_orca --write "$work"
for point in "$work"/*/*/*; do
    (cd "$point" && "$ORCA_PATH/orca" calc.inp >calc.out 2>&1) || exit 1
done
python -m benchmarks.cis_d_grad_orca --collect "$work" > "$work/energies.json"
```

Maxima over the three singlets and three triplets, both scale choices
and both backends are rounded up. The last two columns refer to the
**total** gradient and moment.

| Molecule | RTol, ETol | Total energy, Eh | Nuclear, Eh/bohr | Dipole, $e$ bohr |
|---|---|---:|---:|---:|
| H₂O | 1e-10, 1e-12 | 1.48e-7 | 7.33e-6 | 2.91e-5 |
| H₂O | 1e-16, 1e-15 | 1.66e-9 | 4.06e-8 | 4.35e-7 |
| H₂CO | 1e-10, 1e-12 | 1.10e-7 | 1.07e-4 | 1.07e-3 |
| H₂CO | 1e-16, 1e-15 | 7.15e-9 | 7.50e-8 | 7.34e-7 |

The tight-run excitation derivatives alone agreed within 8.33e-8
Eh/bohr and 7.70e-7 $e$ bohr. The ground-state maxima were 2.03e-8
and 4.14e-8 in the same units.

### Why the Davidson settings matter

The [raw vector check](../benchmarks/cis_d_grad_vectors.py) uses the
ORCA orbitals and CIS vectors at 36 points, both centers and four
displacements each for the most sensitive nuclear coordinate (water O
$y$, formaldehyde last H $x$) and the $y$ field at each cutoff.
For each point it evaluates both scaling choices at the Rayleigh
quotient of each exported normalized vector, then repeats with a
rediagonalization of the same CIS matrix at fixed ORCA orbitals.

* At the H₂CO center, the largest triplet residual was 9.98416e-6,
  whose square, 9.96835e-11, agrees with the printed 1.00e-10.
  In this sample, the printed maximum matches the **squared** Euclidean
  residual to within 4.69e-13, consistent with rounding to 12 decimals.
  All baseline jobs reported convergence on residual norm. All tight
  jobs reported convergence on **energy changes**. A printed zero in
  the tight jobs does not establish an exact eigenvector.
* At baseline the negative and positive H₂CO probes used 9 and 8
  triplet iterations, respectively, for both step sizes on both axes.
  At tighter settings all four probes on both axes used 11 iterations.
  Twenty single-setting controls used `full` at each center and all
  four $x$ fields. Changing ETol alone to 1e-15 reproduced the full
  baseline energy arrays exactly at stored precision. Changing RTol
  alone to 1e-16 switched the triplet stop to energy changes after 9
  iterations for H₂O and 10 for H₂CO.
* With the exported vectors the 432 corrected energies agree within
  6.55e-11 Eh. The corresponding slopes match within 3.40e-10 Eh/bohr
  and 2.41e-10 $e$ bohr. Replacing **only** the vectors and Rayleigh
  quotients by the diagonalized roots reproduces the large baseline
  H₂CO errors, 1.06208e-4 Eh/bohr and 1.06192e-3 $e$ bohr for scaled
  T3. The CIS energy is stationary in $b$ while its doubles correction
  has a first-order vector derivative. Opposite-field vector errors
  can therefore survive division by a small step.

To rebuild the vector archive, first check the collected energy data
against [the stored reference](../benchmarks/data/cis_d_grad_orca7.json).
Keep `calc.cis` and `calc.gbw` for the selected points, then run

```bash
for point in "$work"/{water,h2co}/{full,full-tight}/{center,f1-{0,1,2,3}} \
             "$work"/water/{full,full-tight}/g1-{0,1,2,3} \
             "$work"/h2co/{full,full-tight}/g9-{0,1,2,3}; do
    (cd "$point" &&
     echo '{"MOCoefficients":true,"BasisSet":true,"1elIntegrals":["S"]}' >calc.json.conf &&
     "$ORCA_PATH/orca_2json" calc.gbw >export.out 2>&1) || exit 1
done
python -m benchmarks.cis_d_grad_vectors --collect "$work" --archive "$work/vectors.npz"
python -m benchmarks.cis_d_grad_vectors --archive "$work/vectors.npz"
```

The binary reader checks the layout, occupations, multiplicities,
normalization and state energies against these 7.0.0 calculations.
It is specific to this set of real, full-window TDA records.
