# FIC-NEVPT3, NEVPT4(SD) and NEVPTX(SD)

`electrolites.fic_nevpt` continues FIC-NEVPT2 to higher orders for one CASCI or
CASSCF root. It shares the contracted basis, the metric and the matrix elements
of $`H`$ with [FIC-MRCI](M5_FIC_MRCI.md) and has the same size range.

## Projection and order

Use a real, normalized CAS root $`|0\rangle`$ with energy $`E_0`$.
The eight excitation classes span the vectors $`E_{pq}E_{rs}|0\rangle`$ outside
the CAS. In each block of external occupations the solver diagonalizes the
unscaled overlap, keeps eigenvalues strictly above `thresh` (default `1e-6`),
orthonormalizes the survivors, then diagonalizes the Dyall operator within
this space. Let $`B`$ collect these orthonormal directions as columns. With
$`H_D|0\rangle=E_0|0\rangle`$, $`V=H-H_D`$ and $`E_1=0`$, define

```math
D=B^\dagger(H_D-E_0)B,\qquad v=B^\dagger H|0\rangle,\qquad W=B^\dagger V B .
```

The inverse used below is that of the retained matrix $`D`$. Applying the
full-space inverse before projection would in general change the result.
By default, frozen core, correlated core and virtual Fock blocks are
diagonalized separately for the selected root. On state averages
[shared external axes](M5_FIC_NEVPT_SHARED.md) are an explicit option.
The active orbitals stay active even for occupations of zero or two.

The **default** recursion uses only the projected singles and doubles.
For $`\Psi^{(n)}=B x_n`$, the first amplitude, its updates and the energy
increments are

```math
x_1=-D^{-1}v,\qquad x_{n+1}=-D^{-1}Wx_n,\qquad E_2=v^\dagger x_1 ,
```

```math
E_{2n+1}=x_n^\dagger W x_n\ (n\ge1),\qquad
E_{2n}=x_{n-1}^\dagger W x_n\ (n\ge2).
```

FIC-NEVPT3 uses the full first-order wavefunction **within this contraction**.
At order four, FIC-NEVPT4(SD) drops triples, quadruples and the
renormalization contribution. The same restriction beyond fourth order
defines FIC-NEVPTX(SD) here. The even and odd formulas are
[ORCA 7 section 3.13.9.4, Eqs. (3.169)–(3.170)](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html#fic-nevptx-sd).
Applying the projected inverse to each new sigma vector gives the amplitude
update above. Order $`m`$ needs $`\lfloor(m-1)/2\rfloor`$ products with $`W`$.

The scalar generating function for this fixed-energy recursion is
$`-t^2 v^\dagger(D+t W)^{-1}v`$. If the series converges at $`t=1`$ with a
nonsingular denominator, it gives the FIC-CEPA(0) energy correction.
The optional `renormalize=True` instead follows the Rayleigh–Schrödinger
series in the same finite space, described below. Its converged limit
follows the FIC-MRCI eigenvalue connected to the reference, which can cease
to be the root with largest reference weight.

`make_rdm1` returns the expectation value for the normalized wavefunction
formed from $`|0\rangle+\sum_{k=1}^{\lfloor m/2\rfloor}B x_k`$. `c0` is
the reference weight, the reciprocal of its squared norm before normalization.
This density contains neither CI nor orbital response. It is not an energy
derivative and need not be size consistent.
The attribute `wavefunction_order` reports the highest included amplitude
order. [Transitions](M5_FIC_NEVPT_TRANSITIONS.md) use these normalized
vectors, including frozen pairs.

For orders three and above, `result.properties()` also computes
[one-electron energy derivatives and dipoles](M5_FIC_NEVPT_PROPERTIES.md)
at fixed orbitals, reference CI and contracted space. Its default
`kind='dyall'` includes the field dependence of the projected Dyall
operator. `kind='fixed'` keeps the gaps constant. Use `kind='expectation'`
for the same normalized state as `result.make_rdm1()`.
`result.properties().relaxed()` additionally differentiates the CASCI
root and retained contracted directions. [Static relaxation](M5_FIC_NEVPT_RELAX.md)
also includes selected orbital responses and ERI derivatives.
[State-averaged CASSCF orbitals](M5_FIC_NEVPT_STATE_AVERAGE.md)
can be reoptimized at fixed weights for a single target energy.
[Common-fit RI-FIC-NEVPT](M5_FIC_NEVPT_RI.md) adds raw three-centre
and metric derivatives and fitted nuclear gradients.

## Checks against the original definitions

### Contraction and Dyall operator

[Angeli et al. (2006)](https://doi.org/10.1063/1.2148946), Sec. II,
Eqs. (1)–(5), give the third-order expression including the term proportional
to $`E_1`$, which vanishes here. Their numerical method is **strongly
contracted** (SC). For each external spatial occupation pattern $`g`$ they
keep one normalized nonzero $`P_g H|0\rangle`$ and its Dyall expectation.
FIC keeps multiple directions in a block. [Kempfer et al. (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12020360/),
Eqs. (6)–(18), specify the spin-free generators, the projected diagonalization
and the FIC first-order amplitudes. Eqs. (19)–(25) and the surrounding text
explain the subsequent SD approximation.

`test_strong_and_full_internal_contraction` builds both spaces from determinant
vectors for BeH₂ in STO-3G, ROHF orbitals, CASCI(2,2), all electrons. The
coordinates in Å are `Be 0 0 0; H 0 .1 1.3; H .05 0 -1.4`.

| Space | External dimension | $`E_2`$ (Eh) | $`E_3`$ (Eh) |
|---|---:|---:|---:|
| SC | 41 | −0.0214536690 | −0.0081761505 |
| FIC | 124 | −0.0214537468 | −0.0081773447 |

The SC second order agrees with PySCF `mrpt.NEVPT` to within 1e-11 Eh on the
same orbitals. The SC third order here is a determinant control. The FIC
second and third orders agree with their own projected determinant matrices
to 1e-12 Eh. The difference between the two contractions is resolved.

The displayed Eq. (8) on p. 3955 of Kempfer et al. does not show an explicit
active one-body term. We include the core-dressed active one-body operator
alongside the active electron repulsion. Angeli et al., p. 054108-2,
explicitly give both terms in their active operator, as do [Sivalingam
et al. (2016)](https://doi.org/10.1063/1.4959029), Eqs. (5)–(11). The reference
residual norm $`\|(H_D-\langle H_D\rangle_0)|0\rangle\|`$ on this molecule
is 5.8e-17 Eh. Omitting the active one-body term and readjusting the constant
raises it to 1.7264e-2 Eh. This checks the interpretation of the printed
formula only. It gives no evidence that ORCA omits this operator.

### Optional renormalization through fifth order

Assume a fixed real symmetric projected Hamiltonian, an isolated reference
at $`t=0`$, invertible $`D`$, and intermediate normalization
$`\langle0|\Psi(t)\rangle=1`$. For `renormalize=True` write
$`\Psi(t)=|0\rangle+B x(t)`$ and follow the eigenvalue $`e(t)`$ originating at
zero in the block matrix

```math
K(t)=\begin{pmatrix}0 & t v^\dagger\\ t v & D+tW\end{pmatrix}.
```

Its two rows give $`e=t v^\dagger x`$ and
$`(D+tW-e)x=-t v`$. Matching powers of $`t`$ gives
$`E_n=v^\dagger x_{n-1}`$ and, for $`n\ge2`$,

```math
x_n=-D^{-1}\left(Wx_{n-1}-\sum_{k=2}^{n-1}E_k x_{n-k}\right).
```

The first two amplitudes are unchanged. Substitution gives

```math
\begin{aligned}
E_4 &= x_1^\dagger W x_2-E_2\|x_1\|^2,\\
E_5 &= x_2^\dagger W x_2-E_3\|x_1\|^2
       -2E_2\,\mathrm{Re}\langle x_1,x_2\rangle .
\end{aligned}
```

The fifth-order lines printed in Kempfer et al., Eqs. (4)–(5) on p. 3954,
lack the last cross term under these assumptions. It can be nonzero even
though $`E_1=0`$. This observation concerns only the normalized expansion.
It leaves the published fourth-order SD method and the default ORCA
recursion, which drops all these normalization terms, unchanged.

- `test_two_level_series` takes $`v=W=1`$ and $`D=2`$. The exact lower
  eigenvalue $`(2+t-\sqrt{(2+t)^2+4t^2})/2`$ gives $`E_5=-1/8`$.
  Omitting only the cross term gives zero. The default fixed-energy
  expression $`-t^2/(2+t)`$ gives $`+1/16`$.
- `test_renormalization_through_fifth_order` on the same BeH₂ geometry gives
  −0.001401142317 Eh from the first two terms and +0.000165233946 Eh from the
  cross term, for $`E_5=-0.001235908371`$ Eh. Direct diagonalization of the
  125-dimensional determinant-projected $`K(t)`$ at 32 complex points on
  each of two circles (radii 0.25 and 0.40) gives the Taylor coefficients
  through order five to 1e-10 Eh by discrete Fourier projection, independently
  of the amplitude recursion.

## Usage

```python
from pyscf import gto, scf, mcscf
from electrolites.fic_nevpt import fic_nevpt

mol = gto.M(atom='C 0 0 0.1; H 0 1.9 -0.9; H 0 -1.8 -1.0', unit='B',
            basis='cc-pvdz', verbose=0)
mc = mcscf.CASSCF(scf.RHF(mol).run(), 2, 2).run(conv_tol=1e-10)
r = fic_nevpt(mc, 4, nfrozen=1)
r.e_tot, r.energies[2:], r.cumulative
occ, orbitals = r.natural_orbitals()
fic_nevpt(mc, 9).e_tot                     # NEVPTX(SD)
```

`root` selects one of several CASCI roots. `backend='gpu'` contracts with CuPy.
The shared CASPT2 utilities import CuPy even on the CPU path. CPU runs use
NumPy contractions and can run without a CUDA device.

## Validation

The H06 solver, examples and ORCA 7.0.0 records originate in `becda31`.
The release replay uses the stored orbitals in `benchmarks/data/fic_nevpt_orca7.json`.
Run from the repository root.

```sh
python -m pytest -q tests/test_fic_nevpt.py
python -m benchmarks.fic_nevpt
python -m benchmarks.fic_nevpt gpu
python -m pytest -q -s tests/test_fic_models_gpu.py
```

The last two commands require a GPU. For all nine archived calculations,
the CPU and A100 runs give identical deviations at the precision reported by
the benchmark. The direct CPU/GPU check compares every order through seven,
the reference weight and the full AO density on BeH₂ for both choices of
`renormalize`. Maximum absolute differences were 6.60e-16 Eh for the
summed correction, 4.45e-16 in the weight and 4.11e-15 in AO density
elements. The checks below include historical controls where indicated.

| Check | Result |
|---|---|
| Orders 2 to 7 against Taylor coefficients from determinant matrices, using the corresponding scalar resolvent or eigenvalue. BeH2, BeH2⁺, NH2, H2O in STO-3G, CAS(2,1) to CAS(4,3), an excited root, frozen core, with and without renormalization | 1e-12 Eh |
| Density against the same vectors | below 1e-7 |
| Second- and fourth-order Hylleraas functionals with stationary minimum and quadratic error | 1e-11 Eh |
| MPn of H2O with singles and doubles, active orbital on a distant H atom, orders 2 to 6, from determinants | 1e-9 Eh |
| Historical check with MP2, MP3 and the S and D parts of MP4 of `cc_family`, H2O/6-31G and, with a frozen core, cc-pVDZ | 4e-11 Eh |
| Order 30 against FIC-CEPA(0) and, with renormalization, FIC-MRCI | 1e-8 Eh |
| Additivity through order four for LiH + H2, CAS(2,2) on each, CASSCF orbitals | 1e-8 Eh |
| Same with renormalization, order 4 | error of 1.7e-6 Eh, as expected |
| Rotations within core, active and virtual orbitals | 1e-9 Eh |
| ORCA 7.0.0 per order for CH2 singlet CAS(2,2) in STO-3G (to order 9) and cc-pVDZ (to 8), triplet CAS(4,4)/STO-3G (to 9), N2 CAS(6,6)/cc-pVDZ (to 7), partly with a frozen core | at most 5e-10 Eh |
| ORCA natural occupations, CH2 singlet, order 4 (both bases) and 9 | 5e-9 |

For these archived ORCA 7.0.0 cases, `WRef(C0)` matches the coefficient
$`\sqrt{c_0}`$. The largest absolute deviations on single-root cases were
4.7e-10 Eh per order, 4.1e-9 in this coefficient and 4.8e-9 in available
natural occupations.

The N₂ reference energies require care. The ORCA manual example uses
CAS(6,6)/cc-pVDZ at 1.098 Å and prints $`E_{CAS}=-109.090491750`$ Eh.
The separate historical order-five run at the stated input gave
−109.090054 Eh. Its increments previously matched to 5e-10 Eh. The archived
order-seven replay uses **different stored orbitals** at 2.07492 bohr,
with $`E_{CAS}=-109.055179490`$ Eh. `test_archived_cas_references`
reconstructs that reference to 2.1e-10 Eh by CASCI and all nine stored
reference energies to within 1e-9 Eh. The numerical comparison of increments
uses the same orbitals on both sides. It cannot adjudicate differing
reference optimizations or the printed example. A historical order-50
calculation with PySCF CASSCF orbitals agreed with FIC-CEPA(0) to 2e-11 Eh.

With two CASSCF roots in CH₂ CAS(4,4)/STO-3G the largest deviations per
order are 8.9e-8 and 5.5e-8 Eh for roots zero and one. Kempfer et al.,
p. 3955, describe using state-averaged pseudocanonical orbitals and treating
each state's Fock matrix as diagonal. Selecting
[`external_fock='shared-diagonal'`](M5_FIC_NEVPT_SHARED.md)
reproduces both roots and 18 further root records to 5e-10 Eh. The
same test distinguishes these target diagonals from the eigenvalues
of the averaged Fock matrix.

## Limits

- The perturbation series treats one root at a time. Separate
  [transition and spin-orbit calculations](M5_FIC_NEVPT_TRANSITIONS.md)
  use the resulting truncated vectors. Spin-orbit interaction requires
  orthogonal inputs and supplies no multistate PT corrections.
- Complete active spaces only, `max_cas = 8`. All molecular-orbital integrals are
  held in memory. Density-fitted references require an explicit
  [common fit](M5_FIC_NEVPT_RI.md) via `density_fit=mc.with_df`.
- The series can diverge. No resummation or level shift is applied. A warning is
  given if the last terms grow or the smallest zeroth-order gap is below 0.05 Eh.
- Additivity was checked only through fourth order on singlet fragments
  with CASSCF orbitals satisfying the generalized Brillouin condition.
- [Static relaxed densities](M5_FIC_NEVPT_RELAX.md) are available for isolated
  roots. [Analytic nuclear gradients](M5_FIC_NEVPT_NUCLEAR.md) follow
  canonical RHF orbitals or unconstrained stationary CASSCF orbitals
  for one state or a fixed-weight average.
- The projected denominator must be invertible. A small-gap warning does
  not guarantee a convergent series or resolve a reference degeneracy.

## Sources

- [ORCA 7.0 manual, section 3.13.9](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html#fic-nevptx-sd)
  supplies the public definition for orders above four. Its reference [491],
  K. Sivalingam and F. Neese on NEVPTX(SD), is marked **in preparation**.
  No separate manuscript was used for this release.
- C. Angeli, B. Bories, A. Cavallini, R. Cimiraglia, J. Chem. Phys. 124, 054108 (2006),
  [10.1063/1.2148946](https://doi.org/10.1063/1.2148946), Sec. II.
- E. M. Kempfer, K. Sivalingam, F. Neese, J. Chem. Theory Comput. 21, 3953 (2025),
  [10.1021/acs.jctc.4c01735](https://doi.org/10.1021/acs.jctc.4c01735), pp. 3954–3956.
- K. Sivalingam et al., J. Chem. Phys. 145, 054104 (2016),
  [10.1063/1.4959029](https://doi.org/10.1063/1.4959029), Sec. II.
