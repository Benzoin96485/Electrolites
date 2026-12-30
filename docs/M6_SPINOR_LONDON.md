# London and magnetic balance derivatives of a Dirac–Coulomb determinant pair

Use `spinor_doublet.project(state, gauge="london", balance="rmb")`.
The default remains `gauge="common", balance="rkb"`. All four
combinations are available for odd electron counts, including one
electron. The basic example, magnetic units, nuclear models and
pseudospin frames are in [Kramers-pair magnetic observables](M6_SPINOR_DOUBLET.md).
The uniform-field options affect the Zeeman operator. The nuclear
dipole coupling is still evaluated with field-free kinetic balance.
An external electric field on the reference is unsupported for a
moving magnetic basis.

## Definition of the continuation

The two unperturbed determinants use \(C\) and \(\Theta C\), which need
not share any occupied spinors. Keep their coefficients fixed and move
the raw basis with the field. Let \(H(B)\) and \(S(B)\) be the resulting
two by two electronic Hamiltonian and overlap matrices. At zero field
\(S(0)=I\) and \(H(0)=E I\), with the nuclear energy removed. In units
of the electronic Bohr magneton the derivative is
\[
   Z_j = 2\left[\partial_j H-E\partial_j S\right]_{B=0}.
\]
For a uniform field, both the London phase and restricted magnetic
balance (RMB) enter the small-component overlap. Only the London phase
enters the large-component overlap. The derivatives of the Coulomb
operator in the moving basis include LL|LL, SS|LL, LL|SS and SS|SS
and all exchange blocks.

For a London function on center \(R_\mu\) choose phase
\[
 \exp\{-\tfrac i2[\mathbf B\times(R_\mu-O)]\cdot(\mathbf r-R_0)\}
\]
in the vector potential \(\mathbf B\times(\mathbf r-O)/2\).
The gauge origin \(O\) cancels from pair phase differences and from the
kinetic action after differentiating the phase. \(R_0\) is the center
of nuclear charge. Holding the phase anchor fixed in the lab during
rigid translation would impart different constant phases to different
centers. The code evaluates derivatives on a translated copy with
\(R_0=0\). The common gauge has no AO phase, and the user can supply its
origin in bohr.

For a stationary determinant the diagonal derivative is independent of
infinitesimal relaxation within the orbital space. The **transition**
matrix element between distinct determinants need not have this property.
This construction specifies a continuation of the two-state trial space.
It leaves out changes of the occupied coefficients, coupling to other
electronic states and field-induced changes of the trial space beyond
the explicit basis transformation. This distinction also affects the
meaning of a phase convention in a truncated space. The
[RMB and London study](https://www.respectprogram.org/assets/pdf/article_2022-JChemPhys-157-164114.pdf)
motivates the field-dependent basis. The off-diagonal prescription is
a separate extension in this project.

## Singular overlap derivatives

For occupied bra and ket columns form the SVD of the field-free orbital
overlap \(W=U\,\mathrm{diag}(s)\,V^\dagger\) and rotate the columns as
\(A=C U,\ B=(\Theta C)V\). Multiply every transition matrix element by
\(\det(UV^\dagger)\) after contraction. Define
\[
 D_i=b_i a_i^\dagger,\quad h_{ij}=a_i^\dagger h b_j,\quad
 m_{i,lk}=a_l^\dagger (J-K)[D_i] b_k .
\]
The last singular value \(s_z\) vanishes because \(W\) is skew and
the number of occupied spinors is odd. On the other indices define
\(p=\prod_i s_i\), \(p_i=\prod_{k\ne i}s_k\) and
\(p_{ij}=\prod_{k\ne i,j}s_k\) for \(i\ne j\), with \(p_{ii}=0\).
Additional zero singular values are allowed. Empty products are one.

The one-body transition density is \(pD_z\). For an explicit integral
derivative on the first electron, contract the antisymmetrized kernel
against \(D_z,Y\) and \(Y,D_z\), with \(Y=\sum_i p_i D_i\). These
are the two electron permutations. On the diagonal the two identical
permutations cancel the factor of one half. A one-sided RMB derivative
also needs the conjugate insertion on the other function of the first
pair. For complex transition densities that insertion requires the
adjoints of both densities. The spatial kernels are real Pauli components
from libcint, streamed in shell pairs. CUDA contracts spin, direct and
exchange densities without storing complex four-spinor integral tensors.

For the metric derivative write \(dW=A^\dagger(dS_\mathrm{AO})B\)
in the fixed rotated basis. With the phase still factored out, the
contribution is \(\mathrm{Tr}(K\,dW)\), where
\[
\begin{aligned}
 K_{zz}&=\sum_i p_i h_{ii}+\tfrac12\sum_{ij}p_{ij}m_{i,jj}-E p,\\
 K_{iz}&=-p_i h_{iz}-\sum_j p_{ij}m_{j,iz},\\
 K_{zi}&=-p_i h_{zi}-\sum_j p_{ij}m_{j,zi},\\
 K_{ii}&=p_i h_{zz}+\sum_j p_{ij}m_{z,jj},\\
 K_{ij}&=-p_{ij}m_{z,ij}\qquad(i\ne j).
\end{aligned}
\]
These formulas follow by differentiating complementary minors in the
nonorthogonal [Slater–Condon expansion](https://arxiv.org/pdf/2101.10944#page=13).
They never require the inverse of \(W\). For \(s_i\ge0.1\), use
\(p_{ij}=p_j/s_i\) for \(i\ne j\) to share a single potential
\((J-K)[Y]\). Self terms vanish by antisymmetry. Weakly paired indices
use the original complementary products directly. The threshold only
selects an evaluation method. On the diagonal \(K=-C^\dagger F C\).
The time-reversal partner has the opposite diagonal moment.

## Checks

The [benchmark](../benchmarks/spinor_london.py) exposes distinct tests.

1. Build all complex spherical spinor integrals, including the second
   pair and ket insertions. Perturb all matrices along their AO tangents,
   expand \(H-E S\) over every occupied permutation at each field and
   extrapolate two central differences. This tests all four complex
   pair elements. Tests on artificial overlaps also include two or
   more unpaired orbitals, nonsymmetric complex perturbations and both
   evaluation paths for weak pairs.
2. Evaluate the spatial functions, gradients, spin matrices, phase and
   vector potential on an unpruned grid. Integrate the first electron
   numerically against the analytic potential of the undifferentiated
   second electron at each point. This uses no differentiated Coulomb
   quartets or preassembled magnetic one-body integrals. For two H₃
   bases (STO-3G or cc-pVDZ on center 1), \(c=12\), four choices of
   gauge and balance and a 125 × 1202 grid, the explicit two-body
   contribution agrees to 1.42e−14 and the full moment to 8.01e−12.
   On the smaller basis the full-moment maximum decreased from 2.78e−7
   at 65 × 302 to 2.78e−10 at 100 × 770 and 7.41e−12 at 125 × 1202.
3. In PySCF's small-component scaling, compare the stationary diagonal
   with independent magnetic Fock and overlap derivatives. With
   \(D_\pm=(D\pm\Theta D\Theta^{-1})/2\), the derivative of the
   interaction is time odd. Its contraction on either parity alone
   vanishes, leaving twice the mixed term by interchange symmetry. For
   the magnetic moment this yields
   \[
      2\mathrm{Tr}(h'D-S'W_E)+
      4\mathrm{Tr}((J'-K')[D_+]D_-)
   \]
   with \(W_E\) the occupied energy-weighted density. The PySCF
   `prop.nmr.dhf.make_h10` helper is used with a **time-even** input
   density and a zero-density subtraction for the interaction. Its
   direct use with a single unpaired determinant is unsuitable here.
   The benchmark also prints the absolute error of that shortcut as
   `unsplit_error`. This is a check on the use of a shielding helper
   outside its usual setting.


With PySCF 2.13.0 and pyscf-properties 0.1.0, the time-even contraction
reproduces the London/RMB stationary diagonal to 1.18e−14 across the
one-electron, H₃, BH₂, OH, NH₂ and PH₂ probes on CPU and A100. For
the 55-AO PH₂ case the unsplit shortcut differs by 0.03216 in the
largest component. Even for one electron, where the net interaction
derivative must vanish, the unsplit shortcut leaves 2.76e−5. These
controls use the physical speed of light. The axial OH solution has
two nearly zero transverse g values. Use `frame="pair"` there to avoid
imposing a singular polar frame.

The following are observed times for the projection with `atoms=[]`.
They exclude the Dirac SCF and the separate PySCF check. Host integral
evaluation and transfers remain in the GPU time. They are single runs
with shared nodes and different thread counts.

| Model | Spatial AOs | CPU | A100 | Principal magnitudes |
| --- | ---: | ---: | ---: | --- |
| NH₂ | 40 | 35.52 s | 10.77 s | 1.98584, 1.99298, 2.00118 |
| PH₂ | 55 | 107.29 s | 18.66 s | 1.97322, 1.99511, 2.00405 |

For the permutation controls at \(c=12\), H₃, LiH₂ and BH₂ exercise
3, 5 and 7 occupied columns. Maximum differences for the signed BH₂
London/RMB matrix and its off-diagonal entries alone were 2.29e−11 and
1.53e−14 respectively across CPU and A100. The diagonal is more
sensitive to subtracting two total energies. The tests also apply
arbitrary occupied unitaries, translate all centers and compare the
RKB one-electron stationary result with direct diagonalization.

```sh
python -m pytest tests/test_spinor_{doublet,london}{,_gpu}.py
python -m benchmarks.spinor_london --label b --gpu
python -m benchmarks.spinor_london --label p --grid 125 1202
python -m benchmarks.spinor_london --pyscf ph2 --gpu
```

The `--pyscf` check requires the optional pyscf-properties package.
Select `--gauge common` or `--balance rkb` to isolate terms.
