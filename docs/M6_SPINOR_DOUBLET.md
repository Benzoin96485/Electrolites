# Kramers-pair magnetic observables

This is an all-electron Dirac–Coulomb extension to
[spinor X2C](M6_X2C_SPINOR.md). It describes a **single** odd-electron
determinant and its time reverse. In a system with several low-lying
doublets or an effective spin larger than one half, a single pair may
give a poor description. Changing the determinant orientation can change
the subspace. Compare the [orientation sampling study](https://arxiv.org/pdf/2210.12009#page=4).
The model omits orbital relaxation in the applied field, Van Vleck
contributions from higher states, Gaunt, Breit, radiative corrections
including the electron anomaly, and nuclear recoil.

```python
from pyscf import gto
from electrolites import spinor_doublet as sd, x2c_spinor as sp

m = gto.M(atom="H 0 0 0; H .11 .36 1.35; H .19 -.24 -.84",
          spin=1, basis="sto-3g", verbose=0)
state = sp.solve(m)                         # gpu=True for CUDA
p = sd.project(state, atoms=[0, 2], magnetization="point")
london = sd.project(state, gauge="london", balance="rmb")
print(p.g, p.principal_magnitudes, p.effective_g([1, 1, 0]))
for h in p.hyperfine:
    print(h.atom, h.g_n, h.A, p.g @ h.A)
thermal = p.magnetic_response(4.2, [0., 0., 0.3])  # kelvin and tesla

ion = gto.M(atom="H 0 0 0; H .8 0 0", charge=1, spin=1, basis="cc-pvdz")
q = sd.one_electron(ion, pair=0, gauge="london", balance="rmb")
```

`project` starts from the occupied four-component embedding of a
converged result. Choose and check the electronic state first. By default the
magnetic operator acts in the fixed, restricted kinetic
balance (RKB) basis with a common gauge origin in bohr, by default the
nuclear charge center. [Moving magnetic bases](M6_SPINOR_LONDON.md)
include the derivatives of the electron interaction and the overlap
between determinants. `one_electron` directly diagonalizes the one-body
Hamiltonian without integral quartets and checks isolation of a
zero-based pair in the electronic spectrum.

## Matrix elements and conventions

Let \(C\) be the occupied spinors, \(B=\Theta C\) their time reverse
and \(S\) the full RKB metric. Since \(W=C^\dagger S B=-W^T\) has odd
dimension, the two determinants are orthogonal. Their one-body
transition density is
\[
 D_{01}=B\,\mathrm{adj}(W)\,C^\dagger,\qquad
 O_{ab}=\mathrm{Tr}(O D_{ab}).
\]
For \(W=U\,\mathrm{diag}(s)\,V^\dagger\) each cofactor weight is
\(\prod_{j\ne i}s_j\), with the phase \(\det(UV^\dagger)\) and
rotation by \(V\) on the left and \(U^\dagger\) on the right. This
retains the empty minor of a single electron and handles multiple
zero singular values. See [Burton's extended Slater–Condon rules](https://doi.org/10.1063/5.0045442).
The diagnostic `overlap_singular_values` and `operator(raw)` use this
original pair. The raw basis stacks large alpha, large beta, small
alpha and small beta. The small basis already contains
\(\boldsymbol{\sigma}\cdot\mathbf p\).

In atomic units the Zeeman operator in units of the Bohr magneton is
\(Z_j=c\,\boldsymbol{\alpha}\cdot(\mathbf e_j\times(\mathbf r-\mathbf O))\).
Replace the displacement with the nuclear field \(-\nabla G_k\) to
obtain the reduced magnetic dipole operator \(N_{kj}\). \(G_k\) is
\(1/r_k\) or \(\mathrm{erf}(\sqrt{\zeta}r_k)/r_k\). All calculations of
\(N_{kj}\) use the zero-field RKB functions. `magnetization="charge"`
follows the nuclear charge distribution, `"point"` overrides it, and
a positive exponent specifies a Gaussian in bohr⁻². The factor converting
`reduced` to `A` in MHz is
\[
 10^{-6}(E_h/h)\,\alpha_\mathrm{fs}^2\,g_N\,m_e/(2m_p).
\]
This includes the nuclear sign. No additional electronic spin factor
is needed. The first isotope entry in PySCF supplies `default_isotope`
and the default nuclear g factor. Override `g_factors` by atom index
or symbol for other nuclear moments. Artificial values of `light_speed`
probe the electronic operator only, keeping physical conversion constants.

For \(H=\mu_B\mathbf B^Tg\mathbf S+\sum_k\mathbf S^TA_k\mathbf I_k\),
the coefficient of \(S_i=\sigma_i/2\) in a time-odd pair matrix \(M\)
is \(\mathrm{Tr}(M\sigma_i)\). Thus `g` has laboratory rows and
pseudospin columns, and `A` has pseudospin rows and nuclear columns.
`zeeman` and `hyperfine[k].operator` stay in the original complex pair.
With `frame="g"` the polar factor is made symmetric through a proper
rotation of the pseudospin axes. All three signs follow the determinant
of the raw g map. This is one convention, see the
[pseudospin discussion](https://ungur.org/docs/publications/2012/Chibotaru_JCP_2012.pdf).
`frame="spin"` instead symmetrizes the physical spin map, and
`frame="pair"` retains the original phase-dependent axes. A singular
map cannot determine a polar frame here. The products `G = g @ g.T`,
`g @ A` and ascending singular values are invariant to pair rotations.
The finite-temperature routine uses the two electronic Zeeman levels
only. It excludes nuclear splittings and thermal occupation of other pairs.

## Field-dependent bases for one electron

For a uniform field use \(\mathbf A=\mathbf B\times(\mathbf r-\mathbf O)/2\).
A London function centered at \(R_\mu\) carries the phase
\(\exp[-i(\mathbf B\times R_\mu)\cdot\mathbf r/2]\) for \(\mathbf O=0\).
The phase difference is gauge-origin independent. In this representation
the vector potential acting on the field-free function is centered at
\(R_\mu\). Restricted magnetic balance (RMB) replaces
\(\boldsymbol{\sigma}\cdot\mathbf p\) by
\(\boldsymbol{\sigma}\cdot(\mathbf p+\mathbf A)\) in the small basis.
See [four-component magnetic balance and London orbitals](https://www.respectprogram.org/assets/pdf/article_2022-JChemPhys-157-164114.pdf).
The Zeeman matrices are the pair projection of
\(2\partial_B(h-\epsilon S)\) at zero field with the electronic energy
\(\epsilon\). Differentiating both small functions contributes to
the small-component overlap and the potential. The London phase also
contributes to both diagonal blocks and the kinetic coupling. A common
origin can be specified only with `gauge="common"`. Both gauges allow
`balance="rkb"` and `balance="rmb"`.

## Independent checks

* The 1s point ion has \(\gamma=\sqrt{1-(Z/c)^2}\),
  \(E=-Z^2/(1+\gamma)\), \(g=2(1+2\gamma)/3\) and
  \(A_\mathrm{red}/Z^3=8/[3\gamma(2\gamma-1)]\) for \(\gamma>1/2\).
  See [the Dirac g factor, Eq. 7](https://arxiv.org/pdf/physics/0512243#page=2)
  and [the 1s hyperfine interval, Eq. 2](https://arxiv.org/pdf/physics/9706031#page=2).
  Over Z = 1, 10, 30, 54 on CPU and A100, 110 uncontracted s Gaussians
  spanning \(Z^2[0.018,10^{17}]\) gave maximum errors of 2.01e−10 Eh,
  1.30e−12 in g and 4.68e−8 relative in the reduced coupling. At Z = 54
  the 24-function coupling error was 3.35e−4. Nuclear contact properties
  are especially sensitive to the tight end of the basis.
* For a three-center H₃ doublet at \(c=12\), expand both states in
  220 or 3276 determinants, use the independent spherical spinor
  time-reversal map and complex `cg_sa10sp` and `sa01sp` integrals.
  The signed two-state Zeeman and reduced hyperfine matrices agree to
  6e−15 on CPU and A100, for point and Gaussian magnetization.
* For HeH₂³⁺ at \(c=12\) with helium charge exponent 8 and magnetization
  exponent 3.6, an independent generalized eigensolve supplies a pair
  for real-space quadrature of the finite-field Dirac operator and
  overlap. Central differences at 0.002 and 0.001 au with extrapolation
  on an unpruned 125 × 1202 grid give maximum errors 7.76e−10 in `G`
  and 5.03e−10 in `g @ reduced` over the four gauge/balance combinations.
  Rigid translation changes `G` by less than 3e−14 in the origin test.
  Moving only the common origin changes `G` by 1.15e−3 (RKB) or
  8.91e−4 (RMB). The choice matters in a finite basis.

```sh
python -m pytest tests/test_spinor_doublet{,_gpu}.py
for z in 1 10 30 54; do python -m benchmarks.spinor_doublet --atom "$z"; done
python -m benchmarks.spinor_doublet --heavy --point --gpu
python -m benchmarks.spinor_doublet --origin
for gauge in common london; do
    for balance in rkb rmb; do
        python -m benchmarks.spinor_doublet --grid 125 1202 --gauge "$gauge" --balance "$balance"
    done
done
```
