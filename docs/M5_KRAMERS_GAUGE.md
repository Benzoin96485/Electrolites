# Two-electron hyperfine gauge correction for CAS and RAS roots

`electrolites.kramers` can include the electron-pair part of the nuclear
gauge operator when projecting a hyperfine tensor onto a Kramers doublet.
This is an opt-in, all-electron, vacuum calculation with real, common spatial
orbitals and point nuclei. The electronic term includes the closed shells
and uses the transition two-particle density of the supplied spin roots.

```python
from electrolites import kramers

# si from qdpt.casci, DCD-CAS(2).spin_orbit or qdpt.state_interaction
out = kramers.kramers_tensors(si, atoms=[1], gauge_2e=True,
                               gauge_grid=(150, 590), gauge_backend='cpu')
a = out.hyperfine[1]                     # MHz, H = I . A . S
nuclear = a.parts['gauge']
electronic = a.parts['gauge_2e']
total_gauge = nuclear + electronic
op = kramers.hyperfine_gauge_2e(si, 1)  # raw fields, (3, nlevel, nlevel)
```

- The default still omits both gauge terms. `gauge='nuclear'` alone gives
  bare nuclear charges. A vector of charges selects the effective-charge
  one-electron approximation used in the [ORCA comparison](M5_DCDCAS.md).
  `gauge_2e=True` selects bare charges and a separate electronic term.
  Supplying a vector of charges with it raises an error to prevent double
  counting of screening.
- The three Hermitian field matrices have units of bohr⁻⁴ and follow
  `si.labels` before spin–orbit mixing. They also work for integer spin
  and complex CI coefficients. The MHz projection requires an isolated
  Kramers doublet in a time-reversal invariant state space. The rows of
  $A$ are nuclear directions and the columns are pseudospin directions.
  The [SCF hyperfine module](M3_EPR_RESPONSE.md) uses the opposite order.
- The singular nuclear contribution from $B=K$ is excluded, as for the
  one-electron term. All electrons, including those on $K$, do contribute.
  The physically clean application is a probe outside the electron density.
  Near a nucleus with spin density the point-nucleus model omits a divergent
  self term. The numerical examples on molecular sites test the finite part.
- This changes the explicit diamagnetic hyperfine operator only.
  `si.vectors`, the spin–orbit Hamiltonian and $g$ are unchanged. The
  spin–orbit mean field (SOMF) and finite root space used in QDPT still
  approximate the paramagnetic response. A complete cancellation of gauge
  dependence is therefore not implied. The operator includes no orbital
  response of a field-dependent mean field, solvent terms or picture change.

## Derivation and units

[Lang et al., J. Phys. Chem. Lett. **11**, 8735 (2020), Eq. 17](https://doi.org/10.1021/acs.jpclett.0c02462)
and [supporting information, Eqs. S3–S8](https://doi.org/10.1021/acs.jpclett.0c02462.s001)
use an effective-charge SOC and the substitution $\mathbf p_i\to\mathbf
p_i+\mathbf A(\mathbf r_i)$. For the explicit pair correction we apply the
same substitution to the ordered Breit–Pauli operator of
[Carreras et al., J. Chem. Phys. **153**, 214107 (2020), Eqs. 3–6](https://www.osti.gov/servlets/purl/1852699#page=4)
([DOI](https://doi.org/10.1063/5.0029146)).

```math
H^{(2)}_{\rm SO}=-\frac{\alpha^2}{2}\sum_{i\ne j}
 \left(\frac{\mathbf r_{ij}}{r_{ij}^3}\times\mathbf p_i\right)
 \cdot (\mathbf s_i+2\mathbf s_j),\qquad
\mathbf A_K(\mathbf r_i)=\alpha^2 g_K\beta_N\,
  \mathbf I_K\times\mathbf f_K(\mathbf r_i),\quad
\mathbf f_K(\mathbf r)=\frac{\mathbf r-\mathbf R_K}{|\mathbf r-\mathbf R_K|^3}.
```

The ordered sum counts $N(N-1)$ pairs. The factor of two multiplies the
spin of the second electron. There is no additional symmetry factor of
one half. Define the **positive** field of an orbital product by

```math
\mathbf E_{rs}(\mathbf x)=\int \phi_r(\mathbf y)\phi_s(\mathbf y)
 \frac{\mathbf x-\mathbf y}{|\mathbf x-\mathbf y|^3}\,d\mathbf y .
```

Expanding the nested cross product gives the signed electronic matrix
for nuclear component $l$ and spin component $m$,

```math
P^{lm}_{pq,rs}=\int \phi_p(\mathbf x)\phi_q(\mathbf x)
 \left[E_{rs,l} f_{K,m}-\delta_{lm}\mathbf E_{rs}\cdot\mathbf f_K\right]d\mathbf x,
\qquad W^{lm}_{pq,rs}=P^{lm}_{pq,rs}+2P^{lm}_{rs,pq}.
```

The pair transpose in $W$ relabels the two electrons to keep the spin
on the first pair of orbital indices. Each orbital pair is internally
symmetric, but $P_{pq,rs}$ and $P_{rs,pq}$ need not be equal.
For spin projection labels $\sigma,\tau,\lambda$ the active-space matrix
element between spin components $I$ and $J$ is

```math
O_l^{IJ}=\sum_{m,pqrs,\sigma\tau} W^{lm}_{pq,rs}
  \left(\frac{\sigma_m}{2}\right)_{\sigma\tau}
  \sum_\lambda\langle I|a^\dagger_{p\sigma}a^\dagger_{r\lambda}
                     a_{s\lambda}a_{q\tau}|J\rangle .
```

Normal ordering with respect to doubly occupied orbitals $c$ adds a
one-body spin term with matrix

```math
V^{lm}_{pq}=\sum_c\left[2P^{lm}_{pq,cc}+4P^{lm}_{cc,pq}
              -3(P^{lm}_{pc,cq}+P^{lm}_{cq,pc})\right].
```

Two closed shells alone give zero by spin symmetry. The exchange
contractions are needed even for just one active electron. With one
electron in the entire molecule the pair operator vanishes identically.

For a Kramers pair $C$, $\beta_N=m_e/(2m_p)$ in atomic units. Following
the existing hyperfine convention, the code applies the same $g_e/2$
factor to both gauge terms. The additional matrix in MHz is

```math
 A^{(2)}_{lk} =
 \alpha^2g_K\beta_N\,\frac{g_e}{2}\,\frac{\alpha^2}{2}
 \frac{E_h}{h}10^{-6}\,
 \operatorname{tr}(C^\dagger O_l C\,\sigma_k).
```

## Contractions and scope

- The outer integral uses unpruned atom-centered grids, by default
  150 radial points and a 590-point Lebedev rule per atom. The inner
  Coulomb field uses analytic Gaussian integrals. The CPU kernel moves
  the derivative onto the two basis functions by integration by parts.
  The implementation packs symmetric orbital pairs and contracts closed
  shells inside the grid loop.
- For each pair of roots, two annihilations on either side leave common
  strings with $N_{\rm act}-2$ electrons. Their scalar products give the
  transition 2-RDM. The calculation tiles these strings, contracts each
  tile immediately and retains only nine numbers per root pair. The
  spatial contraction still uses $O(n_{\rm act}^4)$ storage. There is no
  four-index AO tensor or array of all root-pair 2-RDMs.
- Highest weights give $T_z/S$ for equal nonzero spin and $T_+$ for
  $S_{\rm bra}=S_{\rm ket}+1$. Rank-one spin recoupling supplies the
  remaining components. Hermitian conjugation fills the opposite order.
  Singlet–singlet and $|\Delta S|>1$ blocks vanish.
- The roots must be normalized spin-pure `isc.soc.SpinState` objects in
  common orbitals. For RAS use `ORMASSolver.to_fci(ci, norb, nelec)` on each
  highest-weight vector, with zeros outside the allowed space. Thus the CI
  storage still scales as full CAS. Compressed MRCI roots are unsupported.
  For manual interactions set `si.mol`, `si.active` and all doubly occupied
  orbitals in `si.core`. An interaction alone cannot certify which solvent
  or relativistic model was used to generate external roots.
- `gauge_backend='gpu'` uses GPU4PySCF for the point-charge field and CuPy
  for the orbital transforms, quadrature contractions and transition 2-RDM
  products. Grid generation, AO values, CI string addresses and phases,
  spin reconstruction, the existing one-electron terms and final projection
  remain on the host. The GPU field routine returns a pinned host array.
  Neither backend changes the backend used to generate the spin roots.

For example, suppose `solver` is an `ormas.ORMASSolver`, `roots` contains
`(ci, (nalpha, nbeta), energy_in_hartree)` for orthonormal highest weights
and `z_act` contains the three real antisymmetric SOMF matrices in the
active orbitals. Build the interaction before calling `kramers_tensors`.

```python
from electrolites import qdpt
from electrolites.isc.soc import SpinState

n = active.shape[1]
states = [SpinState((ne[0] - ne[1])/2, solver.to_fci(ci, n, ne), ne, n, energy)
          for ci, ne, energy in roots]
si = qdpt.state_interaction(states, z_act)
si.mol, si.active, si.core = mol, active, core
```

## Validation

Run from the repository root.

```sh
python -m pytest -q tests/test_kramers_gauge.py
python -m pytest -q tests/test_kramers_gauge_gpu.py
python -m benchmarks.kramers_gauge
python -m benchmarks.kramers_gauge --backend gpu
```

**Direct many-electron test.** The reference builds creation and
annihilation matrices on the entire Fock space, explicitly includes both
spins of every closed orbital, and lowers each state by $S_-$. It takes
central differences of scalar Coulomb potentials, uses vector cross products
for the operator, then applies both Pauli spins to the ordered determinant
pairs. This avoids the analytic field kernel, pair transposition, closed
shell reduction and spin recoupling of the implementation. The outer
quadrature is held fixed at 24 × 74 points per atom. Max absolute errors in
the full unmixed matrices are in bohr⁻⁴.

| Spin roots | $h=0.002$ bohr | $h=0.001$ bohr | Richardson extrapolation |
| --- | ---: | ---: | ---: |
| H₃, complex CAS(3,3), doublets and quartet | 1.63e−7 | 4.08e−8 | 3.01e−13 |
| BeH₂⁺, one closed orbital and RAS(3,3), doublets and quartet | 9.34e−6 | 2.33e−6 | 1.04e−10 |

Both examples use STO-3G, common random orthonormal orbitals and pure
spin combinations. RAS allows one hole in orbital 0 and one particle in
orbital 2. A separate H₄ CASCI(4,4) calculation tests singlets, triplets
and a quintet to 5e−10 bohr⁻⁴ against the same reference. A pair of pure
doublets with opposite double-excitation phases has identical $\alpha$
and $\beta$ one-particle densities and a maximum difference of
0.00478418 bohr⁻⁴ in the pair term. This is a contribution inaccessible
to a functional of those one-particle densities alone.

**Absolute sign and quadrature.** For two concentric products
$C e^{-a r^2}$ and $D e^{-b r^2}$ the field of the second is radial with
enclosed charge $4\pi D\int_0^r u^2 e^{-bu^2}du$. Averaging
$\hat r_l\hat r_m-\delta_{lm}$ over directions gives
$-2\delta_{lm}/3$. Radial integration then gives

```math
P^{lm}=-\delta_{lm}\frac{16\pi^2 CD}{3b}
  \left[1-\sqrt{\frac{a}{b}}\arctan\sqrt{\frac{b}{a}}\right].
```

All packed pairs for three uncontracted s shells agree with $P+2P^T$
within 1e−10 bohr⁻⁴ on a 100 × 38 grid. For a single normalized Gaussian
orbital with exponent $1/2$, $\Phi(R)=\operatorname{erf}(R)/R$ and
$-\Phi'(1)=0.427593295529\ldots$. Both backends reproduce this **positive**
field to 1e−13, also checked against displaced scalar potentials.

The docstring of `gpu4pyscf.gto.int3c1e_ip.int1e_grids_ip2` in 1.8.1
describes $+\partial\Phi/\partial R$. Its uncontracted point-charge result
in the test above is $-\partial\Phi/\partial R$. The implementation uses
that value directly. This observation concerns the uncontracted call
with no densities or charges supplied. Recheck `test_field` after upgrades.

**Other independent controls.**

- In He₂⁺/STO-3G the occupied alpha space is complete. A common set of
  beta orbitals gives the same determinant with one closed orbital and
  CAS(1,1), or with CAS(3,2). Both choices agree with the transpose of
  `epr_response.hyperfine_gauge(..., soc='spin-resolved', gauge_2e=True)`
  to 1e−13 MHz for the nuclear and electronic parts separately.
- A basis-free neutral probe at $d(0.5,0,1)$ bohr outside He₂⁺ with nuclei
  at $z=\pm1$ bohr checks the far field. Inversion symmetry suppresses
  the leading $d^{-2}$ term of diagonal blocks. For $d=12,24,48$ the norms
  scaled by $d^3$ are 1.02635, 1.02299, 1.02216. The opposite-parity
  transition scaled by $d^2$ gives 0.30711, 0.30558, 0.30520.
- CPU PySCF 2.13 and GPU4PySCF 1.8.1 on an A100 agree within
  1e−11 bohr⁻⁴ on complex CAS and closed-core RAS. The mixed-state
  hyperfine projection is checked with a negative nuclear $g_K$ and
  under a change of pseudospin basis.

### NH₂ in the ORCA 7 orbital basis

`benchmarks/kramers_gauge.py` uses the stored NH₂/cc-pVDZ orbitals,
DCD-CAS(2) CAS(5,5), 246 spin–orbit levels, ground doublet, coordinate
origin and first H (atom index 1). The observable for comparing frames
is $Ag^T/2$ in MHz. Entries are maximum absolute elements of each
matrix. The change column compares the full electronic matrix against
the preceding grid.

| Grid | Bare nuclear | Electronic | Sum | Electronic change |
| --- | ---: | ---: | ---: | ---: |
| 32 × 110 | 0.0076029340 | 0.0065393171 | 0.0026166607 | — |
| 70 × 302 | 0.0076029358 | 0.0065396193 | 0.0026163835 | 3.62e−7 |
| 150 × 590 | 0.0076029349 | 0.0065396185 | 0.0026163797 | 5.92e−9 |
| 180 × 974 | 0.0076029348 | 0.0065396186 | 0.0026163798 | 5.79e−10 |

CPU and A100 agree at 12 printed decimal places on the final electronic
matrix. The effective-charge route gives a maximum of 0.0050469813 MHz.
Its largest difference from the stored ORCA 7 result is 7.34e−6 MHz
after the [gauge axis convention](M5_DCDCAS.md) is applied. The stored
ORCA result tests only that effective-charge route. The explicit electron
pairs and the screened nuclear model describe different operators.
