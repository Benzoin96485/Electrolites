# A01 molecular COSX audit

The original work came from `0303d3a`, `169be01`, `097c923` and `a9c14e0`,
restored from `79581c4` in `7e608bb`. The [original validation and
timings](M6_COSX.md) describe the default fit. This audit adds a direct CPU
engine, an explicit one-sided operator, its self-adjoint energy derivative
and optional density scaling for incremental builds.

```python
from electrolites.cosx import cosx, Exchange, HostExchange

mf = cosx(mol.RHF(), fit_ovlp='variational', relative_tol=True,
          level=1, final_level=2, rebuild_every=5).run(conv_tol=1e-11)
g = mf.nuc_grad_method().kernel()
d = mf.make_rdm1()
published = HostExchange(mol, 2, fit_ovlp='one-sided')
k_raw = published.get_k(d)
k_variational = mf.get_k(dm=d)

# Pass mol.RHF().to_gpu() to cosx for the CUDA implementation.
# Standalone GPU K is a CuPy array. Both engines return NumPy gradients.
gpu = Exchange(mol, 2, fit_ovlp='variational', relative_tol=True)
```

## Which equations were checked?

[Neese, Wennmohs, Hansen and Becker (2009)](https://doi.org/10.1016/j.chemphys.2008.10.036)
describe the grid and analytic potential contraction, S- and P-junction
screening, difference densities and a primitive estimate in Eq. (20).
[Helmich-Paris, de Souza, Neese and Izsák (2021)](https://doi.org/10.1063/5.0058766)
give the complete one-sided construction in Sec. II A–B, Eqs. (1)–(14),
shell lists in II C, and grid information in Table I and Eq. (43).
These two articles supply the definitions used here. The
[2011 overlap fitting paper](https://doi.org/10.1063/1.3646921) was
unavailable in full. No numerical choices specific to that article are
assumed. The variational operator and its response below are a derivation
from the explicitly stated 2021 scalar.

Our grid uses PySCF 2.13 SGX radial and angular tables and its LKO partition.
The published angular grids match levels 0–6. The first four radial accuracy
parameters agree with the article when used with PySCF's row coefficient.
The [grid comparison](M6_COSX.md) lists differences in mapping, cuts,
partitioning and extra levels. A given level does not identify a unique
ORCA grid. In particular, [ORCA controls](M6_COSX_ORCA7.md) show different
SCF, final and MP2 derivative grid sizes.

## Overlap correction and the adjoint

Use column vectors $\phi_g$ of AO values, $S_n=\sum_g w_g\phi_g\phi_g^T$,
analytic overlap $S$, and $R=S_n^{-1}S$. Define

$$
B(L,H)[D]=\mathrm{sym}\sum_g w_g(L^T\phi_g)
(A_g D^T H^T\phi_g)^T,
\qquad (A_g)_{ij}=(i|v(|r-g|)|j).
$$

Here $\mathrm{sym}$ acts on AO indices. For real symmetric densities the
Frobenius adjoint interchanges $L,H$, because $A_g$ is symmetric. AO
symmetrization alone does not make the map on densities self-adjoint.
The published one-sided $Q=R^T\phi$ occurs on the output side. PySCF
2.13's diagnostic `_symm_ovlp_fit=False` in `sgx_jk.get_k_only` first
forms `proj_dm = R @ D` and omits the outer fit. Consequently

$$
K_o=B(R,I),\quad K_i=B(I,R)=K_o^\dagger,\quad
T(D)=\langle D,K_o[D]\rangle=\langle D,K_i[D]\rangle,
\quad \nabla_D T=(K_o+K_i)[D].
$$

| `fit_ovlp` | K on symmetric D | SCF |
|---|---|---|
| `False` or `'none'` | $B(I,I)$ | yes |
| `True` or `'symmetric'` | $B(P,P)$ with $P=(I+R)/2$ | default |
| `'one-sided'` | $K_o$ | rejected, fixed-density engine only |
| `'variational'` | $(K_o+K_i)/2$ | yes |

$R^T S_n=S$ exactly. The default has
$P^T S_n P=S+(P-I)^T S_n(P-I)$. In particular the energy error from
symmetrically sharing the fit is second order in $R-I$. The alternative
variational operator keeps the one-sided scalar exactly. It uses

$$
K_v=B(P,P)-B(P-I,P-I).
$$

CUDA and the CPU sparse SGX path contract both terms. The second term
uses a separate projection without mutating the original SGX projector.
The CPU variational path disables density screening, whose original bound
does not directly apply to the correction, and keeps integral screening.
`HostExchange` independently evaluates the two cross terms using blocked
`int1e_grids` integrals. It also checks short-range exchange through
libcint's erfc integrals directly, whereas the GPU uses full minus erf.

## Moving points, weights and fit

`grad` differentiates $\sum_s T(D_s)$ at fixed, symmetric densities.
The restricted exchange energy prefactor is $-1/4$ and the unrestricted
prefactor is $-1/2$ per spin. For a one-sided scalar let $X$ contain
rows $\phi_g^T$, $F_l=XRD$, $F_r=XD$ and $G_{l,r}(g)=A_g F_{l,r}(g)$
with grid rows transposed as needed. Then
$T=\sum_g w_g F_l(g)^T G_r(g)$. In addition to the explicit derivatives
of AO values, potentials, grid coordinates and weights, the fit contributes

$$
C=X^T\mathrm{diag}(w)G_r D^T,\quad
Z=S_n^{-T}C,\quad
\langle C,dR\rangle=\langle Z,dS\rangle-\langle ZR^T,dS_n\rangle .
$$

The CPU derivative uses `int1e_grids_ip` for each first-center term.
Translation of the AO centers supplies the opposite grid displacement.
Both $dS_n$ and the explicit quadrature term include the derivative of
partition weights. CUDA uses the difference of two double-sided derivatives
since $d(P-I)=dP$. Both standalone one-sided and variational engines return
the same scalar derivative. A one-sided SCF would require orbital-response
terms, so it is explicitly rejected. Generic AO matrices are supported
for K with `hermi=0`. Only symmetric real densities are accepted by `grad`.
A custom grid for analytic gradients must preserve the standard moving
atom-centered LKO partition and its owner indices.

## Screening and grid changes

The CUDA implementation groups spatially close points into tiles of 64.
It bounds primitive Cartesian products with a positive radial envelope
and uses potential and distance bounds, including contracted coefficients.
The tests compare these primitive bounds with direct libcint values.
Screening of derivatives and other cutoffs remains approximate. A tile
threshold is not a rigorous bound on a total energy or a gradient.

With `relative_tol=True` each nonzero input to K is divided by
$s=\min(1,\max|D|)$ before screening, then K is multiplied by $s$.
This avoids losing a small incremental build to an absolute cutoff. Zero
is handled without division. On CUDA the quadratic gradient uses one
common scale per one- or two-density batch and restores $s^2$. This
choice changes screening, and does not alter the integral kernel.
CPU uses SGX thresholds and `direct_scf_tol`. GPU uses `tol`.
The screening defaults remain unchanged.

The CPU grid switch uses the density-change norm with a default of 0.03.
GPU uses its max norm with a default of 0.02. A grid change forces a full
build. If convergence arrives on the initial grid before the switch,
the driver restarts the SCF on the final grid using the converged density.
`grid_switch=0` explicitly exercises that path. `rebuild_every=1` selects
full builds. `energy_on_grid` keeps the chosen fit and density scaling and
reports a nonstationary single-step energy.

## Reproduction

```bash
python -m pytest -q tests/test_cosx.py tests/test_cosx_variational.py
python -m benchmarks.cosx_audit placements --gpu
python -m benchmarks.cosx_audit increments --gpu
python -m benchmarks.cosx orca
python -m benchmarks.cosx mp2
```

The first two benchmarks also run without `--gpu`. The geometry in
angstrom is `O .01 .02 .03; H .8 0 .6; H -.7 .01 .6` in def2-SVP,
with the ordinary converged RHF density. The energy columns are restricted
exchange differences at that same density, in hartree.

| level | points | max overlap error | max placement difference | symmetric − variational | variational − four-center |
|---|---:|---:|---:|---:|---:|
| 0 | 2157 | 6.41e−3 | 2.232e−3 | −2.029e−6 | −2.953e−4 |
| 1 | 4180 | 1.82e−4 | 8.625e−5 | −6.474e−9 | +1.186e−5 |
| 2 | 9562 | 1.56e−5 | 3.150e−6 | −7.257e−12 | +4.703e−7 |
| 3 | 19182 | 7.40e−7 | 4.634e−7 | −5.498e−14 | −1.778e−7 |

The two single-sided traces agree within 7.7e−14, while their K matrices
differ. With oxygen at the origin and the same hydrogen positions the
level-0 matrix difference is 2.179e−3. The diagnostic test also differentiates
$T$ along the normalized $K_o-K_i$ direction, which distinguishes the two
placements even when a random displacement has small projection onto it.

At level 0 on an A100 with `tol=1e-15`, the four modes and
$\omega=0,+0.3,-0.3$ agree with the independent CPU reference to within
5e−14 in K and 8e−14 Eh/bohr in the scalar derivative. Central differences
of the variational scalar along a normalized random displacement give
absolute errors 9.07e−7, 2.26e−7 and 5.60e−8 Eh/bohr at steps
0.001, 0.0005 and 0.00025 bohr. The 6-31G SCF checks include restricted
water, unrestricted NH₂ and unrestricted CAM-B3LYP. They exercise
a deliberately late switch, scanner resets and RSH caches. The
0.0005-bohr first-atom z derivatives differ by less than 2e−8 Eh/bohr.

For the screening check normalize the density to max norm 1, set the
CPU direct and GPU tile thresholds to 1e−10, use the default symmetric fit
and report max $|K(sD)/s-K_{\rm direct}(D)|$.

| $s$ | CPU absolute | GPU absolute | CPU relative | GPU relative |
|---:|---:|---:|---:|---:|
| 1 | 2.7e−15 | 5.94e−12 | 2.7e−15 | 5.94e−12 |
| 1e−6 | 9.44e−1 | 1.64e−3 | 2.7e−15 | 5.94e−12 |
| 1e−10 | 4.585 | 4.585 | 2.7e−15 | 5.94e−12 |
| 1e−14 | 4.585 | 4.585 | 2.7e−15 | 5.94e−12 |

These are normalized K errors. At the two smallest scales the default
absolute screens return zero under these test thresholds. The corresponding
unscaled errors are small, but the relative loss matters in response
calculations. The independent [RI-MP2 solver](M6_COSX_MP2.md) uses the
unscreened direct engine for its response matrix.
