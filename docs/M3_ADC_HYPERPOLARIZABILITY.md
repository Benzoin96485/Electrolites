# Electric first hyperpolarizability in singlet ADC(2)

[`adc_hyperpolarizability.run`](../electrolites/adc_hyperpolarizability.py)
computes all 27 Cartesian components of $\beta(-u-v;u,v)$ at fixed
nuclei and orbitals. Both intermediate propagators include every
singlet in the chosen active space. This allows static response,
optical rectification (OR), the electro-optic Pockels effect (EOPE),
second harmonic generation (SHG) and sum or difference frequencies
without choosing a number of excited states.
For four electric-dipole interactions see
[second hyperpolarizability](M3_ADC_SECOND_HYPERPOLARIZABILITY.md).

```python
import numpy as np
from pyscf import gto, scf
from electrolites import adc_hyperpolarizability as hp

mol = gto.M(atom="O 0 0 .115082; H 0 .767545 -.460329; H 0 -.767545 -.460329",
            basis="aug-cc-pvdz", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
w = .0656
r = hp.run(mf, [(0., 0.), (w, -w), (w, 0.), (w, w)])
print(r.parallel.real)
print(r.beta[3, 2, 2, 2], r.residual.max())
damped = hp.run(mf, (.045, .067), damping=.003)
print(damped.beta[0, :, 2, 2], damped.metadata["solves"])
assert np.allclose(damped.beta, damped.terms.sum(axis=1))
```

The four parallel components are −24.275615, −25.961437, −25.961437
and −30.248413 a.u. Use `gpu=True` for CUDA. The same RHF references,
frozen orbitals, separate ADC and SCF density fits and vacuum boundary
conditions apply as for [linear response](M3_ADC_POLARIZABILITY.md).
The [ORCA 7 manual, Section 5.21](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/electric.html)
describes `Hyperpol` as a static SCF property. The present extension
uses correlated ADC intermediate states and resolves the two input
frequencies independently.

## Ordering, signs and damping

Use the electric dipole $\mu=-\mathbf r$ for the electrons and the
perturbation $-\mu\cdot\mathbf F$. In the static model Hamiltonian
$\beta_{abc}=\partial_b\partial_c\langle\mu_a\rangle$ at zero
field. Thus the quadratic coefficient in the induced dipole is
$\tfrac12\beta_{abc}F_b F_c$ when summing over both inputs.

The three legs carry Cartesian labels $(a,b,c)$ and signed frequencies
$z=(-u-v,u,v)$. For every permutation $(i,j,k)$ of the **legs**, form

$$
T_{ijk} =
\sum_{n,m>0}
\frac{\mu^i_{0n}D^j_{nm}\mu^k_{m0}}
{(E_n+z_i)(E_m-z_k)} .
$$

Here $\mu^i$ means the component belonging to leg $i$. The
[ordered intermediate-state dipole](M3_ADC_ESA.md#ordered-operator)
$D$ is ground-subtracted, including for $n=m$. In particular, forming
the diagonal by subtracting two absolute state densities would lose
the [doubles-weighted MP correction](M3_ADC_TWO_PHOTON.md#independent-checks).
Transpose each contribution into $(a,b,c)$ order and **sum all six**,
also at equal frequencies. In the static case all denominators are
real and the tensor is fully symmetric.

With explicit `damping=Γ` use real $u,v$ and replace the leg
frequencies in the two denominators by
$(-u-v-i\Gamma,u+i\Gamma,v+i\Gamma)$. The sum-frequency denominator
therefore has one width. This is the convention of the authors'
[damped expression](https://github.com/maxscheurer/responsefun/blob/de4a967e73f20e4301d13365976d027f54e60789/examples/beta_complex.py).
For analytic continuation of the undamped expression supply complex
inputs with `damping=0`. The sum-frequency leg then contains the sum
of their imaginary parts. For example, giving both incident photons
a positive imaginary part $\eta$ makes that width $2\eta$.

`frequency` holds the input pairs. `beta` always has shape
`(npairs, 3, 3, 3)`, with output index first. `terms` keeps the
six contributions in `metadata["orders"]` order. `shifts` and
`residual` each have shape `(npairs, 6, 2)`. Their last dimension
follows the left and right resolvents. Frequencies and damping are
in hartree. Dipoles and hyperpolarizabilities are in atomic units.

`vector` gives $b_i=\sum_j(\beta_{ijj}+\beta_{jij}+\beta_{jji})/5$
and `parallel` projects it along the permanent dipole. `dipole` includes
the fixed-orbital MP2 electronic density, doubly occupied frozen
orbitals and nuclear charges. Below $10^{-9}$ a.u. the projection
is undefined. For a charged system its direction can depend on the
chosen `origin`, which defaults to the center of nuclear charge.
The tensor itself is invariant under a common origin shift.

## Propagation and limits

The [linear response solver](M3_ADC_POLARIZABILITY.md#operator-and-propagation)
eliminates the diagonal doubles block at shifts $-z_i$ and $z_k$.
The two sources use positive position integrals. Their electron
signs cancel and the middle operator supplies the remaining minus
sign. Restore ordered doubles on both sides for the ISR contraction
in the physical singlet metric. This contraction is bilinear. A
Hermitian inner product there would conjugate one frequency and
change even the complex SHG sign in some components.

A real Hamiltonian allows reuse of conjugate systems. The symmetric
middle operator allows transposing a reversed pair of propagators.
At most six distinct three-column solves are needed per request,
one at zero frequency, and four at nonzero real SHG. `metadata["solves"]`
counts them for each pair. `batch_size` bounds simultaneous shifted
systems and `block_size` tiles a virtual index. All restored vectors
belong to just one pair at a time. `max_memory` controls the estimated
workspace in decimal MB, including an allowance for spin-expanded
blocks. Integral transformations and library memory pools consume
additional memory.

Undamped frequencies near a singlet root or a bare doubles pole
are rejected by the [rank check](M1_RADC_LOWEST.md). The latter
can be a singularity of elimination even when the complete ADC
matrix is invertible. Use physically justified damping or move
the frequency. The maximum allowed absolute residual on the folded
system is $10^{-8}$. A small residual near resonance alone cannot
certify convergence with respect to lifetime or basis set.

## Literature and independent calculations

We verified [Papapostolou et al., Supporting Information, Figure 1 and
Table 1](https://doi.org/10.1021/acs.jctc.3c00456.s001)
([open copy](https://ndownloader.figshare.com/files/42286452),
MD5 `ba5ce934033dc42d3dfb2a1b9bae1409`) and reran the authors'
[responsefun example](https://github.com/maxscheurer/responsefun/blob/de4a967e73f20e4301d13365976d027f54e60789/examples/second_order_nlo.py).
Only the abstract was available for the
[main article](https://doi.org/10.1021/acs.jctc.3c00456).
The example supplies the geometry above, $\omega=0.0656$ hartree,
all-electron SCF and the dipole projection. On the same orbitals,
with the response threshold tightened to $10^{-9}$, all four
aug-cc-pVDZ tensors agree with the symbolic ISR calculations within
$6.3\times10^{-9}$ a.u. on CPU and A100. The separate STO-3G example at
$u=v=0.5$ and $\Gamma=0.01$ agrees within $2.7\times10^{-9}$ a.u.
It gives $\beta_\parallel=-5.831755-2.910675i$.

For the d-aug-cc-pVDZ check we used the same geometry and
[second diffuse shells](../benchmarks/ccsd_quadratic_water.py).
The table does not specify separate coordinates or a core choice.
Interpret the first block, printed as $\lambda\to0$, as the
zero-frequency limit. The [example](https://github.com/maxscheurer/responsefun/blob/de4a967e73f20e4301d13365976d027f54e60789/examples/second_order_nlo.py#L61-L67)
uses explicit zero frequencies for the static value. For both
finite wavelengths the calculation uses $10^7/\lambda_{\rm nm}$
in cm⁻¹ converted to hartree.

| Water $\beta_\parallel$ (a.u.) | SI Table 1, ADC(2), D | All electrons | O 1s frozen | Gas-phase EFISH |
|---|---:|---:|---:|---:|
| Static | −24.2 | −24.24579 | −24.25388 | |
| SHG, 1064 nm | −26.8 | −26.78251 | −26.79039 | −19.2 ± 0.9 |
| SHG, 694.3 nm | −31.1 | −31.08125 | −31.08878 | −22.0 ± 0.9 |

The all-electron values reproduce the three printed entries to one
decimal place. Freezing O 1s crosses the static rounding boundary.
The 35,510-dimensional all-electron ADC space uses a 260-dimensional
singles solve. CPU and A100 values of the projection agree within
$5\times10^{-11}$ a.u. [Kaatz, Donley and Shelton, Tables II and VI](https://www.physics.unlv.edu/~shelton/pdf_mypapers/JChemPhys_108_849_1998.pdf#page=7)
report the 1064 nm electric-field-induced second harmonic generation
(EFISH) measurement and list the earlier 694.3 nm result. The
unadjusted electronic ADC(2) response has larger magnitudes by 7.58
and 9.08 a.u. No vibrational averaging or empirical scaling is used.

The [benchmark](../benchmarks/adc_hyperpolarizability.py) also
computes the double sum explicitly. Eight determinant cases cover
250 singlets across H₂, LiH and water, frozen occupied and virtual
orbitals and separately fitted integrals. For each case we check six
real or complex pairs and two damped pairs. On CPU and A100 all six
orderings agree within $3.3\times10^{-10}$ a.u. and their sums within
$5.2\times10^{-10}$ a.u. Richardson extrapolation of the permanent
dipole in a direct determinant-based field Hamiltonian gives the
full static tensor within $1.1\times10^{-7}$ a.u. The independent
65-state water archive gives the eight tensors within
$2.3\times10^{-11}$ a.u.

## Reproduction

```sh
python -m benchmarks.adc_hyperpolarizability
python -m benchmarks.adc_hyperpolarizability --water
python -m pytest -q tests/test_adc_hyperpolarizability.py tests/test_adc_hyperpolarizability_gpu.py
```

For the optional external checks use the [Gator checkout and
archive](M3_ADC_TWO_PHOTON.md#independent-checks), adcc 0.17.0,
SymPy 1.13.0 and anytree 2.13.0. The benchmark temporarily aliases
the moved `product_trace` during import. The authors' symbolic
calculation uses the CPU. Add `--gpu` to each benchmark to run the
Electrolites part on CUDA.

```sh
git clone https://github.com/maxscheurer/responsefun.git responsefun
git -C responsefun checkout de4a967e73f20e4301d13365976d027f54e60789
export PYTHONPATH="$PWD/responsefun:$PWD/gator-respondo:$PYTHONPATH"
python -m benchmarks.adc_hyperpolarizability --archive h2o_sto3g_adc2.zarr
python -m benchmarks.adc_hyperpolarizability --author
python -m benchmarks.adc_hyperpolarizability --complex
```
