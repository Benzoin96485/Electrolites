# NMR shieldings, NICS and spin-spin couplings of SCF references

`electrolites.nmr` covers the roadmap items I05 (NICS, range-separated and
meta-GGA shieldings, spin-only paramagnetic shifts) and I07 (spin-spin
couplings of closed and open shells). It runs on the CPU or the GPU,
depending on where the reference lives. The older GPU classes
`nmr_uks.NMR` and `ssc_gpu.SSC` now accept range-separated hybrids too.

```python
from pyscf import dft, gto
from electrolites import nmr

mol = gto.M(atom="O 0 0 0; H 0 .757 .587; H 0 -.757 .587", basis="def2-svp")
mf = dft.RKS(mol, xc="camb3lyp")              # or UKS, and .to_gpu()
mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)

s = nmr.shielding(mf)                         # s["total"][atom, B, m] in ppm
p = nmr.shielding(mf, points=[[0, 0, 4.]])    # any point, in bohr
nmr.analyze(s["total"][0])                    # principal values, span, skew
j = nmr.spin_spin(mf, [(0, 1), (1, 2)])       # j["J_iso"]["total"] in Hz

# for a reference mf_ring whose atoms 0 to 5 form a ring, heights in angstrom
r = nmr.nics(mf_ring, ring=[0, 1, 2, 3, 4, 5], heights=(0., 1.))
r["iso"], r["zz"]
```

## Supported references

| | shielding, NICS | spin-spin coupling |
|---|---|---|
| RHF, UHF, RKS, UKS | yes | yes |
| LDA, GGA, global and range-separated hybrids | yes | yes |
| meta-GGA with ρ, ∇ρ and τ | Dobson's current-corrected τ | same, in the PSO term |
| molecular density fitting | RI-J and RI-JK | RI-J and RI-JK |
| [Equilibrium C-PCM, COSMO, IEF-PCM, SS(V)PE](M3_NMR_CPCM.md) | London response of the solvent potential | longitudinal spin and charge response |

ROHF/ROKS, ECPs, X2C, other solvents, QM/MM, nonlocal correlation, Laplacian
meta-GGAs and fractional occupations are rejected. The perturbative part of a
double hybrid is not included. The SCF must be converged to an orbital
gradient below 1e-4. Contact terms need basis functions with tight s
exponents, such as pcJ-n.

### GPU UHF and UKS class

The GPU class `nmr_uks.NMR` also differentiates RI-J and RI-JK
references, retaining its `mo10` orbital coefficients, `shielding_nuc`
selection, `cphf` switch and per-stage timings.

```python
from electrolites.nmr_uks import NMR

# gpu_mf is a converged molecular UHF or UKS reference on the GPU
obj = NMR(gpu_mf)
obj.shielding_nuc = [2, 0]
sigma = obj.kernel()
```

The class uses `host_2e` for explicit conventional two-electron
derivatives, including direct exchange for RI-J. The fitted terms
use host auxiliary integrals and device contractions. With `cphf=True`
a pure meta-GGA still requires a coupled solve because the current
responds to the field. Both the explicit and induced operators use the
spin-resolved Dobson correction. Use `nmr.shielding` for finite moments,
C-PCM or arbitrary probe positions. The class excludes nonlocal
correlation and Laplacian-dependent functionals.

In the earlier class the explicit London potential used conventional
J and K on a fitted SCF reference. Its odd response also went through
[the native fitted J contraction](M3_EPR_RESPONSE.md#fitted-exchange-for-antisymmetric-densities).
The [diagnostic](../benchmarks/nmr_uks_ri.py) uses the same orbitals
in all comparisons. It switches independently between conventional
and fitted explicit fields and between the native GPU response and
the antisymmetric exchange kernel. On an A100 with GPU4PySCF 1.8.1
the largest differences from CPU `nmr.shielding` for NH₂/STO-3G
with `weigend`, across all nuclear tensors, were

| Reference | Earlier RI-J (ppm) | Earlier RI-JK (ppm) | Corrected maximum (ppm) |
|---|---:|---:|---:|
| UHF | 0.01347 | 375.03442 | 2.43e-9 |
| PBE | 0.01420 | 0.01420 | 6.26e-13 |
| CAM-B3LYP | 0.01399 | 468.94829 | 2.87e-9 |

The large discrepancies arise for fitted exchange with a nonzero
fraction of exact exchange. PBE has no exchange coupling between
the perturbed orbitals and exhibits only the explicit-field error.
For RI-JK UHF the native response with a corrected explicit source
still differs by 375.03081 ppm. Changing only the response leaves
0.03800 ppm. The analogous CAM-B3LYP values are 468.94774 and
0.01881 ppm.

Independent complex UHF energies with a Cartesian expansion of the
London orbitals verify projected shieldings of N and one H with both
fits. The largest discrepancy at steps 0.001 and 0.0005 a.u. is
4.46e-6 ppm. At twice these steps the N error reaches 2.56e-5 ppm.

```sh
python -m benchmarks.nmr_uks_ri --diagnostic
python -m benchmarks.nmr_uks_ri --atom 0
python -m pytest -q tests/test_nmr_uks_ri.py
```

### One-electron references

PySCF's `scf.UHF(mol)` with one electron uses `HF1e`. This solver
diagonalizes the core Hamiltonian directly, including for virtual
orbitals. The same convention must hold in the stationarity check,
the explicit London derivative and the even and odd induced fields.
A density-fitting wrapper preserves that eigensolver.
An explicitly constructed `scf.uhf.UHF(mol)` may retain a virtual
Coulomb and exchange block. Its response still differentiates the full
Fock matrix, as does a UKS calculation with its exchange-correlation
potential.

For the asymmetric H₃²⁺ ion in [the control](../benchmarks/hf1e_magnetic.py)
with 6-31G*, the former conventional result for the first proton was
$\sigma_{xx}=19.09869$ ppm. The RI-JK value was 19.09855 ppm.
Rebuilding a fitted J with exact K for RI-J gave a spurious
occupied–virtual gradient of $2.68\times10^{-4}$. Direct generalized
diagonalization in a Cartesian expansion of the London basis gives
19.457747668 ppm for the point moment and 10.205841013 ppm for
a Gaussian exponent of 2.5 bohr⁻². With the core Fock, all three
settings agree with both complete tensors within $1.2\times10^{-12}$
ppm. The residual gradient is $2.3\times10^{-16}$ or less.

Projecting the one-body spin–orbit operator on the independent
imaginary density reproduces its g contribution within
$1.4\times10^{-13}$ ppm. A separate real-space integration with
two Gaussian moments and re-diagonalization under each sign of the
perturbation verifies all five projected spin-spin contributions
within $3\times10^{-10}$ in $10^{19}$ T²/J. This example tests the
one-electron response equations, with no pair correlation energy.

```sh
python -m benchmarks.hf1e_magnetic --method ri-j --width 2.5
python -m pytest -q tests/test_hf1e_magnetic.py
```

## Fitted and finite-moment shieldings

```python
fit = dft.RKS(mol, xc="camb3lyp").density_fit(auxbasis="weigend", only_dfj=True)
fit.run(conv_tol=1e-12, conv_tol_grad=1e-8)
opts = dict(atoms=[1, 0], magnetization={0: "charge", 1: 2.5})
sigma = nmr.shielding(fit, **opts)
parts = nmr.orbital_shielding(fit, **opts)
probe = nmr.nics(fit, ring=[0, 1, 2], heights=[0., .8], magnetization={1: 2.5})
```

Here the three sites place two illustrative probes relative to the
molecular plane. The NICS sign is minus the shielding. Heights are
signed distances in angstrom, while explicit `points` are in bohr.

The [London derivative](M3_MP2_MAGNETIC.md#fitted-shielding) uses the
SCF auxiliary basis for J and, in RI-JK, for K. `only_dfj=True` retains
direct exchange including its range-separated term. In RI-JK the
long-range interaction uses its own erf metric. For GPU4PySCF RI-J
load the [fastdfj patch](README_fastdfj.md) before SCF. Both fits support
[Gaussian surface charges in PCM](M3_NMR_CPCM.md). The point-surface
driver still requires conventional SCF.

`magnetization` specifies the magnetic moment's spatial distribution.
Choose `"point"` (default), `"charge"` for the nuclear charge model or
a positive Gaussian exponent in bohr$^{-2}$. A mapping addresses absolute
zero-based atom indices. For `points` or NICS use indices in the list
of probes or heights, and give point or Gaussian moments. A probe
away from a nucleus has no charge model. Unspecified sites stay point
moments. The result field `magnetization_exponents` records the widths
in the selected order, with zero denoting a point. Probe width affects
the moment and mixed field operators. The orbitals, SCF potential and
cavity remain those of the supplied calculation.

The [independent current calculation](../benchmarks/nmr_ri.py) rebuilds
complex HF densities with Cartesian phase expansions and full
four-index integrals. For C-PCM it solves for the surface charges at
each iteration. The mechanical current uses the full phase on a real
grid. For a normalized Gaussian of exponent $z$, displacement $\mathbf u$
from the probe and regularized incomplete gamma function $P$, the
integrand contracted with the moment is

$$
 \frac{P(3/2,z|\mathbf u|^2)}{|\mathbf u|^3}
 \mathbf u\times\mathbf j(\mathbf r).
$$

The response uses all three Cartesian directions, time reversal and
extrapolation from 0.002 and 0.001 a.u. For H₂O RHF and NH₂ UHF in
STO-3G, with RI-J or RI-JK in vacuum or C-PCM, the largest of 72
element differences at $z=2.5$ is $9.62\times10^{-6}$ ppm on grid
level 3 and $3.35\times10^{-6}$ ppm on level 4. Twelve more KS cases
exercise LDA, PBE, hybrid TPSS, B2PLYP orbitals, CAM-B3LYP and
RSX-QIDH orbitals with explicit complex fields. The projected
differences are below $4\times10^{-5}$ ppm.

```sh
python -m benchmarks.nmr_ri --spin 1 --only --cavity gaussian --level 4
python -m pytest -q tests/test_nmr_ri.py tests/test_nmr_ri_gpu.py
```

## Shieldings

The shielding is the mixed second derivative of the energy,
$\sigma_{ab} = \partial^2 E/\partial B_a \partial m_b$. The first index is the
magnetic field and the second the nuclear moment. London orbitals
$e^{-i(\mathbf B\times\mathbf R_\mu)\cdot\mathbf r/2}\chi_\mu$ remove the
dependence on the gauge origin. With $D = D_0 + iB D_1$,

$$\sigma_{ab} = \mathrm{tr}\,D_0 h^{11}_{ab} + \mathrm{tr}\,D_1^{a} h^{01}_b .$$

The occupied block of the first-order orbitals is $-S_1/2$. The rest solves

$$(\epsilon_a-\epsilon_i)U_{ai} + V[D_1]_{ai} = -(F_1 - \epsilon_i S_1)_{ai}.$$

For a range-separated hybrid with short-range fraction $c_S$ and long-range
fraction $c_L$, both $F_1$ and $V$ contain exchange $-c_S K-(c_L-c_S)K_\omega$,
where $K_\omega$ uses $\mathrm{erf}(\omega r)/r$. The London derivative of
$K_\omega$ uses the same integrals with the attenuated operator.

A point needs neither a nucleus nor a ghost atom, since its operators are
analytic. `nics` takes the least-squares plane through the listed atoms and
places points on the normal through the centroid. It returns $-\sigma$:
the isotropic value, $zz$ along the normal, and the in-plane average.

`analyze` uses the symmetric part with
$\sigma_{11}\le\sigma_{22}\le\sigma_{33}$: the span
$\Omega=\sigma_{33}-\sigma_{11}$, the skew
$3(\sigma_{iso}-\sigma_{22})/\Omega$ and the anisotropy
$\sigma_{33}-(\sigma_{11}+\sigma_{22})/2$.

### Meta-GGAs

The kinetic energy density of the zero-field functional is not gauge
invariant. For each spin the module uses Dobson's variable

$$\tilde\tau = \tfrac12\sum_i|(\mathbf p+\mathbf A)\psi_i|^2
 - \frac{|\mathbf j|^2}{2\rho},\qquad
 \mathbf j = \mathrm{Re}\sum_i\psi_i^*(\mathbf p+\mathbf A)\psi_i .$$

The first-order potential contains the London derivative of the $\tau$ matrix
and $-(v_\tau/\rho)\,\mathbf j_1\cdot\hat{\mathbf p}$. The induced part of
$\mathbf j_1$ couples the response equations even without exact exchange.
$\tilde\tau$ does not change when $\mathbf A$ shifts locally, so the vector
potential of the nuclear moment adds no term. This also gives the
diamagnetic and paramagnetic orbital couplings of meta-GGAs. The
Maximoff–Scuseria variable, without the current term, is not offered.

### Paramagnetic shift

`paramagnetic_shielding(A, g_N, T, spin=, g=)` returns

$$\sigma^{p} = -\frac{\mu_B S(S+1)}{3kT\,g_N\mu_N}\; g\,A$$

for $H = \mu_B \mathbf B g\mathbf S + \mathbf S A\mathbf I$, with $g$ indexed
[field, electron] and $A$ in MHz indexed [electron, nucleus]. Add it to
the orbital shielding. It applies to an isolated Kramers doublet
($S=1/2$) or to a spin multiplet without zero-field splitting, in the
high-temperature limit. `efg_hfc.hfc` gives the contact and dipolar $A$
without spin-orbit terms. $A$ and $g_N$ must belong to the same isotope, and
$A$ and $g$ to the same electron spin frame. Zero-field splitting, thermally
populated states and a computed $g$ tensor are part of [M3_PNMR.md](M3_PNMR.md).

### Division over orbitals

`orbital_shielding(mf, orbitals=None)` divides the tensors over any orthonormal
orbitals that do not mix occupied and virtual space, for example localized ones. With

$$D_{pq} = c_p^T S D S c_q,\quad D^B_{pq} = c_p^T S D^B S c_q,\quad
\sigma_{pq} = D_{pq} h^{BM}_{pq} + D^B_{pq} h^M_{pq},$$

an occupied orbital gets

$$\sigma_i = \sigma_{ii} + \tfrac12\sum_{j\ne i}(\sigma_{ij}+\sigma_{ji})
+ \sum_a(\sigma_{ia}+\sigma_{ai}).$$

This is the scheme of the ORCA keyword `LocOrbGBW`. The result has `dia`, `para_oo`,
`para_ov`, `total` and `pairs`, for both spins of an open shell. It differs from the natural
chemical shielding analysis, which divides over natural bond orbitals.

The contributions depend on the zero of the coordinates in the London phases, their
sum does not. The default `origin` is the center of nuclear charge, so moving the molecule
changes nothing. ORCA uses the origin of the input coordinates. In water a shift by
3 Å changes single contributions by up to 640 ppm. Compare molecules only with the
same choice.

## Spin-spin couplings

See also the [closed-shell MP2 response](M3_MP2_SSC.md) in the same units and index order.

With the reduced coupling
$K_{AB} = \partial^2E/\partial\mathbf m_A\partial\mathbf m_B$ and
$J = g_Ag_B\mu_N^2K/h$, the operators in atomic units are

| term | operator for nucleus A |
|---|---|
| DSO | $\alpha^4(\delta_{xy}\,\mathbf r_A\cdot\mathbf r_B - r_{B,x}r_{A,y})/(r_A^3r_B^3)$ |
| PSO | $\alpha^2(\mathbf r_A\times\mathbf p)/r_A^3$ |
| FC | $\alpha^2(8\pi/3)\,\delta(\mathbf r_A)\,\mathbf s$ |
| SD | $\alpha^2(3\mathbf r_A(\mathbf r_A\cdot\mathbf s)-r_A^2\mathbf s)/r_A^5$ |

`J` (Hz) and `K` ($10^{19}$ T²/J) hold each term, the traceless FC–SD cross
term and the total, as tensors [pair, m_A, m_B]. PSO takes three imaginary
right-hand sides per second nucleus, FC and SD take seven real ones.
The [DSO integral](#two-coulomb-fields) uses `nquad` points per radial integral (default 100).

**Open shells.** FC and SD are the longitudinal response of the
$M_S=S$ determinant: each operator component acts with the spin along the
quantization axis, and the three components are added. For a closed shell
this is exact by spin symmetry. For an open shell it is a convention, shared
with ORCA and pyscf-properties. The perturbation changes the total density,
so the Coulomb response is included. Spin-flip response and the first-order
hyperfine splitting are excluded.

An FC or SD response is meaningless if the reference has a triplet
instability. Check this first, for example with `mf.stability()`.

### Finite magnetic moments and fitted SCF

```python
j = nmr.spin_spin(fit, pairs=[(0, 1), (1, 0)], magnetization={0: 2.5, 1: 1.2})
```

Choose a point, the charge model or a positive Gaussian exponent
in bohr$^{-2}$ [as for shieldings](#fitted-and-finite-moment-shieldings).
The result `magnetization_exponents` lists **all** atoms in molecular
order. `g_factors` still sets the isotope or signed gyromagnetic
factor independently. It changes $J$ and leaves $K$ invariant.

Use the field of the chosen distribution for each factor of DSO and
each PSO perturbation. For a normalized Gaussian with potential $G$,
Poisson's equation gives the contact operator $C=-\nabla^2 G/3$.
The six independent components of SD are
$(\nabla\nabla G + C\,I)/2$. Contracting each collinear spin component
gives the SD coupling. The traceless cross term sums the contact at A
with the dipole at B and the dipole at A with the contact at B. These
two responses can have opposite signs. Exchanging A and B transposes
the complete coupling, including the generally nonsymmetric SD term.

The RI-J kernel uses fitted Coulomb and direct exchange, while RI-JK
fits both. On unrestricted references the spin perturbation can induce
a Coulomb and solvent response. The [independent calculation](../benchmarks/nmr_ri_ssc.py)
uses real-space Gaussian field integrals and reoptimizes separate complex
alpha and beta orbitals in each sign of the local perturbation. In C-PCM it
also solves for the new surface charges each iteration. The two steps
are 0.003 and 0.0015 a.u. The following maxima are projected differences
in $10^{19}$ T²/J over RHF H₂O and UHF NH₂ with STO-3G, RI-J or RI-JK,
in vacuum and with Gaussian C-PCM surface charges.

| DSO | PSO | FC | SD | FC–SD |
|---:|---:|---:|---:|---:|
| 1.90e-8 | 2.66e-8 | 9.61e-9 | 1.38e-8 | 4.53e-8 |

For example, the two cross responses for NH₂ in solution with RI-JK
are $+0.28897561$ and $-0.12045188$. Their sum $+0.16852373$ agrees
with the analytic cross response within $1.1\times10^{-8}$.
The [tests](../tests/test_nmr_ri_ssc.py) additionally check KS finite
perturbations, point/Gaussian pairs, isotope scaling, reversal of the
nuclei and the SCF part of the independent MP2 energy derivative.

```sh
python -m benchmarks.nmr_ri_ssc --spin 1 --cavity gaussian
python -m pytest -q tests/test_nmr_ri_ssc.py tests/test_nmr_ri_ssc_gpu.py
```

### Two Coulomb fields

At site $A$, write $\mathbf F_A=\mathbf r_A/r_A^3$. Its Gaussian-smoothed
counterpart $\mathbf G_A$ is the field of a unit normalized charge with
exponent $\lambda^2$. The analytic Coulomb integral can take either
charge. The second center is integrated using the finite interval

$$
\mathbf G_B=\frac{4\mathbf r_B}{\sqrt{\pi}}\int_0^\lambda
   t^2 \exp(-t^2 r_B^2)\,dt .
$$

The implementation adds $F_A G_B$ and $G_A F_B$ and subtracts $G_A G_B$
with the same index order. This keeps each singularity on the analytic
side and avoids large canceling derivatives of narrow Gaussians.
It also applies to the intersite hyperfine gauge term.

For $\lambda=12/R_{AB}$, the omitted short-range product has relative
factor $g(x)g(y)$, where $x=\lambda r_A$, $y=\lambda r_B$ and
$g(t)=\operatorname{erfc}(t)+2t\exp(-t^2)/\sqrt{\pi}$.
Since $x+y\ge12$ and $x^2+y^2\ge(x+y)^2/2$, this factor is at most
$(1+12/\sqrt{\pi})^2\exp(-72)<3.3\times10^{-30}$.
This is a bound on the integrand. It does not control quadrature or
roundoff or give a relative error on a small contracted tensor.

[Independent tests](../tests/test_dso_radial.py) integrate concentric
s functions in closed form. The angular integral of the second
Coulomb potential against the direction vector of the first selects
the dipole term. Differentiation with respect to the second center then
leaves elementary radial integrals inside and outside $R_{AB}$.
The primitive exponents span $10^{-2}$ to $10^6$ and distances 0.5 to
16 bohr. Exchanging the nuclei of axial HBr at 1.41 Å in def2-SVP
changed a Cartesian tensor component of the AO operator by $1.26\times
10^{-4}$ with the previous 100-point semi-infinite rule and
$2.18\times10^{-13}$ with the split integral at the same order. The
regression suite uses a tilted bond, both Cartesian and spherical AOs
and an independent order-160 evaluation.

The order of the two moments matters. With the first moment on the
left, expanding $(\mathbf m_A\times\mathbf r_A)\cdot
(\mathbf m_B\times\mathbf r_B)$ gives the dyadic
$-\mathbf r_B \mathbf r_A^T$. Equation (7) in each of the two
Helgaker articles below prints the other dyadic order. Use the transpose
for the `[pair, m_A, m_B]` convention here. In a separate test a tight
doubly occupied s orbital is displaced from the line through the two
moments. The test integrates the two vector potentials directly with
Gauss–Hermite weights. The two off-diagonal elements differ, and both
orders of the pair agree with the respective direct integrals.

## Validation

### Without other programs

`tests/test_nmr_response.py` has 22 tests (40 s on four threads). The
reference is a complex SCF with explicit four-index integrals and complex
London orbitals on the grid. It contains no response equations.

| Check | Result |
|---|---|
| Paramagnetic shielding from SCF at finite field, extrapolated from two steps: HF, HSE06, LC-BLYP and TPSS water, CAM-B3LYP and TPSSh NH₂ | < 2e-5 ppm, or 2e-6 relative to the largest element |
| GGA and meta-GGA potential at finite field against its own energy | < 1e-8 Eh |
| Couplings from SCF with finite nuclear moments: CAM-B3LYP water, UHF, CAM-B3LYP and TPSSh NH₂ | FC and total spin terms < 1e-5 relative, PSO < 1e-5 in K |
| Contact, dipolar and DSO operators against direct quadrature | < 2e-4, including the relative sign of FC and SD |
| RKS = UKS, and translation of the molecule by 7 bohr (HF, CAM-B3LYP, TPSSh) | < 1e-5 ppm and < 1e-5 in K |
| Limits ω→0 and ω→∞ against global hybrids, UKS | < 2e-4, or 2e-6 relative |
| Point at a nucleus, ghost atom, both sides of a ring, far field of a ring | pass |
| Paramagnetic term against Boltzmann averages for S = 1/2 and 3/2 | < 1e-3 relative (finite steps) |

`tests/test_nmr_response_gpu.py` compares CPU and GPU for five references,
including the London exchange with attenuated integrals on the device.

### ORCA 7.0.0

`benchmarks/nmr.py` holds the inputs and compares every tensor element
([data](../benchmarks/data/nmr_orca7.json)). Water and NH₂ use def2-SVP
with nine methods each. ORCA prints K with four decimals. The table gives
the largest absolute difference of any element.

| Method | σ water (ppm) | σ NH₂ (ppm) | K(DSO), K(PSO), K(SD) | K(FC) water | K(FC) NH₂ | 2×ORCA cross term + ours |
|---|---:|---:|---:|---:|---:|---:|
| HF | 3.5e−6 | 8.1e−5 | 5.0e−5 | 3.6e−5 | 3.7e−5 | 1.0e−4 |
| PBE | 1.8e−5 | 7.9e−5 | 5.2e−5 | 4.4e−5 | 4.5e−5 | 1.0e−4 |
| PBE0 | 9.0e−6 | 8.7e−5 | 4.9e−5 | 2.5e−5 | 1.3e−5 | 9.5e−5 |
| CAM-B3LYP | 5.3e−6 | 2.1e−5 | 5.0e−5 | 4.6e−5 | 4.7e−5 | 9.4e−5 |
| ωB97X | 4.0e−5 | 4.6e−3 | 5.1e−5 | 1.7e−4 | 1.7e−4 | 1.0e−4 |
| HSE06 | 5.8e−5 | 2.6e−5 | 5.1e−5 | 8.3e−5 | 6.2e−5 | 9.4e−5 |
| TPSS | 2.6e−5 | 6.7e−5 | 5.1e−5 | 1.6e−4 | 1.6e−5 | 1.1e−4 |
| TPSSh | 2.2e−5 | 7.7e−5 | 5.0e−5 | 1.3e−4 | 3.7e−5 | 1.1e−4 |
| r2SCAN | 2.1e−4 | 4.7e−3 | 1.7e−4 | 1.8e−3 | 1.1e−2 | 3.0e−3 |

Total energies agree within 5e-6 Eh, with the largest difference for ωB97X. ORCA and
PySCF use different grids, and r2SCAN converges slowest with them.

Benzene with r(CC) = 2.636 bohr, def2-SVP, in ppm. ORCA uses ghost atoms with a
tight s function. The largest tensor difference is 3e-3 ppm on the coarser
grids used here.

| Method | NICS(0) iso | NICS(0) zz | NICS(1) iso | NICS(1) zz |
|---|---:|---:|---:|---:|
| PBE0 | −8.859 | −13.187 | −11.249 | −29.543 |
| CAM-B3LYP | −8.835 | −13.100 | −11.203 | −29.457 |

`benchmarks/orbital_shielding.py` compares the division over canonical orbitals and
their pairs for H₂CO with HF and PBE0
([data](../benchmarks/data/orbital_shielding_orca7.json)). All contributions agree within
0.0053 ppm, and ORCA prints 0.01 ppm. For an unrestricted reference ORCA ignores the
keyword without a message.

### Differences from other programs

- **FC–SD cross term.** ORCA prints −1/2 times our tensor in all 18 cases,
  within its rounding or the grid error. SCF with a finite total FC+SD
  operator reproduces ours, and direct quadrature fixes the relative sign of
  the two operators. The term is traceless, so isotropic couplings agree.
  The reason for the ORCA factor is unknown.
- **Radial grids.** Contact couplings need dense grids near the nuclei. With
  `IntAcc 7.5` ORCA's largest K(FC) of water differs from the converged value
  by 1% for ωB97X and 0.7% for HSE06. With `IntAcc 11` the difference
  disappears. r2SCAN changes by 1.3% here between 60 and 100 radial points.
- **pyscf-properties, UHF/UKS couplings.** It omits the Coulomb response in
  the FC and SD terms. Without that response our K(FC) of NH₂/UHF (N–H) moves
  from 65.625 to 65.901, close to its 65.896. ORCA gives 65.625.
- **pyscf-properties, DSO tensor.** Its indices are transposed relative to
  the PSO tensor. `ssc_gpu.SSC.e11` follows it. The trace is unaffected.
- **GPU4PySCF 1.8.1.** The restricted `gen_response(hermi=2)` omits long-range
  exchange. This module and `ssc_gpu` build that response from `get_k`.
- **pyscf-properties, RKS shieldings.** It omits exchange when the short-range
  fraction is zero, as in LC-BLYP.

## Limits

- Only small molecules were compared. Timings and scaling were not measured.
  The DSO integrals and the per-nucleus operators run on the CPU, also with a
  GPU reference. For large closed shells `ssc_gpu.SSC` has a faster grid DSO.
- Relativistic operators for heavy elements are not available.
- Nothing was compared with experiment.
- Spectra are in [M3_NMR_SPECTRUM.md](M3_NMR_SPECTRUM.md).

## Sources

- London orbitals: Wolinski, Hinton, Pulay, [10.1021/ja00179a005](https://doi.org/10.1021/ja00179a005).
- Shielding and coupling operators: Helgaker, Jaszuński, Ruud, [10.1021/cr960017t](https://doi.org/10.1021/cr960017t).
- DSO and PSO operators, Eqs. (6)–(8), Helgaker, Watson and Handy
  [JCP 113, 9402 (2000)](https://trygvehelgaker.no/Publications/JChemPhys_113_09402_2000.pdf#page=2)
  and Eqs. (7)–(12), Helgaker, Jaszuński and Pecul
  [Prog. Nucl. Magn. Reson. Spectrosc. 53, 249 (2008)](https://trygvehelgaker.no/Publications/ProgNuclMagnResonsSpectrosc_053_00249_2008.pdf).
- Couplings from coupled perturbed density functional theory: [10.1063/1.1286806](https://doi.org/10.1063/1.1286806).
- Current-corrected τ: Dobson, [10.1063/1.464444](https://doi.org/10.1063/1.464444).
- Its use for shieldings: Schattenberg, Kaupp, [10.1021/acs.jctc.0c01223](https://doi.org/10.1021/acs.jctc.0c01223).
- The variant without the current: Maximoff, Scuseria, [10.1016/j.cplett.2004.04.049](https://doi.org/10.1016/j.cplett.2004.04.049).
- NICS: [10.1021/ja960582d](https://doi.org/10.1021/ja960582d) and [10.1021/ol0529546](https://doi.org/10.1021/ol0529546).
- Paramagnetic shifts: Kurland, McGarvey, [10.1016/0022-2364(70)90100-9](https://doi.org/10.1016/0022-2364(70)90100-9).

The two articles on DSO and PSO were checked against the operators above.
The London derivative of the Dobson term was derived from its definition
above and checked with finite fields and ORCA. The citations in this
section do not imply that every article has been read in full.
