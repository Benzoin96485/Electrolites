# Spin-adapted CVS-ADC(2) for closed-shell core spectra (G06, G12)

`electrolites.radc_cvs.CVSIP` gives vertical ionizations and sudden XPS
strengths for **doublets**. `CVSEE` gives neutral **singlets** and
length-gauge XAS. Both use a converged real molecular RHF reference on
one GPU. They preserve the supplied orbital energies and occupations.
For complete ionization groups on either backend, see
[CVS-IP windows](M3_ADC_CVS_IP_WINDOW.md).
For a checked neutral window on either CPU or GPU, including triplets
and spin-orbit mixing, use [`adc_ee.solve` and `adc_soc`](M3_ADC_CVS_SOC.md).
For an open-shell reference use [CVS-IP-UADC(2)](M1_UADC_CVS.md) or
[CVS-EE-UADC(2)](M1_UADC_XAS.md).
Use [`adc_ops.analyze`](M3_ADC_OPS.md) to obtain both absorption
gauges, ECD and full plane waves from full-moment CVS-EE roots.
For permanent dipoles, relaxed densities and nuclear derivatives of
either core spectrum, see [restricted ADC gradients](M3_RADC_GRAD.md).

## Oxygen K edge in water

This small basis is a numerical example. Core spectroscopy requires
checks of basis convergence and the choice of core orbitals.

```python
import numpy as np
from pyscf import gto, scf
from pyscf.data.nist import HARTREE2EV
from electrolites.radc_cvs import CVSIP, CVSEE
from electrolites import adc_population

mol = gto.M(atom="O 0 0 0; H 0 .75 .49; H 0 -.8 .52",
            basis="cc-pvdz", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
grid = np.linspace(510., 590., 1601)

ip = CVSIP(mf, ncvs=1)
energy, vectors, poles, amplitudes = ip.kernel(nroots=4)
print(energy * HARTREE2EV, poles)
dyson_ao = ip.compute_dyson_mo()
xps = ip.spectrum(grid, fwhm_ev=0.4)

ee = CVSEE(mf, core_orbitals=[0]).density_fit("cc-pvdz-ri")
omega, singlets, f, transition = ee.kernel(nroots=4)
print(omega * HARTREE2EV, f)
xas = ee.spectrum(grid, fwhm_ev=0.3)
parallel = ee.spectrum(grid, fwhm_ev=0.3, polarization=[0, 0, 1])
state, = adc_population.solve(ee, indices=(0,))
```

Both constructors default to conventional integrals. Call
[`density_fit(auxbasis)`](M1_ADC_DF.md) on either solver for a separate
correlation fit. An SCF fit has no effect on this choice.
The example's first ionization uses conventional integrals and its
first excitation uses fitted integrals.

## Selecting the space

Give exactly one of `ncvs=k` for the first `k` occupied spatial MOs or
`core_orbitals=[...]` for an explicit set. Both selectors count from
the original zero-based RHF order **before freezing**. Use `frozen=k`
to freeze the first `k` occupied MOs or give a list including occupied
and/or virtual indices. A selected orbital must stay active. For CO
with oxygen 1s first, `CVSIP(mf, core_orbitals=[1], frozen=[0])`
selects carbon 1s and freezes oxygen 1s. Leaving out `frozen` keeps
oxygen 1s in the reference and allows it to be an additional hole.
`ncvs=2` selects both edges and returns their lowest roots in energy
order. Construct a fresh solver to change the selection.

The two independent switches give different default CVS models.

| Solver | `correlate_core` | `include_double_core` | Default excited configurations |
|---|---|---|---|
| `CVSIP` | `True` | `True` | 1h and 2h1p with at least one selected hole |
| `CVSEE` | `False` | `False` | 1h1p and 2h2p with exactly one selected hole |

With `correlate_core=False`, the perturbative reference amplitudes
exclude the selected holes. The solver masks both occupied endpoints
of the driving term before computing first-order doubles and removes
the corresponding external indices from second-order amplitudes.
The original two-electron integrals enter the excited-state action.
The selected MOs retain their RHF occupations. `kernel_gs()` computes
the reference for this same choice. `e_corr` is its MP2 correlation
energy in hartree. The `include_double_core` switch affects only the
excited configurations. Changing either switch defines a different model.

The ionization default follows the single-reference CVS selection of
[de Moura and Sokolov, §2](https://arxiv.org/pdf/2112.00505#page=3).
The neutral default uses the `cv` and `cvov` blocks of
[Herbst and Fransson, Fig. 1](https://arxiv.org/pdf/2005.05848#page=2)
and the core-separated reference used by adcc.
[Herbst et al., Fig. 6](https://arxiv.org/pdf/1910.07757#page=19)
illustrate separate core and frozen selections.

## Results and normalization

`kernel(nroots=k)` returns `(E, U, P, X)` as NumPy arrays. Energies
are in hartree. `U` holds one column per root with zeroes outside
`configuration_indices`. It uses the full active restricted layout
below so it can also serve as a restart `guess`. `dimension` counts
the independent spin-adapted configurations.

| | IP | EE |
|---|---|---|
| `U` rows in C order | `i` then `aij` | `ia` then `ijab` |
| `X` shape | (active MO, root) | (root, active MO, active MO) |
| `P` | Spin-summed pole strength | Isotropic oscillator strength |
| Per-core leading weights | `one_hole_weights()` | `single_weights()` |

For IP, `X` describes one spin partner and $P_k=2\sum_p X_{pk}^2$.
A single member of the doublet carries $P_k/2$. The AO Dyson columns
are $C X$, with $C$ the active RHF coefficients. See
[Banerjee and Sokolov, Eqs. (15)–(17) and (28)–(37)](https://arxiv.org/pdf/2012.06714#page=4).
For EE, the leading block of `X` is occupied–virtual. The spin-summed
AO transition density with particle rows is $\sqrt{2} C X_k^T C^T$.
`transition_density_ao()` returns these matrices in root order.
`transition_dipole()` returns $\boldsymbol\mu_k$ in atomic units.
For a real unit vector $\mathbf e$,

```math
f_k=\frac{2}{3}E_k |\boldsymbol\mu_k|^2,\qquad
f_{k,\mathbf e}=2E_k|\mathbf e\cdot\boldsymbol\mu_k|^2 .
```

This uses the length-gauge definition of
[Stahl and Sokolov, Eqs. (6)–(7)](https://arxiv.org/pdf/2403.06241#page=2).
`oscillator_strengths(polarization=...)` normalizes the direction.
Both spectra use unit-area Lorentzians and return weighted strength
per eV. XPS intensities omit continuum matrix elements. Neither
spectrum includes environmental, lifetime or vibrational models.

Roots include dark states. For a degenerate group, sum the strengths
over the **complete** group. Root vectors and polarization components
can rotate within that space. When possible the solver checks one
extra root. A gap at the cut of at most $10^{-8}$ hartree sets
`truncated_multiplet=True` and emits a warning. Increase `nroots`
until the group is complete. The guard root is excluded from the
returned arrays and spectrum. [State analysis](M3_EOM_POPULATION.md)
requires an isolated EE root and full moments. Use
`adc_population.solve` for these fixed-orbital densities and for
[ionized doublets or complete charged groups](M3_RADC_CHARGED.md).
The raw PySCF density methods are unsupported on this GPU solver.

## Physical spin coordinates

A raw restricted vector has the Euclidean singles metric. IP opposite-spin
doubles have coefficients $d_{aij}$ and identical-spin doubles have
$d_{aij}-d_{aji}$ for $i>j$. The squared norm is
$\|d\|^2+\tfrac12\|(I-P_{ij})d\|^2$. For singlet EE, each singles
spin component is $u/\sqrt{2}$. Opposite-spin doubles are $d/\sqrt{2}$
with $d_{ijab}=d_{jiba}$. Each like-spin component on strict hole
and particle pairs is $(I-P_{ab})d/\sqrt{2}$. Spin summation gives

```math
G_{\rm IP}=2I-P_{ij},\qquad G_{\rm EE}=I-\tfrac12 P_{ab}
```

on doubles. The IP even/odd exchange eigenvalues are 1 and 3, and
the EE values are 1/2 and 3/2. An isometry $B$ selects all permitted
IP rows and one representative per EE joint-exchange orbit. It gives
weight $1/\sqrt{2}$ to each distinct partner and weight 1 to a fixed
pair. In that reduced space the action for orbital matrix $M$ is

```math
H=G^{1/2} B^T M B G^{-1/2},\qquad U=B G^{-1/2}Y,\qquad H Y=Y E .
```

The exchange operators commute with selection. This makes $H$ symmetric
and the columns of $U$ metric-orthonormal, including repeated roots.
For $c$ selected holes, $o$ active occupied MOs, $v$ virtual MOs and
$d=1$ if double-core configurations are included ($0$ otherwise), put
$h=2c(o-c)+dc^2$. The dimensions are $c+vh$ for IP and
$cv+(v^2h+dcv)/2$ for EE. Water/STO-3G at the defaults has 19 IP
doublets and 18 EE singlets. The latter occupy 34 permitted rows of
a 110-row restricted vector.

## Device work and limits

GPU kernels perform integral transformation, MP amplitudes, the
projected matrix action, eigensolution and transition moments. At
dimension up to 512 the solver reconstructs the symmetric matrix
from singles columns and the ADC(2) doubles diagonal. Larger spaces
use symmetric Davidson. `residual` is the norm in the projected
orthonormal space. The reference, one-body AO inputs, index setup,
final arrays and spectral broadening use the host. Trial vectors
are compressed, but each action still uses full active tensors.
Conventional EE full moments use [AO exchange](M1_ADC_EXCHANGE.md)
on ordered hole-pair densities.
Fitted EE uses the [slabbed ladder contraction](M1_ADC_DF.md).
Neither path automatically lowers the property order or switches
integral models on a memory failure.

`compute_properties=False` skips moments and returns `P=X=None`.
`approx_trans_moments=True` drops the second-order corrections to
the transition amplitudes. Both options preserve the secular matrix.
Use canonical occupied-first RHF orbitals and a positive gap. The
solver checks occupations and orthonormality and assumes canonicality.
Only full Coulomb molecular ADC(2) is supported. Triplet XAS,
spin–orbit coupling, ADC(2)-x and ADC(3) are outside this interface.
Setting `ncvs` on the valence GPU `RADC` raises an error.
[ORCA 7 §5.5.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
excludes core targeting in ADC2. The controls below use independent
spin calculations, PySCF, adcc and published data.


## Reproducing the checks

```bash
python -m benchmarks.radc_cvs --cpu-only
python -m pytest -q tests/test_radc_cvs.py tests/test_radc_cvs_gpu.py
python -m benchmarks.radc_cvs
python -m benchmarks.radc_cvs --adcc
python -m benchmarks.radc_cvs --cfour "$basis_dir"
```

The first command needs PySCF and SciPy. The projection tests import
CuPy, and the GPU tests and benchmarks require a CUDA device. The
optional `--adcc` control uses adcc 0.17.0. For `--cfour` prepare
[the four CFOUR basis pages](M1_UADC_CVS.md) for H, C, O and F in
`$basis_dir`. The benchmark uses the single-reference SR-ADC(2)
column of [de Moura and Sokolov, Table 1](https://arxiv.org/pdf/2112.00505#page=6),
spin-free X2C-1e RHF orbitals and the geometries in
[Liu et al., SI Table S1](https://doi.org/10.1021/acs.jctc.8b01160.s001).

| K edge | `ncvs` | Published (eV) | GPU (eV) |
|---|---:|---:|---:|
| HF, F | 1 | 691.99 | 691.991312 |
| H₂O, O | 1 | 538.68 | 538.684088 |
| CO, O | 1 | 540.95 | 540.949731 |
| CO, C | 2 | 298.58 | 298.575055 |

[The independent control](../benchmarks/radc_cvs.py) builds a
spin-orbital IP matrix or a Slater–Condon EE matrix. It enumerates
determinants with $M_S=1/2$ or 0 and finds the null space of $S_+$.
This picks out doublets or singlets without using the restricted
projection or metric. The test checks that the secular matrix leaves
this space invariant. It compares every water/STO-3G root for all
four combinations of the two switches in each sector. A CPU test
also checks 2,400 spaces covering every nonempty core mask through
six occupied and five virtual orbitals. The fitted
tests form the dense AO tensor $T J^{-1} T^T$ independently on the
CPU with `cc-pvdz-ri`. For cc-pVDZ, PySCF uses that tensor in its
packed IP-CVS implementation. The adcc test supplies transformed
blocks to its PySCF provider because the stock adapter recomputes
integrals from the molecule. The reference orbitals are identical.

For each complete group, the table gives maximum absolute errors in
energy, total strength, and the largest element of the Dyson
amplitudes (IP) or spin-summed AO transition density (EE) after a
common orthogonal alignment. The larger controls use four water
and five CO singlets, plus the first ionization for water and both
CO core selections. CO XAS roots 1–2 and 4–5 are degenerate pairs.
The quoted results used PySCF 2.13.0 and a single NVIDIA A100.

| CPU control | Roots | Energy (Eh) | Strength | Transition |
|---|---:|---:|---:|---:|
| Water, spin projection | 150 | 4.62e−14 | 1.34e−14 | 4.07e−13 |
| Water, spin projection with fit | 37 | 3.55e−14 | 7.70e−15 | 2.25e−13 |
| PySCF metric IP, water cc-pVDZ | 4 | 2.13e−14 | 1.89e−14 | 5.41e−13 |
| PySCF IP, cc-pVDZ | 3 | 1.78e−14 | 2.73e−14 | 7.65e−14 |
| PySCF IP, cc-pVDZ with fit | 3 | 1.42e−14 | 7.11e−15 | 2.00e−15 |
| adcc, cc-pVDZ | 9 | 3.86e−12 | 8.84e−12 | 9.79e−10 |
| adcc, cc-pVDZ with fit | 9 | 5.29e−13 | 8.62e−12 | 9.51e−10 |

### Two PySCF 2.13 diagnostics

Use the water geometry in the example and conventional cc-pVDZ
integrals. With `ncvs=1` and four roots, PySCF's independent
`radc_ip_cvs` solver returned two roots at 21.2239001307 hartree.
Both residuals were at most $1.36\times10^{-14}$, yet the normalized
vectors had a mutual metric overlap of −0.19574149. The raw pair
strength in that run was $1.34599497\times10^{-6}$. This value can
depend on the eigensolver's choice of vectors. The `--cpu-only`
diagnostic reconstructs the same 172-row PySCF matrix in its
`cc, cv, vc` order and solves $G M y=\omega G y$ with
`scipy.linalg.eigh`. Its orthonormal pair has summed strength
$1.38685750\times10^{-6}$, reproduced on the GPU.

For CO at 1.13 Å, `ncvs=1`, one oxygen root and conventional cc-pVDZ,
the raw PySCF vector had residual $7.28\times10^{-8}$ against a
requested $10^{-9}$. The single-root controls therefore refine the
same PySCF action with `lindep=1.e-26` and report both residuals.
In this case refinement changed the energy by $5.62\times10^{-10}$
hartree and brought the residual below $10^{-14}$.

To verify the lowest physical levels independently of the iterative
solver, pass the completed parent to
[`radc_count.audit`](M1_RADC_LOWEST.md#core-projections). For example,
`radc_count.audit(ee, nroots=2)` checks the first two singlet energies
and additional reported members of the boundary group. The check uses
the same correlation, active-space and double-core choices as the solve.
