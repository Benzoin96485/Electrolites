# Second hyperpolarizability with singlet ADC(2)

Use [`adc_second_hyperpolarizability.run`](../electrolites/adc_second_hyperpolarizability.py)
for the third-order electric response of a closed-shell molecule.
It evaluates all 81 Cartesian components of
$\gamma(-u-v-w;u,v,w)$ in atomic units, with all three intermediate
sums over the full active singlet space. At zero frequency this is the
third derivative of the induced dipole with respect to a static electric
field in the fixed electronic ADC model. The cubic coefficient in its
Taylor series is $\gamma/6$.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import adc_second_hyperpolarizability as hp

mol = gto.M(atom="O 0 0 .115082; H 0 .767545 -.460329; H 0 -.767545 -.460329",
            basis="aug-cc-pvdz", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
w = .0656
r = hp.run(mf, [(0., 0., 0.), (w, -w, 0.), (w, 0., 0.),
                (w, -w, w), (w, w, 0.), (w, w, w)])
assert r.gamma.shape == (6, 3, 3, 3, 3)
print(r.average.real)
print(r.gamma[-1, 2, 2, 2, 2], np.max(r.residual))
```

The four tensor axes are output $a$ followed by inputs $b,c,d$.
The example uses the coordinates, basis and rounded frequency of
[Papapostolou et al., third-order example](https://github.com/maxscheurer/responsefun/blob/de4a967e73f20e4301d13365976d027f54e60789/examples/third_order_nlo.py).
`average` is the isotropic parallel component
$\sum_{ij}(\gamma_{iijj}+\gamma_{ijij}+\gamma_{ijji})/15$.

| Process | Input triple | Water aug-cc-pVDZ average (a.u.) |
|---|---|---:|
| Static | $0,0,0$ | 1115.512319 |
| DC optical rectification | $w,-w,0$ | 1241.107746 |
| Electro-optic Kerr effect | $w,0,0$ | 1241.107746 |
| Intensity-dependent refractive index | $w,-w,w$ | 1389.475564 |
| Electric-field-induced second harmonic generation | $w,w,0$ | 1576.598402 |
| Third harmonic generation | $w,w,w$ | 2586.477167 |

Optical rectification and the Kerr effect have the same four signed
frequencies up to permutation. Their isotropic averages agree. Retain
the Cartesian axis order for a fixed molecule or polarization.

## Conventions and normalization

`freq` accepts one triple or many triples in hartree. Specify complex
external frequencies directly for analytic continuation. Their imaginary
parts also add in the middle propagator. No independent lifetime parameter
or causal linewidth model is assumed. An undamped one-, two- or three-photon
resonance, a dark pole or a bare doubles pole requires moving the shift.
The model uses clamped nuclei, canonical all-electron RHF in vacuum, the
length gauge and strict singlet EE-ADC(2) with full second-order electric
moments. The [first hyperpolarizability](M3_ADC_HYPERPOLARIZABILITY.md)
and [polarizability](M3_ADC_POLARIZABILITY.md) describe the parent
model. The [ORCA 7 electric property interface](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/electric.html)
describes static SCF hyperpolarizability. We have no native ORCA
comparison for this cubic ADC tensor.

Let $z=(-u-v-w,u,v,w)$ and take each permutation $(i,j,k,l)$ of its
four entries together with their Cartesian indices. The output stores
each term after restoring the original axis order. Write $M$ for the
excited-state ADC matrix, $R(x)=(M-xI)^{-1}$, $F_i$ for the ground to
excited dipole column and $B_i$ for the excited-state dipole with the
ground permanent moment removed. Transposes below include the physical
spin metric and are bilinear even at complex frequencies.

$$
 \begin{aligned}
 U&=-z_i,& V&=z_k+z_l,& W&=z_l,& S&=-z_k,\\
 C_{ijkl} &= F_i^T R(U) B_j R(V) B_k R(W) F_l,\\
 N_{ijkl} &= [F_i^T R(U) F_j]\,[F_k^T R(S) R(W) F_l],\\
 \gamma &= \sum_{\mathrm{24\ orders}}(C-N).
 \end{aligned}
$$

`connected` is $C$ and `normalization` is $N$ **before** subtraction.
The rank-one normalization correction survives at zero frequency. Both
terms and all 24 permutations follow the
[authors' explicit expressions](https://github.com/maxscheurer/responsefun/blob/de4a967e73f20e4301d13365976d027f54e60789/examples/third_order_nlo.py#L58-L96).
The second factor in $N$ is the metric product of two response columns.
This also works at $S=W$ without a divided difference. `shifts` and
`residual` use the order $U,V,W,S$ on the last axis. `residual` reports
the maximum absolute reduced equation error of the corresponding solve.
`metadata["orders"]` records the permutations.

## Dipole action and memory

The two ends reuse the three Cartesian columns of the linear response.
For each outer shift, the [dipole action](../electrolites/_adc_ee_dipole.py)
builds nine columns, one per pair of Cartesian indices. To see how the
doubles metric enters, write a response ket as $(x,d)$ in the spatial
representation. Simultaneous pair interchange leaves $d_{ijab}$ invariant.
For virtual-index exchange $P$, the dual doubles ket is $(I-P/2)d$.
The action obeys the defining identity

$$
 \langle L,B_j R\rangle_G =
 \sum_{pq} \mu^j_{pq}
 [D^{\alpha}_{pq}(L,R)+D^{\beta}_{pq}(L,R)] .
$$

Here $D$ is the [ordered ISR density](M3_ADC_ESA.md#ordered-operator).
We collect coefficients of the left singles and doubles in that density.
For the doubles the exchange factor $2I-P$ combines with the inverse
metric. Adding the simultaneous pair transpose restores both orientations.
For the singles the Gram correction is half the commutator of the
connected triples metric with the occupied and virtual dipole action.
The remaining terms include the MP2 singles and the mixed singles and
doubles densities. Tests evaluate the defining identity on independent
complex singles, doubles and mixed vectors.

Each distinct middle shift shares a Schur elimination across all required
pairs. Grouping by the shift leaves at most 36 right-hand sides. The
general solver takes Hermitian adjoints, so we conjugate the left source
before calling it to get the analytic transpose. The number of distinct
outer and middle systems per point appears in `metadata["solves"]`.
The static point needs one of each. No full excited-state matrix or
list of approximate intermediate eigenvectors is used.

Use `gpu=True` to run the transformations, dipole actions, elimination and
solves on CUDA. Returned tensors reside on the host. `block_size` tiles
virtual rows and `batch_size` limits simultaneous outer shifts. With
$n$ active occupied-virtual pairs, a response column uses $n+n^2$
spatial elements. Up to eight sets of outer columns and their inserted
operators coexist for one frequency triple. The workspace estimate in
decimal MB also reserves space for middle blocks, complex temporaries
and the host output. `max_memory` controls this estimate. External
integral and library allocations can require additional space.

## External data and independent checks

[Papapostolou et al., supporting information, Table 1](https://doi.org/10.1021/acs.jctc.3c00456.s001)
([open copy](https://ndownloader.figshare.com/files/42286452),
MD5 `ba5ce934033dc42d3dfb2a1b9bae1409`) gives the isotropic water values.
We used the Figure 1 coordinates and
[d-aug-cc-pVDZ shells](../benchmarks/ccsd_quadratic_water.py), with
35,510 singlet intermediates in the all-electron calculation. Table 1
does not specify a separate geometry, frozen core or frequency rounding
rule. The printed $\lambda\to0$ first block is interpreted as zero
frequency following the authors' static example.

| ESHG, a.u. | SI Table 1, D | Literal wavelength | O 1s frozen | Four-decimal frequency | Gas EFISH |
|---|---:|---:|---:|---:|---:|
| Static | 1947 | 1946.81743 | 1947.07827 | 1946.81743 | |
| 1064 nm | 2242 | 2242.62579 | 2242.93862 | 2242.27444 | 1800 ± 150 |
| 694.3 nm | 2776 | 2776.68446 | 2777.11214 | 2775.84229 | 2310 ± 120 |

The primary calculation converts $10^7/\lambda_{\rm nm}$ in cm⁻¹ to
hartree. At the two finite wavelengths it exceeds the printed values by
0.626 and 0.684 a.u., enough to change the rounded integers. The authors'
ruby example uses 0.0656 hartree. Applying four decimal places at both
frequencies (0.0428, 0.0656) reproduces the three printed integers.
This sensitivity check cannot establish the exact input used for the
table. [Kaatz, Donley and Shelton, Table III](https://www.physics.unlv.edu/~shelton/pdf_mypapers/JChemPhys_108_849_1998.pdf#page=3)
give the gas-phase measurements. The unadjusted all-electron values exceed
them by 443 and 467 a.u. Vibrational and thermal corrections are omitted.

The [paper](https://doi.org/10.1021/acs.jctc.3c00456) was available at
the abstract level. We checked the full supporting information, the
authors' symbolic code and numerical output separately. The source cites
Eq. 5.201 of [Principles and Practices of Molecular Properties](https://doi.org/10.1002/9781118794821).
That equation was not independently accessed.

The [independent benchmark](../benchmarks/adc_second_hyperpolarizability.py)
uses full determinant spectra of water, LiH, H₂ and water with occupied
and virtual spectators. Eight conventional and independently fitted
cases cover six frequency triples each, including complex arguments.
On CPU and A100 the largest absolute errors in individual terms and
the resulting tensors were $7.1\times10^{-10}$ and $7.2\times10^{-9}$
a.u. A separate static check diagonalizes the complete perturbed model
Hamiltonian, differentiates the induced dipole three times along a
general field direction and extrapolates in the field step. Its maximum
vector error divided by the larger of one and the largest absolute
reference component was below $8.6\times10^{-10}$.
The [original 65-state Gator archive](M3_ADC_TWO_PHOTON.md#independent-checks)
gives a maximum error of $1.61\times10^{-10}$ a.u. for $\gamma$.

For all six water processes above we compared the individual tensors to
the original responsefun 0.3.0 symbolic expressions evaluated with
adcc 0.17.0 and respondo 0.0.6. The author solver tolerances were set
to $10^{-9}$. Over both CPU and A100, the largest absolute differences
in the connected term, normalization, final $\gamma$ and isotropic
average were below $1.00\times10^{-7}$, $2.20\times10^{-8}$,
$9.80\times10^{-8}$ and $4.57\times10^{-8}$ a.u. respectively.

## Reproduction

Use the [first hyperpolarizability setup](M3_ADC_HYPERPOLARIZABILITY.md#reproduction)
for the original responsefun and Gator packages and the archive.
The default benchmark and `--water` need neither package. Append
`--gpu` to any command to evaluate the Electrolites kernel on CUDA.

```sh
python -m benchmarks.adc_second_hyperpolarizability
python -m benchmarks.adc_second_hyperpolarizability --archive h2o_sto3g_adc2.zarr
python -m benchmarks.adc_second_hyperpolarizability --water
python -m benchmarks.adc_second_hyperpolarizability --author
```

The [CPU](../tests/test_adc_second_hyperpolarizability.py) and
[CUDA tests](../tests/test_adc_second_hyperpolarizability_gpu.py)
also check rotations, molecular and orbital signs, all external
permutations, the isotropic projection by angular quadrature, one- and
two-photon poles and the location and sizes of the device solves.
