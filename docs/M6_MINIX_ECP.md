# Heavy elements in HF-3c

The [HF-3c driver](M6_COMPOSITE_3C.md) accepts H–Rn. Use the same core
convention throughout a calculation, including all fragments. Comparing
absolute SCF energies across core sizes mixes different Hamiltonians
and numbers of explicit electrons.

```python
from electrolites.composite_3c import composite

mf = composite(mol, 'HF-3c')                       # 28 core electrons on In–Xe
native = composite(mol, 'HF-3c', minix_ecp='orca7')
small = composite(mol, 'HF-3c', minix_ecp='def2')
native.run()
gradient = native.nuc_grad_method().kernel()
```

The same keyword works in `basis_3c`. It is specific to HF-3c. Changing
it leaves the orbital shells, D3, gCP and SRB fixed. The table lists
electrons removed per atom.

| Atoms | Default | `'orca7'` | `'def2'` |
|---|---:|---:|---:|
| H–Kr | 0 | 0 | 0 |
| Rb–Cd | 28 | 28 | 28 |
| In–Xe | 28 | 46 | 28 |
| Cs–La | 46 | 46 | 46 |
| Ce–Lu | 28 | 28 | 28 |
| Hf–Hg | 60 | 60 | 60 |
| Tl–At | 78 | 78 | 60 |
| Rn | 60 | 60 | 60 |

[Sure and Grimme, Table 1](https://doi.org/10.1002/jcc.23317) end at Xe.
The default Rb–Xe channels match all 18 ECPs in the authors'
[MINIX file](https://www.chemie.uni-bonn.de/grimme/de/software/hf-3c/minix.txt)
within 1e−11. Cs–Rn extend the method using ORCA 7.0.0 conventions.
The Rn potential has 60 core electrons even though the adjacent At
potential has 78. ORCA 7.0.0 `! HF-3c` selects `def-ECP`. To compare
with `'def2'`, add [`%basis ECP "def2-ECP" end`](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/basisset.html)
while keeping MINIX. For mixed systems such as TlI the default chooses
a 78-electron Tl core and a 28-electron I core.

## Large-core channels

The new operators are constructed at runtime from the Stuttgart RLC data
in PySCF 2.13.0 for [In–Xe](https://github.com/pyscf/pyscf/blob/v2.13.0/pyscf/gto/basis/stuttgart_dz.dat#L1678-L1760)
and [Tl–At](https://github.com/pyscf/pyscf/blob/v2.13.0/pyscf/gto/basis/stuttgart_dz.dat#L1796-L1880).
No ORCA basis library is redistributed. For the remaining cores see
[the def2 sources](M6_COMPOSITE_3C.md#sources).

Write $V_l$ for a Stuttgart radial potential relative to its zero local
term and $P_l$ for the projector on angular momentum $l$. Excluding
the effective nuclear charge, the scalar operator in `'orca7'` is

$$
V_f+\sum_{l=0}^{2} P_l
  \left[V_l-V_f-\delta_{Z,84}\delta_{l,2}V_g\right].
$$

Thus $V_f$ acts on every $l\geq3$. The higher channels in the original
Stuttgart operator can affect even molecules with small orbital bases,
since functions on other atoms project onto higher angular momenta.
For Xe, round the radial coefficients to seven decimal places before
forming the differences. Only Po has the extra $-V_g$ in the d channel.
These two conventions follow the printed operators and are tested by
molecular energies. Their historical origin is unknown.

With the MINIX shells held fixed, `--diagnose` gives the following
SCF energy differences from native HF-3c in Eh.

| System | Unmodified Stuttgart RLC | `'orca7'` |
|---|---:|---:|
| HI | +8.66e−6 | −8.15e−11 |
| XeF₂ | +2.02e−4 | +7.83e−9 |
| PbH₄ | +9.28e−4 | +4.21e−10 |
| PoH₂ | −4.85e−3 | +2.01e−9 |

Leaving out only the extra Po d term gives −5.13e−3 Eh for PoH₂.
The `--check-export` comparison includes all 50 elements Rb–Rn. For
each shell it divides by the largest signed coefficient in magnitude
and allows for ordering. Exponents and scaled coefficients agree within
1.3e−8 for Ce–Lu and 3e−10 elsewhere. The ECP check compares core sizes,
angular momenta, radial powers, exponents and coefficients. Absolute
tolerances are 5.01e−8 on Y–Cd and Hf–Hg and 1e−9 elsewhere.

## Energy and gradient controls

The [29 EnGrad calculations](../benchmarks/data/minix_ecp_orca7.json)
include 16 native ORCA 7.0.0 cases and 13 repeats with `def2-ECP`.
They cover both ends of each large-core interval, including HgH₂, Rn–He,
open-shell PbH₃ and two ECP sites in TlI. The following are maximum
absolute deviations at fixed geometries using PySCF 2.13.0 on the CPU
and GPU4PySCF 1.8.1 on an A100. All D3, gCP and SRB components agree
within 5e−10 Eh.

| Quantity | CPU | A100 |
|---|---:|---:|
| Total energy, all 29 (Eh) | 6.02e−8 | 6.02e−8 |
| Total energy, excluding CdH₂ and HgH₂ (Eh) | 8.39e−9 | 2.50e−8 |
| Gradient component, excluding Rn–He (Eh/bohr) | 2.72e−7 | 4.91e−7 |
| Gradient component, Rn–He (Eh/bohr) | 3.03e−6 | 3.03e−6 |

An [independent set](../benchmarks/data/minix_ecp_fd_orca7.json)
contains seven tighter EnGrad calculations, 48 displaced single points
and one isolated gCP gradient. We differentiated the ORCA energies in
eight directions using the fourth-order central stencil with steps of
0.004 and 0.002 bohr. The two estimates agree within 2.11e−8 Eh/bohr.
The CPU analytic gradients agree with the smaller-step estimates within
5.96e−8 Eh/bohr, including both atoms in Rn–He. These tests assess
implementation agreement. Heavy-element chemical accuracy remains open. See the independent
[Hessian checks](M6_MINIX_HESSIAN.md) for displaced gradients.

### Rn–He gradient balance

For Rn at the origin and He at (0.6, 0, 3.12) Å the ORCA EnGrad sum is
(−5.822080e−7, 0, −3.027481e−6) Eh/bohr. The isolated `otool_gcp`
calculation gives zero on Rn and (−5.822082e−7, 0, −3.027483e−6) on He.
Its virtual counts are 14 on the heavy center and zero on He.
Translational invariance requires equal and opposite forces.

The two z derivatives of the ORCA energy are +0.002863835 and
−0.002863835 Eh/bohr. The Rn EnGrad error is −3.023e−6 and persists at
−3.021e−6 with tighter SCF convergence and `NoSOSCF`. Including the
balancing gCP derivative on Rn leaves +7.12e−9. This extends the
[zero-virtual-space controls](M6_COMPOSITE_3C.md#missing-balance-in-the-hf-3c-gradient)
to a 60-electron ECP.

### Contracted scalar ECP derivatives in PySCF

The largest initial XeF₂ gradient deviation was traced to the host ECP
derivative. The [standalone reproduction](../benchmarks/ecp_contracted_gradient.py)
needs only NumPy and PySCF. It places a Xe def2 ECP at the origin
and one contracted s shell on each H at $z=\pm R$. The primitive
exponents are 2 and 0.3 with coefficients 1 and 0.5. Move only the
positive H. The table compares `-ECPscalar_ipnuc` with a four-point
energy-integral derivative of the off-diagonal H–H element at a step
of 0.0001 bohr.

| R (bohr) | Finite difference | PySCF 2.13.0 | Difference |
|---:|---:|---:|---:|
| 3.120 | −0.002229559051 | −0.002229559051 | +8.75e−15 |
| 3.123 | −0.002207282019 | −0.002139101616 | +6.82e−5 |

[The PySCF shell screen](https://github.com/pyscf/pyscf/blob/v2.13.0/pyscf/lib/gto/nr_ecp.c#L5297-L5334)
uses the smallest exponents of the contracted shells. Its
[derivative routine](https://github.com/pyscf/pyscf/blob/v2.13.0/pyscf/lib/gto/nr_ecp_deriv.c#L222-L259)
first splits the shells into primitives. For the tight pair the screening
exponent is $4R^2$. It crosses the [cutoff of 39](https://github.com/pyscf/pyscf/blob/v2.13.0/pyscf/lib/gto/nr_ecp.h#L14)
at 3.122499 bohr. The diffuse primitives keep the whole contraction
in the energy. A small direct overlap alone does not ensure a negligible
matrix element of a nonlocal projector.

The [host helper](../electrolites/_scalar_ecp.py) expands each AO
derivative on contracted Cartesian shells of angular momentum $l\pm1$,
then calls `ECPscalar_cart`. Translating a potential gives the opposite
of moving both AOs relative to it. Each site contributes independently.
For XeF₂ at ±1.98 Å, moving the positive F along z, the maximum matrix
residual against a four-point derivative drops from 5.70e−5 to
4.69e−12. The residual contracted with the density drops from
+4.05e−5 to −8.06e−12 Eh/bohr. This preserves the screening convention
of the energy. The original A100 results above used the GPU integral
kernels. The [current driver](M6_MINIX_HESSIAN.md) also uses the contracted
scalar derivatives for device calculations. All adapters are local.

## Reproduction

With the [composite extra](M6_COMPOSITE_3C.md) installed, run from the
repository root. Only the `--gpu` command requires a GPU.

```sh
python -m pytest -q tests/test_scalar_ecp.py tests/test_minix_ecp.py
python benchmarks/ecp_contracted_gradient.py
python -m benchmarks.minix_ecp --diagnose
python -m benchmarks.minix_ecp
python -m benchmarks.minix_ecp --gpu
python -m benchmarks.minix_ecp_fd
```

To compare local [Bonn MINIX](https://www.chemie.uni-bonn.de/grimme/de/software/hf-3c/minix.txt)
and ORCA 7.0.0 [basis exports](https://www.faccts.de/docs/orca/7.0/manual/contents/utilitiesvisualization/utilities.html)
and regenerate both numerical archives, use fresh scratch paths.

```sh
python -m benchmarks.minix_ecp --check-bonn "$BONN_MINIX"
"$ORCA_PATH/orca_exportbasis" -b MINIX -e def-ECP \
  -a $(python -c 'from pyscf.data.elements import ELEMENTS; print(*ELEMENTS[37:87])') \
  -o "$SCRATCH/heavy-minix.orca"
python -m benchmarks.minix_ecp --check-export "$SCRATCH/heavy-minix.orca"
python -m benchmarks.minix_ecp --run "$SCRATCH/minix" \
  --orca "$ORCA_PATH/orca" --data "$SCRATCH/minix.json"
python -m benchmarks.minix_ecp_fd --run "$SCRATCH/minix-fd" \
  --orca "$ORCA_PATH/orca" --data "$SCRATCH/minix-fd.json"
```
