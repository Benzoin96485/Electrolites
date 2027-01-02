# Skala 1.1 energies, nuclear gradients and linear response (A04)

`electrolites.skala.ks` builds a restricted or unrestricted molecular KS
mean field. PySCF supplies AO evaluation, the exact Coulomb matrix, SCF
and the conventional gradient terms. PyTorch evaluates the learned XC
energy, its first derivatives and the [XC density kernel](M6_SKALA_RESPONSE.md)
on the CPU or a CUDA device. The default
includes two-body D3(BJ), with the `b3lyp5` parameters of Skala 1.1.

## Setup and use

Install `pip install '.[skala]'` and supply one of the original
[Microsoft Skala 1.1 files](https://huggingface.co/microsoft/skala-1.1/tree/main).
The official [Skala documentation](https://microsoft.github.io/skala/)
and [model protocol](https://microsoft.github.io/skala/cpp) describe the
functional and inputs. Model files are separate and subject to their
own license. No downloads occur when importing or running Electrolites.

| Device | File | SHA-256 |
|---|---|---|
| `cpu` | `skala-1.1.fun` | `0c8432ac3f03c8f1276372df9aca5b7ee7f8939d47a8789eb158976e89aa0606` |
| `cuda` | `skala-1.1-cuda.fun` | `f77be6002d873c0a2384b6df7850d32bbec519036344ff5fdde9730c6f9a4326` |

The loader verifies the bytes **before** TorchScript deserialization.
Revisions with different digests are rejected. A filename alone does
not identify the model. The CPU `skala.fun` in our ORCA 7.0.0 installation
has the first digest. A CUDA checkpoint requires a CUDA build of PyTorch.

```python
import os
from pyscf import gto
from electrolites import skala

mol = gto.M(atom='O 0 0 0; H .961 0 .015; H -.251 .927 -.06', basis='def2-svp')
mf = skala.ks(mol, os.environ['ELECTROLITES_SKALA_CPU'], level=3)
energy = mf.kernel()
assert mf.converged
gradient = mf.nuc_grad_method().kernel()
exc, vxc = mf.xc_energy(mf.make_rdm1())
```

For CUDA, pass `device='cuda'` and the matching checkpoint. AO feature
contractions, the XC model and its reverse derivatives run on the device.
The outer SCF, AO evaluation, J, partition-weight response and D3(BJ)
remain on the CPU. The model is loaded once per mean field. The default
is restricted for zero spin and unrestricted otherwise. The caller may
also request `unrestricted=True` for a singlet.

Energies are in Eh and gradients in Eh/bohr. `xc_energy(dm, nuclear=True)`
returns the **explicit XC derivative at fixed AO density** along with
the XC energy. For optimization use the full gradient after convergence.
`with_d3=False` omits the dispersion energy and force together.
`level` selects PySCF quadrature and `block_size` bounds AO work arrays.
The code supports real molecular densities in a spherical basis
without ghosts, periodicity or point-group symmetry. Both all-electron
calculations and [scalar def2-ECPs on Rb–Xe](M6_SKALA_ECP.md) are available.
Supply ECPs explicitly in the PySCF molecule. Only exact J is supported. See the [response controls](M6_SKALA_RESPONSE.md) for induced
potentials, static and dynamic polarizability, adiabatic TDA and full Casida
roots. The [TDA](M6_SKALA_TDA_GRADIENTS.md) and [full Casida](M6_SKALA_CASIDA_GRADIENTS.md) drivers give
excited-state gradients, relaxed permanent dipoles and state matching.
The [nuclear Hessian and IR driver](M6_SKALA_HESSIAN.md) includes
the moving grid, orbital response and optional dispersion derivatives.
The [static third derivatives](M6_SKALA_CUBIC.md) give the first
hyperpolarizability, polarizability derivatives and Raman activities.

## Evaluation and derivatives

We keep a complete quadrature in atom order, without post-build density
screening, padding or sorting. For each spin, the inputs include the
density, all three components of its gradient and
$\tau=\tfrac12\sum_{\mu\nu}D_{\mu\nu}
\nabla\phi_\mu\cdot\nabla\phi_\nu$. The model also needs atom and point
coordinates, partitioned and unpartitioned weights and the point counts
per atom. A restricted density is split equally between the spins.

`get_exc` is called once on the entire molecule per XC evaluation,
so information can pass between atoms. Only the AO contractions are
blocked. The first reverse pass yields the derivatives with respect
to the local features. A second, blockwise pass maps these to a symmetric
potential, including the restricted spin factors. For nuclear motion
it contracts the AO derivatives through order two, the explicit point
and atom derivatives, and the derivative of the Becke partition.
A moving grid and a moving AO center contribute with opposite signs.
The host gradient driver adds the core, overlap, Coulomb, nuclear and
dispersion terms once.

## Independent checks

The [comparison script](../benchmarks/skala_check.py) runs H₂O and
doublet NH₂ in def2-SVP on PySCF levels 0, 1, 2 and 3, between 2,302
and 33,698 points. All eight calculations converge in each environment.
The [Microsoft run](../benchmarks/data/skala_microsoft.json) uses
`skala` 2026.10, PySCF 2.15.0, PyTorch 2.14.1+cpu and `dftd3` 1.7.0 in
a separate CPU environment. Electrolites uses PySCF 2.13.0, PyTorch
2.13.0 and `pyscf-dispersion` 1.5.0. The reference uses the same published
functional with an independent SCF and derivative implementation.

| Max absolute difference | [CPU](../benchmarks/data/skala_cpu.json) | [A100](../benchmarks/data/skala_cuda.json) |
|---|---:|---:|
| Initial XC energy (Eh) | 7.06e−9 | 6.36e−8 |
| Initial effective potential norm (Eh) | 6.57e−9 | 3.32e−8 |
| SCF energy including D3 (Eh) | 3.23e−8 | 4.81e−8 |
| Nuclear gradient component (Eh/bohr) | 1.93e−7 | 1.76e−8 |
| D3 energy (Eh) | 1.09e−19 | 1.09e−19 |
| Own gradient vs reoptimized directional differences (Eh/bohr) | 2.33e−5 | 2.21e−5 |

The last row uses central steps 0.004, 0.002 and 0.001 bohr along a
recorded unit direction. Smaller steps do not guarantee smaller errors
for the mixed-precision model. A differentiable double-precision
nonlocal test functional checks the density and nuclear derivatives
to 1e−9 and 1e−8 respectively with every feature active. The tests
also check translations, selected atoms, AO block size, scanners and
rejection of invalid checkpoints. The archive replay needs no checkpoint.

```bash
python -m pytest -q tests/test_skala.py
# In a separate CPU environment with the Microsoft package
python benchmarks/skala_check.py --reference --checkpoint "$ELECTROLITES_SKALA_CPU" --out microsoft.json
# Back in the Electrolites environment
python benchmarks/skala_check.py --fd --checkpoint "$ELECTROLITES_SKALA_CPU" --out cpu.json
python benchmarks/skala_check.py --fd --device cuda --checkpoint "$ELECTROLITES_SKALA_CUDA" --out cuda.json
```

## ORCA 7.0.0 controls

[ORCA section 3.3.7](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/DensityFunctionalTheory.html)
uses a separate `otool_skala` helper. On the tested Linux AVX2 package,
the manual's standalone CPU LibTorch 2.14.1 distribution triggered an
assertion in `load_pyobj_interpreter` at `PyObjectSlot.h:30`. The water
DefGrid2 run reported a failed helper call, a nonconverged −106.084591537844
Eh line and a fatal gradient error. With the same input and weights and
standalone CPU LibTorch 2.12.0 first on `LD_LIBRARY_PATH`, SCF converged
in 10 cycles to −76.322297121892 Eh and the gradient completed. This is
a local compatibility observation. It does not establish the cause
or a general version requirement for ORCA or for Python.

[The driver](../benchmarks/skala_orca.py) checks completion, SCF status,
helper errors and agreement with the gradient file. With a compatible
library, run the following in a fresh working area.

```bash
python benchmarks/skala_orca.py --orca "$ORCA_PATH/orca" \
    --work "$SCRATCH/skala-default" --out default.json
python benchmarks/skala_orca.py --orca "$ORCA_PATH/orca" --no-weight-cut \
    --work "$SCRATCH/skala-uncut" --out uncut.json
```

The 56 controls use `Skala def2-SVP TightSCF NoRI EnGrad NoSym`,
DefGrid2 and DefGrid3, and three helper threads. The ORCA and PySCF
grids differ. Compare derivatives to displaced energies **within**
each calculation. The table gives the ORCA first H x derivative minus
the centered slope, in Eh/bohr. Counts refer to minus/plus displacements.
The [default](../benchmarks/data/skala_orca7.json) and
[zero-cutoff](../benchmarks/data/skala_orca7_uncut.json) records contain
all energies, point counts and relevant gradients.

| System and grid | WeightCut | Points −/+ | 0.004 bohr | 0.002 bohr | 0.001 bohr |
|---|---:|---:|---:|---:|---:|
| H₂O, 2 | 1e−14 | 12749/12748 | −2.13e−4 | −4.32e−4 | −8.66e−4 |
| H₂O, 2 | 0 | 12781/12781 | +6.33e−6 | +1.51e−6 | −1.29e−6 |
| H₂O, 3 | 1e−14 | 32852/32853 | +7.49e−5 | +7.18e−5 | +3.22e−4 |
| H₂O, 3 | 0 | 32982/32980 | +1.98e−4 | +4.52e−4 | +6.71e−4 |
| NH₂, 2 | 1e−14 | 12749/12749 | +3.73e−6 | −6.10e−7 | +2.10e−5 |
| NH₂, 2 | 0 | 12778/12778 | +4.93e−6 | +4.46e−6 | +2.40e−6 |
| NH₂, 3 | 1e−14 | 32873/32873 | −5.23e−5 | −4.63e−5 | −1.51e−4 |
| NH₂, 3 | 0 | 32972/32972 | −1.49e−5 | +3.65e−5 | +4.04e−5 |

For default water DefGrid2, halving the step approximately doubles the
error. Splitting the seven geometries into six adjacent intervals
localizes it. The secant slope minus the average of the two endpoint
gradients is +0.00174 Eh/bohr from −0.001 to 0 bohr, where the count
changes. Its absolute value is below 9e−6 on the other five intervals.
With `WeightCut 0` every interval is within 2.5e−5. This supports a
quadrature discontinuity in this control. DefGrid3 retains count changes
and substantial noise. A matching point count alone does not establish
an identical quadrature, and the control cannot identify an analytic
derivative error.
