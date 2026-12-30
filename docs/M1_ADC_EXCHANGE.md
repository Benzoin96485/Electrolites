# Conventional EE-ADC(2) transition moments with AO exchange

The second-order doubles `t2_2` in full transition moments require
a ladder with four virtual indices. For each ordered occupied pair
$i,j$, let $V_s$ and $V_t$ be the active virtual coefficient
matrices for the two spins. Define

$$
D_{\mu\nu}^{ij} = \sum_{cd} V^s_{\mu c}\,\tau^{ij}_{cd}\,V^t_{\nu d},
\quad K_{\lambda\kappa}[D]=\sum_{\mu\nu}
(\lambda\mu|\kappa\nu)D_{\mu\nu}.
$$

Then $[V_s^\mathsf{T} K[D^{ij}] V_t]_{ab} =
\sum_{cd}(ac|bd)\,\tau^{ij}_{cd}$.
These real trial densities can be nonsymmetric. Passing `hermi=0` to
GPU4PySCF `jk.get_k` keeps both orders. The same-spin input is already
antisymmetric over both orders of the contracted virtual pair. The
contraction has no further exchange term or symmetry factor.
The mixed-spin result can be rectangular. Each calculation shares
one Schwarz optimizer with cutoff $10^{-14}$ across its spin blocks.

## Scope and memory

* The conventional RHF and UHF solvers use this contraction for
  valence EE and CVS-EE. Set `compute_properties=True` for properties.
  The default `approx_trans_moments=None` and explicit `False` retain
  the full moment order regardless of available memory. Opt into
  PySCF's lower-order moments with `True`. Root energies do not depend
  on this switch. IP and EA do not need this ladder at ADC(2).
* [Density fitting](M1_ADC_DF.md) uses its own integral model and
  slabbed contraction. Conventional exchange needs no auxiliary
  basis. Neither path retries with a lower-order model.
* The conventional solver stores the input and output doubles.
  For the additional AO densities the batch is chosen for at most
  256 MiB or 1/32 of the available device memory, whichever is
  smaller, with a minimum of one density. This is a target for
  **one** stack of AO matrices. The K builder, integral buffers,
  occupied-index transformations, BLAS workspaces and Krylov
  subspace have separate storage. Three-virtual blocks are still
  materialized. The K builder inherits GPU4PySCF's handling of high
  angular momentum. See also [CUDA stacks](KERNEL_TARGETS_1.8.1.md).
* With multiple states request a whole near-degenerate cluster.
  See [low-root checks](M1_RADC_LOWEST.md) for convergence and
  independent level counts.

## Reproduction

```sh
python -m pytest -q tests/test_adc_exchange_gpu.py
d=$(mktemp -d "$SCRATCH/adc-exchange.XXXXXX")
python -m benchmarks.adc_exchange --cache "$d"
```

The first command includes distinct rectangular spin bases, all four
spin orders, nonsymmetric trial matrices and independent PySCF AO-to-MO
transformations up to cc-pVTZ, checked within $10^{-9}$ au. It also
traces frozen-core and core-selected solves and excludes the exchange
path from fitted, energy-only and reduced-order calculations.

The second compares against the archived conventional packed-pair
calculation in the [peroxide study](M3_ADC_PEROXIDE.md) using its
basis loader. On one A100-SXM4-40GB, GPU4PySCF 1.8.1, 188 AOs and
179 virtuals, the former four-virtual block alone would have taken
8,213,005,448 bytes. A direct nine-root solve including the full
moments took 15.30 s in one synchronized run, excluding SCF and
postprocessing. The largest returned residual was $2.79\,10^{-8}$
or smaller. All nine $C_2$ labels matched (`ABBAABABB`).

| Largest absolute difference from the packed control | Bound |
|---|---:|
| Excitation energy, eV | 4.39e-9 |
| Rotatory strength, length, $10^{-40}$ cgs | 2.00e-6 |
| Rotatory strength, velocity, $10^{-40}$ cgs | 2.07e-6 |
| Oscillator strength, length | 1.38e-9 |
| Oscillator strength, velocity | 2.19e-9 |

These values test the same integral model on two routes. The
first-line difference from Scott et al. discussed in the peroxide
study remains open.
