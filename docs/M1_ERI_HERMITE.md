# GPU Coulomb integrals at high angular momentum

The half transformation in `fastmp2` uses double precision. It builds
Cartesian class blocks with the GPU4PySCF segmented optimizer, then
contracts with the actual coefficients. The default for a Coulomb quartet
is McMurchie–Davidson (MD) when the **sum** of its four angular momenta is
at least 6. `FASTMP2_MD_MIN_L=8` moves the crossover and `off` disables
MD. The [single-root correction](M1_ERI_SINGLE_ROOT.md) still applies.
Range-separated integrals use their own signed Coulomb builds.

## Why occupied batching alone did not help

On an A100 80 GB with GPU4PySCF 1.8.1, the largest per-thread CUDA
stack limit observed in the original integral loop rose in steps to
30,320 bytes at (dd|dd), 75,744 at (fd|fd) and 173,872 at (ff|ff).
The limit is per thread, with a device allocation outside the CuPy
pool. Restoring it on return helps the next operation but cannot reduce
the cost during the transformation. An 8 GiB CuPy limit did not prevent
a transient allocation of over 36 GiB for a conventional X2C calculation.

## Implementation

We use the product expansions, Coulomb auxiliary recursion and two
matrix contractions in [Asadchev and Valeev, Eqs. 3–15](https://arxiv.org/pdf/2307.03452#page=6).
The expansion coefficients are Cartesian here. Each CUDA block builds
a single primitive quartet's auxiliary table, alternating two layers
in shared memory. For Boys functions the highest order is evaluated by
a positive series followed by downward recursion for arguments up to
32. Larger arguments start from the error function and recurse upward.
The ket Hermite degree sets the sign of each gathered entry.

The primitive and Hermite indices of a shell pair form one contraction
index. Two sets of batched products contract that index on the left and
on the right. A scatter adds the Cartesian values to the same locations
when a primitive sum is split. The default 96 MiB tile budget covers the
expansion matrices, auxiliary block and contraction temporaries. It does
not include shell metadata, the complete output class, allocator caches,
or the subsequent orbital transformation. Tests force several partial
contractions with a smaller budget and independently check every output
element.

We preserve the pair bins and log cutoff of
[libgint](https://github.com/pyscf/gpu4pyscf/blob/v1.8.1/gpu4pyscf/lib/gint/nr_fill_ao_ints.cu#L127-L195),
the half factor on equal shells and the extra half on equal pair classes.
For lower angular momenta the same loop calls GINT one block at a time.
This C interface is enabled only for the versions in `TESTED_GPU4PYSCF`
(1.7.0 and 1.8.1). On other versions the existing Python generator
remains in use. The MD implementation covers s through g.

## Reproduction and checks

Run each profile in a fresh process, with no competing workload. The
`off` comparison can need tens of GiB outside the array pool.

```sh
python -m benchmarks.eri_angular
python -m pytest -q tests/test_eri_md_layout.py tests/test_eri_md_gpu.py
python tests/test_mp2.py
for mode in off 8 6
do
  FASTMP2_MD_MIN_L=$mode python -m benchmarks.eri_angular --profile glycine
done
```

The profile first measures free-memory loss and the stack limit at
synchronized class boundaries. Those figures exclude the separate
timed transformation. Timings are medians of three calls after warmup
with reproducible random coefficients and a reused optimizer. Replace
`glycine` with the basis name to repeat the water cases.

| System | Crossover | Stack, B/thread | Free-memory loss, MiB | Seconds |
|---|---:|---:|---:|---:|
| Water/cc-pVDZ | off | 30320 | 6180 | 0.1615 |
| Water/cc-pVDZ | 6 | 1632 | 136 | 0.1685 |
| Water/cc-pVTZ | off | 173872 | 36470 | 1.6507 |
| Water/cc-pVTZ | 6 | 1632 | 152 | 0.2929 |
| Water/cc-pVQZ | 6 | 3072 | 656 | 0.5042 |
| Glycine/def2-TZVP | off | 173872 | 36804 | 1.7351 |
| Glycine/def2-TZVP | 8 | 10432 | 2336 | 0.5330 |
| Glycine/def2-TZVP | 6 | 1632 | 516 | 0.4958 |

The small double-zeta case shows a modest timing cost. The default
favors memory headroom. These numbers depend on the card and libraries.
The 68 high-order Cartesian class pairs of the s–g check agreed with
libcint to 2.65e−14. For 185-AO glycine, all transformed entries agreed
with a separate CPU libcint transformation to 6.01e−12 for automatic
batching, five occupied orbitals per batch and host output. The water
cc-pVDZ MP2 correlation energy differed by 5.0e−11 Eh from CPU MP2.

For [four X2C K edges](M3_ADC_CVS_IP_WINDOW.md) the maximum *sampled*
per-process GPU memory (one-second intervals, separate processes,
8 GiB CuPy limit) fell from 37,224 MiB to 1,036 MiB. These samples include
SCF and the ADC solve and are lower bounds on instantaneous peaks.
The maximum change in an ionization energy was 6.26e−13 eV and in a
spin-summed weight 8.89e−15.
