# Recovering a partial VPT2 force field

The optional `checkpoint` directory in
[`anharmonic.force_field`](M3_VPT2.md) stores the expensive electronic
samples. A subsequent call reuses complete samples, computes any requested
missing ones and rebuilds the force field. The vibrational analysis can then
be repeated with different resonance windows or populations.

```python
from pathlib import Path
from electrolites import anharmonic as an

# Supply the same converged mf, including the exact equilibrium coordinates,
# in each job. Allocate a separate persistent scratch directory per model.
directory = Path("water.vpt2")
try:
    ff = an.force_field(mf, checkpoint=directory, max_new_points=4)
except an.ForceFieldIncomplete as stop:
    print(stop.path, stop.new_points, stop.reused_points, stop.point)
else:
    print(ff["checkpoint"], an.vpt2(ff)["fundamentals"])
```

Repeat this call until it succeeds. Water has seven samples at the default
step. The first job stores the centre and three displacements, then raises
`ForceFieldIncomplete` just before the second mode's negative step. The next job
reads four and computes three. Omit `max_new_points` to compute the entire
remainder. A zero budget requires all requested samples to be present. Counts
refer to Hessian evaluations. Built-in electronic references still require a
converged SCF and the reference force check on every call. As in the original
force-field builder, a separately supplied `harmonic` level allows a nonzero
force at the lower level.

Use a stored geometry in bohr, avoiding rounding or a fresh optimisation. If
necessary the original positions can be read from the reference record.

```python
import json
import numpy as np
with np.load(directory/"reference.npz", allow_pickle=False) as archive:
    settings = json.loads(archive["settings"].item())
coords_bohr = np.asarray(settings["coords_bohr"])
```

## Reuse boundary

* A record at `centre.npz` or a displacement contains its Cartesian geometry,
  symmetric Cartesian Hessian, atomic polar tensor and energy in atomic units.
  Missing optional properties use the same NaN convention as the in-memory
  force-field builder. Consistent availability is checked before committing
  each displacement.
* `modes.npz` preserves the actual frequencies and mass-weighted eigenvectors.
  Signs and rotations within a degenerate group consequently survive a new
  process. Displacement labels count modes from zero and use signed multiples
  of the step. The Cartesian coordinates must match exactly on read.
* At fixed `step` one may add `extrapolate=True` for the extra $\pm2h$ samples,
  request more `pairs`, or select a subset of a larger archive. Mixed samples
  displace $(q_i+q_j)/\sqrt{2}$. The default expression for each derivative
  and its order of evaluation are unchanged. For six distinct modes the
  default 13 Hessians grow to 85 with all pairs and both step sizes.
* Reference identity includes the schema, PySCF and applicable GPU4PySCF
  versions, SCF class and backend, Hamiltonian and response settings, XC
  functional, integration algorithms and built grids where present. Geometry,
  isotope masses, charge, spin, nuclear models, basis in AO order, base step
  and any external harmonic Hessian and polar tensor are bound as well. The
  basis digest uses actual shell exponents and contraction coefficients.
  Across processes the same data can occupy different offsets in PySCF.
* To identify the converged state, the maximum absolute tolerances are
  $10^{-10}$ for the AO density and orbital energies, $10^{-11}$ for the
  energy and $10^{-13}$ for the core Hamiltonian, all in atomic units.
  Occupations must match exactly. Orbital phases are free.
* Built-in sampling has the [ordinary electronic scope](M3_VPT2.md#supported-range)
  and uses standard, unmodified SCF objects. Keep CPU and GPU archives
  separate. A custom `evaluate` requires a nonempty `evaluator_id`. Give
  `force_field` the molecule and use a versioned identifier covering **all**
  settings of the callback, including the electronic state, external field,
  method, numerical controls and software. The caller is responsible for
  changing this identifier when the external model changes. A custom SCF
  reference, if passed in place of the molecule, faces the built-in checks
  as well. Arbitrary property surface derivatives outside `force_field`,
  electronic iterations and geometry optimisation have no recovery records
  here.
* Use a private directory on a POSIX filesystem supporting `flock`, atomic
  rename and `fsync`. A second writer fails immediately. The program writes
  a temporary numeric NumPy archive, syncs the file, renames it within the
  directory, then syncs the directory. An abrupt death can leave a hidden
  `.vpt2-*.tmp` file which is ignored on restart. The lock is released when
  the operating system closes the file. No pickle loading is required.
* SHA-256 digests bind the model to the centre, the centre to the modes and
  the modes to each labelled displacement. A missing displacement can be
  sampled again. Corruption, conflicting records or a changed model stop
  the run. Keep the old directory for diagnosis and start a new one if
  the model changed. Use trusted local files and retain the archive for
  as long as recovery is needed. The format is specific to Electrolites.

## Electronic and interruption tests

```sh
python -m pytest -q tests/test_vpt2_restart.py
PYTHONHASHSEED=1 python -m benchmarks.vpt2_restart work/cpu --max-new-points 4
PYTHONHASHSEED=2 python -m benchmarks.vpt2_restart work/cpu --max-new-points 3 --verify
PYTHONHASHSEED=3 python -m benchmarks.vpt2_restart work/cpu --max-new-points 0
```

Use a new directory and add `--gpu` to all three benchmark calls for the
device run. All processes prepare fresh SCF references on the
[stored geometries](../benchmarks/data/vpt2_orca7.json). The second process
also samples a complete independent force field, aligns mode signs, compares
derivatives, VPT2 energies and intensities and replays the completed archive.
The third process reads all seven samples. A subprocess test additionally
forces an immediate exit after writing a displacement but before its atomic
rename. The next run evaluates exactly one missing Hessian. RHF, UHF, RKS
and UKS tests on HF/STO-3G cover the 2 + 1 + 0 sequence, including PBE0
grids and CPU/device mismatch rejection.

Maximum absolute differences from uninterrupted sampling with the same
backend, def2-SVP, $h=0.05$ and a zero resonance window follow. The last
column compares resumed fundamentals to the stored ORCA 7 calculations.
The stress test below uses separate inputs and a fresh native baseline.

| System and backend | Lines (cm⁻¹) | Intensities (km/mol) | ZPE (cm⁻¹) | ORCA fundamentals (cm⁻¹) |
|---|---:|---:|---:|---:|
| H₂O RHF CPU | 1.91e−6 | 1.21e−6 | 7.92e−8 | 7.76e−4 |
| NH₂ UHF CPU | 3.81e−6 | 1.34e−7 | 9.79e−7 | 9.56e−4 |
| H₂O RHF A100 | 1.68e−7 | 1.86e−8 | 1.54e−8 | 7.22e−4 |
| NH₂ UHF A100 | 1.07e−7 | 4.83e−10 | 9.92e−9 | 8.95e−4 |

The GPU runs used an NVIDIA A100-SXM4-40GB. Both molecules completed
the 4 + 3 + 0 sequence in separate processes with exactly seven reused
samples on the third call. Replaying within the verification process gave
zero change in every quantity tested. These observations quantify numerical
repeatability for these examples. They are independent of the cross-backend
accuracy checks in [the VPT2 tests](../tests/test_vpt2.py).

## ORCA 7.0.0 displacement-step control

[ORCA 7, section 5.20](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vpt2.html)
describes reusing saved Hessians and EPR/NMR property files. The following
experiment changes the requested displacement while retaining selected
Hessians, to test for a possible stale-input hazard. No electronic checkpoint
or property files were copied. The script uses the stored water geometry
converted to Å, `! RHF def2-svp NORI ExtremeSCF NoAutoStart VPT2`, SCF
`MaxIter 220`, VPT2 `FermiThreshold 10`, `PrintLevel 2` and the indicated
`AnharmDisp` in a separate directory for each row.

```sh
python -m benchmarks.vpt2_restart_orca work/native --orca /absolute/path/to/orca
python -m benchmarks.vpt2_restart_orca work/native --extract
```

All eight jobs terminated normally. Two complete sets of runs gave the same
extracted data. The initial calculation supplied every reused `.hess` file.
The integers in the reuse column are `calc_Dnnn.hess` suffixes, in addition
to the central `calc.hess`. The next column counts newly evaluated displaced
geometries. Frequencies and $\phi_{2222}$ are in cm⁻¹.

| Run | Requested $h$ | Reused | New | $\phi_{2222}$ | Fundamentals |
|---|---:|---|---:|---:|---|
| initial | 0.05 | none | 6 | 735.035485 | 1692.019, 3981.873, 4071.110 |
| resume | 0.05 | 1–3 | 3 | 735.035485 | 1692.019, 3981.873, 4071.110 |
| fresh | 0.10 | none | 6 | 735.124405 | 1692.037, 3981.765, 4070.999 |
| centre | 0.10 | centre only | 6 | 735.124405 | 1692.037, 3981.765, 4070.999 |
| paired | 0.10 | 1–2 | 4 | 735.124405 | 1728.456, 3984.140, 4081.282 |
| single | 0.10 | 3 | 5 | −8792.192650 | 1804.664, 2425.304, 3541.510 |
| changed | 0.10 | 1–3 | 3 | −8792.192650 | 1842.857, 2430.134, 3552.359 |
| both | 0.10 | 1–4 | 2 | 183.758871 | 1732.542, 4095.150, 4176.040 |

The same-step restart reproduces the initial cubic and semidiagonal
quartic tensors exactly. Fresh runs at the two steps differ by at most
0.111 cm⁻¹ in the fundamentals. Reuse of displacement 3 alone changes a
fundamental by 1556.461 cm⁻¹. Its recorded coordinates show $q_2=+0.05$,
while the new opposite sample has $q_2=-0.10$.

For an independent reconstruction the script obtains the Cartesian unit
directions $d_i$ per dimensionless step from the clean $\pm0.10$ geometries,
measures the signed steps of every supplied Hessian and projects each
Cartesian Hessian. Let $K(q)=d_2H_{\rm Cart}(q)d_2^T$. The nominal second
difference with a half-step on one side gives

$$\frac{K(h/2)+K(-h)-2K(0)}{h^2}
=-\frac{\phi_{222}}{2h}+\frac{5}{8}\phi_{2222}+O(h).$$

At $h=0.10$ the clean $\phi_{222}=1849.957$ and $\phi_{2222}=735.124$
give about −8790 cm⁻¹ at the displayed order. If both samples came from
the old step, a doubled denominator step instead gives exactly one quarter
of the original quartic, as observed in the last row. Projecting all
recorded Cartesian Hessians using the requested denominators and averaging
equivalent derivatives recovers the eight **reported** cubic and semidiagonal
quartic tables to $1.50\times10^{-6}$ and $6.83\times10^{-6}$ cm⁻¹,
respectively. The coordinate-based explanation therefore accounts for
the large discrepancy without any change of the electronic model.

These controls concern stale displacement files in this specific release.
Keep a fresh basename or directory whenever a sampling setting changes.
Electrolites rejects a changed step before reading the first sample. The
underlying central differences follow Piccardo, Bloino and Barone,
[DOI 10.1002/qua.24931](https://doi.org/10.1002/qua.24931),
[p. 961, Eqs. (105)–(107)](https://pmc-oa-opendata.s3.amazonaws.com/PMC4553754.1/PMC4553754.1.pdf#page=14),
with the conversion to dimensionless coordinates given in
[the force-field derivation](M3_VPT2.md#force-field).
