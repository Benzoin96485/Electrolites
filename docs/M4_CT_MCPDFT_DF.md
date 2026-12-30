# Density-fitted ct-MC-PDFT energies, dipoles and nuclear gradients

The calculation uses the same full-range Coulomb fit for the CASSCF
orbitals and CI, the selected ct state, hybrid terms and every response
equation. The arguments `state` and `hybrid` retain their
[usual meanings](M4_CT_MCPDFT_GRADIENTS.md#energy-definition). State
indices follow `mc.ci`, including distinct members of a fixed-weight
average. For a doublet or triplet select the highest-weight spin block.

```python
from pyscf import dft
from benchmarks.dcdcas_gradient import reference
from electrolites.ct_mcpdft import energy
from electrolites.ct_mcpdft_grad import response

mc = reference("Li 0 0 0; H 0 0 4.4", "6-31g", 2, 2, nroots=2,
               auxbasis="weigend", refine=True)
grid = dft.gen_grid.Grids(mc.mol)
grid.level = 1
opts = dict(functional="ctPBE", state=1, grids=grid, density_fit=mc.with_df)
print(energy(mc, **opts)["e_tot"])   # Eh
r = response(mc, **opts)            # add device="gpu" for CUDA
print(r.gradient())                 # Eh/bohr
print(r.dipole())                   # e bohr
print(r.df_terms(atmlst=[1]))       # fitted ERI terms already in the gradient
print(r.diagnostics)
```

The example uses a [reference builder](../benchmarks/dcdcas_gradient.py)
from the source tree to converge a PySCF state average tightly. In an
application, pass the converged restricted PySCF DF-CASSCF directly.
`density_fit=mc.with_df` requests the explicit occupied-factor
contractions for `energy` and is required for the fitted response.
Omitting it from `energy` retains the existing CAS solver's integral
route. For PySCF DF-CASSCF the latter already uses fitted J/K and
active-space integrals. We compare the two paths below.

## Operator and derivative

The on-top energy and translation follow
[Li Manni et al., Eq. (11)](https://doi.org/10.1021/ct500483t),
[Rodrigues et al., Sec. 2](https://doi.org/10.1021/acs.jpca.3c05663)
and their [SI, Eqs. (S3)–(S15)](https://doi.org/10.1021/acs.jpca.3c05663.s001).
In [Helmich-Paris et al., Eqs. (11), (17)–(34)](https://doi.org/10.1039/D5CP00881F)
the on-top pair density counts ordered pairs. Here the pair density is
half that value and $R=4\Pi/\rho^2$. Density fitting changes the
orbital Coulomb integrals. The on-top functional still uses the actual
orbital values and gradients at the grid points. The hybrid options
include the wavefunction mixture, spin-resolved exchange and the
spin-free exchange used for ORCA comparisons.

For each real three-index factor $L^P$ in the occupied and active MO
basis define $c_P=2\sum_iL^P_{ii}$ and $a_P=L^P_{aa}:D_a$, where
$i$ is inactive and $a$ denotes the active block. The Hartree energy
is $\tfrac12\sum_P(c_P+a_P)^2$. The two-electron energy of the CAS
state uses

$$
\sum_P\left[
(\tfrac12c_P+a_P)c_P
-\sum_{ij}(L^P_{ij})^2
-\sum_{iuv}L^P_{iu}D_{uv}L^P_{iv}
+\tfrac12\sum_{uvwx}L^P_{uv}\Gamma_{uvwx}L^P_{wx}
\right]
$$

with $u,v,w,x$ active and $\Gamma$ the spin-summed two-body density in
chemists' order. The exchange contribution before scaling is
$-\tfrac12\sum_{sP}\mathrm{Tr}[(L^PD_s)^2]$. The spin-free choice sets
both $D_s=D/2$. [The energy implementation](../electrolites/_ct_fit.py)
unpacks blocks of 128 auxiliary rows and never forms the full virtual
space ERIs.

The selected-state and orbital adjoints follow the
[stationary CASSCF equations](M4_CT_MCPDFT_GRADIENTS.md#ci-and-orbital-relaxation)
with the fitted MO tensor. Once the adjoints have been accumulated,
the relaxed derivative `r.two` contracts the derivative of
$B^TV^+B$ for raw three-center integrals $B$ and Coulomb metric $V$.
The [metric derivative](M5_DCDCAS_GRADIENTS.md#density-fitting-and-motion-of-the-auxiliary-basis)
includes motion of both primary basis centers and auxiliary centers,
and any rotation of the retained spectral subspace. The three returned
`df_terms` are additional to the quadrature basis, grid motion and
weight terms. The relaxed AO one-body density gives the dipole with
the same origin convention as in the exact calculation.

A CPU reference and a matching PySCF grid are used on both backends.
With `device="gpu"`, CuPy performs the occupied-factor contractions
and GPU4PySCF evaluates grid orbitals. The response also uses device
arrays for the relaxed integral and grid fields, orbital Hessian, metric
derivative and nuclear contractions. PySCF still computes AO integrals,
CASSCF solutions, transition RDMs and grid locations on the host.
The derivative retains dense four-index MO tensors and a dense orbital
Hessian. The [usual response restrictions](M4_CT_MCPDFT_GRADIENTS.md#execution-and-scope)
apply. A full-range, co-moving auxiliary basis and a constant, spectrally
isolated metric rank are required. A fit of J alone or a separate fit
for exchange is outside this API.

## Independent checks

At PySCF grid level 1, the unmodified PySCF-backed energy route and
the occupied-factor and response energies agreed to $6\times10^{-14}$
Eh on these `weigend` calculations. The comparison in
[ct_mcpdft_df.py](../benchmarks/ct_mcpdft_df.py) reoptimizes each
displaced or field-perturbed DF-CASSCF and uses the unmodified route
for all displaced energies. It checks the overlap of the requested CI
state across geometries using the occupied determinant minors and
requires the same metric rank. Below are atom 1 $z$ derivatives and
absolute errors after extrapolation from 0.002 and 0.001 bohr.

| System | Model and state | Rank | Gradient (Eh/bohr) | Error |
|---|---|---:|---:|---:|
| LiH, equal weights | ctPBE, 1 | 60 | −0.0166556723 | 4.09e−10 |
| LiH, 70/30 | ctPBE0 wavefunction, 1 | 59 of 60 | −0.0123799621 | 1.07e−9 |
| BeH₂⁺ doublet | ctPBE0 exchange, 0 | 71 | −0.0004755571 | 4.98e−10 |
| CH₂ triplet | ctPBE0 spin-free, 0 | 71 | −0.0117962105 | 5.40e−12 |
| H₄ full CAS | ctLDA, 0 | 44 | 0.0639779932 | 2.54e−12 |
| N₂/6-31G CAS(6,6) | ctPBE, 0 | 98 | 0.0723370806 | 1.08e−11 |

The truncated LiH fit drops one mode at 0.01. With field steps of
$10^{-4}$ and $5\times10^{-5}$ a.u. its extrapolated dipole error is
$3.46\times10^{-8}$ $e a_0$. For BeH₂⁺ with spin-free exchange, the
maximum error over **nine** gradient components was $1.77\times10^{-9}$
Eh/bohr. A Perlmutter A100 reproduced the six host gradients and
dipoles to $1.38\times10^{-14}$ Eh/bohr and $1.04\times10^{-13}$ $e a_0$.

## Which ORCA calculations use the same fit?

[ORCA 7, section 3.21](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/casdft.html)
describes explicit RI-J and RIJCOSX switches, and
[section 3.15](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/CASSCF.html)
describes `TrafoStep RI`. With ORCA 7.0.0, `RIJK` plus CASDFT for
ctLDA, ctPBE and ctPBE0 returned status 55 during input checks, with
`CASDFT not yet available with RIJK integral approximation!`
The [archive](../benchmarks/data/ct_mcpdft_ri_orca7.json) contains these
inputs, the rejection, and four converged alternatives.

To identify which terms changed, [an independent LiH optimization](../benchmarks/ct_mcpdft_ri_models.py)
compares all eight choices of exact or fitted Coulomb and exchange
involving inactive orbitals, and the all-active two-electron block.
It diagonalizes the two-electron Hamiltonian in the three singlet CSFs
and solves the nonredundant orbital stationarity equations for a 50/50
average of the two lowest singlets. In the final Hartree energy, pairs
involving inactive orbitals follow the inactive Coulomb choice. The
active-active Hartree block follows the active integral choice. All
cases use LiH at 4.4 bohr, 6-31G, and `def2/JK` for each requested fit.

| Input | Inactive J, K, active | ORCA CASSCF (Eh) | Independent (Eh) | ctPBE residuals for roots 0, 1 (µEh) |
|---|---|---:|---:|---:|
| `NoRI` | exact, exact, exact | −7.907830170814 | −7.907830170826 | −4.159, −3.988 |
| `NoRI` + `TrafoStep RI` | exact, exact, fitted | −7.907845952443 | −7.907845952456 | −4.159, −3.993 |
| `RIJONX` + `TrafoStep RI` | fitted, exact, fitted | −7.907849999491 | −7.907849999504 | −4.159, −3.993 |
| `RIJCOSX` + `TrafoStep RI` | numerical exchange | −7.907850063022 | — | — |
| full RIJK | fitted, fitted, fitted | rejected | −7.907847962279 | — |

The final single-point line reports the CASSCF mean. Root comparisons
use the separate MCPDFT table, ORCA `RefGrid` and PySCF level 5.
The two residuals change by less than 0.006 µEh across the three
comparable integral choices. This agrees with the scale of the earlier
[constant-sensitivity study](M4_CT_MCPDFT_GRADIENTS.md#sensitivity-to-published-constants).
These observations identify a consistent integral assignment at this
geometry. They cannot establish a unique implementation inside ORCA or
attribute the residual to a program error. The mixed assignments are
diagnostic calculations, while the analytic fitted derivative uses the
fully consistent model.

## Reproduction

```sh
python -m pytest -q tests/test_ct_mcpdft_df.py tests/test_ct_mcpdft_df_gpu.py
python -m benchmarks.ct_mcpdft_df --case sa --model pbe --state 1
python -m benchmarks.ct_mcpdft_df --case unequal --model pbe0 --state 1 --cutoff .01
python -m benchmarks.ct_mcpdft_df --case beh --model sf --all
python -m benchmarks.ct_mcpdft_df --case n2 --model pbe --gpu
python -m benchmarks.ct_mcpdft_ri_models
python -m benchmarks.ct_mcpdft_ri_orca
```

To regenerate the controls, put ORCA 7.0.0 on `PATH` and choose a new
directory under scratch. Collection verifies input, reported integral
algorithm, orbital convergence, CI flags and the two energy columns
before updating the compact records.

```sh
python -m benchmarks.ct_mcpdft_ri_orca --run "$SCRATCH/ct-ri"
python -m benchmarks.ct_mcpdft_ri_orca --collect "$SCRATCH/ct-ri"
```
