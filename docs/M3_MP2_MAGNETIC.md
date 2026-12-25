# MP2 and double-hybrid magnetic response

The [roadmap](Electrolites_Next_Development_Plan.md) entry D04, magnetic part.
`electrolites.mp2_magnetic` computes GIAO shieldings, g tensors, hyperfine tensors and
electric field gradients (EFG) of density-fitted MP2 and double hybrids. The static
polarizability is in [mp2_polar](M3_MP2_POLARIZABILITY.md).

## Usage

```python
from pyscf import dft, gto, scf
from electrolites import mp2_magnetic
from electrolites.dhdft import PARAMETERS

mol = gto.M(atom="O 0 0 0; H 0 .76 .59; H 0 -.76 .59", basis="def2-tzvp")
mf = scf.RHF(mol).run(conv_tol=1e-11, conv_tol_grad=1e-8)
r = mp2_magnetic.shielding(mf, frozen=1, auxbasis="def2-tzvp-ri")
r["total"], r["isotropic"], r["corr"]        # ppm, [atom, field, moment]

xc, c_os, c_ss = PARAMETERS["B2PLYP"]
nh2 = gto.M(atom="N 0 0 0; H 0 .8 .6; H 0 -.8 .6", basis="def2-tzvp", spin=1)
ks = dft.UKS(nh2, xc=xc).run(conv_tol=1e-11, conv_tol_grad=1e-8)
options = dict(c_os=c_os, c_ss=c_ss, frozen=1, auxbasis="def2-tzvp-ri")
g = mp2_magnetic.g_tensor(ks, **options)      # g.g, g.shift_ppm, g.contributions
a = mp2_magnetic.hyperfine(ks, **options)     # A_iso, A_dip, A_orb, A_total in MHz
v = mp2_magnetic.efg(ks, **options)
```

Append `.to_gpu()` before `run` for the GPU. For range-separated double hybrids with
the ITYH exchange functionals call `electrolites.xc_omega.apply()` first on the GPU, as `DoubleHybrid`
does. Without it GPU4PySCF uses another range-separation parameter.

| Item | Supported |
|---|---|
| Reference | real RHF, UHF, RKS and UKS, canonical orbitals, CPU and GPU |
| Functionals | LDA, GGA and τ meta-GGA parts, global and long-range corrected exchange |
| Scaling and frozen core | separate spin factors, any frozen occupied orbitals per spin |
| Shielding | London orbitals, atoms or arbitrary points |
| g tensor | London orbitals (default) or a common origin, mean-field spin–orbit operators of `epr_response` |
| Hyperfine | contact, dipolar and second-order spin–orbit terms; `soc=None` omits the last |
| Not supported | ROHF, frozen virtual orbitals, ECPs, X2C, solvent, VV10, Laplacian functionals, periodic systems. London orbitals need an SCF without density fitting |

Open-shell shieldings are the orbital part only. `nmr.paramagnetic_shielding` gives the
temperature-dependent part from the g and A tensors. The diamagnetic gauge correction of the hyperfine
tensor (A(DIA) of ORCA) is not included.

## Equations

A magnetic field or a spin–orbit operator is imaginary, so each first-order matrix is $i$ times a real
one. With orbitals $C(1+iu)$ and the first-order overlap $is$,
orthonormality requires $u-u^T=-s$. The Fock matrix in this basis changes by $i\varphi$,

```math
\varphi_{pq}=(\varepsilon_p-\varepsilon_q)u_{pq}-\varepsilon_q s_{pq}+h_{pq}.
```

Here $h$ holds the London derivative of the Fock matrix and the induced exchange. The coupled-perturbed SCF
equations are $\varphi_{ai}=0$. We take $u=-s/2$ within the active occupied and within the virtual orbitals and keep
$\varphi_{ij}$ and $\varphi_{ab}$, so degenerate orbitals cause no singularity. Frozen and active orbitals are
separated by $\varphi_{fi}=0$.

The fitted integrals are $B^P_{ai}(\mathbf B)$, where the orbital pair carries the phase and the
auxiliary function does not:

```math
(\mu\nu|P)^{(1)}=\tfrac{i}{2}\left[(\mathbf R_\mu-\mathbf R_\nu)\times(\mu\,\mathbf r\,\nu|P)\right].
```

The RI-MP2 energy of this model does not depend on the gauge origin. With $t^{(1)}=i\tau$,
$b$ for the first-order $B$ and $D=\varepsilon_i+\varepsilon_j-\varepsilon_a-\varepsilon_b$,

```math
D\,\tau_{iajb}=\sum_P(b^P_{ai}B^P_{bj}+B^P_{ai}b^P_{bj})
+\sum_c(\varphi_{ac}t_{icjb}+\varphi_{bc}t_{iajc})-\sum_k(\varphi_{ki}t_{kajb}+\varphi_{kj}t_{iakb}).
```

The first-order density blocks are antisymmetric, for example
$p_{ca}\propto\sum(\tau_{c}\tilde t_{a}-t_{c}\tilde\tau_{a})$. The perturbed Z-vector equation is the
derivative of the unperturbed one,

```math
(\varepsilon_a-\varepsilon_i)p_{ai}+K[p]_{ai}
+[\varphi,P]_{ai}+\tfrac12(m_{ai}+m_{ia})+G[P]^{(1)}_{ai}=0,
```

with the relaxed density $P$, the first-order orbital derivative $m$ of the
MP2 functional and the first-order response potential of $P$ without $p_{ai}$. $G[P]^{(1)}$ includes the London
derivative of $J$, $K$ and of the $f_\mathrm{xc}$ matrix. For meta-GGAs it also includes the
derivative of Dobson's current term, $\tau-j^2/2\rho$. The result is

```math
\sigma=\mathrm{Tr}\,D\,h^{(B,m)}+\mathrm{Tr}\,D^{(B)}h^{(m)},\qquad
D^{(B)}=iC\left(uN-Nu^T+p\right)C^T,
```

where $N$ is the occupation matrix plus $P$. Three such equations serve all nuclei. For g the
same density is contracted with the spin–orbit operator, plus the mass and gauge terms of the
[SCF module](M3_EPR_RESPONSE.md) with the relaxed spin density. For the hyperfine term the spin–orbit operator is the perturbation.

**Mean field of the spin–orbit operator.** The operator depends on a density. `mean_field='scf'` (default)
uses the SCF density, which makes the operator independent of the correlation treatment. `'relaxed'` uses the
relaxed density, as ORCA does. In both cases the operator also follows the density in the field, so
g is translation invariant. The two choices differ by up to 16 ppm of −4286 ppm for NH₂.

**Dynamic polarizability.** Not implemented. The frequency-dependent MP2 polarizability depends on
the treatment of orbital relaxation, which decides the pole structure. ORCA 7 has no
dynamic MP2 polarizability to define the target.

## Validation

`python -m pytest -q tests/test_mp2_magnetic.py`, about one minute on 8 threads.

The main reference is an independent program in the tests. It solves a complex SCF with London orbitals
in a finite field and with a finite nuclear moment or spin–orbit operator, and evaluates
the complex RI-MP2 energy. It contains no response equations. Analytic integrals enter
through first order in the field, which is exact for these mixed derivatives.

| Check | Largest deviation |
|---|---:|
| Mixed second derivative of the MP2 energy, two steps, MP2, SCS, B2PLYP, RSX-QIDH, a TPSS hybrid, RHF/RKS and UHF/UKS, frozen core, STO-3G | 6e-5 ppm of up to 8 ppm, quadratic step error |
| Field × spin–orbit and nuclear moment × spin–orbit, UHF, CAM-B3LYP and TPSS hybrid with MP2 | 1e-5 relative (test limit) |
| Relaxed density against the MP2 energy with a random operator | 1e-7 (test limit) |
| Translation by 7 bohr, MP2, RSX-QIDH and TPSS hybrid | 1e-5 ppm (test limit), g 1e-3 ppm |
| UHF against RHF, B2PLYP and TPSS hybrid | 1e-6 ppm (test limit) |
| Neon against $\alpha^2\langle 1/r\rangle/3$ of the relaxed density | 1e-6 ppm (test limit) |
| GPU against CPU, NH₂ and H₂O def2-SVP, MP2, B2PLYP, RSX-QIDH, ωB2PLYP, PR2SCAN50 | 3e-5 ppm, 3e-5 MHz, 1e-4 ppm in g |
| One electron: no correlation part. Two electrons: no same-spin part | 1e-9 ppm |

### ORCA 7.0.0

`python -m benchmarks.mp2_magnetic` compares with
[sixteen calculations](../benchmarks/data/mp2_magnetic_orca7.json): exact integrals in the SCF and in the GIAO terms, the
same fitting sets, H₂O, H₂CO and NH₂. Largest absolute differences:

| Case | Diamagnetic (ppm) | Paramagnetic (ppm) | Largest MP2 part (ppm) |
|---|---:|---:|---:|
| H₂O RI-MP2 def2-TZVP / fc aug-cc-pVDZ / SCS fc def2-TZVP | 8e-7 | 6e-5 | 30 |
| H₂CO RI-MP2 def2-SVP, all electrons and fc | 1.4e-5 | 5e-4 | 230 |
| NH₂ UHF RI-MP2, def2-SVP and fc def2-TZVP | 9e-7 | 9e-5 | 260 |
| H₂O B2PLYP def2-TZVP | 4e-6 | **0.020** | 11 |
| H₂CO B2PLYP / PBE0-DH / ωB2PLYP / RSX-QIDH | 9e-5 | **0.39 / 0.20 / 0.23 / 0.21** | 110 |
| H₂CO PR2SCAN50 | 3e-4 | **0.92** | 110 |
| NH₂ B2PLYP / PBE0-DH / RSX-QIDH | 2e-5 | **0.028 / 0.011 / 0.009** | 71 |

For NH₂ the contact and dipolar terms agree within 4e-4 MHz (ORCA prints 1e-4) and EFGs within 3e-6 a.u.
With `mean_field='relaxed'` the g contributions (mass, one-electron gauge, both spin–orbit terms) agree within 0.12 ppm
(ORCA prints 0.1 ppm) and $A^{SOC}$ within 1e-4 MHz, except for RSX-QIDH below. The two-electron gauge term is
different by definition, see the [SCF document](M3_EPR_RESPONSE.md).

**Double-hybrid shieldings.** SCF and diamagnetic parts agree, and so do MP2 and SCS-MP2. The remaining difference is in the
paramagnetic correlation part:

- For the eight LDA/GGA-type cases it equals 0.50 times the London derivative of the $f_\mathrm{xc}$ matrix of $P$.
  After subtracting half of this term, all elements agree within 1e-4 ppm.
- Moving H₂CO by (3, −4, 5) bohr changes ORCA's shieldings by 0.19 ppm (B2PLYP), 0.07 ppm
  (PBE0-DH) and 0.19 ppm (PR2SCAN50), but only by 5e-4 ppm for RI-MP2 (7e-4 ppm for its SCF part)
  and by less than 1e-4 ppm for the SCF part of the double hybrids. Ours do not change.
- Finer grids change ORCA's B2PLYP values by 6e-5 ppm.
- Our term is confirmed by the finite-field energies above.

This indicates that ORCA 7.0.0 includes this term with half its weight. The source code was not available, so
the cause is not proven. The difference is at most 0.4 ppm here for GGA parts. For PR2SCAN50 the
same factor explains only part of the difference. A fit of four parts of our term gives missing fractions
0.49 (potential), 0.50 and 0.57 (currents of the London orbitals) and 1.46 (current of the first-order orbitals)
and leaves 0.003 ppm. The last part therefore seems to be treated differently too. This remains open.

**$A^{SOC}$ with RSX-QIDH.** The SCF values agree in all digits, the relaxed ones differ by up to 0.026 of 0.336 MHz.
Here the nuclear moment and the spin–orbit operator can be interchanged as the perturbation, with equal results to
1e-8 MHz, and a range-separated reference passes the finite-field test. The cause in ORCA is not known.

## Cost

One batch of three-index integrals and their three derivatives is evaluated on the host in each of three passes per spin.
Everything else runs on the device. Memory holds $o^2v^2$ amplitudes and about ten arrays of
size $o\,v\,n_\mathrm{aux}$. There is no out-of-core path.

Benzene, def2-TZVP (222 basis functions), exact integrals, frozen core. Times are for the complete shielding
call after the SCF, including the SCF shielding given in parentheses.

| Method | 16 CPU threads | A100 |
|---|---:|---:|
| RI-MP2 | 32 s (12 s) | 87 s (32 s) |
| B2PLYP | 97 s (12 s) | 86 s (30 s) |

The GPU is not faster at this size. For RI-MP2, 54 of 82 s in a profile are 58 direct exchange builds of the response
equations at 0.9 s each and 20 s are London exchange matrices. The host integrals take 0.6 s. Both devices agree within 3e-5 ppm.

## Reproduction

```sh
python -m pytest -q tests/test_mp2_magnetic.py
python -m benchmarks.mp2_magnetic
```

`--write ROOT` writes the ORCA inputs and `--extract ROOT` collects finished calculations.

## Not tested

Molecules larger than benzene, elements beyond neon, small-gap references, linear dependencies,
published benchmark values and comparison with experiment.

## Sources

The working equations were derived from the Lagrangian and not compared term by term with the articles.

- GIAO-MP2 shieldings: J. Gauss, J. Chem. Phys. 99, 3629 (1993), [10.1063/1.466161](https://doi.org/10.1063/1.466161).
- RI double-hybrid shieldings: G. L. Stoychev, A. A. Auer, F. Neese, J. Chem. Theory Comput. 14, 4756 (2018), [10.1021/acs.jctc.8b00624](https://doi.org/10.1021/acs.jctc.8b00624).
- Double-hybrid g tensors: V. A. Tran, F. Neese, J. Chem. Phys. 153, 054105 (2020), [10.1063/5.0013799](https://doi.org/10.1063/5.0013799).
- Gauge-invariant τ: J. F. Dobson, J. Chem. Phys. 98, 8870 (1993), [10.1063/1.464444](https://doi.org/10.1063/1.464444).
