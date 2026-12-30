# CCSD dipole polarizabilities

This is the electric part of [roadmap](Electrolites_Next_Development_Plan.md)
entry E05. The module is `electrolites/cc_polarizability.py`. There is no
magnetic response.

## Three definitions

| Function | Definition | Frequencies |
|---|---|---|
| `polarizability` | **Orbital-unrelaxed** CCSD linear response. The Hartree-Fock orbitals stay fixed while the CC amplitudes respond. | static, real, imaginary, damped |
| `polarizability(..., eom=True)`, key `alpha_eom` | EOM-CCSD (CI-like) sum over states with the same amplitudes | static, real, imaginary, damped |
| `relaxed_polarizability` | **Orbital-relaxed** second derivative of the CCSD energy. The field is part of the SCF. | static |

The three agree at zero frequency for two active electrons in the entire
orbital space, where CCSD is exact. For H₂O the isotropic values below
are 9.220 (unrelaxed), 8.971 (relaxed) and 9.309 (EOM) a.u.

See [analytic CCSD frequency derivatives](M6_CCSD_SLOPES.md) for
`polarizability(..., derivatives=True)`. It returns the derivative
`dalpha_dz` at fixed orbitals and optionally `dalpha_eom_dz`.

## Usage

```python
from pyscf import gto, scf, cc
from electrolites import cc_polarizability as cp

mol = gto.M(atom="O 0 0 0; H 0 .757 .586; H 0 -.757 .586", basis="aug-cc-pvdz")
mycc = cc.CCSD(scf.RHF(mol).run(), frozen=1)
mycc.conv_tol_normt = 1e-8
mycc.run()
r = cp.polarizability(mycc, [0, .0656, .1j], eom=True)   # frequencies in a.u.
r["alpha"], r["alpha_eom"], r["isotropic"]
z = .19 + .02j
d = cp.polarizability(mycc, [z, -z.conjugate()], eom=True)
d["alpha"][0].imag, d["alpha_eom"][0].imag
cp.relaxed_polarizability(mycc)["alpha"]
cp.c6(mycc)["c6"]                                        # or cp.c6(cc_a, cc_b)
```

On the GPU use `electrolites.dfccsd.DFCCSD`, `electrolites.dfuccsd.DFUCCSD` or
the GPU4PySCF CCSD. Λ is solved when it is missing. When using GPU4PySCF
with a frozen core and exact integrals, enable `from electrolites import fastccsd`
**before** the ground-state CC calculation. With GPU4PySCF 1.8.1 the unpatched
`ccsd_incore.CCSD(mf.to_gpu(), frozen=1).kernel()` failed in
`_direct_ovvv_vvvv` on the benchmark water molecule. In 6-31G the full
set of 13 orbitals minus four **active** occupied orbitals left nine
columns in `orbv`, while `t1.T` had eight rows. The existing `fastccsd`
path applies the frozen mask before taking the virtual slice.

Frequencies are in Hartree. A scalar returns a $3\times 3$ tensor. A sequence
returns one tensor per frequency in input order, including duplicates.
The real and imaginary axes give real tensors. A sequence containing a point
off both axes gives a complex array. `isotropic` is the trace of `alpha` divided
by three. Use $z=\omega+i\gamma$ with $\gamma>0$ for the retarded response.
The width is a user-specified Lorentzian half width. A negative imaginary
part asks for the conjugate analytic continuation.

## Equations

With $\bar O = e^{-T} O e^{T}$, $\Lambda$ the ground-state multipliers and
$\mu$ the electronic dipole operator,

$$A_{\mu\nu}=\langle\mu|[\bar H,\tau_\nu]|0\rangle,\quad
\xi^Y_\mu=\langle\mu|\bar Y|0\rangle,\quad
\eta^X_\nu=\langle 0|(1+\Lambda)[\bar X,\tau_\nu]|0\rangle,$$

$$F_{\mu\nu}=\langle 0|(1+\Lambda)[[\bar H,\tau_\mu],\tau_\nu]|0\rangle,\qquad
(A-\omega)\,t^Y(\omega)=-\xi^Y .$$

The linear-response function is

$$\langle\langle X;Y\rangle\rangle_\omega=\tfrac12 \hat C^{\pm\omega}
\left[\eta^X t^Y(\omega)+\eta^Y t^X(-\omega)+t^X(-\omega) F t^Y(\omega)\right],
\qquad \alpha_{XY}(\omega)=-\langle\langle \mu_X;\mu_Y\rangle\rangle_\omega ,$$

where $\hat C^{\pm\omega}f(\omega)=f(\omega)+f(-\omega)^*$. The bracket is the result of
Koch and Jørgensen. They do not symmetrize it. The factor $\frac12\hat C^{\pm\omega}$ is from
Christiansen et al. (Eqs. 3.35 and 5.32) and restores the symmetry of the exact
response function under complex conjugation with $\omega\to-\omega$. The EOM form replaces
the bracket by $E^{XY}(\omega)+E^{YX}(-\omega)$. The sum over the EOM states can be
done in closed form with the same first-order amplitudes,

$$E^{XY}(\omega)=\eta^X t^Y+\langle 0|\Lambda\, t^Y_1\,\xi^X_1|0\rangle
-(\Lambda\xi^X)(\Lambda t^Y).$$

The last two terms are products of separate contractions. They replace $F$
and are the reason why the EOM form is not size-extensive. This is the EOM
polarizability of Stanton and Bartlett (J. Chem. Phys. 99, Eq. 19) and of Kobayashi et al. (Eq. 27),
$\langle 0|(1+\Lambda)\bar X t^Y|0\rangle-\langle X\rangle\langle 0|\Lambda t^Y|0\rangle$, with
$\langle X\rangle=\langle 0|(1+\Lambda)\bar X|0\rangle$, written with connected terms.

The code forms the CCSD residual from the $T_1$-transformed Hamiltonian. It is
linear in the Hamiltonian and quadratic in $T_2$. Derivatives along a singles
amplitude are one-index transformations $[\hat H, X_1]$, so $A$, $\xi$, $\eta$
and $F$ use one residual routine. RHF uses closed-shell spatial amplitudes.
UHF and ROHF use antisymmetrized spin orbitals.

### Damped tensors

For real orbitals and real electric dipoles, set $z=\omega+i\gamma$.
The linear equations and the unsymmetrized bracket become

$$
(A-zI)t^Y(z)=-\xi^Y,\qquad
g_{XY}(z)=\eta^X t^Y(z)+\eta^Y t^X(-z)
              +t^X(-z)^T F t^Y(z).
$$

The counter-rotating term uses $-z=-\omega-i\gamma$. In contrast, the
conjugation symmetrizer reverses **only** the real frequency. With
$q=-\omega+i\gamma$ and real operators, $t(-z)=t(q)^*$ and
$g(q)^*=g(z)^T$. Thus $\alpha(z)=-[g(z)+g(z)^T]/2$ is complex symmetric.
Taking the Hermitian part here would erase the absorptive diagonal.
The EOM expression uses the same pair of shifts and the effective left
transition moment in $E^{XY}$ above. It has no $F$ term. This is equivalent
to summing both denominators $1/(\Delta_k-z)$ and $1/(\Delta_k+z)$ with
the corresponding left and right transition moments. Both tensors obey
$\alpha(-z)=\alpha(z)$ and $\alpha(z^*)=\alpha(z)^*$.

The implementation solves for $z,q$ in the upper half plane and reuses
conjugates. When $\omega=0$ those two solves coincide. With
$t(q)=a+ib$ and $t(z)=c+id$, the last term of $g$ is
$a^TFc+b^TFd+i(a^TFd-b^TFc)$. The mixed contractions matter off the axes.
All three Cartesian sources and both shifts share one real Krylov space.
Dense projections of its row vectors replace pairwise scalar products.
The relative residual includes both real and imaginary components.

### Static relaxed tensor and dispersion

The relaxed tensor uses fields $h$ and $2h$ inside the SCF with Richardson
extrapolation. `route="dipole"` differentiates the analytic relaxed dipole of
DFCCSD or DFUCCSD (12 CCSD runs), `route="energy"` takes second energy
differences (25 runs). `field_error` is the size of the extrapolation
correction. It bounds the remaining field error in the cases tested and is
usually far larger.

$C_6=\frac{3}{\pi}\int_0^\infty \bar\alpha_A(i\omega)\bar\alpha_B(i\omega)d\omega$
uses Gauss-Legendre points mapped with $\omega=s(1+x)/(1-x)$ (16 points,
$s=0.4$).

## Range and limits

- Molecular RHF, UHF and high-spin ROHF CCSD with exact or density-fitted
  integrals. Hartree-Fock references only. Solvent models are rejected.
- `frozen` removes orbitals from both the amplitudes and the response. The
  polarization of a frozen core is therefore missing from the unrelaxed
  tensors. It is present in the relaxed tensor.
- `relaxed_polarizability` takes its field from `multipole.with_field`, so ECP
  and X2C references are rejected. PySCF's UCCSD keeps an ROHF reference as a
  UHF object, which cannot be put into a field again. The relaxed ROHF-CCSD
  tensor therefore needs DFUCCSD. The unrelaxed response with ECP or X2C was
  not tested. The dipole operator is not picture-change corrected.
- All active integrals, including $v^4$, are held in memory. `max_memory`
  (decimal MB) first bounds the integral build, then the response vectors
  and intermediate Hamiltonians. Each derivative on the spin-orbital path
  holds $n^4$ doubles for $n$ active spin orbitals. A general damped
  frequency needs up to 12 such derivatives. The restricted derivatives
  omit $v^4$. Only one frequency pair's derivatives are retained at a time.
  The bounds are estimates and exclude SCF, ground-state CC and Λ work.
  The spin-orbital path is suitable for small systems.
- `max_space` is a target real subspace dimension. Its minimum is 12,
  raised to 24 for damped pairs to permit restarts. Longer frequency lists
  are split into batches. CUDA keeps the Jacobian actions, residual vectors,
  basis and derivative contractions on device. Dipole integrals, exact
  AO-to-MO transformations, some input conversions, projected complex
  solves, restart SVDs and small result tensors use the host.
- Real frequencies need a distance from the poles. Singular projected
  equations or $\|t\|/\|\xi\| > 10^{12}/\max(1,|z|)$ are rejected as
  numerically unresolved. This safeguard detects extreme amplification,
  without certifying accuracy near every pole. Converge the reference
  and Λ tightly and check sensitivity to $\gamma$. A spatially degenerate
  open-shell state such as linear OH can have an ill-conditioned static response.
- The response checks the amplitude equations and the identity
  $h\,t=\Lambda\xi-z\Lambda t$ for the Λ equations. It stops when they
  disagree with the supplied amplitudes.
- No CCSD(T) or CC3 response, velocity gauge or quadrupoles.

## Validation

`tests/test_cc_polarizability.py` (CPU) and `tests/test_cc_polarizability_gpu.py`.

| Check | Result |
|---|---|
| Operators $e^{\pm T}$, $\tau_\mu$, H as determinant matrices, amplitudes and Λ solved again by Newton steps. H₂O (RHF), NH₂ (UHF and ROHF), STO-3G, one frozen core for RHF and UHF, all electrons for ROHF. $z=0,0.1,0.15i,0.23+0.037i,-0.37+0.048i$ | LR and EOM within 1e-6 |
| HeH⁺ 6-31G** against the FCI sum over states, $z=0,0.3,0.4i,0.32+0.05i,-0.1+0.04i$ | within 1e-7 |
| C₆ of HeH⁺ against the FCI London sum | relative 1e-6 |
| Field added to the CCSD Fock matrix after the SCF, H₂O 6-31G, exact and DF, steps 0.004 and 0.008 | within 3e-6 after extrapolation |
| Relaxed tensor of HeH⁺ against FCI, two steps | within 3e-6 |
| H₂O at the lowest PySCF EOM-CCSD singlet root, three real-axis distances and three dampings | real and damped residue tensors agree after extrapolation to 2e-7 |
| Translation and rotation, H₂O, $z=0.1,0.2+0.025i$ | within 1e-6 |
| Two LiH at 5000 Å, $z=0.05,0.05+0.02i$ | LR additivity error below 1e-5, EOM above 1e-3 |
| Spin-orbital route on a closed shell | equals the RHF route to 1e-6 |
| GPU against CPU, 6-31G, one frozen core, DFCCSD and GPU4PySCF CCSD (H₂O), DFUCCSD on UHF and ROHF (NH₂), $z=0,0.1,0.2i,\pm0.19+0.02i$ | LR and EOM within 1e-6 |
| GPU relaxed-dipole route against CPU energy differences, same systems | within 1e-5 |

### Damped validation

```bash
python -m benchmarks.ccsd_damping
python -m benchmarks.ccsd_damping --timing rhf uhf rohf --gpu --fit
python -m benchmarks.ccsd_damping --timing rhf --gpu
python -m benchmarks.ccsd_damping --timing uhf --basis sto-3g --gpu --fit --compare-projections
```

The first command builds a separate HeH⁺ Hamiltonian in the direct product
of one α and one β electron. The coordinates in Å are He at the origin and
H at $(0.3,0.5,0.6)$, with 6-31G and all electrons. The lowest bright
FCI gap is 0.888703766299014 Eh. CCSD and FCI energies differ by
$3.73\times10^{-14}$ Eh. The full dipole tensor is checked in two ways.

1. The complete FCI spectral sum uses positive and negative poles.
   At $z=0.35+0.08i$ and the other three sign combinations, maximum
   absolute errors are $2.36\times10^{-12}$ (LR) and $1.75\times10^{-12}$
   (EOM) a.u. With $z=\Delta+i\gamma$ at the bright gap and
   $\gamma=0.008,0.004,0.002,0.001$ Eh, the largest absolute errors
   over both methods are $4.15\times10^{-8}$ in the real and
   $1.01\times10^{-9}$ in the imaginary part. For both methods,
   $\gamma\,\mathrm{Im}\,\alpha$ converges to the FCI transition-dipole
   outer product with maximum errors of $2.16\times10^{-7}$,
   $5.42\times10^{-8}$, $1.36\times10^{-8}$ and $3.39\times10^{-9}$.
2. Propagate two finite kicks $\exp(\pm i\kappa r_j)|0\rangle$ for each
   Cartesian direction. Difference the time-dependent expectations of $r_i$,
   divide by $2\kappa$ and integrate with the window $\exp(izt)$ until
   $\gamma t\ge 30$. The positive-frequency imaginary part is retained.
   At $0.35+0.08i$ the trapezoidal estimates for
   $(\kappa,\Delta t)=(0.002,0.04)$ and $(0.001,0.02)$ differ from LR by
   $1.20\times10^{-4}$ and $2.99\times10^{-5}$ a.u. The Richardson result
   agrees with both LR and EOM to $1.37\times10^{-9}$ a.u.

The H₂/STO-3G test at 1.3 Å has only a longitudinal dipole source.
At the unbroadened PySCF singlet root (0.612784244926254 Eh) a projected
solve without the amplification check returned a relative residual of
$1.19\times10^{-16}$ alongside an unphysical $\alpha_{zz}$ of order
$10^{16}$. This input now raises. With $\gamma=0.001$ Eh,
$\mathrm{Im}\,\alpha_{zz}>1000$ a.u. and both dark directions remain zero.
He/6-31G has only s functions and gives an identically zero tensor.

The two-electron case alone cannot distinguish CC linear response from EOM.
For H₂O/6-31G with one frozen core, $E$ is PySCF's lowest EOM singlet gap.
At $s=0.001,0.0005,0.00025$ Eh, compare two measures of the residue,

$$R_\mathrm{real}(s)=s[\alpha(E-s)-\alpha(E+s)]/2,\quad
R_\mathrm{damped}(s)=s\,\mathrm{Im}\,\alpha(E+is).$$

Their maximum absolute difference decreases from $1.10\times10^{-4}$
to $2.75\times10^{-5}$ and $6.88\times10^{-6}$ for LR. After removing
the quadratic error using the last two steps the two limits agree to
$9\times10^{-13}$ for each method. The extrapolated traces differ between
methods (0.0557064 for LR and 0.0557964 for EOM). The rotated and translated
water tensors agree with $Q\alpha Q^T$ to $1.05\times10^{-10}$ a.u. At
$0.05+0.02i$ the two separated LiH give an additivity error of
$1.18\times10^{-7}$ a.u. for LR and 0.128 a.u. for EOM.

On the same STO-3G ground states with one frozen core, the change against
the earlier electric response (`e724aa7c`) over LR and EOM tensors at
$0,\pm0.1,0.08i,-0.2i,0$ was at most $1.78\times10^{-15}$ (water RHF),
$4.89\times10^{-14}$ (NH₂ UHF) and $8.80\times10^{-14}$ (NH₂ ROHF)
a.u. The 16-point water $C_6$ changed by $4.44\times10^{-16}$ a.u.
The original `c6` result still includes its quadrature data.

### Damped response on A100

The timing commands above warm the ground state and Λ first. The first
response uses $z=0.19+0.02i$. The three-point call requests
$[z,-z^*,0.15+0.03i]$ and evaluates two independent positive-frequency
pairs. Both LR and EOM tensors are requested at a response tolerance of
$10^{-8}$. The CPU and GPU calculations use the same SCF orbitals but solve
the CCSD and Λ equations independently. The comparison covers every element
of both tensors at all requested points.

One A100-SXM4-40 GB, three host threads, PySCF 2.13.0, GPU4PySCF 1.8.1
and CuPy 14.0.1. Wall times below are in seconds, for 6-31G and one frozen
core orbital. Each row reports one run, including the response setup.

| System | CPU, one | CPU, three | GPU, one | GPU, three | Max. absolute difference, a.u. |
|---|---:|---:|---:|---:|---:|
| H₂O, RHF exact | 0.32 | 0.59 | 2.23 | 4.19 | 1.39e-9 |
| H₂O, RHF DF | 0.30 | 0.61 | 2.59 | 4.06 | 1.38e-9 |
| NH₂, UHF DF | 1.69 | 3.09 | 1.70 | 3.30 | 5.63e-10 |
| NH₂, ROHF DF | 1.55 | 2.98 | 1.69 | 3.31 | 6.57e-9 |

At these sizes the CPU was faster overall. The three-point calculation
reuses the negative-frequency result by symmetry. Its numerical differences
from three separate calls can be of the order of the linear solver tolerance.

The last command alternates scalar and matrix projections on the same
DF-UHF-CCSD ground state and multipliers for NH₂/STO-3G. The three-point
GPU calls took 8.29 and 8.39 s with scalar projections, 2.01 and 2.25 s
with matrices. CPU times were 0.56–0.57 and 0.38–0.40 s, respectively.
The largest difference across repetitions relative to the initial batched
tensor on the same device was $1.49\times10^{-11}$ a.u. The matrix products
avoid a device synchronization for every projected Jacobian element.

### Published values

NH₃ in the Sadlej POL basis, all electrons, against Kobayashi et al. The article does not
print the geometry. The calculation uses the experimental structure,
1.0124 Å and 106.67°.

| Quantity (a.u.) | xx, zz here | xx, zz published |
|---|---:|---:|
| LR, static | 13.79, 15.68 | 13.80, 15.65 |
| LR, ω = 0.1 | 14.29, 17.06 | 14.30, 17.06 |
| EOM, static | 13.93, 15.82 | 13.94, 15.83 |
| EOM, ω = 0.1 | 14.43, 17.21 | 14.44, 17.22 |
| relaxed, static | 13.53, 15.24 | 13.55, 15.25 |

Changes of 0.004 Å and 0.5° move the values by up to 0.13, so the remaining
differences are within the uncertainty of the geometry. The values for LiH
chains (same article) and for HF, N₂ and CH₄ (Stanton and Bartlett) were not reproduced,
because their basis sets are not given completely. The EOM-to-LR ratio for 2 to 5 separate
LiH molecules falls from 0.95 to 0.79 in the article and from 0.95 to 0.78 here
in a double-zeta basis without p functions on Li.

He C₆ is 1.468 (aug-cc-pVTZ) and 1.463 (aug-cc-pVQZ) a.u.

### ORCA 7

ORCA 7.0.0 AUTOCI gives static analytic CCSD polarizabilities with
`density unrelaxed` or `density relaxed`, all electrons only. These are the
same two definitions as above. Its input check rejects a frozen core. Run
`python -m benchmarks.cc_polarizability`. The tensors are stored in
`benchmarks/data/cc_polarizability_orca7.json`.

| Case | Component (a.u.) | Unrelaxed | Relaxed | EOM |
|---|---|---:|---:|---:|
| HeH⁺, aug-cc-pVDZ | zz | 2.00053 | 2.00053 | 2.00053 |
| H₂O, aug-cc-pVDZ | xx, yy, zz | 8.70581, 9.89392, 9.06156 | 8.43182, 9.65972, 8.82036 | 8.76844, 10.00478, 9.15348 |
| NH₂ (UHF), cc-pVDZ | xx, yy, zz | 5.10698, 9.42050, 7.36529 | 5.08115, 9.38189, 7.31163 | 5.11970, 9.45794, 7.40014 |

The largest difference from ORCA is 2.8e-7 a.u. for the unrelaxed and 1.3e-6
for the relaxed (finite-field) tensors. CCSD energies agree to 2e-9 Eh. No
ORCA reference was available for frozen core, nonzero frequency, ROHF or the
EOM form. Those rest on the internal checks.

Two frequencies for H₂O with one frozen core took 3 s in aug-cc-pVDZ (41
functions) and 35 s in aug-cc-pVTZ (92) on 16 threads, after CCSD and Λ. The
GPU measurements above cover small molecules only. The dipole route
needs 12 complete DF-CCSD, Λ and
Z-vector runs, about two minutes for H₂O in 6-31G.

## Sources

- H. Koch, P. Jørgensen, J. Chem. Phys. 93, 3333 (1990),
  [10.1063/1.458814](https://doi.org/10.1063/1.458814).
- O. Christiansen, P. Jørgensen, C. Hättig, Int. J. Quantum Chem. 68, 1 (1998),
  [10.1002/(SICI)1097-461X(1998)68:1<1::AID-QUA1>3.0.CO;2-Z](https://doi.org/10.1002/%28SICI%291097-461X%281998%2968%3A1%3C1%3A%3AAID-QUA1%3E3.0.CO%3B2-Z).
- R. Kobayashi, H. Koch, P. Jørgensen, Chem. Phys. Lett. 219, 30 (1994),
  [10.1016/0009-2614(94)00051-4](https://doi.org/10.1016/0009-2614%2894%2900051-4).
- J. F. Stanton, R. J. Bartlett, J. Chem. Phys. 98, 7029 (1993),
  [10.1063/1.464746](https://doi.org/10.1063/1.464746).
- J. F. Stanton, R. J. Bartlett, J. Chem. Phys. 99, 5178 (1993),
  [10.1063/1.466019](https://doi.org/10.1063/1.466019).
- A. J. Sadlej, Collect. Czech. Chem. Commun. 53, 1995 (1988),
  [10.1135/cccc19881995](https://doi.org/10.1135/cccc19881995) (basis set, taken from
  the Basis Set Exchange).

The equations were compared with the first five articles. The article of 1993 in volume 98
defines the EOM-CC states and transition moments, that in volume 99 the polarizability.

The complex continuation uses the following primary definitions.

- R. Faber and S. Coriani, Phys. Chem. Chem. Phys. 22, 2642 (2020),
  [10.1039/C9CP03696B](https://doi.org/10.1039/C9CP03696B),
  [Eqs. 4–7](https://backend.orbit.dtu.dk/ws/portalfiles/portal/212201249/CVS_CPP_XAS_XCD_RIXS_002_.pdf#page=3).
  We use the general CCSD electric response before their core-valence projection.
- D. A. Fedotov, S. Coriani and C. Hättig, [Sec. II.A, Eqs. 1–5](https://arxiv.org/pdf/2101.03756#page=3).
  This independently specifies the action of the symmetrizer at fixed
  damping. The implementation here retains the CCSD doubles equations.
- J. H. Andersen et al., J. Chem. Theory Comput. 18, 1748 (2022),
  [10.1021/acs.jctc.1c00937](https://doi.org/10.1021/acs.jctc.1c00937),
  [Eqs. 28–35 and 39–44](https://backend.orbit.dtu.dk/ws/portalfiles/portal/393558562/EOMCCSD_CircularDichroism.pdf#page=11).
  These give the effective EOM left property vector, damped spectral sum
  and signs of the shifted equations for general operators.
