# Spin-free X2C with the Coulomb interaction in the one-electron subspace

`electrolites.x2c_coulomb` supports molecular, all-electron RHF and UHF.
The positive-energy subspace is obtained from the scalar **one-electron**
Dirac operator. For each geometry and field, it stays fixed during SCF.
The Coulomb interaction inside that subspace enters **every** J and K build.
Dipoles, electric field gradients (EFGs), contact densities and the UHF
spin hyperfine interaction include the field derivative of that projection.

```python
from pyscf import gto
from electrolites import x2c_coulomb

mol = gto.M(atom="N 0 0 .1; H .1 1.6 -.9; H 0 -1.4 -1", unit="Bohr",
            basis="cc-pvdz-dk", spin=1, nucmod=gto.mole.dyall_nuc_mod)
ints = x2c_coulomb.build(mol, gpu=False)  # or gpu=True
state = x2c_coulomb.solve(ints, conv_tol_grad=1e-9, max_cycle=160)
print(state.e_tot, state.residual)
print(state.gradient())               # Eh/bohr, all centers
mu = state.dipole()                    # e bohr, includes nuclei
print(mu.one, mu.two, mu.total)
site = state.efg([0])[0]               # au and bohr^-3
print(site["V"], site["rho0"])
a = state.hfc([0])[0]                  # MHz
print(a["A_one"], a["A_two"], a["A_iso"], a["A_dip"])
```

`solve(mol, gpu=True, ...)` also builds the integrals. Use `uncontract=False`
to decouple directly in the contracted basis. `field` is a three-component
electric field in atomic units and `origin` is in bohr. A positive field
adds $+\mathbf E\cdot(\mathbf r-\mathbf O)$ to the electronic potential.
The total energy includes $-\sum_A Z_A\mathbf E\cdot(\mathbf R_A-\mathbf O)$.
The dipole is minus its derivative. The residual is the norm of $FDS-SDF$
in the contracted AO basis, summed in quadrature over spins.

For an almost stationary determinant on which DIIS stalls, set
`newton_cycles=10`. This permits up to ten additional Newton steps
after `max_cycle`. The option is off by default. It requires an initial
occupied-virtual gradient norm below $10^{-3}$ and a dense orbital
Jacobian that fits the workspace budget. `state.newton_steps` reports
the number actually used. The real rotation $Z$ changes each spin
density by $C_v Z C_o^T + C_o Z^T C_v^T$. The Jacobian action is

$$
F_{vv} Z-Z F_{oo}+C_v^T (\delta J - \delta K_\sigma) C_o .
$$

The Jacobian uses the projected interaction. Singular directions are
dropped at a relative cutoff of $10^{-12}$ with unit scale floor.
A thin SVD exponentiates the rotations. A bounded step and backtracking
control the orbital residual. Both the energy and orbital criteria
must pass. Canonicalization at the end only mixes orbitals of equal
occupation. This local stationary-point procedure cannot establish
global stability or resolve a choice of degenerate SCF states.

## Model and boundary

[ORCA 7 Section 2.13.5](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/relativistic.html#exact-two-component-theory-x2c)
describes its scalar X2C-1e approximation. That control remains available
via [`scalar_rel`](M6_DKH_ZORA.md). The projected two-electron calculation
here is a separate model. The ordering of transformation and contraction
matters. [Knecht et al., JCP 2022, Eqs. 11–16](https://arxiv.org/pdf/2204.03977#page=4)
give the full two-electron transformation and its relation to the
mean-field Fock operator. Here the projector is frozen at the one-body
solution. No atomic mean-field fit or self-consistent four-component
Fock decoupling is applied.

We retain the scalar part on **each** electron of the
[Pauli expansion, Eq. 31](https://arxiv.org/pdf/2103.03416#page=9).
This omits spin dependence of the unperturbed projector, Gaunt and Breit
interactions, two-electron magnetic operators, and spin-orbit response.
The magnetic probe uses the [same odd operator](M6_MAGNETIC_PC.md)
as the one-electron X2C calculation. This choice is independent of the
[DKH2 spin-dipole ordering question](M6_MAGNETIC_PC_SANDHOEFER.md).
There is no DFT functional, density fitting, ECP, long-range separation,
solvent, or general-purpose post-HF adapter in this interface.

## Projected interaction

Let $B$ orthonormalize the primitive AO overlap and diagonalize the
kinetic energy, $p=\sqrt{2 B^T T B}$. Let $C$ contract the AOs and
$U=B^{-1}C$ (the retained metric projection when the primitive basis is
linearly dependent). Define $X$ from the small and large positive-energy
blocks and $R=(I+X^TX)^{-1/2}$. The real, rectangular orbital maps are

$$
L=B R U,\qquad S=Bp^{-1}XR U .
$$

$L$ multiplies AO values. $S$ multiplies their gradients. The factor
$1/p$ already provides the kinetic normalization. The identity
$L^T S_{\rm AO} L+S^T(2T)S=C^T S_{\rm AO} C$ is checked before forming ERIs.

For $A=L,S$ the coefficient of primitive pair $i\ge j$ in contracted
pair $a\ge b$ is
$Q_A[ij,ab]=A_{ia} A_{jb}+(1-\delta_{ij}) A_{ja} A_{ib}$.
Use the scalar libcint integrals `int2e`, `int2e_pp1` and `int2e_pp1pp2`
for $G_{LL}$, $G_{SL}$ and $G_{SS}$. Then

$$
Z_L=G_{LL}Q_L+G_{SL}^T Q_S,\quad
Z_S=G_{SL}Q_L+G_{SS}Q_S,\qquad
g=Q_L^TZ_L+Q_S^TZ_S .
$$

`ints.eri` is $g$ in PySCF `s4` order. `ints.get_jk(dm)` accepts a batch
of real symmetric AO densities. `ints.energy(dm)` returns electronic
one- and two-electron energies in hartree for a total RHF density or two
UHF spin densities. To use the precomputed integrals at a different
geometry or field, rebuild them. The molecule is copied at construction.

For either spin channel $\sigma$, differentiation of a pair on one
electron gives the weight

$$
M^\sigma_{ab,cd}=(2-\delta_{ab})(2-\delta_{cd})
\left[D^\sigma_{ab}D_{cd}
-\tfrac12(D^\sigma_{ac}D^\sigma_{bd}+D^\sigma_{ad}D^\sigma_{bc})\right],
\qquad D=D^\alpha+D^\beta .
$$

The two ways to choose the perturbed electron cancel the $1/2$ in
the energy. The response is
$\sum_A \mathrm{Tr}[\delta Q_A^T Z_A M^T]$ with
$M=M^\alpha+M^\beta$ for an electric perturbation and
$M=M^\alpha-M^\beta$ for a spin perturbation. The code contracts this
adjoint with $\delta L,\delta S$ including $\delta X$ and $\delta R$.
Only two rectangular adjoints are needed for all sites of a given type.
At stationarity orbital derivatives vanish in a field that leaves the
AO metric fixed. Evaluating at a supplied density gives a partial
derivative with that density held fixed.

`ints.electric(dm, v, w)` takes batches of symmetric perturbations over
`ints.xmol`, with $v$ acting on AO values and $w$ on gradients. Contact
and EFG use the same [finite charge and isotope conventions](M6_DKH_ZORA.md)
as the one-electron model. `A_one` and `A_two` refer to operators at
the **same** density. Keep the full tensor when decomposing it.
Symmetrizing each term discards skew parts that may cancel in the sum.

## Analytic nuclear forces

`state.gradient()` returns the stationary energy derivative in Eh/bohr.
Its negative is the force. Use `atoms=[2, 0]` for the listed centers
in that order. Ghost centers can be selected. `components=True` exposes
five additive terms in a `Gradient` record.

| Attribute | Energy derivative |
|---|---|
| `one` | Full field-dependent projected one-body term at fixed contracted density |
| `interaction` | Derivative of the primitive Coulomb kernels at fixed $L,S$ |
| `projection` | Two-electron derivative through $L,S$ at fixed primitive kernels |
| `pulay` | Negative contraction of the energy-weighted density with the AO overlap derivative |
| `nuclear` | Pair repulsion and the charges in the applied field |

The parallel orthonormal basis has $\delta B=-B(B^T\delta S_{\rm AO}B)/2$.
Differentiate $p$ and $p^{-1}$ as matrix functions, using divided differences
also inside kinetic-energy degeneracies. The resulting $\delta V$, $\delta(cp)$
and $\delta(p^{-1}Wp^{-1})$ enter the same decoupling equations used for
electric perturbations. Both $B$ and the inverse in $U$ move. The
two-electron map contribution reuses the charge adjoint. This derivative
requires full rank in the primitive basis.

For the explicit derivative, write $A,B\in\{L,S\}$ for the two maps in
a block and $D_{AB}^{\sigma}=A D^\sigma B^T$. Contract the differentiated
first index of each ordered block with

$$
-2\left[(D_{AA})_{ij}(D_{BB})_{kl}
-\tfrac12\sum_\sigma\left((D_{AB}^\sigma)_{ik}(D_{AB}^\sigma)_{jl}
+(D_{AB}^\sigma)_{il}(D_{AB}^\sigma)_{jk}\right)\right].
$$

The sign changes the spatial derivative on the AO to a center derivative.
The four choices of differentiated index cancel the half and supply
the factor two. Restrict $i$ to the chosen atom, and weight $k\ge l$ once
or twice. For each Cartesian derivative take the last Pauli component of
`int2e_ip1`, `int2e_ip1spsp2`, `int2e_ipspsp1` and
`int2e_ipspsp1spsp2` respectively. Only those three scalar components
per shell tile are transferred to the device. The uniform-field bra
response uses an exact Cartesian Gaussian derivative expansion, including
the small-component kinetic factors. At fixed laboratory origin the sum
of all gradients must be $-Q\mathbf E$ for total charge $Q$.

## Cost

For $n$ primitive and $m$ contracted AOs the two stored half transforms
have $n(n+1)m(m+1)/4$ elements each. The final integrals and symmetric
exchange matrix each have $[m(m+1)/2]^2$ elements. `max_memory` sets a
workspace budget in decimal MB, defaulting to `mol.max_memory`. The
planner can stream primitive shell rows, with `block_size` limiting the
number of shells in a block. A budget below the pair arrays and one shell
raises `MemoryError`. `ints.blocks` and `ints.workspace_mb` report the plan.
The estimate excludes the interpreter, device context and library caches.
On CUDA, libcint evaluates the primitive AO blocks on the host. Projection,
SCF algebra, J/K and the adjoint contractions run on the device.
The default initial density uses PySCF on both backends. Small observable
arrays are returned on the host. This is a small-system reference with
quartic storage and dense pair products, whose leading cost is sixth
order for comparable primitive and contracted basis sizes.

## Checks and reproducibility

```sh
python -m pytest -q tests/test_x2c_coulomb{,_gpu}.py
python -m benchmarks.x2c_coulomb
python -m benchmarks.x2c_coulomb --gpu
python -m benchmarks.x2c_coulomb --molecules --direct
python -m benchmarks.x2c_coulomb --molecules --gpu --block-size 5
python -m pytest -q tests/test_x2c_gradient{,_gpu}.py
python -m benchmarks.x2c_gradient                   # repeat with --gpu
python -m benchmarks.x2c_gradient --field           # repeat with --gpu
python -m benchmarks.x2c_gradient --label ph2       # also nh2
```

The small reference solves the generalized restricted kinetic balance
(RKB) equation in $(\chi,\boldsymbol\sigma\cdot\mathbf p\,\chi/(2c))$
and fixes the gauge by polar decomposition. Its four-index array uses
the identity components of `int2e_spsp1` and `int2e_spsp1spsp2`.
The first is also checked against a Cartesian trace of `int2e_ipvip1`.
The reference rebuilds the two spin subspaces with equal electric or
opposite magnetic fields and differences their full energy.

* Sixteen CPU/A100 combinations of point and Gaussian nuclei, contracted
  and primitive spaces, $c=15$ and $c=137.03599968$ gave maximum errors
  below $1.2\,10^{-14}$ for the core matrix, ERIs, J and K. At fixed
  density, the largest component error in the two directional energy
  derivatives was $1.48\,10^{-11}$.
* At $c=12$ the independent RKB UHF calculation in the magnetic field
  reoptimizes the determinant as well. For the Gaussian He site of the
  three-electron HeH₂⁺ test, the spin slope was −0.19038595047 on CPU
  including +0.00006167878 from the interaction. The extrapolated finite
  difference was −0.19038594947. The A100 slope differed from this
  reference by $9.7\,10^{-9}$. The electric tests include both this ion
  and neutral LiH, plus a change of dipole origin.
* A deliberately diffuse Gaussian nucleus ($\langle r^2\rangle=0.01875$
  bohr²) amplifies the contact derivative. The total contact density
  from the EFG trace was 1.3262683391 bohr⁻³, of which 0.0000488579
  came from the two-electron response. Central differences of the
  stationary energy divided by $2\pi Z/3$ missed by $2.95\,10^{-5}$,
  $2.95\,10^{-7}$ and $3.1\,10^{-9}$ bohr⁻³ for steps $10^{-3}$,
  $10^{-4}$ and $10^{-5}$ bohr². These artificial parameters test
  the derivatives only.
* Doubling $c$ divides the leading ERI correction by four. For a single
  electron both the Coulomb energy and its response cancel exchange.

### Open-shell controls at physical c

The six UHF cases use the [magnetic controls](M6_MAGNETIC_PC.md)
at $c=137.0359895$. The largest discrepancy between the **one-electron**
baseline and ORCA 7.0.0 was $2.53\,10^{-10}$ Eh in energy and
$8.64\,10^{-7}$ bohr⁻³ in the symmetric hyperfine tensor divided by
$P_N$. Only this baseline is common to both calculations.

In the following table, ΔE at fixed D is the change to the projected
Hamiltonian at the baseline density. Relaxation is the additional
energy change after reoptimizing the orbitals. The last four columns
are $\mathrm{Tr}(A)/(3P_N)$ and its contributions in bohr⁻³. The two
middle contributions add to the baseline to give the final result.

| System | ΔE at fixed D (Eh) | Relaxation (Eh) | Baseline | Change of density in one-body operator | Interaction response | Total |
|---|---:|---:|---:|---:|---:|---:|
| Na point | −0.009767835 | −1.48201e−6 | 5.36304652 | −0.00112508 | +0.00000895 | 5.36193038 |
| Na Gaussian | −0.009767818 | −1.48200e−6 | 5.36291954 | −0.00112505 | +0.00000894 | 5.36180342 |
| NH₂ point | −0.002194397 | −2.16581e−7 | 1.25724313 | −0.00042957 | +0.00018997 | 1.25700353 |
| NH₂ Gaussian | −0.002194396 | −2.16581e−7 | 1.25723593 | −0.00042957 | +0.00018997 | 1.25699633 |
| PH₂ point | −0.027458582 | −5.54110e−6 | 1.68126933 | −0.00145731 | +0.00044009 | 1.68025211 |
| PH₂ Gaussian | −0.027458484 | −5.54106e−6 | 1.68116783 | −0.00145720 | +0.00044008 | 1.68015072 |

For all six determinants, four separate large/small direct J/K builds
(including `int2e_pp2`) reproduce the packed J, K and charge/spin
adjoints within $1.57\,10^{-13}$. A100 with five shells per block
reproduces the full CPU results within $6.3\,10^{-13}$ Eh,
$5.62\,10^{-8}$ bohr⁻³ in the total tensor and $1.07\,10^{-12}$
bohr⁻³ in the explicit two-electron term. The largest case used seven
blocks. The sign and magnitude of these changes are model differences.
They do not diagnose an ORCA error.

### Nuclear gradient controls

The all-coordinate stencil used $h=0.001$ and $0.0005$ bohr with
four-point extrapolation. HeH₂⁺, LiH, OH and Cartesian H₂O ran at
zero and nonzero electric field. NH₂ and PH₂ used Gaussian nuclei at
zero field. Each backend reoptimized **312 displaced determinants**.
The first two columns below use the *central* AO density for component
checks. Total derivatives use the relaxed determinant at each geometry.

| Backend | Core | Interaction plus projection | Nuclear | Total | Translation | Torque |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 9.68e−10 | 6.93e−10 | 5.58e−12 | 1.28e−9 | 2.05e−13 | 5.02e−10 |
| A100 | 1.33e−9 | 7.55e−10 | 5.58e−12 | 1.69e−9 | 4.00e−15 | 8.98e−10 |

The entries bound maximum absolute errors in Eh/bohr, except torque in
Eh. The torque test includes $\boldsymbol\mu\times\mathbf E$.
An independent dense RKB check differentiates the primitive tensor with
the map held fixed and vice versa. The largest errors in these two pieces
were $1.32\,10^{-11}$ and $1.49\,10^{-10}$ Eh/bohr respectively.
For the OH field stencil, DIIS alone stalled on an oxygen displacement
at orbital gradient $2.21\,10^{-9}$ in the CPU calculation, above the
requested $2\,10^{-9}$. The local Newton option converged the whole
stencil at the original tolerance, using 28 extra steps across the
calculations on each backend. No failed point entered the error table.
