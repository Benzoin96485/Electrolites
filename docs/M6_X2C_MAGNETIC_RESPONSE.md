# Hyperfine response about a spin-free molecular Dirac–Coulomb determinant

`x2c_magnetic_response.analyze` combines the direct spin term with
the mixed **orbital** derivative in electron spin and nuclear moment.
The [molecular mean field](M6_X2C_MEAN_FIELD.md) supplies the converged
scalar determinant. Occupied rotations into the entire RKB virtual
space are included. The response of the negative branch is measurable
even in a one-electron example.

```python
from pyscf import gto
from electrolites import x2c_mean_field, x2c_magnetic_response

mol = gto.M(atom="N .03 0 .1; H .05 .77 .6; H .1 -.81 .68",
            spin=1, basis="cc-pvdz-dk", nucmod=gto.mole.dyall_nuc_mod)
state = x2c_mean_field.solve(mol, gpu=False, conv_tol_grad=2.e-9)
a = x2c_magnetic_response.analyze(state, atoms=[0])
print(a["A_model"][0], a["A_iso"][0])
print(a["A_orb_1e"][0], a["A_orb_2e"][0])
print(a["A_orb_negative"][0], a["reciprocity_error"])
```

The tensor axes are site, electron spin and nuclear moment. All `A_`
values use MHz. `g_factors` and `magnetization` follow `state.hfc`.
The three identities below hold without symmetrization.

$$
 A_{\rm model}=A_{\rm spin}+A_{\rm orb},\qquad
 A_{\rm orb}=A_{\rm orb,1e}+A_{\rm orb,2e}
            =A_{\rm orb,positive}+A_{\rm orb,negative}.
$$

`A_orb_positive` solves a separate response with only the electronic
virtuals of the same converged Fock matrix. `A_orb_negative` measures
the **change** on adding the negative-energy virtuals, including their
coupling to the electronic virtuals. Adding this correction to
`A_model` again would double count it. `two_electron=False` switches
off the spin derivative of the Coulomb interaction only. The scalar
two-electron terms in SCF and the orbital Hessian remain active.

Use a positive-spin UHF state. This collinear model retains terms linear
in spin, with the two spin signs of a single quantization axis. It omits
two-spin terms, higher orders of spin–orbit coupling, Gaunt, Breit,
electron correlation and external magnetic-field gauge corrections.
The result is a response about the specified stationary determinant.
Do not infer a unique Cartesian orientation for an orbitally degenerate
radical. The solver rejects a singular scaled response.

## Magnetic perturbations

We use the spin and nuclear-orbital conventions of
[Sandhoefer, Kossmann and Neese, JCP 138, 104102 (2013), Table I and Appendix B](https://doi.org/10.1063/1.4792362).
See [our operator audit](M6_MAGNETIC_PC_SANDHOEFER.md) and
[DKH perturbation convention](M6_DKH_HFC.md#orbital-response).
Here the full molecular response of the scalar RKB problem takes the
place of a truncated expansion in DKH order.

Write the imaginary Hermitian perturbations as $iH$ with real skew
$H$. In raw AO and AO-gradient units, the large–small nuclear block is
$2c\,{\rm Im}(M_N)$ with $M_N=-i(F_u\partial_v-F_v\partial_u)/2$
in cyclic order. Its small–large partner is the negative transpose
of this real block. The direct spin term is identical to `state.hfc`.
For spin sign $s_\sigma=+1,-1$ the one-body source has the small–small block

$$
 (H^\sigma_{\rm so,1})_{ij}=2s_\sigma
 \int V(\nabla\chi_i\times\nabla\chi_j)\,d^3r .
$$

A uniform electric field adds
$2s_\sigma F\times\langle\nabla\chi_i|\chi_j\rangle$ after integration
by parts. The origin constant vanishes. The common hyperfine scale
$P_N/(2S)$ is applied once to both response and spin terms.

### Spin derivative of the Coulomb energy

From the [Pauli product, Eqs. 30–31](https://arxiv.org/pdf/2103.03416#page=9)
take the cross product on the first electron. The second pair $B$
is either the ordinary density product $L$ or the dot product of two
gradients $Q$. Set $T^B_{ij,kl}=(\nabla\chi_i\times\nabla\chi_j|B_{kl})$.
This vector is skew in $i,j$ and symmetric in $k,l$.
The contribution from placing the cross product on electron two
is identical after interchange. With $S$ now labeling the small
component, the corresponding first-order energy is

$$
 2i\sum_{\sigma B}\! s_\sigma T^B_{ij,kl}
 \left(D^\sigma_{SS,ji}D^{\rm tot}_{BB,lk}
       -D^\sigma_{SB,jk}D^\sigma_{BS,li}\right).
$$

Repeated spatial indices are summed. Differentiate at the real
reference. For each $B$ add $2s_\sigma T^B_{ij,kl}D^{\rm tot}_{BB,lk}$
to the small–small block. Form
$R_{jk}=T^B_{ij,kl}D^\sigma_{SB,il}$ and add $2s_\sigma R$ to the
$SB$ block and $-2s_\sigma R^T$ to $BS$, including when $B=S$.
The implementation streams whole first-index AO shells. For the
small–small pair the libcint Pauli indices are ordered second electron,
first electron. The independent energy check uses the reverse vector
assignment with the electron indices interchanged.

## Stationary response

In each spin block let $O,V$ be the occupied and virtual matrices,
including the negative branch in $V$. For amplitudes $x$, the imaginary
density is $iD_x=i[VxO^T-Ox^TV^T]$. Its Coulomb contraction vanishes.
The two spin problems separate. For a source $g=V^THO$ solve

$$
 (\epsilon_a-\epsilon_i)x_{ai} -
 (V^TK[D_x]O)_{ai}=-g_{ai}.
$$

The projected exchange uses strict triangular pairs in each diagonal
block, $(ik|jl)-(il|jk)$, and all $n^2$ mixed pairs. Both orders of
the mixed derivative are evaluated as $2g_{\rm so}^T x_N$ and
$2x_{\rm so}^T g_N$. `reciprocity_error` reports the maximum absolute
difference before isotope scaling for each spin and each virtual space.
`response_residual` is the largest column residual divided by the
larger of one and the source norm. `scaled_rcond` monitors the
eigenvalue separation from zero after gap scaling. The matrix is
indefinite. No absolute value or level shift replaces its signed pivots.

The dense equations scale with $N_\sigma(2n-N_\sigma)$ for $n$ spatial
AOs. Host libcint supplies the spatial tensors. On CUDA the contractions,
Hessian, signed solve and projection remain on the device. The final
site records are NumPy arrays. `workspace_mb` includes the resident
scalar integrals, temporary shell slabs and response workspace.

## Independent controls

[The reference driver](../benchmarks/x2c_magnetic_response.py) solves
complex, generalized RKB SCF equations in the nuclear-orbital field.
It uses `int1e_prinvxp` directly, an explicit four-index Coulomb tensor,
the spin part of `int1e_spnucsp` and both placements of the vector
in the expectation of the two-electron energy. The result differentiates
the spin energy after reoptimization. Production differentiates the
Fock matrix and solves for the orbital response. The reference also uses
`int1e_sprsp` in a uniform field, independently of the integration by
parts in the source.

At $c=12$, 7 cases × 3 directions × 4 displacements gave 84 complex
SCFs per backend comparison. The reference SCFs run on CPU in both
comparisons. The direct solves run on CPU and on A100. Tests cover
HeH₂⁺, its one-electron counterpart HeH₂³⁺, CH₂ and NH, doublets and
triplets, Gaussian and point nuclei, Cartesian AOs and two choices of
external electric field. The maximum errors in $A/(P_N/(2S))$ in
bohr⁻³ were as follows.

| Check | CPU | A100 |
|---|---:|---:|
| Central step 0.004 | 7.90e−6 | 7.90e−6 |
| Central step 0.002 | 1.98e−6 | 1.98e−6 |
| Richardson, one-electron part | 1.04e−9 | 1.04e−9 |
| Richardson, Coulomb derivative | 4.39e−10 | 4.39e−10 |

For one electron the two-electron energy cancels. A second
[test](../tests/test_x2c_magnetic_response.py) uses $c=7$ and sums
the free one-electron molecular Dirac eigenstates with signed
denominators. This also tests cancellation of the Hartree–Fock
self-interaction in the coupled equations. A random skew density tests
the entire response matrix against the four-index exchange contraction.

### Physical light speed and rotations

The table gives one third of the trace at the heavy nucleus divided
by $P_N$ in bohr⁻³, with $2S=1$. We used uncontracted cc-pVDZ-DK,
finite nuclei and $c=137.0359895$. The two rows for the virtual-space
partition together give the same orbital term as the two rows for the
source partition.

| Contribution | NH₂ | PH₂ |
|---|---:|---:|
| Spin | 1.256996333 | 1.680150959 |
| Orbital, one-electron source | 0.002912659 | −0.004541991 |
| Orbital, two-electron source | −0.001504494 | −0.001442079 |
| Orbital, positive space | 0.000721305 | −0.013426712 |
| Orbital, change from negative space | 0.000686860 | 0.007442642 |
| Total | 1.258404498 | 1.674166889 |

For each molecule the calculations used the original geometry and a
proper rotation with all three axes mixed. Over every nucleus, comparing
the unrotated CPU tensor against both backends after transforming to
the original frame gave maximum differences below 9.9e−12 bohr⁻³ in
the total and 6.3e−15 bohr⁻³ in each of the two orbital sources.
Reciprocity errors were below 2.45e−15 in unscaled units. These checks
test the response of the stated Hamiltonian. They give no estimate
of the terms absent from the spin expansion.

```sh
python -m benchmarks.x2c_magnetic_response
python -m benchmarks.x2c_magnetic_response --gpu
for label in nh2 ph2
do
  for device in "" "--gpu"
  do
    python -m benchmarks.x2c_magnetic_response --label "$label" $device
    python -m benchmarks.x2c_magnetic_response --label "$label" $device --rotated
  done
done
python -m pytest -q tests/test_x2c_magnetic_response*.py
```
