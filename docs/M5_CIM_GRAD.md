# Analytic CIM-MP2 derivatives

The response differentiates the [cluster energy used here](M5_CIM.md).
It applies to canonical MP2 and [UMP2](M5_UCIM.md) clusters on real,
converged, molecular RHF or UHF determinants, with either conventional
HF or a fully density-fitted HF.
Both `integrals='ri'` and `integrals='exact'` are available independently
of the HF choice. For the weighted CC response see
[CIM-CCSD and CCSD(T) analytic derivatives](M5_CIM_CC_GRAD.md).

```python
from pyscf import gto, scf
from electrolites.cim import CIM

mol = gto.M(atom='O 0 0 0; H 0 .76 .6; H 0 -.81 .57; He .6 2.49 .1',
            basis='6-31g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
model = CIM(mf, doi_threshold=.013, virtual_threshold=.03,
            distant='dipole', auxbasis='cc-pvdz-ri')
r = model.response()
print(r.result.e_tot, r.diagnostics)
print(r.gradient())                      # Eh/bohr, including the HF gradient
print(r.make_rdm1())                     # relaxed AO density including HF
print(r.make_rdm1(with_mf=False))        # correlation change
print(r.dip_moment())                    # total dipole in Debye
print(r.dip_moment(origin=[1, 0, 0], unit='AU'))  # origin in bohr
```

`model.nuc_grad_method().kernel(atmlst=[3, 1])`, `model.make_rdm1()` and
`model.dip_moment()` rebuild a response on each call. To reuse the
orbital solve and integral densities, keep the response object instead.
Rebuild it after changing the geometry, mean field or CIM settings.
`r.density` is the correlation change. The relaxed density is the
derivative of the energy with respect to a real symmetric one-body
operator at fixed AO functions. The dipole includes the nuclear term.
Moving an origin by $d$ changes the total dipole by $-Q_\mathrm{mol}d$.

## What moves and what stays fixed

* Occupied and virtual orbitals move, including the separation of the
  frozen core from the active occupied space. Active LMOs follow the same
  stationary Boys solution. Projected atomic orbitals (PAOs), their metric,
  quasi-canonical Fock blocks, fitting functions and all integral centers move.
* For a derivative, fix cluster membership and central labels, retained
  AO atoms, auxiliary atoms, virtual atoms, retained PAO columns, exact
  integral pivots and the list and multiplicities of distant pairs. The
  DOI grid determines discrete choices only. No smooth approximation to
  a step function is introduced.
* `diagnostics["cut_margins"]` reports the nearest tested cut in its own
  units. An exact tie at a tested threshold raises an error. Even with
  nonzero margins, check that the occupied solution, pivots and ranks
  stay on the same branch between geometries. There is no derivative
  claim through a crossing. Explicit `c_lmo` on a truncated graph must
  be stationary Boys orbitals. On a complete graph the total is invariant
  within the active space and no localization equation is needed.
* The default Jacobi localizer tests the gain, quadratic in the residual.
  The response may apply small Newton corrections in the same Boys well on
  a private copy. A step norm above $10^{-5}$, a changed discrete domain
  or an energy replay error above $2\times10^{-8}$ Eh stops the calculation.
  User frames are never polished. For the example, one correction reduces
  the maximum stationary residual from $1.11\times10^{-8}$ to
  $2.50\times10^{-16}$, changing the parent energy by about
  $1.7\times10^{-13}$ Eh in a distance-domain check. The original energy
  and its selections remain accessible as `r.result` and on `model`.
* Real all-electron HF in vacuum, a full-rank SCF basis, an occupied–virtual
  gap, a resolved frozen boundary, and nonsingular fitting metrics are
  required. Tighten SCF for fields and forces. ECP, X2C, mixed DF-J/exact-K,
  embedded Hamiltonians, numerical gradients and nuclear gradients in a
  finite field are outside this implementation. The SCF and localization
  adjoints check their residuals. A localization null mode with appreciable
  source is rejected. Isolated stationary saddles remain branch derivatives.

## Projected amplitude adjoint

[LSQC 2022, pp. 4–5, Eqs. 1.6–1.13](https://itcc.nju.edu.cn/lsqc/LSQC_English.pdf#page=10)
gives the occupied-orbital partition and quasi-canonical transformations.
[Ni et al., author manuscript, pp. 5 and 8, Eqs. 1–5](https://arxiv.org/pdf/2008.02057#page=5)
specifies the average over distant-pair occurrences. The following is a
derivation for our energy code. It requires no assumptions about the
unavailable historical Guo thresholds or the internals of ORCA.

In one cluster let $K_{ijab}=(ia|jb)$ in the quasi-canonical frame,
$P K=K_{jiab}$ and $U$ rotate the occupied indices back to the local
orbitals. The mask $w_{ij}$ has unit central rows. For a non-neighbor
pair present in an environment put $m/M$ at **both** ordered positions,
where $m$ identical central domains were merged and $M$ counts all original
occurrences. No other entry contributes. Define a self-adjoint map
$A(X)=U^T[w\odot(UXU^T)]U$ for each virtual pair. Masking in the
quasi-canonical basis would change the energy.

The amplitude equation and energy are

$$
 \mathcal D T=H(K),\qquad
 \mathcal D=F_{o1}+F_{o2}-F_{v1}-F_{v2},\qquad
 E=\langle T,A(G(K))\rangle .
$$

Each Fock block acts on just its own tensor index. For RHF,
$H=I,\ G=2I-P$. At the evaluation point $\mathcal D$ is diagonal.
For a moving frame keep **all** its matrix elements in the derivative.
Set $\mathcal D^T\lambda=A(G(K))$. Then

$$
 dE=\langle H^T\lambda+G^T A(T),dK\rangle
      -\langle\lambda,(d\mathcal D)T\rangle .
$$

Differentiating only the diagonal denominators would miss the rotation
of the central projector. This equation retains that response by transporting the
quasi-canonical frame with constant rotation from the moving LMOs.
Virtual PAOs are generated from $C_v C_v^T S$ on the selected columns,
with the reference span coefficients held fixed and a first-order
metric orthonormalization $dV=dV_\mathrm{raw}-V\,d(V_\mathrm{raw}^T S
V_\mathrm{raw})/2$. There is no reciprocal splitting between two retained
quasi-canonical orbitals. A closing gap across a frozen boundary is a
different problem and is rejected.

### Integrals and distant pairs

* For RI write $K=X M^{-1}Y^T$ with raw three-center transforms and the
  Coulomb metric on the selected fitting atoms. The metric bar contains
  $-(XM^{-1})^T\bar K(YM^{-1})$. The two three-center bars include the
  actual AO masks. First-center derivatives use the symmetric contributions
  from both AO indices. The auxiliary derivative follows from translation
  invariance of that same integral. The two-center metric moves separately.
* For the exact-ERI option the energy driver uses a pivoted Cholesky
  threshold of $10^{-11}$. In packed AO pairs write $P,U$ for retained
  and discarded rows of the integral matrix $B$ and $L$ for its factor.
  The primal approximation is $B_{:P}B_{PP}^{-1}B_{P:}$. Subtract the
  derivative of the discarded Schur complement from $dB$ on $UU$.
  In pivot order that derivative is $[-C,I]\,dB\,[-C,I]^T$ with
  $C=L_U L_P^{-1}$. Four-center derivatives are streamed by the atom
  owning the first index. The helium-chain rank is 138 of 210 AO pairs.
  A separate regression uses a nonzero discarded complement.
* For an omitted pair let $R$ join the LMO centers,
  $V=d_i^T(I-3\hat R\hat R^T)d_j$, and
  $D(t)=F_{vi}t+t F_{vj}-(F_{ii}+F_{jj})t$ in the two individual
  virtual domains. With $D(t)=V$ the RHF dipole energy is the stationary
  functional $4(\langle t,D(t)\rangle-2\langle t,V\rangle)/|R|^6$,
  counted once per unordered pair. Its derivative includes both centers,
  transition dipoles and both moving virtual spaces.
  [Pinski and Neese, JCP 150, 164102 (2019)](https://doi.org/10.1063/1.5086544),
  Eqs. 13–14 give the rectangular dipole-pair functional and Eqs. 80–85
  discuss Boys zero modes. Those pieces are used within the CIM graph.

### Backend and storage

A PySCF reference selects NumPy. GPU4PySCF selects CuPy for cluster
doubles, projected right-hand sides and multipliers, Fock and integral
density contractions, RI solves, Schur corrections, batched dipole pairs
and integral derivative contractions. PySCF/libcint supplies primitive integrals. The initial
exact pivoted Cholesky, orbital and localization algebra, HF adjoint and
HF gradient use the host. Returned arrays are NumPy arrays. No device
fallback or multiple-worker response is used.

This is a dense reference implementation. It retains all packed three-center
integrals and their densities or a packed four-center density for exact
ERIs, the dense Boys rotation Hessian on truncated graphs and one cluster
spin block of doubles at a time. Memory checks precede the large arrays.
The response can require more memory than the streaming energy kernel.

The dipole source groups LMOs by virtual rank and batches distinct
partners of each first orbital. Only one slab of pair amplitudes is live.
For each endpoint accumulate four adjoints, on the center, occupied Fock
element, three transition dipoles and virtual Fock matrix. The tensor
$T=V/D$ contributes $cTT^T$ and $cT^T T$ to the two virtual Fock blocks,
$-c\|T\|^2$ to each occupied diagonal and $-2cT$ to the dipole interaction
matrix. Here $c$ includes the spin factor and $|R|^{-6}$. Both $c$ and
the angular projector contribute to the center adjoints. The resulting
reverse node stores one set of orbital sources per LMO. See
`tail_pairs`, `tail_blocks` and `largest_tail_batch` in `r.diagnostics`
for nonempty tails.

```sh
python -m pytest -q tests/test_cim_tail.py
python -m benchmarks.cim_grad_tail --gpu
```

The independent test uses a Kronecker-sum solve with repeated virtual
energies, perturbing the four sources separately, including off-diagonal
virtual Fock entries. A synthetic 48-orbital check with ranks 12 and 13
and 1,128 pairs requires 93 slabs, at most 24 partners at once. The
literal scalar tape peaked at 65,004,724 traced host bytes and the batched
NumPy version at 354,905. The measurement uses `tracemalloc` on the
isolated dipole calculation and excludes device memory. One untraced run
took 0.74 s for the literal host tape, 0.63 s for batched NumPy and
0.19 s for CuPy after warm-up on an A100. These are single-run controls.
Both batched paths agree with the literal tape to $2.85\times10^{-14}$
in energy and $3.56\times10^{-15}$ in every source.

## Independent checks

```sh
python -m pytest -q tests/test_cim_grad.py
python -m benchmarks.cim_grad --gpu --json /scratch/cim_grad.json
```

The [numerical archive](../benchmarks/data/cim_grad_check.json) contains
both spin models, the canonical response check and the dipole memory
control. The benchmark displaces and **reconverges** each HF reference, reconstructs
all domains and runs the ordinary energy kernel. LMO matching uses the
cross-geometry overlap and a maximum-weight assignment. The test checks
the domains, AO/auxiliary atoms, PAO pivots and retained exact integral
pivots for all 60 displaced points. No discrete change was detected.
Steps for geometry, off-diagonal one-body matrix and uniform field are
$2,1\times10^{-4}$ bohr, $4,2\times10^{-5}$ and $2,1\times10^{-5}$ au,
respectively. The field check includes the nuclear dipole. The table gives
maximum absolute differences over the two steps. The GPU column uses the
same converged determinant on an A100.

| System and model | Virtual ranks | Gradient, Eh/bohr | AO derivative | Dipole, au | GPU–host gradient, Eh/bohr |
|---|---|---:|---:|---:|---:|
| He₄, cc-pVDZ, distance 1.95 Å, average, RI | 14,14,16,16 | 9.24e−11 | 2.00e−10 | 8.51e−10 | 1.40e−13 |
| Same, exact | 14,14,16,16 | 9.83e−11 | 1.89e−10 | 9.03e−10 | 4.08e−14 |
| H₂O–He, 6-31G, DOI .013, dipole, RI | 9,4 | 2.91e−9 | 8.35e−9 | 3.49e−8 | 3.72e−15 |
| Same, exact | 9,4 | 2.90e−9 | 8.78e−9 | 3.54e−8 | 4.11e−15 |
| H₂O–He, DF-HF, distance 1.95 Å, dipole, RI | 9,4 | 2.52e−9 | 1.06e−8 | 1.99e−8 | 2.10e−14 |

The largest GPU–host density element difference was $6.17\times10^{-13}$.
All five use `virtual_threshold=.03`. The RI fitting set is cc-pVDZ-RI.
Other tests cover a nonzero AO cut that removes whole atoms, three distant
pair occurrences including two merged domains, translation and electron
conservation, a changed atom order in `atmlst`, frozen and all-electron
full-domain PySCF MP2 gradient controls, failure and driver reuse.

## Spin-resolved UMP2

```python
from pyscf import gto, scf
from electrolites.ucim import UCIM

mol = gto.M(atom='N 0 0 0; H .03 .81 .63; H 0 -.79 .65; He .2 2.6 .3',
            spin=1, basis='6-31g', verbose=0)
mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=240)
x = UCIM(mf, distance=1.95, virtual_threshold=.03, distant='dipole',
         dipole_min_distance=.55, auxbasis='cc-pvdz-ri')
r = x.response()
alpha, beta = r.make_rdm1()
print(r.gradient(), r.dip_moment(unit='AU'))
```

This differentiates the [UCIM spin graph](M5_UCIM.md), including distinct
spin spaces, frozen counts, central rows, virtual atoms, explicit `domains`
and the `dipole_min_distance` guard. The active space on each spin follows
its own Boys conditions. One coupled UHF orbital adjoint includes both
density responses. The returned AO matrices trace separately to $N_\alpha$
and $N_\beta$ with the AO overlap. Charge fields couple to their sum,
opposite fields to their difference. The HF gradient uses a private copy
of the same semicanonical spin orbitals used for the energy. This is needed
even for a complete domain when the input occupied and virtual blocks have
been rotated.

Apply the amplitude adjoint above to the following three blocks. Use the
two distinct spin rotations on the left and right of $A$ for unlike spins.

| Block | $H$ and $G$ | Mask passed to $A$ |
|---|---|---|
| $\alpha\alpha$ | $I-P$ | $w_{\alpha\alpha}/4$ |
| $\beta\beta$ | $I-P$ | $w_{\beta\beta}/4$ |
| $\alpha\beta$ | $I$ | $(w_{\alpha\beta}+w_{\beta\alpha}^{T})/2$ |

Each omitted unordered spin pair contributes one copy of the stationary
dipole functional, recovering the factor of four when the two spin
spaces coincide. A spin block with no allowed doubles contributes zero.
A zero-correlation graph without a tail still returns the complete HF
gradient and density. Tests include a fully polarized H₃ quartet, H₂⁺
with a nonzero nuclear gradient, reversed spin labels and an explicit
domain graph, unequal freezing on a fitted UHF determinant, and both
RHF limits of the distant-pair models. GPU4PySCF can construct a native
UHF for H₂⁺ directly. In the tested installation the PySCF `HF1e` class
cannot itself be converted with `to_gpu()`.

### Independent UHF results

```sh
python -m pytest -q tests/test_ucim_grad.py
python -m benchmarks.cim_grad --unrestricted --gpu --json /scratch/ucim_grad.json
python -m benchmarks.cim_grad --canonical
```

Six 6-31G systems and settings give 96 reconverged points. Both signs
of both steps retained the matched occupied domains, virtual and fitting
atoms, AO masks, PAO pivots and exact integral pivots. The extra perturbation
is $+h y$ for alpha and $-h y$ for beta at $h=4\times10^{-5}$ and
$2\times10^{-5}$ au. The non-diagonal AO probes are independent in each
spin. The chain uses a 1.95 Å radius and `virtual_threshold=.075`, including
an environment with four virtuals for each spin next to domains with four
alpha and five beta virtuals. NH₂–He uses the settings above and has
virtual ranks (9,10) and (4,4). The fitted chain freezes one alpha and
zero beta orbitals. H₃ has only alpha electrons.

| Model | Geometry, Eh/bohr | AO probe | Charge dipole, au | Spin field, au |
|---|---:|---:|---:|---:|
| He–H–He–He, RI, average | 4.56e−11 | 3.18e−10 | 1.17e−9 | 3.73e−10 |
| Same, exact | 4.24e−11 | 3.32e−10 | 1.03e−9 | 3.55e−10 |
| NH₂–He, RI, dipole | 1.55e−9 | 6.25e−9 | 1.15e−9 | 1.67e−9 |
| Same, exact | 1.55e−9 | 6.70e−9 | 1.21e−9 | 1.76e−9 |
| DF chain, RI, average | 1.48e−9 | 3.32e−10 | 1.78e−8 | 6.33e−9 |
| H₃ quartet, exact, dipole | 9.41e−12 | 3.90e−11 | 1.94e−11 | 2.28e−11 |

Maximum A100 versus host discrepancies on the same determinant were
$9.41\times10^{-13}$ Eh/bohr and $3.15\times10^{-11}$ in the AO densities.
Separately converged native GPU4PySCF and PySCF UHF determinants for
the chain, H₂⁺ and NH₂–He (both integral models, 1.95 Å dipole domains,
`virtual_threshold=.075`) agreed to $4.71\times10^{-8}$ Eh/bohr and
$1.57\times10^{-7}$ in density elements. The largest GPU SCF off-diagonal
residual in these runs was $3.55\times10^{-8}$.

### Full-domain UMP2 response tolerance

The `--canonical` command above uses the same NH₂–He geometry with a
100 Å radius, exact integrals and one frozen core per spin. It independently
reconverges PySCF UMP2 energies on nitrogen $x$ displacements. The CIM
result is $3.1216348445\times10^{-5}$ Eh/bohr. The PySCF energy differences
give $3.12156789$, $3.12163273$, $3.12160608$ in units of $10^{-5}$ Eh/bohr
at $4,2,1\times10^{-4}$ bohr, respectively.

The default PySCF 2.13.0 analytical UMP2 gradient differs by about
$10^{-6}$ Eh/bohr for this control. The benchmark records the scaled
UCPHF residual $||x+A(x)-b||_\infty$ in `lib.krylov`, used by
`pyscf.grad.ump2._response_dm1` through `scf.ucphf.solve`.
Only in this comparison, rerun that same response with stricter cutoffs
or solve the matrix assembled from the action on unit vectors. The
integrals, orbitals and PySCF gradient expressions are unchanged.

| PySCF response solve | Largest linear residual | Largest gradient difference, Eh/bohr |
|---|---:|---:|
| Default, `lindep=1e-13` | 1.34e−6 | 1.05e−6 |
| `lindep=1e-17`, `tol=1e-12` | 1.10e−7 | 4.32e−8 |
| `lindep=1e-22`, `tol=1e-12` | 1.16e−9 | 6.99e−10 |
| Dense solve | 2.50e−17 | 4.72e−14 |

This isolates the numerical stopping criterion in this case. The
production response does not modify PySCF or use the diagnostic dense
solve.

## ORCA 7.0.0 ENGRAD dispatch

[ORCA 7 §3.12.9](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html#cluster-in-molecules-cim)
describes CIM energies. For the tested **RI-MP2** inputs, adding only
`ENGRAD` changes the observed behavior on a split domain. All 36 jobs
in the [archive](../benchmarks/data/cim_grad_orca7.json) terminated
normally. The following controls use He₂ at 2.50 Å and the two-water
`ice2` geometry from [the energy benchmark](../benchmarks/cim.py), cc-pVDZ
and cc-pVDZ/C, `VeryTightSCF NoSym NoAutoStart`. All derivatives are on
the last atom along $z$, in Eh/bohr. $E_\mathrm{SP}-E_\mathrm{ENGRAD}$
uses the printed final energies, in Eh. For the single points, central
differences at $h=.004,.002$ bohr are extrapolated as $(4D_{.002}-D_{.004})/3$.

| Molecule | `CIMTHRESH` | Single-point subsystems | Energy shift | `.engrad` | SP difference .004 | SP difference .002 | Extrapolated SP |
|---|---|---:|---:|---:|---:|---:|---:|
| He₂ | CIM off | — | 0 | −.000434635323 | −.000434643875 | −.000434637500 | −.000434635375 |
| He₂ | 2.51 | 1 | 0 | −.000434635323 | −.000434643875 | −.000434637500 | −.000434635375 |
| He₂ | 2.49 | 2 | +.000000500172 | −.000434635323 | −.000407379375 | −.000407373500 | −.000407371542 |
| H₂O dimer | CIM off | — | 0 | −.003869166341 | −.003869075250 | −.003869205749 | −.003869249248 |
| H₂O dimer | default | 1 | 0 | −.003869166341 | −.003869075250 | −.003869205749 | −.003869249248 |
| H₂O dimer | .001 | 2 | +.021661712376 | −.003869166341 | −.003885392751 | −.003885137751 | −.003885052751 |

Each single-point subsystem count is unchanged at both signs and both
steps. All six `ENGRAD` outputs report `RI-MP2 ENERGY+GRADIENT` and omit
the CIM subsystem table. Within each molecule all three `.engrad` **entire
gradient arrays and total energies are identical** at printed precision.
On split domains, the extrapolated single-point derivatives differ from
the reported gradients by $+2.72638\times10^{-5}$ and
$-1.58864\times10^{-5}$ Eh/bohr. The corresponding unsplit controls differ
by $-5.20\times10^{-11}$ and $-8.29\times10^{-8}$. This is evidence
consistent with ordinary RI-MP2 dispatch for the tested `ENGRAD` commands.
External outputs cannot establish the internal mechanism or behavior for
other methods and versions.

The full-domain Electrolites He₂ terminal derivative is −.000434635286
Eh/bohr. The full-domain water dimer gives −.00386925 to eight decimal
places. These agree with the **unsplit** single-point differences above.
For split domains the electronic models have different virtual and
environment conventions. The benchmark of the actual Electrolites
derivative is against its own independently reconverged energies.

```sh
python -m benchmarks.cim_grad_orca run /scratch/new_cim_check --orca /path/to/orca
python -m benchmarks.cim_grad_orca collect /scratch/new_cim_check --json /scratch/native.json
```

Use a new directory. The collector checks each input and the consistency
of the gradient-file energy before extracting the finite differences.
