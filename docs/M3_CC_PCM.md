# Canonical CCSD free energies, densities and gradients in solution

[cc_pcm](../electrolites/cc_pcm.py) solves five equilibrium models with
a real RHF or UHF reference in PCM or SMD. Every choice has an analytic
nuclear gradient and relaxed solute dipole. The same reference can be
reused for several choices.

```python
from pyscf import gto, scf
from electrolites import cc_pcm

m = gto.M(atom='N 0 0 0; H 0 .802 .614; H .1 -.803 .617', spin=1,
          basis='def2-svp', verbose=0)
mf = scf.UHF(m).PCM()
mf.with_solvent.set(method='C-PCM', eps=78.3553, lebedev_order=11,
                    surface_discretization_method='ISWIG')
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=200)
model = cc_pcm.CCSD(mf, frozen=1, device='cpu')
for scheme in cc_pcm.SCHEMES:
    r = model.kernel(scheme, gradient=True)
    print(scheme, r.e_tot, r.e_field, r.dipole, r.gradient)
```

Use `cc_pcm.kernel(mf, 'ptes-half', frozen=1, density=True)` for a single
density calculation. The model name is required, case insensitive.
`frozen` counts the lowest doubly occupied pairs. Set it to zero for all
electrons. The SCF reference determines the solvent model, dielectric,
surface and backend of the field derivatives. Changing the reference
requires constructing a new model. The example uses the PySCF cavity.
The ORCA benchmark below reconstructs a different surface.

| Argument | Reaction field in the right equations | ORCA 7.0.0 `CPCMccm` |
|---|---|---|
| `pte` | HF | 0 |
| `pte(s)` | HF, with an additional singles energy and modified adjoint | 1 |
| `ptes-half` | HF plus half the singles field | 2 and native default |
| `ptes` | HF plus the full singles field in Caricato (2011) | No matching setting among 0–2 |
| `pted` | HF plus the field of the full correlated density at fixed orbitals | No matching setting among 0–2 |

`e_ref` includes the HF reaction energy and any SMD non-electrostatic
term. `e_tot = e_ref + e_corr` in hartree. `e_field` is the explicit
correction **already included** in `e_corr` at these amplitudes. The
total solvent shift also involves orbital and amplitude changes.
`residual` reports the largest checked residual of the amplitude and
requested adjoint solves, mixing absolute component maxima and relative
linear-solver norms. It is a convergence diagnostic.

`density=True` supplies symmetric spin-block AO arrays
`dm_unrelaxed` and `dm` in alpha, beta order. Both include the reference.
The former uses the stationary CC adjoint at fixed orbitals. The latter
includes the occupied-virtual and core response of the reference. Their
overlap traces count the electrons of each spin. `dipole` is minus the
derivative with respect to a uniform field acting on the **solute**
(e bohr, including nuclei, origin zero). It excludes the moment of the
apparent surface charges. `gradient=True` computes these quantities
and `gradient`, the free energy derivative in Eh/bohr with one row per
atom. All result arrays are NumPy arrays.

## Stationary functional

Let $D_0$ be the HF density. Use the symmetrized linear PCM map $B$,
so that the total polarization free energy for a fixed geometry obeys

$$
G[D_0+x]=G[D_0]+V[D_0]\cdot x+\tfrac12 x\cdot B[x].
$$

A dot contracts the symmetric spin-summed densities and operators in
one basis. The SCF Fock matrix $F_0$ includes $V[D_0]$. Write
$L_0$ for the ordinary normal-ordered CCSD Lagrangian in that field,
$d=\partial L_0/\partial F_0$ for its correlated one-body coefficient
at fixed orbitals, and $s$ for the symmetric part of the occupied to
virtual singles matrix. Thus $d=s$ at $\Lambda=0$. All three
correlation densities here exclude $D_0$.

For the first four rows of the table the extra functional is

$$
L-L_0=a\,B[s]\cdot d + (\tfrac12 b-a)B[s]\cdot s,
\qquad
(a,b)=(0,0),(0,1),(\tfrac12,1),(1,1).
$$

Varying $\Lambda$ introduces $a B[s]$ in the transformed Hamiltonian.
With this operator held fixed, the remaining explicit derivative with
respect to $s$ is $q=a B[d]+(b-2a)B[s]$. Its occupied-virtual block
enters the singles adjoint. Both the forward and transpose actions
include the field derivative when $a$ is nonzero. At converged right
amplitudes the added projected energy is $b\,s\cdot B[s]/2$.

The feedback conventions follow [Caricato, JCP 135, 074113 (2011)](https://doi.org/10.1063/1.3624373),
[author copy, pp. 3–5](https://kuscholarworks.ku.edu/bitstreams/87e82e23-6225-443b-bdf8-e12b10898057/download#page=4),
Eqs. (11)–(19) and (20)–(27), and the
[ORCA 7 manual, section 2.14.2.6](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html),
Eqs. (2.105)–(2.108). In the paper the two cross terms of Eq. (8)
are retained. The manual writes a single mixed product with coefficient
one half. Both give the same explicit energy at the **same** $T$.
They generally solve for different $T$ and different $\Lambda$.
The measurements below support the manual's convention in ORCA 7.0.0.
This difference in definitions is reproducible without inferring an
implementation fault.

For PTED, Eqs. (1)–(8) give $L-L_0=d\cdot B[d]/2$.
Both the right and adjoint equations now involve $F_0+B[d]$.
One block iteration takes a Newton step for $T$, updates $\Lambda$
with the same field, and then rebuilds $d$. The stopping test checks
**both** equations in the rebuilt field. Adding the field to the
projected Hamiltonian introduces $s\cdot B[d]$ and requires subtracting
$d\cdot B[d]/2$ to prevent double counting. The HF orbitals remain the
reference throughout. In particular, using the relaxed derivative
density to iterate the field would define another model.

## Orbital response and analytic derivatives

The real PCM kernel is built in lower-triangular AO pairs by applying
the field response to symmetric test densities in batches. The
off-diagonal multiplicity appears once when applying this kernel.
A symmetry check precedes use. The spin-conserving orbital Hessian
includes the change in both halves of the symmetric HF density.
The source contains the induced field $B[d]$, the explicit orbital
derivatives $a[B[s],d]+[q,s]$ and terms from constraints that keep
frozen and active occupied orbitals separate. PTED uses $[B[d],d]$
for the explicit orbital term.

Let $p$ denote the correlation part of the relaxed density. At fixed AO
densities the explicit continuum derivative is the derivative of

$$
G[D_0] + V[D_0]\cdot p
+ B[s]\cdot\{a d+(\tfrac12 b-a)s\}.
$$

For PTED replace the last term by $d\cdot B[d]/2$.
The mixed field derivative follows by polarization of the analytic
gradient of the quadratic function $G$. The four evaluations at
$D_0\pm s\pm z$, with $z=a d+(\tfrac12 b-a)s$, use coefficients
$(+1,-1,-1,+1)/4$ in $(++,+-,-+,--)$ order. This identity introduces no
finite displacement. Density-independent SMD terms cancel in this
combination and enter once through the first term. The rest of the
derivative contracts the core, overlap, two-electron and nuclear
derivatives, including the constraints in the energy-weighted density.

## Controlled comparisons

The [benchmark](../benchmarks/cc_pcm.py) and
[compact observations](../benchmarks/data/cc_pcm.json) use
the [reconstructed ORCA cavity](M3_SOLVENT_CORR.md) for H₂O and NH₂
with def2-SVP, exact integrals, $\epsilon=78.3553$ and either zero or
one frozen pair. The 100 inputs comprise 40 ordinary jobs with and
without unrelaxed density requests (including vacuum and the default),
12 tighter unrelaxed jobs and 48 displacements in geometry or electric
field. `CPCMccm 2` and the default produce identical archived energy
records in all four cases.

| Scheme | H₂O, all electrons, Eh | NH₂, one frozen pair, Eh |
|---|---:|---:|
| PTE | −76.180410446381 | −55.686555119377 |
| PTE(S) | −76.180413584313 | −55.686556982288 |
| PTES, half field | −76.180418225907 | −55.686560385562 |
| PTES, full field | −76.180423078447 | −55.686563983085 |
| PTED | −76.180430263532 | −55.686570670337 |
| ORCA setting 2, tight | −76.180418226286 | −55.686560385604 |

The full-field PTES differs from the tight native setting 2 by
−4.852 and −3.597 µEh in these examples. The three corresponding
models agree in total energy to 3.93e−10 Eh over all twelve tight
jobs. Comparing against `orca_2json` after AO reordering gives maximum
absolute spin-density-block differences below 4.70e−9. The printed
unrelaxed solute dipoles agree within 2.19e−9 e bohr. Converging the
reference orbital gradient more tightly matters here, especially for
NH₂. A relaxed dipole cannot be compared directly to the native
unrelaxed property printout.

For the two cases in the table we compared one geometry and one field
direction by fourth-order differences at ±0.002 and ±0.004 in atomic
units. The largest differences from native energy derivatives are
2.15e−7 Eh/bohr and 1.52e−7 e bohr. Subtracting the PTE result at
each geometry or field reduces the maximum differences to 2.6e−10
in the same units. The larger common offset is already present with
no singles feedback. Its source remains unresolved. Differentiating
our own energies in the reconstructed cavity for **all five** models
gives maxima of 1.04e−8 Eh/bohr and 8.03e−9 e bohr.

Independent tests compare PTED for HeH⁺ with a variational FCI ground
state iterated in the total field in C-PCM and IEF-PCM. The free energy,
both density matrices and the nuclear derivative agree within 2e−10 Eh,
2e−8 and 2e−8 Eh/bohr. Other tests include a vacuum CCSD gradient, the
fixed-field PySCF CCSD density, SMD derivatives and random one-body
operators.

All 20 matched-reference CPU and A100 calculations agree within 1.0e−13 Eh,
1.09e−13 in the AO matrices and 5.42e−14 Eh/bohr in the gradients.
Starting separately from PySCF and GPU4PySCF on LiH, NH₂ and H₂O
(6-31G, one frozen pair, ISWIG order 11, 15 comparisons) gives differences
below 1.48e−10 Eh and 1.07e−8 Eh/bohr.

## Reproduction and limits

```bash
python -m pytest -q -rs tests/test_cc_pcm.py
python -m benchmarks.cc_pcm
python -m benchmarks.cc_pcm --gpu
python -m benchmarks.cc_pcm --finite h2o --gpu
python -m benchmarks.cc_pcm --finite nh2 --gpu
work=$(mktemp -d "$SCRATCH/ccpcm.XXXXXXXX")
python -m benchmarks.cc_pcm --write "$work"
for d in "$work"/*/; do
  (cd "$d" && "$ORCA_PATH/orca" case.inp > case.out &&
   if [ -f case.json.conf ]; then "$ORCA_PATH/orca_2json" case.gbw -json; fi) || exit 1
done
python -m benchmarks.cc_pcm --read "$work" --save "$work/check.json"
cmp "$work/check.json" benchmarks/data/cc_pcm.json
```

The comparison prints full-field PTES against native setting 2 as a
diagnostic. Only the first three matching models enter its pass criteria.
The raw files stay in scratch. The archive uses ORCA 7.0.0.

The reference must be a converged, conventional molecular HF with
integer occupations, complete real canonical orbitals and an unfrozen
PCM or SMD field. There is no density fitting, local approximation,
post-HF reference, nonequilibrium polarization or excited-state
coupling here. Gradients assume the standard molecular Hamiltonian.
The method targets small systems. It inherits the in-memory spin-orbital
storage and memory check of [cc_magnetic](M6_CC_MAGNETIC.md).
The GPU path runs the residuals, adjoints, contractions and linear
response with CuPy. PySCF provides the initial CC guess, exact integrals
and their derivatives on the host. `device='gpu'` on a CPU reference
keeps the surface setup and its explicit derivatives on the CPU.
A GPU4PySCF reference also moves these field operations to the GPU.
