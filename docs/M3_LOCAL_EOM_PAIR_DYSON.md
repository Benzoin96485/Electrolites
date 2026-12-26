# RHF IP/EA Dyson amplitudes in pair coordinates

[Implementation](../electrolites/local_eom_pair_dyson.py) · [Determinant and projection tests](../tests/test_local_eom_pair_dyson.py) · [Device checks](../tests/test_local_eom_pair_dyson_gpu.py) · [Host data](../benchmarks/data/local_eom_pair_dyson.json) · [ORCA 7 controls](../benchmarks/data/local_eom_pair_dyson_orca7.json)

The [pair solver](M3_LOCAL_EOM_PAIR.md) now provides both Dyson
directions of each restricted IP or EA doublet without assembling
canonical doubles. The physical approximation is the fixed-\(T\) bra
of the [reconstructed reference](M3_LOCAL_EOM.md), with a separate and
controllable projection for \(\Lambda\). A single bra serves both sectors
and any number of charged states on that reference.

An optional [external Lambda estimate](M3_LOCAL_EOM_PAIR_RESPONSE.md)
adds a Fock inverse on omitted pairs and the induced response of the
retained amplitudes. The latter can matter even when only strong
Dyson lines are of interest.

## Example

Given a completed restricted DLPNO-CCSD `solver`, first check the
retained and omitted components of the fixed-\(T\) bra equation. Then
check both sides of the charged problem independently.

```python
from electrolites import local_eom_pair as pair, local_eom_pair_dyson as dy

ref = pair.from_dlpno(solver, missing='mp2')
path = dy.refine_lambda(ref, target=1e-6, add=3, max_steps=10)
bra = path.steps[-1]
print(path.converged, bra.projected_residual, bra.full_residual,
      bra.singles_residual)
for sector in ('IP', 'EA'):
    p = pair.Problem(ref, sector)
    roots = p.solve_local(ref.local_space(sector), 2, check_full=True)
    print(roots.energies, roots.full_residual)
    d = dy.orbitals(bra, roots)
    print(d.residue, d.pole_strength)
```

* `dy.solve_lambda(ref)` does one solve in the strong-pair PNOs.
  Pass `space=local_ee_pair.Space(ref.full_space('IP'))` for the
  full active bra or supply another singlet space in the same LMO
  frame. Both APIs keep all active singles. The projected GMRES
  residual must meet `tol`. Failure raises an error. A single solve
  also checks the full residual by default. Set `check_full=False`
  to skip that diagnostic.
* `refine_lambda` streams the external residual after each solve.
  It adds up to `add` virtuals per unordered hole pair using the
  right singular vectors of the residual and its transpose after
  projecting out the retained directions. Omitted pairs can enter.
  The default `coverage=1` uses all candidates above \(10^{-13}\).
  For a smaller fraction, the [EE selector](M3_LOCAL_EE_PAIR.md)
  ranks squared singular values with pair multiplicity per added
  coordinate. A step limit or an exhausted set of directions can
  leave `path.converged` false. The target is an absolute dual
  residual in Eh, with no rigorous conversion to a residue error.
  For optional Fock weighting and reuse of the previous solution,
  see [alternative domain selection](M3_LOCAL_EOM_PAIR_RESPONSE.md).
* For full charged vectors use `p.solve(space, 2, dyson=bra)` and
  read `result.dyson`. The explicit bra records the Lambda space
  and any residual left outside it. The `dyson='fixed_t'` shorthand
  belongs to `local_eom` with globally reconstructed amplitudes.
* The two independent projections have distinct effects. Refining
  Lambda alone leaves charged-bra orbitals and energies unchanged.
  Poor charged states need [their own refinement](M3_LOCAL_EOM_EXTERNAL.md).
  A converged fixed-\(T\) bra still neglects responses of the PNOs,
  screening and weak-pair completion. It cannot turn an approximate
  right reference into a stationary CCSD wavefunction.

## A bra equation at nonstationary \(T\)

Let \(B_\nu = \tau_\nu|0\rangle\) be the columns of the retained
[singlet space](M3_LOCAL_EE_PAIR.md). Its Frobenius packing is an
isometry in spatial amplitudes. The spin determinant metric
\(G=B^TB\) multiplies singles by two and applies \(2I-P_{ab}\) to doubles.
Let \(H'=e^{-T}He^T\), \(E=\langle0|H'|0\rangle\) and
\(b=\langle0|H'B\). Solve

\[
  (\langle0|+\lambda^TB^T)(H'-E)B=0,\quad
  y=G\lambda,\quad (J+D)^Ty=-b^T.
\]

Here \(J\) is the connected EE commutator projected in the retained
space. Since \(H'|0\rangle\) can contain a singles residual
\(Z_{ia}=\langle i^a|H'|0\rangle\), changing from the commutator to
the bra equation adds the projected product

\[
 (DX)_{ijab} = X_{ia}Z_{jb}+Z_{ia}X_{jb}.
\]

The product of any higher retained excitation and a nonzero residual
has rank at least three and drops out. If \(A_{ij}\) is the ordered pair
matrix unpacked from the *dual* \(y\) in frame \(Q_{ij}\), its transpose
action adds \(2\sum_j Q_{ij} A_{ij} Q_{ij}^T Z_j\) to occupied row
\(i\) of the singles, then rotates back to canonical singles. This
term vanishes at a stationary reference. The connected EE transition
density convention uses \(J\) alone and is unchanged.

The solver uses the EE diagonal as a preconditioner, then applies
\(G^{-1}\) to return `bra.lam`. The full dual residual streams each
target pair with the unit virtual frame, including missing pairs.
Off-diagonal blocks contribute twice to the squared norm. The stored
`singles_residual` measures \(\lVert Z\rVert_F\) separately.

## Both Dyson directions

Work in the ground LMO frame with active canonical virtuals. Write
\(t,T\) and \(\ell,L\) for physical ground singles and doubles of the
right and left states. The charged left vector has singles \(x\) and
doubles \(Y\), the right vector \(r,Z'\) respectively. Use the raw
restricted doublet coordinates after lifting each retained pair or
hole. Define \(\Theta L_{ijab}=2L_{ijab}-L_{ijba}\) and \(W=2Z'-PZ'\)
with \(P\) exchanging IP hole labels or EA particle labels. In the
charged-bra contraction, the inverse spin metric of the algebraic
left vector cancels the direct and exchange combination. These
expressions follow by contracting the spin blocks in the
[unrestricted equations](M3_UEOM_DYSON.md). Repeated labels in each
term are summed. Define

\[
  A_{ik}=\sum_{jab} T_{ijab}(\Theta L)_{kjab},\qquad
  V_{ac}=\sum_{ijb} T_{ijab}(\Theta L)_{ijcb}.
\]

For IP the charged-bra \(c\) and ground-bra \(g\) are

\[
\begin{aligned}
 c_i &= x_i, & c_a &= t_{ia}x_i+T_{ijab}Y_{ijb},\\
 g_a &= \ell_{ia}r_i+L_{ijab}W_{ijb}, &
 g_i &= r_i-t_{ia}g_a+\ell_{jb}W_{ijb}-A_{ik}r_k.
\end{aligned}
\]

For EA they are

\[
\begin{aligned}
 c_i &=-t_{ia}x_a-T_{ijab}Y_{jab}, & c_a &= x_a,\\
 g_i &=-\ell_{ia}r_a-L_{ijab}W_{jab}, &
 g_a &= r_a+t_{ia}g_i+\ell_{jb}W_{jab}-V_{ac}r_c.
\end{aligned}
\]

The code contracts \(r\) before combining the two ground doubles.
Occupied indices rotate back to the original active MOs, followed
by insertion of frozen zeros and AO transformation. The returned
rows refer to the alpha member of a doublet. The signed residue is
\(c^Tg\). The pole strength is \(\lVert c\rVert\lVert g\rVert\). An
arbitrary real change of scale of the right root and the reciprocal
scale of its paired left root preserves both quantities.

## Memory and devices

With \(o\) active occupied orbitals, \(v\) virtuals, and pair ranks \(q_{ij}\),
the retained bra has
\(ov+\sum_i q_{ii}(q_{ii}+1)/2+\sum_{i>j}q_{ij}^2\) entries. Restarted
GMRES holds at most 30 search directions plus work vectors. The direct
transpose reuses the [EE strip algorithm](M3_LOCAL_EE_PAIR.md) with its
three-index RI factors. Each Dyson pass requires the reduced Lambda,
\(O(ov^2)\) ground panels and \(O(k(v^2+ov))\) charged temporaries for
`batch=k` roots. The default is eight. There is no global
\(o^2v^2\) ground doubles array. The full Lambda limit still stores a
quadratic number of pair coefficients in \(ov\). An adaptive trajectory
retains the accepted reduced bras for every step.

The optional `mode='projected'` builds EE links, including
\(\sum q_{ij}^4\) particle-ladder terms before any sharing. Set
`cache_mb` to cap the projected cache. A rejected budget raises
`MemoryError`. Use `mode='direct'` to stream the links. With
`backend='gpu'` in projected mode, connected transpose products and
charged iterations run on the GPU. GMRES, the extra \(D^T\) term,
external diagnostics and final Dyson contractions remain on the host.

## Validation

The [H₄ CPU tests](../tests/test_local_eom_pair_dyson.py) construct
the entire 256-determinant Fock space. Explicit creation and annihilation
matrices, exponentials and a direct bra solve check both Dyson directions
and the omitted residual. The tests cover full and truncated domains,
converged CCSD and a deliberately unrelaxed \(0.8T\). In the latter
case replacing the bra operator by the commutator alone leaves a
residual above \(10^{-5}\) Eh. With \(D\), both directions pass the
\(10^{-11}\) absolute check. Frozen-core water/6-31G tests also
unprecondition a PySCF Lambda update, rotate it to random PNO frames
and compare the projected and full residuals. Weak pairs are either
omitted or filled by MP2. Guard tests prohibit the canonical doubles
transformation and charged expansion on the reduced path.

On an A100 with the GPU DLPNO reference, the [device tests](../tests/test_local_eom_pair_dyson_gpu.py)
give maximum CPU/device differences of \(6.25\times10^{-17}\) for
Lambda amplitudes and \(2.23\times10^{-16}\) for IP/EA residues.
The short adaptive checks compare the first two spaces with both
weak-pair choices. Their external residuals remain appreciable.

The [water controls](../benchmarks/local_eom_pair_dyson.py) use
def2-SVP, def2-SVP/C, one frozen O 1s, and \(T_\mathrm{CutPNO}=10^{-5}\).
For each charged sector hold the first two reduced roots fixed while
changing the singlet Lambda space. Errors are maxima against a full
PySCF Lambda solve on the same reconstructed \(T\). The right singles
residual is \(6.27\times10^{-3}\) Eh throughout.

| Lambda dimension | Full dual residual (Eh) | IP residue error | EA residue error |
|---:|---:|---:|---:|
| 1,213 | 0.107108 | 1.10e−4 | 8.71e−5 |
| 2,045 | 0.046027 | 2.92e−5 | 4.13e−5 |
| 2,782 | 0.006715 | 6.03e−6 | 1.36e−5 |
| 3,002 | 1.41e−10 | < 7e−13 | < 5e−13 |

A separate water calculation removes the ground and excitation
truncations. Signed residues are 0.92501180748 and 0.92732372566 for
IP, 0.98019605044 and 0.97676045887 for EA. They agree with the
[canonical control](../benchmarks/data/local_eom_orca7.json)
within \(3\times10^{-10}\).

The [water dimer](../benchmarks/local_eom_ri.py) has eight active
occupied orbitals and 38 virtuals. It uses a \(10^{-3}\) ground pair
cutoff, \(10^{-5}\) PNO cutoff and MP2 completion. A first solve
keeps 2,648 of 46,664 independent coordinates. One adaptive expansion
with `coverage=.9` and `add=2` reaches 3,153. The residual drops
from 0.171 to 0.127 Eh, still far above target. The IP residue error
falls from \(4.35\times10^{-4}\) to \(3.29\times10^{-4}\), the EA
error from \(6.08\times10^{-5}\) to \(5.26\times10^{-5}\).

The initial dimer Lambda coefficients occupy 21,184 bytes versus
741,760 bytes in full, unpacked PySCF arrays. Direct Lambda including
its full residual used 8.76 MB of peak traced allocations in
76.66 s starting with the pair reference. Reconstructing the
canonical amplitudes and solving the complete bra from the same
DLPNO solver took 34.07 s at 26.62 MB. The two-root Dyson
contractions used at most 0.90 MB separately. These are two-thread
`tracemalloc` measurements on a shared CPU node. They include
tracing overhead, exclude preexisting arrays and native allocations
outside the tracker, and compare different retained spaces.

## ORCA 7.0.0 controls

The [driver](../benchmarks/local_eom_pair_dyson_orca.py) uses
RHF, def2-SVP, def2-SVP/C, `NoRI` in SCF, three roots, and
`DTol 1e-8`. It records **both** process status and termination
text. Twenty-eight cases comprise twelve RHF water IP/EA runs and
a sixteen-run factorial control on IP export. The tight setting
uses \(10^{-12}\) for `TCutPNO`, `TCutPairs`, `TCutMKN`,
`TCutDO`, `TCutCPAO` and `TCutCMO`. The second setting
specifies only `TCutPNO 1e-5`. The RI runs use `TrafoType trafo_ri`.
The [archive](../benchmarks/data/local_eom_pair_dyson_orca7.json)
retains energies, statuses, changed MO coefficients, norm and
symmetry diagnostics. These are tests of specific exports and
printed results. They do not imply identical Dyson approximations.

### Frozen-core direct IP failure

Water and HF at 0.9168 Å were each run at both settings, with and
without a frozen 1s, and with `DoDyson` true or false. All eight
on/off pairs give identical three printed energies within each
pair. The four frozen-core runs with Dyson enabled print
`BLAS-ERROR` and `INCOMPATIBLE MATRICES OR VECTORS FOUND`
after the line reporting T recanonicalization. They write no
Dyson GBW. ORCA reports MDCI error termination, yet its process
returns zero. The other twelve runs finish normally. The tight
frozen water case fails again in the twelve-run comparison, with
the same converged energies 0.437296, 0.519094 and 0.681892 Eh.
Frozen RI and bt-PNO IP on water both export all three states.
The evidence localizes the failure to this direct frozen-core IP
property path on the sampled inputs. The offending internal matrix
and its cause are unknown.

### An extra reference MO in successful exports

For 33 distinct root files in the twelve water runs, `orca_2json`
and `orca_2mkl -molden` agree within \(5.0\times10^{-13}\) per
AO coefficient. Compared with each run's `test.gbw`, only
zero-based column 4 for IP or 5 for EA changes. Call that column
\(X\) and the corresponding reference column \(C\). On the symmetric
water geometry, test both \(X\) and \(X-C\). A nondegenerate transition
from an RHF ground state must have definite mirror parity. We measure
\(u^T S R u/(u^TSu)\), where \(S\) is the AO overlap and \(R\) the
reflection in AO coordinates. The molecule lies in the \(yz\) plane.
The \(y\) reflection also exchanges the two hydrogen centers.

| Frozen RI, root 2 | \(C^TSX\) | Mirror | \(X\) parity | \(X-C\) parity | Raw cosine | Difference cosine |
|---|---:|---|---:|---:|---:|---:|
| IP | 1.000000 | \(x\) | −0.331154 | +1.000000 | 0.578066 | 0.999607 |
| EA | 1.000000 | \(y\) | +0.337056 | −1.000000 | 0.575724 | 0.999979 |

Cosines here are absolute AO-metric overlaps with the charged-bra
direction at the untruncated frozen-core water limit above. The
difference recovers mirror symmetry in both axes for the RI and
bt-PNO cases and for direct EA. The first two roots overlap both
computed directions by at least 0.99960, even in the all-electron
export controls. We use energy order only for these two isolated
bright states. The third EA line can change identity. This pattern
is consistent with an orbital added to the reference column.
The stored column alone fails a necessary symmetry test. The
archive retains the raw results without assigning the difference
any exact normalization or assuming a documented export convention.

The direct all-electron IP run has an additional basis ambiguity.
Its `test.gbw` and `test.loc` agree coefficient by coefficient.
The first \(X-C\) has an absolute overlap below \(2\times10^{-6}\)
with either computed direction. As a diagnostic, map its occupied
coefficients in the localized frame \(U\) to the canonical frame
\(V\) of the all-electron RI run. For \(u=X-C\), test
\(u+(V-U)U^TSu\), keeping virtual components intact. No phase or
permutation fit is applied. Both mirror parities then have magnitude
one within \(6\times10^{-9}\) on all three states, and the two
bright states overlap both directions by at least 0.99643. This
suggests a frame mismatch in this specific export. Neither diagnostic
transformation enters production calculations.

## Reproduction

Run these commands from the repository root. Set `ORCA_PATH` to
the binary directory and `TMPDIR` to scratch. The last command
requires a GPU.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pytest -q tests/test_local_eom_pair_dyson.py tests/test_local_eom_pair_dyson_archives.py
python -m benchmarks.local_eom_pair_dyson
python -m benchmarks.local_eom_pair_dyson_orca --orca "$ORCA_PATH/orca" --scratch "$TMPDIR" --out "$TMPDIR/dyson-7.json"
python -m pytest -q tests/test_local_eom_pair_dyson_gpu.py
```
