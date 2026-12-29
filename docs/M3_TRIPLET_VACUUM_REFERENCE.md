# Independent check of ORCA 7.0.0 vacuum triplet gradients

The signed gradients for higher full TDHF triplets disagree with derivatives
of the same program's energies even in vacuum. A test using only RHF orbitals
and four-index integrals reproduces the energies and the derivatives. It also
distinguishes two possible excitation-energy substitutions in the overlap
term. This is a diagnostic for the archived runs. No substitution is applied
to Electrolites gradients.

## Reproduction

From a source checkout with NumPy, SciPy and PySCF installed, run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.triplet_vacuum_reference
python -m benchmarks.triplet_vacuum_reference --full
python -m pytest -q tests/test_triplet_vacuum_reference.py
```

The default probe displaces the first atom along y. The full run evaluates
50 component comparisons at 74 geometries. Axes 0–8 are atom-major xyz in
input order. The energies, gradients and displacements come from
[the G02 archive](../benchmarks/data/triplet_cpcm_orca7.json). The program
never reads ORCA orbitals or response vectors. The inputs and the procedure
for regenerating the archive are in
[triplet_cpcm_orca.py](../benchmarks/triplet_cpcm_orca.py).

## Two estimates of each derivative

Use the two asymmetric H₂O and H₂S geometries in the archive with def2-SVP,
all occupied orbitals, exact exchange and no solvent. The benchmark rebuilds
RHF at every geometry and constructs real triplet matrices in chemists'
notation. Let `i,j` label occupied and `a,b` virtual orbitals.

```text
A(ia,jb) = (εa − εi) δij δab − (ij|ab)
B(ia,jb) = −(ib|ja)
[ A   B ] [ X ]       [ X ]
[−B  −A ] [ Y ] = ω   [ Y ]      XᵀX − YᵀY = 1
```

1. Diagonalize at each displacement. Match each central root against the
   six lowest positive frequencies using the absolute signed overlap
   `|Xᵀ M X′ − Yᵀ M Y′|`. Here `M = Soo ⊗ Svv` uses the occupied and
   virtual overlaps between geometries. Fail if another root matches better.
2. Keep the central amplitudes fixed. Use the transpose of the Kronecker
   product of the two orthogonal polar factors to transport them to the
   displaced MO bases. This gives `p,q` with unchanged signed norm.
   Evaluate `E_RHF + pᵀ A p + qᵀ A q + 2 pᵀ B q`. At the center the
   eigenvalue equation makes the first variation with respect to `p,q` equal
   to `ω d(pᵀp − qᵀq)`, which vanishes. The two routes therefore agree to
   first order without differentiating a TD solver.

In TDA use `A X = ω X` and `Y = 0`. For both routes and for the independent
ORCA energy series, form `(4 D(0.001) − D(0.002))/3` with the centered
difference `D(h)` and steps in bohr. Over the 50 comparisons the smallest
matched overlap was 0.9998939. The maximum absolute energy difference from
ORCA was 3.12e−9 Eh. The two reconstructed derivatives agreed within
1.65e−9 Eh/bohr. The derivatives obtained from ORCA energies agreed with
the fresh diagonalizations within 1.61e−8 Eh/bohr.

## Testing an excitation-energy substitution

To estimate the coefficient of `ω` in the metric term, freeze the **AO**
amplitudes `Xao = Co X Cvᵀ` and `Yao = Co Y Cvᵀ` at the center, where
`X,Y` are reshaped to occupied by virtual matrices. With the overlap `S(R)`
at the displaced geometry differentiate the normalization constraint,

```text
N(R) = tr(Xaoᵀ S(R) Xao S(R)) − tr(Yaoᵀ S(R) Yao S(R))
c = −dN/dR
```

This is a separate finite difference. It uses neither analytic overlap
derivatives nor any archived coefficient. The sign follows from the
stationary functional containing `−ω (N−1)`. The coefficient uses fixed
AO tensors only for the normalization term. The full stationary derivative
above uses transported, normalized MO amplitudes.

The full TDHF archive has two records per root, with equal energies for
`X+Y` and `X−Y`. If a zero-based root number `k` indexed that sequence
directly, the effective energy would be `ω[floor(k/2)]`. This predicts
a signed difference `(ω[floor(k/2)] − ω[k]) c` between the printed
gradient and the derivative. TDA has one record per root and predicts zero.
The first root that distinguishes this hypothesis from simply using the
previous energy is T₄. The two models there use T₂ and T₃, respectively.

Each row below gives maxima over all nine Cartesian components in Eh/bohr.
The last columns give residuals after subtracting each prediction from the
observed signed difference. Each model uses the same independently computed
coefficient and no fitted parameters.

| Molecule | State | Absolute difference | Repeated energies | Previous energy |
|---|---|---:|---:|---:|
| H₂O | T₂ | 0.030415 | 2.98e−8 | 2.98e−8 |
| H₂O | T₃ | 0.009590 | 6.48e−9 | 6.48e−9 |
| H₂O | T₄ | 0.036566 | 1.55e−8 | 0.008556 |
| H₂S | T₂ | 0.004292 | 2.19e−8 | 2.19e−8 |
| H₂S | T₄ | 0.037102 | 1.98e−7 | 0.022051 |

The signed H₂O T₂ oxygen y derivative is −0.087580640 from fresh roots
and −0.087580656 from ORCA energies. The printed gradient is −0.073204652.
The model predicts a difference of +0.014375981 Eh/bohr. For H₂O T₄
and H₂S T₄ the y errors have opposite signs, −0.01694862 and +0.01558853.
Requesting six roots instead of four changes these errors by less than
3e−8 Eh/bohr. The H₂O T₁ and both TDA controls differ from the corresponding
derivatives by at most 2.82e−7 Eh/bohr on the same axis.

These observations constrain the numerical behavior of this ORCA version.
They do not establish which internal data structure or operation produced it.
The bounds above describe the two vacuum systems tested. They do not test
functionals, solvent response, other spin sectors or other program versions.
