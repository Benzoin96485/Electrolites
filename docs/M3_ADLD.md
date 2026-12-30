# D3 and D4 atomic dispersion in EDA-NOCV

The D3 and D4 corrections in [EDA-NOCV](M3_EDA_NOCV.md) and
[double-hybrid EDA](M3_EDA_DH.md) can be resolved by atoms, atom
pairs and groups. All returned energies are in Hartree. This page
covers the D3 and D4 correction in EDA. See [LED, DID and VV10](M3_ADLD_DID.md)
for independent analyses of occupied orbital pairs, real-space densities
and the nonlocal double integral.

## Definition

For a two-body energy $\varepsilon_{AB}$ and a three-body
Axilrod–Teller–Muto (ATM) energy $\varepsilon_{ABC}$, the contribution
of atom $A$ is

$$E_A=\frac12\sum_{B\ne A}\varepsilon_{AB}
+\frac13\sum_{\substack{B<C\\B,C\ne A}}\varepsilon_{ABC},
\qquad E_\text{disp}=\sum_A E_A.$$

This follows [Regni, Baldinelli and Bistoni, Supporting Information,
section S4, pp. S33–S34](https://doi.org/10.1021/acscentsci.5c00356.s001).
Each triple feeds three undirected edges. Each orientation of an
edge carries one sixth of that triple. This edge convention preserves
the atomic shares when regrouping atoms.

* `shares[A,B]` is the contribution of the edge with $B$ to atom $A$.
  Its row sum gives `atoms[A]`. `three_body` stores the ATM portion.
* `pairs` gives full pair energies. Sum the upper triangle once.
* `fragments(groups)` gives upper-triangular group energies, including
  the internal dispersion on the diagonal. Groups partition the atoms.
* `difference(whole, parts, atoms)` subtracts fragment matrices at
  their atom indices. It checks the models and element ordering.

## Usage

```python
from pyscf import dft, gto
from electrolites import adld

mol = gto.M(atom='H 0 0 0; H 0 0 0.74; H 0 0 4; H 0 0 4.74',
            basis='def2-svp', verbose=0)
mf = dft.RKS(mol, xc='pbe')
mf.disp = 'd4'
d = adld.dispersion(mf, atm=True)
print(adld.table(d))
print(d.fragments([[0, 1], [2, 3]]))
```

The optional `pyscf.dispersion` package supplies s-dftd3 and dftd4.
They run on the host even for GPU mean fields. `library_model` also
accepts the instantiated PySCF library object and verifies that the
atom count agrees before calling the native pairwise routine.

`dispersion(mf)` follows the mean-field energy and checks the sum
against it. On this test system PySCF 2.13.0 uses D4 without ATM by
default and GPU4PySCF 1.8.1 includes ATM. Pass `atm=True` or `False`
for an explicit choice. The named `dh_dispersion="d4"` option for a
double hybrid includes ATM by default. Use the same parameters for
every endpoint. In EDA the real nuclei of each fragment determine the
dispersion correction, including when the orbital space has ghosts.
The interaction table is `result["adld"]`. Set `adld=False` to omit it.

## Controls

`python -m pytest -q tests/test_adld.py` checks the atomic and group
sums against library energies, reconstructs D3(BJ) from isolated
$C_6$ and $C_8$ terms, explicitly sums triples at constant damping,
and checks permutations, rigid motions and separation. The D4 test
compares three equal shares to the change on turning on ATM.

The [published SI](https://doi.org/10.1021/acscentsci.5c00356.s001)
gives Li atomic energies for C₆H₆–Li and C₆H₆–Li⁺ in tables S1 and
S2. With the ring coordinates from table S12, all ten distances in
each charge state were checked for B3LYP-D3(BJ) and B3LYP-D4.
Maximum deviations in kcal/mol were 0.00452 for D3(BJ) and 0.00477
for D4 with ATM, within the rounding of the published energies.
Removing ATM increased the D4 maximum to 0.01754. The local
coupled-cluster atom assignments of table S3 use a different
partition and are outside this comparison.

`python -m benchmarks.adld` replays the ORCA 7.0.0 references in
`benchmarks/data/adld_orca7.json` for the water and methane dimers.
The EDA test uses the real atoms of both water fragments and D4
with ATM to match ORCA. Across ten dimer controls, the largest
absolute differences were 6.2e−10 Eh for an atom and 1.6e−9 Eh
for a sum. For the D4 EDA interaction they were 4.8e−10 and
1.4e−9 Eh, respectively.
