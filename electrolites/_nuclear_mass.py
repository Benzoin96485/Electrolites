"""Nuclear masses for molecular mode analysis."""


def atom_mass_list(mol, *, isotope_avg=True):
    """Preserve isotope overrides, using the full element for ECP defaults."""
    if getattr(mol, 'nucprop', None) and len(getattr(mol, '_ecpbas', ())):
        # With a nonempty nucprop, PySCF 2.13 looks up unspecified masses
        # by the ionic charge. Restrict the correction to ECP sites and
        # a private copy. This preserves symbol/index precedence, ghost
        # handling and the original charges used by the Hamiltonian.
        from pyscf import gto
        mol = mol.copy()
        for i in set(mol._ecpbas[:, gto.ATOM_OF]):
            mol._atm[i, gto.CHARGE_OF] = gto.charge(mol.atom_symbol(i))
    return mol.atom_mass_list(isotope_avg=isotope_avg)
