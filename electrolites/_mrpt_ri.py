"""Shared requirements for common-fit multireference perturbation theory."""
import numpy as np
from pyscf.mcscf.df import _DFCAS


def check_fit(mc, reference):
    """Require one co-moving Coulomb fit throughout the differentiated state."""
    obj = getattr(mc, 'with_df', None)
    if not isinstance(mc, _DFCAS) or obj is None or obj.mol is not mc.mol:
        raise NotImplementedError('use a fitted CAS reference or use exact integrals throughout')
    if reference == 'rhf' and getattr(mc._scf, 'with_df', None) is not obj:
        raise ValueError('RHF and CASCI must share the same density fit')
    if getattr(mc, 'only_dfj', False) or getattr(mc._scf, 'only_dfj', False):
        raise NotImplementedError('both Coulomb and exchange must use the common fit')
    mol, aux = mc.mol, obj.auxmol
    if (aux is None or mol.omega or aux.omega or mol.cart != aux.cart
            or not np.array_equal(mol.atom_charges(), aux.atom_charges())
            or not np.allclose(mol.atom_coords(), aux.atom_coords(), rtol=0., atol=1.e-12)):
        raise NotImplementedError('a full-range atom-centred co-moving auxiliary basis is required')
    return obj
