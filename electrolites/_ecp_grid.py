"""Keep the atomic partition in a moving CPU grid consistent with the SCF.

PySCF 2.13 radii adjustment uses proton numbers in dft.radi but
mol.atom_charges() in grad.rks.grids_response_becke. ECPs reduce the
latter. Give only the partition generator a local view with the indices
actually used by the energy. Electronic and nuclear terms keep their
original effective charges.
"""
import numpy as np
from pyscf import gto, lib
from pyscf.dft import gen_grid, radi


def response_grid(grids):
    """Return a grid for PySCF weight differentiation only."""
    mol = grids.mol
    if (not len(mol._ecpbas) or grids.radii_adjust not in
            (radi.treutler_atomic_radii_adjust, radi.becke_atomic_radii_adjust)
            or grids.atomic_radii is None or grids.becke_scheme == getattr(gen_grid, 'becke_lko', None)):
        return grids

    # Follow the energy routine, including releases whose adjustment
    # already used effective charges. Compare the actual pair factors.
    z = np.array([gto.charge(x) for x in mol.elements], dtype=np.int32)
    q = mol.atom_charges()
    if np.array_equal(q, z):
        return grids
    r = np.asarray(grids.atomic_radii)[q]
    if grids.radii_adjust == radi.treutler_atomic_radii_adjust:
        r = np.sqrt(r)
    r = r+1.e-200
    ratio = r[:, None]/r
    reduced = np.clip(.25*(ratio.T-ratio), -.5, .5)
    adjust = grids.radii_adjust(mol, grids.atomic_radii)
    i, j = np.triu_indices(mol.natm, 1)
    if np.allclose(reduced[i, j], adjust(i, j, 0.), rtol=0., atol=1.e-15):
        return grids

    view = lib.view(grids, type(grids))
    local = lib.view(mol, type(mol))
    local._atm = mol._atm.copy()
    local._atm[:, gto.CHARGE_OF] = z
    view.mol = local
    return view
