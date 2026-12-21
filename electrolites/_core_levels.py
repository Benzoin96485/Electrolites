"""Atomic core levels: natural widths and identification of a donor window."""
import numpy as np
from pyscf.gto.mole import core_configuration

from ._population import host

__all__ = ['COLUMNS', 'WIDTHS', 'identify', 'levels', 'natural_width']

# Campbell and Papp, At. Data Nucl. Data Tables 77, 1 (2001),
# doi:10.1006/adnd.2000.0848, Table IIA: recommended natural level
# widths (FWHM, eV) for Z = 10-92. Values are copied as printed and were
# checked against an independent transcription. None marks a blank
# cell. Z = 82 L2 is printed as 5.04 between 5.87 and 6.22.
COLUMNS = ('K', 'L1', 'L2', 'L3', 'M1', 'M2', 'M3', 'M4', 'M5')
WIDTHS = {
    10: (0.24, None, 0.01, 0.01, None, None, None, None, None),
    11: (0.28, 0.28, 0.02, 0.02, None, None, None, None, None),
    12: (0.33, 0.46, 0.03, 0.03, None, None, None, None, None),
    13: (0.37, 0.78, 0.04, 0.04, None, None, None, None, None),
    14: (0.43, 0.9, 0.05, 0.05, None, None, None, None, None),
    15: (0.47, 1.1, 0.07, 0.07, None, None, None, None, None),
    16: (0.52, 1.3, 0.09, 0.09, None, None, None, None, None),
    17: (0.57, 1.5, 0.11, 0.11, None, None, None, None, None),
    18: (0.66, 1.8, 0.13, 0.13, 0.14, None, None, None, None),
    19: (0.71, 2.1, 0.18, 0.18, 0.7, None, None, None, None),
    20: (0.77, 2.5, 0.21, 0.21, 1.1, 1.2, 1.2, None, None),
    21: (0.83, 3.3, 0.36, 0.23, 1.7, 1.2, 1.2, None, None),
    22: (0.89, 3.9, 0.52, 0.25, 2.1, 1.2, 1.2, None, None),
    23: (0.96, 4.6, 0.78, 0.28, 2.2, 1.2, 1.2, None, None),
    24: (1.02, 5.2, 0.76, 0.32, 2.3, 1.2, 1.2, None, None),
    25: (1.11, 6.2, 0.97, 0.36, 2.4, 1.2, 1.2, None, None),
    26: (1.19, 7.0, 1.14, 0.41, 2.4, 1.23, 1.23, None, None),
    27: (1.28, 7.2, 1.13, 0.47, 2.4, 1.25, 1.27, None, None),
    28: (1.39, 6.4, 0.98, 0.53, 2.3, 1.3, 1.3, None, None),
    29: (1.49, 5.5, 1.04, 0.61, 2.2, 1.9, 1.8, None, None),
    30: (1.62, 4.8, 1.06, 0.68, 2.1, 2.1, 2.15, None, None),
    31: (1.76, 4.1, 0.77, 0.77, 2.0, 2.25, 2.3, 0.012, None),
    32: (1.92, 3.8, 0.86, 0.86, 2.1, 2.3, 2.3, 0.045, 0.044),
    33: (2.09, 3.8, 0.95, 0.94, 2.4, 2.25, 2.25, 0.058, 0.06),
    34: (2.28, 3.8, 1.05, 1.02, 2.8, 2.2, 2.2, 0.065, 0.066),
    35: (2.49, 3.8, 1.14, 1.11, 3.2, 2.1, 2.15, 0.068, 0.07),
    36: (2.71, 3.75, 1.25, 1.19, 3.5, 1.6, 1.1, 0.07, 0.072),
    37: (2.96, 3.75, 1.34, 1.27, 4.0, 1.9, 1.95, 0.067, 0.069),
    38: (3.23, 3.75, 1.43, 1.35, 4.4, 1.9, 1.9, 0.061, 0.064),
    39: (3.51, 3.75, 1.53, 1.43, 4.9, 1.95, 1.95, 0.062, 0.066),
    40: (3.83, 3.75, 1.63, 1.51, 5.4, 2.0, 2.0, 0.07, 0.074),
    41: (4.16, 3.8, 1.73, 1.6, 5.8, 2.05, 2.05, 0.092, 0.095),
    42: (4.52, 3.8, 1.83, 1.69, 6.3, 2.1, 2.1, 0.22, 0.12),
    43: (4.91, 3.8, 1.93, 1.78, 6.7, 2.15, 2.15, 0.5, 0.14),
    44: (5.33, 3.9, 2.03, 1.87, 7.2, 2.2, 2.2, 0.59, 0.17),
    45: (5.77, 4.0, 2.13, 1.96, 7.6, 2.25, 2.25, 0.61, 0.21),
    46: (6.25, 3.9, 2.23, 2.05, 8.0, 2.35, 2.35, 0.26, 0.26),
    47: (6.76, 3.8, 2.32, 2.15, 8.4, 2.45, 2.55, 0.3, 0.31),
    48: (7.32, 3.5, 2.42, 2.24, 8.8, 2.55, 2.8, 0.34, 0.35),
    49: (7.9, 3.0, 2.53, 2.34, 9.2, 2.7, 3.05, 0.38, 0.39),
    50: (8.53, 2.4, 2.64, 2.43, 9.6, 2.85, 3.3, 0.43, 0.44),
    51: (9.2, 2.3, 2.74, 2.53, 10.0, 3.0, 3.6, 0.47, 0.48),
    52: (9.91, 2.2, 2.84, 2.62, 10.2, 3.2, 3.9, 0.52, 0.52),
    53: (10.7, 2.1, 2.95, 2.72, 10.4, 3.35, 4.3, 0.56, 0.56),
    54: (11.5, 2.0, 3.05, 2.82, 10.6, 3.5, 4.7, 0.6, 0.6),
    55: (12.3, 2.0, 3.15, 2.92, 10.8, 3.7, 5.0, 0.63, 0.63),
    56: (13.2, 2.1, 3.25, 3.02, 11.1, 3.9, 5.4, 0.67, 0.67),
    57: (14.2, 2.2, 3.35, 3.12, 11.4, 4.1, 5.8, 0.7, 0.7),
    58: (15.2, 2.5, 3.41, 3.19, 11.6, 4.3, 6.2, 0.72, 0.72),
    59: (16.2, 2.7, 3.48, 3.27, 11.8, 4.5, 6.7, 0.75, 0.75),
    60: (17.4, 2.9, 3.55, 3.36, 12.0, 4.7, 7.3, 0.78, 0.78),
    61: (18.5, 3.1, 3.63, 3.44, 12.2, 5.0, 7.8, 0.82, 0.82),
    62: (19.8, 3.3, 3.7, 3.53, 12.4, 5.2, 8.1, 0.86, 0.86),
    63: (21.1, 3.6, 3.77, 3.62, 12.6, 5.4, 8.2, 0.9, 0.9),
    64: (22.4, 3.8, 3.87, 3.72, 12.8, 5.6, 8.3, 0.95, 0.95),
    65: (23.8, 4.0, 3.93, 3.8, 13.0, 5.8, 8.2, 1.01, 1.01),
    66: (25.3, 4.3, 4.01, 3.9, 13.2, 6.0, 8.0, 1.065, 1.065),
    67: (26.9, 4.5, 4.09, 4.0, 13.4, 6.3, 7.8, 1.13, 1.13),
    68: (28.5, 4.7, 4.18, 4.1, 13.6, 6.6, 7.5, 1.2, 1.2),
    69: (30.2, 4.9, 4.26, 4.2, 13.8, 6.85, 7.1, 1.27, 1.27),
    70: (32.0, 5.2, 4.36, 4.31, 13.9, 7.1, 6.7, 1.35, 1.35),
    71: (33.9, 5.4, 4.46, 4.43, 14.1, 7.3, 6.0, 1.43, 1.43),
    72: (35.9, 5.7, 4.57, 4.55, 14.2, 7.5, 5.6, 1.52, 1.52),
    73: (37.9, 6.0, 4.69, 4.68, 14.3, 7.8, 5.7, 1.61, 1.61),
    74: (40.1, 6.3, 4.82, 4.81, 14.5, 8.1, 6.4, 1.7, 1.7),
    75: (42.2, 6.7, 4.95, 4.95, 14.6, 8.4, 6.9, 1.79, 1.79),
    76: (44.6, 7.2, 5.09, 5.09, 14.7, 8.6, 7.5, 1.89, 1.89),
    77: (47.0, 7.9, 5.23, 5.24, 14.8, 8.9, 8.0, 1.99, 1.99),
    78: (49.5, 8.8, 5.38, 5.39, 14.9, 9.2, 8.3, 2.08, 2.08),
    79: (52.1, 9.8, 5.53, 5.54, 15.0, 9.5, 8.5, 2.18, 2.18),
    80: (54.8, 10.5, 5.69, 5.71, 15.1, 9.8, 8.6, 2.28, 2.28),
    81: (57.6, 11.1, 5.87, 5.89, 15.1, 10.1, 8.7, 2.38, 2.38),
    82: (60.6, 11.8, 5.04, 6.07, 15.2, 10.4, 8.7, 2.48, 2.48),
    83: (63.6, 12.3, 6.22, 6.27, 15.2, 10.7, 8.6, 2.58, 2.58),
    84: (66.8, 12.7, 6.41, 6.46, 15.3, 11.1, 8.5, 2.68, 2.68),
    85: (70.0, 13.0, 6.6, 6.66, 15.3, 11.4, 8.4, 2.78, 2.78),
    86: (73.4, 13.2, 6.81, 6.87, 15.3, 11.7, 8.3, 2.88, 2.88),
    87: (76.9, 13.5, 7.02, 7.08, 15.4, 12.1, 8.2, 2.98, 2.98),
    88: (80.6, 13.7, 7.5, 7.29, 15.4, 12.5, 8.2, 3.08, 3.08),
    89: (84.4, 14.0, 8.0, 7.51, 15.4, 12.9, 8.0, 3.18, 3.18),
    90: (88.2, 14.3, 8.5, 7.74, 15.5, 13.2, 8.0, 3.28, 3.28),
    91: (92.1, 14.7, 9.1, 7.97, 15.5, 13.6, 7.9, 3.39, 3.39),
    92: (96.3, 16.0, 10.0, 8.2, 15.5, 14.1, 7.9, 3.5, 3.5),
}

# Level names in increasing j for each (n, l) shell with tabulated widths.
_NAMES = {(1, 0): ('K',), (2, 0): ('L1',), (2, 1): ('L2', 'L3'),
          (3, 0): ('M1',), (3, 1): ('M2', 'M3'), (3, 2): ('M4', 'M5')}
_PURE = .9  # minimum Mulliken weight on one element and one l


def levels(n, ell):
    """Level names of an (n, l) core shell in increasing j."""
    if (n, ell) not in _NAMES:
        raise ValueError(f'no tabulated core level for n={n}, l={ell}')
    return _NAMES[n, ell]


def natural_width(z, level):
    """Recommended natural width (FWHM, eV) of one atomic level."""
    row = WIDTHS.get(int(z))
    if row is None or level not in COLUMNS or row[COLUMNS.index(level)] is None:
        raise ValueError(f'no tabulated natural width for Z={z} {level} '
                         '(Campbell and Papp 2001 Table IIA covers Z=10-92)')
    return row[COLUMNS.index(level)]


def _weights(mol, c):
    """Mulliken weights of each MO column per atom and angular momentum."""
    s = mol.intor_symmetric('int1e_ovlp')
    q = c*(s @ c)
    atom = np.zeros(mol.nao, dtype=int)
    ang = np.zeros(mol.nao, dtype=int)
    loc = mol.ao_loc_nr()
    for b in range(mol.nbas):
        atom[loc[b]:loc[b+1]] = mol.bas_atom(b)
        ang[loc[b]:loc[b+1]] = mol.bas_angular(b)
    w = np.zeros((mol.natm, int(ang.max())+1, c.shape[1]))
    np.add.at(w, (atom, ang), q)
    return w


def identify(mf, first, last):
    """Element and (n, l) of the closed core MOs first..last (inclusive).

    The window must be one pure s shell (any number of equivalent atoms)
    or complete p shells: at least 90% Mulliken weight on one element
    and one l per MO, and 2l+1 MOs per atom. n counts the lower closed
    shells of the same l on the window atoms, plus the ECP core shells.
    Raise ValueError when the window has no unique atomic character.
    """
    mol = mf.mol
    c, occ = host(mf.mo_coeff), host(mf.mo_occ)
    if c.ndim != 2:
        raise ValueError('core-level identification requires restricted orbitals')
    w = _weights(mol, c[:, :last+1])
    core = w[:, :, first:last+1]
    symbols = np.array([mol.atom_pure_symbol(i) for i in range(mol.natm)])
    elements = sorted(set(symbols))
    by_element = np.array([core[symbols == e].sum(axis=(0, 1)) for e in elements])
    k = int(by_element.sum(axis=1).argmax())
    element = elements[k]
    mine = symbols == element
    by_l = core[mine].sum(axis=0)
    ell = int(by_l.sum(axis=1).argmax())
    if by_element[k].min() < _PURE or by_l[ell].min() < _PURE:
        raise ValueError('core MOs are not one pure s or p shell of one element')
    if ell > 1:
        raise ValueError('only s and p core shells are supported')
    # Atoms that carry the window, then the same-l closed shells below it.
    atoms = np.flatnonzero(mine & (core[:, ell].sum(axis=1) > .5))
    size = last-first+1
    if size != (2*ell+1)*len(atoms):
        raise ValueError('core window must hold one complete shell per carrying atom')
    lower = w[atoms][:, ell, :first].sum(axis=0)
    below = int(np.sum((lower > .5) & (occ[:first] == 2)))
    if below % size:
        raise ValueError('cannot count the lower core shells of the window atoms')
    ecp = mol.atom_nelec_core(atoms[0])
    shells = core_configuration(ecp, atom_symbol=element)[ell] if ecp else 0
    n = ell+1+shells+below//size
    return dict(element=str(element), atomic_number=int(mol.atom_charge(atoms[0]))+ecp,
                n=n, l=ell, atoms=atoms.tolist(), levels=levels(n, ell))
