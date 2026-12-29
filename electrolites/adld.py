"""Atomic shares of D3 and D4 dispersion for molecular EDA-NOCV.

Energies are in Hartree. See docs/M3_ADLD.md.
"""
import ctypes
from dataclasses import dataclass

import numpy as np

__all__ = ['Decomposition', 'dispersion', 'library_model', 'decompose', 'difference', 'table']


@dataclass
class Decomposition:
    """``shares[A, B]`` is the part of the A-B energy assigned to atom A.

    The sum is ``energy``."""
    mol: object
    shares: np.ndarray
    model: str
    three_body: np.ndarray = None      # part of shares, D3(ATM) and D4

    @property
    def energy(self):
        return float(self.shares.sum())

    @property
    def atoms(self):
        """Atomic dispersion energies."""
        return self.shares.sum(axis=1)

    @property
    def pairs(self):
        """Symmetric matrix of complete pair energies. The energy is the sum of
        its upper triangle, including the diagonal."""
        p = self.shares + self.shares.T
        p[np.diag_indices(len(p))] *= .5
        return p

    def fragments(self, groups):
        """Upper-triangular energies within and between groups of atoms.

        A three-body energy enters with one third for each of its atom pairs."""
        label = _labels(len(self.shares), groups)
        out = np.zeros((len(groups),)*2)
        a, b = np.triu_indices(len(self.shares))
        i, j = label[a], label[b]
        np.add.at(out, (np.minimum(i, j), np.maximum(i, j)), self.pairs[a, b])
        return out


def _labels(natm, groups):
    from .dlpno.fragments import _partition
    return _partition(natm, groups, 'atom')


# ------------------------------------------------------------------- D3 and D4
def library_model(mol, model, name='D'):
    """Decompose a ``DFTD3Dispersion`` or ``DFTD4Dispersion`` object of PySCF."""
    from pyscf.dispersion import dftd3, dftd4
    d3 = isinstance(model, dftd3.DFTD3Dispersion)
    if not d3 and not isinstance(model, dftd4.DFTD4Dispersion):
        raise ValueError('ADLD: expected a dftd3 or dftd4 model of pyscf.dispersion')
    # PySCF installs the native pointer return types on these handles.
    # Loading a second CDLL can leave the ctypes default integer return type.
    lib = dftd3.libdftd3 if d3 else dftd4.libdftd4
    prefix = 'dftd3' if d3 else 'dftd4'
    check = dftd3.error_check if d3 else dftd4.error_check
    n = mol.natm
    # The native routine writes model.natm**2 entries to each buffer.
    if model.natm != n:
        raise ValueError('ADLD: the model and molecule have different atom counts')
    two, three = np.zeros((n, n)), np.zeros((n, n))
    err = getattr(lib, prefix + '_new_error')()
    try:
        getattr(lib, prefix + '_get_pairwise_dispersion')(
            err, model._mol, model._disp, model._param,
            two.ctypes.data_as(ctypes.c_void_p), three.ctypes.data_as(ctypes.c_void_p))
        check(err)
    finally:
        getattr(lib, prefix + '_delete_error')(ctypes.byref(err))
    total = float(model.get_dispersion()['energy'])
    out = Decomposition(mol, two + three, name, three)
    if not np.isfinite(total) or not np.isfinite(out.energy):
        raise RuntimeError('ADLD: nonfinite dispersion energy')
    if abs(out.energy - total) > 1e-12*max(1, n) + 1e-10*abs(total):
        raise RuntimeError(f'ADLD: pair energies add to {out.energy}, the model gives {total}')
    return out


def dispersion(mf, atm=None):
    """ADLD of the D3 or D4 correction of a mean field.

    ``atm`` switches the three-body term. The default follows the energy of the
    mean field. (PySCF 2.13 evaluates D4 without this term, GPU4PySCF with it.)"""
    from pyscf.dispersion import dftd3, dftd4
    mol = mf.mol
    if hasattr(mol, 'lattice_vectors'):
        raise NotImplementedError('ADLD: molecules only')
    if not mf.do_disp():
        raise ValueError('ADLD: the mean field has no D3 or D4 correction (set mf.disp)')
    xc = getattr(mf, 'xc', 'hf')
    if any(c.__module__.startswith('gpu4pyscf') for c in type(mf).__mro__):
        from gpu4pyscf.scf import dispersion as rules
        method, version, three = rules.parse_disp(xc, mf.disp)
    else:
        from pyscf.scf import dispersion as rules
        version, three = rules.check_disp(mf), False
        method = rules.parse_disp(xc)[0]

    def model(flag):
        cls = dftd4.DFTD4Dispersion if version[:2] == 'd4' else dftd3.DFTD3Dispersion
        name = version + ('+ATM' if flag else '')
        return library_model(mol, cls(mol, xc=method, version=version, atm=flag), name)
    if atm is not None:
        return model(bool(atm))
    target = float(mf.get_dispersion())
    for flag in (three, not three):
        out = model(flag)
        if abs(out.energy - target) < 1e-10:
            return out
    raise RuntimeError('ADLD: the dispersion energy of the mean field is not reproduced')


def decompose(mf, model=None):
    """Atomic decomposition of the D3 or D4 correction of a mean field."""
    if model not in (None, 'd'):
        raise NotImplementedError('ADLD: only D3 and D4 atomic decompositions are available')
    if not mf.do_disp():
        raise ValueError('ADLD: the mean field has no dispersion model (set mf.disp)')
    return dispersion(mf)


def difference(whole, parts, atoms=None):
    """``whole`` minus ``parts``, atom by atom.

    ``atoms[k]`` lists the atoms of ``whole`` that correspond to the atoms of
    ``parts[k]``. Without it every part has all atoms of ``whole``, for example
    another geometry or a fragment with ghost atoms."""
    n = len(whole.shares)
    atoms = [range(n)]*len(parts) if atoms is None else [list(a) for a in atoms]
    if len(atoms) != len(parts):
        raise ValueError('ADLD: one atom list per part')
    three = [d.three_body for d in (whole, *parts)]
    out = whole.shares.copy()
    three3 = None if whole.three_body is None else whole.three_body.copy()
    symbols = [whole.mol.atom_pure_symbol(i) for i in range(n)]
    for part, idx, t in zip(parts, atoms, three[1:]):
        if part.model != whole.model:
            raise ValueError(f'ADLD: different models, {whole.model} and {part.model}')
        m = len(part.shares)
        if len(idx) != m or len(set(idx)) != m or any(not 0 <= i < n for i in idx):
            raise ValueError('ADLD: the atom list does not match the part')
        if [part.mol.atom_pure_symbol(i) for i in range(m)] != [symbols[i] for i in idx]:
            raise ValueError('ADLD: the elements do not match')
        out[np.ix_(idx, idx)] -= part.shares
        if three3 is not None:
            three3[np.ix_(idx, idx)] -= t
    return Decomposition(whole.mol, out, whole.model, three3)


def table(d, unit=627.5094740631):
    """Text table of the atomic contributions, Eh and kcal/mol."""
    out = [f'ADLD ({d.model})'.ljust(16) + 'Eh'.rjust(16) + 'kcal/mol'.rjust(12)]
    for i, e in enumerate(d.atoms):
        out.append(f'{i:4d} {d.mol.atom_symbol(i):11s}{e:16.9f}{e*unit:12.4f}')
    out.append(f'{"Sum":16s}{d.energy:16.9f}{d.energy*unit:12.4f}')
    return '\n'.join(out)
