"""ORCA 7 DFT/MRCI restricted BHLYP interface. See docs/M5_DFT_MRCI.md.

All Python arrays use PySCF AO conventions. The two text matrices indexed
by AOs use *different* orders on disk. BKJI contains metric-orthogonalised
three-index MO integrals, with auxiliary index fastest.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyscf import df, dft, gto, lib, scf

from ._population import host

__all__ = ['Interface', 'from_rks', 'read_interface', 'write_interface']

_ANG = 'SPDFG'
_SUFFIX = '.DFTMRCI.inp'
_HEADER = ('  NO LB    ZA    FRAG   MASS            X                          Y'
           '                          Z')


def _ao_map(mol):
    """Return raw-file indices into PySCF C and S, and real-harmonic phases."""
    if (mol.cart or mol.has_ecp() or mol.spin or hasattr(mol, 'lattice_vectors')
            or np.any(mol.atom_charges() <= 0)
            or np.any(mol._atm[:, gto.NUC_MOD_OF] != gto.NUC_POINT)):
        raise ValueError('expected a closed-shell all-electron molecule with point nuclei and spherical AOs')
    coeff, overlap, sign = [], [], []
    for b in range(mol.nbas):
        ang = mol.bas_angular(b)
        if ang >= len(_ANG):
            raise ValueError('DFT/MRCI file conversion supports shells through g')
        order = [0] + [m for k in range(1, ang+1) for m in (k, -k)]
        for _ in range(mol.bas_nctr(b)):
            p = len(coeff)
            if ang == 1:  # PySCF and the MO table have x,y,z. Overlap has z,x,y.
                coeff.extend((p, p+1, p+2))
                overlap.extend((p+2, p, p+1))
            else:
                coeff.extend(p+ang+m for m in order)
                overlap.extend(p+ang+m for m in order)
            sign.extend(-1 if abs(m) >= 3 else 1 for m in order)
    return np.asarray(coeff), np.asarray(overlap), np.asarray(sign)


def _norm(ang, exps):
    # Common primitive prefactor of s, x, xy, xyz, xxyz, respectively.
    return (2*exps/np.pi)**.75 * (4*exps)**(.5*ang) / (np.sqrt(3) if ang == 4 else 1)


def _check_array(a, shape, name):
    if a.shape != shape or a.dtype.kind != 'f' or not np.isfinite(a).all():
        raise ValueError(f'expected real finite {name} of shape {shape}')


def _check_close(a, b, name, tol):
    if not np.allclose(a, b, atol=tol, rtol=0):
        raise ValueError(f'inconsistent {name}, max error {np.max(np.abs(a-b)):.3g}')


@dataclass
class Interface:
    """Full restricted KS orbitals and integrals. Energies are in hartree.

    `bkji[i*(i+1)//2+j, Q]` is B_ij^Q (i >= j). Its row Gram matrix
    contains the fitted two-electron integrals in chemists' notation.
    `hcore` is in the MO basis and `overlap` is in the AO basis.
    """
    mol: gto.Mole
    e_tot: float
    mo_coeff: np.ndarray
    mo_energy: np.ndarray
    hcore: np.ndarray
    overlap: np.ndarray
    bkji: np.ndarray
    conv_tol: float
    masses: np.ndarray
    fragments: np.ndarray
    auxmol: gto.Mole | None = None

    @property
    def nocc(self):
        return self.mol.nelectron // 2

    @property
    def naux(self):
        return self.bkji.shape[1]

    def validate(self):
        """Check dimensions, AO metric and the independent one-electron integrals."""
        _ao_map(self.mol)
        n = self.mol.nao
        if not (0 < self.nocc <= n and np.isfinite(self.e_tot)
                and np.isfinite(self.conv_tol) and self.conv_tol > 0):
            raise ValueError('invalid closed shell, SCF energy or threshold')
        if self.bkji.ndim != 2 or self.naux <= 0:
            raise ValueError('missing RI-C factors')
        if self.auxmol is not None:
            if (self.auxmol.nao != self.naux or self.auxmol.cart or
                    not np.array_equal(self.auxmol.atom_charges(), self.mol.atom_charges())):
                raise ValueError('RI-C auxiliary basis mismatch')
            _check_close(self.auxmol.atom_coords(), self.mol.atom_coords(), 'auxiliary centres', 1e-9)
        _check_array(self.bkji, (n*(n+1)//2, self.naux), 'RI-C factors')
        _check_array(self.mo_energy, (n,), 'orbital energies')
        _check_array(self.masses, (self.mol.natm,), 'atomic masses')
        if (np.any(self.masses <= 0) or self.fragments.shape != self.masses.shape
                or self.fragments.dtype.kind not in 'iu'):
            raise ValueError('invalid masses or fragment labels')
        for name in ('mo_coeff', 'hcore', 'overlap'):
            _check_array(getattr(self, name), (n, n), name)
        c = self.mo_coeff
        _check_close(self.overlap, self.mol.intor_symmetric('int1e_ovlp'), 'AO overlap', 2e-7)
        _check_close(c.T @ self.overlap @ c, np.eye(n), 'orbital metric', 2e-7)
        _check_close(self.hcore, c.T @ scf.hf.get_hcore(self.mol) @ c, 'MO hcore', 2e-6)

    def max_eri_error(self, auxbasis=None, *, block=128):
        """Recompute RI-C with a known auxiliary basis, compare all (ij|kl).

        Defaults to the embedded auxiliary basis if available. Also checks
        pairing of same-sized files. Cost is quartic in MOs times naux.
        """
        if not isinstance(block, int) or block < 1:
            raise ValueError('block must be a positive integer')
        if auxbasis is None and self.auxmol is not None:
            auxbasis = self.auxmol.basis
        ref = _fit(self.mol, self.mo_coeff, auxbasis, 'cpu')
        b = self.bkji
        if b.shape != ref.shape:
            raise ValueError('incompatible auxiliary basis dimensions')
        return float(max(np.max(np.abs(b[i:i+block] @ b.T - ref[i:i+block] @ ref.T))
                         for i in range(0, len(b), block)))


def _fit(mol, c, auxbasis, backend):
    if not auxbasis:
        raise ValueError('an explicit RI-C auxiliary basis is required')
    if backend == 'gpu':
        import cupy as xp
    elif backend == 'cpu':
        xp = np
    else:
        raise ValueError("backend must be 'cpu' or 'gpu'")
    n = mol.nao
    engine = df.DF(mol, auxbasis=auxbasis)
    naux = engine.get_naoaux()
    out = np.empty((n*(n+1)//2, naux))
    c = xp.asarray(c)
    i, j = xp.tril_indices(n)
    start = 0
    for block in engine.loop():
        mo = c.T @ xp.asarray(lib.unpack_tril(block)) @ c
        out[:, start:start+len(block)] = host(mo[:, i, j]).T
        start += len(block)
    if start != naux:
        raise ValueError('inconsistent RI-C rank')
    return out


def from_rks(mf, auxbasis, *, backend='cpu', include_aux=True):
    """Transform a converged canonical RKS/BHLYP result with a separate RI-C fit.

    PySCF's functional name is `bhandhlyp`. GPU4PySCF SCF inputs are
    supported. With backend='gpu', AO to MO transformation runs on CuPy
    and the fitted AO integrals and final interface arrays reside on CPU.
    """
    if not getattr(mf, 'converged', False):
        raise ValueError('converge RKS before exporting DFT/MRCI data')
    if getattr(mf, 'xc', None) is None:
        raise ValueError('RKS/BHLYP required')
    if hasattr(mf.mo_coeff, '__cuda_array_interface__'):
        mf = mf.to_cpu()
    mol = mf.mol
    _ao_map(mol)
    xc = dft.libxc.parse_xc(mf.xc)
    if (xc not in (dft.libxc.parse_xc('bhandhlyp'),
                   dft.libxc.parse_xc('0.5*HF+0.5*B88,LYP'))
            or getattr(mf, 'disp', None)):
        raise ValueError("RKS/BHLYP required (PySCF xc='bhandhlyp')")
    c, eps = np.asarray(mf.mo_coeff), np.asarray(mf.mo_energy)
    n = mol.nao
    _check_array(c, (n, n), 'restricted MO coefficients')
    _check_array(eps, (n,), 'restricted orbital energies')
    if not np.array_equal(mf.mo_occ, 2*(np.arange(n) < mol.nelectron//2)):
        raise ValueError('orbital occupations must be closed-shell, occupied first')
    h = c.T @ np.asarray(mf.get_hcore()) @ c
    result = Interface(mol, float(mf.e_tot), c.copy(), eps.copy(), h,
                       np.asarray(mf.get_ovlp()), _fit(mol, c, auxbasis, backend),
                       float(mf.conv_tol), mol.atom_mass_list(isotope_avg=True),
                       np.zeros(mol.natm, dtype=int),
                       df.addons.make_auxmol(mol, auxbasis) if include_aux else None)
    result.validate()
    return result


def _paths(prefix):
    prefix = str(prefix).removesuffix(_SUFFIX)
    return Path(prefix + _SUFFIX), Path(prefix + '.bkji')


def _matrix_text(name, a, width):
    lines = ['$' + name]
    for p in range(0, len(a), width):
        lines.append(' ' if width == 5 else '')
        sep = ' ' if width == 5 else ''
        for row in a[:, p:p+width]:
            lines.append(''.join(f'{x:24.16E}' + sep for x in row))
    lines.append((' ' if width == 5 else '') + '$END\n')
    return lines


def _shell_lines(mol):
    text = []
    for i, (start, stop, _, _) in enumerate(mol.aoslice_by_atom()):
        if i:
            text.append('$$')
        for b in range(start, stop):
            ang, exps = mol.bas_angular(b), mol.bas_exp(b)
            if ang >= len(_ANG):
                raise ValueError('DFT/MRCI file conversion supports shells through g')
            for coeff in mol.bas_ctr_coeff(b).T:
                text.append(f'{2*ang+1:2d} {_ANG[ang]} 1.0 ')
                for a, x in zip(exps, coeff * _norm(ang, exps)):
                    text.append(f'{a:27.16f}{x:25.16f}')
    return text


def _format(info):
    mol = info.mol
    cidx, sidx, sign = _ao_map(mol)
    c = info.mo_coeff[cidx] * sign[:, None]
    s = info.overlap[np.ix_(sidx, sidx)] * sign[:, None] * sign
    text = ['#', '# DFT/MRCI interface file from Electrolites', '#',
            '$TOTAL_ENERGY', f'{info.e_tot:20.16f}', '', '$COORDINATES', _HEADER]
    for i, coord in enumerate(mol.atom_coords()):
        text.append(f'{i:4d} {mol.atom_pure_symbol(i):<3}{mol.atom_charge(i):5d}'
                    f'{info.fragments[i]:5d}{info.masses[i]:10.3f}' +
                    ''.join(f'{x:27.15f}' for x in coord))
    text += ['$END', '', '$NUCLEAR_REPULSION', f'{mol.energy_nuc():25.16f}',
             '$END', '', '$BASIS']
    text += _shell_lines(mol)
    text += ['$END', '', '$ECP', '$END', '']
    if info.auxmol is not None:
        text += ['$AUXBASIS '] + _shell_lines(info.auxmol) + ['$END', '']
    text += ['$SCF',
             f'NEL                         =\t{mol.nelectron}',
             f'NCLOSED                     =\t{info.nocc}',
             f'TOLE                        =\t{info.conv_tol:20.12e}',
             f'NBASIS                      =\t{mol.nao}',
             f'NAUX                        =\t{info.naux}',
             'DFT-Exchange Functional     = _X_BECKE',
             'DFT-Correlation Functional  = _C_LYP',
             'DFT-Fraction-HFX            =  0.500000', '$END', '']
    text += _matrix_text('MOLECULAR_ORBITAL_COEFFICIENTS', c, 5)
    text.append('$INDEX_ENERGY_OCC_IRREP')
    for i, eps in enumerate(info.mo_energy):
        text.append(f'{i}\t{eps:20.16f}\t{2.*(i < info.nocc):20.16f}\t0')
    text.append('$END\n')
    text += _matrix_text('ONE_ELECTRON_MATRIX', info.hcore, 6)
    text += _matrix_text('OVERLAP_MATRIX', s, 6)
    return '\n'.join(text)


def write_interface(prefix, info):
    """Write prefix.DFTMRCI.inp and prefix.bkji. Return their paths."""
    info.validate()
    txt, binary = _paths(prefix)
    text = _format(info)
    with binary.open('wb') as f:
        np.array([info.mol.nao, info.naux], dtype='<i4').tofile(f)
        info.bkji.astype('<f8', copy=False).tofile(f)
    txt.write_text(text, encoding='ascii')
    return txt, binary


def _sections(text):
    sections = {}
    key = None
    for row in text.splitlines():
        row = row.strip()
        if not row or row.startswith('#'):
            continue
        if row == '$END':
            if key is None:
                raise ValueError('unexpected $END')
            key = None
        elif row.startswith('$') and row != '$$':
            # ORCA terminates TOTAL_ENERGY with the next section header.
            if key not in (None, 'TOTAL_ENERGY') or row[1:] in sections:
                raise ValueError('unterminated or duplicate section before ' + row)
            key = row[1:]
            sections[key] = []
        elif key is None:
            raise ValueError('data outside interface sections')
        else:
            sections[key].append(row)
    required = {'TOTAL_ENERGY', 'COORDINATES', 'NUCLEAR_REPULSION', 'BASIS', 'ECP',
                'SCF', 'MOLECULAR_ORBITAL_COEFFICIENTS', 'INDEX_ENERGY_OCC_IRREP',
                'ONE_ELECTRON_MATRIX', 'OVERLAP_MATRIX'}
    if key is not None or set(sections) - {'AUXBASIS'} != required:
        raise ValueError('incomplete or unknown interface sections')
    return sections


def _basis(rows):
    blocks = [[]]
    for row in rows:
        if row == '$$':
            blocks.append([])
            continue
        fields = row.split()
        if len(fields) == 3 and fields[1] in tuple(_ANG):
            ang = _ANG.index(fields[1])
            if (int(fields[0]) != 2*ang+1 or float(fields[2]) != 1 or
                    (blocks[-1] and blocks[-1][-1][0] > ang)):
                raise ValueError('invalid shell header or ordering')
            blocks[-1].append([ang])
        elif len(fields) == 2 and blocks[-1]:
            a, x = map(float, fields)
            if not (a > 0 and np.isfinite(a) and np.isfinite(x)):
                raise ValueError('invalid Gaussian primitive')
            shell = blocks[-1][-1]
            shell.append([a, x/_norm(shell[0], a)])
        else:
            raise ValueError('unknown basis entry')
    if any(not atom or any(len(sh) < 2 for sh in atom) for atom in blocks):
        raise ValueError('empty atom basis or shell')
    return blocks


def _molecule(sections, nel):
    if sections['ECP']:
        raise ValueError('ECP interface data are unsupported')
    atoms, basis, masses, fragments = [], {}, [], []
    shells = _basis(sections['BASIS'])
    coords = sections['COORDINATES'][1:]
    if len(coords) != len(shells):
        raise ValueError('missing coordinates or basis')
    for i, row in enumerate(coords):
        no, symbol, z, frag, mass, x, y, zc = row.split()
        if int(no) != i or gto.charge(symbol) != int(z) or int(z) <= 0:
            raise ValueError('invalid atom index or charge')
        name = symbol + str(i)
        atoms.append((name, tuple(map(float, [x, y, zc]))))
        basis[name] = shells[i]
        masses.append(float(mass))
        fragments.append(int(frag))
    charge = sum(gto.charge(a[0]) for a in atoms) - nel
    mol = gto.M(atom=atoms, basis=basis, charge=charge, unit='Bohr', verbose=0)
    return mol, np.array(masses), np.array(fragments)


def _matrix(rows, n, width):
    if len(rows) != n*((n+width-1)//width):
        raise ValueError('wrong row count in interface matrix')
    out = np.empty((n, n))
    for j in range(0, n, width):
        i = (j//width)*n
        data = np.asarray([s.split() for s in rows[i:i+n]], dtype=float)
        if data.shape != out[:, j:j+width].shape:
            raise ValueError('wrong column count in interface matrix')
        out[:, j:j+width] = data
    return out


def _read_bkji(path, n, naux):
    count = n*(n+1)//2 * naux
    if naux <= 0 or path.stat().st_size != 8 + count*8:
        raise ValueError('wrong BKJI file size')
    with path.open('rb') as f:
        if np.fromfile(f, dtype='<i4', count=2).tolist() != [n, naux]:
            raise ValueError('BKJI dimensions disagree with text interface')
        return np.fromfile(f, dtype='<f8').reshape(-1, naux)


def read_interface(prefix):
    """Read ORCA 7 or Electrolites files and validate the one-body data.

    For a separate check of the RI factors, call `max_eri_error(auxbasis)`.
    """
    txt, binary = _paths(prefix)
    s = _sections(txt.read_text(encoding='ascii'))
    (energy,) = s['TOTAL_ENERGY']
    (enuc,) = s['NUCLEAR_REPULSION']
    fields = dict(tuple(x.strip() for x in row.split('=')) for row in s['SCF'])
    try:
        n, naux, nel, nocc = (int(fields[k]) for k in ('NBASIS', 'NAUX', 'NEL', 'NCLOSED'))
        tol = float(fields['TOLE'])
        if (fields['DFT-Exchange Functional'] != '_X_BECKE' or
                fields['DFT-Correlation Functional'] != '_C_LYP' or
                float(fields['DFT-Fraction-HFX']) != .5 or nel != 2*nocc):
            raise ValueError('expected closed-shell BHLYP interface data')
    except KeyError as exc:
        raise ValueError('incomplete SCF header') from exc
    mol, masses, fragments = _molecule(s, nel)
    if mol.nao != n:
        raise ValueError('basis size differs from the SCF header')
    _check_close(mol.energy_nuc(), float(enuc), 'nuclear repulsion', 1e-7)
    table = np.array([row.split() for row in s['INDEX_ENERGY_OCC_IRREP']], dtype=float)
    if (table.shape != (n, 4) or not np.array_equal(table[:, 0], np.arange(n))
            or not np.array_equal(table[:, 2], 2*(np.arange(n) < nocc))
            or np.any(table[:, 3] != 0)):
        raise ValueError('expected consecutive closed-shell C1 orbital data')
    cidx, sidx, sign = _ao_map(mol)
    c = _matrix(s['MOLECULAR_ORBITAL_COEFFICIENTS'], n, 5)
    c = (c * sign[:, None])[np.argsort(cidx)]
    overlap = _matrix(s['OVERLAP_MATRIX'], n, 6)
    inv = np.argsort(sidx)
    overlap = (overlap * sign[:, None] * sign)[np.ix_(inv, inv)]
    h = _matrix(s['ONE_ELECTRON_MATRIX'], n, 6)
    auxmol = None
    if 'AUXBASIS' in s:
        aux = _basis(s['AUXBASIS'])
        if len(aux) != mol.natm:
            raise ValueError('wrong number of auxiliary basis entries')
        auxmol = df.addons.make_auxmol(mol, {mol.atom_symbol(i): sh for i, sh in enumerate(aux)})
    result = Interface(mol, float(energy), c, table[:, 1].copy(), h, overlap,
                       _read_bkji(binary, n, naux), tol, masses, fragments, auxmol)
    result.validate()
    return result
