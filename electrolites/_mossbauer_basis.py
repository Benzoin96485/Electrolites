"""All-electron Fe CP(PPP) or TZVP and matching Ahlrichs TZVP ligand functions."""
from hashlib import sha256

import numpy as np
from pyscf import gto


def _cp_ppp():
    """Fe CP(PPP), [17s 7p 3d 1f], 60 spherical AOs. See docs/M3_MOSSBAUER.md."""
    # Decontract the s space and extend it inward by a geometric series.
    s = [350644.12607, 52557.104477, 11962.157603, 3389.2987902,
         1109.9409814, 406.75892124, 161.55419196, 65.67521118, 16.425713224,
         7.093028178, 2.1594285091, .8477134907, .1107949621, .0413168043]
    exponents = [s[0]*2.5**n for n in (3, 2, 1)] + s
    return [[0, [e, 1.]] for e in exponents] + [
        [1, [1953.6045319, .0219391982003032], [463.29314066, .180164896602490],
         [149.67493331, .861977524011913]],
        [1, [56.707112031, .247692604790464], [23.341028866, .461100829882248],
         [10.011393164, .402216204084515]],
        [1, [4.156401958, 1.]], [1, [1.6369582567, 1.]], [1, [.6037629747, 1.]],
        [1, [.134915, 1.]], [1, [.041843, 1.]],
        [2, [38.966442392, .0578236554030678], [10.798970877, .308219303716353],
         [3.6129748398, .765470170440612]],
        [2, [1.2130285825, 1.]], [2, [.3652397846, 1.]], [3, [2.5, 1.]],
    ]


# Single d polarization exponents on the Ahlrichs TZV radial basis.
_POL = {'B': .5, 'C': .8, 'N': 1., 'O': 1.2, 'F': 1.4,
        'Si': .35, 'P': .45, 'S': .55, 'Cl': .65, 'Br': .389}


def _tzvp(symb):
    if symb == 'Fe':
        # The original TZVP radial parameters used by ORCA have eight
        # decimal places. Rounding *after* normalizing the contraction
        # changes the Fe contact density measurably.
        parent = gto.basis.load('tzv', symb)
        shells = [[ell, *[[round(x, 8) for x in row] for row in rows]]
                  for ell, *rows in parent]
        return shells+[[1, [.134915, 1.]]]
    if symb == 'H':
        return gto.basis.load('def2-tzvp', 'H')
    return gto.basis.load('tzv', symb)+[[2, [_POL[symb], 1.]]]


def romelt_basis(ligand_basis='TZVP', *, fe_basis='CP(PPP)'):
    """Basis dictionary for pyscf.gto.M, with CP(PPP) or TZVP on Fe.

    TZVP ligand support covers H, B, C, N, O, F, Si, P, S, Cl and Br.
    The unpolarized parent is PySCF's TZV. Def2-TZVPP uses PySCF's
    library. Check the chemical scope of the calibration separately.
    """
    key = ligand_basis.upper()
    if fe_basis.upper() not in ('CP(PPP)', 'TZVP'):
        raise ValueError('choose CP(PPP) or TZVP for nonrelativistic Fe')
    iron = _cp_ppp() if fe_basis.upper() == 'CP(PPP)' else _tzvp('Fe')
    if key == 'TZVP':
        return {'Fe': iron, **{s: _tzvp(s) for s in ('H', *_POL)}}
    if key == 'DEF2-TZVPP':
        return {'Fe': iron, 'default': 'def2-tzvpp'}
    raise ValueError('choose TZVP or def2-TZVPP ligand basis')


def _matches(shells, env, ref, tol):
    b, e = gto.mole.make_bas_env(sorted(ref, key=lambda v: v[0]))
    return np.array_equal(shells, b) and np.allclose(env, e, rtol=tol, atol=1.e-10)


def _basis_name(mol, k):
    atom = mol.atom_symbol(k)
    symb = mol.atom_pure_symbol(k)
    actual = mol._basis.get(atom, mol._basis.get(symb))
    b, e = gto.mole.make_bas_env(actual)
    if symb == 'Fe':
        if _matches(b, e, _cp_ppp(), 1.e-9):
            return 'CP(PPP)'
        if _matches(b, e, _tzvp('Fe'), 1.e-9):
            return 'TZVP'
    elif symb == 'H' or symb in _POL:
        # ORCA rounds several exponents and coefficients to 8 decimals.
        if _matches(b, e, _tzvp(symb), 3.e-5):
            return 'TZVP'
    spec = mol.basis
    if isinstance(spec, dict):
        spec = spec.get(atom, spec.get(symb, spec.get('default')))
    if isinstance(spec, str) and spec.upper() not in ('CP(PPP)', 'TZVP'):
        return spec.upper()
    # Distinguish explicit radial bases in custom protocols.
    digest = sha256(b.tobytes()+e.tobytes()).hexdigest()[:16]
    return f'{symb}-custom-{digest}'


def basis_labels(mol, sites):
    ligands = set()
    fe = set()
    seen = set()
    for k in range(mol.natm):
        is_fe = mol.atom_pure_symbol(k) == 'Fe'
        if is_fe and k not in sites:
            continue
        symbol = mol.atom_symbol(k)
        if symbol in seen:
            continue
        seen.add(symbol)
        (fe if is_fe else ligands).add(_basis_name(mol, k))
    if len(fe) != 1:
        raise ValueError('analyze sites with different Fe basis sets separately')
    return fe.pop(), '+'.join(sorted(ligands)) or 'NONE'
