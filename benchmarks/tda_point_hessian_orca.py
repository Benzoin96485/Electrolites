"""Matched singlet Freq, NumFreq and EnGrad checks using only ORCA states.

With no arguments inspect the stored 7.0.0 matrices. See M3_TDA_POINT_HESSIAN.md
for a fresh replay including the ground-state controls and root overlaps.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from .tda_cpcm_orca import DATA, inputs as archive_inputs, root_character

ROOTS = ('hf-s1-False', 'hf-s2-False')
SCF = 'hf-scf'


def inputs():
    """Retain the original fixed decks. Delete just %tddft for the SCF pair."""
    for name, deck in archive_inputs():
        surface, tag = name.split('/')
        key, kind = tag.rsplit('-', 1)
        if surface == 'fixed' and key in ROOTS:
            yield tag, deck
            if key == ROOTS[0] and kind in ('freq', 'num'):
                yield SCF+'-'+kind, re.sub(r'%tddft\n.*?\nend\n', '', deck, flags=re.S)


def _residuals(h, xyz, g):
    """Nonstationary rotation test using the matching state's total gradient."""
    rotation = max(abs(h @ np.cross(a, xyz).ravel()-np.cross(a, g.reshape(3, 3)).ravel()).max()
                   for a in np.eye(3))
    return dict(translation=abs(h.reshape(3, 3, -1).sum(axis=0)).max(),
                rotation=rotation, skew=abs(h-h.T).max())


def _report(key, xyz, freq, num, g, e=()):
    d = freq-num
    i, j = np.unravel_index(abs(d).argmax(), d.shape)
    axis = DATA['axis']
    r = dict(case=key, worst=[int(i), int(j)], signed=d[i, j], rms=np.sqrt(np.mean(d*d)),
             freq_yy=freq[axis, axis], num_yy=num[axis, axis],
             freq=_residuals(freq, xyz, g[0]), num=_residuals(num, xyz, g[0]))
    if key != SCF:
        r['stencils'] = []
        for h in DATA['steps']:
            if h > 0:
                p, m = DATA['steps'].index(h), DATA['steps'].index(-h)
                col = (g[p]-g[m])/(2*h)
                r['stencils'].append(dict(step=h, grad_yy=col[axis],
                                          energy_yy=((e[p]-e[0])+(e[m]-e[0]))/h**2,
                                          column_delta=abs(col-num[:, axis]).max()))
    return r


def archive():
    from .cas_xray import molecule
    for key in ROOTS:
        r = DATA['cases']['fixed'][key]
        xyz = molecule(r['input'], 'def2-svp').atom_coords()
        yield _report(key, xyz, np.array(r['Freq']['hessian']), np.array(r['NumFreq']['hessian']),
                      np.array(r['gradients']), r['energies'])


def _gradient(folder, xyz, energy):
    text = (folder/'calc.engrad').read_text()
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith('#')]
    if 'gradient in Eh/bohr' not in text or 'coordinates in Bohr' not in text or int(lines[0]) != 3:
        raise ValueError(f'expected three Cartesian gradients in {folder}')
    atoms = np.array([line.split() for line in lines[11:]], float)
    np.testing.assert_array_equal(atoms[:, 0], [8, 1, 1])
    np.testing.assert_allclose(atoms[:, 1:], xyz, rtol=0, atol=5.1e-8)
    np.testing.assert_allclose(float(lines[1]), energy, rtol=0, atol=1.e-10)
    return np.array(lines[2:11], float)


def _hessian(folder, xyz, ground):
    from .vpt2_zpe import _read_hessian
    path = folder/'calc.hess'
    coords, h = _read_hessian(path)
    atoms = path.read_text().split('$atoms')[1].split('$')[0].strip().splitlines()[1:]
    if [line.split()[0] for line in atoms] != ['O', 'H', 'H'] or h.shape != (9, 9):
        raise ValueError(f'unexpected atom order or dimension in {path}')
    # The ground-state Freq writer uses a translated origin.
    if ground:
        coords = coords-coords[0]+xyz[0]
    np.testing.assert_allclose(coords, xyz, rtol=0, atol=2.e-12)
    return h


def _state(folder, deck, output, mol, excitation):
    """Read the selected root exported by orca_2json, including its MO frame."""
    from .cas_xray import orbitals
    info = root_character(deck, output)
    data = json.loads((folder/'calc.json').read_text())
    td, = data['Molecule']['TD-DFT']
    if (td['Multiplicity'] != 1 or td['TDA'] != 'ON' or td['OrbWin'] != [0, 4, 5, 23]
            or f"S{td['IRoot']}" != info['root'] or f"IROOT {td['IRoot']}" not in output
            or 'LR-CPCM (non-equilibrium)' not in output
            or abs(td['Energy']-info['energy']) > 5.1e-7 or abs(td['Energy']-excitation) > 1.e-9):
        raise ValueError(f'unexpected state or energy in {folder}')
    x = np.asarray(td['X'][1:])
    np.testing.assert_allclose(np.linalg.norm(x), 1., rtol=0, atol=1.e-8)
    return (mol, orbitals(mol, data), x/np.sqrt(2)), info


def _overlap(left, right):
    from pyscf import gto
    from electrolites._ic_subspace import _singles
    mol, c, x = left
    moved, b, y = right
    s = c.T @ gto.intor_cross('int1e_ovlp', mol, moved) @ b
    return abs(np.sum(x*_singles(s, 5, True)(y)))


def audit(path):
    """Reread every input and output. The stored Hessians never enter this calculation."""
    from .cas_xray import molecule
    hess, grad, energies, states, info = {}, {}, {}, {}, {}
    for tag, deck in inputs():
        folder = path/tag
        key, kind = tag.rsplit('-', 1)
        out = (folder/'calc.out').read_text()
        if ((folder/'calc.inp').read_text() != deck or 'Program Version 7.0.0' not in out
                or 'ORCA TERMINATED NORMALLY' not in out
                or not re.search(r'Cavity surface points\s+\.\.\.\s+238\b', out)):
            raise ValueError(f'expected the original 7.0.0 deck and completed calculation in {folder}')
        mol = molecule(deck, 'def2-svp')
        xyz = mol.atom_coords()
        e = energies[tag] = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+([-\d.]+)', out)[-1])
        e0 = float(re.search(r'Total Energy\s+:\s+([-\d.]+) Eh', out)[1])
        if key != SCF:
            states[tag], info[tag] = _state(folder, deck, out, mol, e-e0)
        else:
            np.testing.assert_allclose(e, e0, rtol=0, atol=1.e-9)
        if kind != 'freq':
            grad[tag] = _gradient(folder, xyz, e)
        if kind in ('num', 'freq'):
            hess[tag] = _hessian(folder, xyz, key == SCF)
            if kind == 'num':
                markers = ('ORCA NUMERICAL FREQUENCIES', '2.000e-03 bohr')
            elif key == SCF:
                markers = ('SCF Hessian',)
            else:
                markers = ('EXCITED STATE HESSIAN', 'GEOMETRIC PERTURBATIONS CP-TDDFT equations',
                           'CPCM-Hessian')
            expected = 'YES' if key == SCF and kind == 'freq' else 'NO'
            if (not all(m in out for m in markers)
                    or not re.search(r'SCF Hessian\s+\.\.\.\s+'+expected, out)):
                raise ValueError(f'unexpected Hessian driver in {folder}')

    xyz = states[ROOTS[0]+'-0'][0].atom_coords()
    for key, other in (ROOTS, ROOTS[::-1]):
        tags = [f'{key}-{i}' for i in range(len(DATA['steps']))]
        g = np.array([grad[t] for t in tags])
        np.testing.assert_allclose(g[0], grad[key+'-num'], rtol=0, atol=1.e-8)
        r = _report(key, xyz, hess[key+'-freq'], hess[key+'-num'], g, [energies[t] for t in tags])
        for kind in ('freq', 'num'):
            tags.append(key+'-'+kind)
            np.testing.assert_allclose(energies[tags[-1]], energies[tags[0]], rtol=0, atol=1.e-9)
        r.update(min_overlap=min(_overlap(states[tags[0]], states[t]) for t in tags),
                 max_cross=max(_overlap(states[other+'-0'], states[t]) for t in tags),
                 min_gap=min(info[t]['gap'] for t in tags),
                 min_weight=min(info[t]['weight'] for t in tags))
        yield r
    yield _report(SCF, xyz, hess[SCF+'-freq'], hess[SCF+'-num'], [grad[SCF+'-num']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--write', type=Path, help='write the 20 inputs to a new directory')
    group.add_argument('--audit', type=Path, help='replay fresh ORCA output including calc.json')
    args = parser.parse_args()
    if args.write:
        args.write.mkdir(parents=True)
        for name, inp in inputs():
            folder = args.write/name
            folder.mkdir()
            (folder/'calc.inp').write_text(inp)
    else:
        for result in (audit(args.audit) if args.audit else archive()):
            print(json.dumps(result, allow_nan=False))
