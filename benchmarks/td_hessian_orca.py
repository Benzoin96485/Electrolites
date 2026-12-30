"""ORCA 7 full TDHF Cartesian total-energy, force, dipole and NumFreq controls."""
import json
from pathlib import Path
import re

import numpy as np

from .tda_ir_orca import BOHR, MINIMA as TDA_MINIMA, inputs as tda_inputs

DATA = Path(__file__).with_name('data')/'td_hessian_orca7.json'
MINIMA = {1: 3.599408150406679, 4: 3.6177948891561997}
CASES = ('lih-s1', 'lih-s4', 'water-s1', 'water-s2', 'water-t1')
STEPS = (4, 2, 1)


def inputs():
    """Nuclear displacement and uniform field at fixed laboratory origin."""
    base = dict(tda_inputs())
    for name in CASES:
        state = int(name[-1])
        lih = name.startswith('lih')
        axis = 5 if lih else 1
        raw = base[name+'-num1'].replace('TDA true', 'TDA false')
        if lih:
            # With eight roots the initial trial vectors span all 24
            # pairs. Smaller spaces can stall after Davidson restarts.
            raw = raw.replace(' NRoots 6', ' NRoots 8')
            raw = raw.replace(f'{TDA_MINIMA[state]*BOHR:.14f}', f'{MINIMA[state]*BOHR:.14f}')
        deck = raw.replace(' NumFreq ', ' EnGrad ').replace('%freq\n Increment 0.001\nend\n', '')
        head, xyz = deck.split('* xyz 0 1\n')
        for g in (0, -4, 4, -2, 2, -1, 1):
            lines = xyz.splitlines()
            a, k = divmod(axis, 3)
            fields = lines[a].split()
            fields[k+1] = f'{float(fields[k+1])+g*.001*BOHR:.14f}'
            lines[a] = ' '.join(fields)
            body = '* xyz 0 1\n'+'\n'.join(lines)+'\n'
            yield f'{name}-g{g}', head+body
            for h in (STEPS if g == 0 else (abs(g),) if lih else ()):
                for f in (h, -h):
                    values = ['0']*3
                    values[k] = f'{f*.0001:.7f}'
                    field = ' EField '+','.join(values)+'\n EFieldOrigin 0,0,0\n'
                    yield f'{name}-f{f}-g{g}', head.replace('%scf\n', '%scf\n'+field)+body
        if lih or name == 'water-s1':
            yield name+'-ground', deck.split('%tddft')[0].replace(' EnGrad ', ' Freq ')+'* xyz 0 1\n'+xyz
        yield name+'-num1', raw
        yield name+'-num2', raw.replace(' Increment 0.001', ' Increment 0.002')


def _state(folder, mol, sector, mult, index):
    """Check the paired X+Y, X-Y records against independent property data."""
    from .cas_xray import orbitals

    data = json.loads((folder/'calc.json').read_text())
    c = orbitals(mol, data)
    n = mol.nelectron//2
    nr = len(sector)
    count = nr*(2 if mult == 1 else 4)
    dtype = np.dtype([('labels', '<6i4'), ('energy', '<2f8'), ('a', '<f8', (n, mol.nao-n))])
    raw = (folder/'calc.cis').read_bytes()
    header = [count, 0, n-1, n, mol.nao-1, -1, -1, -1, -1]
    if len(raw) != 36+count*dtype.itemsize or list(np.frombuffer(raw, '<i4', 9)) != header:
        raise ValueError(f'{folder}: unsupported full TD vector layout')
    rows = np.frombuffer(raw, dtype, offset=36)
    # In these singlet files the first nr energy slots are in root
    # order even though the amplitude records alternate P and M.
    # For triplets JSON can select S1. The second half of the binary
    # records has both energies and amplitudes in paired order.
    selected = rows[-2*nr:]
    plus, minus = selected['a'][::2], selected['a'][1::2]
    gram = plus.reshape(nr, -1) @ minus.reshape(nr, -1).T
    energies = selected['energy'][:, 0]
    if (not np.all(selected['labels'][:, 2] == mult)
            or not np.allclose(gram, np.eye(nr), rtol=0., atol=1.e-8)):
        raise ValueError(f'{folder}: inconsistent spin or normalization')
    if mult == 1:
        state, = data['Molecule']['TD-DFT']
        if (state['TDA'] != 'OFF' or state['IRoot'] != index+1 or state['Multiplicity'] != mult
                or state['OrbWin'] != header[1:5] or abs(state['Energy']-sector[index]) > 1.e-10
                or np.max(abs(plus[index]-state['X+Y'])) > 1.e-8
                or np.max(abs(minus[index]-state['X-Y'])) > 1.e-8):
            raise ValueError(f'{folder}: inconsistent singlet export')
        energies = energies[:nr]
    else:
        sector = np.repeat(sector, 2)
    if not np.allclose(energies, sector, rtol=0., atol=1.e-10):
        raise ValueError(f'{folder}: inconsistent sector energies')
    return mol, c, plus, minus


def _probe(folder, deck, mol, ground, energy, root):
    from .tda_response_orca import _moments
    from .triplet_cpcm_orca import _properties

    mult = 1 if root[0] == 's' else 3
    index = int(root[1])-1
    lines = (folder/'calc.engrad').read_text().strip().splitlines()
    values = [float(v) for v in lines if not v.startswith('#') and len(v.split()) == 1]
    xyz = np.array([line.split()[1:] for line in lines[-mol.natm:]], float)
    if (len(values) != 2+3*mol.natm or values[0] != mol.natm or abs(energy-values[1]) > 1.e-11
            or np.max(abs(mol.atom_coords()-xyz)) > 5.1e-8):
        raise ValueError(f'{folder}: energy or geometry mismatch')
    e, sector = _properties(folder, mult, index+1, 'RPA', ground, values)
    if len(sector) != int(re.search(r' NRoots (\d+)', deck)[1]):
        raise ValueError(f'{folder}: incomplete roots')
    gap = float(np.min(abs(np.delete(sector, index)-sector[index])))
    state = _state(folder, mol, sector, mult, index)
    return state, dict(energy=e, gap=gap, gradient=values[2:], dipole=_moments(folder, deck, mode='RPA'))


def audit(path, *, jobs=None):
    """Re-read all jobs including same-spin state tracking across displacements."""
    from pyscf import gto
    from electrolites._ic_subspace import _singles
    from .cas_xray import molecule
    from .tda_ir_orca import _job, _modes
    from .vpt2_zpe import _read_hessian

    rows = {}
    for label, deck in inputs() if jobs is None else jobs:
        _, root, tag = label.split('-', 2)
        index = int(root[-1])-1
        folder = Path(path)/label
        selected = None if tag == 'ground' else root
        text, energy, ground = _job(folder, deck, selected)
        mol = molecule(deck, 'def2-svp')
        if ' EnGrad ' not in deck:
            row = _modes(folder, deck, text, energy, mol, selected)
            row['hessian'] = _read_hessian(folder/'calc.hess')[1].tolist()
        else:
            (m, c, p, q), row = _probe(folder, deck, mol, ground, energy, root)
            if tag == 'g0':
                left, c0, p0, q0 = m, c, p[index], q[index]
            cross = gto.intor_cross('int1e_ovlp', left, m)
            project = _singles(c0.T @ cross @ c, m.nelectron//2, root[0] == 's')
            values = .25*abs(np.einsum('ia,kia->k', p0, project(q))
                             + np.einsum('ia,kia->k', q0, project(p)))
            if values.argmax() != index or values[index] < .95:
                raise ValueError(f'{folder}: displaced root mismatch {values}')
            row.update(overlap=float(values[index]), other=float(np.max(np.delete(values, index))))
        rows[label] = row
    return rows


def archive():
    return json.loads(DATA.read_text())


def derivatives(rows, name, step, *, increment=.001, center=None, mixed=None):
    """One column from independent ORCA energies, gradients and dipoles."""
    dr, df = step*increment, step*.0001
    nuclear = [rows[f'{name}-g{i}'] for i in (step, -step)]
    field = [rows[f'{name}-f{i}-g0'] for i in (step, -step)]
    energy = rows[(center or name)+'-g0']['energy']

    def first(pair, key, h):
        return (np.array(pair[0][key])-pair[1][key])/(2*h)

    def second(pair, h):
        return (pair[0]['energy']+pair[1]['energy']-2*energy)/h**2

    result = dict(rr=first(nuclear, 'gradient', dr), rf=first(nuclear, 'dipole', dr),
                  fr=-first(field, 'gradient', df), ff=first(field, 'dipole', df),
                  k=second(nuclear, dr), alpha=-second(field, df))
    if mixed or (mixed is None and name.startswith('lih')):
        result['mixed'] = -sum(i*j*rows[f'{name}-f{i*step}-g{j*step}']['energy']
                               for i in (1, -1) for j in (1, -1))/(4*dr*df)
    return result


def report(rows, name, *, compare=False, gpu=False):
    """Compare total derivatives and archived harmonic properties."""
    axis = 5 if name.startswith('lih') else 1
    direction = axis % 3
    index = int(name[-1])
    num = rows[name+'-num1']
    base = rows[name+'-g0']
    probes = [row for key, row in rows.items() if key.startswith(name+'-') and 'overlap' in row]
    ground = rows['lih-s'+name[-1]+'-ground' if axis == 5 else 'water-s1-ground']
    apt = np.array(num['derivatives'])
    coarse, fine, check = [derivatives(rows, name, step) for step in STEPS]
    limit = {key: (4*fine[key]-value)/3 for key, value in coarse.items()}
    row = dict(case=name, gap=min(p['gap'] for p in probes),
               overlap=min(p['overlap'] for p in probes),
               num_moment=float(apt[axis, direction]),
               ground_error=float(np.max(abs(apt-ground['derivatives']))),
               dipole_r=float(limit['rf'][direction]), gradient_f=float(limit['fr'][axis]),
               change=float(np.max(abs(limit['rf']-(4*check['rf']-fine['rf'])/3))),
               polarizability=float(limit['ff'][direction]), curvature=float(limit['rr'][axis]))
    if axis == 5:
        row.update(mixed=limit['mixed'], frequency=num['frequency'], intensity=num['intensity'])
    if compare:
        from electrolites import td_response
        from .cas_xray import molecule
        from .triplet_cpcm import solve
        mol = molecule(dict(inputs())[name+'-g0'], 'def2-svp')
        td = solve(mol, eps=None, singlet=name[-2] == 's', gpu=gpu, nstates=8 if axis == 5 else 4)
        result = td_response.vibrational(td, index, mass=num['mass'])
        h = result['hessian'].transpose(0, 2, 1, 3).reshape(mol.natm*3, -1)
        d = result['dipole_derivative'].reshape(-1, 3)
        hh = (4*np.array(num['hessian'])-rows[name+'-num2']['hessian'])/3
        alpha = result['dipole_dipole']

        def error(value):
            return float(np.max(abs(value)))

        row.update(energy_error=abs(result['energy']-base['energy']),
                   gradient_error=error(result['gradient'].ravel()-base['gradient']),
                   dipole_error=error(result['dipole']-base['dipole']),
                   num_hessian_error=error(hh-h), num_moment_error=error(apt-d),
                   force_error=error(h[axis]-limit['rr']),
                   moment_r_error=error(d[axis]-limit['rf']),
                   force_f_error=error(d[:, direction]-limit['fr']),
                   moment_f_error=error(alpha[direction]-limit['ff']),
                   energy_k_error=error(h[axis, axis]-limit['k']),
                   energy_alpha_error=error(alpha[direction, direction]-limit['alpha']))
        if axis == 5:
            row.update(analytic_frequency=float(result['frequency'][0]),
                       analytic_intensity=float(result['ir_intensity'][0]),
                       analytic_moment=float(d[axis, direction]))
    return row


if __name__ == '__main__':
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--audit', type=Path)
    cli.add_argument('--compare', action='store_true')
    cli.add_argument('--gpu', action='store_true')
    args = cli.parse_args()
    records = archive()
    if args.audit and audit(args.audit) != records:
        raise ValueError('raw jobs differ from the archived controls')
    for label in CASES:
        print(json.dumps(report(records, label, compare=args.compare, gpu=args.gpu)), flush=True)
