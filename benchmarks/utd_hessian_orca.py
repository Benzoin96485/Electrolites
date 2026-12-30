"""State-resolved open-shell ORCA Hessians, IR derivatives and energy probes."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf.data.nist import BOHR

from .tda_ir_orca import BOHR as ORCA_BOHR
from .utd_population import DATA as VACUUM, molecule as _reference
from .td_hessian_orca import STEPS, derivatives

CASES = ('nh2-uhf-tda', 'nh2-uhf-rpa', 'ch2-uhf-tda', 'ch2-uhf-rpa')
DATA = Path(__file__).with_name('data')/'utd_hessian_orca7.json'


def molecule(deck):
    mol = _reference(deck)
    return mol.set_geom_(mol.atom_coords()*(BOHR/ORCA_BOHR), unit='Bohr')


def inputs():
    """Reuse vacuum references. Displace the heavy atom along z and y in the lab frame."""
    with np.load(VACUUM) as data:
        base = json.loads(str(data['cases']))
    for case in CASES:
        deck = base[case]['input']
        if case.endswith('tda'):
            yield case+'-freq', deck.replace(' EnGrad ', ' Freq ')
            ground = deck.split('%tddft')[0]+'* xyz'+deck.split('* xyz')[1]
            yield case+'-ground', ground.replace(' EnGrad ', ' Freq ')
            num = ground.replace(' EnGrad ', ' NumFreq ')
            for h in (1, 2):
                yield case+f'-scf{h}', num.replace('* xyz', f'%freq\n Increment {h*.001}\nend\n* xyz')
        for h in (1, 2):
            num = deck.replace(' EnGrad ', ' NumFreq ')
            yield case+f'-num{h}', num.replace('%method', f'%freq\n Increment {h*.001}\nend\n%method')
        for axis in (2, 1):
            yield from _probes(case, deck, axis)


def _probes(case, deck, axis):
    prefix = case if axis == 2 else case+'-y'
    for g in (0, -4, 4, -2, 2, -1, 1):
        lines = deck.splitlines()
        fields = lines[-4].split()
        fields[axis+1] = f'{float(fields[axis+1])+g*.001*BOHR:.14f}'
        lines[-4] = ' '.join(fields)
        raw = '\n'.join(lines)+'\n'
        if g or axis == 2:
            yield f'{prefix}-g{g}', raw
        for h in (STEPS if g == 0 else (abs(g),)):
            for f in (h, -h):
                values = ['0']*3
                values[axis] = f'{f*.0001:.7f}'
                field = f' EField {",".join(values)}\n EFieldOrigin 0,0,0\n'
                yield f'{prefix}-f{f}-g{g}', raw.replace('%scf\n', '%scf\n'+field)


CONFIG = {'MOCoefficients': True, 'BasisSet': True, '1elIntegrals': ['S']}


def _state(folder, mol, sector, tda):
    """Pair ORCA's P and M records, with distinct alpha and beta dimensions."""
    from .cas_xray import orbitals
    molecule_data = json.loads((folder/'calc.json').read_text())['Molecule']
    mos = molecule_data['MolecularOrbitals']
    n = mol.nao
    labels = mos['OrbitalLabels']
    if len(labels) == 2*n and labels[:n] == labels[n:]:
        mos = dict(mos, OrbitalLabels=labels[:n])
    if len(mos['MOs']) != 2*n or len(mos['OrbitalLabels']) != n:
        raise ValueError(f'{folder}: missing unrestricted orbitals')
    coeff = []
    for s, count in enumerate(mol.nelec):
        block = mos['MOs'][s*n:(s+1)*n]
        occ = np.array([mo['Occupancy'] for mo in block])
        if not np.array_equal(occ, np.arange(n) < count):
            raise ValueError(f'{folder}: unexpected occupations')
        coeff.append(orbitals(mol, dict(Molecule=dict(MolecularOrbitals=dict(mos, MOs=block)))))
    sizes = [i*(n-i) for i in mol.nelec]
    repeat = 1 if tda else 2
    nr = len(sector)
    header = [nr*repeat]+[v for i in mol.nelec for v in (0, i-1, i, n-1)]
    dtype = np.dtype([('labels', '<6i4'), ('energy', '<2f8'), ('a', '<f8', (sum(sizes),))])
    raw = (folder/'calc.cis').read_bytes()
    if len(raw) != 36+header[0]*dtype.itemsize or list(np.frombuffer(raw, '<i4', 9)) != header:
        raise ValueError(f'{folder}: unsupported unrestricted vector layout')
    rows = np.frombuffer(raw, dtype, offset=36)
    if (not np.all(rows['labels'][:, 0] == sum(sizes))
            or not np.array_equal(rows['labels'][:, 4], np.repeat(np.arange(nr), repeat))
            or not np.allclose(rows['energy'][:nr, 0], sector, rtol=0., atol=1.e-10)):
        raise ValueError(f'{folder}: unexpected roots, dimensions or energies')
    plus = rows['a'][::repeat]
    minus = plus if tda else rows['a'][1::2]
    if not np.allclose(plus @ minus.T, np.eye(nr), rtol=0., atol=1.e-8):
        raise ValueError(f'{folder}: invalid signed norm')

    def split(x):
        return tuple(v.reshape(i, n-i) for i, v in zip(mol.nelec, np.split(x, [sizes[0]])))

    return coeff, [(split((p+m)/2), split((p-m)/2)) for p, m in zip(plus, minus)]


def _probe(folder, deck, mol, ground, energy, index, tda):
    from .tda_response_orca import _moments
    from .triplet_cpcm_orca import _properties
    lines = (folder/'calc.engrad').read_text().strip().splitlines()
    values = [float(v) for v in lines if not v.startswith('#') and len(v.split()) == 1]
    xyz = np.array([line.split()[1:] for line in lines[-mol.natm:]], float)
    if (len(values) != 2+3*mol.natm or values[0] != mol.natm or abs(energy-values[1]) > 1.e-11
            or np.max(abs(mol.atom_coords()-xyz)) > 5.1e-8):
        raise ValueError(f'{folder}: inconsistent energy or geometry')
    mode = 'CIS' if tda else 'RPA'
    e, sector = _properties(folder, mol.spin+1, index+1, mode, ground, values)
    if len(sector) != int(re.search(r' NRoots (\d+)', deck)[1]):
        raise ValueError(f'{folder}: missing roots')
    gap = float(np.min(abs(np.delete(sector, index)-sector[index])))
    state = _state(folder, mol, sector, tda)
    return state, dict(energy=e, gap=gap, gradient=values[2:], dipole=_moments(folder, deck, mode=mode))


def audit(path, *, jobs=None):
    from .tda_ir_orca import _job, _modes
    from .utd_hessian import track
    from .vpt2_zpe import _read_hessian

    rows = {}
    for label, deck in inputs() if jobs is None else jobs:
        case = '-'.join(label.split('-')[:3])
        tag = label[len(case)+1:]
        folder = Path(path)/label
        selected = None if tag.startswith(('ground', 'scf')) else 'u'+re.search(r' IRoot (\d+)', deck)[1]
        text, energy, ground = _job(folder, deck, selected)
        mol = molecule(deck)
        if ' EnGrad ' not in deck:
            row = _modes(folder, deck, text, energy, mol, selected)
            row['hessian'] = _read_hessian(folder/'calc.hess')[1].tolist()
        else:
            i = int(selected[1:])-1
            (c, xy), row = _probe(folder, deck, mol, ground, energy, i, case.endswith('tda'))
            if tag == 'g0':
                left, c0, root = mol, c, xy[i]
            row['overlap'] = track(left, mol, c0, c, root, xy, i+1)
        rows[label] = row
    return rows


def export_issue(folder, mol):
    """Verify the observed unrestricted reshape error, when the default log is kept."""
    log = folder/'convert.log'
    if not log.is_file():
        return None
    text = log.read_text()
    if 'No JSON configure files' not in text:
        raise ValueError(f'{folder}: default conversion log required')
    if 'Wrong number of Elements in TMatrix' not in text:
        return False
    count = sum(i*(mol.nao-i) for i in mol.nelec)
    n = mol.nelec[0]
    message = f'Vector elements: {count}, Matrix size ({n} x {mol.nao-n}): {n*(mol.nao-n)} elements'
    if message not in text:
        raise ValueError(f'{folder}: different conversion error')
    return True


def run(path, orca, *, jobs=None):
    """Write fresh jobs, checking ORCA termination separately from JSON conversion."""
    import subprocess

    binary = Path(orca).resolve(strict=True)
    convert = binary.with_name('orca_2json')
    path.mkdir(parents=True)
    for name, deck in inputs() if jobs is None else jobs:
        folder = path/name
        folder.mkdir()
        (folder/'calc.inp').write_text(deck)
        with (folder/'calc.out').open('w') as out:
            subprocess.run([binary, 'calc.inp'], cwd=folder, stdout=out,
                           stderr=subprocess.STDOUT, check=True)
        if jobs is None and not ('-y-' in name or '-scf' in name):
            # Repeat the default export on the original 112 jobs. A failed
            # conversion does not invalidate a normally terminated energy.
            with (folder/'convert.log').open('w') as out:
                subprocess.run([convert, 'calc.gbw'], cwd=folder, stdout=out,
                               stderr=subprocess.STDOUT, check=False)
        if ' EnGrad ' in deck:
            (folder/'calc.json.conf').write_text(json.dumps(CONFIG)+'\n')
            with (folder/'coeff.log').open('w') as out:
                subprocess.run([convert, 'calc.gbw'], cwd=folder, stdout=out,
                               stderr=subprocess.STDOUT, check=True)


def report(rows, name, *, compare=False, gpu=False):
    """Separate the two numerical estimates from Freq and the analytical solution."""
    probes = [row for key, row in rows.items() if key.startswith(name+'-') and 'overlap' in row]
    ref = name.split('-')[0]+'-uhf-tda'
    num = [rows[name+'-num'+s] for s in '12']
    scf = [rows[ref+'-scf'+s] for s in '12']
    status = dict(case=name, gap=min(p['gap'] for p in probes), overlap=min(p['overlap'] for p in probes),
                  scf_match=[a['derivatives'] == b['derivatives'] for a, b in zip(num, scf)])
    freq = rows.get(name+'-freq')
    apt = np.array(num[0]['derivatives'])
    h = (4*np.array(num[0]['hessian'])-num[1]['hessian'])/3
    if compare:
        from electrolites import utd_response
        from .utd_cpcm import solve
        deck = dict(inputs())[name+'-g0']
        index = int(re.search(r' IRoot (\d+)', deck)[1])
        td = solve(molecule(deck), 'uhf', tda=name.endswith('tda'), eps=None, gpu=gpu)
        result = utd_response.vibrational(td, index, origin=np.zeros(3), mass=num[0]['mass'])
        curvature = result['hessian'].transpose(0, 2, 1, 3).reshape(h.shape)
        moment = result['dipole_derivative'].reshape(apt.shape)
        status.update(energy_error=abs(result['energy']-rows[name+'-g0']['energy']),
                      num_error=float(abs(h-curvature).max()), apt_error=float(abs(apt-moment).max()))
        if freq:
            status['freq_error'] = float(abs(curvature-freq['hessian']).max())
    for axis, key in ((1, 'y'), (2, 'z')):
        prefix = name+'-y' if axis == 1 else name
        estimates = [derivatives(rows, prefix, step, increment=.001*BOHR/ORCA_BOHR,
                                 center=name, mixed=True) for step in STEPS]
        pair = []
        for large, small in zip(estimates, estimates[1:]):
            r = {k: (4*small[k]-v)/3 for k, v in large.items()}
            pair.append(dict(gradient=float(r['rr'][axis]), energy=r['k'],
                             dipole=float(r['rf'][axis]), force=float(r['fr'][axis]), mixed=r['mixed'],
                             field=float(r['ff'][axis]), polarizability=r['alpha']))
        values = dict(coarse=pair[0], fine=pair[1], numerical=float(h[axis, axis]),
                      num_moment=float(apt[axis, axis]))
        if freq:
            values.update(freq=freq['hessian'][axis][axis], freq_moment=freq['derivatives'][axis][axis])
        if compare:
            values.update(analytic=float(curvature[axis, axis]), moment=float(moment[axis, axis]),
                          polarizability=float(result['dipole_dipole'][axis, axis]))
        status[key] = values
    return status


def archive():
    return json.loads(DATA.read_text())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--audit', type=Path)
    cli.add_argument('--run', type=Path)
    cli.add_argument('--orca', type=Path)
    cli.add_argument('--compare', action='store_true')
    cli.add_argument('--gpu', action='store_true')
    args = cli.parse_args()
    records = archive()
    if args.run:
        if not args.orca or args.audit:
            cli.error('use --run with --orca and a new directory')
        run(args.run, args.orca)
        args.audit = args.run
    if args.audit:
        checked = audit(args.audit)
        if set(checked) != set(records):
            raise ValueError('incomplete ORCA archive')
        for key, data in checked.items():
            for tag, value in data.items():
                np.testing.assert_allclose(value, records[key][tag], rtol=0., atol=1.e-10,
                                           err_msg=f'{key} {tag}')
        exports = [export_issue(args.audit/key, molecule(deck)) for key, deck in inputs()]
        print(json.dumps(dict(records=len(checked), default_exports=len(exports)-exports.count(None),
                              reshape_error=exports.count(True))))
    for name in CASES:
        print(json.dumps(report(records, name, compare=args.compare, gpu=args.gpu)), flush=True)
