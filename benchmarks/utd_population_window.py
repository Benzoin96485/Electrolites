"""NH2 and TeH2+ spin-specific orbital windows, spin densities and native dipole slopes."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import excited_population_ecp as ecp
from benchmarks.td_window_grad_orca import _slopes
from benchmarks.triplet_grad import dipole, _polish
from electrolites import excited_population as ep

DATA = ecp.DATA.with_name('utd_population_window_orca7.npz')
WINDOWS = {'teh2p': {'both': ((10, 12, 13, 17), (9, 11, 12, 16)),
                     'vlow': ((11, 12, 14, 17), (10, 11, 13, 16))},
           'nh2': {'both': ((2, 4, 5, 9), (1, 3, 4, 8)),
                   'vlow': ((3, 4, 6, 9), (2, 3, 5, 8))}}
NH2 = 'N 0 0 -.1; H .03 .801 .547; H 0 -.821 .529'
STEP = 5.e-5


def _templates():
    for label, text in ecp.inputs():
        if label.startswith('teh2p-'):
            yield label, text
            yield label.replace('teh2p', 'nh2'), (
                text.split('* xyz')[0]+'* xyz 0 2\n'+NH2.replace('; ', '\n')+'\n*\n')


def inputs():
    for label, text in _templates():
        for tag, bounds in WINDOWS[label.split('-')[0]].items():
            key = label+'-'+tag
            deck = text.replace('NRoots 4', 'NRoots '+('16' if tag == 'both' else '9'))
            for row in bounds:
                deck = deck.replace('0,-1,-1,-1', ','.join(map(str, row)), 1)
            yield key, deck
            for axis in range(3):
                for i, multiple in enumerate((-1., -.5, .5, 1.)):
                    values = [0.]*3
                    values[axis] = multiple*STEP
                    f = ','.join(f'{v:.8f}' for v in values)
                    field = f'%scf\n EField {f}\n EFieldOrigin 0,0,0\n'
                    yield f'{key}-{axis}-{i}', deck.replace('%scf\n', field)


def molecule(key):
    if key.startswith('nh2-'):
        from pyscf import gto
        points = [(s, np.array(c, float)/ecp.multipole_ecp.BOHR)
                  for s, *c in (r.split() for r in NH2.split(';'))]
        return gto.M(atom=points, basis='def2-svp', unit='bohr', spin=1, verbose=0)
    return ecp.molecule(key)


def _read(path, deck, bounds, applied):
    text = (path/'calc.out').read_text()
    if (path/'calc.inp').read_text() != deck or not all(k in text for k in (
            'Program Version 7.0.0', 'ORCA TERMINATED NORMALLY', 'SCF CONVERGED AFTER',
            'CONVERGENCE OF RESIDUAL NORM REACHED', 'calc.cispur.singlet.iroot0',
            'calc.cispre.singlet.iroot1')) or (
                len(bounds) == 2 and 'calc.cisrre.singlet.iroot1' not in text):
        raise ValueError(f'check input and convergence at {path}')
    ranges = re.findall(r'Operator (\d+):\s+Orbitals\s+(\d+)\.+\s*(\d+)\s+to\s+(\d+)\.+\s*(\d+)', text)
    if [tuple(map(int, row)) for row in ranges] != [(s, *row) for s, row in enumerate(bounds)]:
        raise ValueError(f'wrong spin selection at {path}')
    if any(applied):
        echo, = re.findall(r'An Electric Field will be added: (.+) au\s+origin:\s+(.+) au', text)
        np.testing.assert_array_equal(np.fromstring(echo[0], sep=' '), applied)
        np.testing.assert_array_equal(np.fromstring(echo[1], sep=' '), 0.)
    residual = float(re.findall(r'Maximum residual norm\s*:\s*(\S+)', text)[-1])
    scf = float(re.search(r'Last Orbital Gradient\s*\.\.\.\s+(\S+)', text)[1])
    if not (0 <= residual <= 1.e-10 and abs(scf) < 1.e-8):
        raise ValueError(f'check final residuals at {path}')
    states = re.findall(r'^STATE\s+(\d+):\s+E=\s+([\d.]+) au.*?<S\*\*2>\s*=\s*([\d.]+) Mult (\d+)'
                        r'\s*\n((?:[ \t]*\d+[ab] ->[ \t]*\d+[ab]\s*:\s*[\d.]+.*\n)+)', text, re.M)
    ground, excitation, state = re.search(
        r'E\(SCF\)\s*=\s*(\S+)\s+Eh\s+DE\(CIS\)\s*=\s*(\S+)\s+Eh \(Root\s+(\d+)\)', text).groups()
    if (state != '1' or len(states) != int(re.search(r'NRoots (\d+)', deck)[1])
            or states[0][0] != state or abs(float(states[0][1])-float(excitation)) > 6.e-7):
        raise ValueError(f'check selected root at {path}')
    gap = min(abs(float(next_state[1])-float(excitation)) for next_state in states[1:])
    pairs = re.findall(r'(\d+[ab]) ->\s*(\d+[ab])\s*:\s*([\d.]+)', states[0][-1])
    i, a, weight = max(pairs, key=lambda item: float(item[2]))
    grad = (path/'calc.engrad').read_text()
    values = [float(v) for v in grad.splitlines() if not v.startswith('#') and len(v.split()) == 1]
    energy = float(re.search(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)[1])
    if (len(values) != 11 or values[0] != 3 or abs(values[1]-energy) > 1.e-11
            or abs(values[1]-float(ground)-float(excitation)) > 1.1e-9):
        raise ValueError(f'inconsistent total energy at {path}')
    return dict(field=applied, energy=values[1], pair=[i, a], weight=float(weight), gap=gap,
                s2=float(states[0][2]), mult=int(states[0][3]), scf=scf, residual=residual)


def extract(root):
    tasks = dict(inputs())
    centers = [(k, v) for k, v in tasks.items() if 'EField' not in v]
    arrays = ecp.extract(root, centers, make_molecule=molecule)
    rows = json.loads(arrays['cases'])
    for key, case in rows.items():
        system, _, tag = key.split('-')
        bounds = WINDOWS[system][tag]
        jobs = {}
        mol = molecule(key)
        s = arrays[key+'_s']
        # Compare the full unrelaxed spin difference against the central
        # one in their common nuclear frame. Subtract the corresponding
        # SCF density to remove the large common background.
        center = arrays[key+'_unrelaxed']-arrays[key+'_ground']
        metric = s @ center @ s
        norm = np.sum(center*metric)
        for name, deck in tasks.items():
            if not name.startswith(key):
                continue
            applied = [0.]*3
            if name != key:
                axis, index = map(int, name.split('-')[-2:])
                applied[axis] = (-1., -.5, .5, 1.)[index]*STEP
            jobs[name] = _read(root/name, deck, bounds, applied)
            source = json.loads((root/name/'calc.json').read_text())['Molecule']
            _, pair = ecp._matrices(mol, source)
            trial = pair('cis{}ur.singlet.iroot0')-pair('scf{}')
            overlap = np.sum(trial*metric)/np.sqrt(norm*np.sum(trial*(s@trial@s)))
            if not overlap > .95:
                raise ValueError(f'check difference density across fields at {name}')
            jobs[name]['overlap'] = float(overlap)
        if len(jobs) != 13 or any(r['pair'] != jobs[key]['pair'] or r['mult'] != jobs[key]['mult']
                                  for r in jobs.values()):
            raise ValueError(f'check state continuity across fields for {key}')
        case.update(orbwin=bounds, probes=jobs, step=STEP)
    arrays['cases'] = json.dumps(rows, sort_keys=True)
    return arrays


def source_test(mf, d, native):
    """Check a fixed RHF-limit hypothesis against coupled UHF A+B and spin J,K."""
    from pyscf.tdscf.uhf import get_ab

    no = mf.mol.nelec
    na, nb = [n*(mf.mol.nao-n) for n in no]

    def matrix(blocks):
        aa, ab, bb = blocks
        ab = ab.reshape(na, nb)
        return np.block([[aa.reshape(na, na), ab], [ab.T, bb.reshape(nb, nb)]])

    h = sum(matrix(a) for a in get_ab(mf))
    c = mf.mo_coeff
    sc = mf.get_ovlp() @ c
    delta = sc.swapaxes(1, 2) @ (native-d['relaxed']) @ sc
    rot = sc.swapaxes(1, 2) @ d['orbital_response'] @ sc
    observed = []
    for s, n in enumerate(no):
        observed.append(2*delta[s, :n, n:].ravel())
        # Keep only canonical rotations of equal-occupation pairs.
        rot[s, :n, n:] = rot[s, n:, :n] = 0.
    j, k = mf.get_jk(mf.mol, c @ rot @ c.swapaxes(1, 2))
    rhs = []
    for s, n in enumerate(no):
        o, v = c[s, :, :n], c[s, :, n:]
        rhs.append((o.T @ (1.5*(j[0]+j[1])-k[s]) @ v).ravel())
    rhs = np.concatenate(rhs)
    dz = np.split(np.linalg.solve(h, rhs), [na])
    pred = d['relaxed'].copy()
    for s, n in enumerate(no):
        o, v = c[s, :, :n], c[s, :, n:]
        change = o @ dz[s].reshape(n, -1) @ v.T
        pred[s] += .5*(change+change.T)
    residual = h @ np.concatenate(observed)-rhs
    return pred, float(abs(residual).max())


def solve(name, *, field=None):
    from pyscf import scf

    mf = scf.UHF(molecule(name))
    if field is not None:
        h = mf.get_hcore()+field
        mf.get_hcore = lambda *args: h
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=180)
    if not mf.converged:
        raise RuntimeError('SCF convergence')
    _polish(mf, tol=2.e-12)
    system, mode, tag = name.split('-')
    td = mf.TDA() if mode == 'tda' else mf.TDHF()
    return ep.solve_window(td.set(nstates=4, conv_tol=1.e-10), orbwin=WINDOWS[system][tag])


def _predictions(mf, stats, overlap, native, pred):
    from benchmarks.eom_population import _partition
    from electrolites import stockholder
    from pyscf.dft import gen_grid, radi

    grid = gen_grid.Grids(mf.mol)
    grid.level = 3
    grid.radi_method = radi.gauss_chebyshev
    grid.build(with_non0tab=False)

    def evaluate(dm, method):
        if method == 'hirshfeld':
            row = stockholder.hirshfeld(mf, dm=dm, grids=grid, proatoms='orca7', moments=False)
            return row['charges'], row['spin']
        return _partition(mf.mol, overlap, dm, method)

    for method in ('mulliken', 'lowdin', 'hirshfeld'):
        for tag, a, b in zip(('charges', 'spin'), evaluate(pred, method), evaluate(native, method)):
            stats[f'predicted_{method}_{tag}'] = float(abs(a-b).max())


def audit(arrays):
    for key, ref in json.loads(str(arrays['cases'])).items():
        roots = solve(key)
        mf, mol = roots._scf, roots.mol
        d = ep.densities(roots, relaxed=True)
        native = arrays[key+'_relaxed']
        pred, residual = source_test(mf, d, native)
        estimates = []
        for axis in range(3):
            energies = [ref['probes'][f'{key}-{axis}-{i}']['energy'] for i in range(4)]
            slopes, extrapolated = _slopes(energies, ref['step'])
            estimates.append([-slopes[0], -slopes[1], -extrapolated])
        estimates = np.asarray(estimates)
        mu = dipole(mol, d['relaxed'].sum(0))
        printed = ref['dipole']+mol.charge*np.asarray(ref['origin'])
        stats = ecp.compare(roots, arrays, key, level=3, proatoms='orca7')
        stats.update(name=key, source_error=residual,
                     predicted_density_error=float(abs(pred-native).max()),
                     dipole_native=printed.tolist(), dipole_calculated=mu.tolist(),
                     dipole_slopes=estimates.tolist(),
                     dipole_fd_error=float(abs(estimates[:, 2]-mu).max()),
                     native_fd_error=float(abs(estimates[:, 2]-printed).max()))
        _predictions(mf, stats, arrays[key+'_s'], native, pred)
        yield stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-orca', type=Path)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--write', type=Path)
    args = parser.parse_args()
    if args.run_orca:
        for task in inputs():
            ecp.run(args.run_orca, task)
    source = args.extract or args.run_orca
    arrays = extract(source) if source else np.load(DATA)
    if args.write:
        if not source:
            parser.error('--write requires --run-orca or --extract')
        np.savez_compressed(args.write, **arrays)
        return
    for row in audit(arrays):
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
