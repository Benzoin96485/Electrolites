"""Projected excited-state densities and atomic populations against ORCA 7 fields."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import excited_population_ecp as ecp
from benchmarks import td_window_grad_density as diag
from benchmarks import td_window_grad_orca as controls
from benchmarks.eom_population import _partition
from benchmarks.triplet_cpcm_orca import read
from benchmarks.triplet_grad import dipole, _polish
from electrolites import excited_population as ep, stockholder


DATA = ecp.DATA.with_name('excited_population_window_orca7.npz')
WINDOWS = {'both': ((10, 11, 13, 17), 1.e-4), 'vlow': ((10, 12, 14, 20), 2.e-5)}


def inputs():
    """Central TeH2 calculations and three Cartesian field axes per selection."""
    for key, deck in ecp.inputs():
        if not key.startswith('teh2-'):
            continue
        for tag, (window, step) in WINDOWS.items():
            inp = deck.replace('0,-1,-1,-1', ','.join(map(str, window)))
            name = key+'-'+tag
            if name == 'teh2-rpa-vlow':
                inp = inp.replace('NRoots 4', 'NRoots 11')
            yield name, inp
            for axis in range(3):
                for i, multiple in enumerate((-1., -.5, .5, 1.)):
                    values = [0.]*3
                    values[axis] = multiple*step
                    f = ','.join(f'{v:.8f}' for v in values)
                    field = f'%scf\n EField {f}\n EFieldOrigin 0,0,0\n'
                    yield f'{name}-{axis}-{i}', inp.replace('%scf\n', field)


def extract(root):
    tasks = dict(inputs())
    centers = [(name, deck) for name, deck in tasks.items() if 'EField' not in deck]
    arrays = ecp.extract(root, centers)
    rows = json.loads(arrays['cases'])
    for key, case in rows.items():
        bounds, step = WINDOWS[key.split('-')[-1]]
        sector = 'hf-s1-vac'+('tda' if '-tda' in key else '')
        jobs = {}
        for name, deck in tasks.items():
            if not name.startswith(key):
                continue
            path = root/name
            row = read(path, sector, deck)
            out = (path/'calc.out').read_text()
            ranges = re.findall(r'Operator \d+:\s+Orbitals\s+(\d+)\.+\s*(\d+)\s+to\s+(\d+)\.+\s*(\d+)', out)
            residual = float(re.findall(r'Maximum residual norm\s*:\s*(\S+)', out)[-1])
            scf = float(re.search(r'Last Orbital Gradient\s*\.\.\.\s+(\S+)', out)[1])
            if ([tuple(map(int, r)) for r in ranges] != [bounds]
                    or 'SCF CONVERGED AFTER' not in out or 'replacing 28 core electrons' not in out
                    or 'CONVERGENCE OF RESIDUAL NORM REACHED' not in out
                    or not (0 <= residual <= 1.e-10 and abs(scf) < 1.e-7)):
                raise ValueError(f'unexpected window or unconverged state at {name}')
            field = np.zeros(3)
            if name != key:
                axis, i = map(int, name.split('-')[-2:])
                field[axis] = (-1., -.5, .5, 1.)[i]*step
                applied, = re.findall(r'An Electric Field will be added: (.+) au\s+origin:\s+(.+) au', out)
                np.testing.assert_array_equal(np.fromstring(applied[0], sep=' '), field)
                np.testing.assert_array_equal(np.fromstring(applied[1], sep=' '), 0.)
            jobs[name] = dict(energy=row['energy'], field=field.tolist(), gap=row['gap'],
                              pair=row['pair'], weight=row['weight'], scf=scf, residual=residual)
        if len(jobs) != 13 or any(r['pair'] != jobs[key]['pair'] for r in jobs.values()):
            raise ValueError(f'check dominant pair for {key}')
        case.update(orbwin=bounds, step=step, probes=jobs)
    arrays['cases'] = json.dumps(rows, sort_keys=True)
    return arrays


def field_dipole(key, case):
    energies = [[case['probes'][f'{key}-{axis}-{i}']['energy'] for i in range(4)]
                for axis in range(3)]
    return -np.asarray([controls._slopes(v, case['step'])[1] for v in energies])


def solve(mol, tda, window, singlet=True):
    from pyscf import scf

    mf = scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    if not mf.converged:
        raise RuntimeError('SCF convergence')
    _polish(mf, tol=5.e-13)
    td = mf.TDA() if tda else mf.TDHF()
    return ep.solve_window(td.set(nstates=4, conv_tol=1.e-9, singlet=singlet), orbwin=window)


def compare(roots, native, ref, fd=None):
    """Project the independent RHF source test onto three atomic partitions."""
    from pyscf.dft import gen_grid, radi

    mf = roots._scf
    mol = mf.mol
    data = ep.densities(roots, relaxed=True)
    d = data['relaxed'].sum(0)
    result = dict(density=d, difference=d-data['ground'].sum(0))
    dz, stats = diag._source(roots, result, native)
    no = mol.nelectron//2
    o, v = mf.mo_coeff[:, :no], mf.mo_coeff[:, no:]
    z = v @ dz @ o.T
    predicted = d+.5*(z+z.T)
    mu = dipole(mol, d)
    stats.update(excitation_error=float(abs(roots.e[0]-ref['excitation'])),
                 density_error=float(abs(d-native).max()),
                 predicted_density_error=float(abs(predicted-native).max()),
                 dipole_error=float(abs(mu-ref['dipole']).max()),
                 calculated_dipole=mu.tolist(), native_dipole=ref['dipole'])
    if fd is not None:
        stats.update(fd_dipole=np.asarray(fd).tolist(),
                     dipole_fd_error=float(abs(mu-fd).max()),
                     native_fd_error=float(np.max(np.abs(np.subtract(ref['dipole'], fd)))))
    methods = ('mulliken', 'lowdin', 'hirshfeld')
    grid = gen_grid.Grids(mol)
    grid.level = 3
    if mol.has_ecp():
        grid.radi_method = radi.gauss_chebyshev
    grid.build(with_non0tab=False)
    p = ep.analyze(roots, relaxed=True, methods=methods, grids=grid, proatoms='orca7')

    def charges(dm, method):
        pair = .5*np.stack((dm, dm))
        if method == 'hirshfeld':
            return stockholder.hirshfeld(mf, dm=pair, grids=grid, proatoms='orca7',
                                         moments=False)['charges']
        return _partition(mol, mf.get_ovlp(), pair, method)[0]

    for method in methods:
        calc = p[method]['charges']
        actual = charges(native, method)
        stats[method+'_error'] = float(abs(calc-actual).max())
        stats[method+'_predicted_error'] = float(abs(charges(predicted, method)-actual).max())
        stats[method+'_charges'] = calc.tolist()
        stats[method+'_native'] = actual.tolist()
    return stats


def audit_ecp(arrays):
    rows = json.loads(str(arrays['cases']))
    for key, ref in rows.items():
        roots = solve(ecp.molecule(key), '-tda' in key, ref['orbwin'])
        states = ecp.compare(roots, arrays, key, level=3, proatoms='orca7')
        native = arrays[key+'_relaxed'].sum(0)
        stats = compare(roots, native, ref, field_dipole(key, ref))
        stats.update({k: v for k, v in states.items() if k.startswith('unrelaxed')})
        yield dict(name=key, **stats)


def audit_all_electron(keys=None):
    data = json.loads(controls.ARCHIVE.read_text())
    with np.load(diag.DENSITIES) as archive:
        for case in controls.replay(data):
            key = case['name']
            if key not in archive or (keys and key not in keys):
                continue
            window, name = key.split('/')
            ref = data['cases'][key]
            mol = controls.molecule(window)
            dm = np.zeros((mol.nao, mol.nao))
            dm[np.tril_indices(mol.nao)] = archive[key]
            dm += np.tril(dm, -1).T
            roots = solve(mol, name.endswith('tda'), ref['orbwin'], '-s' in name)
            stats = compare(roots, dm, ref, case.get('fd_dipole'))
            yield dict(name=key, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-orca', type=Path)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--write', type=Path)
    parser.add_argument('--all-electron', action='store_true')
    args = parser.parse_args()
    if args.run_orca:
        for task in inputs():
            ecp.run(args.run_orca, task)
    root = args.extract or args.run_orca
    if args.write:
        if not root:
            parser.error('--write requires --extract or --run-orca')
        np.savez_compressed(args.write, **extract(root))
        return
    if args.all_electron:
        stream = audit_all_electron()
    else:
        stream = audit_ecp(extract(root) if root else np.load(DATA))
    for row in stream:
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
