"""Check unrestricted excited-state charge and spin against ORCA 7."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import dft, gto, scf
from pyscf.tdscf.uhf import get_ab

from benchmarks.eom_population import _check_printed, _partition, _read_pair
from benchmarks.triplet_grad import dipole
from electrolites import excited_population, stockholder
from electrolites._population import host

DATA = Path(__file__).with_name('data')/'utd_population_orca7.npz'


def molecule(deck):
    header, *atoms = deck.split('* xyz ')[1].splitlines()
    charge, mult = map(int, header.split())
    return gto.M(atom=';'.join(atoms[:-1]), charge=charge, spin=mult-1,
                 basis='def2-svp', verbose=0)


def dense(mf, tda, frozen=None, nroots=4):
    """Small CPU controls with explicit PySCF A and B blocks, independent of gen_response."""
    a, b = get_ab(mf, frozen=frozen)
    shapes = [x.shape[:2] for x in (a[0], a[2])]
    na, nb = map(np.prod, shapes)

    def matrix(blocks):
        aa, ab, bb = blocks
        ab = ab.reshape(na, nb)
        return np.block([[aa.reshape(na, na), ab], [ab.T, bb.reshape(nb, nb)]])

    a = matrix(a)
    if tda:
        energy, vec = np.linalg.eigh(a)
    else:
        b = matrix(b)
        energy, vec = np.linalg.eig(np.block([[a, b], [-b, -a]]))
        if abs(energy.imag).max() > 1e-9:
            raise ValueError('unstable reference')
        order = energy.real.argsort()[na+nb:]
        energy, vec = energy.real[order], vec.real[:, order]
    if energy[0] <= 1e-8 or len(energy) < nroots:
        raise ValueError('expected positive, stable roots')

    def split(t):
        return t[:na].reshape(shapes[0]), t[na:].reshape(shapes[1])

    td = mf.TDA() if tda else (mf.TDDFT() if hasattr(mf, 'xc') else mf.TDHF())
    td.frozen, td.nstates = frozen, nroots
    td.e, td.xy = energy[:nroots], []
    for col in vec.T[:nroots]:
        x, y = col[:na+nb], col[na+nb:]
        norm = x @ x - y @ y
        if norm <= 0:
            raise ValueError('nonpositive TD metric')
        td.xy.append((split(x/np.sqrt(norm)), (0, 0) if tda else split(y/np.sqrt(norm))))
    td.converged = np.ones(nroots, dtype=bool)
    return td


def solve(name, mol, level=4, gpu=False):
    _, method, mode = name.split('-')
    hf, tda = method in ('uhf', 'fc'), mode == 'tda'
    mf = scf.UHF(mol) if hf else dft.UKS(mol, xc='cam-b3lyp' if method == 'cam' else method)
    if not hf:
        mf.grids.level = level
        mf.small_rho_cutoff = 0
    native = gpu and method != 'fc'
    if native:
        mf = mf.to_gpu()
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=150)
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    if native:
        td = mf.TDA() if tda else (mf.TDHF() if hf else mf.TDDFT())
        td.set(nstates=4, conv_tol=1e-7, lindep=1e-19, max_cycle=150).run()
    else:
        td = dense(mf, tda, 1 if method == 'fc' else None)
        if gpu:
            # The GPU TD solver does not implement frozen masks.
            td._scf = mf.to_gpu()
    return td


def extract(path):
    """Validate each calc.inp, calc.out and orca_2json calc.json before saving."""
    rows, arrays = {}, {}
    for folder in sorted(path.iterdir()):
        name = folder.name
        deck = (folder/'calc.inp').read_text()
        mol = molecule(deck)
        out = (folder/'calc.out').read_text()
        if not all(x in out for x in ('Program Version 7.0.0', 'ORCA TERMINATED NORMALLY',
                                      'SCF CONVERGED AFTER', 'CONVERGENCE OF RESIDUAL NORM')):
            raise ValueError(f'incomplete ORCA 7 run in {folder}')
        scf_e, omega, root = re.search(
            r'E\(SCF\)\s*=\s*(\S+)\s+Eh\s+DE\(CIS\)\s*=\s*(\S+)\s+Eh \(Root\s+(\d+)\)',
            out).groups()
        mode = 'CIS/TDA' if name.endswith('-tda') else 'RPA/TD-DFT'
        section = out.split(f' RELAXED {mode} DENSITY POPULATION ANALYSIS')[1]
        label = 'cis{}re.singlet.iroot'+root
        if ('IRoot '+root not in deck or
                not all('calc.'+label.format(k) in section for k in 'pr')):
            raise ValueError(f'inconsistent relaxed root in {folder}')
        overlap, pair = _read_pair(folder, mol, 'UHF', label)
        _check_printed(mol, section, overlap, pair, 'UHF')
        mu = np.fromstring(out.rsplit('Total Dipole Moment    :', 1)[1].splitlines()[0], sep=' ')
        if mu.shape != (3,) or not np.allclose(
                dipole(mol, pair.sum(axis=0)), mu, rtol=0, atol=1e-8):
            raise ValueError(f'inconsistent relaxed dipole in {folder}')
        rows[name] = dict(input=deck, scf=float(scf_e), excitation=float(omega),
                          state=int(root), dipole=mu.tolist())
        arrays[name] = pair
        arrays[name+'_overlap'] = overlap
    if not rows:
        raise ValueError('no ORCA calculations')
    arrays['cases'] = json.dumps(rows, sort_keys=True)
    return arrays


def compare(data, name, level=4, gpu=False):
    ref = json.loads(str(data['cases']))[name]
    mol, state = molecule(ref['input']), ref['state']
    td = solve(name, mol, level, gpu)
    mf = td._scf
    dm = excited_population.densities(td, state, relaxed=True)
    methods = ('mulliken', 'lowdin', 'hirshfeld')
    results = excited_population.analyze(td, state, methods=methods, relaxed=True)
    if results['backend'] != ('gpu' if gpu else 'cpu'):
        raise RuntimeError('unexpected response backend')
    pair, s = data[name], data[name+'_overlap']
    errors = dict(scf=abs(float(mf.e_tot)-ref['scf']),
                  excitation=abs(float(td.e[state-1])-ref['excitation']),
                  density=float(abs(host(dm['relaxed'])-pair).max()),
                  dipole=float(abs(dipole(mol, dm['relaxed'].sum(axis=0))-ref['dipole']).max()))
    for method in methods:
        if method == 'hirshfeld':
            # Apply the same partition to the exported ORCA spin matrices.
            h = stockholder.hirshfeld(mf, dm=pair, level=3, moments=False)
            values = h['charges'], h['spin']
        else:
            values = _partition(mol, s, pair, method)
        for key, value in zip(('charges', 'spin'), values):
            errors[method+'_'+key] = float(abs(results[method][key]-value).max())
    return dict(name=name, state=state, backend=results['backend'], level=level,
                solver='gpu' if gpu and '-fc-' not in name else 'cpu-dense',
                orbital_residual=dm['orbital_residual'], root_residual=dm['root_residual'],
                errors=errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--level', type=int, default=4)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fast-jk', action='store_true')
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.extract:
        np.savez_compressed(args.data, **extract(args.extract))
    else:
        if args.gpu and args.fast_jk:
            import electrolites
            electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
        with np.load(args.data) as data:
            for name in args.names or json.loads(str(data['cases'])):
                item = compare(data, name, args.level, args.gpu)
                print('RESULT', json.dumps(item, allow_nan=False), flush=True)
