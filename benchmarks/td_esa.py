"""Full X,Y absorption against the archived Dalton double residues.

python -m benchmarks.td_esa --level 4
python -m benchmarks.td_esa --level 4 --gpu
python -m benchmarks.td_esa --level 4 --orca
python -m benchmarks.td_esa --timing --gpu --repeat 3
"""
import argparse
import json
from time import perf_counter

import numpy as np
from pyscf import dft, gto, scf

from benchmarks.td_esa_native import DATA, MODELS
from electrolites import ops, soc_td


def reference(atom, basis, unit, xc, gpu, level):
    mol = gto.M(atom=atom, basis=basis, unit=unit, verbose=0)
    mf = scf.RHF(mol) if xc == 'hf' else dft.RKS(mol, xc=xc)
    if gpu:
        mf = mf.to_gpu()
    if xc != 'hf':
        mf.grids.level = level
    return mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)


def roots(mf, nroots, singlet):
    return soc_td._solve_channels(mf, nroots, False, 'dense', 1e-9, 80, None,
                                   singlet_only=singlet, triplet_only=not singlet)[0][0]


def dalton_reference(xc, gpu=False, level=3):
    source = json.loads(DATA.read_text())['molecule'].splitlines()
    return reference(';'.join(source[n] for n in (6, 8, 9)), '3-21g', 'Bohr', xc, gpu, level)


def errors(result, name):
    """Allow a sign for each pair in each independent external run."""
    cases = json.loads(DATA.read_text())['dalton']
    target = cases[name]
    err = dict(energy=float(max(abs(result['root_energy']-target['energy']))))
    pairs = [f'{i}-{j}' for i, j in zip(result['initial'], result['final'])]
    w = np.asarray(target['energy'])
    delta = w[result['final']-1]-w[result['initial']-1]
    for gauge, key, ref in [('length', 'dipole', target),
                            ('velocity', 'velocity', cases[name+'-v'])]:
        vectors = np.asarray([ref['moments'][pair] for pair in pairs])
        same = np.max(abs(result[key]-vectors), axis=1)
        opposite = np.max(abs(result[key]+vectors), axis=1)
        err[key] = float(max(np.minimum(same, opposite)))
        factor = delta if gauge == 'length' else 1/delta
        f = (2./3)*factor*(vectors**2).sum(axis=1)
        err['f_'+gauge] = float(max(abs(result['f_'+gauge]-f)))
    err['dalton_diagonal_velocity'] = float(np.max(abs(np.asarray(
        [cases[name+'-v']['moments'][f'{k}-{k}'] for k in (1, 2, 3)]))))
    return err


def compare(gpu, level):
    for xc in MODELS:
        mf = dalton_reference(xc, gpu, level)
        for sg in (True, False):
            td = roots(mf, 3, sg)
            name = xc + ('' if sg else '-t')
            for method in ('quadratic', 'unrelaxed'):
                result = ops.transient(td, 'all', method=method)
                yield dict(name=name, backend=result['backend'], method=method, level=level,
                           max_error=errors(result, name), f_length=result['f_length'].tolist(),
                           f_velocity=result['f_velocity'].tolist())


def compare_orca(gpu, level):
    """Compare matching TDA lines and full root energies for the ORCA controls."""
    from benchmarks.transient import CASES, build_reference
    cases = json.loads(DATA.read_text())['orca']
    for xc in ('rhf', 'pbe', 'pbe0'):
        ref = CASES[f'water-{xc}-tda']
        mf = build_reference(ref, gpu=gpu, level=level)
        tda = soc_td._solve_channels(mf, 5, True, 'dense', 1e-9, 80, None, singlet_only=True)[0][0]
        cis = ops.transient(tda, 'all')
        xy = roots(mf, 5, True)
        r = ops.transient(xy, 'all', method='quadratic')
        raw = ops.transient(xy, 'all', method='unrelaxed')
        records = [cis, ref['transient'], r, raw]
        pairs = [list(zip(t['initial'], t['final'])) for t in records]
        values = [np.array([t['f_length'][p.index(q)] for q in pairs[0]])
                  for t, p in zip(records, pairs)]
        k = pairs[0].index((1, 2))
        root_error = abs(r['root_energy']-cases[xc+'-full']['energy'])
        yield dict(name=xc, backend=r['backend'], level=level,
                   max_cis_f_error=float(max(abs(values[0]-values[1]))),
                   max_full_root_error=float(max(root_error)),
                   cis_12=values[0][k], orca_cis_12=values[1][k],
                   quadratic_12=values[2][k], unrelaxed_12=values[3][k])


TIMING = {
    'h4': ('H 0 0 0; H .71 .13 .16; H 1.2 1.12 1.2; H 1.35 1.52 1.81', 'sto-3g', 'hf', 4),
    'water': ('O 0 0 0; H .08 .77 .6; H 0 -.81 .56', 'def2-svp', 'hf', 5),
    'water-pbe0': ('O 0 0 0; H .08 .77 .6; H 0 -.81 .56', 'def2-svp', 'pbe0', 5),
    'peroxide': ('O 0 .735 0; O 0 -.735 0; H .73 .97 .60; H -.73 -.97 .60', 'def2-svp', 'hf', 8),
    'peroxide-pbe0': ('O 0 .735 0; O 0 -.735 0; H .73 .97 .60; H -.73 -.97 .60',
                      'def2-svp', 'pbe0', 8),
}


def timing(name, gpu, repeat, level):
    """Warm medians include all kernels and host transfers in ops.transient."""
    if gpu:
        import cupy as cp

    def now():
        if gpu:
            cp.cuda.get_current_stream().synchronize()
        return perf_counter()

    atom, basis, xc, nroots = TIMING[name]
    start = now()
    mf = reference(atom, basis, 'Angstrom', xc, gpu, level)
    end_scf = now()
    td = roots(mf, nroots, True)
    end_td = now()
    elapsed = []
    for _ in range(repeat+1):
        start_qr = now()
        r = ops.transient(td, 'all', method='quadratic', return_density=True)
        elapsed.append(now()-start_qr)
    return r, dict(name=name, backend=r['backend'], nao=mf.mol.nao, level=level,
                   roots=nroots, pairs=len(r['energy']), repeat=repeat,
                   scf_s=end_scf-start, td_s=end_td-end_scf, first_s=elapsed[0],
                   median_s=float(np.median(elapsed[1:])),
                   min_distance=float(min(r['pole_distance'])),
                   residual=float(max(r['response_residual'])))


def timed(gpu, names, repeat, level):
    for name in names:
        cpu, report = timing(name, False, repeat, level)
        yield report
        if gpu:
            device, other = timing(name, True, repeat, level)
            other['speedup'] = report['median_s']/other['median_s']
            other['max_error'] = {key: float(max(abs(cpu[key]-device[key])))
                                  for key in ('energy', 'f_length', 'f_velocity')}
            yield other


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--timing', action='store_true')
    modes.add_argument('--orca', action='store_true')
    parser.add_argument('--level', type=int, default=3)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.repeat < 1 or set(args.names)-TIMING.keys() or (args.names and not args.timing):
        parser.error('specify positive repeats and optional timing case names')
    if args.gpu:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk')
    if args.timing:
        rows = timed(args.gpu, args.names or TIMING, args.repeat, args.level)
    else:
        rows = compare_orca(args.gpu, args.level) if args.orca else compare(args.gpu, args.level)
    for row in rows:
        print(json.dumps(row, allow_nan=False), flush=True)
