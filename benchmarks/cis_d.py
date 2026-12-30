"""State- and spin-resolved RI-CIS(D) controls, ORCA 7.0.0 DCorr 4."""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
from pyscf import gto

from benchmarks.triplet_grad import solve
from electrolites import cis_d

DATA = json.loads(Path(__file__).with_name('data').joinpath('cis_d_orca7.json').read_text())


def reference(name, singlet, gpu):
    deck = DATA['cases'][name]['input']
    atoms = deck.split('* xyz ')[1].splitlines()[1:-1]
    mol = gto.M(atom=';'.join(atoms), basis='def2-svp', verbose=0)
    return solve(mol, 'rhf', True, gpu, singlet=singlet)


def compare(name, a):
    if a['parent_fit'] != 'conventional':
        raise ValueError('these ORCA controls require conventional RHF')
    ref = DATA['cases'][name]
    subset = slice(0, 3) if a['singlet'] else slice(3, 6)
    terms = np.column_stack([a[k] for k in ('external', 'internal', 'v3', 'components')])[:3]
    err = abs(terms-np.asarray(ref['components'][subset]))
    errors = {'components': float(err.max())}
    for tag, w in ref['excitation'].items():
        x = cis_d.rescale(a, DATA['scaling'][tag])
        errors[tag] = float(abs(x['excitation'][:3]-w[subset]).max())
    # Each single-channel calculation contains the same bare CIS energy.
    # Recover it and the four shifts from the high-precision total energies.
    energy = ref['excitation']
    keys = [k.lower() for k in DATA['scale_order']]
    if all(k in energy for k in keys):
        single = np.column_stack([energy[k][subset] for k in keys])
        cis = (single.sum(axis=1)-energy['full'][subset])/3
        channels = single-cis[:, None]
        errors['bare_cis'] = float(abs(a['cis'][:3]-cis).max())
        errors['channels'] = float(abs(a['components'][:3]-channels).max())
    return errors


def run(name, gpu=False, repeats=1):
    for singlet in (True, False):
        start = perf_counter()
        td = reference(name, singlet, gpu)
        scf_td = perf_counter()-start
        for i in range(repeats):
            start = perf_counter()
            a = cis_d.analyze(td, auxbasis='def2-svp-ri')
            elapsed = perf_counter()-start
            row = dict(name=name, singlet=singlet, backend=a['backend'], repeat=i,
                       nao=td.mol.nao, naux=a['naux'], scf_td_s=scf_td, correction_s=elapsed,
                       cis=a['cis'].tolist(), excitation=a['excitation'].tolist(),
                       components=a['components'].tolist(), errors=compare(name, a),
                       min_abs_denominator=float(a['min_abs_denominator'].min()),
                       root_residual=float(a['root_residual'].max()),
                       host_hwm_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
            print('RESULT', json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.gpu:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk')
    for name in args.names or DATA['cases']:
        run(name, args.gpu, args.repeats)
