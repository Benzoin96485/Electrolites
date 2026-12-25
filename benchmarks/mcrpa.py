"""MC-RPA, MC-TDA, core windows and polarizabilities against ORCA 7 (stored data)."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import gto, mcscf, scf
from pyscf.data.nist import HARTREE2WAVENUMBER

from electrolites import mcrpa

CASES = json.loads(Path(__file__).with_name('data').joinpath('mcrpa_orca7.json').read_text())


def reference(name, gpu=False, density_fit=False):
    """CASSCF of the stored ORCA input, exact integrals unless requested."""
    text = CASES[name]['input']
    words = text.split()
    ne, no, mult = (int(words[words.index(k)+1]) for k in ('nel', 'norb', 'mult'))
    atoms = text.split('* xyz')[1].split('\n', 1)[1].split('*')[0]
    mol = gto.M(atom=atoms, basis='def2-svp', spin=mult-1, verbose=0)
    mf = scf.ROHF(mol) if mult > 1 else scf.RHF(mol)
    if density_fit:
        mf = mf.density_fit()
    mf.run(conv_tol=1e-12)
    if gpu:
        from electrolites.casscf_gpu import CASSCF
    else:
        CASSCF = mcscf.CASSCF
    mc = CASSCF(mf, no, ne)
    mc.conv_tol, mc.conv_tol_grad, mc.max_cycle_macro = 1e-10, 5e-6, 300
    mc.fcisolver.conv_tol = 1e-13
    mc.kernel()
    if not mc.converged:
        raise RuntimeError('CASSCF not converged')
    return mcrpa.refine(mc)


def compare(name, mc, nstates=8):
    """Match every stored root to the nearest calculated one."""
    case = CASES[name]
    r = mcrpa.run(mc, nstates, tda='TDA true' in case['input'],
                  core=[0] if 'DoCVS true' in case['input'] else None, conv_tol=1e-6)
    e = np.asarray(case['energy_cm1'])/HARTREE2WAVENUMBER
    index = abs(r['energy'][:, None]-e).argmin(axis=0)
    out = dict(name=name, e_cas=mc.e_tot-case['e_cas'], index=index.tolist(),
               energy=(r['energy'][index]-e).tolist(), calculated=r['energy'].tolist(),
               converged=bool(r['converged'].all()), gradient=r['response'].gradient_norm)
    for key in ('f_length', 'f_velocity'):
        if key in case:
            out[key] = (r[key][index]-case[key]).tolist()
            out[key+'_calculated'] = r[key].tolist()
    if case.get('nto'):
        # ORCA prints singular values of the full transition density.
        out['nto'] = [float(abs(np.linalg.svd(r['response']._density(
            r['x'][i], r['y'][i]), compute_uv=False)[:len(n)]-n).max())
            for i, n in zip(index, case['nto'])]
    if 'polarizability' in case:
        alpha = r['response'].polarizability()
        out['polarizability'] = float(abs(alpha-case['polarizability']).max())
    return out, r


def main(names, gpu, density_fit):
    done = {}
    for name in names or CASES:
        key = name.split('_')[0]
        if key not in done:
            done[key] = reference(name, gpu, density_fit)
        start = perf_counter()
        out = compare(name, done[key])[0]
        out['seconds'] = perf_counter()-start
        print('RESULT', json.dumps(out), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--density-fit', action='store_true')
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    main(args.names, args.gpu, args.density_fit)
