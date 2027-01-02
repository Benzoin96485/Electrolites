"""Optical transition fields on the archived static sTDA solvent controls."""
import argparse
import json

import numpy as np
from pyscf.data.nist import HARTREE2EV

from benchmarks.stda_grad_orca import DATA, STEPS, _cavity, _selection, _setup
from electrolites import stda, stda_grad

CASES = {'h2s-sTDDFT-water': 3, 'strong-ph2-sTDA-cpcmc': 1}


def _eps(row, dielectric):
    # The archived point model implements COSMO scaling through a C-PCM
    # solver. Use the same change of variable for the optical dielectric.
    return (2*dielectric+1)/3 if row['cavity']['scaling'] == 'COSMO' else dielectric


def compare(name, state, *, gpu=False, optical_eps=1.3328**2):
    with np.load(DATA) as archive:
        cases = json.loads(str(archive['metadata']))['cases']
    samples = []
    pairs = []
    j = state-1
    for h in STEPS:
        row = cases[f'{name}_{h}']
        mf, opts = _setup(row['input'])
        if gpu and not h:
            mf = mf.to_gpu()
        mf = _cavity(mf, row['cavity'])
        mf.conv_tol, mf.conv_tol_grad = 1.e-12, 1.e-8
        mf.max_cycle = 150
        mf.kernel()
        if not mf.converged or len(mf.with_solvent.v_grids_n) != row['cavity']['points']:
            raise ValueError(f'{name} SCF or cavity at {h}')
        options = dict(opts, solvent='response', optical_eps=_eps(row, optical_eps))
        r = stda.analyze(mf, nroots=state+1, multipoles=False, **options)
        pairs.append(_selection(r))
        if np.diff(r['energy'][max(j-1, 0):j+2]).min() < 1.e-5:
            raise ValueError(f'{name} root is not isolated')
        samples.append([mf.e_tot, r['energy'][j]])
        if h:
            continue
        grad = stda_grad.analyze(mf, state, **options)
        static = stda.analyze(mf, nroots=state, multipoles=False, solvent='orbitals', **opts)
        if not np.array_equal(_selection(static), pairs[-1]):
            raise ValueError('optical coupling changed the selected pairs')
        factor = grad['surface']['optical_factor']
        energy = r['energy'][j]
        # At fixed orbitals the explicit coupling is linear in the dielectric
        # factor. Differentiating the eigenvalue checks the X+Y normalization.
        delta = 1.e-4
        variation = []
        for t in (-1., 1.):
            new = dict(options, optical_eps=1/(1-factor-t*delta))
            variation.append(stda.analyze(mf, nroots=state, multipoles=False, **new)['energy'][j])
        slope = (variation[1]-variation[0])/(2*delta)
        result = dict(printed_eV=row['excitation_eV'][j], static_eV=float(static['energy_ev'][j]),
                      optical_eV=float(energy*HARTREE2EV), coupling=grad['surface']['coupling'],
                      factor_error=float(slope*factor-grad['surface']['coupling']),
                      transition_gradient=float(grad['surface']['transition_gradient'][2, 1]))
    if any(not np.array_equal(p, pairs[2]) for p in pairs):
        raise ValueError(f'{name} selection changes across displacements')
    g0, g1 = np.array([1., -8., 0., 8., -1.]) @ samples/.024
    result.update(excitation_error=float(grad['excitation_gradient'][2, 1]-g1),
                  total_error=float(grad['gradient'][2, 1]-g1-g0))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true', help='device central analytic response')
    args = parser.parse_args()
    for name, state in CASES.items():
        print(name, state, compare(name, state, gpu=args.gpu), flush=True)
