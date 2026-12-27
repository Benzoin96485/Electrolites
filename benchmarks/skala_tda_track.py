"""Stress the two neighbouring water singlets with a static electric field.

The diagonal crossing estimate uses the difference of the relaxed
permanent dipoles of roots 2 and 3. At each independent field compare
a match against the zero-field roots to a local match from the previous
step. A change of character need not be a change of adiabatic index.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from pyscf import gto

from benchmarks.skala_check import MOLECULES
from benchmarks.skala_cubic_check import _field_run, _minimum
from benchmarks.skala_hessian_check import _scf
from benchmarks.skala_tda_check import _det_overlap


def _roots(mf, casida):
    td = mf.TDDFT() if casida else mf.TDA()
    td.conv_tol = 3.e-7
    td.chkfile = None
    td.kernel(nstates=5)
    return td


def _vectors(td, part):
    return np.stack([np.tile(pair[part].ravel(), 2) for pair in td.xy])


def _checked_similarity(td, shifted, casida, prefix=''):
    """Independent contractions using explicit determinant products."""
    similarity, metric = td.state_similarity(shifted, return_metric=True)
    overlap = _det_overlap(td._scf, shifted._scf)
    x1, x2 = _vectors(td, 0), _vectors(shifted, 0)
    xx = x1 @ overlap @ x2.T
    if casida:
        y1, y2 = _vectors(td, 1), _vectors(shifted, 1)
        yy = y1 @ overlap @ y2.T
        n1 = np.linalg.norm(np.hstack((x1, y1)), axis=1)
        n2 = np.linalg.norm(np.hstack((x2, y2)), axis=1)
        raw = (xx+yy)/np.outer(n1, n2)
        error = float(max(abs(raw-similarity).max(), abs(xx-yy-metric).max()))
        results = dict(similarity=similarity.tolist(), metric=metric.tolist())
    else:
        error = float(abs(similarity-xx).max())
        results = dict(overlap=similarity.tolist())
    if not error < 1.e-10:
        raise RuntimeError(f'Slater determinant contraction error {error}')
    return {prefix+k: v for k, v in dict(results, error=error).items()}


def _match(td, shifted, state):
    try:
        data = td.follow_state(shifted, state=state, return_info=True)
    except RuntimeError as error:
        if 'ambiguous' not in str(error) and 'degenerate' not in str(error):
            raise
        return dict(error=str(error))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--casida', action='store_true')
    opts = parser.parse_args()
    opts.reference = False
    _, atom, spin = MOLECULES[0]
    mol = gto.M(atom=atom, spin=spin, basis='def2-svp', verbose=0)
    mf = _scf(mol, opts, 0, None)
    td = _roots(mf, opts.casida)
    driver = td.nuc_grad_method()
    dipole = np.stack([driver.relaxed_dipole(state=s) for s in (2, 3)])
    gap = td.e[2]-td.e[1]
    change = dipole[1]-dipole[0]
    crossing = gap*change/(change @ change)
    print('reference', td.e, 'dipoles', dipole, 'field', crossing, flush=True)
    data = dict(versions={k: version(k) for k in ('pyscf', 'torch', 'pyscf-dispersion')},
                device=opts.device, basis='def2-svp', level=0, atom=atom,
                dipole=dipole.tolist(), crossing=crossing.tolist(), energies=td.e.tolist(),
                samples=[])
    if opts.casida:
        data['casida'] = True
    previous = td
    for factor in np.arange(.25, 3.01, .25):
        trial = _field_run(mf, factor*crossing)
        shifted = _roots(trial, opts.casida)
        direct = _checked_similarity(td, shifted, opts.casida)
        nearby = _checked_similarity(previous, shifted, opts.casida, 'local_')
        matches = [_match(td, shifted, state) for state in (2, 3)]
        local = [_match(previous, shifted, state) for state in (2, 3)]
        data['samples'].append(dict(factor=float(factor), energies=shifted.e.tolist(),
                                    occupied=_minimum(mf, trial), matches=matches, local=local,
                                    **direct, **nearby))
        previous = shifted
        scores = np.array(direct['similarity' if opts.casida else 'overlap'])
        print(factor, shifted.e[1:3], scores[1:3, 1:3], matches, flush=True)
        opts.out.write_text(json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
