"""ORCA 7 CAS-srDFT RI options and independent energy-shift diagnostics."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import ao2mo, df, fci

from benchmarks import cas_srdft_roots_orca as exact
from benchmarks.ct_mcpdft_ri_orca import REJECTION, execute


DATA = Path(__file__).with_name('data')/'cas_srdft_roots_ri_orca7.json'
METHODS = ('srPBE', 'srPBE0', 'CI-srPBE0')
MODES = ('NoRI', 'RIJONX', 'RIJCOSX', 'RIJK')
AUX = 'def2-universal-jkfit'


def deck(xc, mode):
    option = mode if mode != 'RIJK' else 'RIJK def2/JK'
    s = exact.deck(xc, 0).replace('NoRI', option).replace('%casscf\n', '%casscf\n TrafoStep RI\n')
    if mode == 'RIJK':
        s = s.replace(' AuxJ "def2/JK"\n AuxJK "def2/JK"\n', '')
    return s


def extract(folder, xc, mode):
    expected = deck(xc, mode)
    text = re.sub(r' +', ' ', (folder/'job.out').read_text())
    if (folder/'job.inp').read_text() != expected or 'Program Version 7.0.0 ' not in text:
        raise ValueError('unexpected input or ORCA version')
    if mode == 'RIJK':
        if REJECTION not in text or 'ORCA TERMINATED NORMALLY' in text:
            raise ValueError('expected the ORCA 7 RIJK rejection')
        return dict(input=expected, error=REJECTION)
    cos = 'on' if mode == 'RIJCOSX' else 'off'
    if ('RI-JK approximation ... off' not in text
            or f'RIJCOSX approximation ... {cos}' not in text
            or ('RI-approximation to the Coulomb term is turned on' in text) != (mode != 'NoRI')
            or '# of basis functions in Aux-JK ... 69' not in text):
        raise ValueError(f'unexpected RI options at {folder}')
    return dict(input=expected, **exact.extract_point(folder, xc, expected, 'RI-MO'))


def load():
    data = json.loads(DATA.read_text())
    if data['version'] != '7.0.0':
        raise ValueError('unexpected ORCA version')
    archive = data['probes']
    for name in METHODS:
        for mode in MODES:
            row = archive[name][mode]
            if row['input'] != deck(name, mode):
                raise ValueError('unexpected RI input')
            if mode == 'RIJK':
                if row['error'] != REJECTION:
                    raise ValueError('unexpected RIJK rejection')
                continue
            if (not 0. <= row['orbital_residual'] < 1.e-8 or len(row['roots']) != 2
                    or not np.isfinite([row['average'], *row['roots']]).all()):
                raise ValueError('invalid RI result')
            if name.startswith('CI-'):
                if (abs(np.mean(row['roots'])-row['average']) > 1.e-9 or
                        abs(row['average']-archive[name[3:]][mode]['average']) > 1.e-9):
                    raise ValueError('inconsistent linearized roots')
    return archive


def contrasts(xc, level=4):
    """First-order changes to the optimized average, in microhartree.

    Compare several distinct choices of metric and fitting coefficients.
    The integrals are varied at fixed CI and MOs of an exact reference.
    No RI-MO or RI-J convention is substituted into production.
    """
    s = exact.reference(xc, level)
    n = s.base.mol.nao
    a = slice(1, 3)
    d = np.diag([2.]+[0.]*(n-1))
    active = np.zeros((n,)*4)
    for w, ci in zip(s.weights, s.ci):
        d1, d2 = fci.direct_spin1.make_rdm12(ci, 2, (1, 1))
        d[a, a] += w*d1
        active[a, a, a, a] += .5*w*d2
    j = .5*d[:, :, None, None]*d
    c = s.mo_coeff

    def raw(mol):
        aux = df.addons.make_auxmol(mol, AUX)
        b = c.T @ df.incore.aux_e2(mol, aux).transpose(2, 0, 1) @ c
        return b.reshape(aux.nao, -1), aux.intor_symmetric('int2c2e'), ao2mo.kernel(mol, c, compact=False)

    b, v, g = raw(s.base.mol)
    b_lr, u, h = raw(s.mc.mol)
    x = np.linalg.solve(v, b)

    def changes(p, metric, ref, t):
        cross = p.T @ x
        fit = x.T @ metric @ x
        models = dict(operator=p.T @ np.linalg.solve(metric, p),
                      one_side=.5*(cross+cross.T), two_sides=fit, robust=cross+cross.T-fit)
        return {k: float(1.e6*((m-ref).ravel() @ t.ravel())) for k, m in models.items()}

    lr = changes(b_lr, u, h, active)
    sr = changes(b-b_lr, v-u, g-h, j)
    archive = load()[xc]
    exact_avg = exact.load()[xc]['points'][2]['average']
    orca = {k: 1.e6*(archive[k]['average']-exact_avg) for k in MODES[:-1]}
    fit = exact.reference(xc, level, auxbasis=AUX)
    return dict(active_lr=lr, coulomb_sr=sr, orca=orca,
                consistent_fit=1.e6*(fit.e_tot-s.e_tot))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    tasks = p.add_mutually_exclusive_group()
    tasks.add_argument('--run', type=Path)
    tasks.add_argument('--collect', type=Path)
    p.add_argument('--level', type=int, default=4)
    args = p.parse_args()
    if args.run:
        args.run.mkdir()
        for name in METHODS:
            for mode in MODES:
                execute(args.run/f'{name}_{mode}', deck(name, mode), reject=mode == 'RIJK')
    elif args.collect:
        rows = {xc: {mode: extract(args.collect/f'{xc}_{mode}', xc, mode)
                     for mode in MODES} for xc in METHODS}
        DATA.write_text(json.dumps(dict(version='7.0.0', probes=rows), indent=2)+'\n')
        load()
    else:
        for name in METHODS[:2]:
            print(name, contrasts(name, args.level), flush=True)
