"""Frozen occupied cores for UHF CIS(D) and UKS double hybrids against ORCA 7.0.0.

    python -m benchmarks.ufrozen_td --write DIR   # one ORCA deck per directory
    python -m benchmarks.ufrozen_td --read DIR    # extract after running calc.inp in each
    python -m benchmarks.ufrozen_td [--gpu] [--solver S] [--control C] [names]
"""
import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from pyscf import scf

from benchmarks import udh_td
from benchmarks.frozen_td import DATA as CLOSED
from electrolites import cis_d, dh_td

DATA_FILE = Path(__file__).with_name('data').joinpath('ufrozen_td_orca7.json')
NROOTS = udh_td.NROOTS
SCALING = CLOSED['scaling']
# Leading orbitals frozen in each spin. TiF3 loses Ti 1s, 2s, 2p and F 1s.
CORES = {'nh2': 1, 'ch2': 1, 'tif3': 8}
MODELS = {'hf': ('RHF', 'SCS'), 'global': ('B2PLYP', 'SCS/SOS-B2PLYP21'),
          'nori': ('WB2PLYP', 'SCS/SOS-WB2PLYP'), 'rijonx': ('WB2PLYP', 'SCS/SOS-WB2PLYP')}
# One or two extra roots keep an iterative solver from skipping a wanted one.
# TiF3 has four roots below 0.1 Eh. The fifth converges slowly in full TDDFT.
NSTATES = {'nh2': 5, 'ch2': 5, 'tif3': 4}
# Pruned level 5 shifts the TiF3 d-d roots by 4.6e-5 Eh.
TIF3_GRID = {'Ti': (120, 974), 'F': (100, 974)}
COVERAGE = {'nh2': ('hf', 'global', 'nori', 'rijonx'), 'ch2': ('hf', 'global'),
            'tif3': ('hf', 'global')}


def deck(name, control, model, tda, dcorr):
    nc = CORES[name]
    window = f'  OrbWin[0] = {nc},-1,-1,-1\n  OrbWin[1] = {nc},-1,-1,-1\n'
    if control != 'hf':
        return udh_td.deck(name, control, model, tda, dcorr).replace('%tddft\n', '%tddft\n'+window)
    mult, atoms = udh_td.CASES[name]
    scs = '  DoSCS true\n  SCSPar 0.333,1.2,0.43,1.24\n' if model == 'SCS' else ''
    return ('! UHF def2-SVP def2-SVP/C VeryTightSCF NoCOSX NoFrozenCore NoAutoStart\n'
            '%scf\n  TolE 1.e-12\n  TolG 1.e-9\n  TolErr 1.e-9\n  MaxIter 150\nend\n'
            f'%cis\n{window}  NRoots {NROOTS}\n  MaxDim 60\n  TDA true\n  DCorr {dcorr}\n{scs}'
            '  ETol 1.e-12\n  RTol 1.e-9\nend\n'
            f'* xyz 0 {mult}\n{atoms}\n*\n')


def _runs():
    for name, controls in COVERAGE.items():
        for control in controls:
            parent, scaled = MODELS[control]
            for kind in ('tda',) if control == 'hf' else ('tda', 'td'):
                for model, dcorr in ((parent, 0), (parent, 1), (scaled, 1)):
                    yield control, name, kind, model, dcorr and (1 if control in ('nori', 'rijonx') else 4)


def write(root):
    for control, name, kind, model, dcorr in _runs():
        path = udh_td._path(root, control, name, kind, model, dcorr)
        path.mkdir(parents=True, exist_ok=True)
        path.joinpath('calc.inp').write_text(deck(name, control, model, kind == 'tda', dcorr))


def read(root):
    out = dict(version='ORCA 7.0.0', units='hartree', cores=CORES,
               rows='Unrestricted roots 1 to 3. CIS_Energies totalEnergy minus e0.',
               decks='benchmarks/ufrozen_td.py deck(). DCorr 0 gives uncorrected, 4 or 1 (LC) '
                     'the corrected energies.',
               component_order=CLOSED['component_order'], cases={})
    for control, name, kind, model, dcorr in _runs():
        path = udh_td._path(root, control, name, kind, model, dcorr)
        text = path.joinpath('calc.out').read_text()
        if ('ORCA TERMINATED NORMALLY' not in text or path.joinpath('calc.inp').read_text()
                != deck(name, control, model, kind == 'tda', dcorr)):
            raise ValueError(f'{path}: missing, failed or changed run')
        case = (out['cases'].setdefault(name, {}).setdefault(control, {})
                .setdefault(kind, dict(excitation={})))
        if not dcorr:
            case['uncorrected'] = udh_td._energies(path)
            continue
        case['excitation'][model] = udh_td._energies(path)
        rows = re.findall(r'^\S+\s+\d+((?:\s+-?\d+\.\d{5}){10})\s*$', text, re.M)
        if len(rows) == NROOTS and 'components' not in case:
            case['components'] = [[float(v) for v in r.split()] for r in rows]
    return out


def reference(name, control, gpu=False, level=5):
    mol = udh_td.molecule(name)
    # Rounding of the total energy near -1147 Eh prevents tighter limits for TiF3.
    heavy = name == 'tif3'
    if control != 'hf':
        return udh_td.solve(mol, MODELS[control][0], control, gpu, level,
                            (1e-9, 1e-6) if heavy else (1e-11, 1e-8),
                            TIF3_GRID if heavy else None)
    tol = (1e-9, 1e-6) if heavy else (1e-12, 1e-9)
    mf = scf.UHF(mol).run(conv_tol=tol[0], conv_tol_grad=tol[1], max_cycle=200)
    if gpu and mf.converged:
        dm = mf.make_rdm1()
        mf = scf.UHF(mol).to_gpu().set(conv_tol=max(tol[0], 1e-10), conv_tol_grad=max(tol[1], 1e-8), max_cycle=200)
        mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError(f'UHF for {name} did not converge')
    return mf


def response(mf, tda, nstates):
    """A fresh response object on the device of the parent."""
    gpu = hasattr(mf.mo_coeff[0], 'get') or hasattr(mf.mo_coeff, 'get')
    if gpu:
        from gpu4pyscf import tdscf
    else:
        from pyscf import tdscf
    if tda:
        td = mf.TDA()
    else:
        td = tdscf.uks.TDDFT(mf)
    return td.set(nstates=nstates, conv_tol=1e-9, lindep=1e-22 if gpu else 1e-20, max_cycle=150)


def calculate(mf, name, control, tda, *, solver='auto', data=None):
    ref = (data or json.loads(DATA_FILE.read_text()))['cases'][name][control]['tda' if tda else 'td']
    start = perf_counter()
    roots = cis_d.solve_frozen(response(mf, tda, NSTATES[name]), CORES[name], solver=solver)
    td_s = perf_counter()-start
    start = perf_counter()
    parent, scaled = MODELS[control]
    if control == 'hf':
        a = cis_d.analyze(roots, auxbasis='def2-svp-ri')
        b, bare = cis_d.rescale(a, SCALING[scaled]), a['cis']
    else:
        a = dh_td.analyze(roots, parent, auxbasis='def2-svp-ri',
                          doubles='orca7-nori' if control == 'nori' else 'coulomb')
        b, bare = dh_td.reweight(a, scaled), a['uncorrected']
    correction_s = perf_counter()-start
    terms = np.column_stack([a[k] for k in ('external', 'internal', 'v3', 'components')])
    delta = bare[:NROOTS]-ref['uncorrected']
    errors = dict(parent=float(abs(delta).max()),
                  terms=float(abs(terms[:NROOTS]-ref['components']).max()))
    for model, result in ((parent, a), (scaled, b)):
        diff = result['excitation'][:NROOTS]-ref['excitation'][model]
        errors[model] = dict(excitation=float(abs(diff).max()),
                             correction=float(abs(diff-delta).max()))
    return dict(name=name, control=control, ncore=a['ncore'], tda=tda, solver=roots.solver_used,
                backend=a['backend'], td_s=td_s, correction_s=correction_s,
                root_residual=float(max(a['root_residual'])),
                min_abs_denominator=float(min(a['min_abs_denominator'])),
                uncorrected=bare.tolist(), excitation=a['excitation'].tolist(),
                scaled=b['excitation'].tolist(), terms=terms.tolist(), errors=errors)


def check(row):
    """Agreement with ORCA for one row, limited by printed decimals for the terms."""
    errors = dict(row['errors'])
    bare = 2.5e-6 if row['control'] in ('nori', 'rijonx') else 2e-6 if row['name'] == 'tif3' else 1e-6
    assert errors.pop('parent') < (1e-7 if row['control'] == 'hf' else bare)
    assert errors.pop('terms') < (8e-6 if row['name'] == 'tif3' else 5.5e-6)
    assert max(v['correction'] for v in errors.values()) < 5e-7
    assert max(v['excitation'] for v in errors.values()) < bare


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', metavar='DIR')
    parser.add_argument('--read', metavar='DIR')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--solver', choices=['auto', 'dense', 'iterative'], default='auto')
    parser.add_argument('--control', choices=MODELS)
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.write:
        write(args.write)
    elif args.read:
        print(json.dumps(read(args.read), indent=1))
    else:
        if args.gpu:
            import electrolites
            electrolites.patch('fastj', 'fastk', 'fastjk')
        for name in args.names or COVERAGE:
            for control in COVERAGE[name]:
                if args.control not in (None, control):
                    continue
                start = perf_counter()
                mf = reference(name, control, args.gpu)
                scf_s = perf_counter()-start
                for tda in (True,) if control == 'hf' else (True, False):
                    row = calculate(mf, name, control, tda, solver=args.solver)
                    print('RESULT', json.dumps(dict(row, scf_s=scf_s), allow_nan=False), flush=True)
