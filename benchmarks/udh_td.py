"""Open-shell (UKS) double-hybrid TDA and TDDFT against matched ORCA 7.0.0 runs.

    python -m benchmarks.udh_td --write DIR   # one ORCA deck per directory
    python -m benchmarks.udh_td --read DIR    # extract after running calc.inp in each
    python -m benchmarks.udh_td [--gpu] [--control C] [--parent P] [names]
"""
import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from pyscf import gto

from benchmarks.dh_td import CONTROLS as CLOSED, JFIT, check_control
from electrolites import dh_td
from electrolites._population import array_module, host

DATA_FILE = Path(__file__).with_name('data').joinpath('udh_td_orca7.json')
NROOTS = 3
CASES = {'nh2': (2, 'N 0 0 0\nH 0 .80 .62\nH .05 -.79 .60'),
         'ch2': (3, 'C 0 0 0\nH 0 .99 .62\nH 0 -.99 .62'),
         # Used only with a frozen core. The distortion splits the d-d pairs.
         'tif3': (2, 'Ti 0 0 .05\nF 1.78 0 0\nF -.90 1.55 0\nF -.86 -1.53 0')}
# The LC controls need DCorr 1 and are restricted to NH2.
COVERAGE = {'global': ('nh2', 'ch2'), 'nori': ('nh2',), 'rijonx': ('nh2',)}


def families(control):
    """Hybrid parent -> all TD models sharing it."""
    return {p: list(v['tda']['excitation']) for p, v in CLOSED[control]['cases']['water'].items()}


def deck(name, control, model, tda, dcorr):
    mult, atoms = CASES[name]
    key = 'PBE-QIDH' if model == 'PBE-QIDH-ORCA7' else model
    ri = 'def2/J RIJONX' if control == 'rijonx' else 'NoRI'
    # ORCA 7.0.0 otherwise applies a unit scale for this literal keyword.
    scale = '  ScalMP2C 0.36\n' if control == 'rijonx' and model == 'WB2GP-PLYP' else ''
    scf = ('  TolG 1.e-9\n  TolErr 1.e-9\n  TolE 1.e-12\n'
           '  TolRMSP 1.e-9\n  TolMaxP 1.e-8\n')
    if control == 'rijonx' and model.endswith('WB2PLYP'):
        # The energy of this parent fluctuates by 1e-10 Eh and never meets 1e-12.
        scf = ('  TolG 1.e-7\n  TolErr 1.e-7\n  TolE 1.e-9\n'
               '  TolRMSP 1.e-8\n  TolMaxP 1.e-7\n')
    return (f'! UKS {key} def2-SVP def2-SVP/C VeryTightSCF NoCOSX NoFrozenCore NoAutoStart '
            f'DefGrid3 {ri}\n'
            f'%scf\n  ConvCheckMode 0\n{scf}  MaxIter 150\nend\n'
            f'%method\n  AngularGrid 7\n  IntAcc 7\n  HGridReduced false\n{scale}end\n'
            f'%tddft\n  GridXC 7\n  IntAccXC 7\n  NRoots {NROOTS}\n  MaxDim 60\n'
            f'  TDA {str(tda).lower()}\n  DCorr {dcorr}\n  ETol 1.e-12\n  RTol 1.e-9\nend\n'
            f'* xyz 0 {mult}\n{atoms}\n*\n')


def _runs():
    for control, names in COVERAGE.items():
        for name in names:
            for parent, models in families(control).items():
                for kind in ('tda', 'td'):
                    yield control, name, parent, kind, parent, 0
                    for model in models:
                        yield control, name, parent, kind, model, 4 if control == 'global' else 1


def _path(root, control, name, kind, model, dcorr):
    return Path(root, control, name, kind, model.replace('/', '_')+('-bare' if not dcorr else ''))


def write(root):
    for control, name, _, kind, model, dcorr in _runs():
        path = _path(root, control, name, kind, model, dcorr)
        path.mkdir(parents=True, exist_ok=True)
        path.joinpath('calc.inp').write_text(deck(name, control, model, kind == 'tda', dcorr))


def _energies(path):
    block = path.joinpath('calc.property.txt').read_text().split('$CIS_Energies')[1].split('$End')[0]
    e0 = float(re.search(r'&e0 \[&Type "Double"\]\s+(\S+)', block)[1])
    total = block.split('&totalEnergy')[1].split('&Mult')[0]
    values = [float(v)-e0 for v in re.findall(r'^\d+\s+(\S+)$', total, re.M)]
    if len(values) != NROOTS:
        raise ValueError(f'{path}: expected {NROOTS} energies')
    return values


def read(root):
    out = dict(version='ORCA 7.0.0', units='hartree',
               rows='UKS roots 1 to 3 in the order of the uncorrected energies',
               source='calc.property.txt, totalEnergy minus e0 in the CIS block',
               decks='benchmarks/udh_td.py deck(). DCorr 0 gives uncorrected, 4 (global) or 1 (LC) '
                     'the corrected energies.',
               component_order=CLOSED['global']['component_order'], controls={})
    for control, name, parent, kind, model, dcorr in _runs():
        path = _path(root, control, name, kind, model, dcorr)
        text = path.joinpath('calc.out').read_text()
        if ('ORCA TERMINATED NORMALLY' not in text or path.joinpath('calc.inp').read_text()
                != deck(name, control, model, kind == 'tda', dcorr)):
            raise ValueError(f'{path}: missing, failed or changed run')
        case = (out['controls'].setdefault(control, {}).setdefault(name, {})
                .setdefault(parent, {}).setdefault(kind, dict(excitation={})))
        if not dcorr:
            case['uncorrected'] = _energies(path)
            continue
        case['excitation'][model] = _energies(path)
        rows = re.findall(r'^\S+\s+\d+((?:\s+-?\d+\.\d{5}){10})\s*$', text, re.M)
        if len(rows) == NROOTS and 'components' not in case:
            case['components'] = [[float(v) for v in r.split()] for r in rows]
    return out


def molecule(name):
    mult, atoms = CASES[name]
    return gto.M(atom=atoms.replace('\n', ';'), basis='def2-svp', spin=mult-1, verbose=0)


def solve(mol, model, control='global', gpu=False, level=5, tol=(1e-11, 1e-8),
          atom_grid=None):
    """Converged UKS parent."""
    def build(device):
        mf = dh_td.reference(mol, model, gpu=device, jfit=JFIT if control == 'rijonx' else None)
        mf.grids.level = level
        if atom_grid:
            mf.grids.set(atom_grid=atom_grid, prune=None)
        mf.small_rho_cutoff = 0
        return mf.set(conv_tol=tol[0], conv_tol_grad=tol[1], max_cycle=200)
    mf = build(False)
    mf.kernel()
    if gpu:
        dm = mf.make_rdm1()
        mf = build(True)
        mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError('UKS parent did not converge')
    return mf


def dense(mf, tda, nroots=NROOTS):
    """Lowest roots of the explicit response matrices of the supplied orbitals."""
    from electrolites.soc_td import _action_ab, _diagonalize
    xp = array_module(mf.mo_coeff[0])
    if xp is np:
        from pyscf.tdscf import uks
    else:
        from gpu4pyscf.tdscf import uks
    td = uks.TDA(mf) if tda else uks.TDDFT(mf)
    shape = [(n, len(o)-n) for n, o in zip(mf.mol.nelec, mf.mo_occ)]
    na, n = shape[0][0]*shape[0][1], sum(o*v for o, v in shape)
    a, b = _action_ab(td.gen_vind()[0], n, tda, xp)
    e, x, y = _diagonalize(a, b, tda, nroots, xp, 1e-9)

    def unpack(z):
        return z[:na].reshape(shape[0]), z[na:].reshape(shape[1])
    td.nstates, td.e, td.converged = nroots, host(e), np.ones(nroots, dtype=bool)
    td.xy = [(unpack(x[:, j]), (0, 0) if tda else unpack(y[:, j])) for j in range(nroots)]
    return td


def compare(name, control, a, data=None):
    check_control(a, control)
    data = data or json.loads(DATA_FILE.read_text())
    parent = next(p for p, m in families(control).items() if a['model'] in m)
    ref = data['controls'][control][name][parent]['tda' if a['tda'] else 'td']
    bare = np.asarray(ref['uncorrected'])
    errors = dict(parent=float(abs(a['uncorrected'][:NROOTS]-bare).max()))
    if 'components' in ref:
        terms = np.column_stack([a[k] for k in ('external', 'internal', 'v3', 'components')])
        errors['terms'] = float(abs(terms[:NROOTS]-ref['components']).max())
    for model, w in ref['excitation'].items():
        b = dh_td.reweight(a, model)
        errors[model] = dict(
            excitation=float(abs(b['excitation'][:NROOTS]-w).max()),
            correction=float(abs(b['correction'][:NROOTS]-(np.asarray(w)-bare)).max()))
    return errors


def run(name, control, parent, gpu=False, level=5):
    start = perf_counter()
    mf = solve(molecule(name), parent, control, gpu, level)
    scf_s = perf_counter()-start
    for tda in (True, False):
        start = perf_counter()
        td = dense(mf, tda)
        td_s = perf_counter()-start
        start = perf_counter()
        a = dh_td.analyze(td, parent, auxbasis='def2-svp-ri',
                          doubles='orca7-nori' if control == 'nori' else 'coulomb')
        row = dict(name=name, control=control, model=parent, tda=tda, backend=a['backend'],
                   scf_s=scf_s, td_s=td_s, correction_s=perf_counter()-start,
                   root_residual=float(a['root_residual'].max()),
                   min_abs_denominator=float(a['min_abs_denominator'].min()),
                   uncorrected=a['uncorrected'].tolist(), components=a['components'].tolist(),
                   excitation=a['excitation'].tolist(), errors=compare(name, control, a))
        print('RESULT', json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', metavar='DIR')
    parser.add_argument('--read', metavar='DIR')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--level', type=int, default=5)
    parser.add_argument('--control', choices=COVERAGE)
    parser.add_argument('--parent')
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
        for control in [args.control] if args.control else COVERAGE:
            for name in COVERAGE[control]:
                if args.names and name not in args.names:
                    continue
                for parent in families(control):
                    if args.parent in (None, parent):
                        run(name, control, parent, args.gpu, args.level)
