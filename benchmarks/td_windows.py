"""Build and replay spin-resolved ORCA 7 orbital-window controls."""
import argparse
from itertools import product
import json
from pathlib import Path
import re

import numpy as np

from pyscf import gto, scf

from benchmarks.udh_td import CASES, deck as dh_deck
from electrolites import cis_d, dh_td


DATA = Path(__file__).with_name('data') / 'td_windows_orca7.json'
WATER = 'O 0 0 0\nH .05 .76 .60\nH 0 -.81 .56'
# Each four-tuple contains absolute, zero-based inclusive bounds.
WINDOWS = {
    'water': {
        'edge': [(1, 4, 5, 12)],
        'interior': [(2, 3, 7, 13)],
    },
    'nh2': {
        'edge': [(1, 4, 5, 12), (1, 3, 4, 12)],
        'interior': [(1, 3, 6, 12), (2, 3, 5, 13)],
    },
}


def cases():
    for name, choices in WINDOWS.items():
        for tag in choices:
            for method in ('hf', 'b2tda', 'b2full'):
                for dcorr in (0, 4):
                    yield f'{name}-{tag}-{method}-{dcorr}', (name, tag, method, dcorr)


def deck(name, tag, method, dcorr, *, windows=None):
    water = name == 'water'
    if windows is None:
        windows = WINDOWS[name][tag]
    window = ''.join(f'  OrbWin[{s}] = '+','.join(map(str, indices))+'\n'
                     for s, indices in enumerate(windows))
    if water:
        window += '  Triplets true\n'
    if method == 'hf':
        text = ('! UHF def2-SVP def2-SVP/C VeryTightSCF NoCOSX NoFrozenCore NoAutoStart\n'
                '%scf\n  TolE 1.e-12\n  TolG 1.e-9\n  TolErr 1.e-9\n  MaxIter 150\nend\n'
                f'%cis\n{window}  NRoots 3\n  MaxDim 60\n  TDA true\n  DCorr {dcorr}\n'
                '  ETol 1.e-12\n  RTol 1.e-9\nend\n'
                f'* xyz 0 2\n{CASES["nh2"][1]}\n*\n')
    else:
        text = dh_deck('nh2', 'global', 'B2PLYP', method == 'b2tda', dcorr)
        text = text.replace('%tddft\n', '%tddft\n' + window)
    if water:
        text = text.replace('! UHF ', '! RHF ').replace('! UKS ', '! RKS ')
        text = text.split('* xyz')[0] + f'* xyz 0 1\n{WATER}\n*\n'
    return text


def scans():
    """Change each end of the NH2 excitation windows independently."""
    for x in product((0, 1), repeat=5):
        i, j, a, b, c = x
        bounds = [(1, 4-i, 5+a, 12), (1+j, 3, 4+b, 12+c)]
        yield 'factors/'+''.join(map(str, x)), bounds, 4
    for i, j, dcorr in product(range(4), range(4), (0, 4)):
        yield f'bounds/{i}{j}-{dcorr}', [(i, 4, 5, 12), (j, 3, 4, 12)], dcorr


def inputs():
    for name, args in cases():
        yield name, deck(*args)
    for key, bounds, dcorr in scans():
        yield key, deck('nh2', None, 'hf', dcorr, windows=bounds)


def write(root):
    for name, text in inputs():
        sub = root / name
        sub.mkdir(parents=True, exist_ok=True)
        (sub / 'calc.inp').write_text(text)


def read(path, requested, inp, dcorr):
    """Check the deck, version, *printed* ranges and property record."""
    text = (path / 'calc.out').read_text()
    echo = re.findall(r'^\|\s*\d+> (.*)$', text, re.M)
    if (not echo or '****END OF INPUT****' != echo[-1].strip()
            or echo[:-1] != inp.splitlines()):
        raise ValueError(f'{path}: output does not echo the requested input')
    ranges = re.findall(r'Operator \d+:\s+Orbitals\s+(\d+)\.+\s*(\d+)\s+to\s+(\d+)\.+\s*(\d+)', text)
    if ((path / 'calc.inp').read_text() != inp or 'Program Version 7.0.0 ' not in text
            or [tuple(map(int, row)) for row in ranges] != requested):
        raise ValueError(f'{path}: input, program or orbital ranges changed')
    if 'ORCA TERMINATED NORMALLY' not in text:
        if (dcorr and 'ORCA finished by error termination in CIS' in text
                and re.search(r'Doing v\(i,a\)\*T\(i,a\) terms \(RI\)\s+\.\.\.\s*\nORCA finished',
                              text)):
            return {'aborted': 'v(i,a)*T(i,a) (RI)'}
        raise ValueError(f'{path}: unexpected termination')
    record = (path / 'calc.property.txt').read_text().split('$CIS_Energies')[1].split('$End')[0]
    e0 = float(re.search(r'&e0 \[&Type "Double"\]\s+(\S+)', record)[1])
    value = int(re.search(r'&dCorr \[&Type "Integer"\]\s+(\d+)', record)[1])
    totals, mults = record.split('&totalEnergy')[1].split('&Mult')
    energies = [float(v)-e0 for v in re.findall(r'^\d+\s+(\S+)$', totals, re.M)]
    multiplicities = [int(v) for v in re.findall(r'^\d+\s+(\d+)$', mults.split('&RelCorr')[0], re.M)]
    expected = [1]*3+[3]*3 if len(requested) == 1 else [2]*3
    if (value != dcorr or len(energies) != len(expected) or multiplicities != expected
            or not np.isfinite(energies).all()):
        raise ValueError(f'{path}: invalid properties for DCorr={dcorr} {multiplicities}')
    return {'omega': energies}


def collect(root):
    out = dict(version='ORCA 7.0.0', units='Eh', source='CIS_Energies.totalEnergy - e0',
               decks='benchmarks.td_windows.deck, last digit is DCorr',
               rows='water S1-S3, T1-T3 or NH2 roots 1-3 in the original response order',
               cases={})
    for key, args in cases():
        name, tag, _, dcorr = args
        out['cases'][key] = read(root / key, WINDOWS[name][tag], deck(*args), dcorr)
    out['scans'] = {}
    for key, bounds, dcorr in scans():
        inp = deck('nh2', None, 'hf', dcorr, windows=bounds)
        values = read(root / key, bounds, inp, dcorr)
        out['scans'][key] = values
    return out


def reference(name, hf, gpu, level):
    water = name == 'water'
    mol = gto.M(atom=WATER if water else CASES[name][1], basis='def2-svp', verbose=0,
                spin=0 if water else 1)
    if hf:
        mf = scf.RHF(mol) if water else scf.UHF(mol)
        if gpu:
            mf = mf.to_gpu()
    else:
        mf = dh_td.reference(mol, 'B2PLYP', gpu=gpu)
        mf.grids.level, mf.small_rho_cutoff = level, 0
    mf.set(conv_tol=1e-11, conv_tol_grad=1e-8, max_cycle=200).kernel()
    if not mf.converged:
        raise RuntimeError(f'{name}: unconverged reference')
    return mf


def response(mf, window, method, solver, singlet):
    """Compute both stages from the same response, without using ORCA data."""
    water = len(window) == 1
    occ = tuple(list(range(i, j+1)) for i, j, _, _ in window)
    vir = tuple(list(range(a, b+1)) for _, _, a, b in window)
    td = (mf.TDDFT() if method == 'b2full' else mf.TDA())
    td.set(nstates=3, conv_tol=1e-9, lindep=1e-22, max_cycle=150)
    if water:
        td.singlet = singlet
    sol = cis_d.solve_window(td, occupied=occ[0] if water else occ,
                             virtual=vir[0] if water else vir, solver=solver)
    if method == 'hf':
        out = cis_d.analyze(sol, auxbasis='def2-svp-ri')
    else:
        out = dh_td.analyze(sol, 'B2PLYP', auxbasis='def2-svp-ri')
    return sol, out


def evaluate(mf, window, method, solver):
    ans = []
    for singlet in ((True, False) if len(window) == 1 else (None,)):
        sol, out = response(mf, window, method, solver, singlet)
        ans.append(np.stack((sol.e, out['excitation'], out['root_residual'])))
    return np.hstack(ans)


def sweep(mf, solver):
    """All 64 controls with one SCF and one response per distinct window."""
    ref = json.loads(DATA.read_text())['scans']
    done = {}
    err = {0: [], 4: []}
    missing = 0
    for key, bounds, dcorr in scans():
        idx = tuple(bounds)
        if idx not in done:
            done[idx] = evaluate(mf, bounds, 'hf', solver)
        row = ref[key]
        if 'omega' in row:
            target = done[idx][int(dcorr != 0)]
            np.testing.assert_allclose(target, row['omega'], atol=3e-7, rtol=0)
            err[dcorr].append(max(abs(target-row['omega'])))
        else:
            missing += 1
            print(key, row['aborted'], 'computed CIS(D)', done[idx][1])
    print(len(done), 'distinct NH2 windows,', missing, 'absent ORCA values')
    for stage, values in err.items():
        print(f'DCorr={stage}: {len(values)} comparable, max error {max(values):.3g} Eh')
    return err


def determinant_check(level, subset=None):
    """All nine NH2 interior roots, including full X+Y and unscaled terms."""
    from benchmarks.td_window_fci import determinants
    bounds = WINDOWS['nh2']['interior']
    for hf in (True, False):
        if subset and subset != ('hf' if hf else 'b2'):
            continue
        mf = reference('nh2', hf, False, level)
        for method in (('hf',) if hf else ('b2tda', 'b2full')):
            active, terms = response(mf, bounds, method, 'dense', None)
            full = method == 'b2full'
            explicit = [determinants(active, root, 'def2-svp-ri', nonunit=full,
                                     projection='x+y') for root in range(3)]
            error = abs(terms['components']-explicit)
            print(method, 'explicit determinant error (CTss, CTos, CUss, CUos)', error.max(axis=0))
            np.testing.assert_allclose(terms['components'], explicit, atol=2e-10, rtol=0)


def compare(gpu, solver, level, subset=None):
    data = json.loads(DATA.read_text())['cases']
    for name, select in WINDOWS.items():
        for hf in (True, False):
            if subset and subset != ('hf' if hf else 'b2'):
                continue
            mf = reference(name, hf, gpu, level)
            for tag, window in select.items():
                for method in (('hf',) if hf else ('b2tda', 'b2full')):
                    key = f'{name}-{tag}-{method}'
                    om, exc, res = evaluate(mf, window, method, solver)
                    raw = np.asarray(data[key+'-0']['omega'])
                    corr = data[key+'-4']
                    validate = hf or level == 5
                    if validate:
                        np.testing.assert_allclose(om, raw, atol=5.e-7, rtol=0)
                    d0 = max(abs(om-raw))
                    record = f'{key:24s} res={max(res):.3g} raw={d0:.3g}'
                    if 'omega' in corr:
                        ref = np.asarray(corr['omega'])
                        if validate:
                            np.testing.assert_allclose(exc, ref, atol=5.e-7, rtol=0)
                            np.testing.assert_allclose(exc-om, ref-raw, atol=2.e-7, rtol=0)
                        d1 = max(abs(exc-ref))
                        d2 = max(abs((exc-om)-(ref-raw)))
                        print(f'{record} corrected={d1:.3g} shift={d2:.3g}')
                    else:
                        print(record, 'ORCA DCorr aborted, computed', exc)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--write', type=Path)
    mode.add_argument('--collect', type=Path)
    mode.add_argument('--scan', action='store_true')
    mode.add_argument('--determinants', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--solver', choices=('auto', 'dense', 'iterative'), default='auto')
    parser.add_argument('--level', type=int, default=5)
    parser.add_argument('--subset', choices=('hf', 'b2'))
    args = parser.parse_args()
    if args.write:
        write(args.write)
    elif args.collect:
        print(json.dumps(collect(args.collect), indent=2))
    elif args.scan:
        sweep(reference('nh2', True, args.gpu, args.level), args.solver)
    elif args.determinants:
        determinant_check(args.level, args.subset)
    else:
        compare(args.gpu, args.solver, args.level, args.subset)
