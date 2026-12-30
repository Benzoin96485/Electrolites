"""Generate, audit and replay ORCA 7 inputs with independent SCF and /C fits."""
import argparse
from itertools import product
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from benchmarks import td_windows, ucis_d, udh_td
from benchmarks.td_df_control import AUX, JFIT, JKFIT
from electrolites import cis_d, dh_td


DATA = Path(__file__).with_name('data') / 'td_df_orca7.json'
METHODS = {'cis': None, 'b2tda': 'B2PLYP', 'b2td': 'B2PLYP',
           'wb2tda': 'WB2PLYP', 'wb2td': 'WB2PLYP'}
# Deliberately include conflicting keywords and two transformed-integral
# diagnostics. Their printed operator is checked before comparing energies.
OPTIONS = {
    'j': 'def2/J RIJONX',
    'jk': 'def2/JK RIJK',
    'missing': 'def2/JK RIJK',
    'mixed': 'def2/JK RIJK def2/J',
    'three': 'def2/JK RIJK def2/J RI3IndexMO(CIS)',
    'four': 'def2/JK RIJK def2/J RI4IndexMO(CIS)',
}


def deck(name, kind, fit, dcorr):
    if kind == 'cis':
        inp = ucis_d.deck(name, 'full').replace('DCorr 4', f'DCorr {dcorr}')
        if name == 'water':
            inp = inp.replace('! UHF ', '! RHF ').replace('%cis\n', '%cis\n  Triplets true\n')
        inp = inp.replace('NoAutoStart', 'NoAutoStart ' + OPTIONS[fit])
    else:
        inp = udh_td.deck('nh2', 'rijonx', METHODS[kind], kind.endswith('tda'), dcorr)
        if name == 'water':
            inp = inp.replace('! UKS ', '! RKS ').replace('%tddft\n', '%tddft\n  Triplets true\n')
            inp = inp.split('* xyz')[0] + f'* xyz 0 1\n{td_windows.WATER}\n*\n'
        inp = inp.replace('def2/J RIJONX', OPTIONS[fit])
    return inp.replace(' NoCOSX ', ' ') if fit == 'jk' else inp


def cases():
    for name, kind, fit in product(('water', 'nh2'), METHODS, OPTIONS):
        for dcorr in (0, 1 if kind.startswith('w') else 4):
            yield f'{name}-{kind}-{fit}-{dcorr}', (name, kind, fit, dcorr)


def write(root):
    for key, args in cases():
        path = root / key
        path.mkdir(parents=True, exist_ok=True)
        (path/'calc.inp').write_text(deck(*args))


def _read(path, name, kind, fit, dcorr):
    """Inspect the actual SCF operator and any failure before reading properties."""
    inp = deck(name, kind, fit, dcorr)
    text = (path/'calc.out').read_text()
    if (path/'calc.inp').read_text() != inp or 'Program Version 7.0.0 ' not in text:
        raise ValueError(f'{path}: input deck or program version changed')
    if fit == 'missing':
        # Input validation stops before the echo or SCF.
        if ('TD-DFT with RIJ requires a /J basis' not in text
                or 'Skipping actual calculation' not in text
                or 'ORCA TERMINATED NORMALLY' in text):
            raise ValueError(f'{path}: expected missing AuxJ diagnostic')
        return 'missing AuxJ'
    if ('SCF CONVERGED' not in text
            or 'Your calculation utilizes the auxiliary basis: def2-SVP/C\n' not in text
            or (fit != 'j' and 'Your calculation utilizes the auxiliary basis: def2/JK\n' not in text)):
        raise ValueError(f'{path}: SCF or auxiliary basis mismatch')
    transformed = fit in ('three', 'four')
    if fit == 'jk':
        if ('RI-JK (J+K treated both via RI)      .... on' not in text
                or 'Number of AuxJK basis functions      .... 113' not in text
                or not re.search(r'Time for iteration .* RIJK=', text)):
            raise ValueError(f'{path}: expected AO RIJK')
    elif ('Your calculation utilizes the auxiliary basis: def2/J\n' not in text
          or 'RIJ-ON(X) (HFX calculated with O(N)) .... on' not in text
          or 'Number of AuxJ basis functions       .... 71' not in text):
        raise ValueError(f'{path}: expected RIJONX')
    elif transformed:
        if ('Number of aux functions                  ...     76' not in text
                or 'SHARK RI integral transformation done' not in text):
            raise ValueError(f'{path}: expected /C transformation')
    elif not re.search(r'Time for iteration .* RIJ=.* ONX=', text):
        raise ValueError(f'{path}: expected AO RIJONX')
    if transformed and name == 'nh2' and kind == 'wb2td':
        echo = re.findall(r'^\|\s*\d+> (.*)$', text, re.M)
        if (echo[:-1] != inp.splitlines() or 'ORCA finished by error termination in CIS' not in text
                or 'Eigenvalues of the A-B matrix:' not in text or '-0.019711' not in text
                or 'ORCA TERMINATED NORMALLY' in text):
            raise ValueError(f'{path}: unexpected termination')
        return 'negative A-B eigenvalue -0.019711'
    if 'ORCA TERMINATED NORMALLY' not in text:
        raise ValueError(f'{path}: unexpected termination')
    ranges = [(0, 4, 5, 23)] if name == 'water' else [(0, 4, 5, 23), (0, 3, 4, 23)]
    row = td_windows.read(path, ranges, inp, dcorr)
    record = (path/'calc.property.txt').read_text().split('$CIS_Energies')[1].split('$End')[0]
    mode = 'CIS' if kind == 'cis' else 'TDA' if kind.endswith('tda') else 'TD-DFT'
    if f'&mode [&Type "String"] "{mode}"' not in record:
        raise ValueError(f'{path}: unexpected response type')
    printed = re.findall(r'^STATE\s+\d+:\s+E=\s+(\S+) au', text, re.M)
    np.testing.assert_allclose(np.asarray(printed, float), row['omega'], rtol=0, atol=5.1e-7)
    return row['omega']


def collect(root):
    data = dict(version='ORCA 7.0.0', units='Eh', source='CIS_Energies.totalEnergy - e0',
                decks='benchmarks.td_df.deck, last digit is DCorr',
                rows='water S1-S3, T1-T3 or NH2 roots 1-3 in response order',
                matched='All j decks and the jk decks for HF and B2PLYP. Others are diagnostics.',
                cases={}, aborted={})
    for key, args in cases():
        row = _read(root/key, *args)
        data['aborted' if isinstance(row, str) else 'cases'][key] = row
    return data


def compute(name, fit, model, *, gpu=False, solver='iterative'):
    """Use the parent J/K choice for the entire response and residual."""
    if fit not in ('j', 'jk') or name not in ('water', 'nh2') or model not in METHODS.values():
        raise ValueError('expected water or nh2 with AO j or jk and an archived parent')
    mol = ucis_d.molecule(name)
    opts = dict(jfit=JFIT) if fit == 'j' else dict(jkfit=JKFIT)
    api, args = (dh_td, (model,)) if model else (cis_d, ())
    start = perf_counter()
    mf = api.reference(mol, *args, gpu=gpu, **opts)
    if model:
        mf.grids.level, mf.small_rho_cutoff = 5, 0.
    mf.run(conv_tol=1e-11, conv_tol_grad=1e-8, max_cycle=200)
    if not mf.converged:
        raise RuntimeError('unconverged SCF')
    scf_s = perf_counter()-start
    for kind, parent in METHODS.items():
        if parent != model:
            continue
        tda = kind == 'cis' or kind.endswith('tda')
        results = []
        start = perf_counter()
        for singlet in ([True, False] if not mol.spin else [None]):
            td = (mf.TDA() if tda else mf.TDDFT()).set(nstates=3, conv_tol=1e-9,
                                                       lindep=1e-22, max_cycle=150)
            if singlet is not None:
                td.singlet = singlet
            sol = api.solve_window(td, solver=solver)
            result = api.analyze(sol, *args, auxbasis=AUX)
            if (result['parent_fit'] != 'ri-'+fit or result['auxbasis'] != AUX
                    or result['backend'] != ('gpu' if gpu else 'cpu')
                    or any(result[k] != v for k, v in opts.items())):
                raise ValueError('unexpected backend or auxiliary basis')
            results.append(result)

        def joined(key):
            return np.concatenate([r[key] for r in results])

        yield dict(name=name, kind=kind, fit=fit, backend=results[0]['backend'],
                   scf_s=scf_s, response_and_doubles_s=perf_counter()-start,
                   canonical=max(r['parent_residual'] for r in results),
                   residual=float(max(joined('root_residual'))),
                   pole_distance=float(min(joined('min_abs_denominator'))),
                   bare=joined('uncorrected' if model else 'cis').tolist(),
                   corrected=joined('excitation').tolist(), components=joined('components').tolist())


def _matched(row):
    # ORCA 7 manual section 5.7.13 excludes AO RIJK for range-separated
    # response. Retain its observed energies as diagnostics in the archive.
    return row['fit'] == 'j' or (row['fit'] == 'jk' and not row['kind'].startswith('w'))


def compare(row, reference):
    if not _matched(row):
        raise ValueError('no supported ORCA comparison for this operator')
    key = f"{row['name']}-{row['kind']}-{row['fit']}-"
    bare = np.asarray(row['bare']) - reference[key+'0']
    dcorr = '1' if row['kind'].startswith('w') else '4'
    corrected = np.asarray(row['corrected']) - reference[key+dcorr]
    return {label: float(max(abs(x))) for label, x in
            [('bare', bare), ('shift', corrected-bare), ('corrected', corrected)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group()
    task.add_argument('--write', type=Path)
    task.add_argument('--collect', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--solver', choices=('iterative', 'dense'), default='iterative')
    args = parser.parse_args()
    if args.write:
        write(args.write)
        return
    if args.collect:
        print(json.dumps(collect(args.collect), indent=2, allow_nan=False))
        return
    if args.gpu:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk')
    reference = json.loads(DATA.read_text())['cases']
    for name, fit, model in product(('water', 'nh2'), ('j', 'jk'), (None, 'B2PLYP', 'WB2PLYP')):
        for row in compute(name, fit, model, gpu=args.gpu, solver=args.solver):
            if not _matched(row):
                row['comparison'] = 'AO RIJK with LC exchange outside ORCA 7 section 5.7.13'
            else:
                row['errors'] = compare(row, reference)
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
