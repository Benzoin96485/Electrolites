"""Audit all ORCA 7 IP/EA-ADC2 batches, separating printed RHS from usable poles.

python -m benchmarks.adc_charged_orca --run NEW_DIR --orca /path/to/orca
python -m benchmarks.adc_charged_orca --read DIR --save new.json
python -m benchmarks.adc_charged_orca --audit
"""
import json
from pathlib import Path
import re

import numpy as np

from . import adc_lanczos_orca as blocks
from . import adc_ri_orca as ri
from . import adc_rootwise_orca as rootwise

ARCHIVE = Path(__file__).with_name('data') / 'adc_charged_orca7.json'
MODES = dict(dav='DoLanczos false DoRootwise false',
             lan='DoLanczos true DoRootwise false',
             each_dav='DoLanczos false DoRootwise true',
             each_lan='DoLanczos true DoRootwise true')


def inputs():
    for name, text in blocks.inputs():
        if not name.endswith('/default') or name.startswith('methanal/'):
            continue
        for sector in ('ip', 'ea'):
            base = text.replace(' ADC2 ', f' {sector.upper()}-ADC2 ')
            for mode, option in MODES.items():
                key = name.split('/')[0]+'/'+sector+'_'+mode
                yield key, base.replace('MaxIter 150 end', 'MaxIter 150 '+option+' end')
                if name == 'water/default' and mode == 'dav':
                    for n in ((1, 5, 6) if sector == 'ip' else (1, 5)):
                        yield key+f'_n{n}', base.replace('NRoots 3', f'NRoots {n}')
                if name == 'lih/default' and mode == 'dav':
                    for n in ((1, 2) if sector == 'ip' else (2,)):
                        yield key+f'_n{n}', base.replace('NRoots 3', f'NRoots {n}')


def extract(path, text):
    """Keep incomplete charged-state printouts as diagnostics only."""
    raw = ri.extract(path, text)
    out = (path / 'calc.out').read_text()
    block = out.partition('RHF ADC2 CALCULATION')[2]
    ri._require(not raw['normal'] and block.count('error termination in MDCI') == 1,
                'expected the ORCA 7.0.0 charged failure')

    def setting(label):
        hit = re.findall('^'+re.escape(label)+r'\s+\.\.\. (\S+)', block, re.M)
        ri._require(len(hit) == 1, 'missing or repeated '+label)
        return hit[0]

    if 'Iter    Delta-E          Residual' in block:
        raw = rootwise.extract(path, text)
        ri._require('ADC(2) RESULTS (RHS)' in block, 'missing diagnostic RHS section')
        raw.pop('any_batch_ok')
    else:
        ri._require('Building the initial guess' in block and 'ADC(2) RESULTS (RHS)' not in block,
                    'unexpected early exit')
        raw.update(solver=setting('Solver'), mode=setting('Solving roots'),
                   homing=setting('Root homing'), ndav=int(setting(
                       'Reduced space size (times number of roots)')),
                   cis_guess=int(setting('Number of roots in the CIS initial guess')),
                   nroots=int(setting('Number of roots to be optimized')), batches=[])
    raw['requested'] = int(re.search(r'NRoots (\d+)', text)[1])
    raw['amplitudes'] = int(setting('Number of amplitudes to be optimized'))
    raw['rhs_converged'] = raw.pop('converged')
    raw['printed_rhs'] = raw.pop('rhs')
    return raw


def audit(rows):
    cases = dict(inputs())
    ri._require(cases.keys() == rows.keys(), 'unexpected charged cases')
    completed = 0
    for key, text in cases.items():
        row = rows[key]
        ri._validate(row, text)
        ri._require(row['exit'] == 11 and not row['normal'] and row['mdci_error']
                    and not any(k in row for k in ('rhs', 'strength', 'dyson', 'final', 'ev')),
                    'incomplete result promoted to pole')
        n = int(re.search(r'NRoots (\d+)', text)[1])
        main, other = (5, 19) if key.startswith('water/') else (2, 17)
        if row['sector'] == 'ea':
            main, other = other, main
        separate = 'DoRootwise true' in text
        lan = 'DoLanczos true' in text
        ri._require(row['solver'] == ('Lanczos' if lan else 'Davidson')
                    and row['mode'] == ('separately' if separate else 'together')
                    and row['threshold'] == 1.e-8 and row['homing'] == 'on'
                    and row['ndav'] == 40, 'wrong charged solver settings')
        ri._require(row['amplitudes'] == main+main*main*other and row['requested'] == n
                    and row['cis_guess'] == row['nroots'] == min(n, main),
                    'incorrect charged dimensions')
        if n > main:
            ri._require(not row['batches'] and not row['rhs_converged']
                        and not row['printed_rhs'], 'expected a failure at the initial guess')
            continue
        batches = row['batches']
        ri._require(len(batches) == (n if separate else 1) and row['rhs_converged']
                    and all(b['status'] == 'ok' and 1 <= b['steps'] <= 150
                            and 0. <= b['residual'] < row['threshold'] for b in batches)
                    and len(row['printed_rhs']) == n and np.isfinite(row['printed_rhs']).all(),
                    'missing converged RHS diagnostic')
        completed += 1
    return dict(count=len(rows), guess_abort=len(rows)-completed, after_rhs=completed, usable=0)


def archive():
    rows = json.loads(ARCHIVE.read_text())
    audit(rows)
    return rows


if __name__ == '__main__':
    blocks._cli(__doc__, inputs, extract, audit, archive)
