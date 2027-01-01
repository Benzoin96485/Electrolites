"""Replay IP/EA ADC configuration labels and termination markers of ORCA 7.0.0.

python -m benchmarks.adc_ion_configurations_orca --run NEW_DIR --orca /path/to/orca
python -m benchmarks.adc_ion_configurations_orca --read DIR --save new.json
python -m benchmarks.adc_ion_configurations_orca --audit
"""
import json
from pathlib import Path
import re

from . import adc_charged_orca as charged
from . import adc_lanczos_orca as blocks
from . import adc_ri_orca as ri
from .adc_configurations_orca import CH2O

ARCHIVE = Path(__file__).with_name('data')/'adc_ion_configurations_orca7.json'


def inputs():
    for kind in ('ip', 'ea'):
        for name, nroots, options in [('one', 1, ''), ('three', 3, ''), ('six', 6, ''),
                                       ('lanczos', 3, ' DoLanczos true'),
                                       ('rootwise', 3, ' DoRootwise true')]:
            deck = ri.deck(kind, 'simple').replace('NRoots 3', f'NRoots {nroots}{options}')
            yield kind+'/water_'+name, deck
        for name, atoms, nroots in [('lih', 'Li 0 0 0; H 0 0 1.6', 2),
                                    ('nitrogen', 'N 0 0 0; N 0 0 1.1', 8),
                                    ('ch2o', CH2O, 9)]:
            deck = ri.deck(kind, 'tight').replace('NRoots 3', f'NRoots {nroots}')
            yield kind+'/'+name, deck.replace(ri.WATER.replace('; ', '\n'), atoms.replace('; ', '\n'))


def extract(path, text):
    """Retain only dispatch, failure and label diagnostics from aborted jobs."""
    result = charged.extract(path, text)
    status = {key: result[key] for key in ('input', 'exit', 'normal', 'mdci_error',
                                           'solver', 'mode', 'nroots', 'rhs_converged')}
    steps = []
    for batch in result['batches']:
        ri._require(batch['status'] == 'ok' and
                    0. <= batch['residual'] < result['threshold'], 'unconverged RHS batch')
        steps.append(batch['steps'])

    # The first arrow contains exactly one dummy index. The second,
    # if present, is a real particle-hole excitation.
    ip = result['sector'] == 'ip'
    primary = r'\d+ +-> +x' if ip else r'x +-> +\d+'
    pattern = re.compile(r'^\s*[+-]?\d+\.\d+ +'+primary+r'( +\d+ +-> +\d+)?\s*$')
    block = (path/'calc.out').read_text().partition('ADC(2) RESULTS (RHS)')[2]
    main = satellites = 0
    for line in block.splitlines():
        if '->' in line:
            match = pattern.fullmatch(line)
            ri._require(match is not None, 'unrecognized charged configuration')
            if match[1] is None:
                main += 1
            else:
                satellites += 1
    status.update(steps=steps, tables=len(result['printed_rhs']), main=main,
                  satellites=satellites)
    return status


def audit(rows):
    decks = dict(inputs())
    require = ri._require
    require(rows.keys() == decks.keys(), 'unexpected charged controls')
    completed = 0
    main = satellites = 0
    for key, text in decks.items():
        r = rows[key]
        require(r.keys() == {'input', 'exit', 'normal', 'mdci_error', 'solver', 'mode',
                             'nroots', 'rhs_converged', 'steps', 'tables', 'main', 'satellites'}
                and r['input'] == ri._fingerprint(text)
                and r['exit'] == 11 and not r['normal'] and r['mdci_error'],
                'unexpected diagnostic data or termination')
        requested = int(re.search(r'NRoots (\d+)', text)[1])
        cap = {'ip/water_six': 4, 'ip/nitrogen': 7, 'ip/ch2o': 8}.get(key, requested)
        separate = 'DoRootwise true' in text
        require(r['solver'] == ('Lanczos' if 'DoLanczos true' in text else 'Davidson')
                and r['mode'] == ('separately' if separate else 'together')
                and r['nroots'] == cap, 'incorrect charged dispatch')
        if cap < requested:
            require(not r['steps'] and not r['rhs_converged']
                    and r['main'] == r['satellites'] == r['tables'] == 0,
                    'unexpected table at guess failure')
            continue
        require(r['rhs_converged'] and r['tables'] == requested
                and len(r['steps']) == (requested if separate else 1)
                and all(step > 0 for step in r['steps'])
                and r['main'] > 0 and r['satellites'] >= 0,
                'missing charged RHS diagnostics')
        completed += 1
        main += r['main']
        satellites += r['satellites']
    require(rows['ip/lih']['satellites'] > 0 and rows['ea/water_six']['satellites'] > 0,
            'missing IP or EA satellite labels')
    return dict(cases=len(rows), after_rhs=completed, initial_guess=len(rows)-completed,
                main=main, satellites=satellites, usable=0)


def archive():
    rows = json.loads(ARCHIVE.read_text())
    audit(rows)
    return rows


if __name__ == '__main__':
    blocks._cli(__doc__, inputs, extract, audit, archive)
