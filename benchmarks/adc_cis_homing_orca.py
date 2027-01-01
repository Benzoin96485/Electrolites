"""ORCA 7 ADC2 FollowCIS controls with per-batch convergence checks.

python -m benchmarks.adc_cis_homing_orca --run NEW_DIR --orca /path/to/orca
python -m benchmarks.adc_cis_homing_orca --read DIR --save new.json
python -m benchmarks.adc_cis_homing_orca --audit
"""
import json
from pathlib import Path
import re

import numpy as np

from . import adc_lanczos_orca as blocks
from . import adc_ri_orca as ri
from . import adc_rootwise_orca as rootwise

ARCHIVE = Path(__file__).with_name('data') / 'adc_cis_homing_orca7.json'
CO = ('cc-pVDZ', 'C 0 0 0; O 0 0 1.128', 0)
MODES = dict(off='FollowCIS false', on='FollowCIS true',
             init3='FollowCIS true NInitS 3', init6='FollowCIS true NInitS 6',
             nohoming='FollowCIS true RootHoming false',
             each='FollowCIS true DoRootwise true', lan='FollowCIS true DoLanczos true')


def inputs():
    cases = {k.split('/')[0]: v for k, v in blocks.inputs() if k.endswith('/default')}
    cases['co'] = ri.molecule(*CO)
    for name, text in cases.items():
        n = 7 if name == 'co' else 6  # CO states 6 and 7 form a Pi pair.
        standalone = re.sub(r'%mdci [^\n]*', f'%cis NRoots {n} TDA true end', text)
        standalone = re.sub(r' NewAuxCGTO Li\n.*?\n end\n', '', standalone, flags=re.S)
        yield name+'/cis', standalone.replace(' ADC2 ', ' ').replace(' cc-pVDZ/C ', ' ')
        for mode, knobs in MODES.items():
            case = name+'/'+mode
            base = text.replace('MaxIter 150 end', 'MaxIter 150 '+knobs+' end')
            yield case, base
            if name == 'methanal' and mode in ('off', 'on'):
                yield case+'_n5', base.replace('NRoots 3', 'NRoots 5')
            if name == 'methanal' and mode == 'lan':
                yield case+'_long', base.replace('MaxIter 150', 'MaxIter 350')
            if name in ('methanal', 'co') and mode == 'on':
                for n in ((0, 8, 9, 10, 11, 12, 20, 30, 40, 65) if name == 'methanal' else (60,)):
                    deck = base.replace(knobs, knobs+f' NInitS {n}')
                    yield name+f'/init{n}', deck


def extract(path, text):
    if '%cis ' in text:
        n = int(re.search(r'NRoots (\d+)', text)[1])
        out = ri._read_output(path, text)
        labels = ['ORCA TERMINATED NORMALLY', 'ORCA-CIS/TD-DFT FINISHED WITHOUT ERROR',
                  'CONVERGENCE OF RESIDUAL NORM REACHED', 'CIS-EXCITED STATES (SINGLETS)']
        ri._require(all(out.count(k) == 1 for k in labels) and 'error termination' not in out
                    and re.search(r'CIS-Integral strategy\s+\.{3} AO-integrals', out),
                    'abnormal standalone CIS run')
        iterations = re.findall(r'\*\*\*\*Iteration +(\d+)\*\*\*\*', out)
        norms = re.findall(r'Maximum residual norm\s*:\s*([\d.eE+-]+)', out)
        ri._require(norms and list(map(int, iterations)) == list(range(len(norms))),
                    'incomplete standalone Davidson table')
        states = re.findall(r'^STATE +(\d+): +E= +([\d.]+) au', out, re.M)
        data = out.split('ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS')[1]
        data = data.split('ABSORPTION SPECTRUM VIA TRANSITION VELOCITY')[0]
        lines = re.findall(r'^\s*0-1A\s+->\s+(\d+)-1A\s+(.+)$', data, re.M)
        ri._require([int(i) for i, _ in states] == [int(i) for i, _ in lines]
                    == list(range(1, n+1)), 'incomplete standalone CIS spectrum')
        values = np.array([row.split() for _, row in lines], dtype=float)
        ev = ri._energies((path / 'calc.property.txt').read_text(), n)
        np.testing.assert_allclose(values[:, 0], ev, atol=5.01e-7, rtol=0.)
        return dict(solver='CIS', input=ri._fingerprint(text), exit=int((path / 'status').read_text()),
                    normal=True, steps=len(norms), residual=float(norms[-1]),
                    state=[float(e) for _, e in states], ev=ev, strength=values[:, 3].tolist())
    return rootwise.extract(path, text, target_order=True)


def ranks(rows, key):
    """One-based candidates for each target in the native off-control spectrum."""
    name = key.split('/')[0]
    ref = rows[name+('/off_n5' if name == 'methanal' else '/off')]
    row = rows[key]
    if not all(r['normal'] and r['converged'] for r in (ref, row)):
        raise ValueError('incomplete FollowCIS window')
    energies = np.asarray(row['ev'])[np.argsort(row['printed_order'])]
    return [(np.flatnonzero(abs(np.asarray(ref['ev'])-e) < 1.e-4)+1).tolist() for e in energies]


def audit(rows):
    expected = dict(inputs())
    ri._require(expected.keys() == rows.keys(), 'incorrect control set')
    singles = [key for key in expected if key.endswith('/cis')]
    rows = rows.copy()
    for key in singles:
        n = int(re.search(r'NRoots (\d+)', expected[key])[1])
        record = rows.pop(key)
        ri._require(record['input'] == ri._fingerprint(expected.pop(key))
                    and record['solver'] == 'CIS' and record['normal'] and not record['exit']
                    and record['steps'] > 0 and 0 <= record['residual'] < 1.e-7,
                    'invalid standalone CIS control')
        e = np.asarray(record['ev'])/ri.EV
        f = np.asarray(record['strength'])
        ri._require(e.shape == f.shape == (n,) and np.isfinite([e, f]).all()
                    and np.max(abs(e-record['state'])) <= 5.01e-7 and np.all(f >= 0.),
                    'inconsistent standalone CIS spectrum')
    rootwise._validate(rows, expected, target_order=True)
    reordered = nonprefix = 0
    for key, text in expected.items():
        name = key.split('/')[0]
        row = rows[key]
        n = row['nroots']
        limit = dict(water=95, methanal=192, lih=34, co=147)[name]
        init = re.search(r'NInitS (\d+)', text)
        ri._require(row['cis_guess'] == min(n*((int(init[1]) if init else 0) or 40), limit),
                    'unexpected number of guesses')
        if row['converged']:
            ids = ranks(rows, key)
            ri._require(all(ids), 'no native match')
            reordered += row['printed_order'] != list(range(1, n+1))
            nonprefix += any(i+1 not in ids[j-1] for i, j in enumerate(row['printed_order']))
    return dict(standalone=len(singles), count=len(rows), complete=sum(r['converged'] for r in rows.values()),
                reordered=reordered, nonprefix=nonprefix,
                zero_exit_abort=sum(not r['normal'] and not r['exit'] for r in rows.values()))


def archive():
    rows = json.loads(ARCHIVE.read_text())
    audit(rows)
    return rows


if __name__ == '__main__':
    blocks._cli(__doc__, inputs, extract, audit, archive)
