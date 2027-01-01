"""Audit ORCA 7 ADC2 iteration controls and residual histories.

python -m benchmarks.adc_cis_update_orca --run NEW_DIR --orca /path/to/orca
python -m benchmarks.adc_cis_update_orca --read DIR --save new.json
python -m benchmarks.adc_cis_update_orca --audit
"""
import json
from pathlib import Path
import re

import numpy as np

from . import adc_lanczos_orca as blocks
from . import adc_ri_orca as ri
from . import adc_rootwise_orca as rootwise

ARCHIVE = Path(__file__).with_name('data') / 'adc_cis_update_orca7.json'
RESULTS = ('ev', 'rhs', 'singles', 'right', 'left', 'left_right',
           'dipole_right', 'dipole_left', 'final')
MODES = {
    'default': '', 'preset': 'UseCISUpdate true CheckEachRoot true NInitS 0',
    'off': 'UseCISUpdate false CheckEachRoot true',
    'joint': 'UseCISUpdate true CheckEachRoot false',
    'both': 'UseCISUpdate false CheckEachRoot false',
    'small': 'NDav 3 CheckEachRoot true',
    'small_off': 'NDav 3 UseCISUpdate false CheckEachRoot true',
    'init': 'NInitS 3 CheckEachRoot true',
    'init_off': 'NInitS 3 UseCISUpdate false CheckEachRoot true',
    'init6': 'NInitS 6 NDav 3 CheckEachRoot true',
    'nohoming': 'RootHoming false CheckEachRoot true',
}


def inputs():
    for key, deck in blocks.inputs():
        if not key.endswith('/default'):
            continue
        deck = deck.replace(' CheckEachRoot true', '')
        name = key.split('/')[0]
        for mode, knobs in MODES.items():
            keyword = ' '+knobs if knobs else ''
            yield name+'/'+mode, deck.replace('MaxIter 150 end', 'MaxIter 150'+keyword+' end')
        if name == 'water':
            for mode, knobs in (('limit', 'CheckEachRoot true'), ('limit_joint', 'CheckEachRoot false')):
                yield name+'/'+mode, deck.replace('MaxIter 150 end', 'MaxIter 3 '+knobs+' end')
        if name == 'methanal':
            for m in (3, 5, 10, 19, 20, 21, 30, 64, 70):
                knobs = f' NDav {m} NInitS 0'
                yield name+f'/dav{m}', deck.replace('MaxIter 150 end', 'MaxIter 150'+knobs+' end')


def extract(path, text):
    row = rootwise.extract(path, text, target_order=True)
    out = (path / 'calc.out').read_text()
    block = out.partition('RHF ADC2 CALCULATION')[2].partition('ADC(2) RESULTS (RHS)')[0]

    def setting(label):
        found = re.findall('^'+re.escape(label)+r'\s+\.\.\. ([^\n]+)', block, re.M)
        ri._require(len(found) == 1, 'missing or repeated '+label)
        return found[0].strip()

    row['check'] = setting('Convergence check')
    row['update'] = setting('Preconditioning update')
    _, steps, _ = rootwise._iterations(block)
    row['residuals'] = [float(r) for _, r in steps]
    # These control molecules all have known finite gaps. Keep the near-zero
    # printout separate even if every native convergence flag was set.
    if row['converged'] and row['normal'] and max(abs(x) for x in row['ev']) < 1.e-6:
        row['collapsed'] = {key: row.pop(key) for key in RESULTS}
    return row



def audit(rows):
    inputs_by_name = dict(inputs())
    raw = {key: dict(row, **row.get('collapsed', {})) for key, row in rows.items()}
    rootwise._validate(raw, inputs_by_name, target_order=True)
    complete = zero_exit_abort = diagonal = svd = collapsed = limits = 0
    for key, text in inputs_by_name.items():
        name = key.split('/')[0]
        row = rows[key]
        update = 'Fock' if 'UseCISUpdate false' in text else 'CIS'
        check = ('based on maximum residual' if 'CheckEachRoot false' in text
                 else 'for each root separately')
        ri._require(row['check'] == check and row['update'] == update, 'wrong update or check')
        init = re.search(r'\bNInitS\s+(\d+)', text)
        multiplier = (int(init[1]) if init else 0) or max(20, row['ndav'])
        size = min(dict(water=95, methanal=192, lih=34)[name], multiplier*row['nroots'])
        ri._require(row['cis_guess'] == size, 'inconsistent CIS initial space')
        batch, = row['batches']
        norms = np.asarray(row['residuals'])
        ri._require(norms.shape == (batch['steps'],) and np.isfinite(norms).all()
                    and (norms >= 0.).all() and norms[-1] == batch['residual'],
                    'invalid residual history')
        if not row['normal']:
            ri._require(not row['converged'] and 'collapsed' not in row and row['mdci_error'],
                        'unexpected abort')
            zero_exit_abort += row['exit'] == 0
            diagonal += batch['status'] == 'diagonal'
            svd += batch['status'] == 'svd'
            limits += batch['status'] == 'limit'
            continue
        reference = rows[name+'/preset']['ev']
        if 'collapsed' in row:
            record = row['collapsed']
            ri._require(set(record) == set(RESULTS) and not set(RESULTS).intersection(row)
                        and not any(record['singles']) and max(abs(x) for x in record['ev']) < 1.e-6
                        and min(reference) > 1., 'invalid rejection of a near-zero spectrum')
            collapsed += 1
            continue
        ri._require(row['converged'] and np.allclose(row['ev'], reference, rtol=0., atol=1.e-4),
                    'native spectrum differs from the same-system control')
        complete += 1
    for system in blocks.SYSTEMS:
        def residuals(mode):
            return rows[system+'/'+mode]['residuals']

        ri._require(residuals('default') == residuals('preset'), 'different default controls')
        for a, b in (('preset', 'off'), ('small', 'small_off'), ('init', 'init_off')):
            ref, other = residuals(a), residuals(b)
            ri._require(ref[0] == other[0] and abs(ref[1]-other[1]) > 1.e-6,
                        'inconsistent initial residual or ineffective update')
    return dict(count=len(rows), accepted=complete, collapsed=collapsed, limit=limits,
                diagonal=diagonal, svd=svd, zero_exit_abort=zero_exit_abort)


def archive():
    rows = json.loads(ARCHIVE.read_text())
    audit(rows)
    return rows


if __name__ == '__main__':
    blocks._cli(__doc__, inputs, extract, audit, archive)
