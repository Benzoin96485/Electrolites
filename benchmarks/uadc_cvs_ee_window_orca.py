"""Check the reference and actual ADC dispatch of eight ORCA 7.0.0 decks.

python -m benchmarks.uadc_cvs_ee_window_orca --run NEW_DIR --orca /path/to/orca
python -m benchmarks.uadc_cvs_ee_window_orca --read DIR --save new.json
python -m benchmarks.uadc_cvs_ee_window_orca --audit
"""
import json
from pathlib import Path
import re

from . import adc_lanczos_orca as blocks
from . import adc_ri_orca as ri
from . import adc_rootwise_orca as rootwise
from .uadc import CH2, NH2

ARCHIVE = Path(__file__).with_name('data')/'uadc_cvs_ee_window_orca7.json'


def inputs():
    for name, atoms, multiplicity, charge in [('nh2', NH2, 2, -1), ('ch2', CH2, 3, 0)]:
        for label, ref, q, mult in [('auto', '', 0, multiplicity), ('UHF', 'UHF ', 0, multiplicity),
                                    ('pair_RHF', 'RHF ', charge, 1), ('pair_UHF', 'UHF ', charge, 1)]:
            text = (f'! {ref}ADC2 cc-pVDZ cc-pVDZ/C TightSCF\n%mdci NRoots 4 end\n'
                    f'* xyz {q} {mult}\n'+atoms.replace('; ', '\n')+'\n*\n')
            yield name+'/'+label, text


def extract(path, text):
    out = ri._read_output(path, text)
    refs = re.findall(r'^Reference Wavefunction\s+\.{3} (\w+)', out, re.M)
    mult = re.findall(r'^ +Multiplicity +Mult +\.{4} +(\d+)', out, re.M)
    ri._require(len(refs) == len(mult) == 1 and 'SCF CONVERGED AFTER' in out, 'invalid SCF')
    if refs[0] == 'RHF':
        row = rootwise.extract(path, text, target_order=True)
    else:
        # Store dispatch evidence only. The converged ground-state scalar
        # printed at the end cannot be treated as an ADC excitation.
        mdci = re.findall(r'^E\(TOT\)\s+\.{3}\s+([-\d.]+)', out, re.M)
        final = re.findall(r'^FINAL SINGLE POINT ENERGY\s+([-\d.]+)', out, re.M)
        ri._require(len(mdci) == len(final) == 1 and abs(float(mdci[0])-float(final[0])) < 6.e-10,
                    'unexpected UHF total')
        row = dict(input=ri._fingerprint(text), exit=int((path/'status').read_text()),
                   normal=out.count('ORCA TERMINATED NORMALLY') == 1, solver='none', steps=0,
                   mdci_sd=bool(re.search(r'^Method +: MDCI\(SD\)', out, re.M)),
                   coupled_cluster='Coupled-Cluster iterations have converged' in out,
                   cis_disabled='Setting UseCISUpdate = false' in out,
                   adc_headers=len(re.findall('^ADC type', out, re.M)),
                   tables=out.count('ADC(2) RESULTS'), roots=len(re.findall('^IROOT=', out, re.M)),
                   eom_success='EOM iterations have converged' in out)
    row.update(scf=refs[0], multiplicity=int(mult[0]))
    return row


def audit(rows):
    expected = dict(inputs())
    require = ri._require
    require(rows.keys() == expected.keys(), 'different set of dispatch controls')
    accepted = roots = 0
    for key, text in expected.items():
        row = rows[key]
        ref = 'RHF' if key.endswith('pair_RHF') else 'UHF'
        mult = int(re.search(r'xyz -?\d+ (\d+)', text)[1])
        require(row['scf'] == ref and row['multiplicity'] == mult
                and row['input'] == ri._fingerprint(text), 'incorrect reference')
        require(row['exit'] == 0 and row['normal'], 'incomplete output')
        if ref == 'RHF':
            require(row['converged'] and row['solver'] == 'Davidson' and row['nroots'] == 4
                    and row['any_batch_ok'] and len(row['batches']) == 1
                    and row['batches'][0]['status'] == 'ok' and row['batches'][0]['steps'] > 0
                    and 0 <= row['batches'][0]['residual'] < row['threshold'] == 1.e-5
                    and row['printed_order'] == [1, 2, 3, 4] and row['final_index'] == 0,
                    'missing restricted ADC roots')
            ri._validate(row, text)
            blocks._strengths(row)
            accepted += 1
            roots += len(row['ev'])
        else:
            require(row['mdci_sd'] and row['coupled_cluster'] and row['cis_disabled']
                    and row['adc_headers'] == row['tables'] == row['roots'] == row['steps'] == 0
                    and row['solver'] == 'none' and not row['eom_success']
                    and not any(k in row for k in ('ev', 'rhs', 'final', 'converged', 'singles')),
                    'unexpected UHF dispatch or properties')
    return dict(inputs=len(rows), normal=len(rows), adc_windows=accepted, adc_roots=roots,
                no_adc=len(rows)-accepted)


def archive():
    rows = json.loads(ARCHIVE.read_text())
    audit(rows)
    return rows


if __name__ == '__main__':
    blocks._cli(__doc__, inputs, extract, audit, archive)
