"""Audit ORCA 7 ADC2 right-hand configuration labels and amplitudes.

python -m benchmarks.adc_configurations_orca --run NEW_DIR --orca /path/to/orca
python -m benchmarks.adc_configurations_orca --read DIR --save new.json
python -m benchmarks.adc_configurations_orca --audit
"""
import json
from pathlib import Path
import re

from . import adc_lanczos_orca as blocks
from . import adc_ri_orca as ri
from . import adc_rootwise_orca as rootwise

ARCHIVE = Path(__file__).with_name('data')/'adc_configurations_orca7.json'
# Numerical geometry from the ORCA 7.0 manual, Sec. 5.5.4.1 (angstrom).
CH2O = 'C .016227 0 0; O 1.236847 0 0; H -.576537 .951580 0; H -.576537 -.951580 0'
HELIUM = {
    'a': (2., .4, .1), 'b': (20., 4., .1), 'c': (4., 1., .05), 'd': (2., .5, .125),
    'e': (2., .4, .05), 'f': (5., 1., .05), 'g': (2., .4, .125), 'h': (2., .4, .075),
}


def inputs():
    yield 'ch2o/manual', ('! ADC2 cc-pVDZ cc-pVDZ/C TightSCF\n%mdci NRoots 9 end\n'
                          '* xyz 0 1\n'+CH2O.replace('; ', '\n')+'\n*\n')
    deck = ri.molecule('cc-pVDZ', CH2O, 0, 9)
    yield 'ch2o/frozen', deck.replace(' NoFrozenCore', '')
    yield 'ch2o/all', deck
    for name in ('water', 'methanal'):
        text = dict(blocks.inputs())[name+'/default']
        yield name+'/three', text
        yield name+'/six', text.replace('NRoots 3', 'NRoots 6')
    for name, exp in HELIUM.items():
        yield 'helium/'+name, ri.helium(exp)


def extract(path, text):
    row = rootwise.extract(path, text, target_order=True)
    out = (path / 'calc.out').read_text()
    section = out.partition('ADC(2) RESULTS (RHS)')[2].partition('LHS')[0]
    amps = re.split(r'^IROOT=', section, flags=re.M)[1:]
    pairs = r'^\s*([+-]?[\d.]+)\s+(\d+) ->\s+(\d+)\s+(\d+) ->\s+(\d+)\s*$'
    doubles = []
    for part, singles in zip(amps, row['singles'], strict=True):
        lines = [[int(i), int(a), int(j), int(b), float(x)]
                 for x, i, a, j, b in re.findall(pairs, part, re.M)]
        ri._require(part.count('->') == len(singles)+2*len(lines),
                    'unrecognized configuration label')
        doubles.append(lines)
    row['doubles'] = doubles
    return row


def audit(rows):
    expected = dict(inputs())
    require = ri._require
    require(rows.keys() == expected.keys(), 'unexpected configuration controls')
    counts = dict(inputs=len(rows), roots=0, singles=0, doubles=0)
    spaces = dict(water=(5, 24), methanal=(8, 32), ch2o=(8, 38), helium=(1, 3))
    for key, text in expected.items():
        row = rows[key]
        name = key.split('/')[0]
        n = int(re.search(r'NRoots (\d+)', text)[1])
        no, nmo = spaces[name]
        frozen = 2 if key in ('ch2o/manual', 'ch2o/frozen') else 0
        threshold = 1.e-5 if key == 'ch2o/manual' else 1.e-8
        require(row['homing'] == 'on' and row['ndav'] == 40 and row['nroots'] == n
                and row['mode'] == 'together' and row['solver'] == 'Davidson'
                and row['threshold'] == threshold
                and row['cis_guess'] == min(n*40, (no-frozen)*(nmo-no)), 'bad controls')
        require(row['normal'] and row['converged'] and row['any_batch_ok']
                and len(row['batches']) == 1 and 'rejected' not in row, 'incomplete window')
        batch, = row['batches']
        require(batch['status'] == 'ok' and 0 < batch['steps'] <= 150
                and 0 <= batch['residual'] < threshold, 'invalid batch')
        order = row['printed_order']
        require(order == list(range(1, n+1)) and row['final_index'] == 0, 'wrong root labels')
        ri._validate(row, text, final_index=0, property_order=order)
        blocks._strengths(row)
        counts['roots'] += n
        for kind, size in [('singles', 3), ('doubles', 5)]:
            require(len(row[kind]) == n, 'wrong number of amplitude groups')
            for lines in row[kind]:
                labels = set()
                require(kind != 'singles' or lines, 'missing single excitations')
                for line in lines:
                    require(len(line) == size and all(type(i) is int for i in line[:-1]),
                            'malformed excitation')
                    label, value = tuple(line[:-1]), line[-1]
                    require(label not in labels and all(frozen <= i < no for i in label[::2])
                            and all(no <= a < nmo for a in label[1::2]), 'invalid excitation label')
                    require(.1-5.e-7 <= abs(value) <= 1., 'invalid printed amplitude')
                    labels.add(label)
                if name == 'helium':
                    require(labels == {(0, 1)*((size-1)//2)}, 'unexpected helium pair')
                    if kind == 'doubles':
                        require(lines[0][-1] == row['pair_01'], 'inconsistent pair amplitude')
                counts[kind] += len(lines)
    require(counts == dict(inputs=15, roots=53, singles=78, doubles=14), 'incomplete tables')
    return counts


def archive():
    rows = json.loads(ARCHIVE.read_text())
    audit(rows)
    return rows


if __name__ == '__main__':
    blocks._cli(__doc__, inputs, extract, audit, archive)
