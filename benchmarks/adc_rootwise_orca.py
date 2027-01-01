"""Native ORCA ADC2 controls for rootwise and simultaneous searches.

python -m benchmarks.adc_rootwise_orca --run NEW_DIR --orca /path/to/orca
python -m benchmarks.adc_rootwise_orca --read DIR --save new.json
python -m benchmarks.adc_rootwise_orca --audit
"""
import json
from pathlib import Path
import re

import numpy as np

from . import adc_lanczos_orca as blocks
from . import adc_ri_orca as ri

ARCHIVE = Path(__file__).with_name('data') / 'adc_rootwise_orca7.json'
MODES = dict(dav='DoRootwise false DoLanczos false',
             lan='DoRootwise false DoLanczos true',
             each_dav='DoRootwise true DoLanczos false',
             each_lan='DoRootwise true DoLanczos true',
             each_dav3='DoRootwise true DoLanczos false NDav 3',
             each_lan3='DoRootwise true DoLanczos true NDav 3')


def inputs():
    for key, text in blocks.inputs():
        if not key.endswith('/default'):
            continue
        for name, knobs in MODES.items():
            base = text.replace('MaxIter 150 end', 'MaxIter 150 '+knobs+' end')
            case = key.split('/')[0]+'/'+name
            yield case, base
            if key == 'methanal/default' and name in ('dav', 'each_dav'):
                for n in (4, 5):
                    yield case+f'_n{n}', base.replace('NRoots 3', f'NRoots {n}')
                off = base.replace(knobs, knobs+' RootHoming false')
                for n in (3, 5):
                    yield case+f'_off{n}', off.replace('NRoots 3', f'NRoots {n}')


def _iterations(block):
    table = block.partition('Iter    Delta-E          Residual')[2]
    # Some CO Davidson iterations echo the entire line after a warning.
    # Coalesce only exact copies, including the timing and both numbers.
    warning = '--- complex eigenvalues and eigenvectors'
    echo = (r'^(?P<step>[ \t]*\d+[ \t]+[\d.Ee+-]+[ \t]+[\d.Ee+-]+[ \t]+[\d.]+[ \t]*\n)'
            r'[ \t]*'+warning+r'[ \t]*\n(?P<rows>(?P=step)*)')
    repeats = [m['rows'].count('\n') for m in re.finditer(echo, table, re.M)]
    ri._require(len(repeats) == table.count(warning), 'inconsistent complex iteration echoes')
    if repeats:
        table = re.sub(echo, r'\g<step>', table, flags=re.M)
    lines = re.findall(r'^\s*(\d+)\s+[\d.Ee+-]+\s+([\d.Ee+-]+)\s+[\d.]+\s*$', table, re.M)
    ri._require(lines and [int(i) for i, _ in lines] == list(range(len(lines))),
                'missing or repeated iteration')
    return table, lines, repeats


def _batch(block):
    table, lines, repeats = _iterations(block)
    ends = [label for marker, label in (
        ('EOM iterations have converged', 'ok'), ('EOM iterations have NOT converged', 'limit'),
        ('Diagonalization failed with error code: -5', 'diagonal'),
        ('Error, in SVD compression', 'svd')) if marker in table]
    ri._require(len(ends) == 1, 'ambiguous batch end')
    result = dict(status=ends[0], steps=len(lines), residual=float(lines[-1][-1]))
    if repeats:
        result['complex_echoes'] = repeats
    return result


def extract(path, text, *, target_order=False):
    out = (path / 'calc.out').read_text()
    order = None
    if target_order and 'ORCA TERMINATED NORMALLY' in out:
        # FollowCIS writes the amplitudes in target order, even when the
        # length table and property arrays are sorted by excitation energy.
        n = int(re.search(r'NRoots (\d+)', text)[1])
        order, _ = blocks._length(out, 'RIGHT', n)
    row = ri.extract(path, text, match_final=target_order or 'DoRootwise true' in text,
                     property_order=order)
    block = out.partition('RHF ADC2 CALCULATION')[2].partition('ADC(2) RESULTS (RHS)')[0]

    def setting(label):
        found = re.findall('^'+re.escape(label)+r'\s+\.\.\. (\S+)', block, re.M)
        ri._require(len(found) == 1, 'missing or repeated '+label)
        return found[0]

    row['solver'] = setting('Solver')
    row['mode'] = setting('Solving roots')
    row['homing'] = setting('Root homing')
    row['ndav'] = int(setting('Reduced space size (times number of roots)'))
    row['cis_guess'] = int(setting('Number of roots in the CIS initial guess'))
    row['nroots'] = n = int(setting('Number of roots to be optimized'))
    markers = list(re.finditer(r'^BATCH\s+(\d+) OF\s+(\d+)\s*$', block, re.M))
    if markers:
        ri._require([(int(m[1]), int(m[2])) for m in markers] ==
                    [(i+1, n) for i in range(len(markers))], 'wrong batch order')
        cuts = [m.start() for m in markers]+[len(block)]
        row['batches'] = [_batch(block[i:j]) for i, j in zip(cuts, cuts[1:])]
    else:
        row['batches'] = [_batch(block)]
    ri._require(bool(markers) == (row['mode'] == 'separately'), 'wrong number of batches')
    # The archive-level flag describes the whole window. A success marker
    # in the first batch alone does not establish completion.
    row['any_batch_ok'] = row.pop('converged')
    row['converged'] = (len(row['batches']) == (n if markers else 1)
                        and all(b['status'] == 'ok' for b in row['batches']))
    if row['normal']:
        blocks._tables(row, out, sorted_batches=target_order or bool(markers))
        if not row['converged']:
            # Preserve the false-success evidence outside the accepted fields.
            row['rejected'] = {key: row.pop(key) for key in
                               ('ev', 'rhs', 'singles', 'right', 'left', 'left_right',
                                'dipole_right', 'dipole_left', 'final')}
    return row


def matching_ranks(rows, key):
    """Empirical correspondence within 0.1 meV of simultaneous Davidson.

    Preserve all candidates in a degenerate group. No energies from a
    failed batch enter this comparison.
    """
    name = key.split('/')[0]
    reference = rows[name+('/dav_n5' if name == 'methanal' else '/dav')]
    row = rows[key]
    if not (row['normal'] and row['converged'] and reference['normal']
            and reference['converged']):
        raise ValueError('incomplete rootwise window')
    e = np.array(reference['ev'])
    return [(np.flatnonzero(abs(e-value) < 1.e-4)+1).tolist() for value in row['ev']]


def _validate(rows, expected, *, target_order=False):
    ri._require(rows.keys() == expected.keys(), 'unexpected control set')
    for key, text in expected.items():
        row = rows[key]
        rootwise = 'DoRootwise true' in text
        mode = 'separately' if rootwise else 'together'
        solver = 'Lanczos' if 'DoLanczos true' in text else 'Davidson'
        n = int(re.search(r'NRoots (\d+)', text)[1])
        cycles = int(re.search(r'%mdci [^\n]*MaxIter (\d+)', text)[1])
        ri._require(row['homing'] == ('off' if 'RootHoming false' in text else 'on')
                    and row['nroots'] == n, 'incorrect homing or window size')
        ri._require(row['mode'] == mode and row['solver'] == solver, 'incorrect dispatch')
        ndav = re.search(r'\bNDav\s+(\d+)', text)
        ri._require(row['ndav'] == (int(ndav[1]) if ndav else 40)
                    and row['cis_guess'] >= 3 and row['threshold'] == 1.e-8, 'bad controls')
        batches = row['batches']
        count = n if rootwise else 1
        ri._require(1 <= len(batches) <= count, 'wrong number of batches')
        ri._require(len(batches) == count or batches[-1]['status'] == 'svd',
                    'missing batch without a terminal error')
        for index, batch in enumerate(batches):
            res, steps, status = batch['residual'], batch['steps'], batch['status']
            ri._require(np.isfinite(res) and res >= 0 and 0 < steps <= cycles, 'invalid iteration')
            echoes = batch.get('complex_echoes', [])
            ri._require(len(echoes) <= steps and all(isinstance(x, int) and x >= 0 for x in echoes),
                        'invalid complex iteration echoes')
            ri._require((status == 'ok' and res < row['threshold'])
                        or (status == 'limit' and steps == cycles and res >= row['threshold'])
                        or (status in ('svd', 'diagonal') and index+1 == len(batches)),
                        'invalid batch end')
        complete = len(batches) == count and all(b['status'] == 'ok' for b in batches)
        ri._require(row['converged'] == complete and (not complete or row['normal']),
                    'incomplete ADC2 window')
        ri._require(row['any_batch_ok'] == any(b['status'] == 'ok' for b in batches),
                    'incorrect partial convergence flag')
        ri._require(('rejected' in row) == (row['normal'] and not complete),
                    'invalid handling of unconverged output')
        # ri.extract detects an EOM success marker anywhere in the log.
        # Validate the original printout separately from batch acceptance.
        raw = dict(row, **row.get('rejected', {}), converged=row['any_batch_ok'])
        final_index = row.get('final_index', 0)
        ri._require(('final_index' in row) == (row['normal'] and (target_order or rootwise)),
                    'invalid final energy index')
        if row['normal'] and (target_order or rootwise):
            order = row['printed_order']
            ri._require(sorted(order) == list(range(1, n+1)) and order.index(1) == final_index,
                        'final energy and sorted batch labels disagree')
        ri._validate(raw, text, final_index=final_index,
                     property_order=row.get('printed_order') if target_order else None)
        if row['normal']:
            blocks._strengths(raw)
        if not complete:
            ri._require(not any(k in row for k in ('right', 'left', 'left_right', 'ev',
                                                  'dipole_right', 'dipole_left')),
                        'failed run supplied properties')


def audit(rows):
    _validate(rows, dict(inputs()))
    prefix = 0
    for key, row in rows.items():
        if row['converged']:
            ranks = matching_ranks(rows, key)
            ri._require(all(ranks), 'unmatched native excitation')
            prefix += all(i+1 in group for i, group in enumerate(ranks))
    return dict(count=len(rows), normal=sum(q['normal'] for q in rows.values()),
                batch_complete=sum(q['converged'] for q in rows.values()), prefix_match=prefix,
                zero_exit_abort=sum(not q['normal'] and not q['exit'] for q in rows.values()),
                partial=sum(not q['converged'] and any(b['status'] == 'ok' for b in q['batches'])
                            for q in rows.values()))


def archive():
    rows = json.loads(ARCHIVE.read_text())
    audit(rows)
    return rows


def main():
    blocks._cli(__doc__, inputs, extract, audit, archive)


if __name__ == '__main__':
    main()
