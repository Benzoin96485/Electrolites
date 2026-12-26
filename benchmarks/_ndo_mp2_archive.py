"""Input and compact output records from separate serial ORCA 7.0.0 runs."""
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.ndo import ARCHIVE as PREVIOUS
from benchmarks.ndo import BOHR

ARCHIVE = Path(__file__).with_name('data')/'ndo_mp2_grad.json'
MODELS = ('CNDO_1', 'CNDO_2', 'CNDO_S', 'INDO_1', 'INDO_2', 'INDO_S',
          'ZINDO_1', 'ZINDO_2', 'ZINDO_S', 'MNDO', 'AM1', 'PM3', 'ZNDDO_1', 'ZNDDO_2')
MOLECULES = ('h2', 'water', 'nh2')
CONTROLS = (('AM1', .18, .18, -1.12), ('ZINDO_1', .51, .48, -1.2),
            ('ZNDDO_1', .51, .50, -1.32))
LOW = '%output Print[P_Loewdin] 0 end'
OFFSETS = (-2, -1, 1, 2)


def _shift(text, i, molecule):
    pre, coords = text.split('* xyz ')
    lines = coords.splitlines()
    atom = lines[2].split()
    idx = 3 if molecule == 'h2' else 1
    atom[idx] = f'{float(atom[idx])+i*.001*BOHR:.15f}'
    lines[2] = ' '.join(atom)
    return pre+'* xyz '+'\n'.join(lines)+'\n'


def _aux(text):
    return text.replace('! NoSym', '! EnGrad PrintBasis NoSym').replace(
        'DoMP2 true end', 'DoMP2 true Z_Tol 1e-10 end')


def _energy_window(text, cutoffs, fc=' FrozenCore FC_EWIN'):
    text = text.replace(' NoFrozenCore', '').replace('DoMP2 true end', f'DoMP2 true{fc} end')
    return text.replace('%output', f'%mp2 EWin {cutoffs} end\n%output')


def decks():
    old = json.loads(PREVIOUS.read_text())
    for name, row in old.items():
        if name.startswith(('mp/', 'mpc/')):
            key = name.replace('/', '-')
            yield 'mp2_first', 'orig_'+key, row['deck']
            yield 'mp2_first', 'low_'+key, row['deck'].replace('* xyz ', LOW+'\n* xyz ')

    def center(m, s):
        xyz = ('0 1\nH 0 0 0\nH 0 0 .75\n*\n' if s == 'h2'
               else old['mp/AM1_'+s]['deck'].split('* xyz ')[1])
        return ('! NoSym VeryTightSCF NoFrozenCore NoAutoStart\n'
                f'%method Method {m} DoMP2 true end\n'
                '%scf\n ConvCheckMode 0\n TolE 1e-12\n TolG 2e-9\n TolErr 1e-9\n'
                ' TolMaxP 1e-9\n TolRMSP 1e-10\n MaxIter 400\nend\n'
                f'{LOW}\n* xyz {xyz}')

    for s in MOLECULES:
        text = center('AM1', s)
        for label, before, after in [
                ('mulliken', 'P_Loewdin', 'P_Mulliken'),
                ('lowon', 'P_Loewdin] 0', 'P_Loewdin] 1'),
                ('nopop', LOW, '! NoPop'), ('mini', LOW, '! MiniPrint'),
                ('incore', '%output', '%mp2 Q1Opt 1 end\n%output'),
                ('engrad', '! NoSym', '! EnGrad NoSym'),
                ('win', '%output', '%mp2 EWin -1.0,0.18 end\n%output')]:
            yield 'mp2_first', label+'_'+s, text.replace(before, after)
    for m in MODELS:
        for s in MOLECULES:
            text, name = center(m, s), m+'_'+s
            yield 'mp2_first', 'sp_'+name, text
            if m != 'AM1':
                yield 'mp2_positions', 'engrad_'+name, text.replace('! NoSym', '! EnGrad NoSym')
            for i in OFFSETS:
                yield 'mp2_positions', f'disp_{name}_{i}', _shift(text, i, s)
            yield 'mp2_tight', 'aux_'+name, _aux(text)
    for m, hi_w, hi_n, lo_n in CONTROLS:
        for s in ('water', 'nh2'):
            text = center(m, s)
            yield 'mp2_tight', f'bare_{m}_{s}', _energy_window(text, '-1,0.18', '')
            yield 'mp2_tight', f'window_{m}_{s}', _energy_window(text, '-1,0.18')
            windows = [('sync', -1., hi_w if s == 'water' else hi_n)]
            if s == 'nh2':
                windows.append(('asym', lo_n, hi_n))
            for label, lo, hi in windows:
                deck = _energy_window(text, f'{lo},{hi}')
                for i in (-2, -1, 0, 1, 2):
                    yield 'mp2_spin', f'{label}_{m}_{s}_{i}', _shift(deck, i, s)
    for m in ('ZNDDO_1', 'CNDO_2'):
        for key, u in [('U1', '-7.0'), ('U2', '-20.0')]:
            text = center(m, 'h2').replace('* xyz', f'%ndoparas\n P[1,0] {u}\nend\n* xyz')
            yield 'mp2_tight', f'{key}_{m}_h2', _aux(text)
            for i in (-1, 1):
                delta = text.replace('0 .75\n', f'0 {.75+i*.0001*BOHR:.15f}\n')
                yield 'mp2_tight', f'{key}_{m}_h2_{i}', delta


def _basis(text):
    """Printed Gaussian exponents and coefficients, including primitive norms."""
    raw = text.split('GAUSSIAN BASIS SET DIM=')[1].split('\n\n')[0].splitlines()[2:]
    basis = {}
    for i, row in enumerate(raw):
        if 'shells' in row:
            symbol = row.split()[1]
            basis[symbol] = []
        elif 'ngauss=' in row:
            angular, count = map(int, re.findall('[0-9]+', row))
            pairs = [list(map(float, x.split())) for x in raw[i+1:i+1+count]]
            basis[symbol].append([angular, *pairs])
    return basis


def extract(folder, deck):
    text = (folder/'calc.out').read_text()
    echoed = re.findall(r'^\|\s*\d+> (.*)$', text.split('****END OF INPUT****')[0], re.M)
    if ('Program Version 7.0.0 ' not in text or (folder/'calc.inp').read_text() != deck
            or '\n'.join(echoed).rstrip() != deck.rstrip()):
        raise ValueError(f'{folder}: unexpected version or deck')
    hf = re.findall(r'Total Energy +: +([-0-9.]+) Eh', text)
    data = {'scf': float(hf[-1])} if hf else {}
    if 'ORCA TERMINATED NORMALLY' not in text:
        if ('cannot recover matrix(calc.SP12.tmp)' in text
                and 'error termination in LEANSCF' in text):
            return dict(data, failure='LEANSCF / matrix calc.SP12.tmp')
        if ('no virtual orbitals to correlate electrons' in text
                and 'error termination in MP2' in text):
            return dict(data, failure='MP2 / no virtual orbitals to correlate electrons')
        raise ValueError(f'{folder}: unexpected failure')
    data['total'] = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)[-1])
    data['mp2'] = float(re.findall(r'MP2 CORRELATION ENERGY +: +(\S+) Eh', text)[-1])
    if abs(data['scf']+data['mp2']-data['total']) > 5.1e-10:
        raise ValueError(f'{folder}: energy inconsistency')
    spin = re.findall(r'E2 and T2 for \w+/\w+ +pairs : +(\S+) Eh', text)
    if spin:
        data['aa_bb_ab'] = list(map(float, spin))
        if len(spin) != 3 or abs(sum(data['aa_bb_ab'])-data['mp2']) > 2.1e-9:
            raise ValueError(f'{folder}: spin components inconsistent')
    if folder.name.startswith('sp_'):
        for key, label in [('orbital', 'Orbital Gradient'), ('diis', 'DIIS Error')]:
            value = re.search(rf'Last {label} +\.\.\. +(\S+)', text)
            if value:
                data[key] = float(value[1])
    if ' EnGrad ' in deck:
        parts = (folder/'calc.engrad').read_text().split('#')
        grad = np.fromstring(parts[9], sep=' ')
        if (abs(float(parts[6])-data['total']) > 2.e-12 or len(grad) != 3*int(parts[3])
                or not np.isfinite(grad).all()):
            raise ValueError(f'{folder}: inconsistent engrad')
        data['gradient'] = grad.tolist()
        if 'PrintBasis' in deck:
            data['basis'] = _basis(text)
    return data


def references(directory, *, write=False):
    if write:
        directory.mkdir()
    records = {}
    for group, key, deck in decks():
        if key in records:
            raise ValueError(f'duplicate key {key}')
        path = directory/group/key
        if write:
            path.mkdir(parents=True)
            (path/'calc.inp').write_text(deck)
            records[key] = None
        else:
            records[key] = extract(path, deck)
    return records
