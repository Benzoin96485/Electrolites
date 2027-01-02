"""Two-electron full-CI controls and ORCA 7 EOM transition table diagnostics."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf

from benchmarks.adc_ops import real_space
from benchmarks.ecp_transient import run
from benchmarks.eom_ops import exact
from electrolites import eom_ops, ops

DATA = Path(__file__).with_name('data')/'eom_ops_orca7.json'
KEYS = ('eom2', 'mirror', 'guess2', 'large', 'large1', 'large2',
        'mdciSTO-3G', 'mdci6-31G', 'mdciMirror', 'tdaSTO-3G', 'tda6-31G',
        'eom0', 'guess0', 'n1-q0', 'n2-q0', 'eom1', 'guess1', 'n1-q1', 'n2-q1')


def tables(text, n, paired):
    values = {}
    for mode, name in (('ABSORPTION', 'f'), ('CD', 'R')):
        for desc, key in (('TRANSITION ELECTRIC DIPOLE', 'length'),
                          ('TRANSITION VELOCITY DIPOLE', 'velocity'),
                          ('FULL SEMI-CLASSICAL', 'semiclassical')):
            label = f'{mode} SPECTRUM VIA {desc}'
            if paired and mode == 'ABSORPTION' and key == 'semiclassical' and label not in text:
                continue
            block = '\n'.join(text.split(label, 1)[1].splitlines()[:n+6])
            rows = re.findall(r'^ +0-\d+A +-> +(\d+)-\d+A +(.*)$', block, re.M)
            if len(rows) != n or [int(i) for i, _ in rows] != list(range(1, n+1)):
                raise ValueError(f'incomplete {label}')
            ev = [float(line.split()[0]) for _, line in rows]
            if values.setdefault('energy_ev', ev) != ev:
                raise ValueError(f'inconsistent {label} energies')
            field = f'{name}_{key}'+('_cgs' if mode == 'CD' else '')
            values[field] = [float(line.split()[3]) for _, line in rows]
    return values


def collect(root):
    cases = {}
    for case in KEYS:
        folder = root/case
        deck = (folder/'calc.inp').read_text()
        text = (folder/'calc.out').read_text()
        if 'Program Version 7.0.0' not in text:
            raise ValueError(f'unexpected ORCA release for {case}')
        normal = 'ORCA TERMINATED NORMALLY' in text
        row = cases[case] = dict(input=deck, normal=normal)
        n = int(re.search(r'NRoots[ =]+(\d+)', deck)[1])
        if not normal:
            if ('Diagonalization failed with error code: -5' not in text or
                    'ORCA finished by error termination in AUTOCI' not in text):
                raise ValueError(f'incomplete {case} calculation')
            row['error'] = 'AUTOCI diagonalization failed, error code -5'
            continue
        if '%cis' in deck:
            row['cis'] = tables(text, n, False)
            continue
        if '%mdci' in deck:
            if 'exact LHS' not in text or text.count('EOM iterations have converged') < 2:
                raise ValueError(f'unconverged MDCI states in {case}')
        else:
            if 'EOM-CCSD converged' not in text or 'EOM-CCSD LHS converged' not in text:
                raise ValueError(f'unconverged AUTOCI states in {case}')
            matches = re.findall(r'Ground state amplitude: *([-+0-9.eE]+)', text)
            row['reference_amplitudes'] = list(map(float, matches[:n]))
        blocks = text.split('SPECTRUM FOR ')
        for label in ('RIGHT', 'LEFT', 'LEFT-RIGHT'):
            block, = [s for s in blocks if s.startswith(label+' TRANSITION MOMENTS')]
            row[label] = tables(block, n, label == 'LEFT-RIGHT')
        row['zero_roots'] = [i+1 for i, ev in enumerate(row['LEFT-RIGHT']['energy_ev']) if ev == 0.]
    return cases


def control(row, *, numerical=False):
    """Compare a complete H4(2+) spectrum against FCI or singlet CIS."""
    deck = row['input']
    basis = deck.split()[2]
    geom = deck.split('* xyz 2 1\n')[1].split('*')[0]
    mf = scf.RHF(gto.M(atom=geom, basis=basis, charge=2, verbose=0, parse_arg=False))
    mf.run(conv_tol=1.e-13)
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    if 'cis' in row:
        td = mf.TDA().set(nstates=3)
        a = td.get_ab()[0]
        nv = a.shape[1]
        e, x = np.linalg.eigh(a.reshape(nv, nv))
        residual = td.gen_vind()[0](x.T[:3])-e[:3, None]*x.T[:3]
        td.converged = abs(residual).max(axis=1) < 1.e-9
        td.e = e[:3]
        td.xy = [(v[None]/np.sqrt(2.), 0) for v in x.T[:3]]
        output = ops.analyze(td, semiclassical=True)
        native = row['cis']
    else:
        if row['zero_roots']:
            raise ValueError('a printed zero excitation is not a physical reference')
        native = row['LEFT-RIGHT']
        energy, dm = exact(mf, len(native['energy_ev']))
        output = eom_ops.from_ao(mf.mol, energy, dm, dm.transpose(0, 2, 1), semiclassical=True)
        if numerical:
            rows = [real_space(mf.mol, e, d, output['origin']) for e, d in zip(energy, dm)]
            output['grid'] = {key: np.asarray([r[key] for r in rows]) for key in rows[0]}
    return output, native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--write', type=Path)
    parser.add_argument('--numerical', action='store_true')
    options = parser.parse_args()
    data = json.loads(DATA.read_text())
    if options.orca:
        if options.root is None:
            parser.error('--orca needs a fresh --root')
        run(options.root, options.orca, options.jobs, ((k, data[k]['input']) for k in KEYS))
    if options.root:
        ref = collect(options.root)
        if not all(ref[k]['input'] == data[k]['input'] for k in KEYS):
            raise ValueError('inputs differ from the recorded decks')
        data = ref
    if options.write:
        options.write.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    for key, row in data.items():
        if not row['normal'] or row.get('zero_roots') or '* xyz 2 1' not in row['input']:
            print(key, row.get('error', row.get('zero_roots')), flush=True)
            continue
        out, ref = control(row, numerical=options.numerical)
        print(key, {k: float(abs(out[k]-v).max()) for k, v in ref.items()}, flush=True)
        if 'grid' in out:
            print('grid', {k: float(abs(out[k]-v).max()) for k, v in out['grid'].items()}, flush=True)


if __name__ == '__main__':
    main()
