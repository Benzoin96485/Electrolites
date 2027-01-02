"""MR-ACPF-2a, MRMP3, MRMP4 and the selection of configurations against ORCA 7.0.0.

    python benchmarks/mrci_orders.py                   # compare with the data
    python benchmarks/mrci_orders.py --inputs DIR      # write the ORCA inputs
    python benchmarks/mrci_orders.py --extract DIR     # collect */calc.out

Run ``orca calc.inp > calc.out`` in each directory in between. All cases use
cc-pVDZ and a frozen 1s orbital of the heavy atom.
"""
import argparse
import json
from pathlib import Path
import re
import warnings

import numpy as np

DATA = Path(__file__).with_name('data') / 'mrci_orders_orca7.json'
BASIS = 'cc-pVDZ'
# 2S, charge, active orbitals, active electrons, CASSCF, roots, geometry in angstrom
MOLECULES = {
    'bh': (0, 0, 2, 2, False, {0: 1}, 'B 0 0 0; H 0 0 1.25'),
    'ch2+': (1, 1, 1, 1, False, {.5: 1}, 'C 0 0 0; H 0 .95 .45; H .05 -.93 .47'),
    'ch2': (0, 0, 2, 2, False, {0: 2, 1: 1}, 'C 0 0 0; H 0 .9 .6; H .05 -.88 .62'),
    'nh2': (1, 0, 6, 7, True, {.5: 2}, 'N 0 0 0; H 0 .8 .63; H 0 -.82 .6'),
    'h2o': (0, 0, 4, 4, False, {0: 2, 1: 1}, 'O 0 0 0; H .1 .76 .6; H 0 -.8 .55'),
}
# H0 and g3 of the perturbation series
SERIES = {'mp4': ('projected', False), 'mp4_g3': ('projected', True),
          'mp4_diag': ('diagonal', False)}
# tsel, tpre, all single excitations
SELECTION = [(1e-4, 0, True), (1e-4, 0, False), (1e-5, 0, True), (1e-6, 0, False),
             (1e-5, 1e-3, True), (1e-5, 1e-3, False)]


def cases():
    for mol in MOLECULES:
        yield mol, 'mracpf2a', None
        for name in SERIES:
            # the diagonal H0 depends on the canonical orbitals of an ROHF, a matter of
            # convention, and on the orientation of the degenerate orbitals of BH
            if name != 'mp4_diag' or mol not in ('bh', 'ch2+'):
                yield mol, name, None
        if mol in ('ch2', 'nh2', 'h2o'):
            for k in range(len(SELECTION)):
                yield mol, 'select', k


def folder(mol, name, k):
    return f'{mol.replace("+", "p")}_{name}' + ('' if k is None else str(k))


def write_inputs(root):
    for mol, name, k in cases():
        spin, charge, ncas, ne, cas, roots, atoms = MOLECULES[mol]
        tsel, tpre, singles = (0, 0, True) if k is None else SELECTION[k]
        block = ['CIType '+{'mracpf2a': 'MRACPF2a', 'select': 'MRCI'}.get(name, 'MRMP4'),
                 f'tsel {tsel}', f'tpre {tpre}', f'EUnselOpt {2 if k is not None else 0}',
                 f'AllSingles {singles}'.lower()]
        if name in SERIES:
            h0, g3 = SERIES[name]
            block += [f'H0Opt {h0}', 'Fopt '+('G3' if g3 else 'Standard')]
        block += [f'newblock {int(2*s+1)} * nroots {n} excitations cisd refs cas({ne},{ncas}) '
                  'end end' for s, n in roots.items()]
        lines = [f'! {"ROHF" if spin else "RHF"} {BASIS} ExtremeSCF Conv NoUseSym FrozenCore',
                 '%maxcore 4000', '%scf Thresh 1e-14 TCut 1e-15 TolG 1e-9 end']
        if cas:
            lines.append(f'%casscf nel {ne} norb {ncas} mult {spin+1} nroots 1 '
                         'ETol 1e-11 GTol 1e-7 end')
        lines += ['%mrci', *block, 'IntMode FullTrafo', 'MaxIter 200', 'ETol 1e-12',
                  'RTol 1e-14', 'end', f'* xyz {charge} {spin+1}', *atoms.split('; '), '*', '']
        path = root / folder(mol, name, k)
        path.mkdir(parents=True)
        (path / 'calc.inp').write_text('\n'.join(lines))


def extract(root):
    rows = []
    for mol, name, k in cases():
        text = (root / folder(mol, name, k) / 'calc.out').read_text()
        if 'Program Version 7.0.0' not in text or 'TERMINATED NORMALLY' not in text:
            raise ValueError(f'{mol} {name}: no complete ORCA 7.0.0 output')
        row = {'molecule': mol, 'method': name}
        parts = text.split('MR-PT SELECTION')[1:]
        if name in SERIES:                  # E(2), E(3) and E(4) of each root
            table = [re.findall(r'^ +\d+ +(-\d+\.\d+)'+r' +(-?\d+\.\d+)'*5, p.split(
                'FINAL 4th ORDER RESULTS')[1].split('CI-BLOCK')[0], re.M) for p in parts]
            row['energy'] = [float(x[0]) for t in table for x in t]
            row['orders'] = [[float(y) for y in x[3:]] for t in table for x in t]
        else:
            row['energy'] = [float(e) for p in parts for e in re.findall(
                r'STATE +\d+: +Energy= +(-?[\d.]+)',
                p.split('TRANSITION ENERGIES')[0].split('CI-BLOCK')[0])]
        if k is not None:
            row['selection'] = SELECTION[k]
            row['unselected'] = [float(e) for e in re.findall(r'E\(unsel\)= +(-?[\d.]+)', text)]
            row['configurations'] = [int(n) for n in re.findall(
                r'Number of selected configurations +: +(\d+)', text)]
            row['references'] = [int(n) for n in re.findall(
                r'found +(\d+) reference configurations', text)]
        rows.append(row)
    text = json.dumps(dict(program='ORCA 7.0.0', basis=BASIS, unit='hartree', rows=rows))
    DATA.write_text(text.replace(' {"molecule"', '\n{"molecule"')+'\n')


def orbitals(mol):
    from pyscf import gto, mcscf, scf
    spin, charge, ncas, ne, cas, _, atoms = MOLECULES[mol]
    m = gto.M(atom=atoms, basis=BASIS, spin=spin, charge=charge, verbose=0)
    mf = (scf.ROHF if spin else scf.RHF)(m).run(conv_tol=1e-13, conv_tol_grad=1e-9)
    if not cas:
        return mf
    mc = mcscf.CASSCF(mf, ncas, ne)
    mc.fix_spin_(ss=spin/2*(spin/2+1))
    mc.fcisolver.conv_tol = 1e-13
    mc.natorb = True
    return mc.run(conv_tol=1e-11, conv_tol_grad=1e-6, max_cycle_macro=200)


def compute(ref, row, rule='csf', **kwargs):
    from electrolites import mrci
    _, _, ncas, ne, _, roots, _ = MOLECULES[row['molecule']]
    args, name = (ref, ncas, ne, roots), row['method']
    if name in SERIES:
        h0, g3 = SERIES[name]
        return mrci.mrpt(*args, order=4, frozen=1, h0=h0, g3=g3, **kwargs)
    if name == 'mracpf2a':
        return mrci.kernel(*args, frozen=1, method=name, reference='relaxed', conv_tol=1e-7,
                           **kwargs)
    tsel, tpre, singles = row['selection']
    return mrci.kernel(*args, frozen=1, tsel=tsel, tpre=tpre, all_singles=singles,
                       selection=rule, g3=True, conv_tol=1e-7, **kwargs)


def difference(r, row):
    """Largest deviation of the energies and, for a series, of E(2) to E(4)."""
    if row['method'] == 'select':
        return abs(r.corrected('davidson1', 'relaxed')-row['energy']).max(), abs(
            np.array([s.e_unselected for s in r.states])-row['unselected']).max()
    d = abs(r.e_tot-row['energy']).max()
    if 'orders' not in row:
        return (d,)
    mine = [[r.details[s.s, s.root][x] for x in ('e2', 'e3', 'e4')] for s in r.states]
    return d, *abs(np.array(mine)-row['orders']).max(axis=0)


def counts(r):
    return [v['configurations'][1] for v in r.details.values() if isinstance(v, dict)]


def compare():
    warnings.filterwarnings('ignore', message='.*frozen orbitals mix.*')
    refs = {}
    for row in json.loads(DATA.read_text())['rows']:
        mol = row['molecule']
        if mol not in refs:
            refs[mol] = orbitals(mol)
        r = compute(refs[mol], row)
        text = ' '.join(f'{x:.1e}' for x in difference(r, row))
        if row['method'] == 'select':
            other = compute(refs[mol], row, 'configuration')
            text += (f'  tsel={row["selection"][0]:g} tpre={row["selection"][1]:g} '
                     f'all_singles={row["selection"][2]} configurations {counts(r)}, ORCA '
                     f'{row["configurations"]}; rule "configuration" {counts(other)} '
                     + ' '.join(f'{x:.1e}' for x in difference(other, row)))
        print(f'{mol:5s}{row["method"]:9s} |diff| {text}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--extract', type=Path)
    args = parser.parse_args()
    if args.inputs:
        write_inputs(args.inputs)
    elif args.extract:
        extract(args.extract)
    else:
        compare()
