"""MP2 and double-hybrid magnetic response against stored ORCA 7.0.0 results.

    python -m benchmarks.mp2_magnetic [NAME ...] [--gpu]
    python -m benchmarks.mp2_magnetic --write ROOT      ORCA inputs, ROOT/<case>/calc.inp
    python -m benchmarks.mp2_magnetic --extract ROOT    collect ROOT/<case>/calc.*

ORCA itself is not needed for the comparison.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import dft, gto, scf

from benchmarks.nmr import NH2, WATER
from electrolites import mp2_magnetic
from electrolites.dhdft import PARAMETERS

DATA = Path(__file__).with_name('data')/'mp2_magnetic_orca7.json'
CH2O = """C 0.0 0.0 0.0
O 0.094486306 0.037794523 2.286568609
H 1.776342558 0.0 -1.096041152
H -1.738548035 0.094486306 -1.133835675"""
CN = """C 0.0 0.0 0.0
N 0.0 0.0 2.2144"""
MOLECULES = dict(water=(WATER, 0), h2co=(CH2O, 0), nh2=(NH2, 1), cn=(CN, 1))
# molecule, method, basis, frozen core
CASES = {
    'water-mp2-ae': ('water', 'MP2', 'def2-TZVP', False),
    'water-mp2-fc': ('water', 'MP2', 'aug-cc-pVDZ', True),
    'water-scs-fc': ('water', 'SCS', 'def2-TZVP', True),
    'h2co-mp2-ae': ('h2co', 'MP2', 'def2-SVP', False),
    'h2co-mp2-fc': ('h2co', 'MP2', 'def2-SVP', True),
    'water-b2plyp': ('water', 'B2PLYP', 'def2-TZVP', True),
    'h2co-b2plyp': ('h2co', 'B2PLYP', 'def2-SVP', True),
    'h2co-pbe0dh': ('h2co', 'PBE0-DH', 'def2-SVP', True),
    'h2co-wb2plyp': ('h2co', 'WB2PLYP', 'def2-SVP', True),
    'h2co-rsxqidh': ('h2co', 'RSX-QIDH', 'def2-SVP', True),
    'h2co-pr2scan50': ('h2co', 'PR2SCAN50', 'def2-SVP', True),
    'nh2-mp2-ae': ('nh2', 'MP2', 'def2-SVP', False),
    'nh2-mp2-fc': ('nh2', 'MP2', 'def2-TZVP', True),
    'nh2-b2plyp': ('nh2', 'B2PLYP', 'def2-SVP', True),
    'nh2-pbe0dh': ('nh2', 'PBE0-DH', 'def2-SVP', True),
    'nh2-rsxqidh': ('nh2', 'RSX-QIDH', 'def2-SVP', True),
}


def deck(name):
    molecule, method, basis, frozen = CASES[name]
    atoms, spin = MOLECULES[molecule]
    ks = method in PARAMETERS
    words = {'MP2': 'RI-MP2', 'SCS': 'RI-SCS-MP2'}.get(method, method)
    if method == 'B2PLYP':
        words = 'LibXC(B2PLYP)'
    words = ('U' if spin else 'R')+('KS ' if ks else 'HF ')+words+(' DefGrid3' if ks else '')
    core = 'FrozenCore' if frozen else 'NoFrozenCore'
    what = 'shift, aiso, adip, aorb, fgrad' if spin else 'shift, fgrad'
    lines = [f'! {words} {core} {basis} {basis}/C VeryTightSCF NoRI NoCOSX NoSym NoAutoStart Bohrs',
             '%maxcore 3000', '%scf TolE 1e-12 TolG 1e-8 TolX 1e-8 ConvForced true end',
             '%mp2 Density relaxed RI true UsePertCanOrbs false FCut 0 end',
             '%method\n Z_Tol 1e-10'+('\n AngularGrid 7\n IntAcc 7\n GridPruning 0\n Z_GridXC 7\n'
                                      ' Z_IntAccXC 7' if ks else '')+'\nend']
    if spin:
        lines.append('%rel\n SOCType 3\n SOCFlags 1,4,3,0\n SOCMaxCenter 4\nend')
    lines.append(f'* xyz 0 {spin+1}\n{atoms}\n*\n%eprnmr\n Ori GIAO\n GIAO_1el giao_1el_analytic\n'
                 ' GIAO_2el giao_2el_analytic\n Tol 1e-10')
    if spin:
        lines.append(' gtensor true\n gtensor_1el2el true')
    lines += [f' Nuclei = all {e} {{ {what} }}' for e in dict.fromkeys(
        a.split()[0] for a in atoms.splitlines())]
    return '\n'.join(lines)+'\nend\n'


def _table(text, rows=3):
    return [[float(x) for x in line.split()[1:]] for line in text.splitlines()[3:3+rows]]


def _rows(text, label, n=1):
    """n lines of three numbers that follow a label."""
    lines = text.split(label, 1)[1].splitlines()
    if n == 1:
        return [float(x) for x in lines[0].split()[:3]]
    return [[float(x) for x in line.split()[-3:]] for line in lines[1:n+1]]


def extract(folder):
    """SCF and relaxed MP2 results: tensors [field, moment], and projections on ORCA's axes."""
    out = (folder/'calc.out').read_text()
    if 'Program Version 7.0.0' not in out or 'ORCA TERMINATED NORMALLY' not in out:
        raise ValueError(f'incomplete calculation in {folder}')
    prop = (folder/'calc.property.txt').read_text()
    result = dict(input=(folder/'calc.inp').read_text())
    energies = prop.split('$MP2_Energies')[1].split('$End')[0]
    for key, name in (('refEnergy', 'e_scf'), ('corrEnergy', 'e_corr')):
        result[name] = _table(energies.split('&'+key)[1], 1)[0][0]
    for method, name in (('SCF', 'scf'), ('MP2', 'mp2')):
        r = result[name] = {}
        # the last block is that of the relaxed density
        block = prop.split(f'${method}_Chemical_Shift')[-1].split('$End')[0]
        for key, label in (('SDSO', 'dia'), ('SPSO', 'para')):
            r[label] = [_table(x) for x in block.split(f'&{key} [')[1:]]
        block = prop.split(f'${method}_EFG_Tensor')[-1].split('$End')[0]
        r['efg'] = [_table(x) for x in block.split('&V [')[1:]]
        heading = 'ELECTRONIC G-MATRIX\n'
        blocks = [b for b in out.split(heading)[1:] if re.search(rf'Method +: {method}', b[:200])]
        if not blocks:
            continue
        block = blocks[-1]
        r['g'] = {k: _rows(block, k) for k in ('gRMC', 'gDSO(1el)', 'gDSO(2el)', 'gPSO(1el)',
                                               'gPSO(2el)')}
        r['g']['axes'] = _rows(block, 'Orientation:', 3)
        blocks = out.split('ELECTRIC AND MAGNETIC HYPERFINE STRUCTURE (', 1)[1]
        blocks = [b for b in re.split(r'\nMethod +: ', blocks)[1:] if b.startswith(method)
                  and 'A(FC)' in b]
        r['hfc'] = []
        for block in re.split(r'\n Nucleus +\d+\w+ +: A', blocks[-1])[1:]:
            a = {k: _rows(block, k) for k in ('A(FC)', 'A(SD)', 'A(ORB)')}
            r['hfc'].append(dict(a, axes=_rows(block, 'Orientation:', 3)))
    return result


def reference(name, gpu=False):
    molecule, method, basis, frozen = CASES[name]
    atoms, spin = MOLECULES[molecule]
    mol = gto.M(atom=atoms, unit='bohr', spin=spin, basis=basis, verbose=0)
    scale = {'MP2': (1., 1.), 'SCS': (6/5, 1/3)}.get(method)
    if scale:
        mf = (scf.UHF if spin else scf.RHF)(mol)
    else:
        xc, *scale = PARAMETERS[method]
        mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
        mf.grids.atom_grid = (120, 770)
        mf.grids.prune = None
    if gpu:
        mf = mf.to_gpu()
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    core = int((mol.atom_charges() > 2).sum()) if frozen else 0
    return mf, dict(c_os=scale[0], c_ss=scale[1], frozen=core, auxbasis=basis+'-ri')


def _largest(a, b):
    return float(np.abs(np.subtract(a, b)).max())


def compare(name, ref, gpu=False):
    """Largest absolute differences: Eh, ppm, a.u. for the EFG and MHz for hyperfine terms."""
    mf, options = reference(name, gpu)
    r = mp2_magnetic.shielding(mf, **options)
    scf_ref, mp2_ref = ref['scf'], ref['mp2']
    total = np.add(mp2_ref['dia'], mp2_ref['para'])
    corr = total-np.add(scf_ref['dia'], scf_ref['para'])
    out = dict(e_scf=abs(mf.e_tot-ref['e_scf']), e_corr=abs(r['e_corr']-ref['e_corr']),
               dia=_largest(r['dia'], mp2_ref['dia']), para=_largest(r['para'], mp2_ref['para']),
               scf=_largest(r['scf'], total-corr), corr=_largest(r['corr'], corr),
               size=float(abs(corr).max()))
    v = mp2_magnetic.efg(mf, **options)
    out['efg'] = _largest([x['V'] for x in v], mp2_ref['efg'])
    if 'g' not in mp2_ref:
        return out
    # ORCA builds the spin-orbit mean field from the relaxed density
    a = mp2_magnetic.hyperfine(mf, mean_field='relaxed', **options)
    for key, label in (('A_iso', 'A(FC)'), ('A_dip', 'A(SD)'), ('A_orb', 'A(ORB)')):
        diff = []
        for x, y in zip(a, mp2_ref['hfc']):
            axes = np.array(y['axes'])
            t = x[key]*np.ones(3) if key == 'A_iso' else np.diag(axes.T @ x[key] @ axes)
            diff.append(_largest(t, y[label]))
        out[key] = max(diff)
    g = mp2_magnetic.g_tensor(mf, mean_field='relaxed', **options)
    axes = np.array(mp2_ref['g']['axes'])
    for key, label in (('mass', 'gRMC'), ('gauge_1e', 'gDSO(1el)'), ('soc_1e', 'gPSO(1el)'),
                       ('soc_2e', 'gPSO(2el)')):
        t = np.diag(axes.T @ g.contributions[key] @ axes)
        out['g_'+key] = _largest(t, 1e6*np.array(mp2_ref['g'][label]))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*')
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--write', type=Path)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.write:
        for name in args.names or CASES:
            (args.write/name).mkdir(parents=True)
            (args.write/name/'calc.inp').write_text(deck(name))
    elif args.extract:
        cases = {name: extract(args.extract/name) for name in CASES}
        text = json.dumps(cases, indent=1)
        text = re.sub(r'\[\s+(-?[\d.e+-]+),\s+(-?[\d.e+-]+),\s+(-?[\d.e+-]+)\s+\]', r'[\1, \2, \3]', text)
        args.data.write_text(text+'\n')
    else:
        data = json.loads(args.data.read_text())
        for name in args.names or data:
            result = compare(name, data[name], args.gpu)
            print(f'{name:15}', ' '.join(f'{k} {v:.1e}' for k, v in result.items()), flush=True)
