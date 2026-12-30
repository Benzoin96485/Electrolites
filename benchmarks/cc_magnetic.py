"""CCSD magnetic properties against stored ORCA 7.0.0 (AUTOCI) results.

    python -m benchmarks.cc_magnetic [NAME ...] [--gpu]
    python -m benchmarks.cc_magnetic --write ROOT      ORCA inputs, ROOT/<case>/calc.inp
    python -m benchmarks.cc_magnetic --extract ROOT    collect ROOT/<case>/calc.*

ORCA itself is not needed for the comparison.
"""
import argparse
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
from pyscf import gto, scf

from benchmarks.epr_response import screened_gauge
from benchmarks.nmr import NH2, WATER
from electrolites import cc_magnetic, efg_hfc, epr_response

DATA = Path(__file__).with_name('data')/'cc_magnetic_orca7.json'
# MHz bohr^3 from ORCA's "Nucleus ... Isotope= ... P=" lines, at print
# precision. These numbers serve only to separate unit and density errors.
PRINTED_P = {('C', 13): 134.1903, ('N', 14): 38.5677, ('H', 1): 533.5514}
CH2O = """C 0.0 0.0 0.0
O 0.094486306 0.037794523 2.286568609
H 1.776342558 0.0 -1.096041152
H -1.738548035 0.094486306 -1.133835675"""
CN = """C 0.0 0.0 0.0
N 0.0 0.0 2.2144"""
MOLECULES = dict(water=(WATER, 0), h2co=(CH2O, 0), nh2=(NH2, 1), cn=(CN, 1),
                 hf=('H 0.0 0.0 1.64411926\nF 0.0 0.0 -0.08721704', 0),
                 n2=('N 0.0 0.0 0.0\nN 0.0 0.0 2.0787', 0),
                 nh=('N 0.0 0.0 0.0\nH 0.0 0.0 1.957794', 2),
                 o2=('O 0.0 0.0 0.0\nO 0.0 0.0 2.2866', 2),
                 nh3=('N 0.0 0.0 0.0\nH 0.0 1.77 0.72\nH 1.533 -0.885 0.72\n'
                      'H -1.533 -0.885 0.72', 0),
                 ch2=('C 0.1 0.0 0.0\nH 0.0 -1.87 0.7\nH 0.1 1.87 0.75', 2))
# molecule, properties, basis, orbitals. ORCA needs NoFrozenCore for second derivatives
CASES = {
    'water-nmr': ('water', 'nmr', 'cc-pVDZ', 'relaxed'),
    'water-nmr-tz': ('water', 'nmr', 'cc-pVTZ', 'relaxed'),
    'hf-nmr': ('hf', 'nmr', 'cc-pVTZ', 'relaxed'),
    'h2co-nmr': ('h2co', 'nmr', 'cc-pVDZ', 'relaxed'),
    'nh3-nmr': ('nh3', 'nmr', 'cc-pVTZ', 'relaxed'),
    'nh2-nmr': ('nh2', 'nmr', 'cc-pVDZ', 'relaxed'),
    'nh2-epr-unrelaxed': ('nh2', 'epr', 'cc-pVDZ', 'unrelaxed'),
    'cn-epr-unrelaxed': ('cn', 'epr', 'cc-pVDZ', 'unrelaxed'),
    'nh2-epr-relaxed': ('nh2', 'epr', 'cc-pVDZ', 'relaxed'),
    'nh-epr-relaxed': ('nh', 'epr', 'cc-pVTZ', 'relaxed'),
    'nh-ss-relaxed': ('nh', 'ss', 'cc-pVTZ', 'relaxed'),
    'o2-ss-relaxed': ('o2', 'ss', 'cc-pVDZ', 'relaxed'),
    'ch2-ss-relaxed': ('ch2', 'ss', 'cc-pVDZ', 'relaxed'),
    'ch2-ss-unrelaxed': ('ch2', 'ss', 'cc-pVDZ', 'unrelaxed'),
    'hf-j': ('hf', 'j', 'cc-pVTZ', 'unrelaxed'),
    'n2-j': ('n2', 'j', 'cc-pVDZ', 'unrelaxed'),
    'water-j': ('water', 'j', 'cc-pVDZ', 'unrelaxed'),
    'n2-j-all': ('n2', 'j', 'cc-pVDZ', 'unrelaxed'),
    'water-j-all': ('water', 'j', 'cc-pVDZ', 'unrelaxed'),
    'nh-j-631g': ('nh', 'j', '6-31G', 'unrelaxed'),
    'nh2-j-631g': ('nh2', 'j', '6-31G', 'unrelaxed'),
    'ch2-j-631g': ('ch2', 'j', '6-31G', 'unrelaxed'),
}


def deck(name):
    molecule, what, basis, orbitals = CASES[name]
    atoms, spin = MOLECULES[molecule]
    reference = 'UHF' if spin or what == 'j' else 'RHF'
    lines = [f'! {reference} AUTOCI-CCSD NoFrozenCore {basis} VeryTightSCF NoRI NoCOSX NoSym '
             'NoAutoStart Bohrs', '%maxcore 4000',
             '%scf TolE 1e-12 TolG 1e-8 TolX 1e-8 ConvForced true end',
             '%method\n Z_Tol 1e-10\nend',
             f'%autoci\n STol 1e-9\n MaxIter 200\n Density {orbitals}'
             + (f'\n QuintetDensity {orbitals}' if what == 'ss' else '')+'\nend']
    if what == 'epr':
        lines.append('%rel\n SOCType 3\n SOCFlags 1,4,3,0\n SOCMaxCenter 4\nend')
    lines.append(f'* xyz 0 {spin+1}\n{atoms}\n*\n%eprnmr\n Tol 1e-10')
    if what in ('nmr', 'epr') and orbitals == 'relaxed':
        lines.append(' Ori GIAO\n GIAO_1el giao_1el_analytic\n GIAO_2el giao_2el_analytic')
    elif what == 'epr':
        lines.append(' Ori CenterOfSpinDens')
    if what == 'epr':
        lines.append(' gtensor true\n gtensor_1el2el true')
    if what == 'ss':
        lines.append(' DTensor ss\n DSS quintet')
    else:
        keys = dict(nmr='shift', epr='aiso, adip, aorb',
                    j='ssall' if name.endswith('-all') else 'ssfc')[what]
        lines += [f' Nuclei = all {e} {{ {keys} }}' for e in dict.fromkeys(
            a.split()[0] for a in atoms.splitlines())]
        if what == 'j':
            lines.append(' SpinSpinRThresh 100.0')
    return '\n'.join(lines)+'\nend\n'


def _rows(text, label, n=1):
    """n lines of three numbers that follow a label."""
    lines = text.split(label, 1)[1].splitlines()
    if n == 1:
        return [float(x) for x in lines[0].split()[:3]]
    return [[float(x) for x in line.split()[-3:]] for line in lines[1:n+1]]


def _largest(a, b):
    return float(np.abs(np.subtract(a, b)).max())


def _array(text, rows):
    return [[float(x) for x in line.split()[1:]] for line in text.splitlines()[3:3+rows]]


def _blocks(prop, name, level):
    """The property blocks of the CCSD density with the requested level."""
    blocks = [b.split('$End')[0] for b in re.split(rf'\$AUTOCI_{name}\n', prop, flags=re.I)[1:]]
    return [b for b in blocks if f'"{level.capitalize()} density"' in b]


def extract(name, folder):
    out = (folder/'calc.out').read_text()
    if 'Program Version 7.0.0' not in out or 'ORCA TERMINATED NORMALLY' not in out:
        raise ValueError(f'incomplete calculation in {folder}')
    prop = (folder/'calc.property.txt').read_text()
    _, what, _, orbitals = CASES[name]
    result = dict(input=(folder/'calc.inp').read_text(),
                  e_corr=float(re.findall(r'E\(CORR\) +\.+ +(-[\d.]+)', out)[-1]))
    if what == 'nmr':
        block = _blocks(prop, 'Chemical_Shift', orbitals)[-1]
        for key, label in (('SDSO', 'dia'), ('SPSO', 'para')):
            result[label] = [_array(x, 3) for x in block.split(f'&{key} [')[1:]]
    elif what == 'ss':
        result['D'] = _array(_blocks(prop, 'D_Tensor', orbitals)[-1].split('&d_raw')[1], 3)
    elif what == 'j':
        block = _blocks(prop, 'Spin_Spin_Coupling', orbitals)[-1]
        n = int(re.search(r'&numOfNucPairs \[.*?\]\s+(\d+) ', block)[1])
        pairs = _array(block.split('&pairsInfo')[1], n)
        result['pairs'] = [[int(p[0]), int(p[2])] for p in pairs]
        # Only use the correlated table. In a 7.0.0 ssall job the SCF table
        # contains four terms plus the cross term, AUTOCI only the FC tensor.
        cc = re.split(r'Method:\s+AUTOCI', out)[-1]
        labels = re.findall(r'^(.+?) contribution to J \(Hz\):', cc, re.M)
        if labels != ['Fermi-contact']*n:
            raise ValueError(f'expected FC-only AUTOCI output in {folder}, found {labels}')
        if name.endswith('-all'):
            counts = re.findall(r'&numOfNucPairs(\w+) \[.*?\]\s+(\d+) ', block)
            result['pair_counts'] = {key: int(count) for key, count in counts}
            result['reported'] = sorted(set(labels))
        result['J_fc'] = [x[0] for x in _array(block.split('&pairsTotalSSCIso')[1], len(pairs))]
    else:
        def last(parts):
            return [b for b in parts if re.search(r'Method +: +AUTOCI', b[:300], re.I)
                    and re.search(rf'Level +: +{orbitals}', b[:400], re.I)][-1]
        block = last(out.split('ELECTRONIC G-MATRIX\n')[1:])
        g = result['g'] = {k: _rows(block, k) for k in ('gRMC', 'gDSO(1el)', 'gDSO(2el)',
                                                        'gPSO(1el)', 'gPSO(2el)')}
        g['axes'] = _rows(block, 'Orientation:', 3)
        if orbitals == 'unrelaxed':
            line = re.findall(r'Position of magnetic origin +\.\.\. +([-\d. ]+)\n', out)[-1]
            g['origin'] = [float(x) for x in line.split()]
        block = last('Method'+b for b in re.split(r'\nMethod', out)[1:] if 'A(FC)' in b)
        result['hfc'] = []
        for part in re.split(r'\n Nucleus +\d+\w+ +: A', block)[1:]:
            a = {k: _rows(part, k) for k in ('A(FC)', 'A(SD)', 'A(ORB)')}
            result['hfc'].append(dict(a, axes=_rows(part, 'Orientation:', 3)))
    return result


def compare(name, ref, device='cpu'):
    """Largest absolute differences: Eh, ppm, MHz, Hz and cm^-1."""
    molecule, what, basis, orbitals = CASES[name]
    atoms, spin = MOLECULES[molecule]
    mol = gto.M(atom=atoms, unit='bohr', spin=spin, basis=basis, verbose=0, max_memory=200000)
    mf = (scf.UHF if spin else scf.RHF)(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
    st = cc_magnetic.solve(mf, orbitals=orbitals, device=device)
    out = dict(e_corr=abs(st.e_corr-ref['e_corr']))
    if what == 'nmr':
        r = cc_magnetic.shielding(st)
        out.update({k: _largest(r[k], ref[k]) for k in ('dia', 'para')})
        out['correlation'] = float(abs(r['total']-r['scf']).max())
    elif what == 'ss':
        out['D'] = _largest(cc_magnetic.zfs_spin_spin(st).tensor_cm, ref['D'])
    elif what == 'j':
        terms = cc_magnetic.J_TERMS if name.endswith('-all') else ('fc',)
        coupling = cc_magnetic.spin_spin(st, ref['pairs'], terms=terms)
        out['J_fc'] = _largest(coupling['J_fc'], ref['J_fc'])
        if spin:
            projected = cc_magnetic.spin_spin(st, ref['pairs'], terms=terms,
                                              spin_response='longitudinal')
            out['J_fc_longitudinal'] = _largest(projected['J_fc'], ref['J_fc'])
            for (a, b), value in zip(projected['pairs'], projected['J_fc']):
                out[f'J_fc_{a}_{b}_Hz'] = value
        if name.endswith('-all'):
            # Absolute predictions only. No all-term CC reference is printed.
            for t, v in coupling['J_iso'].items():
                for (a, b), value in zip(coupling['pairs'], v):
                    out[f'J_{t}_{a}_{b}_Hz'] = value
    else:
        # The componentwise modulus is a diagnostic for ORCA 7.0.0 only.
        # See cc_magnetic_origins for independent rotations and SCF controls.
        origin = None
        if 'origin' in ref['g']:
            dm, dms = epr_response._densities(mf)
            origin = epr_response._origin(mol, dm, np.abs(dms), 'spin')
            out['origin_bohr'] = _largest(origin, ref['g']['origin'])
        g = cc_magnetic.g_tensor(st, origin, mean_field='correlated')
        axes = np.array(ref['g']['axes'])
        for key, label in (('mass', 'gRMC'), ('gauge_1e', 'gDSO(1el)'), ('soc_1e', 'gPSO(1el)'),
                           ('soc_2e', 'gPSO(2el)')):
            t = np.diag(axes.T @ g.contributions[key] @ axes)
            out['g_'+key] = _largest(t, 1e6*np.array(ref['g'][label]))
        target = 1e6*np.array(ref['g']['gDSO(2el)'])
        out['g_full_2e_vs_Zeff'] = _largest(np.diag(axes.T @ g.contributions['gauge_2e'] @ axes),
                                           target)
        # Use the CC spin density in the same screened-charge comparison as SCF.
        zeff = screened_gauge(SimpleNamespace(mol=mol, make_rdm1=lambda: st.dm), origin)
        out['g_Zeff'] = _largest(np.diag(axes.T @ zeff @ axes), target)
        if origin is not None:
            default = cc_magnetic.g_tensor(st, mean_field='correlated')
            change = default.contributions['soc_1e']-g.contributions['soc_1e']
            out['g_soc_1e_origin_effect'] = abs(np.diag(axes.T @ change @ axes)).max()
        a = cc_magnetic.hyperfine(st, mean_field='correlated')
        scf_hfc = efg_hfc.hfc(mf)
        for label, values in [('CC', a), ('SCF', scf_hfc)]:
            contact = []
            for x in values:
                p = PRINTED_P[x['symbol'], x['isotope']]
                contact.append(8*np.pi/3*p*x['rho_spin']/mol.spin)
            if label == 'CC':
                out['A_iso_printed_P'] = _largest(contact, [x['A(FC)'][0] for x in ref['hfc']])
            if molecule == 'cn':
                out[f'{label}_A_C_MHz'] = values[0]['A_iso']
                out[f'{label}_A_C_printed_P_MHz'] = contact[0]
        for key, label in (('A_iso', 'A(FC)'), ('A_dip', 'A(SD)'), ('A_orb', 'A(ORB)')):
            diff = []
            for x, y in zip(a, ref['hfc']):
                axes = np.array(y['axes'])
                t = x[key]*np.ones(3) if key == 'A_iso' else np.diag(axes.T @ x[key] @ axes)
                diff.append(_largest(t, y[label]))
            out[key] = max(diff)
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
        cases = {name: extract(name, args.extract/name) for name in args.names or CASES}
        text = json.dumps(cases, indent=1)
        text = re.sub(r'\[\s+(-?[\d.e+-]+),\s+(-?[\d.e+-]+),\s+(-?[\d.e+-]+)\s+\]', r'[\1, \2, \3]', text)
        args.data.write_text(text+'\n')
    else:
        data = json.loads(args.data.read_text())
        for name in args.names or data:
            result = compare(name, data[name], 'gpu' if args.gpu else 'cpu')
            print(f'{name:18}', ' '.join(f'{k} {v:.8f}' if k.endswith(('_Hz', '_MHz')) else f'{k} {v:.2e}'
                                         for k, v in result.items()), flush=True)
