"""ORCA 7 controls for NMR shieldings, spin-spin couplings and NICS."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import dft, gto, scf

from electrolites import nmr

DATA = Path(__file__).with_name('data')/'nmr_orca7.json'

# Coordinates in bohr
WATER = """O 0.0 0.0 0.0
H 0.0 -1.430522684 1.109269234
H 0.188972613 1.430522684 1.109269234"""
NH2 = """N 0.0 0.0 0.0
H 0.0 -1.511780904 1.133835678
H 0.188972613 1.511780904 1.133835678"""
_A = np.arange(6)*np.pi/3
BENZENE = '\n'.join(f'{s} {r*np.cos(a):.9f} {r*np.sin(a):.9f} 0.0'
                    for s, r in (('C', 2.636), ('H', 4.690)) for a in _A)
HEIGHTS = (0., 1.)
MOLECULES = {'water': (WATER, 0), 'nh2': (NH2, 1), 'benzene': (BENZENE, 0)}
XC = {'HF': None, 'PBE': 'pbe', 'PBE0': 'pbe0', 'CAM-B3LYP': 'camb3lyp', 'wB97X': 'wb97x',
      'HSE06': 'hse06', 'TPSS': 'tpss', 'TPSSh': 'tpssh', 'r2SCAN': 'r2scan'}
CASES = {f'{m}-{x}'.lower(): (m, x) for m in ('water', 'nh2') for x in XC}
CASES.update({f'benzene-{x}'.lower(): ('benzene', x) for x in ('PBE0', 'CAM-B3LYP')})


def deck(name):
    molecule, xc = CASES[name]
    atoms, spin = MOLECULES[molecule]
    method = 'UHF' if spin else 'RHF'
    if xc not in ('HF', 'HSE06'):
        method += ' '+xc
    acc = 6 if molecule == 'benzene' else 11
    lines = [f'! {method} def2-SVP VeryTightSCF NoRI NoCOSX DEFGRID3 NoSym NoAutoStart Bohrs',
             '%maxcore 3000',
             '%scf\n ConvCheckMode 0\n TolE 1e-11\n TolG 2e-9\n TolX 2e-9\n TolMaxP 2e-9\n'
             ' TolRMSP 1e-9\n MaxIter 200\n Thresh 1e-14\n TCut 1e-15\nend',
             # contact couplings need dense radial grids near the nuclei
             f'%method\n AngularGrid 7\n IntAcc {acc}\n GridPruning 0\n Z_GridXC 7\n'
             f' Z_IntAccXC {acc}\n Z_Tol 1e-10']
    if xc in ('PBE', 'PBE0'):
        # the constants of LibXC
        lines.append(' XMuePBE 0.2195149727645171\n CBetaPBE 0.06672455060314922')
    if xc == 'HSE06':
        lines.append(' Method DFT\n Functional hyb_gga_xc_hse06')
    lines.append('end')
    lines.append(f'* xyz 0 {spin+1}\n{atoms}')
    if molecule == 'benzene':
        lines += [f'H: 0.0 0.0 {h/0.52917721092:.9f} NewGTO S 1 1 1e6 1 end' for h in HEIGHTS]
    flags = 'shift' if molecule == 'benzene' else 'shift, ssall'
    lines.append('*\n%eprnmr\n Ori GIAO\n GIAO_1el giao_1el_analytic\n GIAO_2el giao_2el_analytic\n'
                 ' Tol 1e-10\n Tau = Dobson\n PrintReducedCoupling true')
    lines += [f' Nuclei = all {e} {{ {flags} }}' for e in dict.fromkeys(
        a.split()[0] for a in atoms.splitlines())]
    return '\n'.join(lines)+'\nend\n'


def driver(name, gpu=False):
    molecule, xc = CASES[name]
    atoms, spin = MOLECULES[molecule]
    mol = gto.M(atom=atoms, unit='bohr', spin=spin, basis='def2-svp', verbose=0)
    if xc == 'HF':
        mf = scf.UHF(mol) if spin else scf.RHF(mol)
    else:
        mf = dft.UKS(mol) if spin else dft.RKS(mol)
        mf.xc = XC[xc]
        mf.grids.atom_grid = (75, 302) if molecule == 'benzene' else (150, 590)
        mf.grids.prune = None
    if gpu:
        mf = mf.to_gpu()
    return mf


def reference(name, gpu=False):
    return driver(name, gpu).run(conv_tol=1e-12, conv_tol_grad=1e-7)


def extract(folder):
    """Shieldings in ppm and reduced couplings in 1e19 T^2/J, tensors as printed."""
    out = (folder/'calc.out').read_text()
    if not all(x in out for x in ('Program Version 7.0.0', 'ORCA TERMINATED NORMALLY',
                                  'SCF CONVERGED AFTER')):
        raise ValueError(f'incomplete calculation in {folder}')
    prop = (folder/'calc.property.txt').read_text()
    row = r'\s+\d+((?:\s+\S+){3})'
    result = dict(input=(folder/'calc.inp').read_text(),
                  energy=float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', out)[-1]))
    for key, name in (('SDSO', 'dia'), ('SPSO', 'para')):
        blocks = re.findall(r'&'+key+r' \[.*?\n.*?\n'+3*row, prop)
        result[name] = [[[round(float(x), 6) for x in r.split()] for r in b] for b in blocks]
    labels = dict(dso='Diamagnetic', pso='Paramagnetic', fc='Fermi-contact', sd='Spin-dipolar',
                  fc_sd='Spin-dipolar/Fermi contact cross term')
    coupling = []
    for part in out.split('NUCLEUS A = ')[1:]:
        ab = re.match(r'\s*\w+\s+(\d+)\s+NUCLEUS B =\s*\w+\s+(\d+)', part)
        entry = dict(pair=[int(ab[1]), int(ab[2])])
        for key, label in labels.items():
            text = part.split(f'\n{label} contribution to K')[1].splitlines()[1:4]
            entry[key] = [[float(x) for x in line.split()] for line in text]
        coupling.append(entry)
    if coupling:
        result['K'] = coupling
    return result


def compare(name, ref, gpu=False, *, mf=None):
    if mf is None:
        mf = reference(name, gpu)
    ghosts = CASES[name][0] == 'benzene'
    result = dict(energy=float(mf.e_tot-ref['energy']))
    res = nmr.shielding(mf)
    d, p = res['dia'], res['para']
    if ghosts:
        r = nmr.nics(mf, range(6), HEIGHTS)
        extra = nmr.shielding(mf, points=r['coords'])
        d, p = np.concatenate((d, extra['dia'])), np.concatenate((p, extra['para']))
        result['nics'] = [r['iso'].tolist(), r['zz'].tolist()]
    rd, rp = np.array(ref['dia']), np.array(ref['para'])
    result['dia'], result['para'] = float(abs(d-rd).max()), float(abs(p-rp).max())
    err = d+p-rd-rp
    result['shielding'] = float(abs(err).max())
    result['isotropic'] = float(abs(np.trace(err, axis1=1, axis2=2)).max()/3)
    if 'K' in ref:
        q = nmr.spin_spin(mf, [k['pair'] for k in ref['K']])
        result.update(coupling_errors(q, ref))
    return result


def coupling_errors(q, ref):
    """Compare reduced Ramsey tensors in the order of the native pairs."""
    result = {}
    for t in ('dso', 'pso', 'fc', 'sd'):
        r = np.array([k[t] for k in ref['K']])
        result['K_'+t] = float(abs(q['K'][t]-r).max())
        result['K_'+t+'_iso'] = float(abs(np.trace(q['K'][t]-r, axis1=1, axis2=2)).max()/3)
    # ORCA prints -1/2 of the cross term, see docs/M3_NMR.md
    r = np.array([k['fc_sd'] for k in ref['K']])
    result['K_fc_sd+2*ORCA'] = float(abs(q['K']['fc_sd']+2*r).max())
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('names', nargs='*', help='cases, default all')
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--write', type=Path, help='write ORCA inputs below this directory')
    p.add_argument('--extract', type=Path, help='collect finished ORCA calculations')
    p.add_argument('--gpu', action='store_true')
    a = p.parse_args()
    if a.write:
        for name in CASES:
            (a.write/name).mkdir(parents=True)
            (a.write/name/'calc.inp').write_text(deck(name))
    elif a.extract:
        cases = {name: extract(a.extract/name) for name in CASES}
        text = json.dumps(dict(program='ORCA 7.0.0', cases=cases), indent=1)
        text = re.sub(r'\[\s+(-?[\d.e-]+),\s+(-?[\d.e-]+)(?:,\s+(-?[\d.e-]+))?\s+\]',
                      lambda m: '['+', '.join(x for x in m.groups() if x)+']', text)
        a.data.write_text(text+'\n')
    else:
        cases = json.loads(a.data.read_text())['cases']
        for name in a.names or cases:
            r = compare(name, cases[name], a.gpu)
            print(name, ' '.join(f'{k} {v:.1e}' if isinstance(v, float) else f'{k} {v}'
                                 for k, v in r.items()), flush=True)
