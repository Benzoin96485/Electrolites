"""AC0 and NEVPTS against ORCA 7.0.0, on ORCA's own orbitals.

    python -m benchmarks.ac0                    # from the stored data
    python -m benchmarks.ac0 --collect DIR      # rebuild it from ORCA runs
    python -m benchmarks.ac0 --furan            # AC0D, published energies

DIR holds <case>-<method>/calc.inp, calc.out and calc.json (orca_2json).
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, mcscf, scf

from electrolites import ac0

DATA = Path(__file__).with_name('data') / 'ac0_orca7.json'
WATER = 'O 0 0 0; H .05 .76 .60; H 0 -.81 .56'
CH2 = 'C 0 0 0; H 0 .99 .4; H 0 -.99 .4'
N2 = 'N 0 0 0; N 0 0 1.3'
# atoms, basis, 2S of the molecule, (electrons, orbitals), {2S: roots}
CASES = {
    'h2o_cas44': (WATER, '6-31g', 0, (4, 4), {0: 1}),
    'h2o_cas44_frozen': (WATER, '6-31g', 0, (4, 4), {0: 1}),
    'h2o_hf_orbitals': (WATER, '6-31g', 0, (4, 4), {0: 1}),
    'h2o_hf_orbitals_ri': (WATER, '6-31g', 0, (4, 4), {0: 1}),
    'h2o_triplet_cas22': (WATER, '6-31g', 2, (2, 2), {2: 1}),
    'h2o_triplet_cas44': (WATER, '6-31g', 2, (4, 4), {2: 1}),
    'h2o_singlet_triplet': (WATER, '6-31g', 0, (4, 4), {2: 1, 0: 1}),
    'h2o_three_roots': (WATER, '6-31g', 0, (4, 4), {0: 3}),
    'ch2_triplet_cas32': (CH2, '6-31g', 2, (2, 3), {2: 1}),
    'ch2_two_roots': (CH2, '6-31g', 2, (2, 3), {2: 2}),
    'n2_cas66': (N2, 'def2-svp', 0, (6, 6), {0: 1}),
    'n2_cas66_ri': (N2, 'def2-svp', 0, (6, 6), {0: 1}),
    'n2_cas66_ri_loose': (N2, 'def2-svp', 0, (6, 6), {0: 1}),
}
# ORCA keeps metric eigenvalues of 6.4e-7 (h2o_cas44) and drops 4.8e-7
# (h2o_hf_orbitals) in NEVPTS; ours keeps everything above 1e-8 by default
METRIC = 5e-7
AXES = {'': '', 'z': 'z', 'x': 'x', 'y': 'y', 'z2': 'z^2', 'xz': 'xz',
        'yz': 'yz', 'x2y2': 'x2-y2', 'xy': 'xy'}


def _molecule(name):
    atom, basis, spin = CASES[name][:3]
    return gto.M(atom=atom, basis=basis, spin=spin, verbose=0)


def _orbitals(mol, path):
    """ORCA's MO coefficients (s, p, d) in PySCF's AO order."""
    mos = json.loads(path.read_text())['Molecule']['MolecularOrbitals']
    orca = []
    for label in mos['OrbitalLabels']:
        atom, shell = label.split()
        n, kind, m = re.fullmatch(r'(\d+)([spd])(.*)', shell).groups()
        orca.append((int(re.match(r'\d+', atom)[0]), int(n), kind, AXES[m]))
    here = [(a, int(nl[:-1]) - 'spd'.index(nl[-1]), nl[-1], m)
            for a, _, nl, m in mol.ao_labels(None)]
    c = np.array([m['MOCoefficients'] for m in mos['MOs']]).T
    return c[[orca.index(x) for x in here]]


def _classes(path):
    text = path.read_text()
    out = []
    for block in text.split('AC0/NEVPTS Results')[-1].split(
            'Class V0_ijab')[1:]:
        block = 'Class V0_ijab' + block
        out.append({k: float(re.search(
            rf'Class {k}\s*:\s*dE =\s*(\S+)', block)[1])
            for k in ac0.NEVPT2_CLASSES})
    return out


def collect(root):
    cases = {}
    for name in CASES:
        row = {'orca': {}}
        for method in ('AC0', 'NEVPTS', 'FIC_NEVPT2'):
            out = root / f'{name}-{method}' / 'calc.out'
            if not out.exists():
                continue
            if 'ORCA TERMINATED NORMALLY' not in out.read_text():
                row['orca'][method] = 'stopped with an error'
                continue
            row['orca'][method] = _classes(out)
        mo = _orbitals(_molecule(name), root / f'{name}-AC0' / 'calc.json')
        row['mo_coeff'] = np.round(mo, 12).tolist()
        cases[name] = row
    DATA.write_text(json.dumps({'program': 'ORCA 7.0.0', 'cases': cases},
                               separators=(',', ':')) + '\n')


def reference(name, mo, spin, roots):
    """CASCI in the stored orbitals."""
    mol = _molecule(name)
    nelec, norb = CASES[name][3]
    mf = (scf.ROHF if mol.spin else scf.RHF)(mol)
    mc = mcscf.CASCI(mf, norb, ((nelec + spin) // 2, (nelec - spin) // 2))
    mc.fix_spin_(ss=spin / 2 * (spin / 2 + 1))
    mc.fcisolver.nroots = roots
    mc.fcisolver.conv_tol = 1e-12
    mc.kernel(np.asarray(mo))
    return mc


def compare(row, name=None, **kwargs):
    """Largest class difference per method and state."""
    if name is None:
        name = row['name']
    kw = {'metric_thresh': METRIC, 'occ_thresh': 1e-6, **kwargs}
    if name.endswith('_frozen'):
        kw['nfrozen'] = 1
    if '_ri' in name:
        kw.update(density_fit=True, auxbasis='def2-tzvp-ri')
    k = 0
    for spin, roots in CASES[name][4].items():
        mc = reference(name, row['mo_coeff'], spin, roots)
        for root in range(roots):
            for method in ('AC0', 'NEVPTS'):
                orca = row['orca'].get(method)
                r = ac0.analyze(mc, method, root=root, **kw)
                out = {'case': name, 'two_s': spin, 'root': root,
                       'method': method, 'classes': r['classes'],
                       'correlation': r['correlation'],
                       'omitted': len(r['omitted_excitations'])}
                if isinstance(orca, list):
                    d = {c: r['classes'][c] - orca[k][c] for c in orca[k]}
                    out['difference'] = d
                    out['orca'] = sum(orca[k].values())
                    out['max_difference'] = max(map(abs, d.values()))
                yield out
            k += 1


def cut_square_root(ap, am, unstable=None):
    """ERPA solved through (A+)^(1/2) without the negative eigenvalues of
    A+.  This is not a solution when A+ is indefinite; it reproduces what
    ORCA prints for a root with a lower root in the active space."""
    e, v = np.linalg.eigh(ap)
    v, e = v[:, e > 0], np.sqrt(e[e > 0])
    w2, c = np.linalg.eigh((v * e).T @ am @ (v * e))
    c, w = c[:, w2 > 0], np.sqrt(w2[w2 > 0])
    return w, (v / e) @ c * np.sqrt(w / 2), (v * e) @ c / np.sqrt(2 * w)


def excited_root_check(data):
    """Class differences of the third water root with that solver."""
    solver = ac0._solve_erpa
    ac0._solve_erpa = cut_square_root
    try:
        rows = list(compare(data['cases']['h2o_three_roots']))
    finally:
        ac0._solve_erpa = solver
    return [x for x in rows if x['root'] == 2 and x['method'] == 'AC0'][0]


# Experimental geometry (rounded), not the one of the articles
FURAN = '''O 0 0 1.1628; C 0 1.0947 .3482; C 0 -1.0947 .3482;
C 0 .7130 -.9620; C 0 -.7130 -.9620; H 0 2.0493 .8508; H 0 -2.0493 .8508;
H 0 1.3713 -1.8186; H 0 -1.3713 -1.8186'''
# Drwal, Pastorczak, Pernal 2021, Table I (TZVP): CASSCF, AC0, AC0D in eV
FURAN_PUBLISHED = {'2 1A1': (6.67, 7.26, 7.06), '1 1B2': (7.81, 7.45, 6.53),
                   '3 1A1': (9.96, 10.85, 9.34)}


def furan(nroots=8, basis='def2-tzvp'):
    """Singlets of furan, CAS(6,5), fitted integrals, frozen core."""
    from pyscf.data.nist import HARTREE2EV
    from pyscf.mcscf import avas
    mol = gto.M(atom=FURAN, basis=basis, verbose=0)
    mf = scf.RHF(mol).density_fit().run()
    norb, nelec, mo = avas.avas(mf, ['O 2px', 'C 2px'], canonicalize=True)
    mc = mcscf.CASSCF(mf, norb, nelec).density_fit()
    mc.fix_spin_(ss=0)
    mc = mc.state_average_([1 / nroots] * nroots)
    mc.conv_tol, mc.max_cycle_macro = 1e-9, 300
    mc.kernel(mo)
    runs = [ac0.spectrum(mc, 'AC0', nfrozen=5)] + [
        ac0.spectrum(mc, 'AC0D', nfrozen=5, assign=a)
        for a in ('order', 'overlap')]
    e = [runs[0]['reference_excitation']] + [x['excitation'] for x in runs]
    return {name: [float(x[k]) * HARTREE2EV for x in e]
            for k, name in enumerate(FURAN_PUBLISHED, 1)}


def load():
    data = json.loads(DATA.read_text())
    for name, row in data['cases'].items():
        row['name'] = name
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collect', type=Path)
    parser.add_argument('--furan', action='store_true')
    args = parser.parse_args()
    if args.furan:
        print('| State | CASSCF | AC0 | AC0D | AC0D, overlap | Published |\n'
              '|---|---|---|---|---|---|')
        for name, row in furan().items():
            print(f'| {name} | ' + ' | '.join(f'{x:.2f}' for x in row)
                  + f' | {FURAN_PUBLISHED[name]} |')
        return
    if args.collect:
        collect(args.collect)
    print('| Case | 2S | Root | Method | Correlation | ORCA | '
          'Largest class difference |\n|---|---|---|---|---|---|---|')
    data = load()
    for row in data['cases'].values():
        for x in compare(row):
            tail = (f"{x['orca']:.9f} | {x['max_difference']:.1e}"
                    if 'orca' in x else
                    f"{row['orca'].get(x['method'], 'not run')} | ")
            print(f"| {x['case']} | {x['two_s']} | {x['root']} | "
                  f"{x['method']} | {x['correlation']:.9f} | {tail} |")
    x = excited_root_check(data)
    print('\nThird water root, AC0, square root of A+ cut at zero: largest '
          f"class difference {x['max_difference']:.1e}")


if __name__ == '__main__':
    main()
