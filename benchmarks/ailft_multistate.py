"""Compare multistate AILFT with stored ORCA 7.0.0 results.

    python benchmarks/ailft_multistate.py [case ...]
    python benchmarks/ailft_multistate.py --rotations 3 Ni2+   invariance only
    python benchmarks/ailft_multistate.py --decks DIR          write the ORCA inputs
    python benchmarks/ailft_multistate.py --extract DIR        read DIR/<case>_<model>/

See docs/M4_AILFT_MULTISTATE.md. 'module' is the fit of this package. 'replay'
uses the same effective Hamiltonian in the active orbitals of ORCA and counts
each off-diagonal element once in a basis of configuration state functions,
as in benchmarks/ailft.py.
"""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
from pyscf import fci

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import ailft as base  # noqa: E402
from electrolites import ailft, ailft_multistate as am  # noqa: E402

DATA = Path(__file__).with_name('data') / 'ailft_multistate_orca7.json'
CM = base.CM
T = .99131
base.CASES['CrF4'] = (f'Cr 0 0 0; F {T} {T} {T}; F {T} -{T} -{T}; F -{T} {T} -{T}; '
                      f'F -{T} -{T} {T}', 0, 2, 2, 'd', 'def2-svp')
CASES = ('Ni2+', 'VF3', 'CrF4')
BLOCKS = {'qd': '  PTMethod SC_NEVPT2\n  PTSettings\n    QDType QD_VanVleck\n'
                '    PrintLevel 4\n  end\n',
          'dcd': '  DCDCAS true\n  CorrOrder 1\n'}
#: key: (ORCA run, title of its AILFT section, model, options, use the couplings)
LEVELS = {'sc': ('qd', 'NEVPT2', 'qd-nevpt2', {}, False),
          'qd-sc': ('qd', 'Hermitian QD-NEVPT2', 'qd-nevpt2', {}, True),
          'dcd0': ('dcd', 'Order 0 bias-corrected DCD-CAS(2)', 'dcd-cas2', {'order': 0}, True),
          'dcd1': ('dcd', 'Order 1 bias-corrected DCD-CAS(2)', 'dcd-cas2', {'order': 1}, True)}


def decks(root, names):
    for name in names:
        text = base.deck(name).replace(' SC-NEVPT2', '')
        for run, block in BLOCKS.items():
            path = root/f'{name}_{run}'
            path.mkdir(parents=True, exist_ok=True)
            (path/'calc.inp').write_text(text.replace('  rel dosoc', block + '  rel dosoc'))


def extract(name, root):
    shell, norb = CASES_SHELL[name], 5
    out = {}
    for key, (run, title, *_) in LEVELS.items():
        path = root/f'{name}_{run}'
        text = (path/'calc.out').read_text()
        if 'ORCA TERMINATED NORMALLY' not in text:
            print(f'{name} {run}: no complete ORCA run')
            continue
        out.setdefault('energy', float(re.search(r'Final CASSCF energy +: +(\S+)', text)[1]))
        out.setdefault('active', base.orca_active(
            name, path/'calc.molden.input').round(10).tolist())
        part = text.split(f'AILFT MATRIX ELEMENTS ({title})')[1].split('AILFT MATRIX ELEMENTS')[0]
        rows = [x.split()[1:] for x in part.split('Orbital')[1].splitlines()[1:norb+1]]
        v = np.zeros((norb, norb))
        v[np.ix_(base.ORDER[shell], base.ORDER[shell])] = np.array(rows, float)
        out[key] = {'V': v.tolist()} | {
            f'F{k}': float(re.search(rf'^F{k}dd +=\s+(\S+) a.u.', part, re.M)[1]) for k in (2, 4)}
        out[key]['rms_cm'] = float(re.search(r'Total RMS error g=.*?eV = +(\S+)', part)[1])
        if key == 'qd-sc':
            table = text.split('QD-NEVPT2 TOTAL ENERGIES')[1].split('TRANSITION')[0]
            e = re.findall(r'^ +\d+: +\d+ +(\d+) +(-\S+)', table, re.M)
            out[key]['energies'] = {str((int(m) - 1)/2): [
                float(y) for x, y in e if x == m] for m in dict(e)}
    return out


CASES_SHELL = {name: base.CASES[name][4] for name in CASES}


def rotated(h, u, n, s):
    """The operator h over the spin functions of the orbitals times u."""
    ne = ailft._strings(5, n, s)
    b = ailft._spin_basis(5, ne)
    shape = [ailft.comb(5, k) for k in ne]
    t = np.array([fci.addons.transform_ci_for_orbital_rotation(
        x.reshape(shape), 5, ne, u).ravel() for x in b.T]).T
    t = b.T @ t
    return t @ h @ t.T


def line(tag, lf):
    print(f'  {tag:12s}', 'cm-1', {k: round(lf.racah[k]*CM, 2) for k in 'BC'}, 'levels',
          ((lf.orbital_energies - lf.orbital_energies[0])*CM).round(1),
          f'energy rms {lf.energy_rms*CM:.1f}')


def reference(name):
    mf, mo = base.reference(name)
    n = base.CASES[name][3]
    return mf, n, ailft.ailft(mf, n, mo_coeff=mo, conv_tol=1e-10, conv_tol_grad=1e-6)


def compare(name, ref):
    mf, n, r = reference(name)
    print(f'{name}: E(average) {r.e_average:.9f}'
          + (f", minus ORCA {r.e_average-ref['energy']:.1e}" if ref else ''))
    line('casscf', r.casscf)
    done = {}
    u = None
    if ref:
        x, _, y = np.linalg.svd(r.active.T @ mf.mol.intor('int1e_ovlp') @ np.array(ref['active']))
        u = x @ y
    for key, (_, _, model, options, coupled) in LEVELS.items():
        tag = model, options.get('order')
        if tag not in done:
            done[tag] = am.multistate(mf, r, model=model, **options)
        q = done[tag]
        lf = q.fit if coupled else q.diagonal
        print(f'  {key}: degenerate levels split by {q.splitting*CM:.3f} cm-1')
        line(key, lf)
        if not ref or key not in ref:
            continue
        ham = q.hamiltonian if coupled else {
            s: am.to_spin_functions(np.diag(np.diag(h)) - r.ecore*np.eye(len(h)), q.vectors[s])
            for s, h in q.heff.items()}
        back = {s: rotated(h, u, n, s) for s, h in ham.items()}
        assert all(np.allclose(np.linalg.eigvalsh(back[s]), np.linalg.eigvalsh(ham[s]),
                               atol=1e-9, rtol=0) for s in ham)
        base.show(f'{key} module', lf.v, lf.slater, lf.energy_rms*CM, ref[key])
        base.show(f'{key} replay', *base.triangle_fit(back, n, lf.slater[0], 'd'), ref[key])
        if 'energies' in ref[key]:
            d = max(abs(q.energies[s] - ref[key]['energies'][str(s)]).max() for s in q.energies)
            print(f'  largest difference of the total energies {d:.1e} Eh')


def rotations(name, count):
    """Spread of the results under rotations inside degenerate CASCI levels."""
    mf, n, r = reference(name)
    rng = np.random.default_rng(1)
    print(name, 'largest change under', count, 'random rotations of degenerate roots')
    for model, options in (('qd-nevpt2', {'contraction': 'sc'}),
                           ('qd-nevpt2', {'contraction': 'fic'}), ('dcd-cas2', {})):
        a = am.multistate(mf, r, model=model, **options)
        runs = [a]
        for _ in range(count):
            c = am.rotate_degenerate(a.vectors, a.e_cas, rng)
            c = {s: ailft._spin_basis(5, ailft._strings(5, n, s)) @ x for s, x in c.items()}
            runs.append(am.multistate(mf, r, model=model, roots=c, **options))
        for tag in ('diagonal', 'fit'):
            fits = [getattr(q, tag) for q in runs]
            if fits[0] is None:
                continue
            level = [(f.orbital_energies - f.orbital_energies.mean())*CM for f in fits]
            print(f"  {model} {options} {tag:8s}", *(
                f'{k} {np.ptp([f.racah[k] for f in fits])*CM:.2f}' for k in 'BC'),
                f'levels {np.ptp(level, axis=0).max():.2f} cm-1')
        h = max(abs(q.hamiltonian[s] - a.hamiltonian[s]).max() for q in runs for s in a.hamiltonian)
        print(f'    matrix {h:.1e} Eh, splitting of degenerate levels',
              [round(q.splitting*CM, 3) for q in runs], 'cm-1')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cases', nargs='*')
    p.add_argument('--rotations', type=int)
    p.add_argument('--decks', type=Path)
    p.add_argument('--extract', type=Path)
    a = p.parse_args()
    names = a.cases or CASES
    data = json.loads(DATA.read_text()) if DATA.exists() else {}
    if a.decks:
        return decks(a.decks, names)
    if a.extract:
        data |= {name: extract(name, a.extract) for name in names}
        DATA.write_text(json.dumps(data, separators=(',', ':')) + '\n')
        return
    for name in names:
        if a.rotations:
            rotations(name, a.rotations)
        else:
            compare(name, data.get(name))


if __name__ == '__main__':
    main()
