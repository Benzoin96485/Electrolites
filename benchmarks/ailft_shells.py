"""Compare two-shell and extended AILFT with stored ORCA 7.0.0 results.

    python benchmarks/ailft_shells.py [case ...]
    python benchmarks/ailft_shells.py --decks DIR      write the ORCA inputs
    python benchmarks/ailft_shells.py --extract DIR    read DIR/<case>/calc.{out,molden.input}

'exact' is the result of electrolites.ailft_shells. ORCA replaces F0 and F4
of the d shell (and F0 of the p shell in the first step) by values of a
single Slater function and fits the other parameters around them. 'replay'
applies these constraints, with every off-diagonal element counted once in
a basis of configuration state functions. See docs/M4_AILFT_SHELLS.md.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist
from pyscf.tools import molden

from electrolites import ailft
from electrolites import ailft_shells as shells

if __package__:
    from . import ailft as one_shell
else:
    import ailft as one_shell

DATA = Path(__file__).with_name('data') / 'ailft_shells_orca7.json'
CM = nist.HARTREE2WAVENUMBER
WATER = one_shell.CASES['NiW2'][0]
#: name: (atoms, shells, electrons, electrons in the second shell, orbitals to swap)
CASES = {
    'Ni_1s3d': ('Ni 0 0 0', '1s', 10, ((0, 8),)),
    'Ni_2p3d': ('Ni 0 0 0', '2p', 14, ((2, 6), (3, 7), (4, 8))),
    'Ni_2p3d_pt2': ('Ni 0 0 0', '2p', 14, ((2, 6), (3, 7), (4, 8))),
    'Ni_3p3d': ('Ni 0 0 0', '3p', 14, ()),
    'Ni_3d4s': ('Ni 0 0 0', '4s', 8, ()),
    'NiW2_2p3d_pt2': (WATER, '2p', 14, ((2, 16), (3, 17), (4, 18))),
}
#: ORCA order of the real harmonics in terms of PySCF's order
ORDER = {'s': [0], 'p': [2, 0, 1], 'd': one_shell.ORDER['d']}
BASIS = '%basis AuxC "AutoAux" end\n'


def lines(atoms):
    return '\n'.join(a.strip() for a in atoms.split(';')) + '\n*\n'


def decks():
    """{path: ORCA input}. Run the d-shell and extended CASSCF jobs first."""
    out, head = {}, '! def2-SVP VeryTightSCF NoFrozenCore'
    tight = '  trafostep exact\n  etol 1e-10\n'
    for name, atoms in (('Ni_3d', 'Ni 0 0 0'), ('NiW2_3d', WATER)):
        out[name] = (f'{head}\n{BASIS}%casscf nel 8\n  norb 5\n  mult 3,1\n  nroots 10,15\n'
                     f'  actorbs dOrbs\n{tight}  gtol 1e-7\nend\n* xyz 2 3\n' + lines(atoms))
    for name, (atoms, shell, n, swap) in CASES.items():
        case = '3d4s' if shell == '4s' else shell + '3d'
        rot = ''.join(f'{{{i},{j},90}}\n' for i, j in swap)
        out[name] = (
            f"{head} MORead NoIter{' SC-NEVPT2' if 'pt2' in name else ''}\n"
            f"%moinp \"../{name.split('_')[0]}_3d/calc.gbw\"\n{BASIS}"
            f'%scf rotate\n{rot}end end\n%casscf nel {n}\n  norb {8 if shell[1] == "p" else 6}\n'
            f'  mult 3,1\n  nroots 200,200\n  LFTCase {case}\n  trafostep exact\n'
            '  rel dosoc true end\nend\n* xyz 2 3\n' + lines(atoms))
    end = '* xyz 2 4\n' + lines('V 0 0 0')
    out['V_3d'] = (f'{head}\n{BASIS}%casscf nel 3\n  norb 5\n  mult 4,2\n  nroots 10,40\n'
                   f'  actorbs dOrbs\n{tight}  gtol 1e-7\nend\n' + end)
    out['V_ext'] = (f'{head} MORead\n%moinp "../V_3d/calc.gbw"\n%casscf nel 11\n  norb 9\n'
                    f'  mult 4,2\n  nroots 10,40\n{tight}  gtol 1e-6\nend\n' + end)
    # Exact transformations or NoFrozenCore stop orca_casscf in this step
    for name, mult, roots in (('V_es', '4,2', '10,40'), ('V_es_quartets', '4', '10')):
        out[name] = ('! def2-SVP AutoAux MORead\n%moinp "../V_ext/calc.gbw"\n%casscf\n'
                     '  actorbs LMOrbs\n  ailft AILFT_SkipOrbOpt true\n    NOrbInternal 4\n'
                     '    NOrbExternal 0\n    MinElectrons 3 end\n  norb 9\n  nel 11\n'
                     f'  mult {mult}\n  nroots {roots}\n  trafostep RI\nend\n' + end)
    return out


def orbitals(mol, path, columns):
    """ORCA orbitals in the AO basis of PySCF, S-orthonormalized."""
    other, _, c, *_ = molden.load(str(path))

    def keys(m):
        seen, out = {}, []
        for atom, _, nl, xyz in m.ao_labels(fmt=False):
            key = atom, nl.lstrip('0123456789'), xyz
            seen[key] = seen.get(key, -1) + 1
            out.append((*key, seen[key]))
        return out
    place = {k: i for i, k in enumerate(keys(other))}
    c = np.array(c)[[place[k] for k in keys(mol)]][:, columns]
    s = c.T @ mol.intor('int1e_ovlp') @ c
    print(f'{path.parent.name}: orthonormality {abs(s - np.eye(len(s))).max():.1e}')
    w, u = np.linalg.eigh(s)
    return (c @ (u/np.sqrt(w)) @ u.T).round(12)


def number(text, key):
    m = re.search(rf'^{key} *=\s*(\S+)', text, re.M)
    return float(m[1]) if m else None


def parameters(text):
    """V and the Slater-Condon parameters after a heading."""
    text = text.split('Reference energy')[0]
    v, rows = {}, text.split('V(0,0) fixed')[1].split('Slater-Condon')[0].splitlines()
    for row in rows:
        x = row.split()
        if x and '.' not in row and all(z.isdigit() for z in x):
            cols = list(map(int, x))
        elif x and x[0].isdigit():
            v.setdefault(int(x[0]), {}).update(zip(cols, map(float, x[1:])))
    n = len(v)
    out = {'V': [[v[i][j] for j in range(n)] for i in range(n)]}
    out.update((k, float(x)) for k, x in re.findall(r'^([FGR]\d[spd]+) +=\s+(\S+) a.u.', text,
                                                    re.M))
    return out


def extract(directory):
    out = {}
    for name in CASES:
        text = (directory/name/'calc.out').read_text()
        final = text.split('FINAL FITTING STEP')[1]
        d = {'casscf': parameters(final.split('MATRIX ELEMENTS (CASSCF)')[1])}
        if 'pt2' in name:
            d['nevpt2'] = parameters(final.split('MATRIX ELEMENTS (NEVPT2)')[1])
            x = [float(z) for z in re.findall(r'Correction : dE = *(\S+)', text)]
            d['shifts'] = {'1.0': x[:28], '0.0': x[28:]}
        d['integrals'] = [number(text, k) for k in ('F0_11', 'F0_12', 'F0_22')]
        d['zeta'] = {k: number(text, f'ZETA_{k.upper()}') for k in 'pd'}
        d['rms_cm'] = [float(x) for x in re.findall(
            r'Total RMS error g=.*?eV = +(\S+)', final)]
        if name.startswith('NiW2'):
            d['active'] = orbitals(molecule('Ni', WATER), directory/name/'calc.molden.input',
                                   slice(16, 24)).tolist()
        out[name] = d
    text = (directory/'V_es'/'calc.out').read_text()
    fits = [text.split(f'MATRIX ELEMENTS ({k})')[1] for k in ('CASSCF', 'Hermitian HEffective')]
    out['V_es'] = {k: {f: number(x, f) for f in ('F2dd', 'F4dd')} for k, x in
                   zip(('bare', 'effective'), fits)}
    text = (directory/'V_es_quartets'/'calc.out').read_text()
    mats = [matrix(text.split(k)[1]) for k in ('Truncated Hamiltonian:',
                                               'Partitioned and Bias Corrected Hamiltonian:')]
    out['V_es']['quartets'] = {k: np.linalg.eigvalsh(m).tolist() for k, m in
                               zip(('bare', 'effective'), mats)}
    out['V_es']['orbitals'] = orbitals(molecule('V'), directory/'V_es_quartets' /
                                       'calc.molden.input', slice(0, 14)).tolist()
    return out


def matrix(text, n=10):
    h = np.full((n, n), np.nan)
    for row in text.splitlines()[1:]:
        x = row.split()
        if x and '.' not in row:
            cols = list(map(int, x))
        elif x:
            h[int(x[0]), cols] = list(map(float, x[1:]))
        if not np.isnan(h).any():
            return (h + h.T)/2


def molecule(ion, atoms=None):
    return gto.M(atom=atoms or f'{ion} 0 0 0', basis='def2-svp', charge=2,
                 spin={'Ni': 2, 'V': 3}[ion], verbose=0)


def triangle_fit(h1, h2, nelec, labels, fixed, add=None):
    """Parameters from the lower triangles in the CSF basis."""
    layout = shells.layout(labels)
    ops, norb = shells.slater_operators(layout), shells._norb(layout)
    order = [s.start + i for s in layout for i in ORDER[s.label[1]]]
    tri = np.tril_indices(norb)
    names = [f'V[{p},{q}]' for p, q in zip(*tri)] + list(ops)
    units = []
    for p, q in zip(*tri):
        h = np.zeros((norb, norb))
        h[p, q] = h[q, p] = 1
        units.append((h, np.zeros((norb,)*4)))
    units += [(np.zeros((norb, norb)), t) for t in ops.values()]
    a, b = [], []
    for s in (1., 0.):
        ne = ailft._strings(norb, nelec, s)
        c = one_shell.csf_basis(norb, nelec, s, order)
        i = np.tril_indices(c.shape[1])
        h = ailft._matrix(h1, h2, norb, ne)
        if add:
            u = ailft._spin_basis(norb, ne)
            # The determinants of fci and of the unrestricted space agree in order
            h = h + u.T @ add[s] @ u
        a.append(np.array([(c.T @ ailft._matrix(*u, norb, ne) @ c)[i] for u in units]).T)
        b.append((c.T @ h @ c)[i])
    a, b = np.vstack(a), np.concatenate(b)
    x = np.array([fixed.get(k, np.nan) for k in names])
    free = np.isnan(x)
    x[free] = np.linalg.lstsq(a[:, free], b - a[:, ~free] @ x[~free], rcond=None)[0]
    v = np.zeros((norb, norb))
    v[tri] = v.T[tri] = x[:len(tri[0])]
    return v, dict(zip(ops, map(float, x[len(tri[0]):])))


def rotate(r, u):
    return u.T @ r.h1 @ u, np.einsum('pqrs,pi,qj,rk,sl->ijkl', r.h2, u, u, u, u, optimize=True)


def show(tag, v, f, ref, order):
    v, w = v[np.ix_(order, order)], np.array(ref['V'])
    print(f'  {tag:15s} max|dV| {abs(v - w).max():.1e} ',
          *(f'd{k} {x - ref[k]:+.1e}' for k, x in f.items()))


def two_shells(name, ref, cache):
    _, label, n, _ = CASES[name]
    ion = name.split('_')[0]
    if ion not in cache:
        mf, start = one_shell.reference('Ni2+' if ion == 'Ni' else ion)
        cache[ion] = mf, ailft.ailft(mf, 8, mo_coeff=start, conv_tol=1e-11)
    mf, one = cache[ion]
    mo, col, n2 = shells.add_shell(mf, one, label)
    pt2 = 'pt2' in name
    r = shells.two_shell(mf, mo, col, n2, soc='exact', average_shifts=False,
                         **(dict(pt2='sc-nevpt2', pt2_single_cutoff=1e-6) if pt2 else {}))
    assert n == n2
    f, labels = r.casci, tuple(col)
    layout = f.shells
    print(f'{name}: exact energy rms {f.energy_rms*CM:.1f} cm-1')
    print('  exact', {k: round(x, 6) for k, x in f.slater.items()},
          {k: round(x*CM, 2) for k, x in r.zeta.items()})
    print('  levels cm-1', {k: ((x - x[0])*CM).round(1).tolist() for k, x in f.levels.items()})
    if pt2:
        q = r.nevpt2
        print('  nevpt2', {k: round(x, 6) for k, x in q.slater.items()},
              f'energy rms {q.energy_rms*CM:.0f} cm-1')
    if ref is None:
        return
    a, b = (s.label[1] for s in layout)
    print('  F0 of the integrals minus ORCA', *(f'{f.integrals[k] - x:+.1e}' for k, x in zip(
        (f'F0{a}{a}', f'F0{a}{b}', f'F0{b}{b}'), ref['integrals'])), ' zeta minus ORCA',
        *(f"{x*CM - ref['zeta'][k[1]]:+.2f}" for k, x in r.zeta.items()),
        f" energy rms of ORCA {ref['rms_cm']} cm-1")
    order = [s.start + i for s in layout for i in ORDER[s.label[1]]]
    u = np.eye(len(order))
    if 'active' in ref:
        x = r.active.T @ mf.mol.intor('int1e_ovlp') @ np.array(ref['active'])
        x = x[:, np.argsort(order)]
        p, sv, q = np.linalg.svd(x)
        print(f'  same space to {abs(sv - 1).max():.1e}, rotation {abs(x - u).max():.1e}')
        u = p @ q
    h1, h2 = rotate(r, u)
    first = f'V[{order[0]},{order[0]}]'
    for level in ('casscf', 'nevpt2')[:1 + pt2]:
        y = ref[level]
        fixed = {k: y[k] for k in ('F2pp', 'F0dd', 'F2dd', 'F4dd') if k in y}
        fixed[first] = y['V'][0][0]
        shifts = r.shifts
        if level == 'nevpt2':
            d = {s: x - ref['shifts'][str(s)] for s, x in shifts.items()}
            print('  shifts minus ORCA, largest', *(f'S={s:.0f} {abs(x).max():.1e}, below 1e-5: '
                                                    f'{(abs(x) < 1e-5).sum()} of {len(x)};'
                                                    for s, x in d.items()))
            if 'active' in ref:         # no degenerate roots: use those of ORCA
                shifts = {s: np.array(ref['shifts'][str(s)]) for s in shifts}
            # The correction of the lowest root is a common shift in ORCA
            first_root = min(f.energies, key=lambda s: f.energies[s][0])
            shifts = {s: x - shifts[first_root][0] for s, x in shifts.items()}
        add = None
        if level == 'nevpt2':
            add = {}
            full = shells._limits(layout, None)[0]
            for s, d in shifts.items():
                sp = shells._space(full, n, s)
                t = shells.cas_xray._spin_basis(sp, s)
                c = t @ np.linalg.eigh(t.T @ (t.T @ shells._operator(sp, h1, h2)).T)[1]
                z = np.zeros((sp.ndet,)*2)
                i = sp.fci_address()
                z[np.ix_(i, i)] = (c*d) @ c.T
                add[s] = z
        show(f'{level} replay', *triangle_fit(h1, h2, n, labels, fixed, add), y, order)


def extended(ref):
    mol = molecule('V')
    mf = scf.ROHF(mol).run(conv_tol=1e-12)
    one = ailft.ailft(mf, 3)
    if ref is None:
        raise SystemExit('the extended case needs the stored orbitals')
    mo = np.array(ref['orbitals'])
    print('V_es: 3s3p3d space, B and C in cm-1')

    def bc(f2, f4):
        r = ailft.racah({0: 0., 2: f2, 4: f4})
        return f"B {r['B']*CM:.1f} C {r['C']*CM:.1f}"
    out = {}
    for method in ('van-vleck', 'partition'):
        r = out[method] = shells.esailft(mf, one, mo, 9, internal=4, method=method)
        f = r.field
        if method == 'van-vleck':
            print('  minimal CASSCF ', bc(*[one.casscf.slater[k] for k in (2, 4)]))
            print('  bare           ', bc(r.bare.slater['F2dd'], r.bare.slater['F4dd']),
                  ' ORCA', bc(*ref['bare'].values()))
        print(f'  {method:15s}', bc(f.slater['F2dd'], f.slater['F4dd']),
              f'energy rms {f.energy_rms*CM:.0f}, splitting of V '
              f"{np.ptp(f.levels['3d'])*CM:.4f}, outer weight {max(map(max, r.outer_weight.values())):.3f}")
    print('  ORCA           ', bc(*ref['effective'].values()))
    # Quartets: every method against the exact energies of the extended space
    outer = shells._Outer(r.h1, r.h2, 4, 9, 5, (3, 0))
    ha, hb = (np.array(x) for x in zip(*(outer.couple(c) for c in np.eye(10))))
    e, u = np.linalg.eigh(ha)
    x = np.array([outer.solve(b, e[0]) for b in hb])
    w, s2 = hb @ x.T, np.sum((u.T @ x)**2, 1)
    d = np.where(outer.mask, outer.diag - e[0], np.inf)
    solver = shells.fci.addons.fix_spin_(shells.fci.direct_spin1.FCI(), ss=3.75)
    exact = solver.kernel(r.h1, r.h2, 9, (7, 4), nroots=10, tol=1e-11)[0]
    levels = {
        'exact extended space': exact,
        'bare': e,
        'van-vleck': np.linalg.eigvalsh(out['van-vleck'].hamiltonians[1.5]),
        'partition': np.linalg.eigvalsh(out['partition'].hamiltonians[1.5]),
        'no bias correction': np.linalg.eigvalsh(ha - w),
        'opposite sign': np.linalg.eigvalsh(ha - w + (u*((e - e[0])*s2)) @ u.T),
        'diagonal H_BB, determinants, no bias': np.linalg.eigvalsh(ha - (hb/d) @ hb.T),
        'ORCA bare': np.array(ref['quartets']['bare']),
        'ORCA': np.array(ref['quartets']['effective'])}
    print('  quartets: E(4P)-E(4F), spread of 4F, in cm-1')
    for k, e in levels.items():
        e = np.sort(e)
        print(f'    {k:38s} {(e[7:10].mean() - e[:7].mean())*CM:9.1f} {np.ptp(e[:7])*CM:8.2f}')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cases', nargs='*')
    p.add_argument('--decks', type=Path)
    p.add_argument('--extract', type=Path)
    a = p.parse_args()
    if a.decks:
        for name, text in decks().items():
            (a.decks/name).mkdir(parents=True, exist_ok=True)
            (a.decks/name/'calc.inp').write_text(text)
        return
    if a.extract:
        DATA.write_text(json.dumps(extract(a.extract), separators=(',', ':')) + '\n')
        return
    data, cache = json.loads(DATA.read_text()) if DATA.exists() else {}, {}
    for name in a.cases or [*CASES, 'V_es']:
        if name == 'V_es':
            extended(data.get(name))
        else:
            two_shells(name, data.get(name), cache)


if __name__ == '__main__':
    main()
