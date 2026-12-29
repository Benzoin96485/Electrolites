"""Compare AILFT with stored ORCA 7.0.0 results. See docs/M4_AILFT.md.

    python benchmarks/ailft.py [case ...] [--no-pt2]
    python benchmarks/ailft.py --decks DIR       write the ORCA inputs
    python benchmarks/ailft.py --extract DIR     read DIR/<case>/calc.{out,molden.input}

Two comparisons are printed. 'module' is the result of electrolites.ailft.
'replay' uses the same integrals and SC-NEVPT2 energies, but the active
orbitals of ORCA, and counts each off-diagonal element of the Hamiltonian
once in a basis of configuration state functions. This reproduces ORCA.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist

from electrolites import ailft
from electrolites.isc.active import avas

DATA = Path(__file__).with_name('data') / 'ailft_orca7.json'
CM = nist.HARTREE2WAVENUMBER
#: name: (atoms in angstrom, charge, 2S of the reference, electrons, shell, basis)
CASES = {
    'Ni2+': ('Ni 0 0 0', 2, 2, 8, 'd', 'def2-svp'),
    'NiW2': ('Ni 0 0 0; O 1.95 .10 .05; H 2.50 .87 .15; H 2.55 -.65 .10; '
             'O -.20 1.98 .12; H .30 2.60 .70; H -.85 2.50 -.35', 2, 2, 8, 'd', 'def2-svp'),
    'VF3': ('V 0 0 0; F 1.75 .05 .10; F -.90 1.52 .05; F -.85 -1.50 -.12',
            0, 2, 2, 'd', 'def2-svp'),
    'CrF6': ('Cr 0 0 0; F 1.93 .03 0; F -1.90 0 .06; F .02 1.95 0; F 0 -1.92 .04; '
             'F .05 0 1.99; F 0 .04 -1.97', -3, 3, 3, 'd', 'def2-svp'),
    'Pr3+': ('Pr 0 0 0', 3, 2, 2, 'f', {'Pr': 'sarcdkh'}),
    'PrF2+': ('Pr 0 0 0; F 2.05 .10 0; F -.60 1.98 .20', 1, 2, 2, 'f',
              {'Pr': 'sarcdkh', 'F': 'def2-svp'}),
}
#: ORCA order of the real harmonics in terms of PySCF's order
ORDER = {'d': [2, 3, 1, 4, 0], 'f': [3, 4, 2, 5, 1, 6, 0]}


def deck(name, guess=False):
    """ORCA input. guess: the closed-shell f0 ion that precedes an f^n run."""
    atoms, charge, spin, n, shell, basis = CASES[name]
    norb = 2*'spdf'.index(shell) + 1
    spins = ailft.multiplicities(norb, n)
    dims = [ailft._dimension(norb, ailft._strings(norb, n, s)) for s in spins]
    extra = ''
    if shell == 'f':
        extra = '  newgto Pr\n'
        for ell, *rows in gto.basis.load('sarcdkh', 'Pr'):
            for j in range(1, len(rows[0])):
                prim = [(r[0], r[j]) for r in rows if r[j]]
                extra += f"  {'SPDF'[ell]} {len(prim)}\n" + ''.join(
                    f'    {i+1} {e:.10f} {c:.10f}\n' for i, (e, c) in enumerate(prim))
        extra += '  end\n  delECP Pr\n'
    xyz = '\n'.join(a.strip() for a in atoms.split(';')) + '\n*\n'
    if guess:
        return (f'! RHF def2-SVP VeryTightSCF\n%maxcore 3000\n%basis\n{extra}end\n'
                f'* xyz {charge+n} 1\n' + xyz)
    more = ' SC-NEVPT2' if shell == 'd' else ' MORead\n%moinp "guess.gbw"'
    return (f'! def2-SVP VeryTightSCF NoFrozenCore{more}\n'
            f'%maxcore 3000\n%basis\n  AuxC "AutoAux"\n{extra}end\n%casscf\n'
            f"  nel {n}\n  norb {norb}\n  mult {','.join(str(round(2*s+1)) for s in spins)}\n"
            f"  nroots {','.join(map(str, dims))}\n  actorbs {shell}Orbs\n  trafostep exact\n"
            f'  etol 1e-10\n  gtol 1e-7\n  maxiter 150\n  rel dosoc true end\nend\n'
            f'* xyz {charge} {spin+1}\n' + xyz)


def molecule(name):
    atoms, charge, spin, _, _, basis = CASES[name]
    return gto.M(atom=atoms, charge=charge, spin=spin, basis=basis, verbose=0)


def orca_active(name, path):
    """ORCA's active orbitals in the AO basis of PySCF."""
    from pyscf.tools import molden
    mol, (_, _, _, _, shell, _) = molecule(name), CASES[name]
    other, _, c, *_ = molden.load(str(path))
    c = np.array(c)
    for i, lab in enumerate(other.ao_labels(fmt=False)):
        if lab[2].endswith(('f+3', 'f-3')):
            c[i] *= -1
    norb = 2*'spdf'.index(shell) + 1
    ncore = (mol.nelectron - CASES[name][3])//2
    c = c[:, ncore:ncore+norb]
    # The loader changes the contractions. The coefficients refer to the basis
    # of the same name: match the k-th function of each atom, l and m.
    def keys(m):
        seen, out = {}, []
        for atom, _, nl, xyz in m.ao_labels(fmt=False):
            key = atom, nl.lstrip('0123456789'), xyz
            seen[key] = seen.get(key, -1) + 1
            out.append((*key, seen[key]))
        return out
    place = {k: i for i, k in enumerate(keys(other))}
    c = c[[place[k] for k in keys(mol)]]
    s = c.T @ mol.intor('int1e_ovlp') @ c
    print(name, f'orthonormality of the imported orbitals {abs(s-np.eye(norb)).max():.1e}')
    w, u = np.linalg.eigh(s)
    return (c @ (u/np.sqrt(w)) @ u.T)[:, np.argsort(ORDER[shell])]


def extract(name, directory):
    text = (directory/'calc.out').read_text()
    shell, n = CASES[name][4], CASES[name][3]
    norb = 2*'spdf'.index(shell) + 1
    out = {'energy': float(re.search(r'Final CASSCF energy +: +(\S+)', text)[1])}
    out['F0'] = float(re.search(r'^F0 +=\s+(\S+) a.u.', text, re.M)[1])
    out['zeta'] = float(re.search(r'ZETA_\w = *(\S+)', text)[1])
    for level in ('CASSCF', 'NEVPT2'):
        part = text.split(f'AILFT MATRIX ELEMENTS ({level})')
        if len(part) < 2:
            continue
        part = part[1].split('SPIN ORBIT COUPLING (based')[0].split('AILFT MATRIX ELEMENTS')[0]
        rows = [x.split()[1:] for x in part.split('Orbital')[1].splitlines()[1:norb+1]]
        v = np.zeros((norb, norb))
        v[np.ix_(ORDER[shell], ORDER[shell])] = np.array(rows, float)
        d = {'V': v.tolist()}
        for k in (2, 4, 6)[:3 if shell == 'f' else 2]:
            d[f'F{k}'] = float(re.search(rf'^F{k}{shell*2} +=\s+(\S+) a.u.', part, re.M)[1])
        d['rms_cm'] = float(re.search(r'Total RMS error g=.*?eV = +(\S+)', part)[1])
        out[level.lower()] = d
    if 'NEVPT2 Results' in text:
        out['shifts'] = {}
        for s in ailft.multiplicities(norb, n):
            dim = ailft._dimension(norb, ailft._strings(norb, n, s))
            out['shifts'][str(s)] = [float(re.search(
                r'Correction : dE = *(\S+)',
                text.split(f' MULT {round(2*s+1)}, ROOT {i} ')[-1])[1]) for i in range(dim)]
    out['active'] = orca_active(name, directory/'calc.molden.input').round(10).tolist()
    return out


def csf_basis(norb, n, s, order):
    """Genealogical spin functions for each occupation, orbitals in order.

    Occupation numbers separate the configurations. Inside each, exchange
    among the first k orbitals is diagonal in the total spin of these
    orbitals, and pair hopping leaves the configuration.
    """
    ne = ailft._strings(norb, n, s)
    weight = np.diag(3.**np.argsort(order))
    zero2 = np.zeros((norb,)*4)
    w, c = np.linalg.eigh(ailft._matrix(weight, zero2, norb, ne))
    chain = np.zeros((len(w),)*2)
    for k in range(2, norb):
        x = np.zeros((norb,)*4)
        for i, p in enumerate(order[:k]):
            for q in order[:i]:
                x[p, q, p, q] = x[p, q, q, p] = x[q, p, p, q] = x[q, p, q, p] = 1
        chain += (.7 + .1*k**2) * ailft._matrix(np.zeros((norb, norb)), x, norb, ne)
    for value in np.unique(w.round(6)):
        i = np.flatnonzero(abs(w - value) < 1e-5)
        _, u = np.linalg.eigh(c[:, i].T @ chain @ c[:, i])
        c[:, i] = c[:, i] @ u
    return c


def triangle_fit(ham, n, f0, shell):
    """V and F^k from the lower triangle of {S: H} in the CSF basis."""
    norb = 2*'spdf'.index(shell) + 1
    tensors, tri = ailft.slater_tensors(norb//2), np.tril_indices(norb)
    ks = [k for k in tensors if k]
    units = []
    for p, q in zip(*tri):
        h = np.zeros((norb, norb))
        h[p, q] = h[q, p] = 1
        units.append((h, 0*tensors[0]))
    units += [(np.zeros((norb, norb)), tensors[k]) for k in ks]
    a, b, models = [], [], []
    for s, h in ham.items():
        c = csf_basis(norb, n, s, ORDER[shell])
        ne = ailft._strings(norb, n, s)
        i = np.tril_indices(len(h))
        mats = [c.T @ ailft._matrix(*u, norb, ne) @ c for u in units]
        a.append(np.array([m[i] for m in mats]).T)
        b.append((c.T @ (h - f0*n*(n-1)/2*np.eye(len(h))) @ c)[i])
        models.append(mats)
    x = np.linalg.lstsq(np.vstack(a), np.concatenate(b), rcond=None)[0]
    e = [np.linalg.eigvalsh(h) for h in ham.values()]
    m = [np.linalg.eigvalsh(np.tensordot(x, np.array(mats), 1)) for mats in models]
    e, m = np.concatenate(e), np.concatenate(m)
    d = (e - e.min()) - (m - m.min())
    v = np.zeros((norb, norb))
    v[tri] = v.T[tri] = x[:len(tri[0])]
    return v, dict(zip(ks, x[len(tri[0]):])), np.linalg.norm(d)/np.sqrt(len(d)-1)*CM


def show(tag, v, f, rms, ref):
    dv = v - np.array(ref['V'])
    shift = np.trace(dv)/len(dv)
    dv -= shift*np.eye(len(dv))
    e, r = np.linalg.eigvalsh(v), np.linalg.eigvalsh(ref['V'])
    print(f'  {tag:15s} trace shift {shift:.6f}, then max|dV| {abs(dv).max():.1e} Eh  max|d(levels)| '
          f'{abs((e-e[0])-(r-r[0])).max()*CM:.2f} cm-1 ',
          *(f"dF{k} {f[k]-ref[f'F{k}']:+.1e}" for k in f if k),
          f" rms {rms:.1f} (ORCA {ref['rms_cm']}) cm-1")


def reference(name):
    """Reference and starting orbitals (None for a converged ROHF guess)."""
    mol, (_, charge, _, n, shell, _) = molecule(name), CASES[name]
    if shell == 'd' and name != 'Ni2+':
        return scf.ROHF(mol).newton().run(conv_tol=1e-11, max_cycle=200), None
    # Newton ROHF on free Ni2+ sometimes puts an open shell outside the
    # 3d subspace. Select virtual d or f orbitals of a closed-shell ion
    # and optimize all orbitals with the intended electron count.
    bare = mol.copy()
    bare.charge, bare.spin = charge + n, 0
    bare.build(False, False)
    mf = scf.RHF(bare).newton().run(conv_tol=1e-9, max_cycle=200)
    if not mf.converged:
        raise RuntimeError(f'closed-shell SCF for {name}')
    label, norb, basis = ('0 Ni 3d', 5, 'minao') if shell == 'd' else ('0 Pr 4f', 7, 'ano')
    mo = avas(bare, mf.mo_coeff, mf.mo_occ, [label], n_occ=0, n_vir=norb, minao=basis)['mo']
    return scf.ROHF(mol), mo


def compare(name, ref=None, pt2=True):
    _, _, _, n, shell, _ = CASES[name]
    mol = molecule(name)
    mf, mo = reference(name)
    pt2 = pt2 and 'nevpt2' in (ref or {})
    r = ailft.ailft(mf, n, shell=shell, mo_coeff=mo, soc='exact',
                    conv_tol=1e-10 if shell == 'd' else 1e-9,
                    conv_tol_grad=1e-4 if name == 'PrF2+' else 1e-5,
                    pt2='sc-nevpt2' if pt2 else None,
                    pt2_single_cutoff=1e-6 if pt2 else None)
    lf = r.casscf
    print(f'{name}: E(average) {r.e_average:.9f}')
    print('  hartree', {k: round(v, 7) for k, v in lf.slater.items()},
          'cm-1', {k: round(v*CM, 2) for k, v in lf.racah.items()},
          f'zeta {r.zeta*CM:.2f} rms {r.zeta_rms*CM:.2f}, '
          f'energy rms {lf.energy_rms*CM:.1f}')
    print('  levels cm-1', ((lf.orbital_energies - lf.orbital_energies[0])*CM).round(1),
          'metal overlap', r.metal_overlap.round(3))
    if ref is None:
        return
    print(f"  minus ORCA: E {r.e_average-ref['energy']:.1e} Eh, "
          f"zeta {r.zeta*CM-ref['zeta']:.2f} cm-1")
    norb, f0 = len(lf.v), lf.slater[0]
    u = r.active.T @ mol.intor('int1e_ovlp') @ np.array(ref['active'])
    print(f"  F0 minus ORCA {f0-ref['F0']:.1e}, same active space to "
          f'{abs(np.linalg.svd(u)[1]-1).max():.1e}, rotation {abs(u-np.eye(norb)).max():.1e}')
    a, _, b = np.linalg.svd(u)
    u = a @ b
    h1 = u.T @ r.h1 @ u
    h2 = np.einsum('pqrs,pi,qj,rk,sl->ijkl', r.h2, u, u, u, u, optimize=True)
    ham = {s: ailft._matrix(h1, h2, norb, ailft._strings(norb, n, s)) for s in lf.energies}
    show('casscf module', lf.v, lf.slater, lf.energy_rms*CM, ref['casscf'])
    show('casscf replay', *triangle_fit(ham, n, f0, shell), ref['casscf'])
    if pt2:
        d = max(abs(r.shifts[s] - ref['shifts'][str(float(s))]).max() for s in ham)
        print(f'  largest SC-NEVPT2 shift difference {d:.1e} Eh')
        for s, h in ham.items():
            c = np.linalg.eigh(h)[1]
            ham[s] = h + (c*r.shifts[s]) @ c.T
        lf = r.nevpt2
        first = min(ham, key=lambda x: r.casscf.energies[x][0])
        print(f'  correction of the lowest root / n {r.shifts[first][0]/n:.6f} Eh')
        print('  hartree', {k: round(v, 7) for k, v in lf.slater.items() if k},
              'cm-1', {k: round(v*CM, 2) for k, v in lf.racah.items() if k in 'BC'},
              'levels', ((lf.orbital_energies - lf.orbital_energies[0])*CM).round(1))
        show('nevpt2 module', lf.v, lf.slater, lf.energy_rms*CM, ref['nevpt2'])
        show('nevpt2 replay', *triangle_fit(ham, n, f0, shell), ref['nevpt2'])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cases', nargs='*')
    p.add_argument('--no-pt2', action='store_true')
    p.add_argument('--decks', type=Path)
    p.add_argument('--extract', type=Path)
    a = p.parse_args()
    if a.decks:
        for name in a.cases or CASES:
            (a.decks/name).mkdir(parents=True, exist_ok=True)
            (a.decks/name/'calc.inp').write_text(deck(name))
            if CASES[name][4] == 'f':
                (a.decks/name/'guess.inp').write_text(deck(name, guess=True))
        return
    data = json.loads(DATA.read_text()) if DATA.exists() else {}
    if a.extract:
        for name in a.cases or CASES:
            data[name] = extract(name, a.extract/name)
        DATA.write_text(json.dumps(data, separators=(',', ':')) + '\n')
        return
    for name in a.cases or CASES:
        compare(name, data.get(name), not a.no_pt2)


if __name__ == '__main__':
    main()
