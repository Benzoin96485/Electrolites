"""Selected CI against FCI, ORCA 7.0.0 ICE-CI data and larger active spaces.

    python benchmarks/selected_ci.py water | n2 | casscf | acene [rings] | gpu
    python benchmarks/selected_ci.py inputs DIR      # write the ORCA decks
    python benchmarks/selected_ci.py extract DIR     # read finished ORCA jobs
"""
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
from pyscf import fci, gto, lib, mcscf, scf

from electrolites.selected_ci import SelectedCI, extrapolate, pt2

DATA = Path(__file__).with_name('data')/'selected_ci_orca7.json'
WATER = 'O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587'
THRESHOLDS = ('1e-2', '1e-3', '1e-4', '1e-5', '1e-6', 'tight')


def _deck(line, block, atom, mult=1):
    xyz = '\n'.join(x.strip() for x in atom.split(';'))
    return f'! {line} ExtremeSCF NoFrozenCore\n%maxcore 8000\n{block}\n* xyz 0 {mult}\n{xyz}\n*\n'


def _ice(nel, norb, kind, tgen, nroots=1, mult=1):
    tgen = '1e-10' if tgen == 'tight' else tgen
    return (f'%ice\n nel {nel}\n norb {norb}\n nroots {nroots}\n mult {mult}\n integrals exact\n'
            f' icetype {kind}\n tgen {tgen}\n tvar {1e-7*float(tgen):.0e}\n etol 1e-9\nend')


def decks():
    out = {}
    for kind in ('CFGs', 'CSFs', 'DETs'):
        for t in THRESHOLDS:
            out['water', kind, t] = _deck('RHF 6-31G', _ice(8, 12, kind, t), WATER)
    for t in ('1e-4', '1e-6', 'tight'):
        out['water', 'singlets', t] = _deck('RHF 6-31G', _ice(8, 12, 'CFGs', t, 3), WATER)
        out['water', 'triplet', t] = _deck('RHF 6-31G', _ice(8, 12, 'CFGs', t, 1, 3), WATER)
    for t in ('1e-3', '1e-4'):
        out['n2', 'CFGs', t] = _deck('RHF cc-pVDZ', _ice(10, 26, 'CFGs', t),
                                     'N 0 0 0; N 0 0 1.0977')
    for n in (1, 3):
        for t in ('exact', '1e-2', '1e-3', '1e-4'):
            ci = '' if t == 'exact' else (
                f' CIStep ICE\n ci\n  ICEType CFGs\n  TGen {t}\n  TVar {1e-7*float(t):.0e}\n end\n')
            out['casscf', str(n), t] = _deck(
                '6-31G', f'%casscf\n nel 6\n norb 6\n mult 1\n nroots {n}\n etol 1e-10\n gtol 1e-6\n'
                f' maxiter 200\n{ci}end', 'N 0 0 0; N 0 0 1.4')
    return out


def inputs(directory):
    for key, deck in decks().items():
        path = Path(directory)/'_'.join(key)
        path.mkdir(parents=True, exist_ok=True)
        (path/'calc.inp').write_text(deck)


def extract(directory):
    data = json.loads(DATA.read_text()) if DATA.exists() else {}
    data = {k: v for k, v in data.items() if k == 'n2_orbitals'}
    for key, deck in decks().items():
        text = (Path(directory)/'_'.join(key)/'calc.out').read_text()
        if 'Program Version 7.0.0' not in re.sub(' +', ' ', text) \
                or 'ORCA TERMINATED NORMALLY' not in text:
            raise ValueError(f'{key}: no finished ORCA 7.0.0 job')
        row = dict(final=float(re.search(r'FINAL SINGLE POINT ENERGY +(\S+)', text)[1]))
        e = re.findall(r'Final CIPSI Energy Root +(\d+): +(\S+)', text)
        if key[0] != 'casscf':
            n = int(re.search(r'nroots (\d+)', deck)[1])
            row['energies'] = [float(x) for _, x in e[-n:]]
        size = re.findall(r'(?:# of active configurations *= *|# of selected +(?:CSFs|DETs) +'
                          r'\.\.\. +)(\d+)', text)
        if size:
            row['size'] = int(size[-1])
        data.setdefault(key[0], {}).setdefault(key[1], {})[key[2]] = row
    DATA.write_text(json.dumps(data, indent=1)+'\n')


def _run(mc, tgen, ci=None, **options):
    mc.fcisolver = SelectedCI(mc.mol, tgen=tgen, **options)
    mc.max_memory = 200000
    t = time.time()
    mc.kernel(mc.mo_coeff, ci)
    t = time.time()-t
    c = mc.ci[0] if isinstance(mc.ci, list) else mc.ci
    return dict(ndet=len(c), ncfg=len(c.dets.configurations()[1]), t=t,
                converged=mc.fcisolver.converged)


def water():
    ref = json.loads(DATA.read_text())['water']
    mf = scf.RHF(gto.M(atom=WATER, basis='6-31g', verbose=0)).run(conv_tol=1e-12)
    mc = mcscf.CASCI(mf, 12, 8)
    mc.fcisolver = fci.direct_spin1.FCI()
    mc.fcisolver.conv_tol = 1e-12
    exact = mc.kernel()[0]
    print(f'FCI {exact:.9f}; tight ICE minus FCI:',
          {k: f"{ref[k]['tight']['energies'][0]-exact:.1e}" for k in ('CFGs', 'CSFs', 'DETs')})
    print('tgen      E-FCI    E+PT2-FCI /mEh  configurations  ORCA  E-ORCA /Eh')
    for t in THRESHOLDS[:-1]:
        x, y = _run(mc, float(t)), ref['CFGs'][t]
        p = pt2(mc)
        print(f"{t} {1e3*(mc.e_tot-exact):10.4f} {1e3*(p['e_tot'][0]-exact):10.4f} "
              f"{x['ncfg']:8d} {y['size']:8d} {mc.e_tot-y['energies'][0]:12.1e}")
    for t in ('1e-4', '1e-6'):
        _run(mc, float(t), nroots=3, ss=0)
        print('singlets', t, mc.e_tot, 'minus ORCA', mc.e_tot-ref['singlets'][t]['energies'])
        tri = mcscf.CASCI(mf, 12, (5, 3))
        _run(tri, float(t))
        print('triplet', t, tri.e_tot, 'minus ORCA', tri.e_tot-ref['triplet'][t]['energies'][0])
    _run(mc, 0., nroots=3, ss=0)
    print('singlets, full space, minus tight ICE',
          mc.e_tot-ref['singlets']['tight']['energies'])
    tri = mcscf.CASCI(mf, 12, (5, 3))
    tri.kernel()
    print('triplet FCI minus tight ICE', tri.e_tot-ref['triplet']['tight']['energies'][0])
    _run(mc, 1e-5)
    x = extrapolate(mc)
    print('extrapolated minus FCI', x['linear']-exact, 'thresholds', x['tgen'])


def n2():
    data = json.loads(DATA.read_text())
    mf = scf.RHF(gto.M(atom='N 0 0 0; N 0 0 1.0977', basis='cc-pvdz', verbose=0))
    mf.run(conv_tol=1e-12)
    s = mf.get_ovlp()
    mo = np.array(data['n2_orbitals'])
    w, u = np.linalg.eigh(mo.T @ s @ mo)               # remove the rounding error
    mo = mo @ (u/np.sqrt(w)) @ u.T
    for label, c in (('PySCF orbitals', mf.mo_coeff), ('ORCA orbitals', mo)):
        mc = mcscf.CASCI(mf, 26, 10)
        mc.mo_coeff = c
        ci = None
        for t in ('1e-3', '1e-4'):
            x, y = _run(mc, float(t), ci), data['n2']['CFGs'][t]
            ci, p = mc.ci, pt2(mc)
            print(label, t, f"E {mc.e_tot:.8f} E+PT2 {p['e_tot'][0]:.6f}", x,
                  f"minus ORCA {mc.e_tot-y['energies'][0]:.1e}, ORCA {y['size']} cfg", flush=True)
    x = extrapolate(mc)
    print('extrapolated', x['linear'], 'spread', x['spread'], x['e_var'], x['e2'])


def casscf():
    ref = json.loads(DATA.read_text())['casscf']
    mol = gto.M(atom='N 0 0 0; N 0 0 1.4', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    for n in (1, 3):
        for t in ('exact', '1e-2', '1e-3', '1e-4'):
            mc = mcscf.CASSCF(mf, 6, 6)
            mc.conv_tol = 1e-10
            mc.fcisolver = SelectedCI(mol, tgen=0. if t == 'exact' else float(t), ss=0)
            if n > 1:
                mc = mc.state_average_([1/n]*n)
            mc.kernel()
            c = mc.ci if n == 1 else mc.ci[0]
            print(n, t, mc.converged, f'{mc.e_tot:.9f}', len(c), 'minus ORCA',
                  f"{mc.e_tot-ref[str(n)][t]['final']:.1e}", flush=True)


def _acene(rings):
    """Idealized D2h polyacene, 1.40 and 1.09 Angstrom, in the xy plane."""
    r, atoms = 1.40, []
    w = r*np.sqrt(3)/2
    for k in range(2*rings+1):
        y = r/2 if k % 2 == 0 else r
        for s in (1, -1):
            atoms.append(('C', (k*w, s*y, 0)))
            if k % 2:
                atoms.append(('H', (k*w, s*(y+1.09), 0)))
        if k in (0, 2*rings):
            d = -1 if k == 0 else 1
            for s in (1, -1):
                atoms.append(('H', (k*w+d*1.09*np.sqrt(3)/2, s*(y+1.09/2), 0)))
    return atoms


def acene(rings=5):
    rings = int(rings)
    mol = gto.M(atom=_acene(rings), basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).density_fit().run(conv_tol=1e-11)
    pz = mol.search_ao_label('C 2pz')
    n = 4*rings+2
    pi = np.flatnonzero((mf.mo_coeff[pz]**2).sum(axis=0) > .1)
    assert len(pi) == n and (mf.mo_occ[pi] > 0).sum() == n//2
    mc = mcscf.CASCI(mf, n, n)
    mc.mo_coeff = mc.sort_mo(pi, base=0)
    size = fci.cistring.num_strings(n, n//2)**2
    print(f'{rings} rings, CAS({n},{n}), {size:.2e} determinants, RHF {mf.e_tot:.8f}')
    if n <= 14:
        mc.kernel()
        print('FCI', mc.e_tot)
    ci = None
    for t in (1e-3, 1e-4, 2e-5):
        x = _run(mc, t, ci, max_dets=6_000_000)
        ci, p = mc.ci, pt2(mc)
        t0 = time.time()
        occ = np.linalg.eigvalsh(mc.fcisolver.make_rdm12(ci, n, n)[0])[::-1]
        print(t, x, f"E {mc.e_tot:.6f} PT2 {p['e2'][0]:.6f} sum {p['e_tot'][0]:.6f}",
              f'S2 {mc.fcisolver.spin_square(ci, n, n)[0]:.1e} rdm12 {time.time()-t0:.1f} s',
              'frontier occupations', np.round(occ[n//2-1:n//2+1], 3),
              f'{lib.current_memory()[0]:.0f} MB', flush=True)


def gpu():
    mf = scf.RHF(gto.M(atom='N 0 0 0; N 0 0 1.0977', basis='cc-pvdz', verbose=0))
    mf.run(conv_tol=1e-12)
    mc = mcscf.CASCI(mf, 26, 10)
    _run(mc, 1e-3)
    c, h, g = mc.ci, mc.get_h1eff()[0], mc.get_h2eff()
    for nroots, ss in ((1, None), (3, 0)):
        e = []
        for flag in (False, True, True):
            s = SelectedCI(mc.mol, fixed=c.dets, gpu=flag, nroots=nroots, ss=ss,
                           max_memory=200000)
            t = time.time()
            e.append(s.kernel(h, g, 26, 10)[0])
            print('gpu' if flag else 'cpu', len(c), e[-1], s.converged, f'{time.time()-t:.2f} s')
        print('difference', np.abs(np.array(e[1])-e[0]).max())


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
