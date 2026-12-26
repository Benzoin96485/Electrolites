"""DLPNO-MP2-F12 and DLPNO-CCSD-F12 against stored ORCA 7.0.0 energies (F02).

    python -m benchmarks.dlpno_f12                     # MP2, one PNO threshold at a time
    python -m benchmarks.dlpno_f12 --ccsd              # the terms of the CCSD-F12 correction
    python -m benchmarks.dlpno_f12 --domains           # MP2 with ORCA's TightPNO domains
    python -m benchmarks.dlpno_f12 --presets           # normal and tight presets of both programs
    python -m benchmarks.dlpno_f12 --limit             # H2O with cc-pVnZ-F12, n = D, T, Q
    python -m benchmarks.dlpno_f12 --chain 4 8 12      # n-alkanes, cost and canonical reference

The host solver is used unless --gpu is given.
"""
import argparse
import json
import pathlib
import time

import numpy as np
from pyscf import gto, scf
from pyscf.data import elements

from benchmarks.mp2_f12 import FITTING
from electrolites.dlpno.led import _boys
from electrolites.dlpno_f12 import DLPNOF12
from electrolites.mp2_f12 import MP2F12

DATA = pathlib.Path(__file__).parent / 'data'
OFF = dict(T_CUT_DO=0., T_CUT_MKN=0., T_CUT_PAIRS=0., T_CUT_DO_IJ=-1., T_CUT_PRE=0.,
           T_CUT_PAIRS_MP2=0., T_CUT_DO_UV=-1.)
# selection by occupation number only, as in ORCA
OCCUPATION = dict(T_CUT_TRACE=0., T_CUT_ENERGY=0., T_CUT_TRACE_MP2=0., T_CUT_ENERGY_MP2=0.,
                  MIN_PNOS=1, T_CUT_PNO_DIAG_SCALE=1., E_CONVERGENCE=1e-8, R_CONVERGENCE=1e-7)


def reference(atom, basis, fitted=False):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    mf = scf.RHF(mol)
    if fitted:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    if not mf.converged:
        raise RuntimeError('SCF not converged')
    return mf


def boys(mf):
    """Active orbitals at the maximum of the Boys functional."""
    mol = mf.mol
    c = mf.mo_coeff[:, elements.chemcore(mol):mol.nelectron // 2]
    return c @ _boys(np.einsum('xmn,mi,nj->xij', mol.intor('int1e_r'), c, c), tol=1e-14)


def solver(mf, method, gpu, aux=FITTING['D'], **kw):
    if gpu:
        from electrolites.dlpno.rhf import DLPNO as Solver
    else:
        from electrolites.dlpno.reference_cpu import CPUDLPNO as Solver
    kw.setdefault('triples', None)
    s = Solver(mf, auxbasis=aux, c_lmo=boys(mf), **kw)
    if method == 'mp2':
        s.stop_after = 'mp2'
    return s


def solve(*args, **kw):
    s = solver(*args, **kw)
    s.kernel()
    return s


def correct(s, approximation='D', zeta='D'):
    gamma = {'D': .9, 'T': 1., 'Q': 1.1}[zeta]
    return DLPNOF12(s, f'cc-pv{zeta.lower()}z-f12-optri', gamma=gamma,
                    approximation=approximation).run()


def compare_mp2(data, basis, gpu):
    print('case      TCutPNO     PNO correction  LMP2-F12  CABS   (Eh, minus ORCA)   F12 energy')
    for name, methods in data['mp2'].items():
        if name in ('c4h10', 'h2o_2_far'):
            continue
        mf = reference(data['cases'][name], basis)
        for cut in ('0', '1e-9', '1e-8', '1e-7', '1e-6'):
            # ORCA's pair density is twice the one used here
            s = solve(mf, 'mp2', gpu, T_CUT_PNO_MP2=.5 * float(cut), **OFF, **OCCUPATION)
            for approximation in 'CD':
                if cut not in methods[approximation]:
                    continue
                e = methods[approximation][cut]
                f12 = correct(s, approximation)
                print(f'{name:6s} {approximation} {cut:>5s}  {s.de_pno_total - e["pno"]:12.1e} '
                      f'{s.e_lmp2 + f12.e_f12 - e["mp2_f12"]:12.1e} {f12.e_cabs - e["cabs"]:9.1e}'
                      f'   {f12.e_f12:.9f}', flush=True)


def compare_ccsd(data, basis, gpu):
    print('case      TCutPNO     CCSD     B - XF     2V     doubles   singles    F12   '
          '(Eh, minus ORCA)   F12 energy')
    for name in ('h2o', 'h2o_2', 'ch3oh'):
        if name not in data['ccsd']:
            continue
        mf = reference(data['cases'][name], basis)
        for cut in ('0', '1e-9', '1e-8', '1e-7', '1e-6'):
            s = solve(mf, 'ccsd', gpu, T_CUT_PNO=.5 * float(cut), T_CUT_PNO_MP2=0.,
                      LMP2_MODE='semicanonical', **OFF, **OCCUPATION)
            for approximation in 'CD':
                if cut not in data['ccsd'][name][approximation]:
                    continue
                e = data['ccsd'][name][approximation][cut]
                f12 = correct(s, approximation)
                b, v, c, t1, t2 = (sum(p[k] for p in f12.pairs)
                                   for k in ('b', 'v', 'coupling', 'singles', 'doubles'))
                d = (s.e['ccsd'] - e['ccsd'], b - e['b'], v - e['v'], c + t2 - e['vd'] + e['v'],
                     t1 - e['vt'] + e['vd'], f12.e_f12 - e['f12'])
                print(f'{name:6s} {approximation} {cut:>5s} ' + ' '.join(f'{x:9.1e}' for x in d)
                      + f'   {f12.e_f12:.9f}', flush=True)


def compare_domains(data, basis, gpu):
    """ORCA selects fitting domains with signed Mulliken populations."""
    cuts = dict(T_CUT_DO=5e-3, T_CUT_MKN=1e-3, T_CUT_DO_IJ=1e-5, T_CUT_PRE=1e-6,
                T_CUT_PAIRS_MP2=0., T_CUT_PNO_MP2=.5e-9)
    print('case         LMP2       F12   (Eh, minus ORCA)   F12 energy    F12 pairs')
    for name, atom in data['cases'].items():
        s = solver(reference(atom, basis), 'mp2', gpu, **cuts, **OCCUPATION)
        domains = s.domains

        def signed(mkn, do, s=s, domains=domains):
            c = s.orb.C_lmo
            q = c * (s.orb.S @ c)
            s.mkn = np.array([q[s.bf_atom == a].sum(axis=0) for a in range(s.mol.natm)])
            return domains(mkn, do)

        s.domains = signed
        s.kernel()
        f12 = correct(s)
        lmp2 = data['lmp2'][name]['TightPNO']
        e = data['mp2'][name]['D']['TightPNO']['mp2_f12'] - lmp2
        print(f'{name:9s} {s.e_lmp2 - lmp2:9.1e} {f12.e_f12 - e:9.1e}   {f12.e_f12:.9f}'
              f'   {len(f12.pairs)}/{sum(i <= j for i, j in s.pl.pairs)}', flush=True)


def presets(data, basis, gpu):
    """Energies including the semicanonical and screened-pair corrections."""
    print('case      method preset   ours: conventional      F12       ORCA: conventional   F12'
          '      F12 pairs')
    for name, atom in data['cases'].items():
        mf = reference(atom, basis)
        for preset in ('normal', 'tight'):
            key = preset.capitalize() + 'PNO'
            e = data['mp2'][name]['D'].get(key)
            if e:
                f12 = correct(solve(mf, 'mp2', gpu, pno=preset))
                lmp2 = data['lmp2'][name][key]
                print(f'{name:9s} MP2  {preset:6s} {f12.e_dlpno:14.8f} {f12.e_f12:12.8f}   '
                      f'{lmp2 + e["pno"]:14.8f} {e["mp2_f12"] - lmp2:12.8f}   {len(f12.pairs)}',
                      flush=True)
            e = data['ccsd'][name]['D'].get(key)
            if e:
                f12 = correct(solve(mf, 'ccsd', gpu, pno=preset))
                print(f'{name:9s} CCSD {preset:6s} {f12.e_dlpno:14.8f} {f12.e_f12:12.8f}   '
                      f'{e["ccsd"]:14.8f} {e["f12"]:12.8f}   {len(f12.pairs)}', flush=True)


def limit(data, stored, gpu):
    print('H2O     DLPNO-MP2   DLPNO-MP2-F12   DLPNO-CCSD   DLPNO-CCSD-F12   (correlation, Eh)')
    basis = stored['basis']
    for zeta in 'DTQ':
        mf = reference(data['cases']['h2o'], basis[zeta])
        out = []
        for method in ('mp2', 'ccsd'):
            f12 = correct(solve(mf, method, gpu, FITTING[zeta], pno='tight'), zeta=zeta)
            out += [f12.e_dlpno, f12.e_dlpno + f12.e_f12]
        print(f'  {zeta}Z  ' + '  '.join(f'{x:13.6f}' for x in out), flush=True)


def alkane(n):
    """All-trans chain, r(CC) 1.53, r(CH) 1.09 Angstrom, tetrahedral angles."""
    half = np.arccos(-1 / 3) / 2
    s, c = np.sin(half), np.cos(half)
    atoms = []
    for k in range(n):
        x = np.array([1.53 * k * s, 0, 1.53 * (k % 2) * c])
        side = 1 if k % 2 else -1
        atoms.append(('C', x))
        atoms += [('H', x + 1.09 * np.array([0, y * s, side * c])) for y in (1, -1)]
        if k in (0, n - 1):
            atoms.append(('H', x + 1.09 * np.array([s if k else -s, 0, -side * c])))
    return atoms


def chain(sizes, basis, gpu):
    print(' n   DLPNO-MP2     F12       canonical MP2   canonical F12  pairs     s: DLPNO   F12')
    for n in sizes:
        mf = reference(alkane(n), basis, fitted=True)
        t0 = time.time()
        s = solve(mf, 'mp2', gpu, pno='normal')
        t1 = time.time()
        f12 = correct(s)
        t2 = time.time()
        line = f'{n:3d} {f12.e_dlpno:12.7f} {f12.e_f12:12.7f}'
        if n <= 4:
            exact = MP2F12(scf.RHF(mf.mol).run(conv_tol=1e-12, conv_tol_grad=1e-8),
                           'cc-pvdz-f12-optri', FITTING['D'], frozen=n, gamma=.9,
                           approximation='D', fit='operator').run()
            line += f'   {exact.e_mp2:12.7f} {exact.e_f12:12.7f}'
        print(line + f'   {len(f12.pairs)}/{sum(i <= j for i, j in s.pl.pairs)}'
              f'   {t1 - t0:.1f} {t2 - t1:.1f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('ccsd', 'domains', 'presets', 'limit', 'gpu'):
        parser.add_argument('--' + flag, action='store_true')
    parser.add_argument('--chain', type=int, nargs='+')
    args = parser.parse_args()
    energies = json.loads((DATA / 'dlpno_f12_orca7.json').read_text())
    canonical = json.loads((DATA / 'mp2_f12_orca7.json').read_text())
    dz = canonical['basis']['D']
    if args.ccsd:
        compare_ccsd(energies, dz, args.gpu)
    elif args.domains:
        compare_domains(energies, dz, args.gpu)
    elif args.presets:
        presets(energies, dz, args.gpu)
    elif args.limit:
        limit(energies, canonical, args.gpu)
    elif args.chain:
        chain(args.chain, dz, args.gpu)
    else:
        compare_mp2(energies, dz, args.gpu)
