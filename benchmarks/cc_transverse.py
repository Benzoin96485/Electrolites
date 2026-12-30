"""Spin-split and constrained UCCSD vs independent determinants and reoptimized fields."""
import argparse
from time import perf_counter

import numpy as np
from pyscf import gto, scf
from scipy.linalg import eigh
from scipy.optimize import root

from benchmarks._cc_transverse_fields import Determinants
from benchmarks.cc_longitudinal import DOUBLET, TRIPLET
from electrolites import cc_magnetic, cc_transverse

CASES = {
    'h3': (TRIPLET, 0, 1, 'sto-3g'),
    'triplet': (TRIPLET, 1, 2, '6-31g'),
    'electron': ('H 0 0 0; H .1 .5 1.8', 1, 1, '6-31g'),
    'hole': ('H 0 0 0; H .1 .5 1.8', -1, 1, 'sto-3g'),
    'holes': (TRIPLET, -1, 2, 'sto-3g'),
    'ch2': ('C .1 0 0; H 0 -1.55 1.30; H .18 1.63 1.2', 0, 2, 'sto-3g'),
    'nh2': (DOUBLET, 0, 1, 'sto-3g'),
    'lih': ('Li 0 .1 -.2; H .3 0 2.7', 1, 1, 'sto-3g'),
}


def reference(name):
    """Converge the UHF projectors to roundoff to resolve the small-bias limit."""
    xyz, q, s, basis = CASES[name]
    mol = gto.M(atom=xyz, basis=basis, charge=q, spin=s, unit='bohr', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    if hasattr(mf, '_chkfile'):
        mf._chkfile.close()
        mf.chkfile = None
    n, occ = mol.nao, mol.nelec
    size = [o*(n-o) for o in occ]
    eri = mol.intor('int2e')
    h = mf.get_hcore()

    def gradient(theta):
        p, v, dm = [], [], []
        for c, o, x in zip(mf.mo_coeff, occ, np.split(theta, [size[0]])):
            x = x.reshape(n-o, o)
            a = c[:, :o]+c[:, o:] @ x
            p.append(a)
            v.append(c[:, o:]-c[:, :o] @ x.T)
            dm.append(a @ np.linalg.solve(np.eye(o)+x.T @ x, a.T))
        d = np.array(dm)
        f = h+np.einsum('ijkl,lk->ij', eri, d.sum(0))-np.einsum('ijkl,sjk->sil', eri, d)
        return np.concatenate([(a.T @ b @ c).ravel() for a, b, c in zip(v, f, p)]), f, d

    x = root(lambda t: gradient(t)[0], np.zeros(sum(size)), tol=1.e-12).x
    r, f, dm = gradient(x)
    e, c = zip(*(eigh(a, mf.get_ovlp()) for a in f))
    mf.mo_energy, mf.mo_coeff = np.array(e), np.array(c)
    if np.linalg.norm(r) > 1.e-12 or np.linalg.norm(dm-mf.make_rdm1()) > 1.e-11:
        raise RuntimeError('UHF not converged to the same state')
    mf.e_tot = mf.energy_tot(dm=dm)
    mf.converged = True
    return mf


def _fields(d, q, relaxed, exact):
    """All 49 operator pairs, including both mixed orders and all six SD terms."""
    bias, mode = q['bias'], q['mode']
    k = q['K_spin_transverse'][0]
    constraint = mode == 'constrained'
    c = None
    if constraint and not exact:
        c = d.compensate(bias, relaxed, 8.e-5)
        print('  uniform coefficient error', np.max(abs(c-q['diagnostics']['compensator'])))
    parts = []
    for step in (8.e-5, 4.e-5):
        if exact:
            y = d.exact_fields(bias, step, constraint)
            detail = ''
        else:
            y = d.fields(bias, relaxed, step, compensator=c, anchor=mode == 'projected')
            detail = f', HF/CC residuals {d.hf_norm:.3g}/{d.cc_norm:.3g}, |dT|={d.jump:.3g}'
        parts.append(y)
        print(f'  h={step:.3g}, max error {np.max(abs(k-y)):.3g}, '
              f'min overlap^2 {d.overlap:.9f}{detail}')
    print('  extrapolated max error', np.max(abs(k-(4*parts[1]-parts[0])/3)))


def _scan(st, q):
    values = []
    for b in (4.e-5, 2.e-5, 1.e-5):
        a, d = [cc_transverse.spin_spin(st, [(0, 1)], terms='fc',
                                        mode='biased', bias=s*b) for s in (1., -1.)]
        x, y = a['K_spin_transverse'].item(), d['K_spin_transverse'].item()
        values.append(np.array([.5*(x+y), .5*b*(x-y)]))
        print(f'  b=±{b:.4g}, even FC {values[-1][0]:.9f}, '
              f'b times odd FC {values[-1][1]:.10f}')
    a, d, e = values
    extrap = (64*e-20*d+a)/45
    target = np.array([q['K_spin_transverse'][0, 0, 0], q['K_spin_residue'][0, 0, 0]])
    print('  extrapolated errors in constant and residue', extrap-target)


def _fci(mf, st, q):
    """Compare a specific M_S diagonal entry, including both signs of the flip."""
    from electrolites import cas_ramsey
    f = cas_ramsey.spin_spin(mf, pairs=q['pairs'], mo_coeff=mf.mo_coeff[0],
                             solver='dense', terms=('fc', 'sd'))
    if f['ms'][0] != mf.mol.spin/2 or f['spin_operators'] != q['spin_operators']:
        raise RuntimeError('different spin projection or spatial operators')
    minus, z, plus = f['K_spin_ms'][0]
    x = minus+plus
    dx = np.max(abs(q['K_spin_transverse']-x))
    dz = np.max(abs(q['K_spin_longitudinal']-z))
    print(f"  FCI, Ms={f['ms'][0]}, gap={f['gap']:.9g}, dE={st.e_tot-f['e_tot']:.9g}, "
          f"FCx={x[0, 0, 0]:.9f}, FCz={z[0, 0, 0]:.9f}, max dx={dx:.6g}, dz={dz:.6g}")


def run(name, orbitals, gpu, fields, compare_fci=False):
    mf = reference(name)
    st = cc_magnetic.solve(mf, orbitals=orbitals)
    if gpu:
        stg = cc_magnetic.solve(mf, orbitals=orbitals, device='gpu')
    relaxed = orbitals == 'relaxed'
    exact = name in ('electron', 'hole', 'triplet', 'holes')
    d = Determinants(mf) if exact or name == 'h3' else None
    axis = [.3, .4, -1.]
    print(name, orbitals, f'E={st.e_tot:.13f}, <S^2>_HF={mf.spin_square()[0]:.10f}')
    modes = [('projected', 0.)]
    if not compare_fci:
        modes.extend([('biased', .04), ('constrained', .04)])
    if not compare_fci and not exact and relaxed:
        modes.append(('finite_part', 0.))
    for mode, bias in modes:
        opts = dict(pairs=[(0, 1)], mode=mode, bias=bias, spin_axis=axis)
        start = perf_counter()
        try:
            q = cc_transverse.spin_spin(st, **opts)
        except ValueError as exc:
            if mode != 'finite_part' or name != 'lih' or 'singular spin-flip' not in str(exc):
                raise
            print('finite_part rejected', exc)
            continue
        sec = perf_counter()-start
        info = q['diagnostics']
        k, z = q['K_spin_transverse'][0], q['K_spin_longitudinal'][0]
        print(f"{mode}, b={bias:.4g}, Kx={k[0, 0]:.9f}, Kz={z[0, 0]:.9f}, "
              f"Kiso={q['K_iso']['total'][0]:.9f}, {info['excitations']} flips, "
              f"residual={q['residual']:.3g}, CPU {sec:.3f} s")
        for key in ('cc_min_singular', 'cc_constrained_min', 'cc_next_singular',
                    'hf_rotation_defect', 'rotation_defect', 'spin_overlap'):
            if key in info:
                print(f'  {key}={info[key]:.8g}')
        if gpu:
            start = perf_counter()
            g = cc_transverse.spin_spin(stg, **opts)
            delta = max(np.max(abs(q['K'][t]-g['K'][t])) for t in q['K'])
            err = np.max(abs(k-g['K_spin_transverse'][0]))
            print(f"  GPU {perf_counter()-start:.3f} s, max tensor error {delta:.3g}, "
                  f"transverse {err:.3g}, residual {g['residual']:.3g}")
        if compare_fci:
            _fci(mf, st, q)
        if d is not None:
            ref, m, gap = d.spectrum(bias, mode == 'constrained')
            tensor = d.tensors(bias, axis, mode == 'constrained')
            err = max(np.max(abs(q['K'][t][0]-v)) for t, v in tensor.items())
            print(f'  spectrum dim(P)={m}, gap={gap:.8g}, FC={ref[0, 0]:.9f}, '
                  f'Kx diff {np.max(abs(k-ref)):.3g}, tensor diff {err:.3g}')
            if mode == 'finite_part':
                _scan(st, q)
            elif fields:
                _fields(d, q, relaxed, exact)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=CASES)
    parser.add_argument('--compare-fci', action='store_true',
                        help='Compare projected CCSD to the highest-M ground-state FCI entries')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fields', action='store_true')
    parser.add_argument('--all-fixed', action='store_true')
    args = parser.parse_args()
    ground = ('h3', 'ch2', 'nh2', 'lih')
    default = ground if args.compare_fci else [i for i in CASES if i != 'ch2']
    for name in args.cases or default:
        if args.compare_fci and name not in ground:
            parser.error(f'--compare-fci requires one of {ground}')
        run(name, 'relaxed', args.gpu, args.fields, args.compare_fci)
        if name == 'h3' or args.all_fixed:
            run(name, 'unrelaxed', args.gpu, args.fields, args.compare_fci)


if __name__ == '__main__':
    main()
