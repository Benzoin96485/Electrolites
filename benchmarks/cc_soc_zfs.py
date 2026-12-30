"""Second-order CCSD ZFS against exact multiplet matrices and finite spinor fields."""
import argparse
from time import perf_counter

import numpy as np
from pyscf import gto, scf
from scipy.linalg import eigh
from scipy.optimize import root

from benchmarks._cc_soc_multiplet import CM, Multiplet, explicit_integrals, field_hessians
from benchmarks.cc_longitudinal import TRIPLET
from electrolites import cc_magnetic, cc_soc_zfs
from electrolites.qdpt import _fit_zfs, _spin

CASES = {
    'h3': (TRIPLET, 1, 2, '6-31g'),
    'h3p': (TRIPLET.replace('H 0', 'H1 0'), 1, 2, {'H': 'sto-3g', 'H1': '6-31g**'}),
    'heh': ('He .1 .2 0; H .3 -.4 1.7', 1, 2, {'He': '6-31g**', 'H': '6-31g'}),
    'holes': (TRIPLET, -1, 2, 'sto-3g'),
    'h4': (TRIPLET+'; H .1 2.4 -.56', 0, 2, 'sto-3g'),
    'nh': ('N .1 .2 0; H .3 -.4 1.84', 0, 2, 'sto-3g'),
    'ch': ('C .1 .2 0; H .3 -.4 1.84', 0, 3, 'sto-3g'),
    'ch2': ('C .1 0 0; H 0 -1.55 1.30; H .18 1.63 1.2', 0, 2, 'sto-3g'),
    'o2': ('O 0 0 0; O 0 0 2.28', 0, 2, 'sto-3g'),
}


def reference(name, *, coords=None):
    xyz, q, s, basis = CASES[name]
    mol = gto.M(atom=xyz, basis=basis, charge=q, spin=s, unit='bohr', verbose=0)
    if coords is not None:
        mol.set_geom_(coords, unit='bohr')
    mf = scf.UHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-7)
    if getattr(mf, '_chkfile', None) is not None:
        mf._chkfile.close()
        mf.chkfile = None
    # Refine the occupied spaces, eliminating SCF drift in field derivatives.
    n, pop = mol.nao, mol.nelec
    size = [o*(n-o) for o in pop]
    h, v = mf.get_hcore(), mol.intor('int2e')

    def gradient(k):
        d, a, b = [], [], []
        for c, o, x in zip(mf.mo_coeff, pop, np.split(k, [size[0]])):
            x = x.reshape(n-o, o)
            a.append(c[:, :o]+c[:, o:] @ x)
            b.append(c[:, o:]-c[:, :o] @ x.T)
            d.append(a[-1] @ np.linalg.solve(np.eye(o)+x.T @ x, a[-1].T))
        d = np.asarray(d)
        f = h+np.einsum('pqrs,sr->pq', v, d.sum(0))-np.einsum('pqrs,xqr->xps', v, d)
        g = [(q.T @ t @ p).ravel() for p, q, t in zip(a, b, f)]
        return np.concatenate(g), f, d

    k = root(lambda x: gradient(x)[0], np.zeros(sum(size)), tol=1.e-11).x
    r, f, dm = gradient(k)
    e, c = zip(*(eigh(x, mf.get_ovlp()) for x in f))
    mf.mo_energy, mf.mo_coeff = np.array(e), np.array(c)
    if np.linalg.norm(r) > 1.e-11 or np.linalg.norm(dm-mf.make_rdm1()) > 1.e-10:
        raise RuntimeError('lost UHF root')
    mf.e_tot = mf.energy_tot(dm=dm)
    mf.converged = True
    return mf


def run(name, orbitals, operators, gpu=False, fields=False):
    mf = reference(name)
    model = 'complete' if name in ('h3', 'h3p', 'heh', 'holes') else 'constrained'
    st = cc_magnetic.solve(mf, orbitals=orbitals, tol=1.e-10)
    if gpu:
        stg = cc_magnetic.solve(mf, orbitals=orbitals, tol=1.e-10, device='gpu')
    f = Multiplet(mf)
    print(f'{name} {orbitals} {model} S={f.spin} <S^2>_HF={mf.spin_square()[0]:.8f} '
          f'ndet={len(f.det)} dE={st.e_tot-f.energy:.8g} gap={f.gap:.8g}')
    for soc in operators:
        opts = dict(model=model, soc=soc)
        start = perf_counter()
        r = cc_soc_zfs.zfs(st, **opts)
        cpu = perf_counter()-start
        dm = None if soc == '1e' else np.asarray(mf.make_rdm1()).sum(0)
        z = explicit_integrals(mf.mol, dm)
        exact = f.effective(z)
        center = np.trace(exact).real/len(exact)
        pure = exact-center*np.eye(len(exact))
        fit = _fit_zfs(_spin(f.spin), pure, 1.)
        pred = r.effective_cm+r.soc_centroid_cm*np.eye(len(exact))
        info = r.diagnostics
        print(f"  {soc} D={r.D_cm:.12g} E={r.E_cm:.12g} center={r.soc_centroid_cm:.12g} "
              f"{info['excitations']} flips min={info['cc_min_singular']:.6g} "
              f"kept={info.get('cc_constrained_min', info.get('cc_next_singular')):.6g} "
              f"residual={r.residual:.3g} MB={r.memory_mb:.2f} CPU={cpu:.3f}s")
        print(f'  FCI D={fit.D_cm:.12g} E={fit.E_cm:.12g} center={center:.12g} '
              f'fit residual={fit.residual_cm:.3g} max dH={np.max(abs(pred-exact)):.4g} '
              f'max dD={np.max(abs(fit.tensor_cm-r.tensor_cm)):.4g}')
        filtered, full = f.spin_resolved(z)
        print(f'  FCI total-spin filters dD={np.max(abs(filtered-fit.tensor_cm)):.4g} '
              f'without total-spin filters dD={np.max(abs(full-fit.tensor_cm)):.4g}')
        if gpu:
            start = perf_counter()
            g = cc_soc_zfs.zfs(stg, **opts)
            sec = perf_counter()-start
            err = max(np.max(abs(g.contributions[t]-v)) for t, v in r.contributions.items())
            print(f'  GPU={sec:.3f}s residual={g.residual:.3g} '
                  f'dH={np.max(abs(g.effective_cm-r.effective_cm)):.3g} parts={err:.3g}')
        if fields and len(f.det) <= 200:
            a, p = f.fields(z, 25.)
            b, q = f.fields(z, 12.5)
            print(f'  FCI fields weight={min(p,q):.9g} '
                  f'dH(25)={np.max(abs(a-exact)):.4g} dH(12.5)={np.max(abs(b-exact)):.4g} '
                  f'extrapolated={np.max(abs((4*b-a)/3-exact)):.4g}')
        if fields and name == 'h4':
            y = np.stack([r.chi_parallel, r.chi_transverse])
            a, meta = field_hessians(mf, z, 50., orbitals == 'relaxed')
            b, meta2 = field_hessians(mf, z, 25., orbitals == 'relaxed')
            print(f"  CC fields dH(50)={CM*np.max(abs(y-a)):.4g} "
                  f"dH(25)={CM*np.max(abs(y-b)):.4g} "
                  f"extrapolated={CM*np.max(abs(y-(4*b-a)/3)):.4g} "
                  f"overlap={min(meta['overlap'],meta2['overlap']):.9g} "
                  f"HF={max(meta['hf'],meta2['hf']):.3g} "
                  f"CC={max(meta['cc'],meta2['cc']):.3g} "
                  f"|dT|={max(meta['jump'],meta2['jump']):.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    parser.add_argument('--soc', nargs='+', choices=['1e', 'exact'], default=['1e', 'exact'])
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fields', action='store_true')
    parser.add_argument('--all-fixed', action='store_true')
    args = parser.parse_args()
    for name in args.cases:
        run(name, 'relaxed', args.soc, args.gpu, args.fields)
        if name == 'h4' or args.all_fixed:
            run(name, 'unrelaxed', args.soc, args.gpu, args.fields)


if __name__ == '__main__':
    main()
