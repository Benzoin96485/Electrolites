"""Size and domain study on weakly interacting hydrogen dimers.

Use one thread setting throughout a comparison. The reported time excludes
SCF and CASCI. Slot counts refer to an upper triangle of H-pair matrices,
one number per (a,b), before exchange symmetry. Actual workspace also
includes active channels, CG vectors, overlap projections and RI factors.
"""
import argparse
import os
import resource
import time

import numpy as np
from pyscf import gto, mcscf, scf
from pyscf.fci import cistring
from scipy.sparse.linalg import LinearOperator, cg

from electrolites.dlpno_nevpt2 import dlpno_nevpt2
from electrolites.mrpt2_ref import Reference


def dimers(size):
    atom = []
    for i in range(size):
        r = .65 if i == 0 else .37
        atom.extend([('H', [i*3.9, 0., z]) for z in (-r, r)])
    mol = gto.M(atom=atom, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-jkfit').run(conv_tol=1e-11)
    mc = mcscf.CASCI(mf, 2, 2).density_fit(auxbasis='cc-pvdz-jkfit')
    mc.kernel()
    if not mf.converged or not mc.converged:
        raise RuntimeError('unconverged reference')
    return mc


def study(sizes, detail):
    print('H2   AO method    E2/Eh         abs error   pairs  H slots   seconds')
    for n in sizes:
        mc = dimers(n)
        settings = [('full', dict(t_cut_do=0, t_cut_pno=0, t_cut_mkn=0))]
        if detail:
            settings.extend([('mkn', dict(t_cut_do=0, t_cut_pno=0)),
                             ('pao', dict(t_cut_mkn=0, t_cut_pno=0)),
                             ('pno', dict(t_cut_do=0, t_cut_mkn=0))])
        settings.extend([('local', {}), ('screen', dict(t_cut_doij=1e-5))])
        for tag, opts in settings:
            start = time.perf_counter()
            r = dlpno_nevpt2(mc, **opts)
            elapsed = time.perf_counter() - start
            if tag == 'full':
                ref = r.e_corr
            count = sum(rank**2 for _, rank in r.ranks['H'].values())
            print(f'{n:2d} {mc.mol.nao:4d} {tag:7s} {r.e_corr: .10f} '
                  f'{abs(r.e_corr-ref):10.2e} {len(r.ranks["H"]):6d} {count:8d} '
                  f'{elapsed:8.3f}', flush=True)
            if detail:
                print('  ' + ' '.join(f'{k} {v:.4f}' for k, v in r.timings.items()))
                print(f'  RSS high water {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss} KiB')


def hydrogen_chain():
    atom = ('H 0 0 0; H 0 0 .78; H .2 0 1.87; H .1 .1 2.65; '
            'H .2 0 3.77; H 0 0 4.56; H .1 0 5.77; H 0 0 6.54')
    mol = gto.M(atom=atom, basis='sto-3g', verbose=0)
    return mcscf.CASCI(scf.RHF(mol).run(conv_tol=1e-12), 4, 4).run()


def uncontracted(mc):
    """Solve Q(H_D - E0)Q in the entire determinant complement of the CAS."""
    ref = Reference(mc.mol, mc.mo_coeff, mc.ci, mc.ncore, mc.ncas, mc.nelecas)
    core = (1 << ref.ncore) - 1

    def inside(ne):
        bits = cistring.make_strings(range(ref.norb), ne)
        return ((bits & core) == core) & ((bits >> (ref.ncore + ref.ncas)) == 0)
    q = (~np.outer(inside(ref.nelec[0]), inside(ref.nelec[1]))).ravel()
    v = ref.full_space().apply_2e(ref.h1, ref.eri, ref.c0).ravel()[q]

    def apply(x):
        t = np.zeros(q.size)
        t[q] = x
        return ref.h0_dyall(t)[0][q]
    a = LinearOperator((len(v), len(v)), matvec=apply, dtype=float)
    x, info = cg(a, -v, rtol=1e-12)
    if info or np.linalg.norm(apply(x) + v) > 1e-10:
        raise RuntimeError('unconverged determinant control')
    return float(x @ v)


def contraction_study():
    mc = hydrogen_chain()
    print(f'H8 uncontracted {uncontracted(mc):.12f}')
    print('   metric   PNO cut      projected      corrected')
    for thresh, cut in [(1e-10, 0.), (1e-4, 0.)] + [
            (1e-6, c) for c in (0., 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)]:
        r = dlpno_nevpt2(mc, t_cut_do=0, t_cut_pno=cut, thresh=thresh)
        print(f'{thresh:9.1e} {cut:9.1e} {sum(r.projected.values()): .12f} {r.e_corr: .12f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sizes', nargs='*', type=int, default=[4, 8, 12, 16])
    parser.add_argument('--detail', action='store_true')
    args = parser.parse_args()
    if args.detail:
        print('OMP_NUM_THREADS', os.getenv('OMP_NUM_THREADS'))
        contraction_study()
    study(args.sizes, args.detail)
