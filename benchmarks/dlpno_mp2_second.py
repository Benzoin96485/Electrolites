"""Check analytic, component-resolved RHF local MP2 field curvatures."""
import argparse
import numpy as np
from pyscf import gto, scf

from benchmarks.triplet_grad import _polish
from electrolites import dlpno_field, mp2_polar
from electrolites.dlpno.reference_cpu import CPUDLPNO

WATER = 'O 0 0 0; H 0 .76 .59; H .07 -.75 .57'
DIMER = 'H 0 0 0; H .03 .1 .78; H .25 4.4 0; H .61 4.5 .68'
AUX = 'cc-pvdz-ri'
COMMON = dict(E_CONVERGENCE=1.e-11, R_CONVERGENCE=1.e-10, MAXITER=180)
FULL = dict(T_CUT_PNO_MP2=0., T_CUT_DO=0., T_CUT_MKN=0., T_CUT_PRE=0.,
            T_CUT_DO_IJ=-1., T_CUT_PAIRS_MP2=0., MIN_PNOS=10000, F_CUT=0.)
TRUNC = dict(T_CUT_PNO_MP2=1.e-5, T_CUT_TRACE_MP2=0., T_CUT_ENERGY_MP2=0., MIN_PNOS=1, F_CUT=1.e-4)
CASES = {'truncated': (WATER, TRUNC), 'eliminated': (WATER, dict(TRUNC, T_CUT_PAIRS_MP2=.5)),
         'semi': (WATER, dict(TRUNC, LMP2_MODE='semicanonical')),
         'distant': (DIMER, dict(TRUNC, T_CUT_DO_IJ=.2, T_CUT_PRE=.1))}


def system(atom=WATER, *, basis='6-31g', fitted=False, potential=None):
    mol = gto.M(atom=atom, basis=basis, verbose=0, parse_arg=False)
    mf = scf.RHF(mol)
    if fitted:
        mf = mf.density_fit(auxbasis='weigend', only_dfj=fitted == 'J')
    if potential is not None:
        h = mf.get_hcore() + potential
        mf.get_hcore = lambda *args: h
    mf.conv_tol, mf.conv_tol_grad = 1.e-11, 1.e-8
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('RHF did not converge')
    _polish(mf)
    return mf


def solve(mf, opts, frozen=True):
    d = CPUDLPNO(mf, triples=None, auxbasis=AUX, frozen_core=frozen, verbose=0,
                 **COMMON, **opts)
    d.stop_after = 'mp2'
    d.kernel()
    return d


def canonical(backend='numpy', **kwargs):
    mf = system(**kwargs)
    d = solve(mf, FULL)
    h = dlpno_field.hessian(d, backend=backend)
    ref = mp2_polar.polarizability(mf, frozen=d.orb.ncore, auxbasis=AUX)
    da = np.max(abs(h.total + ref['polarizability']))
    dh = np.max(abs(h.components['reference'] + ref['scf_polarizability']))
    print('full', kwargs, 'total / HF', da, dh, flush=True)
    return da, dh


def topology(d):
    """Discrete decisions must agree before comparing response to energies."""
    pairs = tuple((tuple(pair), len(e), tuple(pao), tuple(aux))
                  for pair, e, pao, aux in zip(d.pl.pairs, d.e_pno, d.pao, d.ribfs))
    fmask = abs(d.orb.F_lmo) > d.opt['F_CUT']
    return pairs, tuple(fmask.ravel())


def displaced(case, backend='numpy', step=8.e-4, *, basis='6-31g', fitted=False):
    """Richardson extrapolation with all orbital and local steps redone."""
    atom, opts = CASES[case]
    mf = system(atom, basis=basis, fitted=fitted)
    d = solve(mf, opts)
    v = np.einsum('x,xij->ij', [.32, -.28, .83], mf.mol.intor('int1e_r', comp=3))
    h = dlpno_field.hessian(d, v, backend=backend)

    def values(t):
        z = solve(system(atom, basis=basis, fitted=fitted, potential=t*v), opts) if t else d
        if topology(z) != topology(d):
            raise ValueError(f'pair, domain, PNO rank or Fock coupling changed at {t}')
        return np.array([z.mf.e_tot if k == 'reference' else z.e[k] for k in h.components])

    center = values(0.)
    rows = []
    for t in (step, .5*step):
        p, m = values(t), values(-t)
        rows.append(np.stack([(p-m)/(2*t), (p+m-2*center)/t**2]))
    ref = (4*rows[1]-rows[0])/3
    calc = np.array([[float(z.ravel()[0]) for z in xs.values()]
                     for xs in (h.gradients, h.components)])
    for key, x, y, a, b in zip(h.components, calc.T, ref.T, *[abs(r-calc).T for r in rows]):
        print(case, key, 'analytic', *x, 'step errors', a[1], b[1], 'extrapolated', *abs(x-y), flush=True)
    return h, abs(calc-ref)


def branches(backend='numpy'):
    """Separate a change of cutoff mask from a change of stationary point."""
    from electrolites.dlpno.reference_cpu import boys_curvature, minimum_boys
    mf = system()
    v = np.einsum('x,xij->ij', [.32, -.28, .83], mf.mol.intor('int1e_r', comp=3))
    options = dict(TRUNC, F_CUT=1.e-5)
    d = solve(mf, options)
    t = dlpno_field.hessian(d, v, backend=backend)
    print('fixed couplings', t.components['lmp2_iter'])
    for step in (4.e-4, 2.e-4, 1.e-4):
        p, m = [solve(system(potential=s*v), options) for s in (step, -step)]
        f = p.orb.F_lmo[np.triu_indices(p.n, 1)]
        print(step, 'same decisions', topology(p) == topology(d) == topology(m),
              'Fij', f, 'apparent curvature', (p.e_lmp2 + m.e_lmp2 - 2*d.e_lmp2)/step**2)
    x = d.orb.C_lmo
    z, info = minimum_boys(mf.mol, x)
    other = solve(mf, dict(options, c_lmo=z))
    print('initial', boys_curvature(mf.mol, x)[0], d.e['lmp2'])
    print('minimum', info, other.e['lmp2'])
    if backend == 'cupy':
        from electrolites.dlpno_mp2 import DLPNO_MP2
        for lmo in (None, x, z):
            job = DLPNO_MP2(mf, auxbasis=AUX, c_lmo=lmo, **COMMON, **options)
            job.kernel()
            print('device parent', job.e['lmp2'], boys_curvature(mf.mol, job.solver.orb.C_lmo)[0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('numpy', 'cupy'), default='numpy')
    parser.add_argument('--branches', action='store_true')
    args = parser.parse_args()
    if args.branches:
        branches(args.backend)
        raise SystemExit
    for fit in (False, True, 'J'):
        canonical(args.backend, fitted=fit)
    for name in CASES:
        displaced(name, args.backend)
