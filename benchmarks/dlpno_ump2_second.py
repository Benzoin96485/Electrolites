"""Spin-resolved local UMP2 field curvature, canonical and finite-field controls."""
import argparse
import numpy as np
from pyscf import gto, scf

from electrolites import mp2_polar, multipole
from electrolites.dlpno_ump2 import DLPNO_UMP2, exact_options, tighten

AUX = 'def2-svp-ri'
TIGHT = dict(R_CONVERGENCE=1.e-11, E_CONVERGENCE=1.e-13, MAXITER=200)
PROBE = np.array([.3, .5, .8])
RADICAL = 'N 0 0 0; H 0 .8 .62; H .05 -.82 .6'
DIMER = RADICAL+'; H .1 .2 6.1; H .3 .8 6.5'


def solve(atom=RADICAL, *, fit=None, full=False, frozen=True, scaled=False, spin=1,
          cutoff=1.e-5, basis='6-31g', backend='cpu', xc=None, grid=1):
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    if xc is None:
        mf = scf.UHF(mol)
    else:
        from pyscf import dft
        mf = dft.UKS(mol, xc=xc)
        mf.grids.level = grid
        mf.small_rho_cutoff = 0.
        mf.direct_scf_tol = 1.e-15
    if fit:
        mf = mf.density_fit(auxbasis='weigend', only_dfj=fit == 'J')
    mf.run(conv_tol=1.e-11, max_cycle=200)
    tighten(mf, tol=1.e-12)
    options = exact_options() if full else dict(T_CUT_PNO=cutoff)
    if atom == DIMER and not full:
        options.update(T_CUT_DO_IJ=.01, T_CUT_PRE=1.e-4)
    if scaled:
        options.update(c_os=1.2, c_ss=1/3)
    mp = DLPNO_UMP2(mf, auxbasis=AUX, frozen_core=frozen, backend=backend, **options, **TIGHT)
    mp.kernel()
    return mp


def canonical(backend='numpy', **kw):
    mp = solve(full=True, **kw)
    z = mp.field_hessian(backend=backend)
    ref = mp2_polar.polarizability(mp.mf, c_os=mp.c_os, c_ss=mp.c_ss, frozen=mp.ncore, auxbasis=AUX)
    alpha = np.max(abs(z.total+ref['polarizability']))
    mu = np.max(abs(z.gradient+ref['dipole']-mp.mol.atom_charges() @ mp.mol.atom_coords()))
    print('complete', backend, kw, 'max alpha', alpha, 'dipole', mu, flush=True)
    return alpha, mu


def check(mp, backend='numpy', step=.0005, dipole=True):
    """Four finite fields along one direction, keeping the original selection."""
    mol, v = mp.mol, PROBE
    with mol.with_common_orig((0., 0., 0.)):
        probe = np.einsum('x,xij->ij', v, mol.intor_symmetric('int1e_r', comp=3))
    z = mp.field_hessian(probe, backend=backend)
    keys = list(z.components)
    nuclear = mol.atom_charges() @ mol.atom_coords() @ v

    def at(t):
        if t == 0.:
            a = mp
        else:
            mf = multipole.with_field(mp.mf, efield=t*v)
            mf.set(conv_tol=1.e-11, max_cycle=200).kernel(mp.mf.make_rdm1())
            a = mp.copy_for(tighten(mf, tol=1.e-12))
            a.kernel()
        out = []
        for k in keys:
            if k == 'reference':
                out.append(a.mf.e_tot+t*nuclear)
            else:
                label, component = k.split('.')
                scale = a.c_os if label == 'ab' else a.c_ss
                out.append(scale*a.spin_components[label][component])
        if dipole:
            out.append(-a.dipole() @ v+nuclear)
        return np.array(out)

    zero, p, m, q, r = [at(i*step) for i in (0, 1, -1, 2, -2)]
    slope = (8*(p-m)-q+r)/(12*step)
    second = (16*(p+m)-30*zero-q-r)/(12*step**2)
    diff = []
    print('local', backend, 'pairs', len(mp.pair), 'distant', len(mp.selection.distant),
          'step', step, flush=True)
    for i, k in enumerate(keys):
        x, y = z.gradients[k][0], z.components[k][0, 0]
        e1, e2 = abs(x-slope[i]), abs(y-second[i])
        diff.append((e1, e2))
        print(k, y, 'errors', e1, e2, flush=True)
    adjoint = None
    if dipole:
        adjoint = abs(z.total[0, 0]-slope[-1])
        print('adjoint first', abs(z.gradient[0]-zero[-1]), 'second', adjoint, flush=True)
    return z, np.asarray(diff), adjoint


def peroxide(backend='numpy', scan=False):
    """Return to the archived CH3OO case where the finite field was noisy."""
    import json
    from benchmarks.dlpno_ump2 import DATA, setup
    mf, options = setup(json.loads(DATA.read_text())['ch3oo']['input'])
    tighten(mf, tol=1.e-11)
    value = mp2_polar.polarizability(mf, frozen=3, **options)['polarizability']
    print('canonical isotropic', np.trace(value)/3, flush=True)
    for level in ('loose', 'normal', 'tight'):
        mp = DLPNO_UMP2(mf, pno=level, **options, **TIGHT)
        z = mp.field_hessian(backend=backend)
        print(level, 'trace/3', -np.trace(z.total)/3, 'error',
              -np.trace(z.total+value)/3, 'pairs', len(mp.pair), 'distant',
              len(mp.selection.distant), 'energy error',
              max(max(x['energy_errors'].values()) for x in z.diagnostics), flush=True)
        if scan and level == 'loose':
            for h in (1.e-3, 1.e-4, 1.e-5, 1.e-6):
                values = []
                for v in np.eye(3):
                    dipoles = []
                    for sign in (1, -1):
                        f = multipole.with_field(mf, efield=sign*h*v)
                        f.set(conv_tol=1.e-11, max_cycle=200).kernel(mf.make_rdm1())
                        q = mp.copy_for(tighten(f, tol=1.e-11))
                        dipoles.append(q.dipole() @ v)
                    values.append((dipoles[0]-dipoles[1])/(2*h))
                print('step', h, 'trace/3', np.mean(values), flush=True)
        for x in z.diagnostics:
            i, j = x['indices']
            if i == j:
                print(level, i, -z.total[i, i], x.get('pno_motion'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', default='numpy', choices=('numpy', 'cupy'))
    parser.add_argument('--peroxide', action='store_true')
    parser.add_argument('--scan', action='store_true')
    args = parser.parse_args()
    backend = args.backend
    if args.peroxide:
        peroxide(backend, args.scan)
        raise SystemExit
    canonical(backend)
    canonical(backend, fit='J', scaled=True)
    canonical(backend, fit='JK', frozen=False)
    check(solve(), backend)
    check(solve(fit='JK', frozen=False, scaled=True), backend)
    check(solve(atom=DIMER), backend)
