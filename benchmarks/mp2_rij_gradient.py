"""RI-J, direct-exchange SCF and RI-MP2 gradients versus independent energies."""
import argparse
import json

import numpy as np
from pyscf import dft, gto, scf

from .mp2_ri_motion import PAIR, _diff, direction
from .mp2_ri_vcd import fitted

REFS = ('RHF', 'UHF', 'ROHF', 'RKS', 'UKS')
J = 'def2-universal-jfit'
JK = 'def2-universal-jkfit'


def molecule(kind, triplet=False):
    spin = int(kind in ('UHF', 'ROHF', 'UKS'))
    if triplet and not spin:
        raise ValueError('triplet CH2 needs an open-shell reference')
    if triplet:
        spin = 2
    atom = ('O', 'N', 'C')[spin]
    return gto.M(atom=f'{atom} .05 .1 0; H 0 .75 .61; H .11 -.82 .63', spin=spin,
                 basis='6-31g', verbose=0)


def reference(mol, kind, fit, xc, seed=None, field=None, grid=None):
    """Solve the requested parent from scratch at each displacement."""
    if kind.endswith('KS'):
        mf = getattr(dft, kind)(mol, xc=xc)
        mf.grids.atom_grid = (65, 302)
        mf.grids.prune = None
        if grid is not None:
            mf.grids.coords, mf.grids.weights = grid
    else:
        mf = getattr(scf, kind)(mol)
    if fit != 'exact':
        mf = mf.density_fit(J if fit == 'j' else JK, only_dfj=fit == 'j')
    if field is not None:
        hcore = mf.get_hcore()+field
        mf.get_hcore = lambda *args: hcore
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-13, 1.e-10, 200
    mf.chkfile = None
    mf.kernel(dm0=seed)
    if not mf.converged:
        raise RuntimeError('SCF failed to converge')
    return mf


def correlation(mf, frozen, os, ss):
    """Canonical spin energies from independently fitted AO quartets."""
    m = mf.mol
    no = m.nelec
    singles = 0.
    if mf.istype('ROHF'):
        f = mf.get_fock()
        eps, coeff = [], []
        for matrix, n in zip((f.focka, f.fockb), no, strict=True):
            c = mf.mo_coeff
            fm = c.T @ matrix @ c
            eo, u = np.linalg.eigh(fm[:n, :n])
            ev, v = np.linalg.eigh(fm[n:, n:])
            ov = u[:, frozen:].T @ fm[:n, n:] @ v
            singles += np.sum(ov**2/(eo[frozen:, None]-ev))
            eps.append(np.concatenate((eo, ev)))
            coeff.append(np.hstack((c[:, :n] @ u, c[:, n:] @ v)))
    elif mf.mo_coeff.ndim == 2:
        eps, coeff = [mf.mo_energy]*2, [mf.mo_coeff]*2
    else:
        eps, coeff = mf.mo_energy, mf.mo_coeff
    g = fitted(m, PAIR)
    delta = [e[frozen:n, None]-e[n:] for n, e in zip(no, eps, strict=True)]

    def block(s, t):
        a, b = no[s], no[t]
        x = np.einsum('pqrs,pi,qa,rj,sb->iajb', g, coeff[s][:, frozen:a], coeff[s][:, a:],
                      coeff[t][:, frozen:b], coeff[t][:, b:], optimize=True)
        den = delta[s][:, :, None, None]+delta[t]
        left = .5*(x-x.swapaxes(1, 3)) if s == t else x
        return np.vdot(left, x/den)
    return float(singles+os*block(0, 1)+ss*(block(0, 0)+block(1, 1)))


def numerical(mf, kind, fit, xc, frozen, os, ss, step, matrix):
    m = mf.mol
    v, d = direction(m), mf.make_rdm1()
    # Match dfmp2_grad's fixed XC quadrature at the central geometry.
    grid = (mf.grids.coords, mf.grids.weights) if kind.endswith('KS') else None

    def energies(n, field=None):
        r = reference(n, kind, fit, xc, seed=d, field=field, grid=grid)
        return r.e_tot, correlation(r, frozen, os, ss)

    def displace(t):
        return energies(m.set_geom_(m.atom_coords()+t*v, unit='Bohr', inplace=False))

    def probe(t):
        return energies(m, t*matrix)

    a, b = _diff(displace, step)
    c, e = _diff(probe, step)
    return float(a), float(b), float(c+e)


def exchange_error(kind='UHF', step=.0008, triplet=False):
    """Predict the old gradient error by changing only the K derivative.

    Hold the SCF and correlation densities fixed in the AO basis. Use
    independent PySCF native densities and the same SCS defaults as check().
    """
    from pyscf.mp import dfmp2_native, dfump2_native

    m = molecule(kind, triplet)
    mf = reference(m, kind, 'j', None)
    v = direction(m)
    cls = {'RHF': dfmp2_native.SCSDFRMP2, 'UHF': dfump2_native.SCSDFUMP2}[kind]
    mp = cls(mf, frozen=1, auxbasis=PAIR)
    mp.cphf_tol, mp.cphf_max_cycle = 1.e-11, 100
    mp.kernel()
    d = np.asarray(mf.make_rdm1())
    p = mp.make_rdm1(relaxed=True, ao_repr=True)-d
    if d.ndim == 2:
        d, p = np.stack([.5*d]*2), np.stack([.5*p]*2)

    def error(t):
        n = m.set_geom_(m.atom_coords()+t*v, unit='Bohr', inplace=False)
        delta = fitted(n, J)-n.intor('int2e')
        k = np.einsum('pqrs,xqr->xps', delta, d)
        return -.5*np.vdot(d, k), -np.vdot(p, k)

    scf, corr = _diff(error, step)
    return dict(kind=kind, scf=float(scf), corr=float(corr), total=float(scf+corr))


def device(mf, kind, frozen, os, ss):
    """Transport tight CPU orbitals to the GPU and compute the analytic responses."""
    import electrolites
    electrolites.patch('fastdfj')
    electrolites.enable('dfmp2_grad')
    import cupy as cp
    from gpu4pyscf.mp import dfmp2, dfump2
    from electrolites.dfromp2 import DFROMP2

    gpu = mf.to_gpu()
    if getattr(mf, 'only_dfj', False) != getattr(gpu, 'only_dfj', False):
        raise RuntimeError('SCF fit lost in to_gpu')
    cls = DFROMP2 if kind == 'ROHF' else (dfump2.DFUMP2 if mf.mol.spin else dfmp2.DFMP2)
    mp = cls(gpu, frozen=frozen, auxbasis=PAIR)
    mp.ps, mp.pt = os, ss
    mp.kernel()
    if kind == 'ROHF':
        e = mp.e_corr
        parent = mp._umf
    else:
        e = os*mp.e_corr_os+ss*mp.e_corr_ss
        parent = gpu
    d = cp.asnumpy(mp.make_rdm1_relaxed(ao_repr=True, z_tol=1.e-10))
    if d.ndim == 3:
        d = d.sum(axis=0)
    g = mp.Gradients()
    g.z_tol = 1.e-10
    total = cp.asnumpy(g.kernel())
    # In DFROMP2 the semicanonical parent retains both occupied spin
    # spaces and their energy-weighted density for the SCF contribution.
    ref = parent.nuc_grad_method()
    if kind.endswith('KS'):
        ref.grid_response = False
    scf_gradient = cp.asnumpy(ref.kernel())
    return float(e), d, total, scf_gradient, bool(getattr(parent, 'only_dfj', False))


def check(kind='UHF', fit='j', frozen=1, *, xc='b3lyp', os=1.2, ss=1/3, step=.0008,
          triplet=False):
    m = molecule(kind, triplet)
    mf = reference(m, kind, fit, xc)
    ep = correlation(mf, frozen, os, ss)
    matrix = np.einsum('x,xpq->pq', [.53, -.72, .28], m.intor('int1e_r', 3))
    ehf, ec, dm = numerical(mf, kind, fit, xc, frozen, os, ss, step, matrix)
    e, d, total, scf_gradient, only_j = device(mf, kind, frozen, os, ss)
    v = direction(m)
    grad = np.vdot(v, total)
    out = dict(kind=kind, fit=fit, frozen=frozen, xc=xc if kind.endswith('KS') else None,
               spin=m.spin, os=os, ss=ss, step=step,
               only_j=only_j, energy=abs(e-ep), density=abs(float(np.vdot(matrix, d))-dm),
               reference=ehf, correlation=ec, grad=float(grad), total=float(abs(grad-ehf-ec)),
               translation=float(abs(total.sum(axis=0)).max()))
    dhf = np.vdot(v, scf_gradient)
    out.update(scf=float(abs(dhf-ehf)), corr=float(abs(grad-dhf-ec)))
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--kind', choices=REFS, default='UHF')
    cli.add_argument('--fit', choices=['exact', 'jk', 'j'], default='j')
    cli.add_argument('--frozen', type=int, default=1)
    cli.add_argument('--xc', default='b3lyp')
    cli.add_argument('--os', type=float, default=1.2)
    cli.add_argument('--ss', type=float, default=1/3)
    cli.add_argument('--step', type=float, default=.0008)
    cli.add_argument('--triplet', action='store_true', help='use triplet CH2')
    cli.add_argument('--exchange-error', action='store_true',
                     help='isolate a fitted exchange derivative at fixed density (CPU, RHF/UHF)')
    args = vars(cli.parse_args())
    if args.pop('exchange_error'):
        if args['kind'] not in ('RHF', 'UHF'):
            cli.error('--exchange-error requires --kind RHF or UHF')
        out = exchange_error(args['kind'], args['step'], args['triplet'])
    else:
        out = check(**args)
    print(json.dumps(out, allow_nan=False))
