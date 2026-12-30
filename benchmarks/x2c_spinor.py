"""Checks of spinor Dirac-Coulomb mean fields, gradients and stability.

    python -m benchmarks.x2c_spinor [--gpu]
    python -m benchmarks.x2c_spinor --label Br [--gpu]
"""
import argparse
import json
import time

import numpy as np
import scipy.linalg as la
from pyscf import gto, lib, scf

from electrolites import x2c_spinor as sp
from electrolites._population import host
from . import x2c_coulomb as ref, x2c_gradient as base


def _max(a):
    return float(np.max(abs(a)))


def molecule(label):
    if label in ('cluster', 'water', 'lih', 'oh', 'nh2', 'ph2'):
        return base.system(label)
    if label in ('pair', 'one'):
        m = ref.cluster()
        m.charge, m.spin = ((0, 0) if label == 'pair' else (3, 1))
        return m.build(False, False)
    if label == 'Xe':
        return gto.M(atom='Xe 0 0 0', basis='ano-rcc@6s5p3d',
                     nucmod=gto.mole.dyall_nuc_mod, verbose=0)
    if label not in ('Cl', 'Br', 'I'):
        raise ValueError(label)
    z = 1.83 if label == 'I' else 1.62
    return gto.M(atom=f'{label} .1 -.13 .2; H -.21 .03 {z}',
                 basis={label: 'cc-pvdz-dk' if label != 'I' else 'ano-rcc@6s5p3d',
                        'H': 'cc-pvdz-dk'}, nucmod=gto.mole.dyall_nuc_mod, verbose=0)


def integrals(mol, *, gpu=False):
    """Explicit complex spherical spinor tensors, including both mixed blocks."""
    c = lib.param.LIGHT_SPEED
    system = sp._System(*sp.fixed._helper(mol, False, c, gpu, np.zeros(3), np.zeros(3)),
                        mol.max_memory)
    xp, m = system.xp, system.m
    s = np.vstack(mol.sph2spinor_coeff())
    u = la.block_diag(s, s/(2*c))
    v = la.solve(host(system.ao), u)
    h = v.conj().T @ host(system.h) @ v
    g = np.zeros((2*m,)*4, dtype=complex)
    ll, ss = slice(None, m), slice(m, None)
    g[ll, ll, ll, ll] = mol.intor('int2e_spinor')
    g[ss, ss, ll, ll] = mol.intor('int2e_spsp1_spinor')
    g[ll, ll, ss, ss] = g[ss, ss, ll, ll].transpose(2, 3, 0, 1)
    g[ss, ss, ss, ss] = mol.intor('int2e_spsp1spsp2_spinor')
    rng = np.random.default_rng(428)
    w = la.block_diag(s, s)
    errors = []
    for a, b in ((ll, ll), (ll, ss), (ss, ss), (slice(None), slice(None))):
        d = np.zeros((2*m, 2*m), dtype=complex)
        shape = d[a, b].shape
        d[a, b] = rng.normal(size=shape)+1j*rng.normal(size=shape)
        d = d+d.conj().T
        j, k = system.g.jk(xp.asarray(w @ d @ w.conj().T))
        j0 = np.einsum('ijkl,lk->ij', g, d)
        k0 = np.einsum('ijkl,jk->il', g, d)
        errors.append([_max(w.conj().T @ host(j) @ w-j0),
                       _max(w.conj().T @ host(k) @ w-k0)])
    return dict(gpu=gpu, h=_max(h-scf.dhf.get_hcore(mol)),
                overlap=_max(v.conj().T@v-scf.dhf.get_ovlp(mol)),
                jk=errors, maximum=float(np.max(errors)))


def efg_fd(x, atom=0, step=.002):
    """Differentiate the expectation of an independent Gaussian test potential."""
    mol = x.mol
    w = np.vstack(mol.sph2spinor_coeff())
    u = la.block_diag(w, w)
    d = u.conj().T @ host(x.rkb_density) @ u
    zeta = mol._env[mol._atm[atom, gto.PTR_ZETA]]

    def value(r):
        with mol.with_rinv_origin(mol.atom_coord(atom)+r), mol.with_rinv_zeta(zeta):
            h = la.block_diag(mol.intor('int1e_rinv_spinor'),
                              mol.intor('int1e_sprinvsp_spinor'))
        return np.einsum('ij,ji->', h, d).real

    def estimate(h):
        e = h*np.eye(3)
        t = np.zeros((3, 3))
        for j in range(3):
            for i in range(j+1):
                t[i, j] = t[j, i] = (value(e[i]+e[j])+value(-e[i]-e[j])
                                      - value(e[i]-e[j])-value(e[j]-e[i]))/(4*h*h)
        return t

    coarse, fine = estimate(step), estimate(step*.5)
    q = x.efg([atom])[0]
    exact = -q['V_el']-np.eye(3)*(4*np.pi/3.)*q['rho0']
    return dict(coarse=_max(coarse-exact), fine=_max(fine-exact),
                error=_max((4*fine-coarse)/3.-exact))


def translation(label, *, gpu=False):
    m = molecule(label)
    x = sp.solve(m, gpu=gpu)
    start = time.perf_counter()
    a = x.gradient(translation=False, components=True)
    elapsed = time.perf_counter()-start
    start = time.perf_counter()
    b = x.gradient(components=True)
    reduced = time.perf_counter()-start
    return dict(label=label, gpu=gpu, elapsed=elapsed, reduced=reduced,
                energy=x.e_tot, difference=_max(a.interaction-b.interaction),
                force=_max(a.total.sum(axis=0)), gradient=b.total.tolist())


def solve(label, *, gpu=False, fields=False, gradient=True):
    m = molecule(label)
    c = 12. if label in ('pair', 'one') else lib.param.LIGHT_SPEED
    field = ref.DIRECTION*(.01 if fields else 0.)
    x = sp.solve(m, gpu=gpu, field=field, origin=ref.ORIGIN, light_speed=c)
    mu = x.dipole()
    q = x.efg([0])[0]
    row = dict(label=label, n=m.nao, gpu=gpu, fields=fields, e=x.e_tot, e2=x.e_two,
               residual=x.residual, gap=x.gap, projection=x.projection_error,
               mu=mu.tolist(), rho=q['rho0'], efg=q['V'].tolist(), cycles=x.cycles,
               kramers=x.time_reversal_error, workspace=x.workspace_mb, newton=x.newton_steps)
    if x.paired:
        row['splitting'] = _max(np.diff(host(x.mo_energy).reshape(-1, 2), axis=1))
    if gradient:
        g = x.gradient()
        row['gradient'] = g.tolist()
        row['force'] = _max(g.sum(axis=0)+m.charge*field)
        row['torque'] = _max(np.cross(m.atom_coords()-ref.ORIGIN, g).sum(axis=0)
                             + np.cross(mu, field))
    if c == lib.param.LIGHT_SPEED and not fields and not m.cart:
        dhf = scf.dhf.DHF(m)
        dhf.with_ssss = True
        dhf.with_gaunt = dhf.with_breit = False
        dhf.run(conv_tol=1.e-11, conv_tol_grad=3.e-8, max_cycle=120)
        row['converged'] = bool(dhf.converged)
        if dhf.converged:
            row['dhf'] = dhf.e_tot
            row['difference'] = abs(x.e_tot-dhf.e_tot)
            if gradient:
                row['grad_difference'] = _max(g-dhf.nuc_grad_method().kernel())
    return row


def spectrum(m):
    """Count the two branches of the independent DHF *core* in the default subspace."""
    dhf = scf.dhf.DHF(m)
    s = dhf.get_ovlp()
    x = dhf.check_linear_dependency(s)
    h = dhf.get_hcore()
    e = la.eigvalsh(x.conj().T@h@x)
    n = int(np.count_nonzero(e < -lib.param.LIGHT_SPEED**2))
    occ = np.flatnonzero(dhf.get_occ(e))
    return dict(smin=float(la.eigvalsh(s)[0]), full=len(s), retained=len(e),
                negative=n, first=int(occ[0]), lowest=float(e[n]), occupied=float(e[occ[0]]))


def full_rkb(s, verbose=None):
    """A per-instance Cholesky orthogonalizer retaining both RKB partners."""
    c = la.cholesky(s)
    return la.solve_triangular(c, np.eye(len(c)))


def matched(label, *, gpu=False, axis=None, stabilize=False):
    """Pass the occupied spinors as a full four-component PySCF starting density."""
    m = molecule(label)
    if m.cart:
        raise ValueError('DHF control requires spherical AOs')
    if axis is None:
        x = sp.solve(m, gpu=gpu)
    else:
        x = sp.scan_axes(m, axes=[axis], gpu=gpu, conv_tol_grad=1.e-8)['lowest']
    if stabilize:
        search = x.stabilize(conv_tol_grad=2.e-10)
        x = search['state']
    w = np.vstack(m.sph2spinor_coeff())
    u = la.block_diag(w, w * (2*lib.param.LIGHT_SPEED))
    d0 = u.conj().T @ host(x.rkb_density) @ u
    dhf = scf.dhf.DHF(m)
    dhf.with_ssss = True
    dhf.with_gaunt = dhf.with_breit = False
    dhf.check_linear_dependency = full_rkb
    dhf.direct_scf_tol = 1.e-14
    dhf.run(d0, conv_tol=1.e-11, conv_tol_grad=3.e-8, max_cycle=20)
    s = dhf.get_ovlp()
    row = dict(label=label, gpu=gpu, axis=axis, e=x.e_tot, residual=x.residual,
               cycles=x.cycles, newton=x.newton_steps, converged=bool(dhf.converged),
               metric=_max(d0 @ s @ d0-d0), default=spectrum(m))
    if stabilize:
        row.update(history=search['history'], unresolved=search['curvature']['unresolved'])
    if dhf.converged:
        g = x.gradient()
        row.update(dhf=dhf.e_tot, difference=abs(x.e_tot-dhf.e_tot),
                   grad_difference=_max(g-dhf.nuc_grad_method().kernel()),
                   density_norm=float(np.linalg.norm((dhf.make_rdm1()-d0) @ s)))
    return row


def finite(label, *, gpu=False, field=True, directional=False, step=.001):
    """Closed, odd and one-electron geometries, with all orbitals reoptimized."""
    m = molecule(label)
    c = 12. if label in ('one', 'pair') else lib.param.LIGHT_SPEED
    origin = ref.ORIGIN
    f = ref.DIRECTION*(.01 if field else 0.)
    opt = dict(origin=origin, gpu=gpu, light_speed=c, conv_tol=1.e-12, conv_tol_grad=2.e-9)
    x = sp.solve(m, field=f, **opt)
    g = x.gradient()
    mu = x.dipole()
    opt.update(dm0=x.density)
    if directional:
        q = np.random.default_rng(984).normal(size=(1, m.natm, 3))
        q /= np.linalg.norm(q)
    else:
        q = np.eye(m.natm*3).reshape(-1, m.natm, 3)

    def value(vec):
        return sp.solve(base.displaced(m, vec), field=f, **opt).e_tot

    def electronic(vec):
        return sp.solve(m, field=f+vec, **opt).e_tot

    def diff(h):
        return np.r_[[((value(h*v)-value(-h*v))/(2*h)) for v in q],
                     [(electronic(h*v)-electronic(-h*v))/(2*h) for v in np.eye(3)]]

    exact = np.r_[np.einsum('aij,ij->a', q, g), -mu]
    coarse, fine = diff(step), diff(step/2.)
    delta = (4*fine-coarse)/3.-exact
    return dict(label=label, gpu=gpu, n=m.nao, c=c, field=field, e=x.e_tot, dipole=mu.tolist(),
                nscf=4*len(exact), coarse=_max(coarse-exact), fine=_max(fine-exact),
                error=_max(delta[:-3]), electric=_max(delta[-3:]),
                force=_max(g.sum(axis=0)+m.charge*f),
                torque=_max(np.cross(m.atom_coords()-origin, g).sum(axis=0)+np.cross(mu, f)),
                projection=x.projection_error, residual=x.residual)


def scan(*, gpu=False):
    """A time-even field with different solutions for inequivalent spin axes."""
    opts = dict(light_speed=12., field=(.01, -.02, .02), gpu=gpu,
                conv_tol=1.e-13, conv_tol_grad=2.e-10)
    result = sp.scan_axes(molecule('cluster'), **opts)
    rows = []
    for a, x in zip('xyz', result['states'], strict=True):
        curv = x.stability()
        rows.append(dict(axis=a, e=x.e_tot, cycles=x.cycles, steps=x.newton_steps,
                         residual=x.residual, electronic=curv['electronic'][:3].tolist(),
                         fixed=curv['fixed'][:3].tolist(), unstable=curv['unstable'],
                         symmetry=curv['symmetry_error']))
    return dict(label='scan', gpu=gpu, spread=float(np.ptp(result['energies'])), states=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label', choices=['pair', 'one', 'cluster', 'lih', 'water', 'oh',
                                            'nh2', 'ph2', 'Cl', 'Br', 'I', 'Xe'])
    for name in ('gpu', 'finite', 'field', 'directional', 'scan', 'matched', 'stabilize'):
        parser.add_argument('--'+name, action='store_true')
    parser.add_argument('--translation', action='store_true')
    args = parser.parse_args()
    if args.translation:
        row = translation(args.label or 'Cl', gpu=args.gpu)
    elif args.scan:
        row = scan(gpu=args.gpu)
    elif args.matched or args.stabilize:
        row = matched(args.label or 'oh', gpu=args.gpu, stabilize=args.stabilize)
    elif args.finite:
        row = finite(args.label or 'pair', gpu=args.gpu, field=args.field,
                     directional=args.directional)
    elif args.label:
        row = solve(args.label, gpu=args.gpu, fields=args.field)
    else:
        x = sp.solve(molecule('pair'), light_speed=12., gpu=args.gpu)
        row = dict(integrals=integrals(molecule('cluster'), gpu=args.gpu), efg=efg_fd(x))
    print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
