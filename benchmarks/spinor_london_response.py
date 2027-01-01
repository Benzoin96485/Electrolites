"""External and nonrelativistic checks on the analytic field-dependent response."""
import argparse
import json
import time

import numpy as np
from pyscf import scf
from pyscf.data import nist
from scipy.linalg import block_diag

from electrolites import _spinor_field_eri as eri, _spinor_magnetic as mag
from electrolites import magnetizability as mg, nmr, spinor_london_response as sl, x2c_spinor
from electrolites._population import host
from .spinor_london import _eri
from .spinor_ssc import _state, _molecule


def fock(state, gauge, balance):
    """Differentiate both electrons with complete complex spherical spinor integrals."""
    sys, m = state._system, state.mol
    u = np.vstack(m.sph2spinor_coeff())
    u = block_diag(u, u)
    rng = np.random.default_rng(25)
    origin = np.array([.1, -.2, .3]) if gauge == 'common' else None
    mol = mag._anchored(m, origin)
    with mol.with_common_orig(np.zeros(3) if origin is None else origin):
        _, dg = _eri(mol, gauge == 'london', balance == 'rmb')
    x = rng.normal(size=u.shape)+1j*rng.normal(size=u.shape)
    errors = []
    for d in (host(state.rkb_density), x+x.conj().T):
        dr = u.conj().T @ d @ u
        jk = np.einsum('xijkl,lk->xij', dg-dg.transpose(0, 1, 4, 3, 2), dr)
        ref = u @ jk @ u.conj().T
        calc = eri.fock(sys, mol, origin, balance, sys.xp.asarray(d), sys.max_memory)
        errors.append(float(np.max(abs(ref-host(calc)))))
    return errors


def nonrelativistic(label, *, gpu=False, c=60.):
    """Finite-speed deviations and extrapolated limit vs London RHF."""
    m = _molecule(label)
    mf = scf.RHF(m).run(conv_tol=1.e-12, conv_tol_grad=5.e-10)
    if not mf.converged:
        raise ArithmeticError('RHF reference did not converge')
    a = mg.magnetizability(mf, tol=1.e-12)['total']
    b = nmr.shielding(mf, tol=1.e-12)['total']
    delta = []
    for speed in (c, 2*c, 4*c, 8*c):
        s = _state(label, gpu, speed)
        x = sl.kernel(s)
        delta.append([host(x.magnetizability)-a, host(x.ppm)*(nist.ALPHA*speed)**2-b])

    def maxima(row):
        return [float(np.max(abs(d))) for d in row]

    weights = np.linalg.solve((.25**np.arange(4))[None, :]**np.arange(4)[:, None],
                              np.array([1., 0., 0., 0.]))
    return dict(label=label, gpu=gpu, c=c, errors=list(map(maxima, delta)),
                extrapolated=maxima([sum(w*t for w, t in zip(weights, terms, strict=True))
                                     for terms in zip(*delta, strict=True)]),
                chi=float(np.trace(a)/3.), ppm=(np.trace(b, axis1=-2, axis2=-1)/3.).tolist())


def external(label, *, gpu=False):
    """Scale the two incident matrices together and check the external CPHF residual."""
    from pyscf.prop.nmr import dhf
    s = _state(label, gpu, None)
    mf = scf.DHF(s.mol.copy())
    mf.conv_tol, mf.conv_tol_grad = 1.e-13, 1.e-9
    mf.direct_scf_tol = 1.e-15
    mf.kernel()
    if not mf.converged:
        raise ArithmeticError('DHF reference did not converge')
    c, i, e = mf.mo_coeff, mf.mo_occ > 0, mf.mo_energy
    vind = dhf.gen_vind(mf, c, mf.mo_occ)
    out = dict(label=label, gpu=gpu, energy=s.e_tot-mf.e_tot)
    for g in ('common', 'london'):
        for b in ('rkb', 'rmb'):
            a = dhf.NMR(mf)
            a.mb = b.upper()
            a.max_cycle_cphf, a.conv_tol = 120, 1.e-12
            a.gauge_orig = np.array([.12, .4, -.2]) if g == 'common' else None
            t = time.monotonic()
            x = sl.kernel(s, gauge=g, balance=b, origin=a.gauge_orig, magnetization='point')
            data = dict(ppm=host(x.isotropic_ppm).tolist(), chi=float(x.isotropic),
                        seconds=time.monotonic()-t, residual=x.residual,
                        orders=x.reciprocity_error)
            h1 = c.conj().T @ a.get_fock(mf.make_rdm1()) @ c[:, i]
            s1 = c.conj().T @ a.get_ovlp() @ c[:, i]
            for factor in (1, 10000, 1000000):
                mo = a.solve_mo1(h1=h1*factor, s1=s1*factor)[0]/factor
                res = mo*(e[:, None]-e[i])+h1-s1*e[i]+vind(mo).reshape(mo.shape)
                val = a.shielding(mo1=mo)/(nist.ALPHA*x.speed)**2
                data[str(factor)] = dict(residual=float(np.max(abs(res[:, ~i]))),
                                         error_ppm=float(np.max(abs(val-host(x.ppm)))))
            out[g+'-'+b] = data
    return out


def shielding(label, basis, *, gpu=False):
    """Three uniform fields, without field-field Coulomb integrals."""
    mol = _molecule(label)
    mol.basis = basis
    mol.build(False, False)
    s = x2c_spinor.solve(mol, gpu=gpu, conv_tol=1.e-12, conv_tol_grad=1.e-9, max_memory=3400)
    values = host(sl.shielding(s, magnetization='point'))
    return dict(label=label, basis=basis, gpu=gpu, energy=s.e_tot, nao=mol.nao,
                isotropic_ppm=(np.trace(values, axis1=-2, axis2=-1)/3.).tolist(),
                ppm=values.tolist())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label', choices=['H2', 'LiH', 'HeH', 'water'], default='HeH')
    p.add_argument('--gpu', action='store_true')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--pyscf', action='store_true')
    mode.add_argument('--shielding', metavar='BASIS')
    args = p.parse_args()
    if args.shielding:
        data = shielding(args.label, args.shielding, gpu=args.gpu)
    else:
        method = external if args.pyscf else nonrelativistic
        data = method(args.label, gpu=args.gpu)
    print(json.dumps(data))
