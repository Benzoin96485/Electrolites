"""Magnetic field curvatures for one electron in RKB molecules and Coulomb ions."""
import argparse
import json
import time

import numpy as np
from pyscf import gto
import scipy.linalg as la

from electrolites import spinor_magnetism as sm
from electrolites._population import host

C = 137.035999139
# Stefańska (2016), arXiv:1606.09489, Table 1 in units of alpha^2 a_0^3.
CHI = {1: -.4999644993669, 2: -.1249645001764, 5: -.01996450584458,
       10: -.004964526105003, 20: -.001214607414490, 40: -.0002774370778562,
       60: -.0001043923701231, 80: -.00004446245639716, 90: -.00002859984379546}


def exact_shielding(z, c=C):
    """Stefańska and Szmytkowski (2011), Eq. (3.39), dimensionless."""
    if not 0 < z < np.sqrt(3.)*c/2:
        raise ValueError('the point magnetic dipole integral must converge')
    g = np.sqrt(1-(z/c)**2)
    return -2*z*(4*g**3+6*g**2-7*g-12)/(27*c*c*g*(g+1)*(2*g-1))


def exact_chi(z, c=C):
    """Stefańska (2016), Eqs. (1)–(7), n=0, kappa=-1 and |mu|=1/2."""
    from mpmath import mp
    with mp.workdps(27):
        x = (mp.mpf(z)/mp.mpf(str(c)))**2
        g, b = mp.sqrt(1-x), mp.sqrt(4-x)
        d = b-g
        w = mp.gamma(g+b+2)**2/((d+1)*mp.gamma(2*g+1)*mp.gamma(2*b+1))
        t1 = -64*(g+1)*(4*g**2-1)
        t2 = -4*(2*g+1)*(g+1)*(2*g+3)
        u = 8*w*mp.hyp3f2(d-1, d-1, d+1, d+2, 2*b+1, 1)
        return float((t1+8*(t2+u)/3)/(1152*z*z))


def _solve(a, rhs):
    # Tight functions put the kinetic and nuclear blocks on very
    # different scales. Symmetric row and column equilibration retains
    # the bordered constraint and the reciprocity of the projection.
    factor = np.max(abs(a), axis=1)**-.5
    scale = factor if rhs.ndim == 1 else factor[:, None]
    return scale*la.solve(a*np.outer(factor, factor), scale*rhs, assume_a='sym')


def radial(z, a, c=C):
    """Sternheimer solve in the two allowed magnetic angular channels.

    Restrict only the initial state out of the kappa=-1 linear system.
    With S the radial metric a bordered row enforces x.T S u = 0.
    The same solution yields shielding through the r**(-2) operator.
    """
    from .spinor_spectrum import _integral, _radial, _shell
    h, s, scale = _radial(z, a, -1, c)
    n = len(a)
    target = -z*z/(1+np.sqrt(1-(z/c)**2))
    # Shift and invert away from the root, then use a bordered correction.
    p = la.cholesky(s, lower=True)
    shift = target-.04*z*z
    inverse = p.T @ _solve(h-shift*s, p)
    x = la.solve_triangular(p.T, la.eigh(inverse, subset_by_index=(2*n-1, 2*n-1))[1][:, 0],
                            lower=False)
    eps = (x@h@x)/(x@s@x)

    def project():
        sx = (s@x)[:, None]
        return np.block([[h-eps*s, sx], [sx.T, np.zeros((1, 1))]])

    for _ in range(2):
        update = _solve(project(), np.r_[eps*(s@x)-h@x, 0.])
        x += update[:-1]
        x /= np.sqrt(x@s@x)
        eps = (x@h@x)/(x@s@x)
    large, small = _shell(a, -1)
    chi = sigma = 0.
    for kappa, weight in [(-1, 4/9), (2, 2/9)]:
        f, t, other = _radial(z, a, kappa, c)
        left, right = _shell(a, kappa)

        def source(rank):
            y = scale*x
            r = _integral(a, left, small, rank) @ y[n:]
            u = _integral(a, right, large, rank) @ y[:n]
            return other*np.r_[r, u]

        field = .5*c*source(1)
        if kappa == -1:
            u = _solve(project(), np.r_[field, 0.])[:-1]
        else:
            u = _solve(f-eps*t, field)
        chi += 2*weight*(field@u)
        sigma -= 2*weight*(source(-2)@u)/c
    return eps, chi, sigma


def ion(z, n=24, high=6, *, low=-3, gpu=False):
    # The homogeneous and nuclear M1 operators couple only to s and d.
    basis = [[ell, [t*z*z, 1.]] for ell in (0, 2) for t in np.geomspace(10.**low, 10.**high, n)]
    m = gto.M(atom=[[z, (0., 0., 0.)]], basis=basis, charge=z-1, spin=1, verbose=0)
    start = time.perf_counter()
    x = sm.one_electron(m, light_speed=C, gpu=gpu, max_memory=16000.)
    chi = float(x.isotropic)
    sigma = float(x.isotropic_ppm[0])
    eps, ch, sig = radial(z, z*z*np.geomspace(10.**low, 10.**high, n))
    return dict(z=z, n=n, low=low, high=high, gpu=gpu, chi=chi, ppm=sigma, eps=x.energy,
                radial_energy=x.energy-eps, radial_chi=chi/ch-1, radial_sigma=sigma*1.e-6/sig-1,
                chi_relative=chi/CHI[z]-1, sigma_relative=sigma*1.e-6/exact_shielding(z)-1,
                chi_negative=float(x.negative.isotropic),
                ppm_negative=float(x.negative.isotropic_ppm[0]), residual=x.residual,
                chi_anisotropy=float(np.max(abs(host(x.magnetizability)/chi-np.eye(3)))),
                sigma_anisotropy=float(np.max(abs(host(x.ppm)[0]/sigma-np.eye(3)))),
                seconds=time.perf_counter()-start)


def molecule(label):
    if label == 'H':
        return gto.M(atom='H .1 -.2 .3', basis='6-31g**', spin=1, verbose=0)
    if label == 'H2+':
        return gto.M(atom='H -.2 .3 0; H .46 .31 .7', basis='6-31g',
                     charge=1, spin=1, verbose=0)
    if label == 'HeH':
        return gto.M(atom='He .13 -.21 .1; H .57 .2 .98', basis='6-31g**',
                     charge=2, spin=1, verbose=0)
    if label == 'H3':
        return gto.M(atom='H 0 .12 -.1; H .9 .2 .04; H -.2 .7 -.07',
                     basis='6-31g', charge=2, spin=1, verbose=0)
    if label == 'LiH':
        return gto.M(atom='Li .3 .03 0; H .2 .6 1.37', basis='sto-3g',
                     nucmod='gauss', charge=3, spin=1, verbose=0)
    raise ValueError(label)


def _spherical(mol, c, origin, zeta):
    """Spherical-spinor libcint matrices in a nonorthogonal metric."""
    s = mol.intor('int1e_ovlp_spinor')
    t = mol.intor('int1e_spsp_spinor')
    v = mol.intor('int1e_nuc_spinor')
    w = mol.intor('int1e_spnucsp_spinor')
    h = np.block([[v, c*t], [c*t, w-2*c*c*t]])

    def hermitian(ls):
        z = np.zeros_like(ls)
        return np.block([[z, ls], [ls.conj().swapaxes(1, 2), z]])

    with mol.with_common_orig(origin):
        b = hermitian(c*mol.intor('int1e_cg_sa10sp_spinor'))
    nuclear = []
    for k, a in enumerate(zeta):
        with mol.with_rinv_origin(mol.atom_coord(k)), mol.with_rinv_zeta(a):
            nuclear.append(hermitian(mol.intor('int1e_sa01sp_spinor')/c))
    return h, la.block_diag(s, t), b, np.stack(nuclear)


def _response(vec, full, gaps, mag, nuc, start, stop):
    """Sum explicit pair energies in the spherical-spinor basis."""
    chi = np.zeros((3, 3))
    sigma = np.zeros((len(nuc), 3, 3))
    for state in vec.T:
        a, b = mag @ state, nuc @ state
        for j in range(start, stop):
            if abs(gaps[j]) < 1.e-8:
                continue
            field = a @ full[:, j].conj()
            coupl = b @ full[:, j].conj()
            chi += np.outer(field.conj(), field).real/gaps[j]
            sigma -= np.einsum('i,kj->kij', field.conj(), coupl).real/gaps[j]
    return chi, sigma


def check(label, *, pair=0, c=12., exponent='charge', gpu=False, step=2.e-4):
    """Compare all elements with two independent spherical-spinor procedures."""
    mol = molecule(label)
    origin = np.array([.32, -.21, .07])
    x = sm.one_electron(mol, pair=pair, light_speed=c, origin=origin,
                        magnetization=exponent, gpu=gpu)
    h, s, b, mu = _spherical(mol, c, origin, x.zeta)
    n = len(s)//2
    i = n+pair*2
    e, p = la.eigh(h, s)
    center = e[i:i+2].mean()
    out = dict(label=label, pair=pair, c=c, gpu=gpu, step=step, exponent=exponent,
               energy=abs(x.energy-center-mol.energy_nuc()))
    for name, lbound, ubound in [('electronic', n, 2*n), ('negative', 0, n)]:
        ref = getattr(x, name)
        chi, sigma = _response(p[:, i:i+2], p, e-center, b, mu, lbound, ubound)
        out[name+'_chi'] = float(np.max(abs(host(ref.magnetizability)-chi)))
        out[name+'_sigma'] = float(np.max(abs(host(ref.shielding)-sigma)))

    # Differentiate expectation values in the two re-diagonalized states
    # with a five-point stencil. The linear splitting cancels in the trace.
    chi = np.zeros((3, 3))
    sigma = np.zeros((mol.natm, 3, 3))
    for j in range(3):
        for d, weight in [(-2, 1), (-1, -8), (1, 8), (2, -1)]:
            q = la.eigh(h+step*d*b[j], s, subset_by_index=(i, i+1))[1]
            rho = q@q.conj().T*(weight/(24*step))
            chi[j] -= np.einsum('aij,ji->a', b, rho).real
            sigma[:, j] += np.einsum('kaij,ji->ka', mu, rho).real
    out.update(chi_fd=float(np.max(abs(host(x.magnetizability)-chi))),
               sigma_fd=float(np.max(abs(host(x.shielding)-sigma))))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ions', type=int, nargs='+', choices=list(CHI))
    p.add_argument('--n', type=int, default=32)
    p.add_argument('--low', type=float, default=-3.)
    p.add_argument('--high', type=float, default=5.)
    p.add_argument('--pair', type=int, default=0)
    p.add_argument('--exact', action='store_true')
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    if args.ions:
        for z in args.ions:
            row = ion(z, args.n, args.high, low=args.low, gpu=args.gpu)
            if args.exact:
                row.update(exact_chi=exact_chi(z), exact_shielding=exact_shielding(z))
            print(json.dumps(row), flush=True)
    else:
        for label in ('H', 'HeH', 'H2+', 'H3', 'LiH'):
            for exponent in ('charge', 4.7):
                print(json.dumps(check(label, exponent=exponent, pair=args.pair,
                                       gpu=args.gpu)), flush=True)
