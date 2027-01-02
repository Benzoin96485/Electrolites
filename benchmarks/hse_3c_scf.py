"""Benzene Table S2 at fixed density with independent quadrature choices.

    python -m benchmarks.hse_3c_scf
    python -m benchmarks.hse_3c_scf --gpu

The optional GPU is used only for the initial SCF. The integral,
threshold and semilocal probes run on the host in both cases.
"""
import argparse
import json

import numpy as np
from pyscf import dft, scf
from pyscf.dft import radi
from scipy.optimize import brentq
from scipy.special import roots_legendre

from benchmarks.hse_3c import (HJS_LDA, S2, _enhancement, _host, _pbe, _zeta,
                               benzene, molecule, solve)
from electrolites.composite_3c import _HJS, composite

# CRYSTAL14 manual, pp. 88–91. The atomic radii and radial map below are
# explicit probe choices. The precise development grid is unavailable.
SHELLS = {434: (3.05, (50, 146, 194, 434, 194)),
          974: (3.50, (86, 194, 350, 974, 350))}


def floor_effect(cutoff):
    """First crossing in s and the uniform-density full-range exchange factor."""
    crossing = brentq(lambda s: _zeta(s, _HJS)-cutoff, 0., .5) if cutoff else 0.
    return dict(cutoff=cutoff, crossing=crossing, full_at_zero=_enhancement(0., 0., _HJS, cutoff))


def radial(n, z, *args, **kwargs):
    """Gauss–Legendre rule mapped to [0, infinity) with Bragg–Slater radii."""
    x, w = roots_legendre(n)
    radius = radi.BRAGG_RADII[z]
    return radius*(1+x)/(1-x), 2*radius*w/(1-x)**2


def prune(z, r, nang):
    outer, sizes = SHELLS[nang]
    shells = np.searchsorted((.1667, .5, .9, outer), r/radi.BRAGG_RADII[z])
    return np.asarray(sizes, dtype=np.int32)[shells]


def grids(mol, spec):
    grid = dft.gen_grid.Grids(mol)
    if isinstance(spec, int):
        grid.level = spec
    else:
        grid.atom_grid = spec
        grid.radi_method = radial
        grid.radii_adjust = radi.becke_atomic_radii_adjust
        grid.prune = prune if spec[1] in SHELLS else None
    return grid.build()


def semilocal(rho, weight, xc, *, sensitivity=False):
    """Return energies and independent changes at fixed spin-paired density."""
    keep = rho[0] > 5.e-12
    rho = rho[:, keep]
    n = rho[0]
    k = (3*np.pi**2*n)**(1/3)
    s = np.linalg.norm(rho[1:], axis=0)/(2*n*k)
    w = weight[keep]*n
    wx = -3*k/(4*np.pi)*w

    def exchange(floor=1.e-10, **kwargs):
        full = _enhancement(s, 0., _HJS, floor, **kwargs)
        sr = _enhancement(s, .11/k, _HJS, floor, **kwargs)
        return np.dot(wx, full-.42*sr)

    x = exchange()
    pwmod = np.dot(w, _pbe(n, k, s, 'PW_MOD'))
    libxc = w*dft.libxc.eval_xc(xc, rho, deriv=0)[0]
    out = dict(ne=w.sum(), ne_below_trial=w[_zeta(s, _HJS) < 1.e-6].sum(),
               xc=x+pwmod, minus_libxc=x+pwmod-libxc.sum(),
               omit_low_density=-libxc[n < 1.e-6].sum(),
               pw=np.dot(w, _pbe(n, k, s, 'PW')) - pwmod)
    # Sensitivity checks only. A match at one geometry cannot identify
    # a program's internal cutoff or PW92 constants.
    for cutoff in (1.e-7, 1.e-6, 1.e-5):
        out[f'floor_{cutoff:g}'] = exchange(cutoff)-x
    if sensitivity:
        out['no_unit_term'] = exchange(denominator=0.)-x
        for label, delta in zip('ABCD', 5.e-7*np.eye(4)):
            out[f'half_digit_{label}'] = (exchange(lda=HJS_LDA+delta)
                                         - exchange(lda=HJS_LDA-delta))/2
    return out


def integrate(mf, dm, spec, sensitivity=False):
    grid = grids(mf.mol, spec)
    ni = mf._numint
    result = {}
    for ao, mask, weight, _ in ni.block_loop(mf.mol, grid, mf.mol.nao, deriv=1, max_memory=170):
        rho = ni.eval_rho(mf.mol, ao, dm, xctype='GGA', hermi=1)
        for key, value in semilocal(rho, weight, mf.xc, sensitivity=sensitivity).items():
            result[key] = result.get(key, 0.) + value
    return dict(grid=spec, npts=grid.weights.size, **result)


def trial_change(rho):
    """Restricted GGA trial only. Return delta epsilon and d(n epsilon)/d rho.

    The trial replaces PW_MOD by PW in the local part of PBE correlation
    and uses a 1e-6 floor on zeta. The exchange derivatives are complex
    steps within a single branch. The piecewise function has a kink at
    the floor and is unsuitable for precision forces.
    """
    keep = rho[0] > 5.e-12
    n = rho[0, keep]
    g = np.linalg.norm(rho[1:, keep], axis=0)
    k = (3*np.pi**2*n)**(1/3)
    s = g/(2*n*k)
    small = _zeta(s, _HJS) < 1.e-6

    def exchange(density, grad):
        kf = (3*np.pi**2*density)**(1/3)
        reduced = grad/(2*density*kf)

        def fx(floor):
            return (_enhancement(reduced, 0., _HJS, floor)
                    - .42*_enhancement(reduced, .11/kf, _HJS, floor))

        return -3*density*kf/(4*np.pi)*(fx(1.e-6)-fx(1.e-10))

    # For the PBE increment use u = local correlation per electron,
    # t = beta/gamma times the squared reduced correlation gradient.
    gamma = (1-np.log(2))/np.pi**2
    t = .03/gamma*np.pi*g*g/(16*k*n**2)
    energy, dn, dg = np.zeros((3, len(n)))
    for ref, sign in (('PW', 1), ('PW_MOD', -1)):
        u, v = dft.libxc.eval_xc(','+ref, n, deriv=1)[:2]
        a = np.expm1(-u/gamma)
        q = t/a
        p = (1+q)/(1+q+q*q)
        dp = -q*(2+q)/(1+q+q*q)**2
        corr = u + gamma*np.log1p(t*p)
        du = 1 + t*dp*q*(1+1/a)/(1+t*p)
        dt = gamma*(p+q*dp)/(1+t*p)
        energy += sign*n*corr
        dn += sign*(corr + du*(v[0]-u) - dt*7*t/3)
        dg += sign*dt*.03/gamma*np.pi*g/(8*k*n)

    h = 1.e-18
    vn = exchange(n[small]+1j*h, g[small])
    vg = exchange(n[small], g[small]+1j*h)
    energy[small] += vn.real
    dn[small] += vn.imag/h
    dg[small] += vg.imag/h
    val, grad = np.zeros_like(rho[0]), np.zeros_like(rho)
    val[keep] = energy/n
    grad[0, keep] = dn
    grad[1:, keep] = rho[1:, keep]*np.divide(dg, g, out=np.zeros_like(g), where=g != 0.)
    return val, grad


def relaxed_trial(mol, dm, level):
    """Converge an experimental RKS model without changing Libxc or HSE-3c."""
    mf = composite(mol, 'HSE-3c')
    original = mf._numint.eval_xc_eff

    def evaluate(code, rho, deriv=1, **kwargs):
        if deriv != 1 or rho.ndim != 2:
            raise ValueError('the HSE trial only implements spin-paired GGA first derivatives')
        ex, vx = original(code, rho, deriv=deriv, **kwargs)[:2]
        de, dv = trial_change(rho)
        return ex+de, vx+dv, None, None

    mf._numint.eval_xc_eff = evaluate
    mf.grids.level = level
    mf.conv_tol, mf.conv_tol_grad = 1.e-10, 1.e-6
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError(f'unconverged diagnostic at grid level {level}')
    scf = mf.components_3c()['scf']
    return dict(trial=level, scf=scf, minus_S2=scf-S2['scf'])


def jk(mol, dm, tol):
    """Force a fresh direct build. PySCF's criterion differs from ITOL1–5."""
    hf = scf.RHF(mol)
    hf.max_memory = 2
    hf.direct_scf_tol = tol
    j = .5*np.sum(hf.get_j(dm=dm)*dm)
    k = -.105*np.sum(hf.get_k(dm=dm, omega=-.11)*dm)
    return j, k


def compare(mf, dm, scf_energy):
    one = np.sum(mf.get_hcore()*dm)
    j, k = jk(mf.mol, dm, 1.e-12)
    bare = mf.mol.energy_nuc()+one+j+k
    yield dict(one=one, nuclei=mf.mol.energy_nuc(), coulomb=j, weighted_sr_exchange=k)
    for spec in (3, 4, 5, (75, 434), (75, 974), (75, 1202), (150, 1202)):
        row = integrate(mf, dm, spec, sensitivity=spec == 4)
        energy = row['xc']+bare
        if spec == 5 and abs(energy-scf_energy) > 5.e-8:
            raise ValueError('independent electronic energy check failed')
        yield dict(**row, scf=energy, minus_S2=energy-S2['scf'])
    for tol in (1.e-5, 1.e-6, 1.e-7, 1.e-8, 1.e-10):
        jt, kt = jk(mf.mol, dm, tol)
        yield dict(screen=tol, delta_j=jt-j, delta_k=kt-k, delta=jt-j+kt-k)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--trial', action='store_true', help='also relax the two diagnostic changes')
    opts = cli.parse_args()
    for floor in (0., 1.e-10, 1.e-7, 1.e-6, 1.e-5):
        print(json.dumps(floor_effect(floor), allow_nan=False), flush=True)
    mol = molecule(benzene())
    ref = solve(mol, 5, opts.gpu)
    host = composite(mol, 'HSE-3c')
    dm = _host(ref.make_rdm1())
    for record in compare(host, dm, ref.components_3c()['scf']):
        print(json.dumps(record, allow_nan=False), flush=True)
    if opts.trial:
        for level in (4, 5):
            print(json.dumps(relaxed_trial(mol, dm, level), allow_nan=False), flush=True)
