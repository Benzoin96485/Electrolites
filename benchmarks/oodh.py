"""Variational double hybrids. O2+ curve and independent H2O / NH2 probes.

Run python -m benchmarks.oodh --help. A symmetry-adapted *guess* fixes the
orientation of the partly occupied pi shell. All subsequent calculations
(including displaced solutions) allow unrestricted orbital rotations.
"""
import argparse
import json

import numpy as np
from numpy.polynomial import Polynomial
from pyscf import dft, gto, lib, scf
from scipy import constants

from electrolites import oodh

ROUNDED_XC = '.69*HF+.31*PBE,.67*PBE'
MOLECULES = {'water': ('O 0 0 0; H .03 .76 .61; H -.05 -.8 .59', 0),
             'nh2': ('N 0 0 0; H .04 .82 .62; H -.03 -.83 .66', 1)}
JK = 'def2-universal-jkfit'
MASS = 15.99491461957  # 16O, u


def run(m, aux, grid, *, gpu=False, jkfit=None, rounded=False, unrestricted=False,
        dm0=None, tol=1.e-9, field=0., frozen=0, options=None):
    """Return a converged unpruned GKS determinant and its stationary extension."""
    xc = ROUNDED_XC if rounded else oodh.PBE_QIDH_XC
    w = .33 if rounded else 1./3
    mf = (dft.UKS if m.spin or unrestricted else dft.RKS)(m, xc=xc)
    if jkfit:
        mf = mf.density_fit(auxbasis=jkfit)
    if gpu:
        mf = mf.to_gpu()
    mf.grids.level = grid
    mf.grids.prune = None
    mf.small_rho_cutoff = 0.
    if field:
        h, r = mf.get_hcore(), m.intor('int1e_r')[2]
        if gpu:
            import cupy as cp
            r = cp.asarray(r)
        mf.get_hcore = lambda *args: h+field*r
    mf.run(dm0, conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=200)
    if not mf.converged:
        raise RuntimeError('initial KS orbitals did not converge')
    kw = dict(c_os=w, c_ss=w) if options is None else options
    model = oodh.OODH(mf, aux, frozen, **kw)
    model.conv_tol_grad = tol
    model.kernel()
    if not model.converged:
        raise RuntimeError(f'orbital residual {model.grad_norm} at {m.atom_coords()}')
    return model


def oxygen(distance, grid, gpu=False, rounded=False, jkfit=None, gradient=False):
    """O2+ at an internuclear distance in angstrom, all electrons correlated."""
    m = gto.M(atom=f'O 0 0 {-distance/2}; O 0 0 {distance/2}',
              basis='cc-pvtz', charge=1, spin=1, verbose=0)
    sym = m.copy()
    sym.symmetry = 'D2h'
    sym.build(False, False)
    hf = scf.UHF(sym).run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=200)
    if not hf.converged:
        raise RuntimeError('O2+ UHF guess did not converge')
    x = run(m, 'cc-pvtz-ri', grid, gpu=gpu, rounded=rounded, jkfit=jkfit,
            dm0=np.asarray(hf.make_rdm1()), tol=7.e-10)
    out = dict(distance=distance, initial=x.e_initial, optimized=x.e_tot,
               ks_plus_final_pt2=x._scf.e_tot+x.e_corr,
               cycles=x.cycles, residual=x.grad_norm)
    if gradient:
        g = x.gradient()
        out['gradient'] = float((g[1, 2]-g[0, 2])/2)
        out['translation'] = float(abs(g.sum(axis=0)).max())
    return out


def fit_curve(rows):
    """Quartic energy interpolation. Report only an interior minimum."""
    if len(rows) < 5:
        raise ValueError('use at least five distinct distances')
    r = np.array([row['distance'] for row in rows])
    if len(np.unique(r)) != len(r) or not np.isfinite(r).all():
        raise ValueError('need distinct finite distances')
    factor = (constants.physical_constants['Hartree energy'][0] /
              (1.e-20 * MASS*.5 * constants.atomic_mass))
    factor = np.sqrt(factor)/(2*np.pi*constants.c*100)
    out = {}
    labels = ['initial', 'optimized']
    if all('ks_plus_final_pt2' in row for row in rows):
        labels.append('ks_plus_final_pt2')
    for label in labels:
        e = np.array([row[label] for row in rows])
        p = Polynomial.fit(r, e-e.min(), 4)
        valid = [v.real for v in p.deriv().roots() if abs(v.imag) < 1.e-9
                 and r.min() < v.real < r.max() and p.deriv(2)(v.real) > 0.]
        if len(valid) != 1:
            raise ValueError(f'{label} requires one interior minimum')
        re = valid[0]
        out[label] = dict(angstrom=float(re), wavenumber=float(factor*np.sqrt(p.deriv(2)(re))))
        if label == 'optimized':
            # A polynomial interpolation of the energies is independent
            # of the analytic nuclear-gradient calculation.
            mid = rows[int(np.argsort(r)[len(r)//2])]
            if 'gradient' in mid:
                fd = p.deriv()(mid['distance'])*lib.param.BOHR
                out[label]['slope_error'] = float(mid['gradient']-fd)
    return out


def molecule(name, grid, gpu=False, jkfit=None, rounded=False, finite=False, **kwargs):
    xyz, spin = MOLECULES[name]
    m = gto.M(atom=xyz, basis='def2-svp', spin=spin, verbose=0)

    def solve(dz=0., field=0.):
        coords = m.atom_coords()
        coords[1, 2] += dz
        mol = m.set_geom_(coords, unit='Bohr', inplace=False)
        return run(mol, 'def2-svp-ri', grid, gpu=gpu, jkfit=jkfit, rounded=rounded,
                   field=field, **kwargs)

    obj = solve()
    grad, dip = obj.gradient(), obj.dipole('AU')
    out = dict(molecule=name, initial=obj.e_initial, optimized=obj.e_tot,
               reference=obj.e_ref, os=obj.e_os, ss=obj.e_ss,
               cycles=obj.cycles, residual=obj.grad_norm, gradient=grad.tolist(),
               translation=float(abs(grad.sum(0)).max()), dipole_au=dip.tolist())
    if finite:
        def slopes(h, field):
            def value(a):
                return (solve(field=a) if field else solve(dz=a)).e_tot
            return (value(h)-value(-h))/(2*h)
        for label, field, step, answer in [
                ('gradient_error', False, .002, grad[1, 2]),
                ('field_error', True, .001, m.atom_charges() @ m.atom_coords()[:, 2]-dip[2])]:
            a, b = [slopes(step*t, field) for t in [1, .5]]
            out[label] = [float(x-answer) for x in (a, b, (4*b-a)/3)]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--grid', type=int, default=4)
    p.add_argument('--rounded', action='store_true', help='0.69/0.33 instead of exact fractions')
    p.add_argument('--fit', action='store_true', help='fit J and K with def2/JK')
    p.add_argument('--finite', action='store_true', help='field and nuclear energy differences')
    p.add_argument('--oxygen', action='store_true', help='all-electron O2+ / cc-pVTZ scan')
    p.add_argument('--distances', nargs='+', type=float, default=[1.098, 1.102, 1.106, 1.110, 1.114])
    p.add_argument('--cases', nargs='+', choices=MOLECULES, default=list(MOLECULES))
    p.add_argument('--frozen', type=int, default=0)
    p.add_argument('--unrestricted', action='store_true')
    args = p.parse_args()
    kw = dict(grid=args.grid, gpu=args.gpu, rounded=args.rounded, jkfit=JK if args.fit else None)

    def report(x):
        print(json.dumps(x, allow_nan=False), flush=True)

    if args.oxygen:
        if args.frozen:
            p.error('the oxygen benchmark correlates all electrons')
        rows = []
        for x in args.distances:
            row = oxygen(x, gradient=args.finite or x == np.median(args.distances), **kw)
            report(row)
            rows.append(row)
        if len(rows) >= 5:
            report(fit_curve(rows))
    else:
        for name in args.cases:
            report(molecule(name, finite=args.finite, frozen=args.frozen,
                            unrestricted=args.unrestricted, **kw))


if __name__ == '__main__':
    main()
