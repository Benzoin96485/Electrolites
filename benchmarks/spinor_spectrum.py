"""Dirac 1s polarizabilities from dense spinors, independent radial blocks and Tang et al."""
import argparse
import json
import time

import numpy as np
from pyscf import gto
import scipy.linalg as la
from scipy.special import gamma

from electrolites import spinor_spectrum as spectrum

C = 137.035999074
# Tang et al., Phys. Rev. A 86, 012505 (2012), Tables I, II and IV.
# Only point-charge ground states at the same speed of light.
# Preserve the printed Z=5 discrepancy in the signed column. See
# docs/M6_SPINOR_SPECTRUM.md and --exact for an independent check.
DIPOLE = {1: (4.4997514958864968, 4.4997514951776393),
          2: (.2811878756271534, .2811878749185032),
          5: (.007190061953255012, .007190061460476175),
          10: (4.475171382242160e-4, 4.475164360625272e-4),
          20: (2.750591823590311e-5, 2.750523499062579e-5),
          40: (1.604622695629832e-6, 1.604002839548264e-6),
          60: (2.802469149798750e-7, 2.797090474417353e-7),
          80: (7.30110257492593e-8, 7.25623036358221e-8)}
H_QUAD = 14.998829822856442
H_POSITIVE_SUM = .9999556313508075


def exact_1s(z, rank=1, speed=C, *, dps=32):
    """Szmytkowski and Łukasik, Eq. (3.41), for a point nucleus.

    Optional high-precision benchmark, independent of the Gaussian and
    radial solves. Return decimal text to retain digits in JSON output.
    """
    from mpmath import mp
    if z <= 0 or not z < speed or rank < 1:
        raise ValueError('require 0 < Z < c and a positive multipole rank')
    with mp.workdps(dps+6):
        scale = (mp.mpf(z)/mp.mpf(str(speed)))**2
        a, k = mp.sqrt(1-scale), rank
        normal = mp.gamma(2*a+2*k+2)
        pref = normal/(z**(2*k+2)*4**k*k*(k+1)*(2*k+1)*mp.gamma(2*a+1))

        def channel(j):
            b = mp.sqrt(j*j-scale)
            d = b-a
            w = mp.gamma(b+a+k+1)**2/((d+1)*normal*mp.gamma(2*b+1))
            return w*mp.hyp3f2(d-k, d-k, d+1, d+2, 2*b+1, 1)

        total = (k*(a+1))**2*channel(k)-(k*a-k-1)**2*channel(k+1)
        return mp.nstr(pref*(1+(k+1)**2*total/(2*k+1)), dps)


def _shell(a, kappa):
    """Unnormalized r^l Gaussians and kinetic partners, without angular factors."""
    ell = kappa if kappa > 0 else -kappa-1
    large = {ell: np.ones_like(a)}
    small = {ell+1: -2.*a}
    if ell+1+kappa:
        small[ell-1] = (ell+1+kappa)*np.ones_like(a)
    return large, small


def _integral(a, left, right, rank):
    x = np.add.outer(a, a)
    out = np.zeros_like(x)
    for i, lhs in left.items():
        for j, r in right.items():
            m = .5*(i+j+rank+3)
            out += np.outer(lhs, r)*(.5*gamma(m))*x**(-m)
    return out


def _radial(z, a, kappa, speed=C):
    """Single angular momentum block in its normalized nonorthogonal metric."""
    large, small = _shell(a, kappa)
    s = _integral(a, large, large, 0)
    t = _integral(a, small, small, 0)
    v = -z*_integral(a, large, large, -1)
    w = -z*_integral(a, small, small, -1)
    metric = la.block_diag(s, t)
    h = np.block([[v, speed*t], [speed*t, w-2*speed*speed*t]])
    scale = 1./np.sqrt(np.diag(metric))
    d = np.outer(scale, scale)
    return h*d, metric*d, scale


def radial(z, a, rank, frequency=0.):
    """Use only the 1s and the two allowed final kappa channels.

    A direct shifted linear solve provides the signed response. A
    separate electronic eigensum omits all negative-energy levels.
    """
    if rank not in (1, 2):
        raise ValueError('use rank one or two')
    n = len(a)
    h, s, scale = _radial(z, a, -1)
    e, vec = la.eigh(h, s, subset_by_index=(n, n))
    x = vec[:, 0]
    epsilon = (x@h@x)/(x@s@x)
    result = dict(energy=epsilon, signed=0., electronic=0., sum_rule=0.)
    for kappa in (rank, -rank-1):
        f, t, normal = _radial(z, a, kappa)
        op = la.block_diag(*[_integral(a, p, q, rank) for p, q in
                             zip(_shell(a, kappa), _shell(a, -1), strict=True)])
        source = normal*(op@(scale*x))
        # Squared angular weight for C^rank acting on a 1s spinor.
        weight = abs(kappa)/(2*rank+1)**2
        rhs = la.solve(t, source, assume_a='pos')
        result['sum_rule'] += 2*weight*(rhs@(f-epsilon*t)@rhs)
        for w in (-frequency, frequency):
            u = la.solve(f-(epsilon+w)*t, source, assume_a='sym')
            result['signed'] += weight*(source@u)
        e, p = la.eigh(f, t, subset_by_index=(n, 2*n-1))
        g = e-epsilon
        result['electronic'] += 2*weight*np.sum((source@p)**2*g/(g*g-frequency**2))
    return result


def compare(z, n=36, low=-2, high=6, rank=1, gpu=False):
    a = z*z*np.geomspace(10.**low, 10.**high, n)
    basis = [[ell, [float(x), 1.]] for ell in range(rank+1) for x in a]
    mol = gto.M(atom=[[z, (0., 0., 0.)]], basis=basis, charge=z-1, spin=1, verbose=0)
    start = time.perf_counter()
    s = spectrum.one_electron(mol, quadrupole=rank == 2, light_speed=C, gpu=gpu,
                              max_memory=16000.)
    if gpu:
        import cupy as cp
        cp.cuda.get_current_stream().synchronize()
    kind = 'dipole' if rank == 1 else 'quadrupole'
    value = s.sum_rule(kind=kind)
    electronic = s.sum_rule(kind=kind, negative=False)
    trk = s.sum_rule(0, kind=kind)
    r = radial(z, a, rank)
    exact_e = -z*z/(1.+np.sqrt(1.-(z/C)**2))
    ref = DIPOLE[z][1] if rank == 1 else H_QUAD if z == 1 else None
    row = dict(z=z, gpu=gpu, rank=rank, n=n, low=low, high=high, nao=mol.nao,
               epsilon=s.epsilon, energy_error=s.epsilon-exact_e, residual=s.residual,
               parity_error=s.symmetry_error, signed=value, electronic=electronic,
               sum_rule=trk, positive_sum=s.sum_rule(0, kind=kind, negative=False),
               radial=value-r['signed'], radial_positive=electronic-r['electronic'],
               radial_sum=trk-r['sum_rule'], seconds=time.perf_counter()-start)
    if ref:
        row.update(paper=value-ref, relative=value/ref-1.)
    if rank == 1:
        row.update(positive_error=electronic-DIPOLE[z][0], velocity=s.sum_rule(kind='velocity'),
                   velocity_sum=s.sum_rule(0, kind='velocity'))
        if z == 1:
            row['positive_sum_error'] = row['positive_sum']-H_POSITIVE_SUM
    return row


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ions', nargs='+', type=int, choices=list(DIPOLE), default=[1])
    p.add_argument('--rank', type=int, choices=[1, 2], default=1)
    p.add_argument('--n', type=int, default=36)
    p.add_argument('--low', type=float, default=-2.)
    p.add_argument('--high', type=float, default=6.)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--scan', action='store_true')
    p.add_argument('--exact', action='store_true', help='include a high-precision reference (mpmath)')
    args = p.parse_args()
    for z in args.ions:
        scan = [(args.n, args.low, args.high)]
        if args.scan:
            scan = [(18, -2, 2), (27, -2, 4), (36, -2, 6), (45, -2, 8),
                    (40, -3, 6), (45, -4, 6), (54, -6, 6), (63, -8, 6)]
        exact = exact_1s(z, args.rank) if args.exact else None
        for n, low, high in scan:
            entry = compare(z, n, low, high, args.rank, gpu=args.gpu)
            if exact:
                entry.update(exact=exact, exact_error=entry['signed']-float(exact))
            print(json.dumps(entry), flush=True)
