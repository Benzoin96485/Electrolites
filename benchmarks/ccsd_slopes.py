"""CCSD frequency derivatives against exact spectra, contours, fields and devices."""
import argparse
import itertools
import json
from time import perf_counter

import numpy as np

from benchmarks._ccsd_quadratic_determinants import Determinants, hydrogen
from benchmarks.ccsd_damping import two_electrons
from benchmarks.ccsd_quadratic import in_field, model, reference
from electrolites.cc_polarizability import polarizability
from electrolites.ccsd_quadratic import hyperpolarizability


def linear_exact(fci, z):
    """An interacting two-electron state sum, including the negative pole."""
    gap, d = fci.gaps[1:], fci.dip[:, 0, 1:]
    return (d*((gap-z)**-2-(gap+z)**-2)) @ d.T


def quadratic_exact(fci, u, v):
    """Differentiate both denominators in each of the six sum-over-states terms."""
    e, r = fci.gaps[1:], fci.dip
    shifts = (-u-v, u, v)
    rates = ((-1, 1, 0), (-1, 0, 1))
    edge = r[:, 0, 1:]
    middle = r[:, 1:, 1:]-r[:, 0, 0, None, None]*np.eye(len(e))
    slopes = np.zeros((2, 3, 3, 3), dtype=complex)
    for i, j, k in itertools.permutations(range(3)):
        x, y = 1/(e+shifts[i]), 1/(e-shifts[k])
        a = np.einsum('in,jnm,km->ijk', edge*x**2, middle, edge*y)
        b = np.einsum('in,jnm,km->ijk', edge*x, middle, edge*y**2)
        for result, s in zip(slopes, rates):
            result += (s[i]*a-s[k]*b).transpose(np.argsort([i, j, k]))
    return slopes


def poles(*, gpu=False):
    mc, fci = two_electrons()
    if gpu:
        mc = model(mc._scf, gpu=True, frozen=0, tight=True)
    for width in (.02, .005, .001, .0002):
        z = fci.root+width*(-.3+1j)
        a = polarizability(mc, z, eom=True, derivatives=True, tol=1.e-10)
        q = hyperpolarizability(mc, (z/2, z/2), derivatives=True, tol=1.e-10)
        da = linear_exact(fci, z)
        db = quadratic_exact(fci, z/2, z/2)
        delta = np.array([q['dbeta_du'], q['dbeta_dv']])-db
        yield dict(method=a['backend'], width=width, root=fci.root,
                   alpha_max=abs(da).max(), beta_max=abs(db).max(),
                   lr=abs(a['dalpha_dz']-da).max()/abs(da).max(),
                   eom=abs(a['dalpha_eom_dz']-da).max()/abs(da).max(),
                   beta=abs(delta).max()/abs(db).max(),
                   residual=max(a['residual'], q['residual']))


def tails():
    """Test cancellation when the electric tensor slopes become very small."""
    mc, fci = two_electrons()
    points = [1.e-12, 1.e-8, 1.e-5, .01, 1.e-8j, .1j, 2+3j, 100j, 1.e4j]
    a = polarizability(mc, points, eom=True, derivatives=True, tol=1.e-10)
    q = hyperpolarizability(mc, [(z, z) for z in points], derivatives=True, tol=1.e-10)
    for j, z in enumerate(points):
        da, db = linear_exact(fci, z), quadratic_exact(fci, z, z)
        diff = np.asarray([q['dbeta_du'][j], q['dbeta_dv'][j]])-db
        yield dict(z=[z.real, z.imag], alpha_max=abs(da).max(), beta_max=abs(db).max(),
                   lr_abs=abs(a['dalpha_dz'][j]-da).max(),
                   eom_abs=abs(a['dalpha_eom_dz'][j]-da).max(), beta_abs=abs(diff).max())


def _eom_derivative(d, z):
    """Biorthogonal spectral sum over the similarity transform in {0,S,D}."""
    p = np.vstack((np.eye(len(d.h))[0], d.basis))
    levels, right = np.linalg.eig(p @ d.hbar @ p.T)
    left = np.linalg.inv(right)
    g = np.argmin(abs(levels-d.hbar[0, 0]))
    v = np.array([left @ (p @ op @ p.T) @ right for op in d.dip])
    mask = np.arange(len(levels)) != g
    e = levels[mask]-levels[g]
    s = (v[:, g, mask]*((e-z)**-2-(e+z)**-2)) @ v[:, mask, g].T
    return .5*(s+s.T)


def dispersion(npoints):
    """Dipole dispersion C6 by parts, compared to the independent FCI sum."""
    mc, fci = two_electrons()
    gap, d = fci.gaps[1:], fci.dip[:, 0, 1:]
    strengths = (d*d).sum(axis=0)
    exact = 2/3*strengths @ (1/(gap[:, None]+gap)) @ strengths
    x, weights = np.polynomial.legendre.leggauss(npoints)
    u = .4*(1+x)/(1-x)
    weights *= .8/(1-x)**2
    a = polarizability(mc, 1j*u, derivatives=True, tol=1.e-10)
    alpha = a['isotropic']
    slope = 1j*a['disotropic_dz']  # d alpha(iu)/du
    direct = 3/np.pi*np.dot(weights, alpha**2)
    parts = -6/np.pi*np.dot(weights, u*alpha*slope)
    return dict(npoints=npoints, exact=exact, direct=direct, by_parts=parts.real,
                direct_error=abs(direct-exact), slope_error=abs(parts-exact))


def _linear(d, z):
    """Dense left/right stationary equations in determinant space."""
    eye = np.eye(len(d.a))
    x = -np.linalg.solve(d.a-z*eye, d.xi)
    y = -np.linalg.solve(d.a+z*eye, d.xi)
    response = d.eta.T @ x+y.T @ d.eta+y.T @ d.f @ x
    return -.5*(response+response.T)


def _contour(function, radius, count=8):
    # Cauchy's derivative formula applied to an independent, holomorphic
    # determinant calculation. A complex circle tests all directions.
    nodes = radius*np.exp(2j*np.pi*np.arange(count)/count)
    return sum(function(t)/t for t in nodes)/count


def determinants(spin, u=.045+.023j, v=.092+.015j):
    """Interacting H4/H4+ with triples outside the space of CC amplitudes."""
    mf, _ = hydrogen(spin)
    d = Determinants(mf)
    mc = model(mf, frozen=0, tight=True)
    a = polarizability(mc, u, eom=True, derivatives=True, tol=1.e-10)
    q = hyperpolarizability(mc, (u, v), derivatives=True, tol=1.e-10)
    difference = []
    for radius in (.001, .0005):
        difference.append([abs(analytic-_contour(control, radius)).max()
                           for analytic, control in [
                               (a['dalpha_dz'], lambda h: _linear(d, u+h)),
                               (q['dbeta_du'], lambda h: d.beta(u+h, v)),
                               (q['dbeta_dv'], lambda h: d.beta(u, v+h))]])
    return dict(spin=spin, energy=abs(mc.e_tot-d.energy),
                truncation=d.energy-mf.mol.energy_nuc()-np.linalg.eigvalsh(d.h)[0],
                contour=difference, eom=abs(a['dalpha_eom_dz']-_eom_derivative(d, u)).max(),
                beta=abs(q['beta']-d.beta(u, v)).max(),
                max_beta_slope=max(abs(q[k]).max() for k in ('dbeta_du', 'dbeta_dv')))


def fields(kind, fit=False, *, full=True):
    """d beta(-z,z,0)/dz from independent CCSD calculations at +/- DC fields."""
    mf = reference(kind)
    mc = model(mf, fit=fit, tight=True)
    z = .052+.012j
    result = hyperpolarizability(mc, (z, 0.), derivatives=True, tol=1.e-10)
    axes = np.eye(3) if full else np.array([[.36, -.48, .8]])
    target = np.einsum('ijk,dk->dij', result['dbeta_du'], axes)

    def slope(field):
        displaced = in_field(mf, field, fit=fit)
        return polarizability(displaced, z, derivatives=True, tol=1.e-10)['dalpha_dz']

    steps = [.001, .0005]
    estimates = [np.array([(slope(h*a)-slope(-h*a))/(2*h) for a in axes]) for h in steps]
    estimates.append((4*estimates[1]-estimates[0])/3)
    return dict(kind=kind, fit=fit, steps=steps, maximum=abs(target).max(),
                errors=[abs(val-target).max() for val in estimates])


def compare(kind, fit, *, gpu=False, basis='sto-3g', points=None):
    """Compare fixed-orbital frequency slopes on the same spin orbitals."""
    mf = reference(kind, basis)
    if points is None:
        points = [(.04+.016j, .088+.021j)]
    base = None
    for device in ([False, True] if gpu else [False]):
        mc = model(mf, fit, gpu=device)
        start = perf_counter()
        a = polarizability(mc, [.062+.017j, .065j, .046], eom=True, derivatives=True, tol=1.e-8)
        mid = perf_counter()
        b = hyperpolarizability(mc, points, derivatives=True)
        end = perf_counter()
        if a['backend'] != b['backend'] or (a['backend'] == 'gpu') != device:
            raise AssertionError('wrong response backend')
        keys = ('alpha', 'alpha_eom', 'dalpha_dz', 'dalpha_eom_dz')
        current = {k: a[k] for k in keys}
        current.update({k: b[k] for k in ('beta', 'dbeta_du', 'dbeta_dv')})
        if base is None:
            base = current
        yield dict(reference=kind, fit=fit, device=device, basis=basis,
                   alpha_seconds=mid-start, beta_seconds=end-mid,
                   errors={k: abs(x-base[k]).max() for k, x in current.items()},
                   scales={k: abs(x).max() for k, x in current.items()},
                   residual=max(a['residual'], b['residual']),
                   defect=max(a['lambda_error'], b['lambda_error']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ('gpu', 'fields', 'poles', 'tails', 'compare', 'determinants', 'dispersion'):
        parser.add_argument('--'+opt, action='store_true')
    parser.add_argument('--basis', default='sto-3g', help='basis used for --compare')
    args = parser.parse_args()

    def show(row):
        print(json.dumps(row), flush=True)

    if args.poles:
        for row in poles(gpu=args.gpu):
            show(row)
    if args.tails:
        for row in tails():
            show(row)
    if args.dispersion:
        for n in (8, 16, 24, 32):
            show(dispersion(n))
    if args.determinants:
        for spin in (0, 1):
            show(determinants(spin))
    if args.fields:
        for kind, fit in [('rhf', False), ('uhf', True), ('rohf', True)]:
            show(fields(kind, fit))
    if args.compare:
        for kind, fit in [('rhf', False), ('rhf', True), ('uhf', True), ('rohf', True)]:
            for row in compare(kind, fit, gpu=args.gpu, basis=args.basis):
                show(row)


if __name__ == '__main__':
    main()
