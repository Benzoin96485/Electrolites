"""Excited IC controls using displaced determinants and thermal oscillator sums."""
import argparse
import json

import numpy as np
from pyscf import gto
from pyscf.data import nist
from scipy.optimize import brentq
from scipy.special import voigt_profile

from benchmarks.triplet_grad import solve
from electrolites import nonradiative as nr

WN = nist.HARTREE2WAVENUMBER
KT = nist.BOLTZMANN*WN/nist.HARTREE2J


def _lih(r, gpu=False):
    mol = gto.M(atom=f'Li 0 0 0; H 0 0 {r}', basis='def2-svp', unit='Bohr', verbose=0)
    return solve(mol, 'rhf', True, gpu=gpu, singlet=True, polish=not gpu)


def minimum(state, step=.002):
    """Optimize an isolated LiH Sigma state using PySCF's own CIS gradient."""
    def slope(r):
        return _lih(r).Gradients().kernel(state=state)[1, 2]

    r = brentq(slope, 3.4, 3.75, xtol=1e-10)
    td = _lih(r)
    e = td._scf.e_tot+td.e[state-1]

    def curvature(h):
        return (slope(r+h)-slope(r-h))/(2*h)

    coarse, fine = curvature(step), curvature(.5*step)
    if fine <= 0 or abs(coarse-fine) > 1e-6 or abs(slope(r)) > 1e-8:
        raise RuntimeError('unstable or unconverged LiH stationary point')
    return dict(state=state, bohr=r, hartree=e, curvature=(4*fine-coarse)/3,
                curvature_change=abs(fine-coarse))


def lih_pair(surfaces, gpu=False, spectral_backend='cpu'):
    """The exact Cartesian Hessian at a stationary diatomic has only a stretch."""
    def stretch(k):
        z = np.array([0., 0., -1., 0., 0., 1.])
        return k*np.outer(z, z)

    f, i = surfaces
    td = _lih(f['bohr'], gpu)
    moved = td.mol.set_geom_(np.array([[0., 0., 0.], [0., 0., i['bohr']]]),
                             unit='Bohr', inplace=False)
    return nr.ic_from_td(td, i['state'], final=f['state'], hessian=stretch(f['curvature']),
                         initial_mol=moved, initial_hessian=stretch(i['curvature']),
                         adiabatic_energy=i['hartree']-f['hartree'], gamma=100., sigma=60.,
                         temperature=400., spectral_backend=spectral_backend)


def _integrals(n, scale, k):
    """Gauss-Hermite quadrature of the overlaps and their bra derivatives."""
    x, w = np.polynomial.hermite.hermgauss(2*n+8)
    y = (x-k)/scale
    w *= np.exp(.5*(x*x-y*y))/np.sqrt(np.pi*abs(scale))

    def hermite(t):
        h = [np.ones_like(t), np.sqrt(2)*t]
        for m in range(2, n):
            h.append(np.sqrt(2/m)*t*h[-1]-np.sqrt((m-1)/m)*h[-2])
        return np.array(h)

    final = hermite(x)
    derivative = -x*final
    derivative[1:] += np.sqrt(2*np.arange(1, n)[:, None])*final[:-1]
    ket = hermite(y).T
    return (final*w) @ ket, (derivative*w) @ ket


def oscillator_sum(result, n=48):
    """Thermal sum over both ladders for one mode with distinct curvatures."""
    freq, fi = result['frequency'][0], result['initial_frequency'][0]
    scale = result['duschinsky'][0, 0]*np.sqrt(freq/fi)
    _, derivative = _integrals(n, scale, result['displacement'][0])
    amplitude = derivative*result['nac'][0]*np.sqrt(WN*freq)
    q = np.exp(-fi/(KT*result['temperature']))
    levels = np.arange(n)
    delta = result['e00'] + fi*levels - freq*levels[:, None]
    lines = voigt_profile(delta, result['sigma'], result['gamma'])
    return 4*np.pi**2*nist.LIGHT_SPEED_SI*100*(abs(amplitude)**2*lines*(1-q)*q**levels).sum()


def water_sum(result, n):
    """Three parallel modes. Bin each oscillator by the change in its quantum number."""
    freq = result['frequency']
    weights = []
    levels = np.arange(n)
    changes = levels[:, None]-levels+n-1
    for f, k in zip(freq, result['displacement']):
        q = np.exp(-f/(KT*result['temperature']))
        s, d = _integrals(n, 1., k)
        weights.append([np.bincount(changes.ravel(), ((1-q)*q**levels*p).ravel())
                        for p in (s*s, s*d, d*d)])
    d = result['nac']*np.sqrt(WN*freq)
    grid = np.arange(1-n, n)
    shift = grid[:, None, None]*freq[0]+grid[None, :, None]*freq[1]+grid*freq[2]
    lines = voigt_profile(result['e00']-shift, result['sigma'], result['gamma'])
    total = 0.
    # Multiply the two amplitudes before summing to preserve interference.
    for i, j in np.ndindex(3, 3):
        terms = [w[(i == k)+(j == k)] for k, w in enumerate(weights)]
        total += d[i]*d[j]*np.einsum('ijk,i,j,k->', lines, *terms)
    return 4*np.pi**2*nist.LIGHT_SPEED_SI*100*total


def _kernel(s, n, singlet):
    """Spin-adapted singles overlap from minors of the occupied overlap.

    The same-spin determinant has one row and one column replaced. The
    opposite-spin term replaces one row and one column in separate determinants.
    """
    a = s[:n, :n]
    inv = np.linalg.inv(a)
    col = inv @ s[:n, n:]
    row = s[n:, :n] @ inv
    schur = s[n:, n:]-row @ s[:n, n:]
    factor = 2*np.linalg.det(a)**2

    def project(x):
        d = inv.T @ x @ schur.T
        if singlet:
            d += 2*row.T*(col*x).sum()
        return factor*d
    return project


def overlaps(td, other, state, final):
    """Evaluate all occupied minors, following the phase of the displaced ket."""
    a, b = td._scf, other._scf
    x, y = other.xy[state-1]
    cross = gto.intor_cross('int1e_ovlp', a.mol, b.mol)
    # The mean metric has the symmetric first derivative of the overlap.
    parallel = .5*(a.get_ovlp()+b.get_ovlp())
    out = []
    for s in (cross, parallel):
        project = _kernel(a.mo_coeff.T @ s @ b.mo_coeff, len(x), td.singlet)
        px = project(x)
        py = 0 if np.isscalar(y) else project(y)

        def overlap(root):
            u, v = td.xy[root-1]
            return (u*px-v*py).sum()

        same = overlap(state)
        if abs(same) < .99:
            raise RuntimeError('displaced root lost its reference character')
        out.append(np.sign(same)*overlap(final))
    return out


CASES = {f'{xc}-{"tda" if tda else "td"}-{"s" if singlet else "t"}': (xc, tda, singlet)
         for xc in ('rhf', 'pbe0') for tda in (True, False) for singlet in (True, False)}


def water(name, gpu=False, mol=None):
    xc, tda, singlet = CASES[name]
    if mol is None:
        mol = gto.M(atom='O 0 0 0; H .1 .75 .52; H 0 -.78 .6', basis='def2-svp', verbose=0)
    return solve(mol, xc, tda, gpu=gpu, level=1, dense=True, singlet=singlet, polish=not gpu)


def difference(td, solve_moved, state, final, direction, step):
    """Central derivatives of both couplings and both total energies."""
    values = []
    for sign in (-1, 1):
        xyz = td.mol.atom_coords()+sign*step*direction
        other = solve_moved(td.mol.set_geom_(xyz, unit='Bohr', inplace=False))
        i, f = state-1, final-1
        values.append([*overlaps(td, other, state, final), other._scf.e_tot+other.e[i],
                       other._scf.e_tot+other.e[f]])
    return (np.array(values[1])-values[0])/(2*step)


def check_derivatives(name, td, result, step=8e-4):
    raw = nr.nacme(td, result['state'], final=1, etf=False)
    analytic = np.stack([raw, result['cartesian_nac'], result['initial_gradient'],
                         result['final_gradient']])
    approx = []
    for h in (step, .5*step):
        fd = np.empty_like(analytic)
        for a, j in np.ndindex(raw.shape):
            direction = np.zeros_like(raw)
            direction[a, j] = 1.
            fd[:, a, j] = difference(td, lambda mol: water(name, mol=mol),
                                     result['state'], 1, direction, h)
        approx.append(fd)
    approx.append((4*approx[1]-approx[0])/3)
    errors = abs(analytic-np.array(approx)).max(axis=(2, 3))
    return dict(step=step, coarse=errors[0].tolist(), fine=errors[1].tolist(),
                extrapolated=errors[2].tolist(), raw=raw.tolist())


def _summary(r):
    return dict(rate=r['rate'], backend=r['backend'], spectral_backend=r['spectral_backend'],
                gap=r['coupling_gap'], e00=r['e00'],
                frequency=r['frequency'].tolist(), displacement=r['displacement'].tolist(),
                nac=r['nac'].tolist(), cartesian=r['cartesian_nac'].tolist(),
                translation=float(abs(r['cartesian_nac'].sum(axis=0)).max()),
                residual=r['response_residual'])


def check(name, gpu=False, finite_difference=True, spectral_backend='cpu'):
    if name == 'lih':
        surfaces = [minimum(i) for i in (1, 4)]
        result = lih_pair(surfaces, gpu, spectral_backend)
        return dict(name=name, **_summary(result), surfaces=surfaces,
                    thermal=[oscillator_sum(result, n) for n in (48, 72)])
    td = water(name, gpu)
    state = 2 if td.singlet else 3
    options = dict(state=state, final=1, gamma=100., sigma=60., temperature=400., spectral_backend=spectral_backend)
    result = nr.ic_from_td(td, **options)
    # Hold the CPU Hessian fixed to separate projection from electronic errors.
    mf = (water(name) if gpu else td)._scf.copy()
    mf.conv_tol_cpscf = 1e-11
    fixed = nr.ic_from_td(td, hessian=mf.Hessian().kernel(), **options)
    row = dict(name=name, **_summary(result), fixed_rate=fixed['rate'], fixed_e00=fixed['e00'],
               thermal=[water_sum(result, n) for n in (24, 40)])
    if gpu:
        raw = nr.nacme(td, state, final=1, etf=False)
        row['raw'] = raw.tolist()
        if name in ('rhf-tda-s', 'rhf-td-s'):
            from gpu4pyscf.nac.tdrhf import NAC
            from electrolites._population import host
            # This comparison driver scales NumPy forces by the TD energies.
            other = td.copy()
            other.e = host(td.e)
            driver = NAC(other)
            driver.cphf_conv_tol = 1e-10
            _, direct, _, etf = driver.kernel(states=(1, state))
            row['gpu4pyscf'] = [float(abs(direct-raw).max()),
                                float(abs(etf-result['cartesian_nac']).max())]
    elif finite_difference:
        row.update(check_derivatives(name, td, result))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=[*CASES, 'lih', 'all'])
    parser.add_argument('--gpu', action='store_true', help='use GPU electronic response')
    parser.add_argument('--spectral-backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--no-fd', action='store_true')
    args = parser.parse_args()
    for name in [*CASES, 'lih'] if args.case == 'all' else [args.case]:
        print(json.dumps(check(name, args.gpu, not args.no_fd, args.spectral_backend), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
