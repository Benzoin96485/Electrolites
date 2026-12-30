"""Stationary pressure stretches, IR and relaxation along a one-dimensional bond.

python -m benchmarks.pressure_td_stretch H2 --full
python -m benchmarks.pressure_td_stretch LiH
python -m benchmarks.pressure_td_stretch HeH+ --full

These are finite-grid model checks at a fixed orientation, with the first
atom at the origin. They are not spectroscopic predictions.
"""
import argparse
import json

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist
from scipy.optimize import brentq

from electrolites import _td_resolvent, pressure, pressure_td, pressure_td_hessian as hess
from electrolites._population import host
from .pressure_td import match
from .triplet_grad import _polish

# First atom, total charge, singlet root, pressure (GPa), TDA and full TD brackets (bohr).
SYSTEMS = {'H2': ('H', 0, 1, 50., (1.96, 2.05), (2.12, 2.20)),
           'H2-low': ('H', 0, 1, 2., (2.65, 3.2), (3.6, 4.15)),
           'LiH': ('Li', 0, 4, 5., (3.74, 3.81), (3.72, 3.78)),
           'HeH+': ('He', 1, 1, 50., (2.57, 2.64), (2.51, 2.57))}


def benchmark(system, *, full=False, gpu=False):
    symbol, charge, state, p, left, right = SYSTEMS[system]
    bracket = right if full else left
    scores = []

    def solve(r, q):
        mol = gto.M(atom=f'{symbol} 0 0 0; H 0 0 {r}', unit='Bohr', basis='6-31g',
                    charge=charge, verbose=0)
        mf = scf.RHF(mol)
        mf = pressure.attach(mf.to_gpu() if gpu else mf, q, q, lebedev_order=17)
        mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-10, max_cycle=180)
        if not mf.converged:
            raise RuntimeError('pressure SCF failed')
        _polish(mf, tol=2.e-12)
        pairs = (mol.nao-mol.nelec[0])*mol.nelec[0]
        return pressure_td.solve(mf, nstates=min(6, pairs), tda=not full)

    def stationary(q, bounds):
        def gradient(r):
            return pressure_td.kernel(solve(r, q), state)[1, 2]
        return brentq(gradient, *bounds, xtol=1.e-11)

    r = stationary(p, bracket)
    td = solve(r, p)
    a = hess.vibrational(td, state)
    if len(a['frequency']) != 1 or abs(a['gradient']).max() > 1.e-8:
        raise RuntimeError('a stationary stretch with positive curvature is required')
    x, y = _td_resolvent.orbital_blocks(td._bare._scf, False, td._field)
    triplet = min(np.linalg.eigvalsh(host(x+s*y))[0] for s in (1., -1.))
    if system == 'H2-low':
        return dict(system=system, full=full, pressure=p, distance=r, triplet_min=triplet,
                    gradient_max=abs(a['gradient']).max(), stable=bool(triplet > 0.))
    if triplet <= 0.:
        raise RuntimeError('unstable triplet orbital block')
    path = hess.path(a)['total']
    k, mix = a['hessian'][1, 1, 2, 2], path['geometry'][1, 2]
    dr = -mix/k
    relaxed = path['curvature']+mix*dr
    dmu = -path['field']+a['dipole_derivative'][1, 2]*dr

    def evaluate(distance, q):
        other = solve(distance, q)
        i, score = match(td, state, other)
        scores.append(score)
        if i+1 != state:
            raise RuntimeError('state order changed in stationary benchmark')
        return pressure_td.analyze(other, state)

    def displaced(q):
        rx = stationary(q, (r-.002, r+.002))
        d = evaluate(rx, q)
        return np.r_[rx, pressure_td.slopes(d)['total'], d['dipole']]

    step = .001
    numeric = (displaced(p+step)-displaced(p-step))/(2.*step)
    residual = numeric-np.r_[dr, relaxed, dmu]
    samples = []
    for delta in (.002, .001):
        lo, hi = evaluate(r-delta, p), evaluate(r+delta, p)
        curv = ((hi['energy']-a['energy'])+(lo['energy']-a['energy']))/delta**2
        grad = (hi['gradient'][1, 2]-lo['gradient'][1, 2])/(2.*delta)
        samples.append(np.r_[curv, grad, (hi['dipole']-lo['dipole'])/(2.*delta)])
    estimate = (4.*samples[1]-samples[0])/3.
    masses = td.mol.atom_mass_list(isotope_avg=True)
    reduced = np.prod(masses)/masses.sum()
    # The normal mode holds the center of mass fixed. In a charged system
    # shifting the first atom also changes the dipole about the lab origin.
    polar = estimate[2:].copy()
    polar[2] -= charge*masses[1]/masses.sum()
    intensity = (polar @ polar)/reduced*np.pi*nist.ALPHA**2*nist.AVOGADRO*nist.BOHR_SI/(3000*nist.AMU2AU)
    freq = np.sqrt(estimate[0]/(reduced*nist.AMU2AU))*nist.HARTREE2WAVENUMBER
    return dict(system=system, full=full, gpu=gpu, pressure=p, state=state, distance=r,
                separation=a['separation'], triplet_min=triplet, gradient_max=abs(a['gradient']).max(),
                force_constant=k, frequency=a['frequency'][0], ir=a['ir_intensity'][0],
                distance_rate=dr, curvature=path['curvature'], relaxed_curvature=relaxed,
                dipole_rate=dmu.tolist(), minimum_overlap=min(scores),
                distance_error=residual[0], curvature_error=residual[1],
                dipole_rate_error=abs(residual[2:]).max(), energy_error=estimate[0]-k,
                gradient_error=estimate[1]-k, frequency_error=freq-a['frequency'][0],
                ir_error=intensity-a['ir_intensity'][0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('system', choices=SYSTEMS)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    print(json.dumps(benchmark(**vars(parser.parse_args())), allow_nan=False))
