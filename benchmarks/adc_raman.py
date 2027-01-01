"""Independent Raman slopes and absolute gas-phase checks.

python -m benchmarks.adc_raman
python -m benchmarks.adc_raman --hydrogen
python -m benchmarks.adc_raman --orca
python -m benchmarks.adc_raman --respondo
"""
import argparse
import json

import numpy as np
from numpy.testing import assert_allclose
from pyscf import scf
from pyscf.data import nist
from scipy import constants

from electrolites import adc_raman as raman, vibrations
from . import adc_df, adc_polarizability as ap, radc_cvs, vibrations as orca
from .adc_polarizability import _max

_WN = nist.HARTREE2WAVENUMBER


def native():
    """Reproject raw ORCA 7 Cartesian data from every archived Raman calculation."""
    data = json.loads(orca.DATA.read_text())
    for name, row in data['cases'].items():
        if 'activity' not in row:
            continue
        mol, hessian, mass = orca.inputs(row)
        r = raman.project(mol, hessian, orca.cartesian(row), mass=mass, laser_nm=532.)
        nu = _max(r.frequency-row['frequency'][-len(r.frequency):])
        activity = _max(r.stokes.activity[0]-row['activity'])
        rho = _max(r.stokes.depolarization[0]-row['depolarization'])
        assert nu < .001 and activity < 1.e-5 and rho < 1.e-6
        yield dict(name=name, n=len(r.frequency), frequency=nu, activity=activity, rho=rho)


def _displaced(mf, dr):
    """Fresh RHF calculation without scanner orbitals or density guesses."""
    mol = mf.mol.set_geom_(mf.mol.atom_coords()+dr, unit='Bohr', inplace=False)
    trial = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=160)
    assert trial.converged
    return trial


def _five_point(mf, mode, tensor, h):
    # Use a different spatial step and combine all four evaluations directly.
    return sum(weight*tensor(_displaced(mf, i*h*mode))
               for i, weight in [(-2, 1.), (-1, -8.), (1, 8.), (2, -1.)])/(12.*h)


def determinants(name, fit=False, gpu=False):
    """Full spin-adapted determinant sums at each independent displacement."""
    mf, frozen = ap.molecule(name)
    nm, width = np.array([355., 1064.]), .12
    h = mf.Hessian().kernel()
    r = raman.run(mf, h, laser_nm=nm, convention='midpoint', gamma_ev=width, frozen=frozen,
                  auxbasis=adc_df.RI if fit else None, gpu=gpu, block_size=2, batch_size=3)
    error = []
    for i, mode in enumerate(r.modes):
        laser = 1.e7/nm
        z = np.r_[laser-r.frequency[i]/2., laser+r.frequency[i]/2.]/_WN
        z = z+.5j*width/nist.HARTREE2EV

        def response(trial):
            states = ap.determinant_states(trial, frozen, fit)
            return sum(ap.sos(states, z))

        t = _five_point(mf, mode, response, .004)
        ref = np.concatenate((r.stokes.derivative[:, i], r.anti_stokes.derivative[:, i]))
        error.append(_max(t-ref))
    assert max(error) < 1.e-5, (name, error)
    return dict(name=name, fit=fit, gpu=gpu, modes=len(error), derivative=max(error),
                min_overlap=r.metadata['min_overlap'], residual=r.metadata['residual'],
                correction=_max(r.metadata['correction']))


def author(gpu=False):
    """Independent damped water bending derivative using the original Gator solver."""
    adcc, respondo = ap.author_modules()
    mf = ap.molecule('water')[0]
    h = mf.Hessian().kernel()
    z = .075+.003j
    def response(trial):
        matrix = ap.author_matrix(trial, adcc)
        return respondo.complex_polarizability(
            matrix, omega=z.real, gamma=z.imag, solver='cpp', fold_doubles=True,
            conv_tol=1.e-11, callback=lambda *args, **kwargs: None)

    # Complete the external reference first so optional adcc backends can
    # load their host libraries independently of the CUDA driver.
    modes = vibrations._modes(mf.mol, h, mf.mol.atom_mass_list(isotope_avg=True))[1]
    ref = _five_point(mf, modes[0], response, .004)
    r = raman.run(mf, h, laser_nm=1.e7/(z.real*_WN), gamma_ev=2.*z.imag*nist.HARTREE2EV,
                  indices=[0], gpu=gpu)
    delta = _max(r.stokes.derivative[0, 0]-ref)
    assert delta < 1.e-6, delta
    return dict(name='water bend', gpu=gpu, adcc=adcc.__version__,
                respondo=respondo.__version__, error=delta,
                frequency=r.frequency[0], activity=r.stokes.activity[0, 0])


def hydrogen(basis, gpu=False):
    """H2 with the spectroscopic harmonic curvature and equilibrium distance."""
    mf = radc_cvs.reference('H 0 0 0; H 0 0 .74144', basis)
    mass = np.array([1.00782503223]*2)
    harmonic = 4401.213
    stretch = np.array([0., 0., 1., 0., 0., -1.])
    h = np.outer(stretch, stretch)*(.5*mass[0]*nist.AMU2AU)*(harmonic/_WN)**2
    values, cross = [], []
    for model in ('static', 'incident'):
        r = raman.run(mf, h, mass=mass, laser_nm=488., convention=model, gpu=gpu)
        assert_allclose(r.frequency, harmonic, atol=1.e-6, rtol=0.)
        t = r.stokes.transition[0, 0]
        delta = t[2, 2]-t[0, 0]
        a = t.trace()/3.
        assert_allclose(t[0, 0], t[1, 1], atol=1.e-9, rtol=0.)
        # Shelton Table II uses the Q(1) rotational factor 8/225.
        values.append(np.sqrt(abs(a)**2+8./225.*abs(delta)**2))
        # The orientation-averaged parallel detector includes all final
        # molecular orientations, with a different factor 4/45.
        p = np.eye(3)[0]
        lines = r.stokes.lines(polarization=(p, p), orientational_average=True)
        bohr = constants.physical_constants['Bohr radius'][0]
        area = lines['cross_section'][0, 0]*bohr**2
        x = 1.e7/488.
        exact = (2.*np.pi*100.*bohr)**4*x*(x-harmonic)**3*bohr**2
        exact *= r.stokes.occupation[0]*(abs(a)**2+4./45.*abs(delta)**2)
        assert_allclose(area, exact, rtol=1.e-7, atol=0.)
        cross.append(area)
    return dict(name='H2', basis=basis, gpu=gpu, harmonic=harmonic, measured_Q1=4156.,
                q1_au=values, reference=[.7492, .7994], parallel_m2_sr=cross,
                dimension=r.metadata['dimension'], correction=_max(r.metadata['correction']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--hydrogen', action='store_true')
    g.add_argument('--orca', action='store_true')
    g.add_argument('--respondo', action='store_true')
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    if args.orca:
        for row in native():
            print(json.dumps(row))
    elif args.respondo:
        print(json.dumps(author(args.gpu)))
    elif args.hydrogen:
        for basis in ('aug-cc-pvdz', 'aug-cc-pvtz', 'aug-cc-pvqz'):
            print(json.dumps(hydrogen(basis, args.gpu)))
    else:
        for name in ('water', 'h2', 'lih', 'frozen'):
            for fit in (False, True):
                print(json.dumps(determinants(name, fit, args.gpu)))


if __name__ == '__main__':
    main()
