"""Fresh analytic and displaced isodensity SCF calculations.

Run python -m benchmarks.isodensity_hessian [--model mix] [--stencil]
[--gpu]. Every energy probe starts from an independent SCF guess.
"""
import argparse
from functools import lru_cache
import json

import numpy as np
from pyscf import dft, gto, scf
from pyscf.data import nist
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from benchmarks.draco_hessian import RADICAL, TURN, WATER, _probe, _values
from electrolites import drop, isodensity_hessian as iso, moist, pressure
from electrolites._population import host


MODELS = {'cpcm': 'C-PCM', 'cosmo': 'COSMO', 'iefpcm': 'IEF-PCM', 'ssvpe': 'SS(V)PE',
          'lpb': 'LPB', 'nle': 'NLE', 'dpcm': 'DPCM', 'slic': 'SLIC', 'mix': 'C-PCM'}
PARAMS = {'lpb': dict(kappa=.2), 'nle': dict(correlation_length=2., eps_inf=1.9),
          'slic': dict(slic=moist.SLIC_WATER), 'mix': dict(nonelectrostatic='water')}


def _case(mol, *, model='cpcm', xc=None, gpu=False, fit=False, point=False, scheme='DROP',
          order=11, eps=78.3553, tolerance=1.e-9, isovalue=.001, nle_source=None):
    mf = dft.KS(mol, xc=xc) if xc else scf.UHF(mol) if mol.spin else scf.RHF(mol)
    if xc:
        mf.grids.atom_grid, mf.grids.prune = (30, 110), None
        mf.small_rho_cutoff = 0.
    if fit:
        mf = mf.density_fit()
    if gpu:
        mf = mf.to_gpu()
        mf.direct_scf = False
    settings = dict(lebedev_order=order, scheme=scheme, isovalue=isovalue)
    if model in ('pv', 'gost'):
        load = dict(pv=10.) if model == 'pv' else dict(gostshyp=10.)
        mf = pressure.attach(mf, **load, surface_discretization_method='ISODENSITY', **settings)
    else:
        mf = moist.attach(mf, MODELS[model], eps, cavity='ISODENSITY', point_potential=point,
                          nle_source=nle_source, **settings, **PARAMS.get(model, {}))
        if model == 'mix':
            mf = pressure.attach(mf, gostshyp=10., pv=2.)
    mf.run(conv_tol=1.e-13, conv_tol_grad=tolerance, max_cycle=300)
    if not mf.converged:
        raise RuntimeError('isodensity SCF failed to converge')
    return mf


def check(mol, options, *, steps=(.004, .002), stencil=False, strict=True, angular=True, seed=314,
          build=_case, driver=iso):
    """Report gradient, energy, dipole and external motion checks at the same geometry."""
    mf = build(mol, **options)
    result = driver.vibrational(mf)
    x, n = mol.atom_coords(), mol.natm
    h, g, mu = (result[k] for k in ('hessian', 'gradient', 'dipole_derivative'))
    out = {k: result[k] for k in ('points', 'branches', 'anchors', 'multiple', 'translation',
                                   'rotation', 'asymmetry', 'dipole_translation',
                                   'gradient_check', 'response_residual')}
    energy = float(mf.energy_tot())
    out.update(energy=energy, scf_energy_update=energy-float(mf.e_tot),
               frequencies=result['modes']['all_frequencies'].tolist(),
               ir=result['modes']['ir_intensity'].tolist())
    if stencil:
        other = driver.analyze(mf, method='gradient', step=.001, order=4, strict_surface=strict)
        out.update(full_hessian=abs(other['hessian']-h).max(),
                   full_dipole=abs(other['dipole_derivative']-mu).max(),
                   stencil_asymmetry=other['asymmetry'], stencil_changes=other['surface_changes'],
                   overlap=other['minimum_overlap'])

    def at(y):
        return build(mol.set_geom_(y, unit='Bohr', inplace=False), **options)

    center = iso._surface(mf)
    direction = np.random.default_rng(seed).normal(size=(n, 3))
    direction /= np.linalg.norm(direction)
    probes = [('direction', direction, np.zeros_like(x), lambda t: x+t*direction)]
    if angular:
        axis = np.array([2., 3., 1.])/np.sqrt(14.)
        centered = x-x.mean(0)
        vel = np.cross(axis, centered)
        probes.append(('angular', vel, np.cross(axis, vel),
                       lambda t: Rotation.from_rotvec(t*axis).apply(centered)+x.mean(0)))
        turned = driver.analyze(at(x @ TURN.T+[2., .3, -.7]))
        out.update(quarter_turn=abs(turned['hessian']-TURN @ h @ TURN.T).max(),
                   dipole_turn=abs(turned['dipole_derivative']-TURN @ mu @ TURN.T).max())
    out['changes'] = []
    for key, velocity, acceleration, path in probes:
        hv = np.einsum('abxy,by->ax', h, velocity)
        curvature = (velocity*hv+acceleration*g).sum()
        target = np.r_[(g*velocity).sum(), hv.ravel(), np.einsum('ax,axy->y', velocity, mu)]

        @lru_cache(None)
        def value(t):
            other = at(path(t))
            v = _values(other)
            change = iso._change(center, iso._surface(other))
            if change:
                out['changes'].append([key, t, change])
                if strict:
                    raise ValueError(f'surface changed for {key} at {t:g} ({change})')
            return v

        out[key] = [_probe(value, energy, target, curvature, step) for step in steps]
        out[key+'_curvature'] = curvature
    return out


def stretch(options, basis='sto-3g', *, build=_case, driver=iso, strict=False):
    """Stationary hydrogen fluoride stretch checked against energies and dipoles."""
    def at(distance):
        mol = gto.M(atom=[('F', (0., 0., 0.)), ('H', (0., 0., distance))],
                    unit='Bohr', basis=basis, verbose=0)
        return build(mol, **options)

    distance = brentq(lambda r: _values(at(r))[6], 1.45, 2.28, xtol=1.e-9)
    mf = at(distance)
    result = driver.vibrational(mf)
    mass = mf.mol.atom_mass_list(isotope_avg=True)
    energy = float(mf.energy_tot())
    freq = result['modes']['frequency'].item()
    out = dict(distance=distance, max_gradient=abs(result['gradient']).max(), frequency=freq,
               ir=result['modes']['ir_intensity'].item())
    center = iso._surface(mf)

    @lru_cache(None)
    def value(delta):
        other = at(distance+delta)
        change = iso._change(center, iso._surface(other))
        if change:
            if strict:
                raise ValueError(f'surface changed for stretch at {delta:g} ({change})')
            out.setdefault('changes', []).append([delta, change])
        return np.r_[float(other.energy_tot())-energy, host(other.dip_moment(unit='AU', verbose=0))]

    # For neutral HF a change in bond length at fixed fluorine is
    # equivalent to a stretch about the center of mass plus a translation.
    inv_mass = (1./mass).sum()
    factor = np.pi*nist.ALPHA**2*nist.AVOGADRO*nist.BOHR_SI/(3000*nist.AMU2AU)
    for step in (.004, .002):
        p, m, pp, mm = (value(k*step) for k in (1., -1., 2., -2.))
        curvature = (16.*(p[0]+m[0])-pp[0]-mm[0])/(12.*step**2)
        slope = (8.*(p-m)-pp+mm)[1:]/(12.*step)
        probe = np.sqrt(curvature*inv_mass/nist.AMU2AU)*nist.HARTREE2WAVENUMBER
        intensity = (slope @ slope)*inv_mass*factor
        out[str(step)] = dict(energy_frequency=probe, residual=abs(freq-probe),
                              dipole_ir=intensity, ir_residual=abs(out['ir']-intensity))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('gpu', 'fit', 'point', 'radical', 'stencil', 'stretch',
                   'allow-switch', 'no-angular'):
        parser.add_argument('--'+option, action='store_true')
    parser.add_argument('--model', choices=(*MODELS, 'pv', 'gost'), default='cpcm')
    parser.add_argument('--nle-source', choices=('potential', 'mixed'))
    parser.add_argument('--basis', default='sto-3g')
    parser.add_argument('--xc')
    parser.add_argument('--order', type=int, default=11)
    parser.add_argument('--scheme', choices=drop.SCHEMES, default='DROP')
    parser.add_argument('--isovalue', type=float, default=.001)
    parser.add_argument('--tolerance', type=float, default=1.e-9)
    args = parser.parse_args()
    if args.nle_source and args.model != 'nle':
        parser.error('--nle-source requires --model nle')
    kwargs = {k: v for k, v in vars(args).items() if k not in (
        'basis', 'radical', 'stencil', 'stretch', 'allow_switch', 'no_angular')}
    if args.stretch:
        if args.model == 'mix':
            parser.error('the accessible-area model in mix has no fluorine tension for HF')
        result = stretch(kwargs, args.basis)
    else:
        mol = gto.M(atom=RADICAL if args.radical else WATER, spin=int(args.radical),
                    basis=args.basis, verbose=0)
        result = check(mol, kwargs, stencil=args.stencil, strict=not args.allow_switch,
                       angular=not args.no_angular)
    print(json.dumps(dict(options=vars(args), **result)))


if __name__ == '__main__':
    main()
