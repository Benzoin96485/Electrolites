"""Fresh energy, gradient, solute dipole and rotation tests for DRACO Hessians.

The default is an invented model. --archive uses the user's DRACO 1.0.0
data and --ceh also uses a local xTB binary. Neither is downloaded.
"""
import argparse
import json

import numpy as np
from pyscf import dft, gto, scf
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from electrolites import draco, draco_hessian, moist
from electrolites._population import host

# Invented for algebra tests. These numbers are not a fitted solvent model.
EXAMPLE = {'H': (.27, .06, -.05), 'O': (.32, -.04, .07, .16),
           'F': (.20, .01, -.03), 'N': (.25, -.02, .04), 'C': None}
WATER = 'O .1 .05 .02; H .14 .77 -.59; H -.12 -.75 -.6'
RADICAL = 'N .02 0 .10; H 0 .80 -.5; H .05 -.79 -.47'
TURN = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


def _case(mol, *, archive=False, ceh=False, gpu=False, model='cpcm', xc=None,
          gaussian=False, order=23, drop=False, fit=False, tolerance=1.e-9):
    mf = dft.KS(mol, xc=xc) if xc else scf.HF(mol)
    if xc:
        mf.grids.atom_grid, mf.grids.prune = (30, 110), None
        mf.small_rho_cutoff = 0.
    if fit:
        mf = mf.density_fit()
    if gpu:
        mf = mf.to_gpu()
    settings = dict(cavity='DROP' if drop else 'ISWIG', lebedev_order=order,
                    point_potential=not gaussian)
    if archive:
        mf = draco.attach(mf, 'water', model, charges='ceh' if ceh else 'eeq',
                          step=.002, **settings)
    else:
        if ceh or model == 'smd':
            raise ValueError('the CEH and SMD examples need --archive')
        name = 'COSMO' if model == 'cosmo' else 'C-PCM'
        mf = moist.attach(mf, name, radii=draco.Draco(EXAMPLE, acidity=.10), **settings)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-13, tolerance, 350
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('SCF failed to converge')
    return mf


def _values(mf):
    """Independent derivatives through the public SCF API."""
    gradient = mf.nuc_grad_method()
    if hasattr(mf, 'xc'):
        gradient.grid_response = True
    g = host(gradient.kernel())
    dipole = host(mf.dip_moment(unit='AU', verbose=0))
    # Rebuild the final SCF potential. Tiny errors left by incremental
    # Fock updates would otherwise be divided by the squared displacement.
    return np.r_[float(mf.energy_tot()), g.ravel(), dipole]


def _probe(function, value, target, curvature, step):
    """Fourth-order central energy curvature and first derivatives."""
    p, m, pp, mm = (function(t*step) for t in (1., -1., 2., -2.))
    fd = (8.*(p-m)-pp+mm)/(12.*step)
    h = (16.*((p[0]-value)+(m[0]-value))-(pp[0]-value)-(mm[0]-value))/(12.*step**2)
    error = abs(target-fd)
    return dict(step=step, energy2=abs(h-curvature), energy1=error[0],
                gradient1=error[1:-3].max(), dipole1=error[-3:].max())


def check(mol, options, *, steps=(.004, .002), stencil=False, strict=True):
    """Rebuild the SCF independently for every displacement and orientation."""
    mf = _case(mol, **options)
    x = mol.atom_coords()
    n = mol.natm
    numerical = options.get('drop') or options.get('ceh')
    result = draco_hessian.vibrational(mf, method='gradient' if numerical else 'response',
                                       step=.002, strict_surface=strict)
    h, mu, g = (result[k] for k in ('hessian', 'dipole_derivative', 'gradient'))
    out = {k: result[k] for k in ('points', 'method', 'minimum_margin', 'translation', 'rotation',
                                   'asymmetry', 'dipole_translation', 'stencil_evaluations')}
    energy = float(mf.energy_tot())
    out.update(energy=energy, scf_energy_update=energy-float(mf.e_tot),
               frequencies=result['modes']['all_frequencies'].tolist(),
               ir=result['modes']['ir_intensity'].tolist())
    if not numerical:
        fixed = result['electrostatic']
        out.update(response_residual=result['response_residual'],
                   gradient_check=result['electrostatic_check'],
                   radius_curvature=abs(fixed['radius_curvature']).max(),
                   fixed_density_radius_terms=abs(fixed['hessian']-fixed['fixed_radii']).max())
    if stencil and not numerical:
        other = draco_hessian.analyze(mf, method='gradient', step=.001, order=4,
                                      strict_surface=strict)
        out.update(full_hessian=abs(other['hessian']-h).max(),
                   full_dipole=abs(other['dipole_derivative']-mu).max(),
                   stencil_asymmetry=other['asymmetry'])
    else:
        other = result
    out['changed_stencil_points'] = len(other.get('surface_changes', ()))

    def at(y):
        m = mol.set_geom_(y, unit='Bohr', inplace=False)
        return _case(m, **options)

    unit = np.random.default_rng(314).normal(size=(n, 3))
    unit /= np.linalg.norm(unit)
    axis = np.array([2., 3., 1.])/np.sqrt(14.)
    centered = x-x.mean(0)
    for key, vel, acc, path in (
            ('direction', unit, np.zeros_like(unit), lambda d: x+d*unit),
            ('angular', np.cross(axis, centered), np.cross(axis, np.cross(axis, centered)),
             lambda d: Rotation.from_rotvec(d*axis).apply(centered)+x.mean(0))):
        hv = np.einsum('abxy,by->ax', h, vel)
        curvature = (vel*hv+acc*g).sum()
        target = np.r_[(g*vel).sum(), hv.ravel(), np.einsum('ax,axy->y', vel, mu)]
        out[key] = [_probe(lambda d: _values(at(path(d))), energy, target,
                           curvature, step) for step in steps]
        out[key+'_curvature'] = curvature
    if not numerical:
        turned = draco_hessian.analyze(at(x @ TURN.T+[2., .3, -.7]), step=.002)
        out.update(quarter_turn=abs(turned['hessian']-TURN @ h @ TURN.T).max(),
                   dipole_turn=abs(turned['dipole_derivative']-TURN @ mu @ TURN.T).max())
    return out


def stretch(options, basis='sto-3g'):
    """A linear HF stationary stretch and independent reduced-mass check."""
    from pyscf.data import nist

    def reference(distance):
        mol = gto.M(atom=[('F', (0., 0., 0.)), ('H', (0., 0., distance))],
                    unit='Bohr', basis=basis, verbose=0)
        return _case(mol, **options)
    root = brentq(lambda r: _values(reference(r))[6], 1.4, 2.4, xtol=1.e-9)
    mf = reference(root)
    val = draco_hessian.vibrational(mf)
    mass = mf.mol.atom_mass_list(isotope_avg=True)
    freq = val['modes']['frequency']
    step = .003
    central = float(mf.energy_tot())
    curvature = sum(w*(float(reference(root+d*step).energy_tot())-central)
                    for d, w in ((1, 16), (-1, 16), (2, -1), (-2, -1)))/(12*step**2)
    fd = np.sqrt(curvature*(1./mass).sum()/nist.AMU2AU)*nist.HARTREE2WAVENUMBER
    return dict(distance=root, max_gradient=abs(val['gradient']).max(), frequency=freq.item(),
                ir=val['modes']['ir_intensity'].item(), energy_frequency=fd,
                residual=abs(fd-freq.item()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'ceh', 'gpu', 'gaussian', 'drop', 'fit', 'stencil',
                 'allow-switch', 'radical', 'stretch'):
        parser.add_argument('--'+name, action='store_true')
    parser.add_argument('--model', choices=('cpcm', 'cosmo', 'smd'), default='cpcm')
    parser.add_argument('--basis', default='sto-3g')
    parser.add_argument('--xc')
    parser.add_argument('--order', type=int, default=23, help='Lebedev order')
    args = parser.parse_args()
    opts = vars(args).copy()
    for name in ('stencil', 'allow_switch', 'radical', 'stretch', 'basis'):
        opts.pop(name)
    if args.stretch:
        if args.ceh or args.drop or args.radical:
            parser.error('--stretch needs a closed-shell response calculation')
        data = stretch(opts, args.basis)
    else:
        mol = gto.M(atom=RADICAL if args.radical else WATER, spin=int(args.radical),
                    basis=args.basis, verbose=0)
        data = check(mol, opts, stencil=args.stencil, strict=not args.allow_switch)
    print(json.dumps(dict(options=vars(args), results=data), indent=2))


if __name__ == '__main__':
    main()
