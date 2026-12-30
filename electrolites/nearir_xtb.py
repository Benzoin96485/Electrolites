"""Mixed-level semidiagonal NEARIR using GFN2-xTB for the displacements.

See docs/M3_NEARIR_XTB.md for the order of the expansion and controls.
"""
from collections.abc import Mapping

import numpy as np
from pyscf.data import nist

from . import anharmonic as an
from ._harmonic_modes import _normal_modes
from .vibrational_average import _array, _stencil

__all__ = ['force_field']


def _xtb_evaluator(mol, options, info):
    from . import xtb

    allowed = {'backend', 'device', 'temperature', 'accuracy', 'max_cycle',
               'executable', 'scratch', 'timeout'}
    if not isinstance(options, Mapping) or not set(options) <= allowed:
        raise ValueError('unexpected GFN2-xTB option')
    # The backends translate the accuracy keyword into distinct SCC
    # thresholds. Dipole second differences amplify any residual by h^-2.
    kwargs = dict(options)
    backend = kwargs.get('backend', 'tblite')
    kwargs.setdefault('accuracy', {'native': .001, 'xtb': .0001}.get(backend, 1.e-6))
    info.update(accuracy=kwargs['accuracy'], temperature=kwargs.get('temperature', 300.),
                device=str(kwargs.get('device', 'cpu')))

    def evaluate(x, gradient):
        other = mol.set_geom_(x, unit='Bohr', symmetry=False, inplace=False)
        result = xtb.run(other, gfn=2, grad=gradient, **kwargs)
        if result.dipole is None:
            raise RuntimeError('NEARIR needs xTB dipoles. For tblite use version 0.8 or newer')
        info.update(method=result.method, backend=result.backend, version=result.version)
        return result.energy, result.dipole, result.gradient

    return evaluate


def _derivatives(x, d, evaluate, step, extrapolate, stencil):
    """Central derivatives in dimensionless q using only O(m²) storage."""
    m = len(d)
    gradient = stencil == 'gradient'
    count = 0

    def point(coords, need=False):
        nonlocal count
        e, mu, g = evaluate(coords, need)
        count += 1
        value = np.r_[_array(e, 'energy', ()), _array(mu, 'dipole', (3,))]
        if need:
            # Every projected component i is used in phi_ijj. The xTB
            # gradient at the high-level minimum generally does not vanish.
            force = _array(g, 'gradient', x.shape)
            value = np.r_[value, np.einsum('ixy,xy->i', d, force)]
        return value

    zero = point(x.copy(), gradient)
    axes = {}

    def singles(h):
        if h not in axes:
            axes[h] = np.array([[point(x+s*h*di, gradient) for di in d] for s in (1, -1)])
        return axes[h]

    def at(h):
        plus, minus = singles(h)
        odd = plus-minus
        even = plus+minus-2*zero
        mu1 = odd[:, 1:4]/(2*h)
        mu2 = np.empty((m, m, 3))
        diag = np.diag_indices(m)
        mu2[diag] = even[:, 1:4]/h**2
        if gradient:
            cubic = even[:, 4:].T/h**2
        else:
            plus2, minus2 = singles(2*h)
            cubic = np.empty((m, m))
            cubic[diag] = (plus2[:, 0]-minus2[:, 0]-2*odd[:, 0])/(2*h**3)
        for i in range(m):
            for j in range(i):
                # All four corners keep the result covariant under normal
                # mode sign changes even at finite h. No pair gradients.
                pp, pm, mp, mm = (point(x+h*(a*d[i]+b*d[j]))
                                  for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)))
                mu2[i, j] = mu2[j, i] = (pp-pm-mp+mm)[1:4]/(4*h**2)
                if not gradient:
                    cubic[i, j] = (pp[0]+pm[0]-mp[0]-mm[0]-2*odd[i, 0])/(2*h**3)
                    cubic[j, i] = (pp[0]+mp[0]-pm[0]-mm[0]-2*odd[j, 0])/(2*h**3)
        return cubic, mu2, mu1, even[:, 0]/h**2

    values = at(step)
    if extrapolate:
        values = [(4*a-b)/3 for a, b in zip(values, at(2*step))]
    cubic, mu2, low_mu1, curvature = values
    return dict(cubic_ijj=cubic, dipole2=mu2, displaced_dipole1=low_mu1,
                displaced_curvature=curvature, displaced_dipole=zero[1:4].copy(),
                evaluations=count, gradients=1+2*m*(1+int(extrapolate)) if gradient else 0)


def force_field(ref, *, harmonic=None, mass=None, step=.1, extrapolate=False,
                stencil='gradient', xtb_options=None, evaluate=None, gradient_tol=1.e-5):
    """Build a two-mode force field for anharmonic.nearir at a harmonic minimum.

    ref is a converged SCF object. Alternatively supply a Mole and
    harmonic=(Cartesian Hessian, atomic polar tensor), both in atomic units
    at its geometry. The first dipole derivative and dimensionless normal
    modes always use this reference. The masses default to the most abundant
    isotopes, in amu. The displacement step is in dimensionless q.

    The displaced model supplies semidiagonal cubic force constants and
    second dipole derivatives. Default is gas-phase GFN2-xTB with tblite
    >= 0.8. xtb_options can pass backend, device, temperature, accuracy,
    max_cycle, executable, scratch or timeout to xtb.run. Default accuracy
    settings for tblite, native and the external executable are respectively
    1e-6, 1e-3 and 1e-4. Electronic temperature is in K.
    stencil='gradient' differentiates projected gradients twice. 'energy'
    uses energies alone for cubic constants. Both use symmetric dipole
    differences. extrapolate=True adds a second step 2h.

    Instead of GFN2-xTB, evaluate(coords_bohr, need_gradient) can return
    (energy_Eh, dipole_e_bohr, gradient_Eh_per_bohr or None). Supply all
    values in the same fixed molecular frame without geometry relaxation.
    The resulting field contains no three-distinct-mode cubic constants.
    """
    step = _stencil(step, extrapolate)
    if stencil not in ('gradient', 'energy'):
        raise ValueError("stencil must be 'gradient' or 'energy'")
    if evaluate is not None and (not callable(evaluate) or xtb_options is not None):
        raise ValueError('pass either a callable evaluate or xtb_options')
    mol = getattr(ref, 'mol', ref)
    n = mol.natm
    if getattr(mol, 'dimension', 0) or n < 2:
        raise ValueError('expected a molecule with at least two atoms')
    mass = _array(an._mass(mol, mass), 'mass', (n,))
    if np.any(mass <= 0.):
        raise ValueError('expected one positive mass per atom')
    x = mol.atom_coords()
    info = dict(method='custom')
    if evaluate is None:
        evaluate = _xtb_evaluator(mol, {} if xtb_options is None else xtb_options, info)
    if harmonic is None:
        if ref is mol or not getattr(ref, 'converged', False):
            raise ValueError('pass a converged SCF reference or explicit harmonic tensors')
        from . import _vcd
        force = abs(an._force(ref)).max()
        if force > an._number(gradient_tol, 'gradient_tol'):
            raise ValueError(f'optimize the geometry first (maximum force {force:.2g} Eh/bohr)')
        tensors, h = _vcd.response(ref, True, 1.e-11, 80)
        p = tensors['apt']
    else:
        h, p = harmonic
        h = _array(h, 'Hessian')
        p = _array(p, 'polar tensor')
    omega, modes = _normal_modes(x, mass, an._cartesian(h, n, 'Hessian'))
    if np.any(omega <= an.DEGENERATE):
        raise ValueError(f'not a minimum: lowest frequency {omega.min()*an.CM:.1f} cm^-1')
    p = an._polar(p, n)
    modes = modes.reshape(len(omega), n, 3)
    d = modes/np.sqrt(nist.AMU2AU*mass[:, None]*omega[:, None, None])
    field = _derivatives(x, d, evaluate, step, extrapolate, stencil)
    field.update(omega=omega, frequency=omega*an.CM, dipole1=d.reshape(len(d), -1) @ p,
                 has_dipole=True, coords=x, atoms=mol.atom_charges(), mass=mass.copy(),
                 displacement=d, modes=modes, step=step, extrapolate=extrapolate,
                 stencil=stencil, displaced_model=info)
    return field
