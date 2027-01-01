"""Analytic dipole and dispersive polarizability gradients in a moving RKB basis."""
from dataclasses import dataclass

import numpy as np

from . import _spinor_gradient as grad, _spinor_raman as deriv
from . import spinor_quadratic as quad, spinor_response as sr
from . import x2c_coulomb as fixed, x2c_spinor as sp
from ._population import host
from ._sf_dhf import adjoint
from ._x2c_gradient import centers

__all__ = ['kernel', 'activities', 'Result', 'Terms']


@dataclass(frozen=True)
class Terms:
    """Nuclear derivatives with a leading [atom, coordinate] pair."""
    operators: np.ndarray
    interaction: np.ndarray
    metric: np.ndarray
    nuclear: np.ndarray

    @property
    def total(self):
        return self.operators+self.interaction+self.metric+self.nuclear


@dataclass(frozen=True)
class Result:
    """Electronic plus nuclear response in atomic units per bohr.

    dipole[A,i,b] gives the static dipole derivative. polarizability[A,i,a,b]
    gives the complex response gradient at z, with output index a.
    """
    atoms: tuple
    z: complex
    dipole_terms: Terms
    polarizability_terms: Terms
    stationarity: float
    residual: float
    idempotency_error: float
    nullity: int

    @property
    def dipole(self):
        return self.dipole_terms.total

    @property
    def polarizability(self):
        return self.polarizability_terms.total


def _anti_commute(a, b):
    return .5*(a@b+b@a)


def _response(state, z, memory, reserve):
    """Quasienergy derivatives with one static or two opposite-frequency legs."""
    sys = state._system
    xp = sys.xp
    rot, stat, h, _, r = sr._prepare(state, True, None, memory, reserve)
    q = sr._source(rot, r)
    d = rot.o@adjoint(rot.o)
    f = sys.h+sys.potential(d)
    dc = quad._linear(rot, 0j, h, r, q)
    # The second optical leg is -z, including the sign of the imaginary
    # part. It corresponds to the transpose equation for a left response.
    a = quad._linear(rot, -z, h, r, q) if z else dc
    b = quad._linear(rot, z, h, r, q) if z else dc
    diag, rhs, defect = quad._mixed(rot, *a[:2], *b[:2])
    try:
        w, err, _ = sr._solve(h, 0j, rhs)
    except ArithmeticError as exc:
        if 'pole' in str(exc):
            raise ArithmeticError('opposite frequencies drive a static zero mode. '
                                  'An isolated reference is required') from exc
        raise
    dd = diag+sr._density(rot, w)
    n = len(f)
    dd = dd.reshape(3, 3, n, n)

    # For a time-independent nuclear displacement, i Pdot=[F,P] and P²=P
    # give PFP+i(Pdot P-P Pdot)/2 = (FP+PF)/2 in an orthonormal frame.
    y1 = _anti_commute(f, dc[0])+_anti_commute(dc[1], d)
    y2 = _anti_commute(f, dd)
    for i in range(3):
        y2[i] += _anti_commute(quad._potential(sys, dd[i]), d)
        y2[i] += _anti_commute(a[1][i], b[0])+_anti_commute(b[1], a[0][i])

    def raw(x):
        return sys.ao@x@sys.ao.T

    dy = raw(xp.concatenate([y1, y2.reshape(9, n, n)]))
    pd = raw(xp.concatenate([dc[0], dd.reshape(9, n, n)]))
    return pd, dy, raw(a[0]), raw(b[0]), (stat, max(dc[2], a[2], b[2], err), defect, dc[3])


def _operators(sys, atoms, d, pd, dy, da, db):
    xp = sys.xp
    op = xp.empty((len(atoms), 3, 12), dtype=xp.complex128)
    metric = xp.empty_like(op)
    one, field = grad._derivatives(sys), deriv.electric(sys)
    for i, atom in enumerate(atoms):
        dr = field(atom)
        for j, (h, s) in enumerate(one(atom)):
            op[i, j] = -xp.einsum('ij,nji->n', h, pd)
            metric[i, j] = xp.einsum('ij,nji->n', s, dy)
        op[i, :, :3] -= xp.einsum('xaij,ji->xa', dr, d)
        mixed = xp.einsum('xaij,bji->xab', dr, db)+xp.einsum('xbij,aji->xab', dr, da)
        op[i, :, 3:] -= mixed.reshape(3, 9)
    return host(op), host(metric)


def _interaction(state, atoms, pd, da, db, translation, memory, reserve):
    """Contract G^R(D0) with all densities and G^R(D_a) with D_b."""
    sys = state._system
    xp, m = sys.xp, sys.mol
    terms = xp.zeros((len(atoms), 3, 12), dtype=xp.complex128)
    skip = None
    if translation and len(atoms) == m.natm:
        counts = m.aoslice_by_atom()[:, 2:]
        skip = atoms.index(int(np.argmax(counts[:, 1]-counts[:, 0])))
    herm = xp.concatenate([state.rkb_density[None], .5*(da+adjoint(da)), -.5j*(da-adjoint(da))])
    for i, atom in enumerate(atoms):
        if i == skip:
            continue
        v = deriv.potential(sys, herm, atom, memory, reserve)
        terms[i] = -xp.einsum('xij,nji->xn', v[0], pd)
        t = xp.einsum('axij,bji->xab', v[1:4]+1j*v[4:], db)
        terms[i, :, 3:] -= t.reshape(3, 9)
        del v
    if skip is not None:
        terms[skip] = -terms.sum(axis=0)
    return host(terms)


def kernel(state, frequency=0., *, damping=0., atoms=None, translation=True, max_memory=None):
    """Static dipole and frequency-dependent polarizability derivatives.

    frequency and damping (Eh) specify the complex probe z. All four-component
    rotations respond. The analytic Cartesian derivatives use fixed nuclear
    charges, a fixed laboratory origin and an optional static bias field.
    translation=True can infer one interaction term by translational symmetry.
    No normal modes, scattering factors or resonant vibronic couplings are
    included. Check residuals before interpreting near-resonant derivatives.
    """
    if not isinstance(state, sp.Result):
        raise TypeError('expected an x2c_spinor.Result')
    sys = state._system
    atoms = centers(sys.mol, atoms, False)
    translation = fixed._boolean(translation, 'translation')
    freq, gamma = sr._frequencies(frequency, damping)
    if freq.ndim:
        raise ValueError('expected one frequency')
    z = complex(float(freq), gamma)
    memory = sys.max_memory if max_memory is None else fixed._positive(max_memory, 'max_memory')
    reserve = 16*3072*sys.m**2
    pd, dy, da, db, checks = _response(state, z, memory, reserve)
    d = state.rkb_density
    op, metric = _operators(sys, atoms, d, pd, dy, da, db)
    two = _interaction(state, atoms, pd, da, db, translation, memory,
                       state.workspace_mb*1.e6+reserve)
    if not np.isfinite([op, metric, two]).all():
        raise ArithmeticError('nonfinite spinor nuclear response')
    if max(np.max(abs(v[..., :3].imag)) for v in (op, metric, two)) > 1.e-7:
        raise ArithmeticError('complex static dipole derivative')
    nuclear = sys.mol.atom_charges()[list(atoms), None, None]*np.eye(3)
    dipole = Terms(*(v[..., :3].real for v in (op, two, metric)), nuclear)
    shape = (len(atoms), 3, 3, 3)
    polar = Terms(*(v[..., 3:].reshape(shape) for v in (op, two, metric)), np.zeros(shape))
    return Result(atoms, z, dipole, polar, *checks)

def activities(mol, hessian, derivative, *, mass=None):
    """Project dispersive gradients and average parallel and crossed intensities.

    derivative must be ordered (atom, xyz, outgoing, incoming) in bohr².
    Input mass in amu, harmonic Hessian in Eh/bohr². Return frequencies
    in cm^-1, Raman activities in angstrom^4/amu and depolarization ratios.
    Intensity components use the same factor 45 as the total activity.
    No photon-energy or thermal factors are applied.
    """
    from pyscf.data import nist
    from . import vibrations
    h, mass, asymmetry = vibrations._inputs(mol, hessian, mass)
    a = host(derivative)
    if (a.shape != (mol.natm, 3, 3, 3) or a.dtype.kind not in 'fciu'
            or not np.isfinite(a).all()):
        raise ValueError('expected finite (atom, xyz, outgoing, incoming) derivatives')
    freq, modes = vibrations._modes(mol, h, mass)
    t = np.einsum('adxy,mad->mxy', a, modes)*nist.BOHR**2
    mean = np.trace(t, axis1=1, axis2=2)/3.
    anti = .5*(t-t.swapaxes(1, 2))
    sym = t-anti-mean[:, None, None]*np.eye(3)
    s2 = np.sum(abs(sym)**2, axis=(1, 2))
    a2 = np.sum(abs(anti)**2, axis=(1, 2))
    parallel = 45.*abs(mean)**2+6.*s2
    crossed = 4.5*s2+7.5*a2
    # Preserve a purely crossed line as an infinite ratio. For zero
    # activity keep the same zero convention as vibrations.raman_modes.
    ratio = np.divide(crossed, parallel, out=np.zeros_like(freq), where=parallel > 0.)
    ratio[(crossed > 0.) & (parallel == 0.)] = np.inf
    return dict(frequency=freq, modes=modes, tensor=t, parallel=parallel, crossed=crossed,
                activity=parallel+crossed, depolarization=ratio, hessian_asymmetry=asymmetry)
