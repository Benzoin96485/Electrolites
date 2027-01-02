"""Harmonic VCD from nuclear and magnetic tangents of a Dirac determinant."""
import numpy as np

from . import _spinor_magnetic as mag, _spinor_magnetic_curvature as curve
from . import spinor_hessian as sh, spinor_london_response as sl, spinor_response as sr
from . import vibrations, x2c_coulomb as fixed, x2c_spinor as sp
from ._population import host
from ._sf_dhf import adjoint

__all__ = ['tensors', 'kernel']


def _field(sys, mol, origin, balance, prepared, budget, reserve):
    rot, _, h = prepared[:3]
    o, t = rot.o, sys.ao
    p = o @ adjoint(o)
    f = sys.h+sys.potential(p)
    src = sl._magnetic_source(sys, mol, origin, balance, p, f, budget,
                              reserve+h.nbytes)[0]
    w, err, null = sr._solve(h, 0., -sr._source(rot, src))
    # Only the virtual part is needed. The norm correction from the
    # moving metric is occupied, annihilated by the projector below.
    dc = t @ rot.v @ sr._channels(rot, w)[0]
    return t @ o, sys.xp.linalg.solve(t.T, o), dc, err, null


def _axial(xp, mol, origin, balance, coeff, sc, dc, dp, free):
    """Im Tr <partial_X psi | (1-P_occ) | partial_B psi> in real space."""
    m, k = coeff.shape
    # Include the derivative of every primitive used in the unscaled
    # small component. Its center follows the parent atom.
    aux, spatial, momentum = curve._project(mol, np.eye(m))
    maps = curve._maps(aux, origin)
    raised, _, centers, _ = maps
    n, n1 = aux.nao, int(raised.ao_loc_nr()[2*aux.nbas])
    if free < 8*(6*n*n1)+16*(20*n*m+108*n1*k+dp.shape[0]*3*m*k):
        raise MemoryError('insufficient workspace for magnetic overlaps')
    transform = xp.asarray(np.concatenate([spatial[0], momentum[1]], axis=1))
    occ = host(coeff)
    psi = transform @ coeff
    # Differentiate the London phase on both components. In RMB the
    # field derivative of sigma.pi acts on the small-component scalar.
    term = curve._field(spatial[1] @ occ, centers, origin) if balance == 'rmb' else None

    def expand(base, addition=None):
        d = curve._expand(xp, maps, n1, base @ occ, addition, second=False)[1]
        return d.reshape(3, n1, 2, k)

    db = xp.concatenate([expand(spatial[0]), expand(momentum[1], term)], axis=2)
    db[:, :n] += (transform.reshape(-1, m) @ dc).reshape(3, n, 4, k)
    shells = (0, aux.nbas, 0, 2*aux.nbas)
    s = xp.asarray(raised.intor('int1e_ovlp_cart', shls_slice=shells))
    y = adjoint(psi.reshape(-1, k)) @ (s @ db.reshape(3, n1, -1)).reshape(3, -1, k)
    db[:, :n] -= (psi.reshape(-1, k) @ y).reshape(3, n, 4, k)
    db = db.reshape(3, n1, -1)
    reduced = adjoint(transform.reshape(-1, m)) @ (s @ db).reshape(3, -1, k)
    defect = float(xp.max(abs(adjoint(coeff) @ reduced)))
    if not defect < 1.e-8:
        raise ArithmeticError(f'inconsistent magnetic projection ({defect:.3g})')
    # (partial_X P) S C equals partial_X C up to an occupied rotation.
    response = xp.einsum('axik,bik->axb', (dp @ sc).conj(), reduced).imag
    # The center derivative of a Cartesian bra is minus its gradient.
    basis = xp.zeros_like(response)
    ds = xp.asarray(raised.intor('int1e_ipovlp_cart', shls_slice=shells))
    sites = np.repeat(aux._bas[:, 0], np.diff(aux.ao_loc_nr()))
    membership = xp.asarray(np.arange(mol.natm)[:, None] == sites, dtype=float)
    for x, derivative in enumerate(ds):
        pieces = xp.einsum('pk,bpk->pb', psi.conj().reshape(n, -1), derivative @ db)
        basis[:, x] = -membership @ pieces.imag
    return host(response), host(basis), defect


def _compute(state, gauge, balance, origin, max_memory, native):
    if not isinstance(state, sp.Result):
        raise TypeError('expected an x2c_spinor.Result')
    sys = state._system
    sys._check()
    if not state.paired:
        raise NotImplementedError('VCD requires a paired closed-shell reference')
    if np.any(sys.field) or np.any(sys.qfield):
        raise NotImplementedError('VCD requires zero applied electric fields')
    if gauge not in ('london', 'common') or balance not in ('rmb', 'rkb'):
        raise ValueError("choose 'london' or 'common' and 'rmb' or 'rkb'")
    m = state.mol
    if m.natm < 2:
        raise ValueError('VCD requires at least two atoms')
    if m._bas[:, 1].max()+3 > 15:
        raise NotImplementedError('angular momentum too high for the magnetic basis')
    center = np.average(m.atom_coords(), axis=0, weights=m.atom_charges())
    if origin is not None:
        if gauge == 'london':
            raise ValueError('specify an origin only in the common gauge')
        center = fixed._vector(origin, 'origin')
    origin = center if gauge == 'common' else None
    mol = mag._anchored(m, origin)
    budget, reserve = sh._workspace(state, m.natm, max_memory)
    prepared = sr._prepare(state, True, None, budget, reserve)
    c, sc, dc, err, null = _field(sys, mol, origin, balance, prepared, budget, reserve)
    r = sh._response(state, None, None, budget, prepared)
    del prepared
    free = (budget-state.workspace_mb)*1.e6-5*r.rkb_density.nbytes
    relax, basis, defect = _axial(sys.xp, mol, origin, balance, c, sc, dc,
                                  r.rkb_density, free)
    nuclear = .25*np.cross((m.atom_coords()-center)[:, None, :],
                            m.atom_charges()[:, None, None]*np.eye(3))
    # Report the total AAT at the Cartesian zero in all gauges.
    axial = relax+basis+nuclear+.25*np.cross(center, r.dipole)
    result = dict(apt=r.dipole, aat=axial, magnetic_residual=err, response_residual=r.residual,
                  backend=state.backend, gauge=gauge, balance=balance, center=center,
                  projection_error=defect, magnetic_nullity=null, response_nullity=r.nullity)
    del c, sc, dc
    h = sh._hessian(state, r, budget, reserve).total if native else None
    return result, h


def tensors(state, *, gauge='london', balance='rmb', origin=None, max_memory=None):
    """Return total polar and axial tensors [atom, displacement, field] in au."""
    return _compute(state, gauge, balance, origin, max_memory, False)[0]


def kernel(state, hessian=None, *, mass=None, cutoff=0., gauge='london', balance='rmb',
           origin=None, max_memory=None):
    """Return signed VCD strengths with a native or supplied Cartesian Hessian.

    The default is London orbitals and restricted magnetic balance. A common
    origin is in bohr and applies only to the fixed gauge. The Hessian, when
    given, must match the atom and axis order and be in hartree/bohr². The
    harmonic projection uses physical constants as in vibrations.vcd_modes.
    """
    data, h = _compute(state, gauge, balance, origin, max_memory, hessian is None)
    out = vibrations.vcd_modes(state.mol, h if hessian is None else hessian,
                               data['apt'], data['aat'], mass=mass, cutoff=cutoff)
    out.update(data)
    return out
