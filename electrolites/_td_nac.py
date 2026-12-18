"""Restricted derivative couplings with orbital relaxation."""
import numpy as np

from . import soc_td
from ._nuclear_response import _coupled, _forces, _nuclear, _origin
from ._polar_response import _orbitals
from ._population import array_module, host
from .excited_population import _root


def _curvature(mf, occ, orbitals, ds, driver, h1, xp):
    """Ground Hessian with a common nuclear-response tolerance on both backends."""
    c, ei = xp.asarray(mf.mo_coeff), xp.asarray(mf.mo_energy)[occ > 0]
    mo, e, residual = _nuclear(mf, orbitals, [c], [occ], [ei], ds, [h1], xp, 1e-10, 80)
    kwargs = dict(h1ao=h1) if xp is np else dict(h1mo=h1)
    hessian = host(driver.hess_elec(mo1=mo[0], mo_e1=e[0], **kwargs))+driver.hess_nuc(mf.mol)
    if mf.do_disp():
        hessian += driver.get_dispersion()
    return hessian, mo[0], residual


def response(td, state, etf, native):
    """Evaluate <0|dI/dR> in bohr^-1, optionally reusing a native Hessian solve."""
    if not isinstance(etf, (bool, np.bool_)):
        raise ValueError('etf must be boolean')
    mf = td._scf.copy()
    mf.chkfile = None
    mol, occ, nocc = soc_td._reference(mf)
    if not td.singlet or getattr(td, 'with_solvent', None) is not None:
        raise NotImplementedError('internal conversion requires a singlet in vacuum')
    if getattr(mf, 'with_df', None) is not None:
        raise NotImplementedError('derivative coupling requires conventional integrals')
    if hasattr(mf, 'xc') and mf.do_nlc():
        raise NotImplementedError('nonlocal XC derivative coupling')
    x, y = _root(td, state)
    xp = array_module(mf.mo_coeff)
    energies, _, _, _ = soc_td._read(td, nocc, len(occ)-nocc, xp)
    if np.any(abs(np.delete(energies, state-1)-energies[state-1]) < 1e-9):
        raise ValueError('degenerate singlets require a subspace treatment')
    # PySCF uses one-spin X,Y. Differentiating the orthogonality of the
    # excited state to the determinant gives -2(X-Y) times the VO rotation.
    amp = -2*(xp.asarray(x)-xp.asarray(y)).T
    if amp.dtype.kind == 'c':
        raise NotImplementedError('real response amplitudes required')
    orbitals = _orbitals(mf, xp)
    o, v = orbitals[0][0], orbitals[1][0]
    ds = -xp.asarray(mol.intor('int1e_ipovlp', comp=3))
    hessian = None
    with _origin(mol):
        driver = mf.Hessian()
        h1 = driver.make_h1(mf.mo_coeff, mf.mo_occ)
        if native:
            hessian, mo, residual = _curvature(mf, occ, orbitals, ds, driver, h1, xp)
            if xp is np:
                projector = v.T @ mf.get_ovlp()
        else:
            c, ei = xp.asarray(mf.mo_coeff), xp.asarray(mf.mo_energy)[occ > 0]
            # A supplied Hessian needs just one adjoint solve for the
            # contraction with X-Y, independent of the number of atoms.
            z, vz, residual = _coupled(mf, orbitals, [amp[None]], xp, 1e-10, 80)
            occupied = o.T @ vz[0, 0] @ o
    result = xp.empty((mol.natm, 3))
    for atom, (p, q) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        if native:
            dc = xp.asarray(mo[atom])
            u = projector @ dc if xp is np else dc[:, occ == 0]
            orbital = xp.einsum('xai,ai->x', u, amp)
        else:
            oo, hs = _forces(ds, h1[atom], c, occ, ei, p, q, xp)
            orbital = xp.einsum('xai,ai->x', hs[:, occ == 0], z[0][0])
            orbital += xp.einsum('xij,ij->x', oo, occupied)
        # ETF removes the antisymmetric part of the moving-basis connection.
        left = ds[:, p:q]
        basis = v.T @ (left.swapaxes(-1, -2) @ o[p:q])
        if etf:
            basis = .5*(basis + v[p:q].T @ (left @ o))
        result[atom] = orbital + xp.einsum('xai,ai->x', basis, amp)
    return host(result), residual, hessian


def _connection(mf, initial, final):
    """Antisymmetric AO connection between the two moving singles bases."""
    xp, occ, _, pi, mi, _ = initial
    _, _, _, pf, mf_amp, _ = final
    c = mf.mo_coeff
    o, v = c[:, occ > 0], c[:, occ == 0]
    # X_F X_I - Y_F Y_I in the occupied and virtual sectors. The
    # hole has exchanged indices and a minus sign. Antisymmetrizing
    # makes its contribution have the same sign as the particle.
    oo = .5*(pf.T @ mi + mf_amp.T @ pi)
    vv = .5*(pf @ mi.T + mf_amp @ pi.T)
    d = o @ oo @ o.T + v @ vv @ v.T
    # The spin factor of two cancels the half in the connection.
    skew = d.T-d
    ds = -xp.asarray(mf.mol.intor('int1e_ipovlp', comp=3))
    return host(xp.stack([xp.einsum('xij,ij->x', ds[:, i:j], skew[i:j])
                          for i, j in mf.mol.aoslice_by_atom()[:, 2:]]))


def excited_gradient(td, i, f, etf):
    """A projected Hamiltonian derivative, well defined even for equal energies."""
    from . import _td_response, triplet_grad

    if i is f:
        r = _td_response.quadratic(td, i)
        return triplet_grad._contract(td, r)[0], r.orbital_residual
    gradients = []
    residual = 0.
    for sign in (1, -1):
        r = _td_response.quadratic(td, i, f, sign)
        gradients.append(triplet_grad._contract(td, r)[0])
        residual = max(residual, r.orbital_residual)
    gradient = (gradients[0]-gradients[1])*.5
    if not etf:
        gradient += (i[2]-f[2])*_connection(td._scf, i, f)
    return gradient, residual


def excited_curvature(td):
    """Native ground curvature for a common local excited-state model."""
    mf = td._scf.copy()
    mf.chkfile = None
    xp, occ = array_module(mf.mo_coeff), host(mf.mo_occ)
    ds = -xp.asarray(mf.mol.intor('int1e_ipovlp', comp=3))
    with _origin(mf.mol):
        driver = mf.Hessian()
        h1 = driver.make_h1(mf.mo_coeff, mf.mo_occ)
        hessian, _, err = _curvature(mf, occ, _orbitals(mf, xp), ds, driver, h1, xp)
    return hessian, err


def excited_response(td, state, final, etf, native=False):
    """Signed same-spin <F|dI/dR> by polarization of the TD Lagrangian."""
    from . import _td_response

    if not isinstance(etf, (bool, np.bool_)):
        raise ValueError('etf must be boolean')
    i = _td_response._amplitudes(td, state)
    f = _td_response._amplitudes(td, final)
    if state == final:
        raise ValueError('choose two distinct excited states')
    if i[-1] != f[-1]:
        raise ValueError('both roots must use the same response type')
    if abs(float((i[3]*f[4] + i[4]*f[3]).sum())) > 1e-6:
        raise ValueError('nonorthogonal response roots')
    gap = i[2]-f[2]
    gradient, residual = excited_gradient(td, i, f, etf)
    hessian = None
    if native:
        hessian, err = excited_curvature(td)
        residual = max(residual, err)
    return gradient/gap, residual, gap, hessian
