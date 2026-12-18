"""Ground-to-singlet derivative coupling from relaxed occupied orbitals."""
import numpy as np

from . import soc_td
from ._nuclear_response import _coupled, _forces, _nuclear, _origin
from ._polar_response import _orbitals
from ._population import array_module, host
from .excited_population import _root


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
    c, ei = xp.asarray(mf.mo_coeff), xp.asarray(mf.mo_energy)[occ > 0]
    ds = -xp.asarray(mol.intor('int1e_ipovlp', comp=3))
    hessian = None
    with _origin(mol):
        driver = mf.Hessian()
        h1 = driver.make_h1(mf.mo_coeff, mf.mo_occ)
        if native:
            mo, e, residual = _nuclear(mf, orbitals, [c], [occ], [ei], ds, [h1], xp, 1e-10, 80)
            kwargs = dict(h1ao=h1) if xp is np else dict(h1mo=h1)
            hessian = host(driver.hess_elec(mo1=mo[0], mo_e1=e[0], **kwargs))+driver.hess_nuc(mol)
            if mf.do_disp():
                hessian += driver.get_dispersion()
            if xp is np:
                projector = v.T @ mf.get_ovlp()
        else:
            # A supplied Hessian needs just one adjoint solve for the
            # contraction with X-Y, independent of the number of atoms.
            z, vz, residual = _coupled(mf, orbitals, [amp[None]], xp, 1e-10, 80)
            occupied = o.T @ vz[0, 0] @ o
    result = xp.empty((mol.natm, 3))
    for atom, (p, q) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        if native:
            dc = xp.asarray(mo[0][atom])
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
