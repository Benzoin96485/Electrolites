"""Dirac-Coulomb EFG, contact and quadrupole derivatives at moving nuclei."""
import numpy as np
from pyscf import gto, lib

from . import efg_hfc, x2c_spinor as sp
from ._efg_hfc_grad import _nuclear_efg
from ._population import host

__all__ = ['kernel', 'gradients']


def _operators(mol, atom, shells=None):
    """Spatial scalar and quaternion Hessians of the test potential.

    Shell ranges can span two different Cartesian bases. The atom only
    specifies the center and Gaussian width of the probe charge.
    """
    loc = mol.ao_loc_nr()
    i, j, k, l_ = shells or (0, mol.nbas, 0, mol.nbas)
    ni, nj = loc[j]-loc[i], loc[l_]-loc[k]

    def part(left, right, size):
        q = (i, j, k, l_)
        a = mol.intor(left, comp=9*size, shls_slice=q).reshape(3, 3, size, ni, nj)
        b = mol.intor(right, comp=9*size, shls_slice=q).reshape(a.shape)
        if (i, j) == (k, l_):
            c = a
        else:
            c = mol.intor(left, comp=9*size, shls_slice=(k, l_, i, j))
            c = c.reshape(3, 3, size, nj, ni)
        x = a+b+b.swapaxes(0, 1)
        # Adjoint of the quaternion on the opposite center.
        x[:, :, -1] += c[:, :, -1].swapaxes(-1, -2)
        if size == 4:
            x[:, :, :3] -= c[:, :, :3].swapaxes(-1, -2)
        return x

    zeta = float(mol._env[mol._atm[atom, gto.PTR_ZETA]])
    with mol.with_rinv_origin(mol.atom_coord(atom)), mol.with_rinv_zeta(zeta):
        return (part('int1e_ipiprinv', 'int1e_iprinvip', 1)[:, :, 0],
                part('int1e_ipipsprinvsp', 'int1e_ipsprinvspip', 4))


def _coefficients(sys, d):
    xp, m, n = sys.xp, sys.m, sys.n
    shape = (*d.shape[:-2], 2, n, 2, n)
    ll = d[..., :m, :m].reshape(shape)
    ss = d[..., m:, m:].reshape(shape)
    return (xp.einsum('...sjsi->...ij', ll).real,
            xp.einsum('ast,...tjsi->...aij', sys.q[[1, 2, 3, 0]], ss).real)


def _contract(xp, operators, coeff):
    ll, ss = operators
    a, b = coeff
    return (xp.einsum('xyij,...ij->...xy', xp.asarray(ll), a)
            + xp.einsum('xykij,...kij->...xy', xp.asarray(ss), b))


def _records(state, probes, values, quad_moments):
    return efg_hfc._efg_records(state.mol, probes, values, quad_moments,
                                lib.logger.new_logger(state.mol))


def kernel(state, atoms=None, *, quad_moments=None):
    """Traceless EFG and probe-averaged contact for each selected nucleus."""
    if not isinstance(state, sp.Result):
        raise TypeError('expected an x2c_spinor.Result')
    sys = state._system
    sys._check()
    probes = sys._atoms(atoms)
    coeff = _coefficients(sys, state.rkb_density)
    val = [host(_contract(sys.xp, _operators(state.mol, k), coeff)) for k in probes]
    return _records(state, probes, val, quad_moments)


def _explicit(sys, coeff):
    """Derivative basis on the bra, Hermitian completion on the ket."""
    from ._spinor_second import _basis
    from .isc.somf_gpu import cart_mol

    m, xp = sys.mol, sys.xp
    derived, t = _basis(m)
    pair = derived+cart_mol(m)
    shells = (0, derived.nbas, derived.nbas, pair.nbas)
    trans = xp.asarray(t)
    cart = None if m.cart else xp.asarray(m.cart2sph_coeff())
    label = xp.zeros((m.natm, m.nao))
    for a, (p, q) in enumerate(m.aoslice_by_atom()[:, 2:]):
        label[a, p:q] = 1.

    def derivative(k):
        raw = _operators(pair, k, shells)

        def apply(op, wt):
            y = xp.asarray(op)
            if cart is not None:
                y = y @ cart
            # Sum over the undifferentiated ket before grouping bra rows.
            return xp.einsum('cip,xypj,ij->cxyi', trans, y, wt, optimize=True)

        ll, ss = raw
        a, b = coeff
        slopes = apply(ll, a)
        for q in range(4):
            slopes += apply(ss[:, :, q], b[q])
        basis = -2.*xp.einsum('ai,cxyi->acxy', label, slopes)
        # Translate the probe rigidly with its nucleus. Avoid cancellation
        # of large self-center terms in the combined derivative.
        probe = xp.zeros_like(basis)
        probe[k] = -basis.sum(axis=0)
        total = basis.copy()
        total[k] = 0.
        total[k] = -total.sum(axis=0)
        return host(basis), host(probe), host(total)
    return derivative


def _scalar_derivatives(record, dv):
    """Do not differentiate a nonunique eigenvalue or principal-axis label."""
    v, e, p = record['V'], record['principal'], record['axes']
    gap = 1.e-9*max(1., max(abs(e)))
    isolated = np.diff(abs(e)) > gap
    de = np.einsum('ik,...ij,jk->...k', p, dv, p)
    out = dict(dprincipal=None, dVzz=None, deta=None, dC_Q_MHz=None)
    if isolated[-1]:
        out['dVzz'] = de[..., 2]
        if record['C_Q_MHz'] is not None:
            out['dC_Q_MHz'] = de[..., 2]*record['Q']*efg_hfc.AU_BARN_TO_MHZ
        if isolated[0]:
            out['dprincipal'] = de
            out['deta'] = (de[..., 0]-de[..., 1]-record['eta']*de[..., 2])/e[2]
    if 'mossbauer_dEQ_mm_s' in record:
        # The absolute splitting is proportional to the Frobenius norm.
        norm2 = np.sum(v*v)
        out['dmossbauer_dEQ_mm_s'] = None if norm2 <= gap**2 else (
            record['mossbauer_dEQ_mm_s']*np.einsum('ij,...ij->...', v, dv)/norm2)
        out['dmossbauer_e2qQ_MHz'] = (None if not isolated[-1] else
                                      record['mossbauer_e2qQ_MHz']*de[..., 2]/e[2])
    return out


def gradients(state, atoms=None, *, quad_moments=None, directions=None, max_memory=None):
    """Differentiate EFG, probe-averaged density and quadrupole observables.

    atoms selects probes. Derivatives include all displaced centers, or
    one leading mode axis if directions has shape (natm, 3) or (n, natm, 3).
    Cartesian derivatives are per bohr. Output records and slopes are on
    the host. Undefined principal-axis derivatives are returned as None.
    """
    if not isinstance(state, sp.Result):
        raise TypeError('expected an x2c_spinor.Result')
    sys = state._system
    sys._check()
    probes = sys._atoms(atoms)
    if not probes:
        return []
    xp = sys.xp
    r = state.nuclear_response(directions=directions, max_memory=max_memory)
    coeff = _coefficients(sys, state.rkb_density)
    response = _coefficients(sys, r.rkb_density)
    explicit = _explicit(sys, coeff)

    def project(a):
        if r.directions is None:
            return a
        return np.einsum('pac,acxy->pxy', r.directions, a)

    records = []
    for k in probes:
        op = _operators(state.mol, k)
        val = host(_contract(xp, op, coeff))
        row, = _records(state, [k], [val], quad_moments)
        orbital = host(_contract(xp, op, response))
        basis, probe, total = map(project, explicit(k))
        dm = orbital+total
        dm = .5*(dm+dm.swapaxes(-1, -2))
        trace = np.trace(dm, axis1=-2, axis2=-1)
        electronic = np.eye(3)*(trace[..., None, None]/3.)-dm
        nuclear = project(_nuclear_efg(state.mol, k))
        dv = electronic+nuclear
        row.update(dV=dv, dV_el=electronic, dV_nuc=nuclear, drho0=-trace/(4.*np.pi),
                   dM_basis=basis, dM_probe=probe, dM_orbital=orbital,
                   backend='cpu' if xp is np else 'gpu', response_residual=r.residual,
                   **_scalar_derivatives(row, dv))
        records.append(row)
    return records
