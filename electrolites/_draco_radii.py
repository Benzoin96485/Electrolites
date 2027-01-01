"""Second nuclear response of native EEQ and CEH DRACO radii in bohr."""
import numpy as np
from pyscf.data.elements import charge as nuclear_charge
from scipy.linalg import lu_factor, lu_solve

from . import _eeq, ceh, draco


def _pair_gradient(unit, slope):
    """Derivative of each pair value in the 3N Cartesian coordinates."""
    n = len(slope)
    out = np.zeros((n, n, n, 3))
    i, j = np.where(~np.eye(n, dtype=bool))
    out[i, j, i] = slope[i, j, None]*unit[i, j]
    out[i, j, j] = -out[i, j, i]
    return out.reshape(n, n, -1)


def _sum_hessian(unit, r, slope, curvature, weight=1.):
    """Hessians of sum_j weight_j f_ij for each i. The diagonal is constant."""
    n = len(r)
    a = slope/r
    blocks = (curvature-a)[..., None, None]*unit[..., :, None]*unit[..., None, :]
    blocks += a[..., None, None]*np.eye(3)
    blocks *= np.asarray(weight)[..., None, None]
    k = np.arange(n)
    blocks[k, k] = 0.
    out = np.zeros((n, n, 3, n, 3))
    i, j = np.where(~np.eye(n, dtype=bool))
    out[k, k, :, k] = blocks.sum(axis=1)
    out[i, i, :, j] = out[i, j, :, i] = -blocks[i, j]
    out[i, j, :, j] = blocks[i, j]
    return out.reshape(n, 3*n, 3*n)


def _outer(x, y):
    return x[:, :, None]*y[:, None, :]


def _charges(z, r, unit, charge):
    """Twice differentiate A(q,lambda) = b with the same bordered factorization."""
    n = len(z)
    f, f1, f2 = _eeq._count(z, r, 'erf', second=True)
    matrix, b, gamma, root, cap1 = _eeq._system(z, r, f.sum(1), charge)
    factor = lu_factor(matrix)
    q = lu_solve(factor, b)[:n]

    def response(rhs):
        # Total molecular charge is fixed to both orders.
        x = np.vstack((rhs.reshape(n, -1), np.zeros((1, rhs[0].size))))
        return lu_solve(factor, x)[:n].reshape(rhs.shape)

    # Electronegativity depends on the square root of the capped EEQ count.
    count1 = _pair_gradient(unit, f1).sum(axis=1)
    count2 = _sum_hessian(unit, r, f1, f2)
    slope = _eeq.KAPPA[z-1]*.5*cap1/root
    curvature = -slope*(1.-cap1+.5*cap1/root**2)
    b1 = slope[:, None]*count1
    b2 = slope[:, None, None]*count2+curvature[:, None, None]*_outer(count1, count1)
    source = 2.*gamma/np.sqrt(np.pi)*np.exp(-(gamma*r)**2)
    a1 = (source-matrix[:n, :n])/r
    a2 = -2.*gamma**2*source-2.*a1/r
    first = _pair_gradient(unit, a1)
    second = _sum_hessian(unit, r, a1, a2, q)
    q1 = response(b1-np.einsum('ijx,j->ix', first, q))
    cross = np.einsum('ijx,jy->ixy', first, q1)
    q2 = response(b2-second-cross-cross.swapaxes(1, 2))
    return q, q1, q2


def derivatives(mol, provider):
    """Return charges and radii and their first and second Cartesian derivatives."""
    if type(provider) is not draco.Draco or not provider._analytic_response:
        raise NotImplementedError('analytic radius response requires native EEQ or CEH DRACO')
    radii = provider(mol)[0]  # includes the oxygen term and validates the parameter set
    z = np.array([nuclear_charge(e) for e in mol.elements])
    d, r = _eeq._pairs(mol.atom_coords())
    unit = d/r[..., None]
    if provider.charges is ceh.charges:
        q, q1, q2 = ceh.derivatives(z, mol.atom_coords(), mol.charge, spin=mol.spin)
    else:
        q, q1, q2 = _charges(z, r, unit, mol.charge)
    f, f1, f2 = _eeq._count(z, r, 'exp', second=True)
    cn, cn1 = f.sum(axis=1), _pair_gradient(unit, f1).sum(axis=1)
    cn2 = _sum_hessian(unit, r, f1, f2)
    rows = [provider.parameters.get(i) for i in z]
    a, b, k = np.array([(0., 0., 0.) if p is None else p[:3] for p in rows]).T
    arg = a*(q*(1.+k*cn)-b)
    wq, wc = a*(1.+k*cn), a*k*q
    w1 = wq[:, None]*q1+wc[:, None]*cn1
    cross = (a*k)[:, None, None]*_outer(q1, cn1)
    w2 = wq[:, None, None]*q2+wc[:, None, None]*cn2+cross+cross.swapaxes(1, 2)
    slope = 2./np.sqrt(np.pi)*provider.table[z]*np.exp(-arg*arg)
    r1 = slope[:, None]*w1
    r2 = slope[:, None, None]*(w2-2.*arg[:, None, None]*_outer(w1, w1))
    return dict(charges=q, charge1=q1, charge2=q2, radii=radii, radius1=r1, radius2=r2)
