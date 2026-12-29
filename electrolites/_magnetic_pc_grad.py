"""One-sided probe derivatives of point and Gaussian magnetic dipoles."""
import numpy as np

from ._population import host
from .magnetic_pc import _field_derivative


def _transpose(m):
    return m.swapaxes(-1, -2)


def _site(mol, site, zeta, bare, effective, axes, xp):
    """Return dA divided by its prefactor and the untransformed drho_spin."""
    from ._efg_hfc_grad import _explicit

    densities = [bare] if effective is None else [bare, effective]
    gamma = np.stack([host(g.x) for g in densities])
    with mol.with_rinv_origin(mol.atom_coord(site)), mol.with_rinv_zeta(zeta):
        explicit = _explicit(mol, gamma, one_sided=True)
    explicit[:, site] = 0.
    explicit[:, site] = -explicit.sum(axis=1)
    if axes is not None:
        explicit = np.einsum('pax,saxij->spij', axes, explicit)
    explicit = explicit.reshape(len(densities), -1, 3, 3)
    b = xp.asarray(_field_derivative(mol, site, zeta).reshape(9, -1))
    for out, g in zip(explicit, densities):
        out += host(g.d.reshape(len(out), -1) @ b.T).reshape(out.shape)
    trace = np.trace(explicit, axis1=-2, axis2=-1)
    return explicit[-1] - trace[-1, :, None, None] * np.eye(3), -trace[0] / (4 * np.pi)


def _zora_response(helper, site, zeta, gamma, axes):
    """Derivative of <i|(K-1) F_a d_b|j> contracted with 2 D_spin.

    The bare 1/r part was evaluated analytically. Each point moves with
    its parent. Differentiate the weights, K, F, both AOs and the density.
    """
    from pyscf.grad.rks import grids_response_cc
    from scipy.special import gammainc
    from .scalar_rel import _zora_factor, _zora_grids

    mol, xp = helper.mol, helper.xp
    n = mol.nao
    explicit = xp.zeros((mol.natm, 3, 3, 3))
    integral = xp.zeros((3, 3, n, n))
    slices = mol.aoslice_by_atom()[:, 2:]
    second = 4 + np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])
    name = 'GTOval_cart_deriv2' if mol.cart else 'GTOval_sph_deriv2'
    grids = _zora_grids(mol, helper.grid)
    block = min(16384, max(256, int(1.6e8 / (192 * n))))
    for parent, (points, w, dw) in enumerate(grids_response_cc(grids)):
        for start in range(0, len(w), block):
            sl = slice(start, start + block)
            xyz, weights = points[sl], w[sl]
            d = xyz - mol.atom_coord(site)
            r = np.linalg.norm(d, axis=1)
            if np.any((r == 0) & (weights != 0)):
                raise ValueError('a nonzero-weight ZORA grid point coincides with the nucleus')
            # Zero-weight points on a nucleus have zero partition response.
            r[r == 0] = np.inf
            inv3, inv5 = r**-3, 3 * r**-5
            if zeta:
                inv3 *= gammainc(1.5, zeta * r**2)
                inv5 *= gammainc(2.5, zeta * r**2)
            field = xp.asarray(d.T * inv3)
            k, dk = _zora_factor(mol, xyz, range(mol.natm), helper.potential,
                                 helper.light_speed, True)
            dk[parent] -= dk.sum(axis=0)
            df = xp.asarray(2 * (dk * weights + k * dw[..., sl]))
            fw = xp.asarray(2 * k * weights)
            ao = xp.asarray(mol.eval_gto(name, xyz))
            phi, grad = ao[0], ao[1:4]
            left, right = phi @ gamma.x, grad @ gamma.x.T
            q = xp.einsum('gi,bgi->bg', left, grad)
            # Vary the scalar potential and partition at fixed probe and AOs.
            explicit += xp.einsum('nxg,ag,bg->nxab', df, field, q)
            for a in range(3):
                integral[a] += (phi * (fw * field[a])[:, None]).T @ grad
            if site != parent:
                jac = np.eye(3)[:, :, None] * inv3 - d.T[:, None] * d.T * inv5
                probe = (xp.asarray(jac) * fw) @ q.T
                explicit[site] -= probe
                explicit[parent] += probe
            for atom, (p, stop) in enumerate(slices):
                if atom == parent:
                    continue
                own = slice(p, stop)
                change = xp.einsum('xgi,bgi->xbg', grad[:, :, own], right[:, :, own])
                change += xp.einsum('xbgi,gi->xbg', ao[second, :, own], left[:, own])
                motion = (field * fw) @ _transpose(change)
                explicit[atom] -= motion
                explicit[parent] += motion
    if axes is not None:
        explicit = xp.tensordot(xp.asarray(axes), explicit, axes=([1, 2], [0, 1]))
    total = explicit.reshape(-1, 3, 3)
    total += (gamma.d.reshape(len(total), -1) @ integral.reshape(9, -1).T).reshape(total.shape)
    b = host(total)
    return b - np.eye(3) * np.trace(b, axis1=-2, axis2=-1)[:, None, None]
